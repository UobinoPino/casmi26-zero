"""Lane 1, the library: how alike the query's spectra and the reference spectra of a candidate are.

A candidate has reference spectra when the training file measured its molecule (wide key, casmi26.zero.keys). Every
query spectrum is compared with every reference of its polarity by entropy similarity (casmi26.spectra, 0.02 Da), and
the candidate gets
  lib_best  the best pair
  lib_mean  the mean, over the query's spectra, of their best reference
  lib_same  the best pair measured with the same adduct
  lib_n     how many references were compared (a count of measurements: for the logs, never a ranker column)
A candidate nobody measured has no value (NaN). That is not a low value: a molecule that was measured and does not match
is evidence against it, one that was never measured is no evidence at all.

At most CAP references per candidate, so that the best of many does not grow with how often a molecule was measured:
first the ones with the query's adducts, then the ones from the query's instrument family, spread over libraries and
collision energies. A reference with the very peaks of a query spectrum is not compared: the test's spectra are new
measurements, and in the training file the same peak list sits under two molecules 2,140 times.

What a panel molecule finds of itself depends on the world (casmi26.zero.bench). From world B on, nothing. In world A,
its spectra outside the library that plays the query: the public ones when Enveda measured the query (gold: the test's
case), and for a query from a public library only the references of another instrument family, because public
libraries copy each other and a re-processed copy of the query is not a second measurement. A molecule with no such
reference does not live in world A.

    python -m casmi26.zero.libev --cache CACHE --folds SPLIT --lanes BENCH --out OUT [--procs 28]
CACHE is the encoder's data (casmi26.zero.encdata; the PubChem bank is not needed), BENCH the folder of
casmi26.zero.lanes. Writes OUT/lib_rows.parquet: mol (the panel molecule), cand (the candidate's molecule), own (the
candidate is the panel molecule itself: evidence of world A only), lib_best, lib_mean, lib_same, lib_n; and
OUT/lib.json. The log ends with the lines to read (ZLIB).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.spectra import Spectra, _offsets, _ranges, clean, entropy_similarity

CAP = 32            # references compared per candidate
TOL = 0.02          # Da, the matching tolerance of the similarity
COPY = 0.9999       # a similarity above this is the same peak list, not a second measurement
MAX_SPEC = 8        # the query's spectra, as the encoder reads them
N_TEST_ADDUCTS = 10  # the test's adducts come first in casmi26.zero.encdata.ADDUCTS; the two after them are "other"
COLUMNS = ("lib_best", "lib_mean", "lib_same", "lib_n")
ENVEDA_LIBS = ("enveda-np-examples", "enveda-180")
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


@dataclass
class Query:
    spectra: Spectra         # ready for the similarity (Library.ready)
    adduct: np.ndarray       # per spectrum: the adduct's code (casmi26.zero.encdata.ADDUCTS)
    pol: np.ndarray          # per spectrum: +1, -1, 0 when unknown
    inst: np.ndarray         # per spectrum: the instrument family


class Library:
    """The training spectra as references, read from the encoder's cache (casmi26.zero.encoder.Data)."""

    def __init__(self, data, cap: int = CAP, tol: float = TOL):
        self.data, self.cap, self.tol = data, cap, tol
        self.row_pol = pd.read_parquet(Path(data.cache) / "rows.parquet", columns=["pol"])["pol"].to_numpy(np.int8)
        self.enveda = np.isin(np.array(data.meta["libs"], dtype=object), ENVEDA_LIBS)   # per library code

    def ready(self, raw: Spectra) -> Spectra:
        """Spectra as the similarity wants them: peaks at least 2 x tol apart, entropy weighting, sum 1."""
        return clean(raw, None, tol_da=self.tol, noise=0.01, max_peaks=64, weighting=True, centroid="merge")

    def spectra(self, rows: np.ndarray) -> Spectra:
        d = self.data
        rows = np.asarray(rows, np.int64)
        lens = d.off[rows + 1] - d.off[rows]
        gather = _ranges(d.off[rows], lens)
        return self.ready(Spectra(_offsets(lens), np.asarray(d.mz[gather], np.float32), np.asarray(d.it[gather], np.float32)))

    def query(self, rows: np.ndarray) -> Query:
        """A query made of cache rows (offline: casmi26.zero.encoder.Data.query_rows)."""
        rows = np.asarray(rows, np.int64)
        return Query(self.spectra(rows), self.data.row_adduct[rows], self.row_pol[rows], self.data.row_inst[rows])

    def pick(self, rows: np.ndarray, q: Query) -> np.ndarray:
        """At most `cap` of a molecule's spectra to compare with the query: its polarities only, its adducts first,
        then its instrument family, spread over libraries and collision energies."""
        d = self.data
        rows = np.asarray(rows, np.int64)
        if (q.pol != 0).all():
            rows = rows[np.isin(self.row_pol[rows], q.pol) | (self.row_pol[rows] == 0)]
        if len(rows) <= self.cap:
            return rows
        first = np.isin(d.row_adduct[rows], q.adduct)
        near = np.isin(d.row_inst[rows], q.inst)
        rows = rows[np.lexsort((rows, d.row_energy[rows], d.row_lib[rows], ~near, ~first))]
        n = int(first.sum())
        if n >= self.cap:
            return rows[np.linspace(0, n - 1, self.cap).round().astype(np.int64)]
        rest = rows[n:]
        return np.concatenate([rows[:n], rest[np.linspace(0, len(rest) - 1, self.cap - n).round().astype(np.int64)]])

    def own(self, mol: int, q_rows: np.ndarray) -> np.ndarray:
        """World A: the spectra of a panel molecule the library still holds when q_rows play the query."""
        d = self.data
        rows = d.rows_of(mol)
        libs = d.row_lib[rows]
        if self.enveda[d.row_lib[q_rows]].any():
            return rows[~self.enveda[libs]]
        return rows[~np.isin(libs, d.row_lib[q_rows]) & ~np.isin(d.row_inst[rows], d.row_inst[q_rows])]

    def evidence(self, q: Query, groups: list) -> tuple[np.ndarray, int]:
        """(one line of COLUMNS per group of reference rows, the pairs left out as copies of a query spectrum)."""
        out = np.full((len(groups), len(COLUMNS)), np.nan)
        sizes = np.array([len(g) for g in groups], np.int64)
        if not sizes.sum() or not len(q.spectra):
            return out, 0
        rows = np.concatenate([np.asarray(g, np.int64) for g in groups])
        owner = np.repeat(np.arange(len(groups)), sizes)
        refs = self.spectra(rows)
        filled = refs.lengths() > 0
        r_pol, r_add = self.row_pol[rows], self.data.row_adduct[rows]
        best = np.full((len(q.spectra), len(groups)), -1.0)
        same = np.full(len(groups), -1.0)
        used = np.zeros(len(rows), bool)
        copies = 0
        for j in range(len(q.spectra)):
            mz, it = q.spectra.peaks(j)
            ok = filled & ((r_pol == q.pol[j]) | (r_pol == 0) | (q.pol[j] == 0))
            if not len(mz) or not ok.any():
                continue
            sim = entropy_similarity(mz, it, refs, self.tol)
            copy = ok & (sim > COPY)
            copies += int(copy.sum())
            ok &= ~copy
            used |= ok
            np.maximum.at(best[j], owner[ok], sim[ok])
            alike = ok & (r_add == q.adduct[j]) & (q.adduct[j] < N_TEST_ADDUCTS)
            np.maximum.at(same, owner[alike], sim[alike])
        seen = best >= 0
        any_seen = seen.any(0)
        out[any_seen, 0] = best.max(0)[any_seen]
        out[any_seen, 1] = (np.where(seen, best, 0.0).sum(0) / np.maximum(seen.sum(0), 1))[any_seen]
        out[same >= 0, 2] = same[same >= 0]
        out[any_seen, 3] = np.bincount(owner[used], minlength=len(groups))[any_seen]
        return out, copies


# ---- the panel against the candidates of the lanes -------------------------------------------------
def _one(task) -> tuple:
    """One panel molecule: the evidence of every candidate molecule the lanes proposed for it."""
    mol, cands = task
    lib: Library = _STATE["lib"]
    q_rows = lib.data.query_rows(mol, _STATE["max_spec"])
    if not len(q_rows):
        return mol, np.zeros(0, np.int64), np.zeros(0, bool), np.zeros((0, len(COLUMNS))), 0
    q = lib.query(q_rows)
    who, own, groups = [], [], []
    for c in cands:
        refs = lib.pick(lib.own(mol, q_rows) if c == mol else lib.data.rows_of(c), q)
        if len(refs):
            who.append(c); own.append(c == mol); groups.append(refs)
    ev, copies = lib.evidence(q, groups)
    keep = np.isfinite(ev[:, 0])
    return mol, np.array(who, np.int64)[keep], np.array(own, bool)[keep], ev[keep], copies


def run(cache, folds, lanes, out, procs: int = 1, cap: int = CAP, max_spec: int = MAX_SPEC) -> dict:
    from casmi26.zero.encoder import Data

    start = time.time()
    folds, lanes, out = Path(folds), Path(lanes), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(cache)
    lib = Library(data, cap)
    _STATE.update(lib=lib, max_spec=max_spec)
    names = data.mols["mol"].to_numpy(dtype=object)
    index = {m: i for i, m in enumerate(names)}
    st = pd.read_parquet(folds / "molecules.parquet", columns=["inchikey14", "mol"])
    of_key = dict(zip(st["inchikey14"], st["mol"]))
    rows = pd.read_parquet(lanes / "lane_rows.parquet", columns=["mol", "key14"]).drop_duplicates()
    rows["cand"] = rows["key14"].map(of_key)
    rows = rows[rows["cand"].notna() & rows["mol"].isin(index)].drop_duplicates(["mol", "cand"])
    rows["m"], rows["c"] = rows["mol"].map(index), rows["cand"].map(index)
    rows = rows[rows["c"].notna()]
    measured = np.diff(data.mol_off) > 0
    rows = rows[measured[rows["c"].to_numpy(np.int64)]]
    tasks = [(int(m), g["c"].to_numpy(np.int64)) for m, g in rows.groupby("m", sort=True)]
    _log(f"library: {len(data.row_mol):,} spectra of {int(measured.sum()):,} molecules; {len(tasks):,} panel molecules, "
         f"{len(rows):,} candidates the training file measured", start)
    if procs > 1 and len(tasks) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs) as pool:
            res = pool.map(_one, tasks, chunksize=max(1, len(tasks) // (procs * 8)))
    else:
        res = [_one(t) for t in tasks]
    copies = int(sum(r[4] for r in res))
    n = np.array([len(r[1]) for r in res], np.int64)
    frame = pd.DataFrame({"mol": np.repeat(names[[r[0] for r in res]], n) if len(res) else [],
                          "cand": names[np.concatenate([r[1] for r in res])] if n.sum() else [],
                          "own": np.concatenate([r[2] for r in res]) if n.sum() else np.zeros(0, bool)})
    ev = np.concatenate([r[3] for r in res]) if n.sum() else np.zeros((0, len(COLUMNS)))
    for j, c in enumerate(COLUMNS):
        frame[c] = ev[:, j].astype(np.float32)
    frame.to_parquet(out / "lib_rows.parquet", index=False)
    info = summary(frame, pd.read_csv(folds / "panel.csv"), len(tasks))
    info.update(copies_left_out=copies, cap=cap, max_spec=max_spec, tol=TOL, cache=str(cache), lanes=str(lanes),
                seconds=round(time.time() - start, 1))
    (out / "lib.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def summary(frame: pd.DataFrame, panel: pd.DataFrame, asked: int) -> dict:
    """By role: who lives in world A, and how the answer's best reference compares with the best of the others."""
    panel = panel[panel["fold"] != -1]                                      # the sealed part is no bench
    role = dict(zip(panel["mol"], panel["role"]))
    rival = frame[~frame["own"]].groupby("mol")["lib_best"].max()
    own = frame[frame["own"]].set_index("mol")["lib_best"]
    out = {"panel_molecules": asked, "pairs": int(len(frame)), "roles": {}}
    if len(frame):
        out["references_per_candidate"] = {"median": float(frame["lib_n"].median()), "p90": float(frame["lib_n"].quantile(0.9))}
    for r in ("gold", "silver", "bronze"):
        mols = [m for m in own.index if role.get(m) == r]
        d = {"molecules": int(sum(1 for m, v in role.items() if v == r)), "in_world_a": len(mols)}
        if mols:
            a = own.loc[mols].to_numpy(np.float64)
            b = rival.reindex(mols).fillna(0.0).to_numpy(np.float64)
            d.update(answer_median=round(float(np.median(a)), 3), rival_median=round(float(np.median(b)), 3),
                     answer_is_best=round(float((a > b).mean()), 3), answer_under_02=round(float((a < 0.2).mean()), 3))
        others = [m for m in rival.index if role.get(m) == r]
        if others:
            d["rival_p90_any_world"] = round(float(rival.loc[others].quantile(0.9)), 3)
        out["roles"][r] = d
    return out


def lines(info: dict) -> list[str]:
    out = [f"ZLIB {info['panel_molecules']:,} panel molecules, {info['pairs']:,} candidates with reference spectra"
           + (f" (references compared per candidate: median {info['references_per_candidate']['median']:.0f}, "
              f"p90 {info['references_per_candidate']['p90']:.0f})" if "references_per_candidate" in info else "")
           + f"; {info.get('copies_left_out', 0):,} pairs left out as copies of a query spectrum"]
    out.append("ZLIB world A by role: molecules that live in it / the answer's best similarity (median) / the best other "
               "candidate's (median) / the answer has the best match / the answer's best is under 0.2")
    for r, d in info["roles"].items():
        if d.get("in_world_a"):
            out.append(f"ZLIB {r:6} {d['in_world_a']:>5} of {d['molecules']:>5} | {d['answer_median']:.3f} | {d['rival_median']:.3f} | "
                       f"{d['answer_is_best']:.3f} | {d['answer_under_02']:.3f}")
        else:
            out.append(f"ZLIB {r:6}     0 of {d['molecules']:>5}")
    out.append("ZLIB false friends, every world: the best similarity of a candidate that is not the answer, 90th percentile: "
               + ", ".join(f"{r} {d['rival_p90_any_world']:.3f}" for r, d in info["roles"].items() if "rival_p90_any_world" in d))
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1); ap.add_argument("--cap", type=int, default=CAP)
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.lanes, a.out, a.procs, a.cap)


if __name__ == "__main__":
    cli()
