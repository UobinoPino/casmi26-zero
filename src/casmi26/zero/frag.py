"""What a candidate's fragments say about the peaks of a query.

A structure is cut as casmi26.fragtree cuts it: every piece released by one or two cleavages (bonds outside rings, two
bonds of one ring), one entry per composition with the fewest cleavages that give it. A peak is explained when a
piece, as an ion of the spectrum's polarity (protonated or deprotonated; sodium or potassium kept when the adduct
holds one) with -2 to +3 hydrogens moved, lies within 0.005 Da of it. Three cleavages are not looked at: on our earlier
panels they explained more peaks by chance than by chemistry.

Nothing here is learnt and nothing knows where a candidate comes from: the same structure gets the same values in
every lane and every world, so the bench computes them once per (query, structure as written).

For a ranker (casmi26.zero.table), per candidate, the mean over the query's spectra of
  frag_pars  the share of the intensity that is explained, a peak that needs two cleavages counting 0.6
  frag_one   the share explained by at most one cleavage
  frag_top   the share of the five strongest peaks that is explained (by intensity)
  frag_cut   the mean number of cleavages a peak needs, by intensity (an unexplained peak counts 3)
over the peaks at least 1.5 Da below the precursor (every candidate explains the precursor); NaN for a structure that
cannot be read or a query with no such peak. Next to them cand_mass, the monoisotopic mass of the structure as written
(the table turns it into the distance from the query's mass).
For the judge (casmi26.zero.judge), per candidate and peak, a code: 0 not explained, 1 the whole molecule, 2 one
cleavage, 3 two. With a judge's checkpoint the bench also gets x, the judge's score of every candidate: the sum, over
the peaks of the query, of what the judge says the candidate's code is worth there.
For the simulator (casmi26.zero.sim), the atoms of every piece (pieces(smiles, atoms=True)). With a simulator's
checkpoint the bench also gets s: the cosine between the spectrum the simulator predicts for the candidate and the
measured ones, the mean over the query's spectra.

    python -m casmi26.zero.frag --cache CACHE --folds SPLIT --lanes BENCH --out OUT [--procs 28] [--judge judge_fold.pt]
        [--sim sim_fold.pt] [--more LANE4/lane4_rows.parquet]
CACHE is the encoder's data (casmi26.zero.encdata), BENCH the folder of casmi26.zero.lanes; --more adds the proposals
of another lane's file. Writes
OUT/frag_rows.parquet (mol, smiles, key14, the four columns, cand_mass and, with --judge, x, with --sim, s: one row per
structure, as written, that a lane proposed for a panel molecule) and OUT/frag.json.
The log ends with the lines to read (ZFRAG).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.zero.encdata import ADDUCTS

DEPTH = 2                                   # cleavages looked at
TOL_DA = 0.005
SHIFTS = np.arange(-2, 4)                   # hydrogens moved
WEIGHT = np.array([0.0, 1.0, 1.0, 0.6])     # of a peak, by its code
CUTS = np.array([3.0, 1.0, 1.0, 2.0])       # cleavages a peak needs, by its code (the whole molecule counts as one)
BELOW = 1.5                                 # Da under the precursor: above it every candidate explains the peak
COLUMNS = ("frag_pars", "frag_one", "frag_top", "frag_cut")
N_CODES = 4
MAX_SPEC = 8                                # the query's spectra, as the encoder reads them
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def pieces(smiles, atoms: bool = False) -> fragtree.Fragments:
    """The pieces of a structure (casmi26.fragtree, at most DEPTH cleavages); empty when it cannot be read. With
    `atoms`, also the atoms of every piece and the structure's graph (what casmi26.zero.sim reads): the same pieces."""
    try:
        if not isinstance(smiles, str):
            return fragtree.EMPTY
        return fragtree.fragments(smiles, DEPTH, 20000, True) if atoms else fragtree.fragments(smiles, DEPTH)
    except Exception:  # noqa: BLE001  (a structure RDKit reads and the fragmenter does not: no pieces, no evidence)
        return fragtree.EMPTY


def mass_of(fr: fragtree.Fragments) -> float:
    """The monoisotopic mass of the structure the pieces come from (NaN for none)."""
    return float(fr.whole @ fragtree.EL_MASS) if len(fr) else float("nan")


def polarity_of(adduct: int) -> int:
    return -1 if ADDUCTS[int(adduct)].endswith("-") else 1


def codes(frs: list, mz: np.ndarray, adduct: int) -> np.ndarray:
    """[candidates, peaks] uint8: how each candidate explains each peak of one spectrum (adduct: its code in
    casmi26.zero.encdata.ADDUCTS)."""
    out = np.zeros((len(frs), len(mz)), np.uint8)
    if not len(frs) or not len(mz):
        return out
    ex = fragtree.explain(frs, np.asarray(mz, np.float64), polarity_of(adduct), ADDUCTS[int(adduct)], TOL_DA, 0.0, SHIFTS, max_depth=DEPTH)
    hit = np.isfinite(ex.depth)
    out[hit] = ex.depth[hit].astype(np.uint8) + 1
    return out


def spectra_of(data, rows: np.ndarray) -> list[tuple]:
    """(m/z, intensity, adduct code, precursor m/z) of spectra held as the encoder's cache holds them."""
    out = []
    for r in np.asarray(rows, np.int64):
        a, b = int(data.off[r]), int(data.off[r + 1])
        out.append((np.asarray(data.mz[a:b], np.float64), np.asarray(data.it[a:b], np.float64), int(data.row_adduct[r]), float(data.row_prec[r])))
    return out


def spectrum_codes(frs: list, spectra: list[tuple]) -> list:
    """For every spectrum of the query, [candidates, its peaks] uint8."""
    return [codes(frs, mz, adduct) for mz, _, adduct, _ in spectra]


def query_codes(frs: list, spectra: list[tuple], got: list | None = None) -> np.ndarray:
    """[candidates, every peak of the query's spectra in order] uint8 (codes, spectrum after spectrum)."""
    got = spectrum_codes(frs, spectra) if got is None else got
    return np.concatenate(got, 1) if got else np.zeros((len(frs), 0), np.uint8)


def columns(frs: list, spectra: list[tuple], got: list | None = None) -> np.ndarray:
    """[candidates, len(COLUMNS)] float32 for one query (COLUMNS, see the module's text). got: the codes of every
    spectrum when they are computed already (spectrum_codes)."""
    n = len(frs)
    acc, used = np.zeros((n, len(COLUMNS))), 0
    readable = np.array([len(f) > 0 for f in frs], bool)
    for k, (mz, it, adduct, prec) in enumerate(spectra):
        keep = mz < prec - BELOW if np.isfinite(prec) else np.ones(len(mz), bool)
        mz, it = mz[keep], np.maximum(it[keep], 0.0)
        if not len(mz) or it.sum() <= 0:
            continue
        c = codes(frs, mz, adduct) if got is None else got[k][:, keep]       # a peak's code does not depend on the others
        total = it.sum()
        top = np.argsort(-it, kind="stable")[:5]
        acc[:, 0] += (WEIGHT[c] * it).sum(1) / total
        acc[:, 1] += (((c == 1) | (c == 2)) * it).sum(1) / total
        acc[:, 2] += ((c[:, top] > 0) * it[top]).sum(1) / it[top].sum()
        acc[:, 3] += (CUTS[c] * it).sum(1) / total
        used += 1
    out = (acc / max(used, 1)).astype(np.float32)
    out[~readable] = np.nan
    if not used:
        out[:] = np.nan
    return out


def judged(frs: list, got: list, values: np.ndarray | None) -> np.ndarray:
    """[candidates] float32: the judge's score, the sum over every peak of the query of the value of the candidate's
    code there (values: [peaks, N_CODES] from casmi26.zero.judge.Scorer.values; got: spectrum_codes). NaN for a
    structure that cannot be read and for a query the judge gave no values."""
    out = np.full(len(frs), np.nan, np.float32)
    c = query_codes(frs, [], got)
    if values is None or not c.shape[1]:
        return out
    if len(values) != c.shape[1]:
        raise ValueError(f"the judge gave values for {len(values)} peaks, the query's spectra have {c.shape[1]}")
    readable = np.array([len(f) > 0 for f in frs], bool)
    out[readable] = values[np.arange(c.shape[1])[None, :], c[readable]].sum(1)
    return out


# ---- the bench: every candidate of every panel molecule -----------------------------------------------
def _start(cache, sim=None, threads: int = 0) -> None:
    from casmi26.zero.encoder import Data

    _STATE["data"] = Data(cache)
    _STATE["index"] = {m: i for i, m in enumerate(_STATE["data"].mols["mol"])}
    if sim:                                                 # the simulator reads every candidate: a model per worker
        import torch

        from casmi26.zero import sim as zsim

        if threads:
            torch.set_num_threads(threads)                  # a worker among many keeps to its core
        _STATE["sim"] = zsim.Scorer(sim)


def _one(job) -> tuple:
    mol, smiles = job
    t = time.perf_counter()
    try:
        data = _STATE["data"]
        i = _STATE["index"].get(mol)
        rows = data.query_rows(i, MAX_SPEC) if i is not None else np.zeros(0, np.int64)
        frs = [pieces(s, "sim" in _STATE) for s in smiles]
        spectra = spectra_of(data, rows)
        got = spectrum_codes(frs, spectra)
        cols = [columns(frs, spectra, got), np.array([mass_of(f) for f in frs], np.float64)]
        if "values" in _STATE:
            cols.append(judged(frs, got, _STATE["values"].get(mol)))
        if "sim" in _STATE:
            cols.append(_STATE["sim"].score(frs, spectra, data.row_energy[rows], data.row_inst[rows]))
        return mol, np.column_stack(cols), int(sum(len(f) for f in frs)), time.perf_counter() - t
    except Exception as err:  # noqa: BLE001  (a molecule that breaks loses its own values, not the bench's)
        return mol, f"{type(err).__name__}: {err}", 0, time.perf_counter() - t


def judge_values(ckpt, data, mols: list) -> tuple[dict, dict]:
    """({molecule: the judge's values of the peaks of its query}, the checkpoint's notes): one pass of the judge per
    molecule, before any candidate is looked at."""
    from casmi26.zero import judge as zjudge

    scorer = zjudge.Scorer(ckpt)
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    queries = [data.query_rows(index[m], MAX_SPEC) if m in index else np.zeros(0, np.int64) for m in mols]
    return dict(zip(mols, scorer.values(data, queries))), scorer.note


def run(cache, folds, lanes, out, procs: int = 1, limit: int = 0, judge=None, sim=None, more=()) -> dict:
    from casmi26.zero import bench

    start = time.time()
    lanes, out = Path(lanes), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel = bench.load_panel(folds)
    rows = pd.read_parquet(lanes / "lane_rows.parquet", columns=["mol", "key14", "smiles"])
    for path in more:                                       # the proposals of another lane (casmi26.zero.lane4's rows)
        extra = pd.read_parquet(path, columns=["mol", "key14", "smiles"])
        _log(f"{len(extra):,} more proposals from {path}", start)
        rows = pd.concat([rows, extra], ignore_index=True)
    rows = rows[rows["mol"].isin(panel.index())].drop_duplicates(["mol", "smiles"]).sort_values(["mol", "smiles"]).reset_index(drop=True)
    by_mol = {m: g for m, g in rows.groupby("mol", sort=True)}
    jobs = [(m, g["smiles"].tolist()) for m, g in by_mol.items()]
    if limit:
        jobs = jobs[:limit]
    _log(f"{len(rows):,} structures proposed for {len(by_mol):,} panel molecules", start)
    names = [*COLUMNS, "cand_mass"]
    note = None
    _STATE.clear()
    if judge:                                               # the judge speaks once per query, here; the workers sum
        from casmi26.zero.encoder import Data

        _STATE["values"], note = judge_values(judge, Data(cache), [m for m, _ in jobs])
        names.append("x")
        _log(f"the judge ({note.get('copy')} copy, step {note.get('step')}) read {len(jobs):,} queries", start)
    note_s = None
    if sim:
        from casmi26.zero import sim as zsim

        note_s = zsim.Scorer(sim).note                      # read here so that a checkpoint this code cannot read stops the job now
        names.append("s")
        _log(f"the simulator ({note_s.get('copy')} copy, step {note_s.get('step')}) scores every structure", start)
    parts, n_pieces, seconds, broken = [], 0, 0.0, []

    def keep(mol, cols, pcs, sec):
        nonlocal n_pieces, seconds
        g = by_mol[mol]
        if isinstance(cols, str):                                   # the molecule broke: its structures get no value
            broken.append(f"{mol}: {cols}")
            cols = np.full((len(g), len(names)), np.nan)
        part = pd.DataFrame({"mol": mol, "smiles": g["smiles"].to_numpy(), "key14": g["key14"].to_numpy()})
        for j, c in enumerate(names):
            part[c] = cols[:, j].astype(np.float64 if c == "cand_mass" else np.float32)
        parts.append(part)
        n_pieces, seconds = n_pieces + pcs, seconds + sec

    try:
        if procs > 1 and len(jobs) > 1:
            import multiprocessing as mp

            init = (str(cache), str(sim) if sim else None, 1)
            with mp.get_context("fork").Pool(procs, initializer=_start, initargs=init) as pool:              # the values go by the fork
                for n, result in enumerate(pool.imap_unordered(_one, jobs, chunksize=4), 1):
                    keep(*result)
                    if n % 500 == 0:
                        _log(f"{n:,} of {len(jobs):,} molecules", start)
        else:
            _start(str(cache), str(sim) if sim else None)
            for job in jobs:
                keep(*_one(job))
    finally:
        _STATE.clear()
    cols = ["mol", "smiles", "key14", *names]
    t = pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)
    t = t.sort_values(["mol", "smiles"], kind="stable").reset_index(drop=True)
    t.to_parquet(out / "frag_rows.parquet", index=False)
    n = max(len(t), 1)
    if len(broken) > max(5, 0.02 * len(jobs)):
        raise RuntimeError(f"{len(broken):,} of {len(jobs):,} molecules broke; the first: " + " | ".join(broken[:3]))
    info = {"candidates": int(len(t)), "molecules": len(jobs), "no_value": int(t["frag_pars"].isna().sum()), "broken": len(broken),
            "broken_first": broken[:3],
            "pieces_per_candidate": round(n_pieces / n, 1), "cpu_ms_per_candidate": round(1000 * seconds / n, 2),
            "mean": {c: round(float(t[c].mean()), 4) if len(t) else float("nan") for c in COLUMNS}, "seconds": round(time.time() - start, 1)}
    info["answer"] = _answer(t, panel)
    if judge:
        info["judge"] = {**(note or {}), "ckpt": str(judge), "with_value": round(float(t["x"].notna().mean()), 4) if len(t) else 0.0,
                         "answer": _answer(t, panel, "x")}
    if sim:
        info["sim"] = {**(note_s or {}), "ckpt": str(sim), "with_value": round(float(t["s"].notna().mean()), 4) if len(t) else 0.0,
                       "answer": _answer(t, panel, "s")}
    (out / "frag.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def _answer(t: pd.DataFrame, panel, by: str = "frag_pars") -> dict:
    """Where the answer stands among the candidates of its molecule by one column alone (a look, not a bench number:
    the lanes and the worlds are not told apart here)."""
    if not len(t):
        return {}
    key = {m: panel.file_keys[i] for m, i in panel.index().items()}
    y = np.fromiter((k in key.get(m, ()) for m, k in zip(t["mol"], t["key14"])), bool, len(t))
    t = t.assign(y=y)
    t = t[t[by].notna()]
    t = t[t.groupby("mol")["y"].transform("any") & (t.groupby("mol")["y"].transform("size") > 1)]     # something to stand among
    if not len(t):
        return {}
    rank = t.groupby("mol")[by].rank(ascending=False, method="average")                                # ties share their places
    pct = (rank - 1) / (t.groupby("mol")[by].transform("size") - 1)
    ans = t["y"].to_numpy()
    out = {"molecules": int(t.loc[ans, "mol"].nunique()), "answer_percentile": round(float(pct[ans].mean()), 4)}
    if by == "frag_pars":
        out.update(answer_pars=round(float(t.loc[ans, by].mean()), 4), others_pars=round(float(t.loc[~ans, by].mean()), 4))
    return out


def lines(info: dict) -> list[str]:
    a = info.get("answer") or {}
    out = [f"ZFRAG {info['candidates']:,} structures of {info['molecules']:,} panel molecules; {info['no_value']:,} without a value; "
           f"{info['pieces_per_candidate']} pieces and {info['cpu_ms_per_candidate']} ms of one core per candidate; {info['seconds']:.0f} s",
           "ZFRAG means: " + ", ".join(f"{c} {v:.3f}" for c, v in info["mean"].items())
           + (f" | the answer: frag_pars {a['answer_pars']:.3f} against {a['others_pars']:.3f} for the others; it stands at "
              f"{a['answer_percentile']:.1%} of its molecule's candidates from the top (50% = chance), over {a['molecules']:,} molecules "
              f"with more than one"
              if a else "")]
    if info.get("broken"):
        out.append(f"ZFRAG warning: {info['broken']:,} molecules broke and have no value; the first: " + " | ".join(info["broken_first"]))
    j = info.get("judge")
    if j:
        ja = j.get("answer") or {}
        out.append(f"ZFRAG judge ({j.get('copy')} copy, step {j.get('step')}): {j['with_value']:.1%} of the structures have its score"
                   + (f"; by it alone the answer stands at {ja['answer_percentile']:.1%} of its molecule's candidates from the top "
                      f"(frag_pars: {a.get('answer_percentile', float('nan')):.1%}; 50% = chance)" if ja else ""))
    s = info.get("sim")
    if s:
        sa = s.get("answer") or {}
        out.append(f"ZFRAG simulator ({s.get('copy')} copy, step {s.get('step')}): {s['with_value']:.1%} of the structures have its score"
                   + (f"; by it alone the answer stands at {sa['answer_percentile']:.1%} of its molecule's candidates from the top "
                      f"(frag_pars: {a.get('answer_percentile', float('nan')):.1%}; 50% = chance)" if sa else ""))
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge", default=None, help="a checkpoint of casmi26.zero.judge (the fold copy on the bench): adds the column x")
    ap.add_argument("--sim", default=None, help="a checkpoint of casmi26.zero.sim (the fold copy on the bench): adds the column s")
    ap.add_argument("--more", action="append", default=[], help="another file of proposals (mol, key14, smiles), as lane4_rows.parquet")
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.lanes, a.out, a.procs, a.limit, a.judge, a.sim, tuple(a.more))


if __name__ == "__main__":
    cli()
