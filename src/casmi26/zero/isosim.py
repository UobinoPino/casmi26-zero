"""After the ranker: the isomers of a list put in order again by how well a simulator's spectrum fits the query.

Two candidates of the same formula have the same mass: the mass, the documentation and the NP-likeness hardly tell
them apart, the fragmentation does. This step leaves the ranker alone and touches only its list: in every list, the
candidates at the places KEEP+1 to 25 that have the formula of the first candidate keep their places as a block, and
inside the block they are ordered again by

  -place + W x z      z: the candidate's similarity as a z-score among the block's (0 without one); with two
                      simulators, the mean of the two z-scores the candidate has

as the public notebooks do with FR 3-25 (casmi26.zero.fr325). The other candidates do not move. The similarity is a
simulator's: the column s of the table of Phase 1 (casmi26.zero.sim, our simulator, out of fold) or the values of a
file (mol, key14 or key, a column), like pub_rows.parquet of casmi26.zero.pubcol (GLACIER, the column g).

lab   what it is worth on the bench, on the files of Phase 1 (out of fold), on the list that takes the evidence the
      lists for Kaggle take (mass 1, docs 0.2, np 1), cut to its first 25 as the lists for Kaggle are when the steps
      after the gate read them: the weights W, KEEP 2 and 1, each simulator alone and, with --also, the two together;
      the same order on every candidate of the places 3-25 (not the isomers alone), and the list's first 50 instead
      of 25 (what the places 26-50 would add), for comparison. The lines start with ZISOSIM; first the statistics of
      the lists: how often the answer stands at the places 3-25, how often it is then an isomer of the first, and how
      often it has the best similarity of its block.

  python -m casmi26.zero.isosim lab --rank RANK --folds FOLDS --lanes BENCH --out OUT [--col s] [--rows FILE --col g]
                                    [--also s] [--docs docs.parquet] [--procs N]
--also COL  a second simulator: the column COL of the table of Phase 1, next to the first.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = 2
DEPTH = 25                    # the lists the steps after the gate read (casmi26.zero.infer.GUESSES)
WEIGHTS = (1.0, 3.0, 5.0, 8.0)
SHIPPED = {"mass": 1.0, "docs": 0.2, "np": 1.0}   # what the list of 0.478 weighs in (scripts/ship_zero.sh --mass 1 --docs 0.2 --np 1)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _formula(smiles) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def formulas(smiles, procs: int = 1) -> np.ndarray:
    """The formula of every SMILES (None where RDKit cannot read it), each distinct SMILES read once."""
    smiles = np.asarray(smiles, dtype=object)
    uniq = pd.unique(smiles)
    if procs > 1 and len(uniq) > 5000:
        with Pool(procs) as pool:
            got = pool.map(_formula, list(uniq), chunksize=2000)
    else:
        got = [_formula(s) for s in uniq]
    at = dict(zip(uniq, got))
    return np.array([at[s] for s in smiles], dtype=object)


def zscore(v) -> np.ndarray:
    """z-score over the finite values (a spread under 1e-8: 0); NaN stays NaN."""
    v = np.asarray(v, np.float64)
    z = np.full_like(v, np.nan)
    ok = np.isfinite(v)
    if ok.any():
        sd = float(v[ok].std())
        z[ok] = 0.0 if sd < 1e-8 else (v[ok] - v[ok].mean()) / sd
    return z


def order(formula, value, w: float, keep: int = KEEP, iso: bool = True) -> np.ndarray:
    """One list in its order -> the new order (positions into the list). The movable candidates are the places past
    `keep` (with the formula of the first, when iso); they keep their places as a block and are sorted inside it by
    -place + w z, ties by place. value: one per candidate, or one row per candidate with a column per simulator (z is
    then the mean of the z-scores a candidate has)."""
    n = len(value)
    idx = np.arange(n)
    if n <= keep + 1:
        return idx
    mov = idx >= keep
    if iso:
        f0 = formula[0]
        if f0 is None:
            return idx
        mov &= np.fromiter((f == f0 for f in formula), bool, n)
    m = np.flatnonzero(mov)
    if len(m) < 2:
        return idx
    v = np.asarray(value, np.float64).reshape(n, -1)[m]
    zs = np.column_stack([zscore(v[:, c]) for c in range(v.shape[1])])
    have = np.isfinite(zs).sum(axis=1)
    z = np.where(have > 0, np.nansum(zs, axis=1) / np.maximum(have, 1), 0.0)
    key = -(m + 1.0) + w * z
    out = idx.copy()
    out[m] = m[np.lexsort((m, -key))]
    return out


def bounds(rows: pd.DataFrame) -> np.ndarray:
    """The starts of the lists (mol, world) of rows sorted by them, and the end."""
    if not len(rows):
        return np.zeros(1, np.int64)
    a, b = rows["mol"].to_numpy(dtype=object), rows["world"].to_numpy(dtype=object)
    new = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
    return np.r_[np.flatnonzero(new), len(rows)]


def reorder(rows: pd.DataFrame, w: float, keep: int = KEEP, iso: bool = True, cols=("value",)) -> tuple[pd.DataFrame, dict]:
    """rows: lists sorted by (mol, world, final descending), with formula and the simulators' columns cols -> the same
    rows put in their new order, final rewritten so that the order holds; and what moved."""
    cut = bounds(rows)
    f = rows["formula"].to_numpy(dtype=object)
    v = rows[list(cols)].to_numpy(np.float64)
    take = np.arange(len(rows))
    changed = third = 0
    for a, b in pairwise(cut):
        o = order(f[a:b], v[a:b], w, keep, iso)
        if (o != np.arange(b - a)).any():
            changed += 1
            third += int(len(o) > keep and o[keep] != keep)
            take[a:b] = a + o
    out = rows.iloc[take].reset_index(drop=True)
    pos = np.arange(len(out)) - np.repeat(cut[:-1], np.diff(cut))
    out["final"] = -pos.astype(np.float64)
    return out, {"lists": int(len(cut) - 1), "changed": changed, "third_changed": third}


def stats(rows: pd.DataFrame, keep: int = KEEP, col: str = "value") -> dict:
    """On the lists before any order: per role, how often the answer is at the places keep+1 to 25, how often it is then
    an isomer of the first, how often it has the best value of its block, and the block's mean size."""
    cut = bounds(rows)
    f = rows["formula"].to_numpy(dtype=object)
    v = rows[col].to_numpy(np.float64)
    y = rows["y"].to_numpy(bool)
    role = rows["role"].to_numpy(dtype=object)
    acc: dict = {}
    for a, b in pairwise(cut):
        r = acc.setdefault(role[a], {"lists": 0, "answer_listed": 0, "answer_later": 0, "answer_isomer": 0, "answer_with_value": 0,
                                     "answer_best": 0, "block": 0})
        r["lists"] += 1
        hit = np.flatnonzero(y[a:b])
        f0 = f[a]
        block = [j for j in range(keep, b - a) if f0 is not None and f[a + j] == f0]
        r["block"] += len(block)
        if not len(hit):
            continue
        r["answer_listed"] += 1
        j = int(hit[0])
        if j < keep:
            continue
        r["answer_later"] += 1
        if j not in block:
            continue
        r["answer_isomer"] += 1
        vals = v[a + np.array(block)]
        if np.isfinite(v[a + j]):
            r["answer_with_value"] += 1
            r["answer_best"] += int(v[a + j] >= np.nanmax(vals))
    for r in acc.values():
        r["block"] = round(r["block"] / max(r["lists"], 1), 2)
    return acc


def short(parts: list, cols=("mol", "world", "lane", "key14", "smiles")) -> pd.DataFrame:
    """parts: (Sets, the value a candidate is listed by, {name: a simulator's value}) -> the first rank.SHORT of every
    list, with the answer flag, the role and a column v_name per simulator."""
    from casmi26.zero import rank

    frames = []
    for s, final, values in parts:
        f = s.t[list(cols)].copy()
        f["final"] = np.asarray(final, np.float64)
        for name, value in values.items():
            f[f"v_{name}"] = np.asarray(value, np.float64)
        f["y"] = s.y > 0
        f["role"] = np.repeat(s.role, s.sizes)
        frames.append(f[np.isfinite(f["final"])])
    rows = pd.concat(frames, ignore_index=True).sort_values(["mol", "world", "final"], ascending=[True, True, False], kind="stable")
    return rows[rows.groupby(["mol", "world"], sort=False).cumcount() < rank.SHORT].reset_index(drop=True)


def values_of(sets: dict, kinds, col: str, rows=None) -> dict:
    """The simulator's value of every candidate of every set: the table's column col, or the file rows' (mol, key14 or
    key, col)."""
    from casmi26.zero import lanes

    out = {}
    if rows is None:
        for k in kinds:
            if col not in sets[k].t.columns:
                raise SystemExit(f"ZISOSIM FAILED: the table of Phase 1 has no column {col} (a run of zero_rank.sh with a simulator has s)")
            out[k] = sets[k].t[col].to_numpy(np.float64)
        return out
    ev = pd.read_parquet(rows)
    if col not in ev.columns:
        raise SystemExit(f"ZISOSIM FAILED: {rows} has no column {col} (it has {', '.join(ev.columns)})")
    by = "key14" if "key14" in ev.columns else "key"
    ev = ev.drop_duplicates(["mol", by]).set_index(["mol", by])[col]
    for k in kinds:
        t = sets[k].t
        key = t["key14"].to_numpy(dtype=object) if by == "key14" else lanes._keys(t["key14"].to_numpy(dtype=object), t["smiles"].to_numpy(dtype=object))
        idx = pd.MultiIndex.from_arrays([t["mol"].to_numpy(dtype=object), np.asarray(key, dtype=object)])
        out[k] = ev.reindex(idx).to_numpy(np.float64)
    return out


def lab(rank_dir, folds, lanes, out, col: str = "s", rows=None, docs=None, procs: int = 1, weights=WEIGHTS, also=None) -> dict:
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid, gate, nplike, rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    judge = rank.Judge(folds, lanes, t, procs)
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    temp = {k: float(kag[k]["temperature"] or 1.0) for k in kinds}
    prior = {k: float(kag["priors"][k]) for k in kinds}
    base = {k: np.asarray(scores[k][kag[k]["by"]], np.float64) / temp[k] for k in kinds}
    cut = np.r_[0, np.cumsum([len(sets[k].t) for k in kinds])]
    groups = {k: np.repeat(np.arange(len(sets[k].sizes)), sets[k].sizes) for k in kinds}
    if also is not None and also == col and rows is None:
        raise SystemExit(f"ZISOSIM FAILED: --also {also} is the first simulator again")
    names = [col] + ([also] if also is not None else [])
    value = {col: values_of(sets, kinds, col, rows)}
    source = {col: f"the column {col} of {rows}" if rows else f"the column {col} of the table of Phase 1"}
    if also is not None:
        value[also] = values_of(sets, kinds, also)
        source[also] = f"the column {also} of the table of Phase 1"
    found = {n: {k: round(float(np.isfinite(value[n][k]).mean()), 4) for k in kinds} for n in names}
    for n in names:
        _log(f"the simulator {n}: {source[n]}; known for " + ", ".join(f"{k} {v:.1%}" for k, v in found[n].items()), start)

    # the evidence the lists for Kaggle take: mass, docs, np (as casmi26.zero.isdb.lab)
    whole = pd.concat([sets[k].t[["mol", "world"]].assign(ppm=evid.ppm_of(sets[k].t)) for k in kinds], ignore_index=True)
    group = (whole["mol"].astype(str) + whole["world"].astype(str)).to_numpy()
    mass = SHIPPED["mass"] * evid.evidence(group, whole["ppm"].to_numpy(np.float64), evid.MU, evid.SIGMA, evid.EPS)
    nat = {k: nplike.evidence(nplike.scores(sets[k].t["smiles"].to_numpy(dtype=object), procs), groups[k]) for k in kinds}
    pops = {}
    if docs:
        q = t["q_mass"].to_numpy(np.float64)
        d = zdocs.read(docs, np.unique(q[np.isfinite(q)]), evid.DOCS_PPM)
        pops = {k: zdocs.of(d, sets[k].t["key14"].to_numpy(dtype=object)) for k in kinds if k in evid.DOCS_KINDS}
    shipped = {k: SHIPPED["np"] * nat[k] + (SHIPPED["docs"] * pops[k] if k in pops else 0.0) for k in kinds}
    parts = []
    for j, k in enumerate(kinds):
        s = sets[k]
        lp = np.log(prior[k]) + np.log(np.maximum(rank.softmax(base[k] + shipped[k], s.starts, s.sizes), 1e-300))
        parts.append((s, lp + mass[cut[j]:cut[j + 1]], {n: value[n][k] for n in names}))
    wide = short(parts)
    wide["formula"] = formulas(wide["smiles"].to_numpy(dtype=object), procs)
    listed = wide[wide.groupby(["mol", "world"], sort=False).cumcount() < DEPTH].reset_index(drop=True)
    _log(f"the lists: {len(bounds(listed)) - 1:,}, {len(listed):,} rows in their first {DEPTH}; formulas read for "
         f"{listed['formula'].notna().mean():.1%}", start)

    res = {"rank": str(rank_dir), "source": source, "found": found, "kinds": kinds, "variants": {}, "moved": {}, "stats": {}}
    for n in names:
        for keep in (KEEP, 1):
            res["stats"][f"{n}, keep {keep}"] = st = stats(listed, keep, f"v_{n}")
            for role in ("gold", "silver", "bronze"):
                r = st.get(role)
                if not r or not r["answer_later"]:
                    continue
                print(f"ZISOSIM {n}, {role}, places {keep + 1}-{DEPTH}: of {r['lists']:,} lists the answer is listed in {r['answer_listed']:,}, at the places "
                      f"{keep + 1}-{DEPTH} in {r['answer_later']:,}; there it is an isomer of the first in {r['answer_isomer']:,} "
                      f"({r['answer_isomer'] / r['answer_later']:.1%}), with a value in {r['answer_with_value']:,}, with its block's best "
                      f"value in {r['answer_best']:,}" + (f" ({r['answer_best'] / r['answer_with_value']:.1%})" if r["answer_with_value"] else "")
                      + f"; isomers of the first at those places: {r['block']} a list", flush=True)

    ref = judge(listed)

    def said(name, r, moved=None) -> None:
        res["variants"][name] = {"worlds": {w: {role: v["mrr"] for role, v in d.items()} for w, d in r["worlds"].items()}, "board": r["board"]}
        if moved is not None:
            res["moved"][name] = moved
        text = evid.line(name, r, None if r is ref else ref).replace("ZEVID", "ZISOSIM", 1)
        if moved is not None:
            text += f" | {moved['changed']:,} of {moved['lists']:,} lists changed, the place {KEEP + 1 if 'keep 1' not in name else 2} in {moved['third_changed']:,}"
        print(text, flush=True)

    print("ZISOSIM MRR@25 out of fold by role and world, then (>) the board; at the end of a line, what it changes on the board "
          "against the shipped list", flush=True)
    said("shipped evidence (mass 1, np 1" + (", docs 0.2)" if pops else ", no docs table)"), ref)
    groups_of = {n: (f"v_{n}",) for n in names}
    if also is not None:
        groups_of[f"{col}+{also}"] = tuple(f"v_{n}" for n in names)
    for label, cols in groups_of.items():
        for keep in (KEEP, 1):
            for w in weights:
                r, moved = reorder(listed, w, keep, iso=True, cols=cols)
                said(f"{label}: isomers {keep + 1}-{DEPTH}, W {w:g}" + (" (keep 1)" if keep == 1 else ""), judge(r), moved)
    first = (f"v_{col}",)
    r, moved = reorder(listed, 3.0, KEEP, iso=False, cols=first)
    said(f"{col}: every candidate {KEEP + 1}-{DEPTH}, W 3", judge(r), moved)
    r, moved = reorder(wide, 3.0, 1, iso=True, cols=first)
    said(f"{col}: isomers 2-50, W 3 (keep 1), first 50", judge(r), moved)
    res["seconds"] = round(time.time() - start, 1)
    (out / "isosim_lab.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"ZISOSIM done: {out / 'isosim_lab.json'}", flush=True)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    lb = sub.add_parser("lab")
    lb.add_argument("--rank", required=True)
    lb.add_argument("--folds", required=True)
    lb.add_argument("--lanes", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--col", default="s")
    lb.add_argument("--rows", default=None)
    lb.add_argument("--also", default=None)
    lb.add_argument("--docs", default=None)
    lb.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    lab(a.rank, a.folds, a.lanes, a.out, a.col, a.rows, a.docs, a.procs, also=a.also)


if __name__ == "__main__":
    main()
