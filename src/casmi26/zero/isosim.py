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

The step iso of casmi26.zero.after (rerank) does this on the lists for Kaggle with the similarity of the simulators
named (--iso glacier, iceberg, s or a combination like glacier+iceberg), which casmi26.zero.infer computes for the
candidates of the set K from their stores (--sim glacier=STORE: cluster/zero_pub.sh, the datasets casmi26-zero-glacier
and casmi26-zero-iceberg; s is the table's own column): KEEP 1 and W 5 by default, the lab's choice for GLACIER on the
run e6s3x (gold +0.0167, silver +0.0056 on the board as the bench measures it; our simulator S3 lost gold).

  python -m casmi26.zero.isosim lab --rank RANK --folds FOLDS --lanes BENCH --out OUT --sim NAME=FILE:COL [--sim s=table:s]
                                    [--docs docs.parquet] [--procs N]
--sim       a simulator, once each: the column COL of a file (mol, key14 or key, COL) or of the table of Phase 1; each
            alone and every combination of two or more is measured (--col/--rows/--also: the older way to name two).
  python -m casmi26.zero.isosim structs --rank RANK --out FOLDER [--pub-structs structs.tsv] [--lists submission.csv]
            the structures ICEBERG must predict for the lab (FOLDER/structs.tsv, as casmi26.zero.pub list writes it).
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
SHIP_COL, SHIP_W, SHIP_KEEP = "g_glacier", 5.0, 1   # the step iso of casmi26.zero.after: GLACIER's similarity, W 5, the first place kept
SOURCES = ("glacier", "iceberg", "s")            # the simulators the step iso reads (column_of), in the order they are named
SHIP_SOURCES = "glacier"
FLOOR = 0.05                  # a file's column counts in a set where at least this share of the candidates has a value (values_of)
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


def column_of(source: str) -> str:
    """The column of the lists a simulator of the step iso is read from: glacier -> g_glacier, iceberg -> g_iceberg (their
    stores, casmi26.zero.infer), s -> s (our simulator S3, a column of the table)."""
    if source not in SOURCES:
        raise ValueError(f"the step iso reads {', '.join(SOURCES)} (like glacier or glacier+s), not {source}")
    return "s" if source == "s" else f"g_{source}"


def sources(text) -> tuple:
    """'glacier+iceberg+s' -> ('glacier', 'iceberg', 's') in that order, each once ('' or None: GLACIER alone)."""
    got = {x.strip() for x in str(text or SHIP_SOURCES).replace(",", "+").split("+") if x.strip()}
    for x in got:
        column_of(x)
    return tuple(x for x in SOURCES if x in got)


def rerank(lists: dict, cols=(SHIP_COL,), w: float = SHIP_W, keep: int = SHIP_KEEP) -> tuple[dict, dict]:
    """The step iso of casmi26.zero.after: every list ({molecule: frame with smiles and the columns cols}) with the
    isomers of its first candidate, past the first `keep` places, ordered again inside their places (order): with
    several columns, by the mean of their z-scores where they have a value. A list without a value stays as it was."""
    cols = (cols,) if isinstance(cols, str) else tuple(cols)
    missing = [c for c in cols if lists and not any(c in f.columns for f in lists.values())]
    if missing:
        raise KeyError(f"the lists have no column {', '.join(missing)}: the simulator's similarity was not computed "
                       "(casmi26.zero.infer: its store, or S3 in the pack)")
    n = {"lists": len(lists), "with_value": 0, "changed": 0, "second_changed": 0, "weight": w, "keep": keep, "columns": list(cols)}
    out, seen = dict(lists), {}
    for i, f in lists.items():
        if len(f) <= keep + 1:
            continue
        v = np.column_stack([f[c].to_numpy(np.float64) if c in f.columns else np.full(len(f), np.nan) for c in cols])
        if not np.isfinite(v).any():
            continue
        n["with_value"] += 1
        form = []
        for smi in f["smiles"]:
            if smi not in seen:
                seen[smi] = _formula(smi)
            form.append(seen[smi])
        o = order(np.array(form, dtype=object), v[:, 0] if v.shape[1] == 1 else v, w, keep, iso=True)
        if (o != np.arange(len(f))).any():
            out[i] = f.iloc[o]
            n["changed"] += 1
            n["second_changed"] += int(o[keep] != keep)
    return out, n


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
        f["set"] = s.kind
        frames.append(f[np.isfinite(f["final"])])
    rows = pd.concat(frames, ignore_index=True).sort_values(["mol", "world", "final"], ascending=[True, True, False], kind="stable")
    return rows[rows.groupby(["mol", "world"], sort=False).cumcount() < rank.SHORT].reset_index(drop=True)


def values_of(sets: dict, kinds, col: str, rows=None, dropped: dict | None = None) -> dict:
    """The simulator's value of every candidate of every set: the table's column col, or the file rows' (mol, key14 or
    key, col). A file is of the sets it was asked for: in a set where under FLOOR of the candidates have a value, the
    few that do are the same molecule's candidates of another world (the answer itself, asked for where the known
    structures hold it), and a value only the answer has would tell it from the rest. There the column is left empty;
    dropped, when given, takes {set: the share that had a value}."""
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
        share = float(np.isfinite(out[k]).mean()) if len(out[k]) else 0.0
        if 0.0 < share < FLOOR:
            out[k] = np.full(len(out[k]), np.nan)
            if dropped is not None:
                dropped[k] = share
            print(f"ZISOSIM note: the column {col} of {rows} has a value for {share:.2%} of the candidates of the set {k}: the file was not "
                  "asked for that set, and the few it knows there are the answers themselves. Left empty in that set", flush=True)
    return out


def parse_sims(specs) -> dict:
    """'glacier=FILE:g' (a file's column) or 's=table:s' (the table's) -> {name: (file or None, column)}."""
    out = {}
    for spec in specs or []:
        name, _, where = str(spec).partition("=")
        path, _, col = where.rpartition(":")
        if not name or not col or not path or not name.replace("_", "").isalnum():
            raise SystemExit(f"ZISOSIM FAILED: --sim NAME=FILE:COLUMN or NAME=table:COLUMN, not {spec!r}")
        if name in out:
            raise SystemExit(f"ZISOSIM FAILED: --sim names {name} twice")
        out[name] = (None if path == "table" else path, col)
    return out


def listing(rank_dir, docs=None, procs: int = 1, sims=None, start: float | None = None) -> tuple:
    """The lists the lab reads: every candidate's chance with the evidence the lists for Kaggle take (mass 1, docs 0.2,
    np 1), the first rank.SHORT of every list with their formulas, a column v_NAME per simulator of sims ({name: (file
    or None, column)}) and the set. Gives (t, sets, kinds, the lists, what each simulator found, docs read or not)."""
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid, gate, nplike, rank

    start = time.time() if start is None else start
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    temp = {k: float(kag[k]["temperature"] or 1.0) for k in kinds}
    prior = {k: float(kag["priors"][k]) for k in kinds}
    base = {k: np.asarray(scores[k][kag[k]["by"]], np.float64) / temp[k] for k in kinds}
    cut = np.r_[0, np.cumsum([len(sets[k].t) for k in kinds])]
    groups = {k: np.repeat(np.arange(len(sets[k].sizes)), sets[k].sizes) for k in kinds}
    sims = sims or {}
    value = {n: values_of(sets, kinds, col, path) for n, (path, col) in sims.items()}
    found = {n: {k: round(float(np.isfinite(value[n][k]).mean()), 4) for k in kinds} for n in sims}
    for n, (path, col) in sims.items():
        _log(f"the simulator {n}: the column {col} of {path or 'the table of Phase 1'}; known for "
             + ", ".join(f"{k} {v:.1%}" for k, v in found[n].items()), start)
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
        parts.append((s, lp + mass[cut[j]:cut[j + 1]], {n: value[n][k] for n in sims}))
    wide = short(parts)
    wide["formula"] = formulas(wide["smiles"].to_numpy(dtype=object), procs)
    return t, sets, kinds, wide, found, bool(pops)


def first(wide: pd.DataFrame, depth: int = DEPTH) -> pd.DataFrame:
    return wide[wide.groupby(["mol", "world"], sort=False).cumcount() < depth].reset_index(drop=True)


def structs(rank_dir, out, docs=None, procs: int = 1, pub_structs=None, lists=(), seed: int = 0) -> dict:
    """The structures a slow simulator (ICEBERG) must predict for the step iso: the candidates of the set K that are
    isomers of their list's first at the places 2-25 of the lab's lists, then the structures of the lists of the
    visible test (submission files: molecule_id, smiles joined by ';'). OUT/structs.tsv (sid, key, smiles), as
    casmi26.zero.pub list writes it; a structure GLACIER's list holds (pub_structs) is drawn as it drew it."""
    from rdkit import Chem, RDLogger

    from casmi26.zero import lanes

    RDLogger.DisableLog("rdApp.*")
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _, _, _, wide, _, _ = listing(rank_dir, docs, procs, start=start)
    listed = first(wide)
    cut = bounds(listed)
    pos = np.arange(len(listed)) - np.repeat(cut[:-1], np.diff(cut))
    f0 = np.repeat(listed["formula"].to_numpy(dtype=object)[cut[:-1]], np.diff(cut))
    iso = (pos >= 1) & (listed["set"].to_numpy(dtype=object) == "K") & listed["formula"].notna().to_numpy() & (listed["formula"].to_numpy(dtype=object) == f0)
    rows = listed[iso]
    key = lanes._keys(rows["key14"].to_numpy(dtype=object), rows["smiles"].to_numpy(dtype=object))
    frame = pd.DataFrame({"key": key, "smiles": rows["smiles"].to_numpy(dtype=object), "from": "bench"}).drop_duplicates("key")
    frame = frame.iloc[np.random.default_rng(seed).permutation(len(frame))]
    test, n_lists = [], 0
    for path in lists:
        sub = pd.read_csv(path)
        n_lists += 1
        for text in sub["smiles"].astype(str):
            for smi in text.split(";"):
                smi = smi.strip()
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is None:
                    continue
                k = Chem.MolToInchiKey(mol)[:14]
                if k:
                    test.append((k, smi))
    if test:
        frame = pd.concat([frame, pd.DataFrame(test, columns=["key", "smiles"]).assign(**{"from": "test"}).drop_duplicates("key")], ignore_index=True)
    frame = frame.drop_duplicates("key", keep="first").reset_index(drop=True)
    drawn = 0
    if pub_structs and Path(pub_structs).exists():           # the same drawing as GLACIER's list (the parent)
        pub = pd.read_csv(pub_structs, sep="\t", dtype={"key": str, "smiles": str}, keep_default_na=False).drop_duplicates("key")
        at = dict(zip(pub["key"], pub["smiles"]))
        mapped = frame["key"].map(at)
        drawn = int(mapped.notna().sum())
        frame["smiles"] = mapped.fillna(frame["smiles"])
    frame = frame[frame["smiles"].astype(str).str.len() > 0]
    frame = frame[~frame["smiles"].astype(str).str.contains(r"[\t\n\r]")].reset_index(drop=True)
    frame.insert(0, "sid", np.arange(len(frame), dtype=np.int64))
    frame[["sid", "key", "smiles"]].to_csv(out / "structs.tsv", sep="\t", index=False)
    info = {"structures": len(frame), "of_the_bench": int((frame["from"] == "bench").sum()), "of_the_test_lists": int((frame["from"] == "test").sum()),
            "lists_files": n_lists, "drawn_as_glacier": drawn, "rank": str(rank_dir), "seconds": round(time.time() - start, 1)}
    (out / "structs.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"ZISOSIM structures to predict: {info['structures']:,} ({info['of_the_bench']:,} isomers of the bench's lists at the places 2-{DEPTH}, "
          f"{info['of_the_test_lists']:,} more of {n_lists} lists of the visible test); {drawn:,} drawn as GLACIER's list draws them -> {out / 'structs.tsv'}",
          flush=True)
    return info


def lab(rank_dir, folds, lanes, out, sims: dict, docs=None, procs: int = 1, weights=WEIGHTS, keep1=(3.0, 5.0, 8.0), keep2=(3.0, 5.0)) -> dict:
    """sims: {name: (file or None, column)}, one or more: each alone and every combination of two or more."""
    from itertools import combinations

    from casmi26.zero import evid, rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not sims:
        raise SystemExit("ZISOSIM FAILED: no simulator to read (--sim NAME=FILE:COLUMN or NAME=table:COLUMN)")
    names = list(sims)
    t, _, kinds, wide, found, with_docs = listing(rank_dir, docs, procs, sims, start)
    judge = rank.Judge(folds, lanes, t, procs)
    listed = first(wide)
    _log(f"the lists: {len(bounds(listed)) - 1:,}, {len(listed):,} rows in their first {DEPTH}; formulas read for "
         f"{listed['formula'].notna().mean():.1%}", start)

    res = {"rank": str(rank_dir), "sims": {n: list(v) for n, v in sims.items()}, "found": found, "kinds": kinds, "variants": {}, "moved": {}, "stats": {}}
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
    said("shipped evidence (mass 1, np 1" + (", docs 0.2)" if with_docs else ", no docs table)"), ref)
    groups_of = {n: (f"v_{n}",) for n in names}
    for size in range(2, len(names) + 1):
        for combo in combinations(names, size):
            groups_of["+".join(combo)] = tuple(f"v_{n}" for n in combo)
    for label, cols in groups_of.items():
        for keep, ws in ((1, keep1), (KEEP, keep2)):
            for w in ws:
                r, moved = reorder(listed, w, keep, iso=True, cols=cols)
                said(f"{label}: isomers {keep + 1}-{DEPTH}, W {w:g}" + (" (keep 1)" if keep == 1 else ""), judge(r), moved)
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
    lb.add_argument("--sim", action="append", default=[], help="NAME=FILE:COLUMN or NAME=table:COLUMN, once per simulator")
    lb.add_argument("--col", default=None)
    lb.add_argument("--rows", default=None)
    lb.add_argument("--also", default=None)
    lb.add_argument("--docs", default=None)
    lb.add_argument("--procs", type=int, default=1)
    st = sub.add_parser("structs")
    st.add_argument("--rank", required=True)
    st.add_argument("--out", required=True)
    st.add_argument("--docs", default=None)
    st.add_argument("--pub-structs", default=None)
    st.add_argument("--lists", action="append", default=[])
    st.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.what == "structs":
        structs(a.rank, a.out, a.docs, a.procs, a.pub_structs, a.lists)
        return
    sims = parse_sims(a.sim)
    if a.col or a.rows:                                       # the older way: --col [--rows FILE] [--also COL]
        col = a.col or "s"
        sims = {col: (a.rows, col), **sims}
    if a.also:
        sims[a.also] = (None, a.also)
    lab(a.rank, a.folds, a.lanes, a.out, sims or {"s": (None, "s")}, a.docs, a.procs)


if __name__ == "__main__":
    main()
