"""Hard negatives: for every molecule of the training file, structures of its own mass window that are not it.

A model that judges candidates learns from the candidates it is shown. These are the ones a query of the test meets:
  near   the structures of the PubChem window (+-10 ppm of the molecule's mass) most alike to the molecule (Tanimoto
         of the pipeline's fingerprint, casmi26.zero.fp): what is left to tell apart when the spectrum is read well
  soft   structures of the window drawn with a chance that grows with their likeness (exp(likeness / 0.1)): the
         middle ground, what stands at the top when the spectrum is read half right
  iso    structures of the window drawn at random among those with the molecule's own mass to a tenth of a mDa, that
         is with its formula: its isomers
  known  known structures of the window drawn at random (the training file's other molecules and COCONUT): the
         population of the set K
Never among them: a structure of the molecule itself (its InChIKey first blocks), a structure with the fingerprint of
one of them (another drawing of it) and, from PubChem, any structure the training file holds: those come as `known`,
where the split says which the fold copy of a model may not see. `blocked` marks them: the panel, its margin, and
whatever has the fingerprint of one of their structures.
Not caught: a tautomer of the molecule that PubChem files under another key and RDKit draws with another fingerprint.
The judge reads the masses of a structure's pieces, which two tautomers share to a hydrogen, so for it the pair costs a
tie; a model that reads fingerprints should check the metric key of the same-mass negatives first.

    python -m casmi26.zero.mine --folds SPLIT --pubchem pubchem_smiles.parquet --out OUT [--coconut coconut.parquet]
        [--near 8] [--soft 8] [--iso 8] [--known 8] [--procs 28] [--limit N]
Writes OUT/neg.parquet (mol, kind, smiles, key14, sim, same, blocked: the negatives of every molecule, the most alike
first inside a kind), OUT/neg_mols.parquet (per molecule: the structures of its PubChem window, how many with its mass,
its negatives by kind) and OUT/mine.json. The log ends with the lines to read (ZMINE).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi26.zero import fp as zfp

KINDS = {1: "near", 2: "soft", 3: "iso", 4: "known"}
PPM = 10.0
TAU = 0.1                     # of the soft draw: one tenth of likeness multiplies the chance by e
SCHEMA = "zero-mine-1"
_POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)
_S: dict = {}                 # what the workers read (set before the pool forks)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def same_mass(mass) -> np.ndarray:
    """How far two masses of one formula can stand apart in the tables (PubChem's is kept in single precision)."""
    return 1e-5 + 3e-7 * np.asarray(mass, np.float64)


def ones(fps: np.ndarray) -> np.ndarray:
    """Bits set in every row of packed fingerprints [n, 512]."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(np.ascontiguousarray(fps).view(np.uint64)).sum(-1).astype(np.int32)
    return _POP[fps].sum(-1)


def likeness(fps: np.ndarray, n_fps: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Tanimoto of packed fingerprints [n, 512] (n_fps: their bits set) to the nearest of a molecule's structures [k, 512]."""
    best = np.zeros(len(fps))
    for one in own:
        inter = ones(fps & one)
        best = np.maximum(best, inter / np.maximum(n_fps + int(ones(one[None])[0]) - inter, 1))
    return best


def molecules(folds) -> dict:
    """The training file's molecules by mass: the structure that stands for each (the one with the most spectra, as
    casmi26.zero.encdata), the fingerprints and keys of all its structures, its role."""
    st = pd.read_parquet(Path(folds) / "molecules.parquet",
                         columns=["mol", "inchikey14", "smiles", "parent", "mass", "n_spec", "role"])
    st = st[st["parent"].notna() & np.isfinite(st["mass"].to_numpy(np.float64))].reset_index(drop=True)
    fps, ok = zfp.packed_many(st["parent"].tolist())
    st = st[ok].reset_index(drop=True)
    fps = fps[ok]
    rep = st.sort_values(["mol", "n_spec", "inchikey14"], ascending=[True, False, True]).drop_duplicates("mol")
    rep = rep.sort_values(["mass", "mol"], kind="stable").reset_index(drop=True)
    at = {m: i for i, m in enumerate(rep["mol"])}
    owner = st["mol"].map(at).to_numpy(np.int64)
    order = np.argsort(owner, kind="stable")
    off = np.zeros(len(rep) + 1, np.int64)
    np.cumsum(np.bincount(owner, minlength=len(rep)), out=off[1:])
    return {"mol": rep["mol"].to_numpy(dtype=object), "mass": rep["mass"].to_numpy(np.float64), "smiles": rep["smiles"].to_numpy(dtype=object),
            "role": rep["role"].to_numpy(dtype=object), "fp": fps[order], "fp_off": off,
            "keys": [frozenset(k) for k in pd.Series(st["inchikey14"].to_numpy(dtype=object)[order]).groupby(owner[order], sort=True).agg(list)],
            "file_keys": pd.Index(st["inchikey14"].unique()), "role_of": dict(zip(rep["mol"], rep["role"])),
            "hidden": {r.tobytes() for r in fps[(st["role"] != "train").to_numpy()]}}


# ---- the PubChem window ---------------------------------------------------------------------------------
def _scan(task) -> tuple:
    """One stretch of row groups: for every molecule whose window reaches into a group, the rows of that group it may
    still pick from (enough of each kind for the choice to be the same as on the whole window)."""
    g0, g1 = task
    s = _S
    m, ppm, k_near, k_soft, k_iso = s["m"], s["ppm"], s["near"], s["soft"], s["iso"]
    mass_m = m["mass"]
    pf = pq.ParquetFile(s["pubchem"])
    names = pf.schema_arrow.names
    out = {k: [] for k in ("mol", "smiles", "key14", "sim", "same", "soft", "iso", "blocked")}
    count = {"mol": [], "window": [], "same": []}
    hidden = m["hidden"]
    n_fp = 0
    for g in range(g0, g1):
        a = int(np.searchsorted(mass_m, s["g_lo"][g] / (1 + ppm * 1e-6), side="left"))
        b = int(np.searchsorted(mass_m, s["g_hi"][g] / (1 - ppm * 1e-6), side="right"))
        if a >= b:
            continue
        t = pf.read_row_group(g, columns=[c for c in ("smiles", "key14", "mass") if c in names])
        mass = t.column("mass").to_numpy().astype(np.float64)
        order = np.argsort(mass, kind="stable")                                   # sorted already, in a table that is
        mass = mass[order]
        smiles = t.column("smiles").to_numpy(zero_copy_only=False).astype(object)[order]
        key = (t.column("key14").to_numpy(zero_copy_only=False).astype(object)[order] if "key14" in names
               else np.full(len(mass), None, dtype=object))
        lo = np.searchsorted(mass, mass_m[a:b] * (1 - ppm * 1e-6), "left")
        hi = np.searchsorted(mass, mass_m[a:b] * (1 + ppm * 1e-6), "right")
        cover = np.zeros(len(mass) + 1, np.int64)
        np.add.at(cover, lo, 1)
        np.add.at(cover, hi, -1)
        need = (np.cumsum(cover)[:-1] > 0) & ~pd.Index(key).isin(m["file_keys"])   # what the training file holds comes as `known`
        need &= ~(pd.Series(key).duplicated().to_numpy() & pd.notna(key))          # PubChem files every stereoisomer: one per key
        idx = np.flatnonzero(need)
        fps = np.zeros((len(mass), zfp.NBYTES), np.uint8)
        usable = np.zeros(len(mass), bool)
        if len(idx):
            fps[idx], usable[idx] = zfp.packed_many(smiles[idx].tolist())
            n_fp += len(idx)
        n_bits = ones(fps)
        rng = np.random.default_rng([s["seed"], g])
        for j in range(a, b):
            r0, r1 = int(lo[j - a]), int(hi[j - a])
            if r1 <= r0:
                continue
            near_mass = np.abs(mass[r0:r1] - mass_m[j]) <= same_mass(mass_m[j])
            count["mol"].append(j); count["window"].append(r1 - r0); count["same"].append(int(near_mass.sum()))
            sel = r0 + np.flatnonzero(usable[r0:r1])
            if not len(sel):
                continue
            sim = likeness(fps[sel], n_bits[sel], m["fp"][m["fp_off"][j] : m["fp_off"][j + 1]])
            keep = sim < 1.0 - 1e-9                                               # the same fingerprint: another drawing of it
            sel, sim = sel[keep], sim[keep]
            if not len(sel):
                continue
            same = near_mass[sel - r0]
            soft = sim / TAU + rng.gumbel(size=len(sel))                          # the highest win: a draw by exp(sim / TAU)
            iso = np.where(same, rng.random(len(sel)), np.inf)                    # the lowest win: a draw among the isomers
            pick = np.zeros(len(sel), bool)
            pick[_top(-sim, k_near)] = True
            pick[_top(-soft, k_near + k_soft)] = True
            first = _top(iso, k_near + k_soft + k_iso)
            pick[first[np.isfinite(iso[first])]] = True
            p = np.flatnonzero(pick)
            out["mol"].append(np.full(len(p), j, np.int64)); out["smiles"].append(smiles[sel[p]]); out["key14"].append(key[sel[p]])
            out["sim"].append(sim[p]); out["same"].append(same[p]); out["soft"].append(soft[p]); out["iso"].append(iso[p])
            out["blocked"].append(np.fromiter((fps[r].tobytes() in hidden for r in sel[p]), bool, len(p)))
    cat = np.concatenate
    rows = {k: (cat(v) if v else np.zeros(0, object if k in ("smiles", "key14") else np.float64)) for k, v in out.items()}
    return rows, {k: np.array(v, np.int64) for k, v in count.items()}, n_fp


def _top(x: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k lowest values (all of them when there are fewer)."""
    return np.argpartition(x, k - 1)[:k] if 0 < k < len(x) else np.arange(len(x)) if k > 0 else np.zeros(0, np.int64)


def choose(rows: pd.DataFrame, near: int, soft: int, iso: int) -> pd.DataFrame:
    """From what the stretches kept, the negatives of every molecule: the most alike, then a soft draw among the
    rest, then a draw among the isomers still left; one structure per InChIKey first block."""
    rows = rows.sort_values(["mol", "sim"], ascending=[True, False], kind="stable").drop_duplicates(["mol", "key14"])
    rows = rows.assign(kind=0)
    r = rows.groupby("mol", sort=False).cumcount()
    rows.loc[r < near, "kind"] = 1
    left = rows[rows["kind"] == 0].sort_values(["mol", "soft"], ascending=[True, False], kind="stable")
    rows.loc[left.index[(left.groupby("mol", sort=False).cumcount() < soft).to_numpy()], "kind"] = 2
    left = rows[(rows["kind"] == 0) & np.isfinite(rows["iso"])].sort_values(["mol", "iso"], kind="stable")
    rows.loc[left.index[(left.groupby("mol", sort=False).cumcount() < iso).to_numpy()], "kind"] = 3
    return rows[rows["kind"] > 0]


# ---- the known structures --------------------------------------------------------------------------------
def known_negatives(m: dict, folds, coconut, k: int, ppm: float, seed: int, procs: int = 1) -> pd.DataFrame:
    """k known structures of every molecule's window, at random: not the molecule's own, one per InChIKey first block."""
    from casmi26.zero import lanes

    t = lanes.known_table(folds, coconut, None, ppm, procs)
    role = m["role_of"]
    blocked = np.fromiter((role.get(x, "train") != "train" for x in t["mol"]), bool, len(t["mol"]))
    blocked |= np.fromiter((r.tobytes() in m["hidden"] for r in t["fp"]), bool, len(t["fp"]))
    n_bits = ones(t["fp"])
    rng = np.random.default_rng([seed, 4])
    out = {k_: [] for k_ in ("mol", "smiles", "key14", "sim", "same", "blocked")}
    for j in range(len(m["mass"])):
        lo, hi = np.searchsorted(t["mass"], [m["mass"][j] * (1 - ppm * 1e-6), m["mass"][j] * (1 + ppm * 1e-6)])
        if hi <= lo:
            continue
        sel = np.arange(lo, hi)
        sim = likeness(t["fp"][sel], n_bits[sel], m["fp"][m["fp_off"][j] : m["fp_off"][j + 1]])
        keep = (sim < 1.0 - 1e-9) & (t["mol"][sel] != m["mol"][j]) & ~pd.Index(t["key14"][sel]).isin(list(m["keys"][j]))
        sel, sim = sel[keep], sim[keep]
        if not len(sel):
            continue
        _, first = np.unique(t["key14"][sel].astype(str), return_index=True)
        first = rng.permutation(first)[:k]
        p = sel[first]
        out["mol"].append(np.full(len(p), j, np.int64)); out["smiles"].append(t["smiles"][p]); out["key14"].append(t["key14"][p])
        out["sim"].append(sim[first]); out["same"].append(np.abs(t["mass"][p] - m["mass"][j]) <= same_mass(m["mass"][j]))
        out["blocked"].append(blocked[p])
    cat = np.concatenate
    return pd.DataFrame({k_: (cat(v) if v else []) for k_, v in out.items()}).assign(kind=4)


# ---- the whole thing -------------------------------------------------------------------------------------
def run(folds, pubchem, out, coconut=None, near: int = 8, soft: int = 8, iso: int = 8, known: int = 8, ppm: float = PPM,
        procs: int = 1, limit: int = 0, seed: int = 0) -> dict:
    start = time.time()
    folds, out = Path(folds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = molecules(folds)
    if limit:                                             # a trial: the first molecules by mass
        m = {**m, **{k: v[:limit] for k, v in m.items() if k in ("mol", "mass", "smiles", "role", "keys")},
             "fp": m["fp"][: m["fp_off"][limit]], "fp_off": m["fp_off"][: limit + 1]}
    n = len(m["mass"])
    _log(f"{n:,} molecules of the training file with a structure and a mass, {len(m['fp']):,} structures", start)
    pf = pq.ParquetFile(pubchem)
    col = pf.schema_arrow.get_field_index("mass")
    stats = [pf.metadata.row_group(g).column(col).statistics for g in range(pf.metadata.num_row_groups)]
    if any(s is None or not s.has_min_max for s in stats):
        raise ValueError(f"{pubchem} has row groups without the range of their masses: is it the table of cluster/zero_db.sh?")
    g_lo, g_hi = np.array([s.min for s in stats], np.float64), np.array([s.max for s in stats], np.float64)
    reach = np.searchsorted(m["mass"], g_hi / (1 - ppm * 1e-6), "right") > np.searchsorted(m["mass"], g_lo / (1 + ppm * 1e-6), "left")
    groups = np.flatnonzero(reach)
    step = max(1, min(16, len(groups) // max(1, 4 * procs) or 1))
    tasks = []
    for i in range(0, len(groups), step):                 # stretches of neighbouring groups, each read once
        part = groups[i : i + step]
        cuts = np.flatnonzero(np.diff(part) > 1) + 1
        tasks += [(int(c[0]), int(c[-1]) + 1) for c in np.split(part, cuts)]
    _S.update(m=m, pubchem=str(pubchem), g_lo=g_lo, g_hi=g_hi, ppm=ppm, near=near, soft=soft, iso=iso, seed=seed)
    _log(f"PubChem: {pf.metadata.num_rows:,} structures in {pf.metadata.num_row_groups:,} row groups, {len(groups):,} of them reach a "
         f"molecule's window; {len(tasks):,} stretches on {procs} cores", start)
    parts, counts, n_fp = [], [], 0
    try:
        if procs > 1 and len(tasks) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs) as pool:
                for i, (rows, count, k) in enumerate(pool.imap_unordered(_scan, tasks), 1):
                    parts.append(rows); counts.append(count)
                    n_fp += k
                    if i % max(1, len(tasks) // 10) == 0:
                        _log(f"{i:,} of {len(tasks):,} stretches, {n_fp:,} fingerprints", start)
        else:
            for task in tasks:
                rows, count, k = _scan(task)
                parts.append(rows); counts.append(count)
                n_fp += k
    finally:
        _S.clear()
    names = ("mol", "smiles", "key14", "sim", "same", "soft", "iso", "blocked")
    rows = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) if parts else [] for k in names})
    rows["mol"], rows["same"], rows["blocked"] = rows["mol"].astype(np.int64), rows["same"].astype(bool), rows["blocked"].astype(bool)
    rows["key14"] = rows["key14"].where(rows["key14"].notna(), rows["smiles"])                # a table without keys: the structure as written
    picked = choose(rows, near, soft, iso)
    del rows, parts
    _log(f"PubChem: {len(picked):,} negatives; the known structures", start)
    kn = known_negatives(m, folds, coconut, known, ppm, seed, procs) if known else pd.DataFrame()
    cols = ["mol", "kind", "smiles", "key14", "sim", "same", "blocked"]
    neg = pd.concat([picked[cols], kn[cols] if len(kn) else None], ignore_index=True) if len(picked) or len(kn) else pd.DataFrame(columns=cols)
    neg = neg.sort_values(["mol", "kind", "sim"], ascending=[True, True, False], kind="stable")
    neg = neg.drop_duplicates(["mol", "key14"]).reset_index(drop=True)     # a COCONUT structure PubChem also gave: once
    neg["kind"], neg["sim"] = neg["kind"].astype(np.uint8), neg["sim"].astype(np.float32)
    neg["same"], neg["blocked"] = neg["same"].astype(bool), neg["blocked"].astype(bool)
    at = neg["mol"].to_numpy(np.int64)
    neg["mol"] = m["mol"][at]
    neg.to_parquet(out / "neg.parquet", index=False)

    window, same = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for c in counts:                                      # a window may lie in two groups
        np.add.at(window, c["mol"], c["window"])
        np.add.at(same, c["mol"], c["same"])
    per = pd.DataFrame({"mol": m["mol"], "mass": m["mass"], "role": m["role"], "window": window, "same_mass": same})
    for kind, name in KINDS.items():
        per[name] = np.bincount(at[neg["kind"].to_numpy() == kind], minlength=n)
    per.to_parquet(out / "neg_mols.parquet", index=False)
    info = {"schema": SCHEMA, "molecules": n, "negatives": int(len(neg)), "fingerprints": int(n_fp), "ppm": ppm,
            "asked": {"near": near, "soft": soft, "iso": iso, "known": known},
            "window": {"median": float(np.median(window)) if n else 0.0, "empty": int((window == 0).sum()),
                       "same_mass_median": float(np.median(same)) if n else 0.0},
            "kinds": {name: {"molecules": int((per[name] > 0).sum()), "negatives": int(per[name].sum()),
                             "sim_median": round(float(neg.loc[neg["kind"] == kind, "sim"].median()), 3) if (neg["kind"] == kind).any() else None,
                             "same_mass": round(float(neg.loc[neg["kind"] == kind, "same"].mean()), 3) if (neg["kind"] == kind).any() else None}
                      for kind, name in KINDS.items()},
            "blocked": int(neg["blocked"].sum()), "without_any": int((per[list(KINDS.values())].sum(axis=1) == 0).sum()),
            "pubchem": str(pubchem), "coconut": str(coconut) if coconut else None, "seed": seed, "seconds": round(time.time() - start, 1)}
    (out / "mine.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def lines(info: dict) -> list[str]:
    w = info["window"]
    out = [f"ZMINE {info['molecules']:,} molecules, {info['negatives']:,} negatives; PubChem window: median {w['median']:.0f} structures "
           f"({w['empty']:,} molecules with none), {w['same_mass_median']:.0f} with the molecule's mass; {info['fingerprints']:,} fingerprints; "
           f"{info['seconds']:.0f} s",
           "ZMINE kind: molecules that have it / negatives / median likeness to the molecule / share with its mass"]
    for name, d in info["kinds"].items():
        out.append(f"ZMINE {name:5} | {d['molecules']:>8,} | {d['negatives']:>10,} | " + (f"{d['sim_median']:.3f} | {d['same_mass']:.3f}"
                                                                                         if d["sim_median"] is not None else "none"))
    out.append(f"ZMINE blocked for the fold copy (panel, margin and their other drawings): {info['blocked']:,} | molecules without a "
               f"negative: {info['without_any']:,}")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", required=True); ap.add_argument("--pubchem", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--coconut", default=None); ap.add_argument("--procs", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    for name in KINDS.values():
        ap.add_argument(f"--{name}", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.folds, a.pubchem, a.out, a.coconut, a.near, a.soft, a.iso, a.known, PPM, a.procs, a.limit, a.seed)


if __name__ == "__main__":
    cli()
