"""How often can the main engine's class-3 generator reach the answer at all? (local, CPU, no model)

The public engine (ahmedberatozer/casmi26-v4b-models) proposes structures no database lists by
deriving them from spectral analogs: the 6 training structures whose spectra resemble the query
most (similarity >= 0.3), each transformed by one or two of 47 reactions whose mass change equals
the mass difference to the query, at most 60 products per parent and 150 in all. Nothing in that
step is learned, so it can be measured honestly on labelled molecules: hide the molecule, run the
generator, see whether its structure comes out.

For natural products measured on the test instrument (gold: enveda-np-examples; silver: the
enveda-180 structures of src/casmi26/silver_keys.txt) this script hides the molecule two ways,
  C3   every spectrum of the molecule (the answer is then in no library and, by construction of
       the check, not a candidate), and
  C3h  also every training structure and pool entry with Tanimoto >= 0.8 to it (deleting a known
       compound leaves its closest relatives behind, which overstated reach about 3x before),
and reports the share of molecules whose structure is among the generated ones for
  * the engine's settings and wider ones (more parents, lower similarity, more products),
  * the engine's second, larger reaction table (fe_v4/derive6.py, which it uses for features only),
  * parents taken from the candidate pool (COCONUT + training structures) instead of the library:
    pool structures one or two reactions away in mass, ordered by the engine's analog-propagation
    score (Tanimoto to the spectral analogs x their similarity^4).
It runs the engine's own code (casmi.library, casmi.spectra, casmi.derive, casmi.chem) from the
downloaded dataset; nothing of it is copied here except the 40 lines of Engine.analogs.

    uv run --with numba python scripts/c3_reach.py            # ~10 min for the spectrum cache (once), then ~40 min
    uv run --with numba python scripts/c3_reach.py --n 40     # a quick look

Writes experiments/c3_reach/reach.jsonl (one line per molecule and scenario) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NP_LIBS = np.array([2, 3, 4, 5, 6, 7, 10])  # as casmi.engine: riken gnps massbank mona spectraverse msdial masaryk
GOLD_LIB, SILVER_LIB = 9, 0  # casmi.build.LIBS: enveda-np-examples, enveda-180
_POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def popcount(a: np.ndarray) -> np.ndarray:
    """Set bits per row of a uint8 matrix."""
    if hasattr(np, "bitwise_count"):  # NumPy >= 2
        return np.bitwise_count(a).sum(1, dtype=np.int64)
    return _POP[a].sum(1, dtype=np.int64)


SIM_POWER = 4.0  # EngineCfg.sim_power
# (name, reaction table, parents, least similarity, products per parent, products in all)
ANALOG_CONFIGS = [
    ("engine", "v1", 6, 0.3, 60, 150),
    ("12 parents", "v1", 12, 0.3, 60, 300),
    ("20 parents", "v1", 20, 0.3, 60, 400),
    ("30 parents, sim 0.2", "v1", 30, 0.2, 60, 600),
    ("30 parents, sim 0.1, 100 each", "v1", 30, 0.1, 100, 1000),
    ("engine, larger table", "v6", 6, 0.3, 60, 150),
    ("12 parents, larger table", "v6", 12, 0.3, 60, 300),
    ("20 parents, larger table", "v6", 20, 0.3, 60, 400),
    ("30 parents, sim 0.2, larger table", "v6", 30, 0.2, 60, 600),
    ("30 parents, sim 0.1, 100 each, larger table", "v6", 30, 0.1, 100, 1000),
]
POOL_CONFIGS = [("10 pool parents", 10, 60, 300), ("20 pool parents", 20, 60, 400), ("40 pool parents", 40, 60, 600)]
MAX_PARENTS, MAX_PER_PARENT, MAX_POOL_PARENTS = 30, 100, 40


def tanimoto_to(packed: np.ndarray, counts: np.ndarray, x: np.ndarray, chunk: int = 40000) -> np.ndarray:
    """Tanimoto of one bit-packed fingerprint to every row of a bit-packed matrix."""
    out = np.empty(len(packed), np.float32)
    cx = int(popcount(x[None])[0])
    for a in range(0, len(packed), chunk):
        inter = popcount(packed[a : a + chunk] & x)
        out[a : a + chunk] = inter / np.maximum(counts[a : a + chunk] + cx - inter, 1)
    return out


def bit_counts(packed: np.ndarray, chunk: int = 40000) -> np.ndarray:
    return np.concatenate([popcount(packed[a : a + chunk]) for a in range(0, len(packed), chunk)])


def representatives(L) -> dict:
    """casmi.engine.Engine._reps: one spectrum per (structure, polarity, library), sorted by mass."""
    grp = (L.sid.astype(np.int64) * 2 + (L.mode > 0)) * 16 + L.lib.astype(np.int64)
    order = np.lexsort((-L.n_clean, grp))
    g = grp[order]
    first = np.ones(len(order), bool)
    first[1:] = g[1:] != g[:-1]
    rep = order[first]
    m = L.smass[rep]
    o = np.argsort(m, kind="mergesort")
    rep = rep[o]
    return {"idx": rep, "sid": L.sid[rep], "mass": m[o], "mode": L.mode[rep], "lib": L.lib[rep]}


def analogs(L, rep, cfg, spmod, spectra, target, hide_struct, n_analog=100):
    """casmi.engine.Engine.analogs (analog_query 'merged'): [(sid, similarity, mass shift)] best first.
    hide_struct: boolean per training structure; its spectra are no analogs."""
    aq = []
    for md in (1, -1):
        grp = [(s["mz"], s["it"]) for s in spectra if s["mode"] == md]
        if grp:
            mm, ii = spmod.merge_spectra(grp)
            aq.append((mm, ii, md))
    lo = np.searchsorted(rep["mass"], target - cfg.analog_win, "left")
    hi = np.searchsorted(rep["mass"], target + cfg.analog_win, "right")
    keep = ~hide_struct[rep["sid"][lo:hi]]
    ridx, rmass, rmode, rsid = (rep[k][lo:hi][keep] for k in ("idx", "mass", "mode", "sid"))
    best: dict = {}
    for mz, it, md in aq:
        qm, qp = L.prep(mz, it, cfg)
        sel = rmode == md
        if len(qm) == 0 or not sel.any():
            continue
        cidx, shift = ridx[sel], (target - rmass[sel]).astype(np.float64)
        sc = spmod.search_shift(qm, qp, cidx, shift, L.off, L.mz, L.it, cfg.tol, cfg.ppm_tol, cfg.floor, cfg.topk,
                                cfg.power, cfg.ent_weight)  # fmt: skip
        csid = rsid[sel]
        ntop = min(4 * n_analog, len(sc))
        topj = np.argpartition(-sc, ntop - 1)[:ntop] if ntop < len(sc) else np.arange(len(sc))
        for j in topj:
            s, v = int(csid[j]), float(sc[j])
            if v > best.get(s, (-1.0, 0.0))[0]:
                best[s] = (v, float(shift[j]))
    items = sorted(best.items(), key=lambda x: -x[1][0])[:n_analog]
    return [(s, v[0], v[1]) for s, v in items]


def simulate(parents, products, keyed, win_keys, truth, target, tol, n_parents, min_sim, per_parent, total):
    """The engine's Engine.generate on recorded products: parents in order, raw products in order, a product
    is taken if it standardises, has a key no candidate or earlier product has, and the query's mass.
    -> (rank of the truth among the generated structures or 0, structures generated)."""
    seen, n = set(win_keys), 0
    for (_, _, sim), prods in list(zip(parents, products))[:n_parents]:
        if sim < min_sim:
            break
        for raw in prods[:per_parent]:
            k, mass = keyed[raw]
            if k is None or k in seen or mass is None or abs(mass - target) > tol:
                continue
            seen.add(k)
            n += 1
            if k == truth:
                return n, n
            if n >= total:
                return 0, n
    return 0, n


def work(task: dict) -> list:
    """One molecule (RDKit only; runs in a worker process): reach of every configuration, both scenarios."""
    import derive6
    from casmi import chem, derive
    from rdkit import Chem
    from rdkit.Chem import rdMolHash

    t0, rows, keyed, by_std, confirmed = time.time(), [], {}, {}, {}

    def cheap(std):
        """(element graph + formula, exact mass): equal for tautomers, and nearly only for them. The engine compares
        tautomer-canonical InChIKeys, 100 times slower: that key is computed only for a product that looks like the
        answer."""
        m = Chem.MolFromSmiles(std) if std is not None else None
        p = chem.mol_props(std) if m is not None else None
        if p is None:
            return None, None
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph) + "|" + p[0], p[1]

    truth_cheap = cheap(chem.standardize_smiles(task["smiles"]))[0]

    def key_of(raw):
        if raw not in keyed:
            std = chem.standardize_smiles(raw)
            if std not in by_std:
                k, mass = cheap(std)
                if k is not None and k == truth_cheap:  # the answer itself, or only its look-alike?
                    if std not in confirmed:
                        confirmed[std] = chem.score_key(std) == task["key"]
                    k = "TRUTH" if confirmed[std] else k + "|other"
                by_std[std] = (k, mass)
            keyed[raw] = by_std[std]
        return keyed[raw]

    target, tol, truth = task["target"], task["tol"], "TRUTH"
    for scen, sc in task["scen"].items():
        win_keys = {cheap(chem.standardize_smiles(x))[0] for x in sc["win_smiles"]} - {None}
        row = {"key": task["key"], "set": task["set"], "scen": scen, "target": target, "n_spectra": task["n_spectra"],
               "analogs": len(sc["analogs"]), "top_sim": sc["analogs"][0][2] if sc["analogs"] else 0.0,
               "pool_parents": len(sc["pool"]), "reach": {}, "generated": {}}  # fmt: skip
        prods = {}
        for table, mod in (("v1", derive), ("v6", derive6)):
            prods[table] = []
            for smi, mass, _ in sc["analogs"][:MAX_PARENTS]:
                try:
                    raw = mod.derive(smi, target - mass, tol=tol, max_steps=2, max_per_analog=MAX_PER_PARENT)
                except Exception:  # noqa: BLE001 - as the engine: a parent that fails gives nothing
                    raw = []
                prods[table].append(raw)
        pool_prods = []
        for smi, mass, _ in sc["pool"][:MAX_POOL_PARENTS]:
            try:
                pool_prods.append(derive6.derive(smi, target - mass, tol=tol, max_steps=2, max_per_analog=60))
            except Exception:  # noqa: BLE001
                pool_prods.append([])
        for raws in (r for pl in (*prods.values(), pool_prods) for r in pl):
            for raw in raws:
                if time.time() - t0 > task["budget"]:  # not keyed within the budget: counts as not generated
                    row["truncated"] = True
                    keyed.setdefault(raw, (None, None))
                else:
                    key_of(raw)
        for name, table, n_par, min_sim, per, total in ANALOG_CONFIGS:
            rank, n = simulate(sc["analogs"], prods[table], keyed, win_keys, truth, target, tol, n_par, min_sim, per, total)
            row["reach"][name], row["generated"][name] = rank, n
        for name, n_par, per, total in POOL_CONFIGS:  # pool parents have no similarity: their score orders them
            rank, n = simulate(sc["pool"], pool_prods, keyed, win_keys, truth, target, tol, n_par, -1.0, per, total)
            row["reach"][name], row["generated"][name] = rank, n
        any_analog = {keyed[r][0] for pl in prods.values() for raws in pl for r in raws}
        row["reach"]["any analog parent (no limits)"] = int(truth in any_analog)
        row["reach"]["any pool parent (no limits)"] = int(truth in {keyed[r][0] for raws in pool_prods for r in raws})
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


def init_worker(code: str) -> None:
    for p in (os.path.join(code, "fe_v4"), code):
        if p not in sys.path:
            sys.path.insert(0, p)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def summarise(rows: list) -> dict:
    out = {}
    df = pd.DataFrame(rows)
    for (st, scen), d in df.groupby(["set", "scen"]):
        names = list(d.reach.iloc[0])
        out[f"{st} {scen}"] = {
            "molecules": len(d), "with an analog >= 0.3": round(float((d.top_sim >= 0.3).mean()), 3),
            "reach": {n: round(float(np.mean([r[n] > 0 for r in d.reach])), 3) for n in names},
            "generated (mean)": {n: round(float(np.mean([g[n] for g in d.generated])), 1) for n in d.generated.iloc[0]},
        }  # fmt: skip
        both = [r["engine"] > 0 or r["20 pool parents"] > 0 for r in d.reach]
        wide = [r["20 parents, larger table"] > 0 or r["20 pool parents"] > 0 for r in d.reach]
        out[f"{st} {scen}"]["reach"]["engine + 20 pool parents"] = round(float(np.mean(both)), 3)
        out[f"{st} {scen}"]["reach"]["20 parents, larger table + 20 pool parents"] = round(float(np.mean(wide)), 3)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", type=Path, default=ROOT / "experiments/kaggle/casmi26-v4b-models")
    ap.add_argument("--pool", type=Path, default=ROOT / "experiments/kaggle/casmi26-v2-pool")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/c3_reach")
    ap.add_argument("--silver", type=Path, default=ROOT / "src/casmi26/silver_keys.txt")
    ap.add_argument("--n", type=int, default=150, help="molecules per set (gold, silver)")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--budget", type=float, default=240.0, help="seconds of key computation per molecule")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    code = str(args.engine / "code")
    init_worker(code)
    import derive6
    from casmi import spectra as spmod
    from casmi.build import build_spec_cache
    from casmi.library import Library, SearchCfg

    work_dir = args.out / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    if not (work_dir / "train_structs.parquet").exists():
        shutil.copy2(args.pool / "train_structs.parquet", work_dir / "train_structs.parquet")
    if not (work_dir / "spec_meta.parquet").exists():
        print("building the spectrum cache from train.parquet (once, about 10 minutes) ...", flush=True)
        build_spec_cache(str(args.data / "train.parquet"), str(work_dir))
    L = Library(str(work_dir))
    rep, cfg = representatives(L), SearchCfg()
    structs = pd.read_parquet(work_dir / "train_structs.parquet", columns=["inchikey14", "key", "smiles", "mass", "sid"])
    assert (structs.sid.values == np.arange(len(structs))).all(), "train_structs.parquet is not in sid order"
    train_fp = np.load(args.pool / "train_fp_sel.npy")
    pool = pd.read_parquet(args.pool / "pool_meta.parquet", columns=["key", "smiles", "mass", "train_sid"])
    try:
        pool_fp = np.load(args.pool / "pool_fp.npy")  # 0.9 GB: in memory when it fits
    except MemoryError:
        pool_fp = np.load(args.pool / "pool_fp.npy", mmap_mode="r")
    pmass, pkey, psmi = pool.mass.values.astype(np.float64), pool.key.values, pool.smiles.values
    assert (np.diff(pmass) >= 0).all(), "the pool is not sorted by mass"
    print("fingerprint bit counts ...", flush=True)
    train_cnt = bit_counts(train_fp)
    deltas = np.unique(np.round([m for _, m in derive6._combos(2)], 4))  # mass changes of one or two reactions
    print(f"{len(deltas)} distinct mass changes; pool {len(pool):,}; library {len(L.sid):,} spectra", flush=True)

    # ---- the molecules: natural products measured on the test instrument, with a pool entry
    rng = np.random.default_rng(args.seed)
    silver = {ln.split()[0] for ln in args.silver.read_text().splitlines() if ln.strip() and not ln.startswith("#")} \
        if args.silver.exists() else set()  # fmt: skip
    gold_sids = np.unique(L.sid[(L.lib == GOLD_LIB) & (L.sid >= 0)])
    silver_sids = structs.sid.values[structs.inchikey14.isin(silver).values]
    silver_sids = np.intersect1d(silver_sids, np.unique(L.sid[L.lib == SILVER_LIB]))
    chosen = [("gold", int(s)) for s in rng.permutation(gold_sids)[: args.n]]
    chosen += [("silver", int(s)) for s in rng.permutation(silver_sids)[: args.n]]
    print(f"gold {len(gold_sids)} structures, silver {len(silver_sids)}; taking {len(chosen)}", flush=True)
    by_sid = pd.Series(np.arange(len(L.sid))).groupby(L.sid).apply(lambda v: v.values)

    def task_of(st: str, sid: int) -> dict | None:
        truth, target = structs.key.values[sid], float(L.struct_mass[sid])
        lib = GOLD_LIB if st == "gold" else SILVER_LIB
        mine = [int(i) for i in by_sid.get(sid, []) if L.lib[i] == lib][:16]
        if not mine or truth is None:
            return None
        spectra = [{"mz": L.mz[L.off[i] : L.off[i + 1]].astype(np.float64), "it": L.it[L.off[i] : L.off[i + 1]].astype(np.float64),
                    "mode": int(L.mode[i])} for i in mine]  # fmt: skip
        tol = max(0.004, target * 10e-6)  # EngineCfg.gen_tol_da, ppm_win
        win = np.arange(np.searchsorted(pmass, target * (1 - 10e-6), "left"), np.searchsorted(pmass, target * (1 + 10e-6), "right"))
        tan_train = tanimoto_to(train_fp, train_cnt, train_fp[sid])
        # pool structures one or two reactions away (and the same mass: rearrangements)
        lo, hi = np.searchsorted(pmass, target - deltas - tol, "left"), np.searchsorted(pmass, target - deltas + tol, "right")
        cand = np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a] or [np.zeros(0, np.int64)]))
        cand = cand[pkey[cand] != truth]
        cfp = np.asarray(pool_fp[cand]) if len(cand) else np.zeros((0, train_fp.shape[1]), np.uint8)
        ccnt = popcount(cfp)
        tan_cand = tanimoto_to(cfp, ccnt, train_fp[sid]) if len(cand) else np.zeros(0, np.float32)
        scen = {}
        for name, near in (("C3", 2.0), ("C3h", 0.8)):
            hide = tan_train >= near
            hide[sid] = True
            an = analogs(L, rep, cfg, spmod, spectra, target, hide)
            par = [(str(L.struct_smiles[s]), float(L.struct_mass[s]), float(v)) for s, v, _ in an[:MAX_PARENTS] if v >= 0.1]
            ok = tan_cand < near
            pool_par = []
            if an and ok.any():
                top = an[:20]
                w = np.array([v for _, v, _ in top], np.float64) ** SIM_POWER
                score = np.zeros(int(ok.sum()))
                for (s, _, _), wi in zip(top, w):
                    score = np.maximum(score, wi * tanimoto_to(cfp[ok], ccnt[ok], train_fp[s]))
                best = np.argsort(-score, kind="stable")[:MAX_POOL_PARENTS]
                pool_par = [(str(psmi[cand[ok][j]]), float(pmass[cand[ok][j]]), float(score[j])) for j in best if score[j] > 0]
            scen[name] = {"analogs": par, "pool": pool_par, "win_smiles": [str(x) for x, k in zip(psmi[win], pkey[win]) if k != truth]}
        return {"key": truth, "smiles": str(L.struct_smiles[sid]), "set": st, "target": target, "tol": tol, "n_spectra": len(mine),
                "scen": scen, "budget": args.budget}  # fmt: skip

    t0, tasks = time.time(), []
    for i, (st, sid) in enumerate(chosen):
        t = task_of(st, sid)
        if t is not None:
            tasks.append(t)
        if (i + 1) % 50 == 0 or i + 1 == len(chosen):
            print(f"  analogs and pool parents: {i + 1}/{len(chosen)} molecules, {time.time() - t0:.0f}s", flush=True)

    # ---- the reactions and the keys: RDKit only, in fresh processes (numba's threads do not survive a fork)
    import multiprocessing as mp

    rows, t0 = [], time.time()
    with (args.out / "reach.jsonl").open("w") as fh, mp.get_context("spawn").Pool(args.procs, init_worker, (code,)) as pl:
        for i, res in enumerate(pl.imap_unordered(work, tasks, chunksize=1)):
            for r in res:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows += res
            if (i + 1) % 25 == 0 or i + 1 == len(tasks):
                print(f"  reactions: {i + 1}/{len(tasks)} molecules, {time.time() - t0:.0f}s", flush=True)
    summary = summarise(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, s in summary.items():
        print(f"\n{name}: {s['molecules']} molecules, {s['with an analog >= 0.3']:.0%} with an analog >= 0.3")
        for n, v in s["reach"].items():
            print(f"  {v:6.1%}  {n}" + (f"   ({s['generated (mean)'][n]:.0f} generated)" if n in s["generated (mean)"] else ""))
    print(f"\nwritten: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
