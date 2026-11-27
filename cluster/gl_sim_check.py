"""How good the simulated library is (cluster/gl_sim.py), measured on the structures that have measured spectra.

The library holds every enveda-np-examples structure and 3000 of enveda-180 next to COCONUT, so two things can be read
without a GPU and without a submission:

  1  faithful?   each measured [M+H]+ spectrum against the simulated spectrum of its own structure and against the
                 simulated spectra of the other library structures of the same mass (isobaric decoys). A simulator
                 that knows the structure scores its own structure well above the decoys.
  2  useful?     a library search, the way a candidate lane would run on Kaggle with the library precomputed (no GPU):
                 every library structure within --ppm of the neutral mass (precursor m/z minus a proton) is a
                 candidate, ranked by the similarity of its simulated spectrum to the measured ones of the molecule
                 (mean over the molecule's spectra). MRR@25, first, top 5, top 25, next to what a random order gives.
                 The true structure is in the library by construction here; --coconut FILE counts how many of these
                 structures COCONUT itself holds (what the lane would find on unseen molecules) and how much of
                 COCONUT the library covers.

Similarity (this file's own, not the pipeline's fusion): peaks from 1.5 Da below the precursor up are dropped on both
sides, the 100 strongest measured peaks are kept, a simulated peak matches the nearest measured peak within
max(--tol Da, --tol-ppm). 'ent' is the spectral entropy similarity, 'bc' the cosine on square-root intensities.
Simulated spectrum used: 'merge' (the merge of the simulated CEs) or 'near' (the simulated CE nearest the measured
one when the measured spectrum has one CE, else the merge).

  uv run python cluster/gl_sim_check.py --lib /scratch_local/$USER/glsim/v1 --structs .../structs.tsv \
      --train train.parquet [--coconut FILE] --out check.json
Prints one line 'GLCHECK {json}' per library and a table.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gl_sim import SRC, _read, _smiles_column, _struct  # noqa: E402

AD = "[M+H]+"
PROTON = 1.007276
LIBS = ("enveda-np-examples", "enveda-180")
VARIANTS = ("merge", "near")
SCORES = ("ent", "bc")
G = {}                                    # the library, filled before the workers are forked


# ---------------------------------------------------------------------------------------------- the library -------
def _load_chunk(path):
    try:
        z = np.load(path)
        ok = z["ok"].astype(bool)
        return (z["idx"].astype(np.int64), ok, z["s_row"].astype(np.int64), z["s_ce"].astype(np.float32),
                z["s_off"].astype(np.int64), z["mz"].astype(np.float32), z["it"].astype(np.float32),
                json.loads(str(z["meta"])))
    except Exception as e:                # a broken chunk is reported, not fatal
        return path, repr(e)


def load_library(lib, n_struct, procs, log):
    from multiprocessing import Pool
    files = sorted(os.path.join(lib, f) for f in os.listdir(lib) if f.startswith("chunk_") and f.endswith(".npz"))
    if not files:
        raise SystemExit(f"no chunk_*.npz in {lib}: is this the node that holds the library?")
    ok = np.zeros(n_struct, bool)
    sidx, sce, lens, mzs, its, bad, meta = [], [], [], [], [], [], {}
    with Pool(max(1, procs)) as p:
        for r in p.imap(_load_chunk, files, chunksize=4):
            if len(r) == 2:
                bad.append(r); continue
            idx, okc, s_row, s_ce, s_off, mz, it, meta = r
            ok[idx[okc]] = True
            sidx.append(idx[s_row]); sce.append(s_ce); lens.append(np.diff(s_off)); mzs.append(mz); its.append(it)
    for b in bad[:5]:
        log(f"WARNING: chunk not read: {b}")
    sidx = np.concatenate(sidx); sce = np.concatenate(sce); lens = np.concatenate(lens)
    off = np.zeros(lens.size + 1, np.int64); np.cumsum(lens, out=off[1:])
    ces = sorted(float(c) for c in np.unique(sce) if c >= 0)
    col = {c: i for i, c in enumerate(ces)}; col[-1.0] = len(ces)
    spec = np.full((n_struct, len(ces) + 1), -1, np.int64)       # structure, CE column (last = merge) -> spectrum
    spec[sidx, np.array([col[float(c)] for c in sce])] = np.arange(sidx.size)
    log(f"library: {len(files)} chunks ({len(bad)} unreadable), {int(ok.sum())} structures, {sidx.size} spectra, "
        f"{off[-1]} peaks, CEs {ces}, instrument {meta.get('instrument')}")
    return dict(ok=ok, spec=spec, off=off, mz=np.concatenate(mzs), it=np.concatenate(its), ces=np.array(ces))


def read_structs(path):
    idx, src, ik, mass, smi = [], [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 5:
                idx.append(int(p[0])); src.append(int(p[1])); ik.append(p[2]); mass.append(float(p[3])); smi.append(p[4])
    if idx != list(range(len(idx))):
        raise SystemExit(f"{path}: the rows are not numbered 0..n-1")
    return np.array(src, np.int8), ik, np.array(mass, np.float64), smi


# -------------------------------------------------------------------------------------------- the similarity ------
def _xlx(x):
    return np.where(x > 0, x * np.log(np.where(x > 0, x, 1.0)), 0.0)


def prep_query(mz, it, prec, topk=100):
    """Measured peaks below the precursor region, the strongest topk, sorted by m/z, intensities summing to 1."""
    mz = np.asarray(mz, np.float64).ravel(); it = np.asarray(it, np.float64).ravel()
    n = min(mz.size, it.size); mz, it = mz[:n], it[:n]
    k = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 1.5) & (mz > 0)
    mz, it = mz[k], it[k]
    if mz.size > topk:
        k = np.argsort(-it)[:topk]; mz, it = mz[k], it[k]
    if mz.size == 0:
        return None
    o = np.argsort(mz)
    return mz[o], it[o] / it[o].sum()


def sims(qmz, qa, rows, cut, tol, tol_ppm):
    """Similarity of one measured spectrum (prep_query) to the simulated spectra `rows` -> (ent, bc, explained);
    explained = share of the measured intensity on peaks the simulated spectrum has. -1 rows score 0."""
    off, MZ, IT = G["off"], G["mz"], G["it"]
    C, m = len(rows), qmz.size
    seg = [(int(off[r]), int(off[r + 1])) if r >= 0 else (0, 0) for r in rows]
    lens = np.array([b - a for a, b in seg], np.int64)
    if lens.sum() == 0:
        z = np.zeros(C); return z, z, z
    mz = np.concatenate([MZ[a:b] for a, b in seg]).astype(np.float64)
    it = np.concatenate([IT[a:b] for a, b in seg]).astype(np.float64)
    cid = np.repeat(np.arange(C), lens)
    k = (mz < cut) & (it > 0)
    mz, it, cid = mz[k], it[k], cid[k]
    tot = np.bincount(cid, it, C)
    B = np.zeros((C, m))
    if mz.size:
        j = np.searchsorted(qmz, mz)
        j0 = np.clip(j - 1, 0, m - 1); j1 = np.clip(j, 0, m - 1)
        d0 = np.abs(mz - qmz[j0]); d1 = np.abs(mz - qmz[j1])
        jn = np.where(d1 < d0, j1, j0); d = np.minimum(d0, d1)
        hit = d <= np.maximum(tol, tol_ppm * 1e-6 * mz)
        np.add.at(B, (cid[hit], jn[hit]), it[hit] / tot[cid[hit]])
    a = qa[None, :]
    f = _xlx(a) + _xlx(B) - _xlx(a + B) + (a + B) * math.log(2.0)        # a ln a + b ln b - (a+b) ln((a+b)/2)
    ent = 1.0 - (f.sum(1) + (1.0 - B.sum(1)) * math.log(2.0)) / math.log(4.0)
    bc = np.sqrt(a * B).sum(1)
    expl = (a * (B > 0)).sum(1)
    empty = tot <= 0
    ent[empty] = 0.0; bc[empty] = 0.0; expl[empty] = 0.0
    return np.clip(ent, 0.0, 1.0), np.clip(bc, 0.0, 1.0), expl


def near_col(ce_list):
    """Column of G['spec'] for a measured spectrum: the simulated CE nearest a single measured CE, else the merge."""
    ces = G["ces"]
    if len(ce_list) == 1 and ces.size:
        return int(np.argmin(np.abs(ces - ce_list[0])))
    return int(ces.size)


def one_molecule(job):
    """job: (true idx, [(mz, it, prec, [ce])], args) -> a dict of ranks and similarities, or a reason."""
    t, spectra, ppm, tol, tol_ppm = job
    mass, ok, spec = G["mass_sorted"], G["ok_order"], G["spec"]
    prec = float(np.median([s[2] for s in spectra]))
    nm = prec - PROTON
    lo, hi = np.searchsorted(mass, [nm * (1 - ppm * 1e-6), nm * (1 + ppm * 1e-6)])
    cand = ok[lo:hi]
    out = dict(t=int(t), n_cand=int(cand.size), in_window=bool((cand == t).any()), n_spec=0)
    if not out["in_window"]:
        cand = np.append(cand, t)                                 # scored for the fidelity numbers, ranked as a miss
    pos = int(np.where(cand == t)[0][0])
    acc = {(v, s): np.zeros(cand.size) for v in VARIANTS for s in SCORES}
    expl = {v: [] for v in VARIANTS}
    for mz, it, pm, ce in spectra:
        q = prep_query(mz, it, pm)
        if q is None:
            continue
        out["n_spec"] += 1
        for v in VARIANTS:
            col = spec.shape[1] - 1 if v == "merge" else near_col(ce)
            e, b, x = sims(q[0], q[1], spec[cand, col], pm - 1.5, tol, tol_ppm)
            acc[(v, "ent")] += e; acc[(v, "bc")] += b; expl[v].append(float(x[pos]))
    if out["n_spec"] == 0:
        return out
    for (v, s), a in acc.items():
        a = a / out["n_spec"]
        others = np.delete(a, pos)
        out[f"self_{v}_{s}"] = float(a[pos])
        out[f"decoy_{v}_{s}"] = float(others.mean()) if others.size else float("nan")
        out[f"rank_{v}_{s}"] = int(1 + (others >= a[pos]).sum()) if out["in_window"] else 0     # 0 = not a candidate
    for v in VARIANTS:
        out[f"expl_{v}"] = float(np.mean(expl[v]))
    return out


# ------------------------------------------------------------------------------------------- measured spectra -----
def _ce_list(v):
    try:
        a = np.atleast_1d(np.asarray(v, np.float64)).ravel()
        return [float(x) for x in a if np.isfinite(x) and x > 0]
    except Exception:
        return []


def measured(train, log):
    import pandas as pd
    import pyarrow.parquet as pq
    cols = list(pq.ParquetFile(train).schema_arrow.names)
    need = dict(lib=("ingest_lib", "library", "lib"), smi=("normalized_smiles", "smiles", "canonical_smiles"),
                mz=("ms2_mzs", "mzs"), it=("ms2_normalized_intensities", "ms2_intensities", "intensities"),
                prec=("precursor_mz",), adduct=("adduct",))
    opt = dict(ce=("collision_energy_ev", "collision_energy"), mid=("molecule_id",))
    c = {k: next((x for x in v if x in cols), None) for k, v in {**need, **opt}.items()}
    miss = [k for k in need if c[k] is None]
    if miss:
        raise SystemExit(f"{train}: no column for {miss}; it has {cols}")
    df = pd.read_parquet(train, columns=[x for x in c.values() if x], filters=[(c["lib"], "in", list(LIBS))])
    df = df[df[c["lib"]].isin(LIBS)]
    n0 = len(df)
    df = df[(df[c["adduct"]] == AD) & df[c["smi"]].notna()].rename(columns={v: k for k, v in c.items() if v})
    log(f"measured: {n0} spectra of {LIBS} in the training file, {len(df)} are {AD}")
    return df


def struct_keys(smiles, procs):
    from multiprocessing import Pool
    with Pool(max(1, procs)) as p:
        r = p.map(_struct, smiles, chunksize=500)
    return [x[0] if x else None for x in r]


# ------------------------------------------------------------------------------------------------- the report -----
def h25(n):
    """Expected reciprocal rank@25 of the true structure in a random order of n candidates."""
    return sum(1.0 / k for k in range(1, min(n, 25) + 1)) / n if n else 0.0


def summarise(name, res, n_listed, in_coconut):
    r = [x for x in res if x["n_spec"] > 0]
    out = dict(library=name, structures_in_library=n_listed, molecules=len(res), scored=len(r))
    if not r:
        return out
    nc = np.array([x["n_cand"] for x in r])
    out.update(candidates_median=float(np.median(nc)), candidates_p90=float(np.percentile(nc, 90)),
               alone=round(float((nc <= 1).mean()), 4),
               truth_in_window=round(float(np.mean([x["in_window"] for x in r])), 4),
               random_mrr25=round(float(np.mean([h25(x["n_cand"]) if x["in_window"] else 0.0 for x in r])), 4))
    multi = [x for x in r if x["n_cand"] >= 5 and x["in_window"]]
    for v in VARIANTS:
        out[f"explained_{v}"] = round(float(np.median([x[f"expl_{v}"] for x in r])), 4)
        for s in SCORES:
            k = f"{v}_{s}"
            rk = np.array([x[f"rank_{k}"] for x in r])
            rr = np.where((rk >= 1) & (rk <= 25), 1.0 / np.maximum(rk, 1), 0.0)
            d = dict(mrr25=round(float(rr.mean()), 4), se=round(float(rr.std() / math.sqrt(rr.size)), 4),
                     first=round(float((rk == 1).mean()), 4), top5=round(float(((rk >= 1) & (rk <= 5)).mean()), 4),
                     top25=round(float(((rk >= 1) & (rk <= 25)).mean()), 4),
                     self=round(float(np.median([x[f"self_{k}"] for x in r])), 4),
                     decoy=round(float(np.nanmedian([x[f"decoy_{k}"] for x in r])), 4))
            if multi:                                              # the molecules where the order is a real test
                mk = np.array([x[f"rank_{k}"] for x in multi])
                d.update(n_5plus=len(multi), mrr25_5plus=round(float(np.where(mk <= 25, 1.0 / mk, 0.0).mean()), 4),
                         first_5plus=round(float((mk == 1).mean()), 4),
                         random_5plus=round(float(np.mean([h25(x["n_cand"]) for x in multi])), 4))
            if in_coconut is not None:                             # only what COCONUT itself holds counts as found
                inc = np.array([x["t"] in in_coconut for x in r])
                d["mrr25_coconut_only"] = round(float((rr * inc).mean()), 4)
            out[k] = d
    if in_coconut is not None:
        out["in_coconut"] = round(float(np.mean([x["t"] in in_coconut for x in res])), 4)
    return out


def table(rows, log):
    for o in rows:
        log("")
        log(f"== {o['library']}: {o.get('scored', 0)} molecules scored of {o['molecules']} "
            f"({o['structures_in_library']} structures of it in the library)")
        if "candidates_median" not in o:
            continue
        log(f"   candidates within the mass window: median {o['candidates_median']:.0f}, 90% under "
            f"{o['candidates_p90']:.0f}; the true structure alone in {100 * o['alone']:.1f}%; "
            f"true structure in the window {100 * o['truth_in_window']:.1f}%")
        if "in_coconut" in o:
            log(f"   of these structures COCONUT itself holds {100 * o['in_coconut']:.1f}%")
        log(f"   a random order of the candidates gives MRR@25 {o['random_mrr25']:.4f}")
        log(f"   {'simulated':<6} {'score':<5} {'MRR@25':>7} {'+-':>6} {'first':>6} {'top5':>6} {'top25':>6} | "
            f"{'own':>6} {'decoys':>6} {'expl.':>6} | {'5+ cand.':>8} {'MRR':>6} {'first':>6} {'random':>6}"
            + (f" | {'COCONUT only':>12}" if "in_coconut" in o else ""))
        for v in VARIANTS:
            for s in SCORES:
                d = o[f"{v}_{s}"]
                log(f"   {v:<9} {s:<5} {d['mrr25']:>7.4f} {d['se']:>6.4f} {d['first']:>6.3f} {d['top5']:>6.3f} "
                    f"{d['top25']:>6.3f} | {d['self']:>6.3f} {d['decoy']:>6.3f} {o[f'explained_{v}']:>6.3f} | "
                    + (f"{d['n_5plus']:>8d} {d['mrr25_5plus']:>6.4f} {d['first_5plus']:>6.3f} {d['random_5plus']:>6.4f}"
                       if "n_5plus" in d else f"{'-':>8} {'-':>6} {'-':>6} {'-':>6}")
                    + (f" | {d['mrr25_coconut_only']:>12.4f}" if "mrr25_coconut_only" in d else ""))


# --------------------------------------------------------------------------------------------------- main ---------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True); ap.add_argument("--structs", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--coconut", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--tol", type=float, default=0.01); ap.add_argument("--tol-ppm", type=float, default=20.0)
    ap.add_argument("--max-spec", type=int, default=12, help="measured spectra used per molecule")
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()

    def log(*x):
        print(*x, flush=True)

    src, ik, mass, smi = read_structs(a.structs)
    n = len(ik)
    key_idx = {k: i for i, k in enumerate(ik)}
    L = load_library(a.lib, n, a.procs, log)
    okidx = np.where(L["ok"])[0]
    order = okidx[np.argsort(mass[okidx], kind="stable")]
    G.update(L, mass_sorted=mass[order], ok_order=order)
    log(f"structures listed {n}, simulated {okidx.size} ({time.time() - t0:.0f}s)")

    df = measured(a.train, log)
    uniq = df["smi"].astype(str).drop_duplicates().tolist()
    k_of = dict(zip(uniq, struct_keys(uniq, a.procs)))
    df["t"] = [key_idx.get(k_of.get(str(s)), -1) for s in df["smi"]]
    df = df[(df["t"] >= 0)]
    df = df[L["ok"][df["t"].values]]
    log(f"measured: {len(df)} {AD} spectra of {df['t'].nunique()} structures that the library holds")
    rng = np.random.default_rng(a.seed)
    jobs, lib_of = [], {}
    for t, g in df.groupby("t", sort=True):
        if len(g) > a.max_spec:
            g = g.iloc[np.sort(rng.permutation(len(g))[:a.max_spec])]
        sp = [(np.asarray(r.mz, np.float64), np.asarray(r.it, np.float64), float(r.prec), _ce_list(getattr(r, "ce", None)))
              for r in g.itertuples(index=False) if r.prec is not None and np.isfinite(float(r.prec))]
        if sp:
            jobs.append((int(t), sp, a.ppm, a.tol, a.tol_ppm))
            lib_of[int(t)] = str(g["lib"].iloc[0])
    one = sum(len(s[3]) == 1 for j in jobs for s in j[1]); tot = sum(len(j[1]) for j in jobs)
    log(f"{len(jobs)} molecules, {tot} spectra used ({one} with a single collision energy), window {a.ppm} ppm")

    from multiprocessing import Pool
    with Pool(max(1, a.procs)) as p:                               # forked after the library is in G: shared, not copied
        res = p.map(one_molecule, jobs, chunksize=8)
    log(f"scored ({time.time() - t0:.0f}s)")

    in_coco, cov = None, {}
    if a.coconut and os.path.exists(a.coconut):
        try:
            cdf = _read(a.coconut)
            cs = cdf[_smiles_column(list(cdf.columns))].dropna().astype(str).drop_duplicates().tolist()
            ck = {k for k in struct_keys(cs, a.procs) if k}
            lib_keys = {ik[i] for i in okidx}
            in_coco = {i for i in key_idx.values() if ik[i] in ck}
            cov = dict(coconut_smiles=len(cs), coconut_usable_structures=len(ck),
                       in_library=len(ck & lib_keys), missing=len(ck - lib_keys))
            log(f"COCONUT: {len(cs)} distinct SMILES, {len(ck)} usable structures (one fragment, neutral, mass 120-1100), "
                f"the library holds {cov['in_library']} of them, {cov['missing']} are not simulated ({time.time() - t0:.0f}s)")
        except BaseException as e:
            log(f"WARNING: the COCONUT file was not counted ({e!r})")
    rows = []
    for name in LIBS:
        sub = [x for x in res if lib_of[x["t"]] == name]
        o = summarise(name, sub, int((src[okidx] == SRC[name]).sum()), in_coco)
        rows.append(o)
        log("GLCHECK", json.dumps(o))
    if cov:
        log("GLCHECK", json.dumps(dict(library="coconut", **cov)))
    table(rows, log)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(args=vars(a), libraries=rows, coconut=cov, molecules=res), f)
        log(f"\nwritten {a.out} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
