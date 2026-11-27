"""Does ICEBERG add to GLACIER on the library's candidates? (the question before any ICEBERG library is simulated)

The gold structures (enveda-np-examples) with an [M+H]+ spectrum; candidates = the packed library's structures within
--ppm of the neutral mass (cluster/gl_lib_pack.py: every usable COCONUT structure), at most --cap per molecule (the
true structure and a random draw of the others). Three judges on the SAME candidates:
  lib   the library search of the probe cell (scripts/cells/gl_lib_probe.py): precomputed GLACIER merge spectrum
  gl    the pipeline's GLACIER, run and scored as the pinned notebook does (gl_fuse.run_gl)
  ice   the pipeline's ICEBERG, the same way (fuse.run_ice)
and their fusions by mean rank. cluster/gl_lib_gate.sh runs the two simulators between `build` and `score`.

  build  test.parquet (the spectra, in the test file's schema), cands.json, truth.json, lib.json, build.json
  margins  the gate's first calibration: how much margin of the judge's score over the list's first makes a new
         candidate worth rank 1 (see margins()); from the files `build` and the simulators left, no GPU
  compare  the same gate with each judge and each mean of judges, at equal false alarms (see compare()); no GPU
  build-big / score-big  the first measurement of the PubChem lane (plan, step 3b; cluster/gl_big_gate.sh): the same
         gold molecules and spectra, but the decoys are the same-FORMULA structures of the 67M natural-product-like
         library (up to --cap per molecule), judged by the pipeline's GLACIER. Does the judge still find the answer
         when the window holds hundreds of isomers instead of 40 structures? Prints 'GLBIG {json}' and a table.
  score  MRR@25 / first / top 5 of the true structure per judge and per fusion, on the molecules every judge scored;
         ties and unscored candidates count against the true structure. Prints 'GLGATE {json}' and a table.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gl_sim import _struct  # noqa: E402

AD = "[M+H]+"
TEST_COLS = ["molecule_id", "spectrum_id", "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
             "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
             "ms2_mzs", "ms2_normalized_intensities"]


def build(a) -> int:
    import pandas as pd
    import pyarrow.parquet as pq
    from multiprocessing import Pool
    t0 = time.time()
    g = {"__name__": "gl_lib_probe"}
    exec(compile(open(a.cell, encoding="utf-8").read(), a.cell, "exec"), g)
    lib = g["gll_load"](a.lib)
    ik = [x.decode() for x in lib["ik14"]]
    row_of = {k: i for i, k in enumerate(ik)}
    have = list(pq.ParquetFile(a.train).schema_arrow.names)
    cols = [c for c in TEST_COLS if c in have] + ["ingest_lib", "normalized_smiles"]
    miss = [c for c in TEST_COLS if c not in have and c not in ("molecule_id", "spectrum_id")]
    df = pd.read_parquet(a.train, columns=[c for c in cols if c not in ("molecule_id", "spectrum_id")],
                         filters=[("ingest_lib", "in", [a.library])])
    df = df[(df.ingest_lib == a.library) & (df.adduct == AD) & df.normalized_smiles.notna()].reset_index(drop=True)
    for c in miss:
        df[c] = None
    uniq = df.normalized_smiles.astype(str).drop_duplicates().tolist()
    with Pool(max(1, a.procs)) as p:
        k_of = dict(zip(uniq, [x[0] if x else None for x in p.map(_struct, uniq, chunksize=200)]))
    df["molecule_id"] = [k_of.get(str(s)) for s in df.normalized_smiles]
    df = df[df.molecule_id.isin(row_of)].reset_index(drop=True)
    df["spectrum_id"] = [f"g{i:06d}" for i in range(len(df))]
    rng = np.random.default_rng(a.seed)
    cands, truth, libsc, n_win, out_win = {}, {}, {}, [], 0
    shift = g["GLL_ADDUCTS"][AD]
    for key, gm in df.groupby("molecule_id", sort=True):
        rows = [(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, shift) for r in gm.itertuples(index=False)]
        idx, sc, n, used = g["gll_search"](lib, rows, ppm=a.ppm, top=10 ** 9)
        t = row_of[key]
        if t not in idx or not used:
            out_win += 1; continue
        n_win.append(n)
        s_of = dict(zip(idx, sc))
        others = [i for i in idx if i != t]
        if len(others) > a.cap - 1:
            others = [others[i] for i in np.sort(rng.permutation(len(others))[:a.cap - 1])]
        keep = sorted([t] + others)
        cands[key] = [lib["smiles"][i] for i in keep]
        truth[key] = lib["smiles"][t]
        libsc[key] = {lib["smiles"][i]: s_of[i] for i in keep}
    df = df[df.molecule_id.isin(cands)]
    os.makedirs(a.out, exist_ok=True)
    df[TEST_COLS].to_parquet(os.path.join(a.out, "test.parquet"), index=False)
    for name, obj in (("cands", cands), ("truth", truth), ("lib", libsc)):
        with open(os.path.join(a.out, f"{name}.json"), "w") as f:
            json.dump(obj, f)
    info = dict(library=a.library, molecules=len(cands), spectra=int(len(df)), candidates=sum(len(v) for v in cands.values()),
                window_median=float(np.median(n_win)) if n_win else 0.0, window_max=int(max(n_win, default=0)),
                capped=int(sum(n > a.cap for n in n_win)), cap=a.cap, ppm=a.ppm, not_in_window_or_no_peaks=out_win,
                missing_columns=miss, seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "build.json"), "w") as f:
        json.dump(info, f)
    print("BUILD", json.dumps(info), flush=True)
    return 0 if cands else 1


class _Idx:
    """same-formula structures of the 67M index (cluster/c3.py np67-index: mass, formula, smiles, sorted by mass)."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        self.pf = pq.ParquetFile(path)
        md = self.pf.metadata
        ci = [md.schema.column(i).name for i in range(md.num_columns)].index("mass")
        st = [md.row_group(i).column(ci).statistics for i in range(md.num_row_groups)]
        self.lo = np.array([x.min for x in st]); self.hi = np.array([x.max for x in st])
        self.rows = md.num_rows

    def get(self, mass, formula, tol):
        out = []
        for g in np.nonzero((self.hi >= mass - tol) & (self.lo <= mass + tol))[0]:
            t = self.pf.read_row_group(int(g))
            m = t.column("mass").to_numpy(); f = np.asarray(t.column("formula").to_pylist(), object)
            sm = np.asarray(t.column("smiles").to_pylist(), object)
            out += sm[(np.abs(m - mass) <= tol) & (f == formula)].tolist()
        return list(dict.fromkeys(out))


def build_big(a) -> int:
    """From a finished gate folder (--src: its gold molecules, spectra and COCONUT candidates) and the 67M index:
    cands.json = the answer + the COCONUT decoys + the library's same-formula structures (random --cap at most),
    one per structure (stereo removed, first block of the InChIKey), never the answer's own structure."""
    import shutil
    from multiprocessing import Pool
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    truth = json.load(open(os.path.join(a.src, "truth.json"))); small = json.load(open(os.path.join(a.src, "cands.json")))
    idx = _Idx(a.index)
    rng = np.random.default_rng(a.seed)
    raw, raw_n = {}, {}
    for m, smi in truth.items():
        mol = Chem.MolFromSmiles(smi)
        r = idx.get(ExactMolWt(mol), CalcMolFormula(mol), a.tol)
        raw_n[m] = len(r)
        if len(r) > 5 * a.cap:                                        # a formula with tens of thousands of isomers
            r = [r[i] for i in np.sort(rng.permutation(len(r))[:5 * a.cap])]
        raw[m] = r
    uniq = list(dict.fromkeys([s for v in raw.values() for s in v] + [s for v in small.values() for s in v]))
    with Pool(max(1, a.procs)) as p:
        st_of = dict(zip(uniq, p.map(_struct, uniq, chunksize=500)))
    cands, sm_out, big_out, n_win, in67 = {}, {}, {}, [], 0
    for m in truth:
        tkey = (st_of.get(truth[m]) or _struct(truth[m]) or [m])[0]
        dec_small = [c for c in small[m] if c != truth[m] and (st_of.get(c) or [None])[0] != tkey]
        seen = {tkey} | {(st_of.get(c) or [c])[0] for c in dec_small}
        big, hit = [], False
        for s in raw[m]:
            st = st_of.get(s)
            if st is None:
                continue
            if st[0] == tkey:
                hit = True; continue
            if st[0] in seen or st[1] == truth[m]:
                continue
            seen.add(st[0]); big.append(st[1])
        in67 += hit; n_win.append(len(big) if raw_n[m] <= 5 * a.cap else raw_n[m])
        room = max(0, a.cap - 1 - len(dec_small))
        if len(big) > room:
            big = [big[i] for i in np.sort(rng.permutation(len(big))[:room])]
        allc = [truth[m]] + dec_small + big
        cands[m] = [allc[i] for i in rng.permutation(len(allc))]
        sm_out[m] = dec_small; big_out[m] = big
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.src, "test.parquet"), os.path.join(a.out, "test.parquet"))
    for name, obj in (("cands", cands), ("truth", truth), ("small", sm_out), ("big", big_out)):
        with open(os.path.join(a.out, f"{name}.json"), "w") as f:
            json.dump(obj, f)
    info = dict(molecules=len(cands), candidates=sum(len(v) for v in cands.values()), index_rows=int(idx.rows),
                same_formula_median=float(np.median(n_win)), same_formula_quantiles=[float(x) for x in np.quantile(n_win, [0.1, 0.9])],
                none_in_library=int(sum(n == 0 for n in n_win)), capped=int(sum(len(big_out[m]) < n for m, n in zip(truth, n_win))),
                answer_in_library=in67, answer_in_library_note="a lower bound for the formulas sampled before the check", cap=a.cap, tol=a.tol, seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "build.json"), "w") as f:
        json.dump(info, f)
    print("BUILD", json.dumps(info), flush=True)
    return 0


def score_big(a) -> int:
    """The answer's place by the judge's score among its decoys, for windows of growing size. Ties count against the
    answer; a decoy the judge could not score counts as beaten. Random draws of the same-formula decoys give the sizes
    below the cap (--reps draws, averaged)."""
    d = a.dir
    truth = json.load(open(os.path.join(d, "truth.json"))); small = json.load(open(os.path.join(d, "small.json")))
    big = json.load(open(os.path.join(d, "big.json"))); run = json.load(open(os.path.join(d, f"{a.judge}.json")))

    def fin(v):
        return v is not None and np.isfinite(float(v))

    mols = [m for m in truth if m in run and fin((run[m] or {}).get(truth[m]))]
    rng = np.random.default_rng(a.seed)
    gt = {m: float(run[m][truth[m]]) for m in mols}
    S = {m: np.array([float(run[m][c]) for c in small[m] if fin(run[m].get(c))]) for m in mols}
    B = {m: np.array([float(run[m][c]) for c in big[m] if fin(run[m].get(c))]) for m in mols}
    unscored = 1.0 - sum(S[m].size + B[m].size for m in mols) / max(1, sum(len(small[m]) + len(big[m]) for m in mols))
    out = dict(judge=a.judge, molecules=len(mols), of=len(truth), decoys_unscored=round(float(unscored), 4), rows=[])
    if len(mols) < 10:
        print("GLBIG", json.dumps(out)); print(f"only {len(mols)} molecules scored so far: no table"); return 1

    def row(label, use, pick):
        rr, first, t5, t25, nd = [], [], [], [], []
        for m in use:
            rk = np.array([1 + int((x >= gt[m]).sum()) for x in pick(m)])
            rr.append(float(np.where(rk <= 25, 1.0 / rk, 0.0).mean())); first.append(float((rk == 1).mean()))
            t5.append(float((rk <= 5).mean())); t25.append(float((rk <= 25).mean())); nd.append(float(np.mean([x.size for x in pick(m)])))
        r = dict(window=label, molecules=len(use), decoys_median=float(np.median(nd)) if nd else 0.0,
                 mrr25=round(float(np.mean(rr)), 4), se=round(float(np.std(rr) / math.sqrt(len(rr))), 4),
                 first=round(float(np.mean(first)), 4), top5=round(float(np.mean(t5)), 4), top25=round(float(np.mean(t25)), 4))
        out["rows"].append(r)

    row("COCONUT 10 ppm", mols, lambda m: [S[m]])
    for n in a.sizes:
        use = [m for m in mols if B[m].size >= n]                     # the molecules that have that many isomers
        if len(use) >= 10:
            draws = {m: [B[m][rng.permutation(B[m].size)[:n]] for _ in range(a.reps)] for m in use}
            row(f"{n} isomers", use, lambda m: draws[m])
    row("all isomers", mols, lambda m: [B[m]])
    row("isomers + COCONUT", mols, lambda m: [np.concatenate([S[m], B[m]])])
    print("GLBIG", json.dumps(out), flush=True)
    print(f"\njudge {a.judge}: {len(mols)} gold molecules scored (of {len(truth)}); decoys without a score {100 * unscored:.1f}%")
    print("the answer among decoys of its own formula from the 67M library (and, first line, among its COCONUT mass window)")
    print(f"{'window':<20} {'mol':>4} {'decoys':>7} {'MRR@25':>7} {'+-':>6} {'first':>6} {'top5':>6} {'top25':>6}")
    for r in out["rows"]:
        print(f"{r['window']:<20} {r['molecules']:>4} {r['decoys_median']:>7.0f} {r['mrr25']:>7.4f} {r['se']:>6.4f} {r['first']:>6.3f} "
              f"{r['top5']:>6.3f} {r['top25']:>6.3f}", flush=True)
    with open(os.path.join(d, "big.out.json"), "w") as f:
        json.dump(out, f)
    return 0


def _ranks(sc, cands):
    """{smiles: score or None} -> {smiles: rank}, 1 = best; ties get the worst rank of the tie, unscored the last."""
    v = np.array([(-math.inf if sc.get(c) is None or not np.isfinite(float(sc.get(c))) else float(sc[c])) for c in cands])
    return {c: int((v >= v[i]).sum()) for i, c in enumerate(cands)}


def score(a) -> int:
    d = a.dir
    cands = json.load(open(os.path.join(d, "cands.json"))); truth = json.load(open(os.path.join(d, "truth.json")))
    runs = {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            runs[name] = json.load(open(path))
        else:
            print(f"NOTE: no scores for {name} ({path})", flush=True)
    if not runs:
        print("no run to score"); return 1

    def scored(name, m):                                           # the judge scored the true structure of m
        v = (runs[name].get(m) or {}).get(truth[m])
        return bool(v is not None and np.isfinite(float(v)))

    cover = {n: int(sum(scored(n, m) for m in cands)) for n in runs}
    names = [n for n in runs if cover[n] >= max(5, a.min_cover * len(cands))]
    for n in runs:
        if n not in names:
            print(f"NOTE: {n} scored the true structure of {cover[n]} of {len(cands)} molecules: left out", flush=True)
    mols = [m for m in cands if all(scored(n, m) for n in names)]
    out = dict(molecules=len(mols), of=len(cands), cover=cover, judges=names,
               candidates_median=float(np.median([len(cands[m]) for m in mols])) if mols else 0.0,
               random_mrr25=round(float(np.mean([sum(1 / k for k in range(1, min(len(cands[m]), 25) + 1)) / len(cands[m]) for m in mols])), 4) if mols else None)
    if not mols:
        print("GLGATE", json.dumps(out)); return 1
    R = {n: {m: _ranks(runs[n].get(m) or {}, cands[m]) for m in mols} for n in names}
    rows = {}

    def add(label, rank_of):
        rk = np.array([rank_of(m) for m in mols])
        rr = np.where(rk <= 25, 1.0 / rk, 0.0)
        rows[label] = dict(mrr25=round(float(rr.mean()), 4), se=round(float(rr.std() / math.sqrt(rr.size)), 4),
                           first=round(float((rk == 1).mean()), 4), top5=round(float((rk <= 5).mean()), 4),
                           top25=round(float((rk <= 25).mean()), 4))
        return rr

    per = {}
    for n in names:
        per[n] = add(n, lambda m, n=n: R[n][m][truth[m]])
    for k in range(2, len(names) + 1):
        for combo in itertools.combinations(names, k):
            def fused(m, combo=combo):
                mean = {c: sum(R[n][m][c] for n in combo) / len(combo) for c in cands[m]}
                t = mean[truth[m]]
                return int(sum(v <= t for v in mean.values()))           # ties against the true structure
            per["+".join(combo)] = add("+".join(combo), fused)
    base = "gl" if "gl" in per else names[0]
    for label, rr in per.items():                                   # paired difference to the pipeline's GLACIER
        if label != base:
            dlt = rr - per[base]
            rows[label].update(vs=base, delta=round(float(dlt.mean()), 4), delta_se=round(float(dlt.std() / math.sqrt(dlt.size)), 4))
    out["rows"] = rows
    print("GLGATE", json.dumps(out), flush=True)
    print(f"\n{len(mols)} molecules every judge scored (of {len(cands)}), median {out['candidates_median']:.0f} candidates, "
          f"a random order gives MRR@25 {out['random_mrr25']:.4f}")
    print(f"{'judge':<14} {'MRR@25':>7} {'+-':>6} {'first':>6} {'top5':>6} {'top25':>6} | {'vs ' + base:>8} {'+-':>6}")
    for label, r in rows.items():
        print(f"{label:<14} {r['mrr25']:>7.4f} {r['se']:>6.4f} {r['first']:>6.3f} {r['top5']:>6.3f} {r['top25']:>6.3f} | "
              + (f"{r['delta']:>+8.4f} {r['delta_se']:>6.4f}" if "delta" in r else f"{'':>8} {'':>6}"), flush=True)
    with open(os.path.join(d, "gate.json"), "w") as f:
        json.dump(out, f)
    return 0


def _judge_mols(d, judge):
    """[(the judge's score of the answer, its scores of the decoys)] per gold molecule. 'gl+lib' is the mean of the
    judges' scores, on the candidates every one of them scored."""
    cands = json.load(open(os.path.join(d, "cands.json"))); truth = json.load(open(os.path.join(d, "truth.json")))
    runs = [json.load(open(os.path.join(d, f"{j}.json"))) for j in judge.split("+")]

    def val(m, c):
        v = [(r.get(m) or {}).get(c) for r in runs]
        return float(np.mean(v)) if all(x is not None and np.isfinite(float(x)) for x in v) else None

    mols = []
    for m, cs in cands.items():
        gt = val(m, truth[m])
        dec = [x for x in (val(m, c) for c in cs if c != truth[m]) if x is not None]
        if gt is not None and len(dec) >= 6:
            mols.append((gt, np.array(dec)))
    return mols


def _worlds(mols, k, reps, seed):
    """The margins of the three worlds (see margins) over random splits of each molecule's decoys."""
    rng = np.random.default_rng(seed)
    R_b, R_r, right, L1, L0 = [], [], [], [], []
    for _ in range(reps):
        for gt, dec in mols:
            o = rng.permutation(dec.size)
            h = dec.size // 2
            lst, lane = dec[o[:h]], dec[o[h:h + k]]
            best = max(gt, lane.max())
            right.append(gt > lane.max())                            # ties against the answer
            R_b.append(best - lst.max()); R_r.append(best - lst[0])
            L1.append(lane.max() - gt); L0.append(lane.max() - lst.max())
    return tuple(np.array(x) for x in (R_b, R_r, right, L1, L0))


def compare(a) -> int:
    """Which judge makes the best gate, whatever the scale of its scores: for each judge (or mean of judges) the share
    of right promotions to rank 1 (world R, the list's first is its best decoy) at the margin where a right first
    answer is displaced in at most 0.5%, 1%, 2% of the molecules (world L1), and the best MRR change for two shares."""
    P1, P2 = 0.464, 0.070
    rows = []
    for judge in a.judge:
        if not all(os.path.exists(os.path.join(a.dir, f"{j}.json")) for j in judge.split("+")):
            print(f"{judge}: no scores in {a.dir}"); continue
        mols = _judge_mols(a.dir, judge)
        if len(mols) < 20:
            print(f"{judge}: only {len(mols)} molecules"); continue
        R_b, _, right, L1, L0 = _worlds(mols, a.k, a.reps, a.seed)
        row = dict(judge=judge, molecules=len(mols), first=round(float(right.mean()), 4))
        for cap in a.caps:
            m = float(np.quantile(L1, 1.0 - cap))                    # the margin a share `cap` of right firsts is beaten by
            m = float(np.nextafter(m, np.inf))
            row[f"m_{cap}"] = round(m, 4); row[f"tpr_{cap}"] = round(float((right & (R_b >= m)).mean()), 4)
            row[f"l0_{cap}"] = round(float((L0 >= m).mean()), 4)
        grid = np.quantile(np.concatenate([L1, R_b]), np.linspace(0.02, 0.999, 300))
        for pr in a.share:
            g = [(pr * float((right & (R_b >= m)).mean()) - P1 * float((L1 >= m).mean()) * 0.5
                  - P2 * float((L0 >= m).mean()) * (0.5 - 1 / 3), float(m)) for m in grid]
            best = max(g)
            row[f"gain_{pr}"] = round(best[0], 5); row[f"gain_m_{pr}"] = round(best[1], 4)
        rows.append(row)
    print("GLCOMPARE", json.dumps(dict(k=a.k, reps=a.reps, rows=rows)), flush=True)
    print(f"\n{a.k} challengers, {a.reps} random splits. Right promotions to rank 1 (answer among the challengers) when a right "
          f"first answer is displaced in at most x of the molecules; best MRR change per molecule for the shares {a.share}")
    print(f"{'judge':<14} {'mol':>4} {'first':>6} | " + " ".join(f"{'R@' + format(c, 'g'):>8} {'margin':>7}" for c in a.caps) + " | "
          + " ".join(f"{'gain@' + str(pr):>10} {'margin':>7}" for pr in a.share))
    for r in rows:
        print(f"{r['judge']:<14} {r['molecules']:>4} {r['first']:>6.3f} | "
              + " ".join(f"{r[f'tpr_{c}']:>8.3f} {r[f'm_{c}']:>7.3f}" for c in a.caps) + " | "
              + " ".join(f"{r[f'gain_{pr}']:>+10.4f} {r[f'gain_m_{pr}']:>7.3f}" for pr in a.share))
    with open(os.path.join(a.dir, "compare.json"), "w") as f:
        json.dump(rows, f)
    return 0


def margins(a) -> int:
    """The gate's first calibration, from the scores of one judge on the gold candidates. Each molecule's decoys are
    split at random into the 'list' (the pool the pipeline already answers from) and the 'lane' (K challengers).
      world R   the answer is a challenger and not in the list: the list's first is a decoy
                (pessimistic: the best-scoring decoy of the list half; optimistic: a random one)
      world L1  the list's first is the answer, every challenger is a decoy
      world L0  the answer is nowhere: the list's first and every challenger are decoys
    Rule: the best challenger by the judge goes to rank 1 when its score beats the list's first by at least m.
    Printed per m: how often the rule fires rightly (R) and wrongly (L1, L0), the probability p that the promoted
    candidate is right for three shares of world R, and the MRR change per molecule with the board's shares
    (list's first right 46.4%, list's second right 7.0%); the last lines also give the same candidate sent to
    rank 2 instead. The gold structures may have been in the simulators' training: read it as the best case."""
    d = a.dir
    mols = _judge_mols(d, a.judge)
    if len(mols) < 20:
        print(f"only {len(mols)} molecules with a scored answer and 6 decoys: no table"); return 1
    R_b, R_r, right, L1, L0 = _worlds(mols, a.k, a.reps, a.seed)
    P1, P2 = 0.464, 0.070
    grid = [round(x, 2) for x in np.arange(a.lo, a.hi + 1e-9, a.step)]
    rows = []
    for m in grid:
        tb = float((right & (R_b >= m)).mean()); tr = float((right & (R_r >= m)).mean())
        wb = float((~right & (R_b >= m)).mean())                     # a wrong challenger promoted in world R
        f1 = float((L1 >= m).mean()); f0 = float((L0 >= m).mean())
        row = dict(m=m, tpr=round(tb, 4), tpr_random_first=round(tr, 4), fpr_list_right=round(f1, 4), fpr_no_answer=round(f0, 4))
        for pr in a.share:
            rest = max(0.0, 1.0 - pr - P1)
            den = pr * (tb + wb) + P1 * f1 + rest * f0
            row[f"p_{pr}"] = round(pr * tb / den, 4) if den > 0 else None
            for have in a.have:                                      # what the answer earns before the rule
                row[f"gain_{pr}_{have}"] = round(pr * tb * (1.0 - have) - P1 * f1 * 0.5 - P2 * f0 * (0.5 - 1 / 3), 5)
                # the same candidate to rank 2 instead: nothing lost where the list's first was right
                row[f"gain2_{pr}_{have}"] = round(pr * tb * max(0.0, 0.5 - have) - P2 * f0 * (0.5 - 1 / 3), 5)
        rows.append(row)
    out = dict(judge=a.judge, molecules=len(mols), k=a.k, reps=a.reps, answer_first_among_challengers=round(float(right.mean()), 4), rows=rows)
    print("GLMARGIN", json.dumps(out), flush=True)
    print(f"\njudge {a.judge}: {len(mols)} gold molecules, {a.k} challengers, {a.reps} random splits; when the answer is a "
          f"challenger it is the judge's first of them in {100 * right.mean():.1f}%")
    print("m = margin of the best challenger over the list's first. R: fires and is right. L1: fires though the list's first was right.")
    for have in a.have:
        print(f"\nMRR change per molecule if the answer earned {have:.2f} before (0 = not in the list, 0.33 = at rank 3):")
        print(f"{'m':>6} {'R right':>8} {'R rand':>7} {'L1':>7} {'L0':>7} | " + " ".join(f"{'p@' + str(pr):>7}" for pr in a.share) + " | "
              + " ".join(f"{'gain@' + str(pr):>10}" for pr in a.share))
        for r in rows:
            print(f"{r['m']:>6.2f} {r['tpr']:>8.3f} {r['tpr_random_first']:>7.3f} {r['fpr_list_right']:>7.3f} {r['fpr_no_answer']:>7.3f} | "
                  + " ".join(f"{(r[f'p_{pr}'] if r[f'p_{pr}'] is not None else float('nan')):>7.3f}" for pr in a.share) + " | "
                  + " ".join(f"{r[f'gain_{pr}_{have}']:>+10.4f}" for pr in a.share))
        for pr in a.share:
            b = max(rows, key=lambda r: r[f"gain_{pr}_{have}"])
            b2 = max(rows, key=lambda r: r[f"gain2_{pr}_{have}"])
            print(f"  share {pr}: to rank 1, best m {b['m']:.2f}, change {b[f'gain_{pr}_{have}']:+.4f} (p of the promoted candidate "
                  f"{b[f'p_{pr}']}) | to rank 2, best m {b2['m']:.2f}, change {b2[f'gain2_{pr}_{have}']:+.4f}")
    with open(os.path.join(d, f"margins_{a.judge}.json"), "w") as f:
        json.dump(out, f)
    return 0


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lib", required=True); b.add_argument("--cell", required=True); b.add_argument("--train", required=True)
    b.add_argument("--out", required=True); b.add_argument("--library", default="enveda-np-examples")
    b.add_argument("--ppm", type=float, default=10.0); b.add_argument("--cap", type=int, default=100)
    b.add_argument("--seed", type=int, default=0); b.add_argument("--procs", type=int, default=16)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True); s.add_argument("--run", action="append", required=True)
    s.add_argument("--min-cover", type=float, default=0.3)
    m = sub.add_parser("margins")
    m.add_argument("--dir", required=True); m.add_argument("--judge", default="gl"); m.add_argument("--k", type=int, default=25)
    m.add_argument("--reps", type=int, default=200); m.add_argument("--seed", type=int, default=0)
    m.add_argument("--lo", type=float, default=-0.10); m.add_argument("--hi", type=float, default=0.40)
    m.add_argument("--step", type=float, default=0.02)
    m.add_argument("--share", type=float, nargs="+", default=[0.02, 0.05, 0.1]); m.add_argument("--have", type=float, nargs="+", default=[0.0, 0.33])
    c = sub.add_parser("compare")
    c.add_argument("--dir", required=True); c.add_argument("--k", type=int, default=25); c.add_argument("--reps", type=int, default=200)
    c.add_argument("--seed", type=int, default=0); c.add_argument("--caps", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    c.add_argument("--share", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    c.add_argument("--judge", nargs="+", default=["gl", "lib", "ice", "gl+lib", "gl+ice", "lib+ice", "gl+lib+ice"])
    bb = sub.add_parser("build-big")
    bb.add_argument("--src", required=True); bb.add_argument("--index", required=True); bb.add_argument("--out", required=True)
    bb.add_argument("--cap", type=int, default=1000); bb.add_argument("--tol", type=float, default=0.003)
    bb.add_argument("--seed", type=int, default=0); bb.add_argument("--procs", type=int, default=16)
    sb = sub.add_parser("score-big")
    sb.add_argument("--dir", required=True); sb.add_argument("--judge", default="gl"); sb.add_argument("--reps", type=int, default=20)
    sb.add_argument("--seed", type=int, default=0); sb.add_argument("--sizes", type=int, nargs="+", default=[30, 100, 300, 600])
    a = ap.parse_args(argv)
    return {"build": build, "score": score, "margins": margins, "compare": compare, "build-big": build_big, "score-big": score_big}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(cli())
