"""The simulated library (cluster/gl_sim.py) packed for Kaggle, and tested with the notebook's own search.

  pack   every simulated structure of the given libraries (one row per InChIKey first block), sorted by mass, with
         ONE spectrum each: the merge of the simulated collision energies, largest peak 1. Plain .npy files (the
         notebook maps them, nothing to unpack):
           gl_lib_mass.npy (float64)  gl_lib_off.npy (int64, n + 1)  gl_lib_mz.npy (float32)  gl_lib_it.npy (float16)
           gl_lib_ik14.npy (bytes)    gl_lib_src.npy (int8, as in gl_sim.py)  gl_lib_smiles.txt  gl_lib_manifest.json
  test   scripts/cells/gl_lib_probe.py is loaded as the notebook loads it and its search runs on the measured spectra
         of the enveda-np-examples structures, adduct by adduct: MRR@25 of the true structure. Exit 1 when [M+H]+
         is under --min-mrr (the packed files are not what cluster/gl_sim_check.py measured).

  uv run python cluster/gl_lib_pack.py pack --lib DIR --structs TSV [--lib DIR2 --structs TSV2] --out D
  uv run python cluster/gl_lib_pack.py test --out D --cell scripts/cells/gl_lib_probe.py --train train.parquet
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
from gl_sim import _struct  # noqa: E402


def _chunk(path):
    try:
        z = np.load(path)
        k = np.where(z["s_ce"] < 0)[0]                            # the merges
        row = z["s_row"][k].astype(np.int64); off = z["s_off"].astype(np.int64)
        good = z["ok"][row] == 1
        k, row = k[good], row[good]
        mz, it, ln = [], [], []
        for j in k:
            a, b = off[j], off[j + 1]
            x = z["it"][a:b].astype(np.float32); m = z["mz"][a:b].astype(np.float32)
            keep = (x > 0) & np.isfinite(x) & np.isfinite(m)
            x, m = x[keep], m[keep]
            o = np.argsort(m, kind="stable")
            mz.append(m[o]); it.append((x[o] / x.max()).astype(np.float16) if x.size else x.astype(np.float16)); ln.append(x.size)
        return (z["idx"][row].astype(np.int64), z["src"][row].astype(np.int8), np.array(ln, np.int64),
                np.concatenate(mz) if mz else np.zeros(0, np.float32), np.concatenate(it) if it else np.zeros(0, np.float16),
                json.loads(str(z["meta"])))
    except Exception as e:
        return path, repr(e)


def pack(a) -> int:
    from multiprocessing import Pool
    t0 = time.time()
    assert len(a.lib) == len(a.structs), "one --structs for each --lib"
    ik, smi, mass, src, lens, mzs, its, metas, seen = [], [], [], [], [], [], [], [], set()
    for lib, st in zip(a.lib, a.structs):
        rows = {}
        with open(st, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 5:
                    rows[int(p[0])] = (p[2], float(p[3]), p[4])
        files = sorted(os.path.join(lib, f) for f in os.listdir(lib) if f.startswith("chunk_") and f.endswith(".npz"))
        n0, bad, dup = len(ik), 0, 0
        with Pool(max(1, a.procs)) as p:
            for r in p.imap(_chunk, files, chunksize=4):
                if len(r) == 2:
                    bad += 1; print("WARNING: chunk not read:", r, flush=True); continue
                idx, s, ln, mz, it, meta = r
                off = np.zeros(ln.size + 1, np.int64); np.cumsum(ln, out=off[1:])
                for j, i in enumerate(idx):
                    k, m, sm = rows[int(i)]
                    if k in seen or ln[j] == 0:
                        dup += 1; continue
                    seen.add(k); ik.append(k); smi.append(sm); mass.append(m); src.append(int(s[j])); lens.append(int(ln[j]))
                    mzs.append(mz[off[j]:off[j + 1]]); its.append(it[off[j]:off[j + 1]])
                metas.append((meta.get("ces"), meta.get("instrument")))
        print(f"{lib}: {len(files)} chunks ({bad} unreadable), {len(ik) - n0} structures taken, {dup} left out "
              f"(already taken or no peaks) ({time.time() - t0:.0f}s)", flush=True)
    assert ik, "nothing to pack"
    assert len({json.dumps(m) for m in metas}) == 1, f"the libraries were simulated differently: {set(map(json.dumps, metas))}"
    o = np.argsort(np.array(mass), kind="stable")
    lens = np.array(lens, np.int64)[o]
    off = np.zeros(o.size + 1, np.int64); np.cumsum(lens, out=off[1:])
    os.makedirs(a.out, exist_ok=True)
    w = lambda name, arr: np.save(os.path.join(a.out, name), arr)
    w("gl_lib_mass.npy", np.array(mass, np.float64)[o]); w("gl_lib_off.npy", off)
    w("gl_lib_mz.npy", np.concatenate([mzs[i] for i in o])); w("gl_lib_it.npy", np.concatenate([its[i] for i in o]))
    w("gl_lib_ik14.npy", np.array([ik[i] for i in o], "S14")); w("gl_lib_src.npy", np.array(src, np.int8)[o])
    with open(os.path.join(a.out, "gl_lib_smiles.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(smi[i] for i in o) + "\n")
    s = np.array(src)
    man = dict(structures=int(o.size), peaks=int(off[-1]), peaks_per_spectrum=round(float(off[-1]) / o.size, 1),
               by_source={str(k): int((s == k).sum()) for k in np.unique(s)}, ces=metas[0][0], instrument=metas[0][1],
               spectrum="merge of the simulated CEs, [M+H]+", libraries=list(a.lib), mass=[float(min(mass)), float(max(mass))])
    with open(os.path.join(a.out, "gl_lib_manifest.json"), "w") as f:
        json.dump(man, f)
    print("PACK", json.dumps(man), flush=True)
    return 0


def _keys(smiles, procs):
    from multiprocessing import Pool
    with Pool(max(1, procs)) as p:
        r = p.map(_struct, smiles, chunksize=200)
    return [x[0] if x else None for x in r]


def test(a) -> int:
    import pandas as pd
    t0 = time.time()
    g = {"__name__": "gl_lib_probe"}
    exec(compile(open(a.cell, encoding="utf-8").read(), a.cell, "exec"), g)       # definitions only: no PROBE_MODE
    g["gll_self_test"]()
    lib = g["gll_load"](a.out)
    ik = [x.decode() for x in lib["ik14"]]
    print(f"library as the notebook loads it: {lib['mass'].size} structures, {lib['mz'].size} peaks ({time.time() - t0:.1f}s)", flush=True)
    add = g["GLL_ADDUCTS"]
    df = pd.read_parquet(a.train, columns=["ingest_lib", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities",
                                           "precursor_mz", "adduct"], filters=[("ingest_lib", "in", [a.library])])
    df = df[(df.ingest_lib == a.library) & df.adduct.isin(list(add)) & df.normalized_smiles.notna()]
    uniq = df.normalized_smiles.astype(str).drop_duplicates().tolist()
    k_of = dict(zip(uniq, _keys(uniq, a.procs)))
    df["key"] = [k_of.get(str(s)) for s in df.normalized_smiles]
    have = set(ik)
    df = df[df.key.isin(have)]
    out, t1, n_mol = {}, time.time(), 0
    for ad, gad in df.groupby("adduct"):
        res = {s: [] for s in ("ent", "bc")}; nc = []
        for key, gm in gad.groupby("key"):
            rows = [(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, add[ad]) for r in gm.itertuples(index=False)]
            for s in res:
                idx, sc, n, used = g["gll_search"](lib, rows, top=25, score=s)
                rk = next((i + 1 for i, j in enumerate(idx) if ik[j] == key), 0)
                res[s].append(1.0 / rk if rk else 0.0)
            nc.append(n); n_mol += 1
        out[ad] = dict(molecules=len(nc), candidates_median=float(np.median(nc)),
                       **{f"mrr25_{s}": round(float(np.mean(v)), 4) for s, v in res.items()},
                       **{f"first_{s}": round(float(np.mean([x == 1.0 for x in v])), 4) for s, v in res.items()})
        print(f"  {ad:<12} {len(nc):>5} molecules, median {np.median(nc):>4.0f} candidates | "
              + " | ".join(f"{s}: MRR@25 {out[ad]['mrr25_' + s]:.4f}, first {out[ad]['first_' + s]:.3f}" for s in res), flush=True)
    dt = (time.time() - t1) / max(n_mol, 1) / 2
    print("PACK TEST", json.dumps(dict(library=a.library, adducts=out, seconds_per_molecule=round(dt, 4))), flush=True)
    mh = out.get("[M+H]+", {}).get(f"mrr25_{g['GLL_SCORE']}", 0.0)
    if mh < a.min_mrr:
        print(f"PACK TEST FAILED: [M+H]+ MRR@25 {mh} under {a.min_mrr}", flush=True)
        return 1
    print(f"PACK TEST ok: [M+H]+ MRR@25 {mh} on {a.library} with the notebook's search, {dt * 1000:.0f} ms per molecule", flush=True)
    return 0


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--lib", action="append", required=True); p.add_argument("--structs", action="append", required=True)
    p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=16)
    t = sub.add_parser("test")
    t.add_argument("--out", required=True); t.add_argument("--cell", required=True); t.add_argument("--train", required=True)
    t.add_argument("--library", default="enveda-np-examples"); t.add_argument("--min-mrr", type=float, default=0.6)
    t.add_argument("--procs", type=int, default=16)
    a = ap.parse_args(argv)
    return {"pack": pack, "test": test}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(cli())
