"""Fingerprint models side by side on the K3 molecules (docs/FPNET_ANALISI.md, part C).

Each model is given as NAME=PREFIX, where PREFIX.npz / PREFIX.csv are the files `casmi26.fpnet2 predict` writes: the
model's logits for every K3 molecule and where the answer ranks in its PubChem window (the true structure plus up to
1,500 PubChem structures within 10 ppm). The first model is the reference. Only the molecules that every model scored
are used, so the rows of a table are about the same molecules.

Two things are measured, because the model has two users (the retrieval channel and the structure decoder):
  retrieval    MRR@25, answer first, answer in the top 25, and against the reference molecule by molecule
               (better / worse, difference of MRR@25 with its standard error)
  fingerprint  how close the predicted bits are to the true structure's: recall and false-on rate at logit > 0,
               Tanimoto at logit > 0, and R-precision (of the n bits the model ranks highest, n = bits on in the truth,
               the share that are on: it does not depend on where the logits' zero sits, so it stays fair to a model
               trained with another loss)
Groups: all, gold + silver (timsTOF, the instrument of the test), gold, silver, bronze. No GPU.
    python c3_fpcmp.py --data DIR(bench_meta.csv, bench_off.npy, bench_fp.npy) --bits fp_bits.npy --out OUT NAME=PREFIX ...
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

GROUPS = [("all", None), ("gold+silver", ("gold", "silver")), ("gold", ("gold",)), ("silver", ("silver",)), ("bronze", ("bronze",))]


def bit_metrics(z, t):
    """z logits (n, nb) float32, t truth (n, nb) bool -> per molecule recall, false-on, Tanimoto at logit > 0, R-precision."""
    p = z > 0
    tp = (p & t).sum(1).astype(np.float64)
    n_t = t.sum(1).astype(np.float64)
    n_p = p.sum(1).astype(np.float64)
    rec = tp / np.maximum(n_t, 1)
    fon = (n_p - tp) / np.maximum(t.shape[1] - n_t, 1)
    tani = tp / np.maximum(n_t + n_p - tp, 1)
    order = np.argsort(-z, axis=1, kind="stable")
    rp = np.zeros(len(z))
    for i in range(len(z)):
        k = int(n_t[i])
        rp[i] = t[i, order[i, :k]].mean() if k else 0.0
    return rec, fon, tani, rp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--bits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("models", nargs="+", help="NAME=PREFIX; the first is the reference")
    a = ap.parse_args()
    nb = len(np.load(a.bits))
    bm = pd.read_csv(f"{a.data}/bench_meta.csv")
    row = {str(k): i for i, k in enumerate(bm.metric_key.astype(str))}
    off = np.load(f"{a.data}/bench_off.npy")
    fp = np.load(f"{a.data}/bench_fp.npy", mmap_mode="r")

    M = {}
    for spec in a.models:
        name, prefix = spec.split("=", 1)
        L = np.load(f"{prefix}.npz")["logits"]
        m = pd.read_csv(f"{prefix}.csv")
        assert len(m) == len(L) and L.shape[1] == nb, (name, len(m), L.shape, nb)
        ok = (m["rank"].values > 0) & np.isfinite(L[:, 0].astype(np.float32)) & m.metric_key.astype(str).isin(row).values
        M[name] = dict(L=L, key=m.metric_key.astype(str).values, role=m.role.astype(str).values, rank=m["rank"].values.astype(np.int64),
                       pos={k: i for i, k in enumerate(m.metric_key.astype(str).values) if ok[i]})
    names = list(M)
    keys = [k for k in M[names[0]]["pos"] if all(k in M[n]["pos"] for n in names[1:])]
    n = len(keys)
    role = np.array([M[names[0]]["role"][M[names[0]]["pos"][k]] for k in keys])
    print(f"{n:,} K3 molecules scored by every model ({', '.join(f'{g} {int((role == g).sum())}' for g in ('gold', 'silver', 'bronze'))}); "
          f"reference: {names[0]}")
    T = np.zeros((n, nb), bool)
    for i, k in enumerate(keys):
        T[i] = np.unpackbits(np.asarray(fp[off[row[k]]]))[:nb] > 0
    print(f"bits on in the true structure: median {int(np.median(T.sum(1)))} of {nb:,}")

    res = {"molecules": n, "reference": names[0], "models": {}}
    per = {}
    for name in names:
        d = M[name]
        ix = np.array([d["pos"][k] for k in keys])
        r = d["rank"][ix]
        rec, fon, tani, rp = bit_metrics(d["L"][ix].astype(np.float32), T)
        per[name] = dict(rr=np.where(r <= 25, 1.0 / r, 0.0), first=(r == 1).astype(float), top25=(r <= 25).astype(float),
                         rec=rec, fon=fon, tani=tani, rp=rp)
    for title, cols in (("RETRIEVAL in the PubChem window", "ret"), ("FINGERPRINT against the true structure", "bit")):
        for g, roles in GROUPS:
            sel = np.ones(n, bool) if roles is None else np.isin(role, roles)
            if not sel.any():
                continue
            print(f"\n{title}: {g} ({int(sel.sum())} molecules)")
            if cols == "ret":
                print(f"   {'model':28s} {'MRR@25':>7s} {'first':>7s} {'top 25':>7s} | {'vs ' + names[0]:>18s} {'better':>7s} {'worse':>6s}")
            else:
                print(f"   {'model':28s} {'recall':>7s} {'false on':>9s} {'Tanimoto':>9s} {'R-prec':>7s} | {'R-prec vs ' + names[0]:>22s}")
            for name in names:
                p_, b_ = per[name], per[names[0]]
                out = res["models"].setdefault(name, {}).setdefault(g, {})
                if cols == "ret":
                    dlt = p_["rr"][sel] - b_["rr"][sel]
                    se = float(dlt.std(ddof=1) / np.sqrt(sel.sum())) if sel.sum() > 1 else 0.0
                    out.update(mrr25=round(float(p_["rr"][sel].mean()), 4), first=round(float(p_["first"][sel].mean()), 4),
                               top25=round(float(p_["top25"][sel].mean()), 4), d_mrr25=round(float(dlt.mean()), 4), se=round(se, 4),
                               better=int((dlt > 0).sum()), worse=int((dlt < 0).sum()))
                    vs = "" if name == names[0] else f"{dlt.mean():+.4f} +- {se:.4f}"
                    bw = ("", "") if name == names[0] else (str(out["better"]), str(out["worse"]))
                    print(f"   {name:28s} {out['mrr25']:7.4f} {out['first']:7.3f} {out['top25']:7.3f} | {vs:>18s} {bw[0]:>7s} {bw[1]:>6s}")
                else:
                    dlt = p_["rp"][sel] - b_["rp"][sel]
                    se = float(dlt.std(ddof=1) / np.sqrt(sel.sum())) if sel.sum() > 1 else 0.0
                    out.update(recall=round(float(p_["rec"][sel].mean()), 4), false_on=round(float(p_["fon"][sel].mean()), 4),
                               tanimoto=round(float(np.median(p_["tani"][sel])), 4), r_precision=round(float(p_["rp"][sel].mean()), 4),
                               d_r_precision=round(float(dlt.mean()), 4), se_r_precision=round(se, 4))
                    vs = "" if name == names[0] else f"{dlt.mean():+.4f} +- {se:.4f}"
                    print(f"   {name:28s} {out['recall']:7.3f} {out['false_on']:9.4f} {out['tanimoto']:9.3f} {out['r_precision']:7.3f} | {vs:>22s}")
    with open(f"{a.out}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwritten {a.out}.json")


if __name__ == "__main__":
    main()
