"""Two fingerprint voices mixed, on the K3 molecules: the offline stand-in for FP4 (scripts/nb_fp4.py), where our model
joins the public models in the order of the PubChem candidates.

Each voice is NAME=PREFIX[,PREFIX...]: the files `casmi26.fpnet2 predict` writes (PREFIX.npz logits, PREFIX.csv); several
prefixes are one voice whose logits are averaged (an ensemble). For every molecule both score its PubChem window (the
true structure plus up to 1,500 PubChem structures within 10 ppm), each score is standardised over the window, and the
order is z(A) + w * z(B): the notebook's rule, without the popularity term and the gates. Reported per group for every
weight: MRR@25, answer first, answer in the top 25, and the difference to A alone and to B alone molecule by molecule
(mean and standard error). "raw mean" is the plain average of the two logit vectors (how one ensemble is built).
Both voices must have been trained without the K3 molecules, or the table measures memory. No GPU.
    python c3_fpmix.py --data DIR(bench_meta.csv, bench_off.npy, bench_fp.npy) --bits fp_bits.npy --out OUT A=PREFIX B=PREFIX [--weights 0.25 0.5 1 2]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

GROUPS = [("all", None), ("gold+silver", ("gold", "silver")), ("gold", ("gold",)), ("silver", ("silver",)), ("bronze", ("bronze",))]


def load_voice(spec, row, nb):
    name, prefixes = spec.split("=", 1)
    parts = []
    for prefix in prefixes.split(","):
        L = np.load(f"{prefix}.npz")["logits"]
        m = pd.read_csv(f"{prefix}.csv")
        assert len(m) == len(L) and L.shape[1] == nb, (prefix, len(m), L.shape, nb)
        key = m.metric_key.astype(str).values
        ok = (m["rank"].values > 0) & np.isfinite(L[:, 0].astype(np.float32)) & np.isin(key, list(row))
        parts.append(dict(L=L, role=dict(zip(key, m.role.astype(str))), pos={k: i for i, k in enumerate(key) if ok[i]}))
    return name, parts


def logits_of(parts, k):
    return np.mean([p["L"][p["pos"][k]].astype(np.float32) for p in parts], axis=0)


def rank_first(s):
    """Rank of row 0 (the true structure) as casmi26.fpnet2 counts it: structures scored strictly higher, plus one."""
    return int((s > s[0]).sum()) + 1


def zs(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--bits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--limit", type=int, default=0, help="first N molecules only (a quick look)")
    ap.add_argument("voices", nargs=2, help="A=PREFIX[,PREFIX...] B=PREFIX[,PREFIX...]: A is the voice already there, B the one that joins")
    a = ap.parse_args()
    nb = len(np.load(a.bits))
    bm = pd.read_csv(f"{a.data}/bench_meta.csv")
    row = {str(k): i for i, k in enumerate(bm.metric_key.astype(str))}
    off = np.load(f"{a.data}/bench_off.npy")
    fp = np.load(f"{a.data}/bench_fp.npy", mmap_mode="r")
    (na, A), (nb_, B) = load_voice(a.voices[0], row, nb), load_voice(a.voices[1], row, nb)
    keys = [k for k in A[0]["pos"] if all(k in p["pos"] for p in A[1:] + B)]
    if a.limit:
        keys = keys[:a.limit]
    role = np.array([A[0]["role"][k] for k in keys])
    n = len(keys)
    print(f"{n:,} K3 molecules scored by both voices ({', '.join(f'{g} {int((role == g).sum())}' for g in ('gold', 'silver', 'bronze'))})")
    print(f"A = {na} ({len(A)} model{'s' if len(A) > 1 else ''}), B = {nb_} ({len(B)} model{'s' if len(B) > 1 else ''}); order = z(A) + w * z(B) over the window")
    rules = [(f"{na} alone", None)] + [(f"w = {w:g}", w) for w in a.weights] + [(f"{nb_} alone", "B"), ("raw mean", "raw")]
    R = np.zeros((len(rules), n), np.int64)
    corr, wins = np.zeros(n), np.zeros(n, np.int64)
    for i, k in enumerate(keys):
        r0 = row[k]
        F = np.unpackbits(np.asarray(fp[off[r0]:off[r0 + 1]]), axis=1)[:, :nb].astype(np.float32)
        za, zb = logits_of(A, k), logits_of(B, k)
        sa, sb = F @ za, F @ zb
        ua, ub = zs(sa), zs(sb)
        wins[i] = len(sa)
        corr[i] = float(np.corrcoef(ua, ub)[0, 1]) if len(sa) > 2 and sa.std() > 0 and sb.std() > 0 else np.nan
        for j, (_, w) in enumerate(rules):
            s = ua if w is None else ub if w == "B" else F @ (0.5 * (za + zb)) if w == "raw" else ua + w * ub
            R[j, i] = rank_first(s)
        if (i + 1) % 500 == 0:
            print(f"   {i + 1:,} / {n:,}", flush=True)
    print(f"window: median {int(np.median(wins)):,} structures; correlation of the two voices' scores over the window: median {np.nanmedian(corr):.3f}")
    rr = np.where(R <= 25, 1.0 / R, 0.0)
    ia, ib = 0, [j for j, (_, w) in enumerate(rules) if w == "B"][0]
    res = {"molecules": n, "A": a.voices[0], "B": a.voices[1], "corr_median": round(float(np.nanmedian(corr)), 4), "groups": {}}
    for g, roles in GROUPS:
        sel = np.ones(n, bool) if roles is None else np.isin(role, roles)
        if not sel.any():
            continue
        m = int(sel.sum())
        print(f"\n{g} ({m} molecules)")
        print(f"   {'order':28s} {'MRR@25':>7s} {'first':>7s} {'top 25':>7s} | {'vs A alone':>18s} {'better':>7s} {'worse':>6s} | {'vs B alone':>18s}")
        for j, (name, _) in enumerate(rules):
            da, db = rr[j, sel] - rr[ia, sel], rr[j, sel] - rr[ib, sel]
            se = lambda d: float(d.std(ddof=1) / np.sqrt(m)) if m > 1 else 0.0
            out = dict(mrr25=round(float(rr[j, sel].mean()), 4), first=round(float((R[j, sel] == 1).mean()), 4),
                       top25=round(float((R[j, sel] <= 25).mean()), 4), d_vs_a=round(float(da.mean()), 4), se_vs_a=round(se(da), 4),
                       d_vs_b=round(float(db.mean()), 4), se_vs_b=round(se(db), 4), better=int((da > 0).sum()), worse=int((da < 0).sum()))
            res["groups"].setdefault(g, {})[name] = out
            va = "" if j == ia else f"{da.mean():+.4f} +- {se(da):.4f}"
            vb = "" if j == ib else f"{db.mean():+.4f} +- {se(db):.4f}"
            bw = ("", "") if j == ia else (str(out["better"]), str(out["worse"]))
            print(f"   {name:28s} {out['mrr25']:7.4f} {out['first']:7.3f} {out['top25']:7.3f} | {va:>18s} {bw[0]:>7s} {bw[1]:>6s} | {vb:>18s}")
    with open(f"{a.out}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwritten {a.out}.json")


if __name__ == "__main__":
    main()
