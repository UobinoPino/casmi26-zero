"""The fingerprint model's seven bit families, one at a time (docs/FPNET_ANALISI.md, A1 and the sensitivity analysis).

A candidate's score is f.z over the 10,226 selected bits, as if the bits were independent. They come from seven
fingerprints that describe the same fragments (ECFP4, ECFP6, FCFP4, RDKit paths, atom pairs, topological torsions,
MACCS), so a fragment is counted several times. On the K3 molecules, with the K3 model's honest logits and each
molecule's PubChem window (the bench of casmi26.fpnet2: the true structure plus up to 1,500 PubChem structures within
10 ppm), this script measures:
  1  per family: how many bits, how many are on in the true structure, and how well the model predicts them
  2  the retrieval (MRR@25, first, top 25) of f.z as it is, of each family alone, and with each family left out
  3  seven weights, score = sum_b w_b * (f_b . z_b), fitted by the training's own listwise loss and judged by
     cross-validation over molecules (the weights are never judged on the molecules they were fitted on)
No GPU. Writes <out>.json and prints the tables.
    python c3_fpblocks.py --fp-npz queries.npz --fp-csv queries.csv --data DIR(bench_meta.csv, bench_off.npy, bench_fp.npy)
                          --bits fp_bits.npy --out OUT [--folds 5]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

BLOCKS = [("ecfp4", 4096), ("ecfp6", 4096), ("fcfp4", 2048), ("rdk6", 2048), ("ap", 2048), ("tt", 2048), ("maccs", 167)]
T0 = time.time()


def log(*a):
    print(f"[fpblocks {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def ranks(s, starts):
    """rank of each segment's first row (the true structure) among its segment, ties in its favour."""
    seg = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(s))))
    return np.add.reduceat((s > s[starts][seg]).astype(np.int64), starts) + 1


def summary(r):
    return dict(mrr25=round(float(np.where(r <= 25, 1.0 / r, 0.0).mean()), 4), first=round(float((r == 1).mean()), 4),
                top25=round(float((r <= 25).mean()), 4), n=int(len(r)))


def fit(S, starts, iters=200, l2=1e-3):
    """weights (softplus-positive, start 1) minimising the listwise cross-entropy of the true structure."""
    import torch

    X = torch.from_numpy(S).double()
    st = torch.from_numpy(starts)
    n = len(starts)
    seg = torch.repeat_interleave(torch.arange(n), torch.diff(torch.cat([st, torch.tensor([len(S)])])))
    th = torch.full((S.shape[1],), float(np.log(np.e - 1.0)), dtype=torch.double, requires_grad=True)   # softplus = 1
    opt = torch.optim.LBFGS([th], max_iter=iters, line_search_fn="strong_wolfe")

    def loss_fn():
        w = torch.nn.functional.softplus(th)
        s = X @ w
        mx = torch.full((n,), -1e30, dtype=torch.double).scatter_reduce(0, seg, s, "amax")
        lse = mx + torch.log(torch.zeros(n, dtype=torch.double).index_add(0, seg, torch.exp(s - mx[seg])))
        return (lse - s[st]).mean() + l2 * (torch.log(w) ** 2).sum()

    def closure():
        opt.zero_grad()
        v = loss_fn()
        v.backward()
        return v

    opt.step(closure)
    return torch.nn.functional.softplus(th).detach().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp-npz", required=True); ap.add_argument("--fp-csv", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--bits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=0)
    a = ap.parse_args()
    bits = np.load(a.bits).astype(np.int64)
    nb = len(bits)
    edges = np.cumsum([n for _, n in BLOCKS])
    assert bits.max() < edges[-1] and bits.min() >= 0, (bits.min(), bits.max(), edges[-1])
    blk = np.searchsorted(edges, bits, side="right")
    nblk = len(BLOCKS)
    names = [n for n, _ in BLOCKS]
    L = np.load(a.fp_npz)["logits"]
    m = pd.read_csv(a.fp_csv)
    assert len(m) == len(L) and L.shape[1] == nb, (len(m), L.shape, nb)
    bm = pd.read_csv(f"{a.data}/bench_meta.csv")
    row = {k: i for i, k in enumerate(bm.metric_key.astype(str))}
    off = np.load(f"{a.data}/bench_off.npy")
    fp = np.load(f"{a.data}/bench_fp.npy", mmap_mode="r")
    use = [j for j in range(len(m)) if m["rank"].iloc[j] > 0 and str(m.metric_key.iloc[j]) in row and np.isfinite(L[j, 0])]
    if a.max_n:
        use = use[: a.max_n]
    log(f"{len(use):,} molecules with honest logits and a window (of {len(m):,}); bits per family "
        + ", ".join(f"{names[b]} {int((blk == b).sum())}" for b in range(nblk)))
    S, starts, roles, rank_csv = [], [], [], []
    tp = np.zeros(nblk); fn = np.zeros(nblk); fpos = np.zeros(nblk); tn = np.zeros(nblk); tani = [[] for _ in range(nblk)]
    n0 = 0
    for c, j in enumerate(use):
        z = L[j].astype(np.float32)
        r0 = row[str(m.metric_key.iloc[j])]
        f = np.unpackbits(np.asarray(fp[off[r0]: off[r0 + 1]]), axis=1)[:, :nb].astype(np.float32)
        Zb = np.zeros((nblk, nb), np.float32)
        Zb[blk, np.arange(nb)] = z
        S.append(f @ Zb.T)
        starts.append(n0); n0 += len(f)
        roles.append(str(m.role.iloc[j])); rank_csv.append(int(m["rank"].iloc[j]))
        t = f[0] > 0; p = z > 0
        for b in range(nblk):
            k = blk == b
            a_, b_, c_ = (t & p & k).sum(), (t & ~p & k).sum(), (~t & p & k).sum()
            tp[b] += a_; fn[b] += b_; fpos[b] += c_; tn[b] += (~t & ~p & k).sum()
            tani[b].append(a_ / max(a_ + b_ + c_, 1))
        if c % 500 == 0:
            log(f"  {c:,} of {len(use):,}")
    S = np.concatenate(S).astype(np.float64); starts = np.array(starts, np.int64); roles = np.array(roles)
    r_all = ranks(S.sum(1), starts)
    agree = float((r_all == np.array(rank_csv)).mean())
    log(f"{len(S):,} candidates; rank recomputed here equals the model's own file for {agree:.3f} of the molecules")
    res = dict(molecules=len(starts), candidates=int(len(S)), rank_agreement=round(agree, 4), families={}, retrieval={}, weights={})

    print("\n1  THE FAMILIES (logit > 0 = bit predicted on)")
    print(f"   {'family':7s} {'bits':>6s} {'on in truth':>12s} {'recall':>7s} {'false on':>9s} {'precision':>10s} {'Tanimoto':>9s}")
    for b in range(nblk):
        d = dict(bits=int((blk == b).sum()), true_on=round(float((tp[b] + fn[b]) / len(starts)), 1),
                 recall=round(float(tp[b] / max(tp[b] + fn[b], 1)), 3), false_on=round(float(fpos[b] / max(fpos[b] + tn[b], 1)), 4),
                 precision=round(float(tp[b] / max(tp[b] + fpos[b], 1)), 3), tanimoto=round(float(np.median(tani[b])), 3))
        res["families"][names[b]] = d
        print(f"   {names[b]:7s} {d['bits']:6d} {d['true_on']:12.1f} {d['recall']:7.3f} {d['false_on']:9.4f} {d['precision']:10.3f} {d['tanimoto']:9.3f}")

    def table(title, variants):
        print(f"\n{title}")
        grp = [("all", np.ones(len(starts), bool))] + [(r, roles == r) for r in sorted(set(roles))]
        print("   " + f"{'':22s}" + "".join(f"{g + ' MRR@25':>16s}{'first':>7s}" for g, _ in grp))
        for name, s in variants:
            r = ranks(s, starts)
            res["retrieval"][name] = {g: summary(r[k]) for g, k in grp}
            print("   " + f"{name:22s}" + "".join(f"{res['retrieval'][name][g]['mrr25']:16.4f}{res['retrieval'][name][g]['first']:7.3f}" for g, _ in grp))

    table("2  RETRIEVAL IN THE PUBCHEM WINDOW, f.z as it is, one family alone, one family left out",
          [("all seven (as it is)", S.sum(1))] + [(f"only {names[b]}", S[:, b]) for b in range(nblk)]
          + [(f"without {names[b]}", S.sum(1) - S[:, b]) for b in range(nblk)])

    rng = np.random.default_rng(a.seed)
    fold = rng.permutation(len(starts)) % a.folds
    ends = np.append(starts, len(S))
    s_cv = np.zeros(len(S)); ws = []
    for k in range(a.folds):
        tr = np.flatnonzero(fold != k)
        idx = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in tr])
        st_tr = np.cumsum([0] + [ends[i + 1] - ends[i] for i in tr[:-1]]).astype(np.int64)
        w = fit(S[idx], st_tr)
        ws.append(w)
        for i in np.flatnonzero(fold == k):
            s_cv[ends[i]: ends[i + 1]] = S[ends[i]: ends[i + 1]] @ w
        log(f"fold {k}: weights " + " ".join(f"{names[b]} {w[b]:.2f}" for b in range(nblk)))
    w_all = fit(S, starts)
    ws = np.array(ws)
    res["weights"] = dict(all={names[b]: round(float(w_all[b]), 4) for b in range(nblk)},
                          cv_mean={names[b]: round(float(ws[:, b].mean()), 4) for b in range(nblk)},
                          cv_std={names[b]: round(float(ws[:, b].std()), 4) for b in range(nblk)})
    table(f"3  SEVEN WEIGHTS, judged out of fold ({a.folds} folds over molecules); 'fitted on all' is optimistic, shown for reference",
          [("all seven (as it is)", S.sum(1)), ("weighted, out of fold", s_cv), ("weighted, fitted on all", S @ w_all)])
    print("   weights fitted on all: " + ", ".join(f"{names[b]} {w_all[b]:.2f} (folds {ws[:, b].mean():.2f} +- {ws[:, b].std():.2f})" for b in range(nblk)))
    r0, r1 = ranks(S.sum(1), starts), ranks(s_cv, starts)
    res["paired"] = dict(better=int((r1 < r0).sum()), worse=int((r1 > r0).sum()), same=int((r1 == r0).sum()),
                         into_top25=int(((r1 <= 25) & (r0 > 25)).sum()), out_of_top25=int(((r1 > 25) & (r0 <= 25)).sum()))
    print(f"   molecule by molecule, weighted (out of fold) against as it is: better {res['paired']['better']}, worse {res['paired']['worse']}, "
          f"same {res['paired']['same']}; into the top 25 {res['paired']['into_top25']}, out of it {res['paired']['out_of_top25']}")
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    log(f"written {a.out}.json")


if __name__ == "__main__":
    main()
