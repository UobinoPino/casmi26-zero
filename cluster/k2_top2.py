"""The top-2 swap, measured on the offline runs of the 0.487 base (cluster/k2_cases.sh).

The board's rank probes: 0.448 of the hidden molecules answered at rank 1, 0.078 at rank 2, nothing deeper. So the
only class-2 gain left is swapping ranks 1 and 2 where the answer sits second: at most +0.039, and each wrong swap
costs what a right one gains. The answer is first 5.7 times as often as second, so evidence must favour the second
candidate by more than that before a swap pays. Others have shown that every channel the ranker is built from looks
worse than chance on these cases (they are selected by those channels having failed): only evidence the ranker has
not used can win.
For every finished run this takes the molecules whose answer is at rank 1 or 2 of the final list, and for every
numeric column of the per-candidate evidence the run left (neural_candidate_features.parquet,
frozen_candidate_evidence.parquet) the difference rank 2 minus rank 1. Reported:
  counts    answer at rank 1 / 2 / deeper / absent, per run (compare 0.448 : 0.078 on the board)
  features  AUC and normalised mutual information (5 quantile bins) of each difference with "the answer is second"
  swap      a small boosted model on those differences, out of fold by molecule (5 folds, fixed seed): for each
            probability threshold the swaps made, their precision and the change in MRR; next to the oracle
    uv run python cluster/k2_top2.py RUN_DIR [RUN_DIR ...] [--out top2.json]
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

EVIDENCE = ("neural_candidate_features.parquet", "frozen_candidate_evidence.parquet")


def auc(y, x):
    """Area under the ROC curve of x for the binary y (ties: half); NaN when one class is empty."""
    y, x = np.asarray(y, bool), np.asarray(x, float)
    ok = np.isfinite(x)
    y, x = y[ok], x[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = pd.Series(x).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def nmi(y, x, bins=5):
    """Normalised mutual information (by the mean entropy) between y and x cut into quantile bins (missing: own bin)."""
    y, x = np.asarray(y, int), np.asarray(x, float)
    b = np.full(len(x), -1)
    ok = np.isfinite(x)
    if ok.sum() > bins:
        b[ok] = pd.qcut(pd.Series(x[ok]).rank(method="first"), bins, labels=False).to_numpy()
    t = pd.crosstab(y, b).to_numpy(float)
    p = t / t.sum()
    py, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(np.where(p > 0, p * np.log(p / (py * pb)), 0.0))
        h = lambda q: -np.nansum(np.where(q > 0, q * np.log(q), 0.0))
    den = (h(py) + h(pb)) / 2
    return float(mi / den) if den > 0 else 0.0


def pairs_of_run(run: Path, key_of) -> tuple[pd.DataFrame, dict]:
    truth = pd.read_csv(run / "truth.csv", dtype=str)
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    lists = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    base = {}
    if (run / "submission_baseline0465.csv").is_file():
        bs = pd.read_csv(run / "submission_baseline0465.csv", dtype=str, keep_default_na=False)
        base = {m: [x for x in s.split(";") if x] for m, s in zip(bs.molecule_id, bs.smiles)}
    ev = {}
    for name in EVIDENCE:
        f = run / name
        if f.is_file():
            e = pd.read_parquet(f)
            if {"molecule_id", "smiles"} <= set(e.columns):
                e["molecule_id"] = e.molecule_id.astype(str)
                num = [c for c in e.columns if c not in ("molecule_id", "smiles") and pd.api.types.is_numeric_dtype(e[c])
                       or pd.api.types.is_bool_dtype(e[c])]
                ev[name.split("_")[0]] = (e.drop_duplicates(["molecule_id", "smiles"]).set_index(["molecule_id", "smiles"]), num)
    rows, cnt = [], dict(rank1=0, rank2=0, deeper=0, absent=0)
    for mid, key in zip(truth.molecule_id, truth.metric_key):
        c = lists.get(mid, [])
        ks = [key_of(s) for s in c[:25]]
        r = ks.index(key) + 1 if key in ks else None
        cnt["absent" if r is None else "rank1" if r == 1 else "rank2" if r == 2 else "deeper"] += 1
        if r not in (1, 2) or len(c) < 2:
            continue
        b0 = base.get(mid, [])                          # stage 1's own leader: was the answer first there?
        row = dict(run=run.name, molecule_id=mid, y=int(r == 2), base_first=int(bool(b0) and key_of(b0[0]) == key))
        for tag, (e, num) in ev.items():
            a = e.loc[(mid, c[0])] if (mid, c[0]) in e.index else None
            b = e.loc[(mid, c[1])] if (mid, c[1]) in e.index else None
            for col in num:
                va = float(a[col]) if a is not None and pd.notna(a[col]) else np.nan
                vb = float(b[col]) if b is not None and pd.notna(b[col]) else np.nan
                row[f"{tag}.{col}"] = vb - va
        rows.append(row)
    return pd.DataFrame(rows), cnt


def swap_table(d: pd.DataFrame, feats: list, n_all: int) -> dict:
    """Out-of-fold swap model; thresholds -> swaps, precision, MRR change per molecule of the whole test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    fold = d.molecule_id.map(lambda m: zlib.crc32(str(m).encode()) % 5).to_numpy()
    X, y = d[feats].to_numpy(float), d.y.to_numpy()
    p = np.zeros(len(d))
    for k in range(5):
        tr, te = fold != k, fold == k
        if y[tr].sum() < 5 or te.sum() == 0:
            return dict(note=f"too few rank-2 cases to fit ({int(y.sum())} in all)")
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0,
                                           random_state=0).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    out = dict(oof_auc=round(auc(y, p), 4), oracle=round(0.5 * y.sum() / n_all, 4), thresholds={})
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        s = p >= t
        right, wrong = int((s & (y == 1)).sum()), int((s & (y == 0)).sum())
        out["thresholds"][str(t)] = dict(swaps=int(s.sum()), precision=round(right / max(s.sum(), 1), 3),
                                         mrr_change=round(0.5 * (right - wrong) / n_all, 4))
    return out


def fit_rule(d: pd.DataFrame, counts: dict, out: str):
    """The rule that ships: P(answer is second) = sigmoid(b0 + b_ice * d_ice + b_gl * d_gl) on the pairs where both
    forward-model differences exist (the others are never swapped). Out of fold by molecule first (per case: swaps,
    precision, MRR change at each threshold), then fitted on everything and written as JSON."""
    from sklearn.linear_model import LogisticRegression
    ice = next(c for c in d.columns if c.endswith(".ice")); gl = next(c for c in d.columns if c.endswith(".gl"))
    g = d[np.isfinite(d[ice]) & np.isfinite(d[gl])].reset_index(drop=True)
    X, y = g[[ice, gl]].to_numpy(float), g.y.to_numpy()
    fold = g.molecule_id.map(lambda m: zlib.crc32(str(m).encode()) % 5).to_numpy()
    p = np.zeros(len(g))
    for k in range(5):
        p[fold == k] = LogisticRegression(C=1.0, max_iter=1000).fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]
    GRID, pred = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), {}
    MIX = dict(c2e=0.289, c2=0.051, c2pe=0.147)        # the calibrated shares of the board (c2p: 0)
    print(f"\nRULE pairs with both scores: {len(g)} of {len(d)}; out-of-fold AUC {auc(y, p):.3f}")
    for case, gc in g.groupby("case"):
        n_case = sum(sum(c.values()) for r, c in counts.items() if f"silver-{case}-f" in r)
        pc, yc, line = p[gc.index], gc.y.to_numpy(), []
        for t in GRID:
            sw = pc >= t; right = int((sw & (yc == 1)).sum()); wrong = int((sw & (yc == 0)).sum())
            pred[t] = pred.get(t, 0.0) + MIX.get(case, 0.0) * 0.5 * (right - wrong) / n_case
            line.append(f"{t}: {int(sw.sum())} swaps, precision {right / max(sw.sum(), 1):.2f}, MRR {0.5 * (right - wrong) / n_case:+.4f}")
        print(f"RULE {case:5s} " + " | ".join(line))
    print("PRED board change by threshold (case changes x calibrated shares):",
          " | ".join(f"{t}: {v:+.4f}" for t, v in sorted(pred.items())))
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    rule = dict(b0=float(m.intercept_[0]), b_ice=float(m.coef_[0][0]), b_gl=float(m.coef_[0][1]), pairs=int(len(g)),
                rank2_share=float(y.mean()))
    Path(out).write_text(json.dumps(rule))
    print("RULE written", out, json.dumps(rule))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", default="")
    ap.add_argument("--fit-rule", default="", help="write the two-score swap rule (ICEBERG, GLACIER) to this JSON file")
    ap.add_argument("--only", default="", help="regex: only the features that match (e.g. '\\.(ice|gl)$': the two "
                    "forward models, which never saw these molecules)")
    a = ap.parse_args()
    from casmi26.metric import metric_key
    cache = {}
    def key_of(s):
        if s not in cache:
            cache[s] = metric_key(s)
        return cache[s]
    parts, counts = [], {}
    for r in a.runs:
        r = Path(r)
        if not (r / "truth.csv").is_file() or not (r / "submission.csv").is_file():
            print("skipped (no truth.csv / submission.csv):", r); continue
        d, c = pairs_of_run(r, key_of)
        parts.append(d); counts[r.name] = c
        print(r.name, c, flush=True)
    d = pd.concat(parts, ignore_index=True)
    n_all = sum(sum(c.values()) for c in counts.values())
    import re
    feats = [c for c in d.columns if c not in ("run", "molecule_id", "y", "base_first") and d[c].notna().mean() >= 0.3
             and (not a.only or re.search(a.only, c))]
    d["case"] = d.run.str.extract(r"silver-(c2[pe]*)-f")[0].fillna("?")
    print("\nwhere stage 1 had the answer (share of molecules whose answer was stage 1's leader):")
    for case, g in d.groupby("case"):
        print(f"  {case:5s} answer now rank 1: {len(g[g.y == 0]):5d}, stage-1 leader {g[g.y == 0].base_first.mean():.2f} | "
              f"answer now rank 2: {len(g[g.y == 1]):4d}, stage-1 leader {g[g.y == 1].base_first.mean():.2f}")
    tab = pd.DataFrame([dict(feature=f, coverage=round(float(d[f].notna().mean()), 2), auc=round(auc(d.y, d[f]), 3),
                             nmi=round(nmi(d.y, d[f]), 4)) for f in feats])
    if len(tab):
        tab["sep"] = (tab.auc - 0.5).abs()
        tab = tab.sort_values("sep", ascending=False).drop(columns="sep")
    tot = {k: sum(c[k] for c in counts.values()) for k in ("rank1", "rank2", "deeper", "absent")}
    print(f"\nTOP2 molecules {n_all}: {tot} | rank 1 : rank 2 = {tot['rank1'] / max(tot['rank2'], 1):.1f} (board 5.7)")
    print(tab.head(30).to_string(index=False) if len(tab) else "no per-candidate evidence files in these runs")
    sw = swap_table(d, feats, n_all) if feats else {}
    print("SWAP", json.dumps(sw))
    for case, g in d.groupby("case"):                 # the same model, fitted and judged inside one case
        n_case = sum(sum(c.values()) for r, c in counts.items() if f"silver-{case}-f" in r)
        print("SWAP", case, json.dumps(swap_table(g.reset_index(drop=True), feats, n_case) if feats else {}))
    if a.fit_rule:
        fit_rule(d, counts, a.fit_rule)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(counts=counts, total=tot, features=tab.to_dict("records"), swap=sw), indent=1))


if __name__ == "__main__":
    main()
