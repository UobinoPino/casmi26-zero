"""Ranker lab: analyse the evidence channels and search ranker strategies on cached features.

`casmi26-validate --save-features FILE` computes every candidate's features once for the class-1,
class-2 and hard class-2 (C2h) simulations (about 15 minutes). This command then works on that
file in seconds to minutes per experiment:

  1. Baselines: the hand-weighted score and every single feature used alone as the ranking.
  2. Information: mutual information I(feature; answer) per class, conditional mutual information
     given the hand-weighted score and given the fingerprint model (what a feature adds beyond
     them), and a shift ratio I(C2h) / I(C2): features whose information collapses when analogs
     are weak are the ones that did not transfer to the leaderboard.
  3. Marginal utility: out-of-fold objective when each channel group is removed (drop-one) and
     when it is added to a minimal base (add-one).
  4. Strategy search: LambdaRank, XE-NDCG and pointwise objectives, tree sizes, learning rates,
     feature sets, and two-stage re-ranking (stage one keeps the hand-weighted top k, stage two
     re-scores them: the recommender-system cascade), all by 5-fold cross-validation by molecule.
  5. Ensemble: greedy forward selection over the best strategies (z-scored scores averaged).
  6. Choice: the best of single strategies and the ensemble on the objective, re-checked with a
     second fold split; --write fits it on everything and saves ranker.json.

The objective weights each class by its value on the leaderboard; C2h gets most of the class-2
weight because it matched the leaderboard (hand-weighted C2h 0.55 vs the ~0.55 implied).

    uv run casmi26-lab --features experiments/features/v1.pkl
    uv run casmi26-lab --features experiments/features/v1.pkl --write
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

from casmi26 import paths
from casmi26.ranker import (
    FEATURE_GROUPS,
    RANKER_FILE,
    Ranker,
    _database_rows,
    _rank_desc,
    backfill,
    class_mrr,
    database_oof,
    evidence_features,
    feature_group,
    fit_database_ranker,
    fit_trees,
    fold_of,
    group_rr,
    nofp_features,
    objective,
    oof_scores,
    slot_scores,
)

DEFAULT_WEIGHTS = {"C1": 0.16, "C2": 0.09, "C2h": 0.18}
SEARCH = {
    "objective": ["lambdarank", "lambdarank", "rank_xendcg", "binary"],
    "num_leaves": [7, 15, 31],
    "learning_rate": [0.03, 0.05, 0.1],
    "rounds": [150, 300, 600],
    "min_data_in_leaf": [20, 40, 80],
    "feature_fraction": [0.5, 0.7, 0.9],
    "lambda_l2": [0.0, 1.0, 5.0],
    "stage2_k": [None, None, None, 40, 100],
}


# ---- persistence --------------------------------------------------------------------------------
def save_features(path, groups: list[dict], names: list[str], meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump({"groups": groups, "names": names, "meta": meta}, fh, protocol=4)
    return path


def shuffle_rows(groups: list[dict], seed: int = 12345) -> list[dict]:
    """Each group's candidate rows in a random order (in place). Feature files written before
    v0.16 hold the answer in row 0; any tie broken by row order then favours it."""
    rng = np.random.default_rng(seed)
    for g in groups:
        n = len(g["y"])
        perm = rng.permutation(n)
        for k, v in list(g.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
                g[k] = v[perm]
    return groups


def load_features(path, shuffle: bool = True) -> tuple[list[dict], list[str], dict]:
    with Path(path).open("rb") as fh:
        data = pickle.load(fh)
    groups = shuffle_rows(data["groups"]) if shuffle else data["groups"]
    return groups, data["names"], data.get("meta", {})


# ---- information measures -----------------------------------------------------------------------
def _entropy(counts: np.ndarray) -> float:
    """Plug-in entropy (nats) with the Miller-Madow bias correction."""
    counts = counts[counts > 0]
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return float(-(p * np.log(p)).sum() + (len(counts) - 1) / (2 * n))


def _bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    finite = np.isfinite(x)
    out = np.full(len(x), n_bins, np.int64)  # missing values: their own bin
    if finite.any():
        edges = np.unique(np.quantile(x[finite], np.linspace(0, 1, n_bins + 1)[1:-1]))
        out[finite] = np.searchsorted(edges, x[finite], side="right")
    return out


def mutual_information(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    xb = _bins(x, n_bins)
    joint = np.bincount(xb * 2 + y.astype(np.int64), minlength=(n_bins + 1) * 2)
    hx = _entropy(np.bincount(xb, minlength=n_bins + 1))
    hy = _entropy(np.bincount(y.astype(np.int64), minlength=2))
    return max(hx + hy - _entropy(joint), 0.0)


def conditional_mi(x, y, z, n_bins: int = 10, z_bins: int = 5) -> float:
    """I(X; Y | Z) = sum_z p(z) I(X; Y | Z = z), with Z binned by quantiles."""
    zb = _bins(z, z_bins)
    total = 0.0
    for b in np.unique(zb):
        m = zb == b
        if m.sum() > 20 and 0 < y[m].sum() < m.sum():
            total += m.mean() * mutual_information(x[m], y[m], n_bins)
    return total


_avg_rank_desc = _rank_desc  # ties share their average rank (see ranker._rank_desc)


def _group_rank(values: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Within-molecule rank share (0 = best), so features compare across molecules."""
    out = np.empty(len(values))
    at = 0
    for n in sizes:
        out[at : at + n] = _avg_rank_desc(values[at : at + n]) / max(n - 1, 1)
        at += n
    return out


def _varies(g: dict, j: int) -> bool:
    col = g["X"][:, j]
    col = col[np.isfinite(col)]
    return len(col) > 1 and col.min() < col.max()


def information_table(groups, names, classes, log=print) -> list[dict]:
    """Per feature and class: MI, CMI given the hand-weighted score and given the fingerprint
    model, and the single-feature MRR (either direction)."""
    rows = []
    by_class = {c: [g for g in groups if g["cls"] == c] for c in classes}
    stacked = {}
    for c, gs in by_class.items():
        sizes = [len(g["y"]) for g in gs]
        X = np.vstack([g["X"] for g in gs])
        y = np.concatenate([g["y"] for g in gs]).astype(np.int64)
        ref_lin = _group_rank(np.concatenate([g["linear"] for g in gs]), sizes)
        fp_col = names.index("fp") if "fp" in names else None
        ref_fp = _group_rank(X[:, fp_col], sizes) if fp_col is not None else None
        stacked[c] = (X, y, sizes, ref_lin, ref_fp, gs)
    hy = {c: _entropy(np.bincount(stacked[c][1], minlength=2)) for c in classes}
    for j, name in enumerate(names):
        row = {"feature": name, "group": feature_group(name)}
        for c in classes:
            X, y, sizes, ref_lin, ref_fp, gs = stacked[c]
            x = _group_rank(X[:, j], sizes)
            row[f"mi_{c}"] = mutual_information(x, y) / max(hy[c], 1e-12)
            row[f"cmi_lin_{c}"] = conditional_mi(x, y, ref_lin) / max(hy[c], 1e-12)
            if ref_fp is not None:
                row[f"cmi_fp_{c}"] = conditional_mi(x, y, ref_fp) / max(hy[c], 1e-12)
            if np.mean([_varies(g, j) for g in gs]) < 0.5:  # constant within molecules
                row[f"mrr_{c}"], row[f"dir_{c}"] = float("nan"), "c"
                continue
            up = np.mean([group_rr(np.nan_to_num(g["X"][:, j], nan=-1e9), g) for g in gs])
            down = np.mean([group_rr(np.nan_to_num(-g["X"][:, j], nan=-1e9), g) for g in gs])
            row[f"mrr_{c}"] = float(max(up, down))
            row[f"dir_{c}"] = "+" if up >= down else "-"
        if "C2" in classes and "C2h" in classes:
            row["shift"] = row["mi_C2h"] / row["mi_C2"] if row["mi_C2"] > 1e-3 else float("nan")
        rows.append(row)
    log(f"information measures for {len(names)} features x {len(classes)} classes")
    return rows


# ---- strategy evaluation ------------------------------------------------------------------------
def evaluate_spec(groups, names, spec, weights, folds=5, seed=0) -> dict:
    scores = oof_scores(groups, names, spec, folds, seed)
    mrr = class_mrr(groups, scores)
    return {"spec": spec, "mrr": mrr, "objective": objective(mrr, weights), "scores": scores}


def empty_features(groups: list[dict], names: list[str]) -> set[str]:
    """Features that are NaN everywhere (e.g. cx_* in a file saved without --cleavage): a ranker
    must not list them, or it would demand their model at inference for nothing."""
    finite = np.zeros(len(names), bool)
    for g in groups:
        finite |= np.isfinite(g["X"]).any(axis=0)
    return {n for n, f in zip(names, finite) if not f}


def drop_empty(sets: dict[str, list[str]], empty: set[str]) -> dict[str, list[str]]:
    return {k: [n for n in v if n not in empty] for k, v in sets.items()}


def feature_sets(names: list[str], utility: dict | None = None) -> dict[str, list[str]]:
    groups = {n: feature_group(n) for n in names}
    sets = {
        "all": list(names),
        "no_structure": [n for n in names if groups[n] != "structure"],
        "no_structure_formula": [n for n in names if groups[n] not in ("structure", "formula")],
        "core": [
            n
            for n in names
            if groups[n]
            in ("library", "provenance", "mass", "linear", "analog_max", "fp_core", "fp_views", "fusion", "group")
        ],
    }  # fmt: skip
    sets["evidence"] = evidence_features(names)
    connectivity = [n for n in sets["evidence"] if feature_group(n) == "connectivity"]
    if connectivity:  # the same set without the connectivity evidence, for the comparison
        sets["evidence_nocx"] = [n for n in sets["evidence"] if n not in connectivity]
    fresh = [n for n in sets["evidence"] if feature_group(n) in NEW_GROUPS]
    if fresh:  # the v0.15 evidence set: the ranker without any class-2 connectivity work
        sets["evidence_core"] = [n for n in sets["evidence"] if n not in fresh]
    c2 = [n for n in sets["evidence"] if feature_group(n) in C2_GROUPS]
    if any(feature_group(n) == "isorank" for n in c2):  # the class-2 choice on v6 (see README 10g)
        sets["evidence_c2"] = sets["evidence_core"] + c2
    if utility:
        helpful = {g for g, d in utility.items() if d < 0}  # removing it hurt: it helps
        robust = [n for n in names if groups[n] in helpful or groups[n] in ("linear", "provenance")]
        if len(robust) >= 5:
            sets["robust"] = robust
    return sets


def ablation(groups, names, weights, base_spec, folds, log=print) -> dict:
    """Drop-one and add-one objective change per channel group."""
    present = sorted({feature_group(n) for n in names})
    full = evaluate_spec(groups, names, base_spec, weights, folds)["objective"]
    minimal = [n for n in names if feature_group(n) in ("linear", "provenance", "mass")]
    base_min = evaluate_spec(groups, names, {**base_spec, "features": minimal}, weights, folds)
    drop, add = {}, {}
    for grp in present:
        keep = [n for n in names if feature_group(n) != grp]
        if keep and len(keep) < len(names):
            spec = {**base_spec, "features": keep}
            drop[grp] = evaluate_spec(groups, names, spec, weights, folds)["objective"] - full
        extra = [n for n in names if feature_group(n) == grp and n not in minimal]
        if extra:
            spec = {**base_spec, "features": minimal + extra}
            add[grp] = (
                evaluate_spec(groups, names, spec, weights, folds)["objective"]
                - base_min["objective"]
            )
        log(f"  {grp:<14} drop-one {drop.get(grp, 0):+.4f}   add-one {add.get(grp, 0):+.4f}")
    return {"full": full, "minimal": base_min["objective"], "drop": drop, "add": add}


def _zscore(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def greedy_ensemble(results: list[dict], groups, weights, max_members: int = 4) -> dict:
    """Caruana-style forward selection (with replacement) over candidate strategies' OOF scores."""
    pool = [r for r in results if not r["spec"].get("stage2_k")][:8]
    if not pool:
        return {}
    chosen: list[int] = []
    best_obj, best_mrr = -1.0, {}
    for _ in range(max_members):
        step_best = None
        for i in range(len(pool)):
            members = chosen + [i]
            scores = [
                np.mean([_zscore(pool[m]["scores"][g]) for m in members], axis=0)
                for g in range(len(groups))
            ]
            mrr = class_mrr(groups, scores)
            obj = objective(mrr, weights)
            if step_best is None or obj > step_best[0]:
                step_best = (obj, i, mrr)
        if step_best[0] <= best_obj + 1e-6:
            break
        best_obj, best_mrr = step_best[0], step_best[2]
        chosen.append(step_best[1])
    counts = {i: chosen.count(i) for i in set(chosen)}
    return {
        "members": [(pool[i]["spec"], n) for i, n in counts.items()],
        "objective": best_obj,
        "mrr": best_mrr,
    }


def paired_ci(groups, a_scores, b_scores, cls, n_boot=2000, seed=0) -> tuple[float, float, float]:
    """Mean and 95% interval of the per-molecule reciprocal-rank difference b - a in one class."""
    d = np.array(
        [
            group_rr(b, g) - group_rr(a, g)
            for g, a, b in zip(groups, a_scores, b_scores)
            if g["cls"] == cls
        ]
    )
    if len(d) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def random_specs(n: int, sets: dict, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    specs = []
    for _ in range(n):
        pick = {k: v[int(rng.integers(len(v)))] for k, v in SEARCH.items()}
        name = list(sets)[int(rng.integers(len(sets)))]
        specs.append(
            {
                "features": sets[name],
                "set": name,
                "params": {
                    k: pick[k]
                    for k in (
                        "objective",
                        "num_leaves",
                        "learning_rate",
                        "min_data_in_leaf",
                        "feature_fraction",
                        "lambda_l2",
                    )
                },
                "rounds": pick["rounds"],
                "seeds": 1,
                "stage2_k": pick["stage2_k"],
            }
        )
    return specs


def describe_spec(spec: dict) -> str:
    p = spec.get("params", {})
    stage = f" stage2@{spec['stage2_k']}" if spec.get("stage2_k") else ""
    return (
        f"{spec.get('set', '?')}: {p.get('objective', 'lambdarank')} leaves {p.get('num_leaves', 15)} "
        f"lr {p.get('learning_rate', 0.05)} x{spec.get('rounds', 300)} min {p.get('min_data_in_leaf', 40)} "
        f"ff {p.get('feature_fraction', 0.8)} l2 {p.get('lambda_l2', 1.0)}{stage}"
    )


# ---- database scope -----------------------------------------------------------------------------
DATABASE_SPECS = [
    ({}, 300),
    ({"num_leaves": 7, "min_data_in_leaf": 80}, 150),
]


def pool_mrr(groups: list[dict], scores: list, names: list[str], cls: str) -> float:
    """MRR within the database entries only (the order the database-scope ranker controls)."""
    it = names.index("is_train")
    rr = []
    for g, s in zip(groups, scores):
        if g["cls"] != cls:
            continue
        db = g["X"][:, it] == 0
        sub = {k: (v[db] if isinstance(v, np.ndarray) and len(v) == len(db) else v)
               for k, v in g.items()}  # fmt: skip
        rr.append(group_rr(s[db], sub))
    return float(np.mean(rr)) if rr else float("nan")


def averaged_rr(groups, names, spec, folds: int, splits: int, seed: int, oof=None):
    """Per-group reciprocal rank averaged over `splits` fold splits (each fold's ranker a bag of
    spec["seeds"] boosters): one fold split with one seed moves the objective by up to +-0.002 on
    250 molecules, as much as the effects we look for. Returns (mean rr per group, objective-ready
    class MRR per split)."""
    oof = oof or database_oof
    runs = [oof(groups, names, spec, folds, seed + s) for s in range(splits)]
    rr = np.mean([[group_rr(sc, g) for g, sc in zip(groups, run)] for run in runs], axis=0)
    with warnings.catch_warnings():  # groups without a panel stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        panel = np.nanmean([panel_rr(groups, run) for run in runs], axis=0)
    averaged_rr.last_panel = panel  # the isomer-panel reciprocal ranks of the same runs
    return rr, [class_mrr(groups, run) for run in runs]


def panel_rr(groups, scores: list, cap: int = 30) -> np.ndarray:
    """Per group: reciprocal rank of the answer among itself and its `cap` best same-formula rivals
    (database entries with its exact mass, first-stage order = the hand-weighted score), ordered by
    `scores`; NaN for class 1 and groups without such a panel. The 5th-placed team's development
    metric: easy decoys no longer dilute the differences between rankers."""
    out = np.full(len(groups), np.nan)
    for i, (g, sc) in enumerate(zip(groups, scores)):
        if g["cls"] == "C1" or not g["y"].any():
            continue
        a = int(np.flatnonzero(g["y"])[0])
        same = np.isclose(g["err"], g["err"][a], rtol=0, atol=1e-6) & (g["tier"] == g["tier"][a])
        rivals = np.flatnonzero(same & (np.arange(len(same)) != a))
        if not len(rivals):
            continue
        rivals = rivals[np.argsort(-np.asarray(g["linear"])[rivals], kind="stable")][:cap]
        pick = np.r_[a, rivals]
        k = len(pick)
        sub = {"y": np.r_[1, np.zeros(k - 1)], "tier": np.zeros(k), "err": np.zeros(k),
               "nspec": np.zeros(k)}  # fmt: skip
        out[i] = group_rr(np.asarray(sc, np.float64)[pick], sub)
    return out


def panel_mean(groups, rr_panel: np.ndarray) -> dict:
    cls = np.array([g["cls"] for g in groups])
    return {c: float(np.nanmean(rr_panel[cls == c])) for c in ("C2", "C2h") if (cls == c).any()}


def mrr_of(groups, rr: np.ndarray) -> dict:
    cls = np.array([g["cls"] for g in groups])
    return {c: float(rr[cls == c].mean()) for c in sorted(set(cls))}


def paired_objective(groups, rr_a: np.ndarray, rr_b: np.ndarray, weights: dict,
                     n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Objective change b - a with a 95% interval, bootstrapping molecules (a molecule's C2 and
    C2h groups move together)."""
    cls = np.array([g["cls"] for g in groups])
    gold = np.array([g["gold"] for g in groups])
    count = {c: max((cls == c).sum(), 1) for c in set(cls)}
    golds = np.unique(gold)
    contrib = np.zeros(len(golds))
    where = {m: i for i, m in enumerate(golds)}
    for i, g in enumerate(groups):
        contrib[where[gold[i]]] += weights.get(g["cls"], 0.0) * (rr_b[i] - rr_a[i]) / count[g["cls"]]
    contrib *= len(golds)  # mean over molecules = objective change
    rng = np.random.default_rng(seed)
    boots = rng.choice(contrib, (n_boot, len(contrib))).mean(1)
    return float(contrib.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def database_lab(groups, names, meta, weights, sets: dict, args, log) -> dict:
    """Rankers that only reorder database entries among themselves, inside the hand-weighted
    slots: class 1 and the train/database interleaving stay exactly as hand-weighted.

    Every setting is scored on shuffled rows (ties never favour the answer), averaged over
    --splits fold splits with a --bag of boosters each, and compared with paired intervals."""
    classes = sorted({g["cls"] for g in groups})
    splits, bag = max(args.splits, 1), max(args.bag, 1)
    linear = [g["linear"] for g in groups]
    rr_lin = np.array([group_rr(s, g) for g, s in zip(groups, linear)])
    base = mrr_of(groups, rr_lin)
    base_panel = panel_mean(groups, panel_rr(groups, linear))
    log("isomer panel (answer + its 30 best same-formula rivals), hand-weighted: "
        + "  ".join(f"{c} {v:.3f}" for c, v in base_panel.items()))  # fmt: skip
    db_classes = [c for c in classes if c != "C1"]
    base_pool = {c: pool_mrr(groups, linear, names, c) for c in db_classes}
    log("hand-weighted: " + "  ".join(f"{c} {v:.3f}" for c, v in base.items())
        + "  | database entries only: " + "  ".join(f"{c} {v:.3f}" for c, v in base_pool.items())
        + f"  | objective {objective(base, weights):.4f}")  # fmt: skip
    log(f"each setting: {splits} fold splits x {bag}-booster bags, rows shuffled")
    results = []
    for name, feats in sets.items():
        for params, rounds in DATABASE_SPECS:
            spec = {"features": feats, "set": name, "params": params, "rounds": rounds, "seeds": bag}
            rr, per_split = averaged_rr(groups, names, spec, args.folds, splits, args.seed)
            panel = averaged_rr.last_panel
            mrr = mrr_of(groups, rr)
            objs = [objective(m, weights) for m in per_split]
            delta = paired_objective(groups, rr_lin, rr, weights)
            res = {"spec": spec, "mrr": mrr, "objective": objective(mrr, weights), "rr": rr,
                   "split_objectives": objs, "vs_hand": delta, "panel_rr": panel,
                   "panel": panel_mean(groups, panel)}  # fmt: skip
            results.append(res)
            log(f"  {res['objective']:.4f} (splits {min(objs):.4f}-{max(objs):.4f})  "
                + " ".join(f"{c} {v:.3f}" for c, v in mrr.items())
                + "  | panel " + " ".join(f"{c} {v:.3f}" for c, v in res["panel"].items())
                + f"  | vs hand-weighted {delta[0]:+.4f} [{delta[1]:+.4f}, {delta[2]:+.4f}]"
                + f"  {describe_spec(spec)}")  # fmt: skip
    best = max(results, key=lambda r: r["objective"])
    by_set = {}
    for r in results:
        name = r["spec"]["set"]
        if name not in by_set or r["objective"] > by_set[name]["objective"]:
            by_set[name] = r
    if "evidence" in by_set and "evidence_nocx" in by_set:
        a, b = by_set["evidence_nocx"], by_set["evidence"]
        gain, lo, hi = paired_objective(groups, a["rr"], b["rr"], weights)
        print("\nconnectivity evidence: objective "
              f"{b['objective']:.4f} with vs {a['objective']:.4f} without: {gain:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] (" + ", ".join(
                  f"{c} {b['mrr'][c] - a['mrr'][c]:+.3f}" for c in db_classes) + ")")  # fmt: skip
        helps = gain >= 0.003 and lo > 0
        print("VERDICT: " + (f"connectivity helps ({gain:+.4f}, interval above 0): --write --out "
                             "src/casmi26/ranker_c2.json with --sets evidence" if helps else
                             f"connectivity does not help reliably ({gain:+.4f} [{lo:+.4f}, "
                             f"{hi:+.4f}]): skip it"))  # fmt: skip
    c2_set = "evidence_c2" if "evidence_c2" in by_set else "evidence"
    if c2_set in by_set and "evidence_core" in by_set:
        a, b = by_set["evidence_core"], by_set[c2_set]
        gain, lo, hi = paired_objective(groups, a["rr"], b["rr"], weights)
        print(f"\nclass-2 connectivity work ({c2_set} vs evidence_core): objective "
              f"{b['objective']:.4f} with vs {a['objective']:.4f} without: {gain:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] (" + ", ".join(
                  f"{c} {b['mrr'][c] - a['mrr'][c]:+.3f}" for c in db_classes) + ")")  # fmt: skip
        d = b["panel_rr"] - a["panel_rr"]
        d = d[np.isfinite(d)]
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 and d.std() > 0 else 0.0
        print(f"isomer panel (answer + 30 best rivals, C2 and C2h): {d.mean():+.3f} (paired t "
              f"{t:+.1f}, n {len(d)})")  # fmt: skip
        helps = gain >= 0.003 and lo > 0
        print("VERDICT (class 2): " + (
            f"it helps ({gain:+.4f}, interval above 0): --sets {c2_set} --write --out "
            "src/casmi26/ranker_c2.json, then kaggle/submit-fusion-c2" if helps else
            f"not reliably ({gain:+.4f} [{lo:+.4f}, {hi:+.4f}]): no class-2 submission yet"))  # fmt: skip
    print(f"\nchosen: {describe_spec(best['spec'])}: objective {best['objective']:.4f} "
          f"(splits {min(best['split_objectives']):.4f}-{max(best['split_objectives']):.4f}) vs "
          f"hand-weighted {objective(base, weights):.4f}: {best['vs_hand'][0]:+.4f} "
          f"[{best['vs_hand'][1]:+.4f}, {best['vs_hand'][2]:+.4f}]")  # fmt: skip
    strip = ("rr", "panel_rr")
    report = {"scope": "database", "hand_weighted": {"mrr": base, "pool": base_pool},
              "splits": splits, "bag": bag,
              "search": [{k: v for k, v in r.items() if k not in strip} for r in results],
              "choice": best["spec"]}  # fmt: skip
    if args.write:
        cv = {c: {"ranker": best["mrr"][c], "linear": base[c]} for c in classes}
        ranker_meta = {**meta, "cv": cv, "choice": describe_spec(best["spec"]),
                       "objective": best["objective"], "weights": weights,
                       "evaluation": f"shuffled rows, {splits} splits x {bag} boosters"}  # fmt: skip
        ranker = fit_database_ranker(groups, names, best["spec"], ranker_meta, seeds=5)
        out = args.out or RANKER_FILE
        ranker.save(out)
        log(f"wrote {out} (database scope, {ranker.n_models} models)")
    return report


# ---- discover: what each feature adds to the ranker, and on which molecules -------------------
NEW_GROUPS = ("connectivity", "fragtree", "fraglearn", "isorank")
# v6, 5 splits x 3 boosters, vs the fixes-only ranker: + isorank + fragtree +0.0052 [+0.0014,
# +0.0092]; adding fraglearn or connectivity diluted it (+0.0034, +0.0031, intervals across 0)
C2_GROUPS = ("isorank", "fragtree")


def _db_rank_share(g: dict, score: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Rank share (0 = best) of each database row by `score` among the database rows."""
    out = np.full(len(db), np.nan)
    if db.any():
        out[db] = _rank_desc(np.asarray(score, np.float64)[db]) / max(db.sum() - 1, 1)
    return out


def _pair_rr(x: np.ndarray, y: np.ndarray) -> float:
    """Reciprocal rank of the answer by x alone (ties: expected over a random order)."""
    n = len(x)
    g = {"y": y, "tier": np.zeros(n), "err": np.zeros(n), "nspec": np.zeros(n)}
    return group_rr(np.nan_to_num(x, nan=-1e9), g)


def discover_lab(groups, names, weights, sets: dict, args, log) -> dict:
    """Every feature measured against the ranker we have: isomer MRR alone, MI and conditional MI
    given the base ranker's out-of-fold score, fixes on the base ranker's misses vs breaks on its
    hits, and the marginal utility (add-one, drop-one) of each new feature group."""
    it = names.index("is_train")
    splits, bag = max(args.splits, 1), max(args.bag, 1)
    full = sets.get("evidence", list(names))
    new = {grp: [n for n in full if feature_group(n) == grp] for grp in NEW_GROUPS}
    new = {k: v for k, v in new.items() if v}
    base = [n for n in full if feature_group(n) not in new]
    log(f"base ranker: {len(base)} features (evidence without {', '.join(new) or 'nothing'}); "
        f"new groups: " + ", ".join(f"{k} {len(v)}" for k, v in new.items()))  # fmt: skip
    spec = {"features": base, "set": "base", "params": {}, "rounds": 300, "seeds": bag}
    runs = [database_oof(groups, names, spec, args.folds, args.seed + k) for k in range(splits)]
    rr_base = np.mean([[group_rr(sc, g) for g, sc in zip(groups, run)] for run in runs], axis=0)
    log("base ranker: " + "  ".join(f"{c} {v:.3f}" for c, v in mrr_of(groups, rr_base).items())
        + f"  objective {objective(mrr_of(groups, rr_base), weights):.4f}")  # fmt: skip

    # per group: database rows, the base score as a rank share, the base winner and runner-up
    panel = []
    for gi, g in enumerate(groups):
        if g["cls"] == "C1" or not g["y"].any():
            continue
        db = g["X"][:, it] == 0
        if db.sum() < 2 or not g["y"][db].any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            share = np.nanmean([_db_rank_share(g, run[gi], db) for run in runs], axis=0)
        order = np.flatnonzero(db)[np.argsort(share[db], kind="stable")]
        ans = np.flatnonzero(g["y"].astype(bool) & db)[0]
        other = [i for i in order if i != ans]
        err = g["err"]
        iso = db & np.isclose(err, err[ans], rtol=0, atol=1e-6)  # the answer's formula
        top5 = order[:5]
        panel.append({"gi": gi, "db": db, "share": share, "ans": ans, "iso": iso,
                      "miss": order[0] != ans, "rival": other[0] if other else None,
                      "top5": top5 if ans in top5 else None})  # fmt: skip
    n_miss = sum(p["miss"] for p in panel)
    in5 = [p for p in panel if p["top5"] is not None]
    base5 = np.mean([1.0 / (1 + list(p["top5"]).index(p["ans"])) for p in in5]) if in5 else np.nan
    log(f"miss panel: {n_miss} misses and {len(panel) - n_miss} hits among the database answers "
        "(winner = best database entry by the base ranker)")  # fmt: skip

    # information and the miss panel, per feature
    ys = np.concatenate([groups[p["gi"]]["y"][p["db"]] for p in panel]).astype(np.int64)
    zs = np.concatenate([p["share"][p["db"]] for p in panel])
    hy = _entropy(np.bincount(ys, minlength=2))
    rows = []
    for j, name in enumerate(names):
        if name in ("is_train",):
            continue
        xs = np.concatenate([_db_rank_share(groups[p["gi"]], groups[p["gi"]]["X"][:, j], p["db"])
                             [p["db"]] for p in panel])  # fmt: skip
        if not np.isfinite(groups[panel[0]["gi"]]["X"][:, j]).any() and not np.isfinite(
                np.concatenate([groups[p["gi"]]["X"][:, j] for p in panel])).any():  # fmt: skip
            continue
        mi = mutual_information(-xs, ys) / max(hy, 1e-12)
        cmi = conditional_mi(-xs, ys, -zs, z_bins=20) / max(hy, 1e-12)
        up = np.mean([_pair_rr(groups[p["gi"]]["X"][p["iso"], j], groups[p["gi"]]["y"][p["iso"]])
                      for p in panel])  # fmt: skip
        down = np.mean([_pair_rr(-groups[p["gi"]]["X"][p["iso"], j],
                                 groups[p["gi"]]["y"][p["iso"]]) for p in panel])  # fmt: skip
        sign = 1.0 if up >= down else -1.0
        top5 = np.mean([_pair_rr(sign * groups[p["gi"]]["X"][p["top5"], j],
                                 groups[p["gi"]]["y"][p["top5"]]) for p in in5]) if in5 else np.nan
        fixes = breaks = 0.0
        for p in panel:
            if p["rival"] is None:
                continue
            x = sign * groups[p["gi"]]["X"][:, j]
            a, r = x[p["ans"]], x[p["rival"]]
            if not (np.isfinite(a) and np.isfinite(r)):
                continue
            better = 1.0 if a > r else (0.5 if a == r else 0.0)
            if p["miss"]:
                fixes += better
            else:
                breaks += 1.0 - better
        rows.append({"feature": name, "group": feature_group(name), "iso_mrr": max(up, down),
                     "dir": "+" if sign > 0 else "-", "mi": mi, "cmi": cmi,
                     "fix": fixes / max(n_miss, 1), "brk": breaks / max(len(panel) - n_miss, 1),
                     "net": (fixes - breaks) / max(len(panel), 1), "top5": top5})  # fmt: skip
    print(f"\nre-ranking the base ranker's top 5 (answer inside for {len(in5)} of {len(panel)}): "
          f"base MRR there {base5:.3f}")  # fmt: skip
    print(f"\n{'feature':<22}{'group':<14}{'isoMRR':>8}{'MI':>8}{'CMI|base':>10}{'top5':>7}"
          f"{'fix':>7}{'break':>7}{'net':>8}")  # fmt: skip
    shown = sorted(rows, key=lambda r: -r["cmi"])
    keep = [r for r in shown if r["group"] in new][:40] + [r for r in shown if r["group"] not in new][:15]
    for r in sorted(keep, key=lambda r: -r["cmi"]):
        print(f"{r['feature'][:21]:<22}{r['group']:<14}{r['iso_mrr']:>7.3f}{r['dir']}"
              f"{r['mi']:>8.4f}{r['cmi']:>10.4f}{r['top5']:>7.3f}{r['fix']:>7.2f}{r['brk']:>7.2f}"
              f"{r['net']:>+8.3f}")  # fmt: skip
    print("isoMRR: the feature alone ranking the answer among its database isomers; CMI|base: "
          "information about the answer beyond the base ranker's score (share of H(answer));\n"
          "top5: MRR when the feature alone re-orders the base ranker's top 5 (vs the base "
          f"{base5:.3f});\n"
          "fix / break: share of the base ranker's misses where the feature puts the answer above "
          "the winner / of its hits where it puts the runner-up above the answer.")  # fmt: skip

    # marginal utility of each new group (averaged over splits, paired intervals)
    utility = {}
    if new and not args.skip_ablation:
        print("\nmarginal utility (objective change, paired 95% interval):")
        rr_full, _ = averaged_rr(groups, names, {**spec, "features": full, "set": "full"},
                                 args.folds, splits, args.seed)  # fmt: skip
        d = paired_objective(groups, rr_base, rr_full, weights)
        print(f"  all new groups       {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
        utility["all"] = d
        for grp, feats in new.items():
            rr_add, _ = averaged_rr(groups, names, {**spec, "features": base + feats},
                                    args.folds, splits, args.seed)  # fmt: skip
            rr_drop, _ = averaged_rr(groups, names, {**spec, "features": [
                n for n in full if n not in feats]}, args.folds, splits, args.seed)  # fmt: skip
            add = paired_objective(groups, rr_base, rr_add, weights)
            drop = paired_objective(groups, rr_full, rr_drop, weights)
            utility[grp] = {"add": add, "drop": drop}
            print(f"  {grp:<14} add-one {add[0]:+.4f} [{add[1]:+.4f}, {add[2]:+.4f}]   "
                  f"drop-one {drop[0]:+.4f} [{drop[1]:+.4f}, {drop[2]:+.4f}]")  # fmt: skip
    return {"scope": "discover", "features": rows, "utility": utility,
            "base": mrr_of(groups, rr_base), "misses": n_miss, "panel": len(panel)}


# ---- mix: a second database-scope ranker without fingerprint features --------------------------
MIX_FILE = RANKER_FILE.with_name("ranker_mix.json")
MIX_WEIGHTS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.0)


def align(groups: list[dict], names: list[str], target: list[str]) -> list[dict]:
    """Groups with their columns in `target` order (NaN where a feature is missing)."""
    idx = [names.index(n) if n in names else -1 for n in target]
    out = []
    for g in groups:
        X = np.full((len(g["X"]), len(target)), np.nan, np.float32)
        for j, i in enumerate(idx):
            if i >= 0:
                X[:, j] = g["X"][:, i]
        out.append({**g, "X": X})
    return out


def inner_oof(groups, names, spec, folds=5, seed=0, extra=None) -> list:
    """Out-of-fold scores of each group's database rows (the order inside the database slots),
    from a ranker trained on the other folds' database rows (plus `extra` training groups, already
    database-only and in `names` order, in every fold)."""
    it = names.index("is_train")
    cols = [names.index(x) for x in spec["features"]]
    fold = fold_of(groups, folds, seed)
    out: list = [None] * len(groups)
    for f in range(folds):
        train = [_database_rows(g, it) for g, k in zip(groups, fold) if k != f and g["cls"] != "C1"]
        trees = fit_trees(train + (extra or []), cols, spec.get("params", {}),
                          spec.get("rounds", 300), spec.get("seeds", 1))  # fmt: skip
        for i in np.flatnonzero(fold == f):
            db = groups[i]["X"][:, it] == 0
            out[i] = trees.predict(groups[i]["X"][db][:, cols]) if db.any() else np.zeros(0)
    return out


def blend(groups, names, a: list, b: list, w: float) -> list:
    """Final scores with the database rows ordered by w z(a) + (1 - w) z(b) inside the
    hand-weighted slots: what Ranker.predict does with two members weighted w and 1 - w."""
    it = names.index("is_train")
    out = []
    for g, sa, sb in zip(groups, a, b):
        is_train = g["X"][:, it] == 1
        inner = np.asarray(g["linear"], np.float64).copy()
        if (~is_train).any():
            inner[~is_train] = w * _zscore(np.asarray(sa)) + (1 - w) * _zscore(np.asarray(sb))
        out.append(slot_scores(g, is_train, inner))
    return out


def mix_lab(groups, names, meta, weights, args, log) -> dict:
    """The shipped database-scope ranker (fingerprint features, trained on enveda-np-examples)
    blended with a ranker without fingerprint features trained on simulations from other
    libraries (--mix files: their golds are in the fingerprint models' training data, so those
    features would be in-sample there). Scored on --features (enveda-np-examples, held out from the
    fingerprint models), out of fold where it trains on them."""
    classes = sorted({g["cls"] for g in groups})
    db_classes = [c for c in classes if c != "C1"]
    shipped = Ranker.load()
    fp_feats = [f for f in (shipped.names if shipped else evidence_features(names)) if f in names]
    fp_spec = {"features": fp_feats, "set": "shipped", "params": {}, "rounds": 300, "seeds": 1}
    empty = empty_features(groups, names)
    nf = [n for n in nofp_features(names) if n not in empty]
    base = class_mrr(groups, [g["linear"] for g in groups])
    log("hand-weighted: " + "  ".join(f"{c} {v:.3f}" for c, v in base.items())
        + f"  objective {objective(base, weights):.4f}")  # fmt: skip
    log(f"fingerprint member: {len(fp_feats)} features (the shipped ranker's); out of fold")
    fp_inner = inner_oof(groups, names, fp_spec, args.folds, args.seed)

    mix_train: list[dict] = []
    for path in args.mix:
        g2, n2, m2 = load_features(path)
        n2 = backfill(g2, n2)
        missing = [f for f in nf if f not in n2]
        if missing:
            raise SystemExit(f"{path} lacks {missing}: re-run casmi26-validate --save-features")
        it2 = n2.index("is_train")
        rows = [_database_rows(g, it2) for g in g2 if g["cls"] != "C1"]
        for g in rows:
            g["weight"] = weights.get(g["cls"], 0.0)
        rows = align(rows, n2, names)
        n_ans = sum(bool(g["y"].any()) for g in rows)
        log(f"mix {Path(path).name}: {len(rows)} database groups ({n_ans} with the answer); "
            f"fingerprint model {'ON (its features are not used)' if m2.get('uses_fp') else 'off'}")  # fmt: skip
        mix_train += rows

    variants: dict[str, list] = {}
    specs = {"default": ({}, 300), "small": ({"num_leaves": 7, "min_data_in_leaf": 80}, 150)}
    for sname, (params, rounds) in specs.items():
        spec = {"features": nf, "set": "nofp", "params": params, "rounds": rounds, "seeds": 1}
        variants[f"np-only/{sname}"] = (spec, "np", inner_oof(groups, names, spec, args.folds, args.seed))
        if mix_train:
            it = names.index("is_train")
            cols = [names.index(x) for x in nf]
            trees = fit_trees(mix_train, cols, params, rounds, 1)
            mix_only = [trees.predict(g["X"][g["X"][:, it] == 0][:, cols]) for g in groups]
            variants[f"mix/{sname}"] = (spec, "mix", mix_only)
            variants[f"mix+np/{sname}"] = (
                spec, "mix+np", inner_oof(groups, names, spec, args.folds, args.seed, mix_train)
            )  # fmt: skip

    results = []
    ref = None
    print(f"\n{'variant':<18}{'w_fp':>6}{'objective':>11}" + "".join(f"{c:>8}" for c in classes))
    for vname, (spec, source, inner) in variants.items():
        for w in MIX_WEIGHTS:
            scores = blend(groups, names, fp_inner, inner, w)
            mrr = class_mrr(groups, scores)
            res = {"variant": vname, "source": source, "spec": spec, "w": w, "mrr": mrr,
                   "objective": objective(mrr, weights), "scores": scores}  # fmt: skip
            results.append(res)
            if w == 1.0 and ref is None:
                ref = res
            print(f"{vname:<18}{w:>6.2f}{res['objective']:>11.4f}"
                  + "".join(f"{mrr[c]:>8.3f}" for c in classes))  # fmt: skip
    best = max(results, key=lambda r: r["objective"])
    gain = best["objective"] - ref["objective"]
    print(f"\nfingerprint ranker alone (w 1.0, = v0.10.1 out of fold): {ref['objective']:.4f}")
    print(f"best: {best['variant']} w_fp {best['w']:.2f}: {best['objective']:.4f} ({gain:+.4f})")
    for c in db_classes:
        mean, lo, hi = paired_ci(groups, ref["scores"], best["scores"], c)
        print(f"  {c}: {mean:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    recheck = None
    if best["w"] < 1.0:  # the same choice on another fold split
        spec, source = best["spec"], best["source"]
        fp2 = inner_oof(groups, names, fp_spec, args.folds, args.seed + 1)
        if source == "mix":
            inner2 = variants[best["variant"]][2]
        else:
            inner2 = inner_oof(groups, names, spec, args.folds, args.seed + 1,
                               mix_train if source == "mix+np" else None)  # fmt: skip
        ref2 = objective(class_mrr(groups, blend(groups, names, fp2, inner2, 1.0)), weights)
        new2 = objective(class_mrr(groups, blend(groups, names, fp2, inner2, best["w"])), weights)
        recheck = new2 - ref2
        print(f"second fold split: {recheck:+.4f}")
    worth = best["w"] < 1.0 and gain >= 0.002 and (recheck is None or recheck > 0)
    print("VERDICT: " + ("submit kaggle/submit-mix (expected leaderboard change about "
                         f"{gain:+.4f})" if worth else "no reliable gain: skip the phase 2 submission"))  # fmt: skip
    report = {"scope": "mix", "mix_files": [str(p) for p in args.mix], "reference": ref["objective"],
              "best": {k: v for k, v in best.items() if k != "scores"}, "gain": gain,
              "recheck": recheck, "worth": worth,
              "search": [{k: v for k, v in r.items() if k != "scores"} for r in results]}  # fmt: skip
    if args.write:
        if shipped is None:
            raise SystemExit("--scope mix --write needs the shipped ranker.json")
        spec, source = best["spec"], best["source"]
        cols = [names.index(x) for x in spec["features"]]
        train = [] if source == "mix" else [
            {**_database_rows(g, names.index("is_train"))} for g in groups if g["cls"] != "C1"]
        train += [] if source == "np" else mix_train
        trees = fit_trees(train, cols, spec["params"], spec["rounds"], 5)
        members = [{**m, "weight": best["w"] * m["weight"] / sum(x["weight"] for x in shipped.members)}
                   for m in shipped.members]  # fmt: skip
        members.append({"trees": trees, "features": list(spec["features"]), "weight": 1 - best["w"]})
        mix_meta = {k: v for k, v in report.items() if k != "search"}
        cv = {c: {"ranker": best["mrr"][c], "linear": base[c]} for c in classes}
        ranker = Ranker(members, {**shipped.meta, "scope": "database", "cv": cv, "mix": mix_meta})
        out = args.out or MIX_FILE
        ranker.save(out)
        log(f"wrote {out} ({len(members)} members: shipped ranker x{best['w']:.2f}, "
            f"{best['variant']} x{1 - best['w']:.2f})")  # fmt: skip
    return report


# ---- main ---------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Analyse channels and choose the ranker")
    parser.add_argument("--features", type=Path, required=True, help="from --save-features")
    parser.add_argument(
        "--weights",
        default=",".join(f"{k}={v}" for k, v in DEFAULT_WEIGHTS.items()),
        help="objective: leaderboard value per unit of MRR per class",
    )
    parser.add_argument("--budget", type=int, default=30, help="random strategies to evaluate")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument(
        "--scope",
        default="all",
        choices=("all", "database", "mix", "discover"),
        help="database: rankers that only reorder database entries inside the hand-weighted "
        "slots; mix: the shipped database ranker blended with one without fingerprint features, "
        "trained on --mix feature files",
    )
    parser.add_argument(
        "--mix",
        type=Path,
        action="append",
        default=[],
        help="mix: feature files from other libraries (casmi26-validate --lib X --np-like "
        "--exclude-lib enveda-np-examples --save-features FILE, without --fp-model)",
    )
    parser.add_argument(
        "--sets",
        default=None,
        help="comma list of feature sets to search (all, no_structure, no_structure_formula, "
        "core, robust, evidence); default: all of them",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits", type=int, default=3,
                        help="database scope: fold splits averaged per setting")  # fmt: skip
    parser.add_argument("--bag", type=int, default=3,
                        help="database scope: boosters (seeds) per fold ranker")  # fmt: skip
    parser.add_argument("--write", action="store_true", help="fit the choice and save ranker.json")
    parser.add_argument("--out", type=Path, default=None, help="ranker file (default: package)")
    args = parser.parse_args(argv)

    start = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - start:7.1f}s] {message}", flush=True)

    groups, names, meta = load_features(args.features)
    names = backfill(groups, names)
    weights = {k: float(v) for k, v in (item.split("=") for item in args.weights.split(","))}
    classes = sorted({g["cls"] for g in groups})
    weights = {c: w for c, w in weights.items() if c in classes}
    for g in groups:
        g["weight"] = weights.get(g["cls"], 0.0)
    counts = ", ".join(f"{c} {sum(g['cls'] == c for g in groups)}" for c in classes)
    log(f"{len(groups)} groups ({counts}), {len(names)} features; objective weights {weights}")
    report: dict = {"features_file": str(args.features), "weights": weights, "meta": meta}
    if args.scope == "mix":
        report.update(mix_lab(groups, names, meta, weights, args, log))
        _save_report(report, args, log)
        return report
    if args.scope == "discover":
        sets = drop_empty(feature_sets(names), empty_features(groups, names))
        report.update(discover_lab(groups, names, weights, sets, args, log))
        _save_report(report, args, log)
        return report
    if args.scope == "database":
        sets = drop_empty(feature_sets(names), empty_features(groups, names))
        if args.sets:
            wanted = [x.strip() for x in args.sets.split(",") if x.strip()]
            sets = {k: v for k, v in sets.items() if k in wanted}
        report.update(database_lab(groups, names, meta, weights, sets, args, log))
        _save_report(report, args, log)
        return report

    # 1. baselines
    linear = [g["linear"] for g in groups]
    base = class_mrr(groups, linear)
    report["hand_weighted"] = {"mrr": base, "objective": objective(base, weights)}
    log("hand-weighted: " + "  ".join(f"{c} {v:.3f}" for c, v in base.items())
        + f"  objective {objective(base, weights):.4f}")  # fmt: skip

    # 2. information
    info = information_table(groups, names, classes, log)
    report["information"] = info
    key = "cmi_lin_C2h" if "C2h" in classes else f"cmi_lin_{classes[-1]}"
    print(f"\n{'feature':<22}{'group':<14}" + "".join(f"{'MRR ' + c:>10}" for c in classes)
          + f"{'MI C2h':>9}{'CMI|lin':>9}{'CMI|fp':>9}{'shift':>7}")  # fmt: skip
    for row in sorted(info, key=lambda r: -r.get(key, 0))[:30]:
        print(
            f"{row['feature'][:21]:<22}{row['group']:<14}"
            + "".join(f"{row[f'mrr_{c}']:>9.3f}{row[f'dir_{c}']}" for c in classes)
            + f"{row.get('mi_C2h', 0):>9.4f}{row.get(key, 0):>9.4f}"
            + f"{row.get('cmi_fp_C2h', 0):>9.4f}{row.get('shift', 0):>7.2f}"
        )
    per_group: dict = {}
    for row in info:
        agg = per_group.setdefault(row["group"], {"cmi": 0.0, "mrr": 0.0, "shift": []})
        agg["cmi"] = max(agg["cmi"], row.get(key, 0))
        agg["mrr"] = np.nanmax([agg["mrr"], row.get("mrr_C2h", row.get(f"mrr_{classes[-1]}", 0))])
        if "shift" in row:
            agg["shift"].append(row["shift"])
    print(f"\n{'group':<16}{'best CMI|lin':>14}{'best MRR C2h':>14}{'median shift':>14}")
    for grp, agg in sorted(per_group.items(), key=lambda kv: -kv[1]["cmi"]):
        shift = np.median(agg["shift"]) if agg["shift"] else float("nan")
        print(f"{grp:<16}{agg['cmi']:>14.4f}{agg['mrr']:>14.3f}{shift:>14.2f}")
    print()

    # 3. marginal utility
    base_spec = {"features": list(names), "set": "all", "params": {}, "rounds": 300, "seeds": 1}
    utility = None
    if not args.skip_ablation:
        log(f"marginal utility by channel group ({args.folds}-fold objective change):")
        abl = ablation(groups, names, weights, base_spec, args.folds, log)
        report["ablation"] = abl
        utility = abl["drop"]

    # 4. strategy search
    sets = drop_empty(feature_sets(names, utility), empty_features(groups, names))
    if args.sets:
        wanted = [x.strip() for x in args.sets.split(",") if x.strip()]
        sets = {k: v for k, v in sets.items() if k in wanted}
        if not sets:
            raise SystemExit(f"no such feature set: {args.sets}")
        first = next(iter(sets))
        base_spec = {**base_spec, "features": sets[first], "set": first}
    specs = [base_spec] + random_specs(args.budget, sets, args.seed)
    results = []
    log(f"strategy search: {len(specs)} strategies, feature sets {list(sets)}")
    for k, spec in enumerate(specs):
        res = evaluate_spec(groups, names, spec, weights, args.folds, args.seed)
        results.append(res)
        log(f"  [{k + 1}/{len(specs)}] {res['objective']:.4f}  "
            + " ".join(f"{c} {v:.3f}" for c, v in res["mrr"].items()) + f"  {describe_spec(spec)}")  # fmt: skip
    results.sort(key=lambda r: -r["objective"])

    # 5. ensemble
    ens = greedy_ensemble(results, groups, weights)
    if ens:
        log(f"ensemble of {sum(n for _, n in ens['members'])} picks: objective {ens['objective']:.4f}  "
            + " ".join(f"{c} {v:.3f}" for c, v in ens["mrr"].items()))  # fmt: skip

    # 6. choice, re-checked on a second fold split
    best = results[0]
    recheck = evaluate_spec(groups, names, best["spec"], weights, args.folds, args.seed + 1)
    choice = {"kind": "single", "objective": best["objective"], "recheck": recheck["objective"],
              "mrr": best["mrr"], "specs": [(best["spec"], 1)]}  # fmt: skip
    if ens and ens["objective"] > best["objective"] + 0.001:
        choice = {"kind": "ensemble", "objective": ens["objective"], "mrr": ens["mrr"],
                  "specs": ens["members"], "recheck": None}  # fmt: skip
    print("\ntop strategies:")
    for r in results[:8]:
        print(f"  {r['objective']:.4f}  " + " ".join(f"{c} {v:.3f}" for c, v in r["mrr"].items())
              + f"  {describe_spec(r['spec'])}")  # fmt: skip
    print(f"\nhand-weighted objective {report['hand_weighted']['objective']:.4f}; chosen "
          f"({choice['kind']}): {choice['objective']:.4f}"
          + (f", second fold split {choice['recheck']:.4f}" if choice["recheck"] else ""))  # fmt: skip
    for c in classes:
        mean, lo, hi = paired_ci(groups, linear, best["scores"], c)
        print(
            f"  {c}: best single strategy vs hand-weighted {mean:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})"
        )
    expected = sum(w * (choice["mrr"][c] - base[c]) for c, w in weights.items())
    print(f"  expected leaderboard change vs hand-weighted: {expected:+.4f}")
    report["search"] = [{k: v for k, v in r.items() if k != "scores"} for r in results]
    report["ensemble"] = ens
    report["choice"] = choice

    if args.write:
        members = []
        for spec, count in choice["specs"]:
            cols = [names.index(f) for f in spec["features"]]
            trees = fit_trees(groups, cols, spec.get("params", {}), spec.get("rounds", 300), 5,
                              spec.get("stage2_k"))  # fmt: skip
            members.append({"trees": trees, "features": spec["features"], "weight": float(count)})
        stage2 = choice["specs"][0][0].get("stage2_k") if choice["kind"] == "single" else None
        cv = {c: {"ranker": choice["mrr"][c], "linear": base[c]} for c in classes}
        ranker_meta = {**meta, "cv": cv, "choice": describe_spec(choice["specs"][0][0]),
                       "objective": choice["objective"], "weights": weights}  # fmt: skip
        out = args.out or RANKER_FILE
        Ranker(members, ranker_meta, stage2).save(out)
        log(f"wrote {out} ({choice['kind']}, {len(members)} member(s))")

    _save_report(report, args, log)
    return report


def _save_report(report: dict, args, log) -> None:
    root = paths.repo_root() or Path.cwd()
    out_dir = root / "experiments" / "lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    scope = "" if args.scope == "all" else f"_{args.scope}"
    report_path = out_dir / f"{stamp}_{Path(args.features).stem}{scope}.json"
    report_path.write_text(json.dumps(report, indent=1, default=str))
    log(f"report: {report_path}")


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()


__all__ = ["FEATURE_GROUPS", "information_table", "load_features", "main", "save_features"]
