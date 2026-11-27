"""KP ranker: worlds, features, one XGBoost learning-to-rank model, tuned and checked out of fold.

Input: the candidates of cluster/kp.py stagea and any number of feature files keyed by (mol, key): the library
features, the scorer kit's scores, later models. The same `features()` runs on Kaggle (there: one world, as found).

Worlds (offline only; they change the ANSWER's row, every other candidate stays as found):
  pool  the answer is a pool structure without reference spectra        (class 2 inside COCONUT)
  pc    the answer is in PubChem only: listed only if a PubChem generator finds it
  c1    the answer has reference spectra from other libraries            (only molecules that really have them)
Folds: the similarity-group folds of split K3 (splitk_eval.csv); fold -1 is sealed: read once, by a model
trained on folds 0-4 with the chosen settings. Selection number: sum over worlds of share(world) x
(0.5 gold + 0.4 bronze + 0.1 silver) MRR@25, out of fold (--role-weights).
    uv run --with "xgboost==2.1.4" python cluster/kp_rank.py --cands C.parquet --feat lib.parquet --feat scorer.parquet \
        --splits $CASMI_RESULTS/splits-k3 --out $CASMI_RESULTS/kp/rank1 --trials 10
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

CHEM = ["n_heavy", "n_C", "n_N", "n_O", "n_S", "n_P", "n_hal", "rings", "arom_rings", "fsp3", "stereo", "rot", "logp",
        "tpsa", "hbd", "hba", "charge", "np_score"]
LIBF = ["lib_self", "ana1", "ana3", "ana_tmax", "ana_t1", "ana_wm", "ent_max", "ent_mean", "ent_shift"]
ENT = ["ent_max", "ent_mean", "ent_shift", "ent_n"]      # the 0.492 engine's library search (cluster/kp_c1.py entropy)
FRAG = ["fr_int", "fr_int_mean", "fr_cnt", "fr_top10", "fr_strict"]
# second-stage and other per-candidate scores: each gets its within-molecule z-score, rank and gap to the best
EXTRA = ["ice", "gl", "net_n", "net_max", "fx_frac", "s1"]
ROLE_W = {"gold": 0.5, "bronze": 0.4, "silver": 0.1}     # the hidden molecules are natural products: gold and bronze are


def log(*a):
    print(f"[rank {time.strftime('%H:%M:%S')}]", *a, flush=True)


def score_columns(d):
    """Model scores present in the frame: higher = better."""
    return [c for c in d.columns if c == "fp_score" or re.fullmatch(r"(?!pcr_).+_(cos|fp)", c) or re.fullmatch(r"sc\w*_score", c)]


def families(feats):
    fam = {}
    for f in feats:
        if f.startswith("pop_"):
            k = "popularity"
        elif f.startswith(("ice", "gl")):
            k = "forward models"
        elif f.startswith("net_"):
            k = "network"
        elif f.startswith("fx_"):
            k = "formula"
        elif f.startswith("s1"):
            k = "stage 1"
        elif f.startswith("fr_"):
            k = "fragments"
        elif f.startswith("pcr_ana"):
            k = "library"
        elif f.startswith(("fp_", "pcr_fp")):
            k = "fingerprint"
        elif re.match(r"sc[a-z0-9]*_", f):
            k = "scorer"
        elif f.startswith(("lib_", "ana", "q_top", "n_hits", "ent_")):
            k = "library"
        elif f.startswith(("in_", "src_", "n_src", "pool_", "pc_window", "n_pool", "poolr_")):
            k = "source"
        elif f in CHEM or f.startswith(("form", "ppm", "abs_ppm", "qmass", "n_form")):
            k = "chemistry"
        elif f.startswith(("z_mean", "best_rank", "n_top", "n_cands")):
            k = "consensus"
        else:
            k = "two-tower"
        fam.setdefault(k, []).append(f)
    return fam


def features(x, gcol="qid"):
    """Adds the feature columns to x (one row per candidate, group column gcol); returns (x, feature names)."""
    x = x.sort_values(gcol, kind="stable").reset_index(drop=True)
    g = x.groupby(gcol, sort=False)
    feats = []
    S = score_columns(x)
    zs, ranks = [], []
    for c in S + [c for c in LIBF + FRAG + EXTRA if c in x]:
        v = x[c].astype(np.float32)
        gc = g[c]
        mx = gc.transform("max")
        x[c + "_z"] = ((v - gc.transform("mean")) / gc.transform("std").clip(lower=1e-6)).astype(np.float32)
        x[c + "_rank"] = gc.rank(ascending=False, method="min").astype(np.float32)
        x[c + "_gap"] = (mx - v).astype(np.float32)
        feats += [c, c + "_z", c + "_rank", c + "_gap"]
        if c in S:
            zs.append(c + "_z"); ranks.append(c + "_rank")
    feats += [c for c in x.columns if re.fullmatch(r"sc\w*_std", c)]
    for c in [c for c in x.columns if c.startswith("pop_")]:          # how well documented the structure is (PubChem tier)
        v = x[c].astype(np.float32).fillna(0.0)
        x[c] = v
        gc = v.groupby(x[gcol], sort=False)
        x[c + "_rank"] = gc.rank(ascending=False, method="min").astype(np.float32)
        x[c + "_gap"] = (gc.transform("max") - v).astype(np.float32)
        feats += [c, c + "_rank", c + "_gap"]
    # where the candidate comes from
    for c in ("in_pool", "in_pc", "src_train", "lib_is"):
        if c in x:
            x[c] = x[c].fillna(False).astype(np.int8); feats.append(c)
    x["n_src"] = x.in_pool + x.in_pc; feats.append("n_src")
    x["n_cands"] = g[gcol].transform("size").astype(np.float32)
    x["n_pool"] = g["in_pool"].transform("sum").astype(np.float32)
    x["pc_window_log"] = np.log1p(x.pc_window.astype(np.float32)); x["pool_window_log"] = np.log1p(x.pool_window.astype(np.float32))
    feats += ["n_cands", "n_pool", "pc_window_log", "pool_window_log"]
    for c in [c for c in x.columns if c.startswith("pcr_")]:          # the rank inside the whole PubChem window
        x[c + "_log"] = np.log1p(x[c].astype(np.float32)); feats.append(c + "_log")
    for c in S[:3]:                                                   # the rank among the pool's structures only
        v = x[c].where(x.in_pool == 1)
        x["poolr_" + c] = v.groupby(x[gcol], sort=False).rank(ascending=False, method="min").astype(np.float32)
        feats.append("poolr_" + c)
    # agreement of the models
    if zs:
        x["z_mean"] = x[zs].mean(axis=1).astype(np.float32); x["best_rank"] = x[ranks].min(axis=1)
        x["n_top10"] = (x[ranks] <= 10).sum(axis=1).astype(np.float32); x["n_top1"] = (x[ranks] <= 1).sum(axis=1).astype(np.float32)
        feats += ["z_mean", "best_rank", "n_top10", "n_top1"]
    # mass and formula
    x["abs_ppm"] = x.ppm.abs().astype(np.float32); feats += ["ppm", "abs_ppm", "qmass"]
    fsize = x.groupby([gcol, "formula"], sort=False)[gcol].transform("size")
    x["form_share"] = (fsize / x.n_cands).astype(np.float32)
    x["n_form"] = g["formula"].transform("nunique").astype(np.float32)
    if "fp_score" in x:
        fmax = x.groupby([gcol, "formula"], sort=False)["fp_score"].transform("max")
        x["form_best_gap"] = (g["fp_score"].transform("max") - fmax).astype(np.float32)
        x["formr_fp"] = x.groupby([gcol, "formula"], sort=False)["fp_score"].rank(ascending=False, method="min").astype(np.float32)
        feats += ["form_best_gap", "formr_fp"]
    feats += ["form_share", "n_form"] + [c for c in CHEM if c in x]
    for c in ("q_top", "q_top5", "n_hits", "ent_n"):
        if c in x:
            feats.append(c)
    return x, list(dict.fromkeys(feats))


def world(d, w):
    x = d.copy()
    # stage A keeps the answer's PubChem row to locate it even when no PubChem generator picked it; any other
    # candidate has a PubChem row only when picked. Same rule for the answer: else in_pc, n_src, pcr_* and pop_* name it
    # (kp-v4: answers in PubChem 0.92-0.98 against 0.18-0.40 for the other pool candidates)
    if "gen_pc" in x and "in_pc" in x:
        a = (x.y == 1) & x.in_pc.astype(bool) & ~x.gen_pc.astype(bool)
        if a.any():
            x.loc[a, "in_pc"] = False
            cols = [c for c in x.columns if c.startswith(("pcr_", "pop_"))]
            x.loc[a, cols] = np.nan
            if "pc_pop200" in x:
                x.loc[a, "pc_pop200"] = False
    ans = (x.y == 1).to_numpy()
    if w == "c1":
        x = x[(x.s_own > 0)].copy() if "s_own" in x else x.iloc[:0].copy()
        ans = (x.y == 1).to_numpy()
        x.loc[ans, "gen_pool"] = x.loc[ans, "gen_pool"].astype(bool) | ~x.loc[ans, "in_pool"].astype(bool)
        x.loc[ans, ["in_pool", "src_train"]] = True
        if "lib_is" in x:
            x.loc[ans, "lib_is"] = True
            t = x.c1_tani.fillna(0.0)
            x["ana1"] = np.maximum(x.ana1, x.s_own * t); x["ana3"] = np.maximum(x.ana3, x.s_own ** 3 * t)
            x["ana_tmax"] = np.maximum(x.ana_tmax, t)
            x["ana_t1"] = np.where(x.s_own > x.q_top, t, x.ana_t1)
            x["q_top5"] = np.maximum(x.q_top5, (x.q_top5 * 4 + x.s_own) / 5); x["q_top"] = np.maximum(x.q_top, x.s_own)
    else:
        if w == "pool":       # a pool structure it already is keeps its place under the pool cap; else it is put in
            x.loc[ans, "gen_pool"] = x.loc[ans, "gen_pool"].astype(bool) | ~x.loc[ans, "in_pool"].astype(bool)
            x.loc[ans, "in_pool"] = True
        else:
            x.loc[ans, ["in_pool", "gen_pool"]] = False
        x.loc[ans, "src_train"] = False
        if "lib_is" in x:
            x.loc[ans, "lib_is"] = False; x.loc[ans, "lib_self"] = 0.0
        for c in [c for c in ENT if c in x]:          # no reference spectra in these worlds
            x.loc[ans, c] = 0.0
    x = x[x.gen_pool.astype(bool) | (x.gen_pc.astype(bool) & x.in_pc.astype(bool))].copy()
    x["world"] = w
    x["qid"] = w + "|" + x.mol
    return x


def mrr_table(q):
    rr = lambda r: np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)
    cols = [c for c in q.columns if c.startswith("rank_")]
    t = q.groupby(["world", "role"]).agg(molecules=("mol", "size"), listed=("listed", "mean"),
                                         **{c.replace("rank_", "mrr_"): (c, lambda r: float(rr(r.to_numpy()).mean())) for c in cols},
                                         top1=("rank_ranker", lambda r: float((r == 1).mean()))).round(4).reset_index()
    return t


def selection(t, W):
    return float(sum(W.get(w, 0.0) * ROLE_W.get(r, 0.0) * m for w, r, m in zip(t.world, t.role, t.mrr_ranker)))


def per_query(d, score, extra=()):
    """One row per (world, molecule): where the answer lands by the ranker and by single scores (0 = not listed)."""
    d = d[["qid", "world", "mol", "role", "fold", "y"] + [c for c in extra if c in d]].assign(_s=score)
    q = d.groupby("qid", sort=False).agg(world=("world", "first"), mol=("mol", "first"), role=("role", "first"),
                                         fold=("fold", "first"), listed=("y", "max")).reset_index()
    for name, col in [("ranker", "_s")] + [(c, c) for c in extra]:
        r = d.groupby("qid", sort=False)[col].rank(ascending=False, method="first", na_option="bottom")
        q["rank_" + name] = q.qid.map(r[d.y == 1].set_axis(d.qid[d.y == 1])).fillna(0).to_numpy()
    return q


def _top(fr, n=50):
    """The first n candidates per group by score, and every answer row: all a later stage or a report needs (the
    full table of every candidate is several GB over the worlds)."""
    r = fr.groupby("qid", sort=False).score.rank(ascending=False, method="first")
    return fr[(r <= n) | (fr.y == 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", required=True); ap.add_argument("--feat", action="append", default=[])
    ap.add_argument("--splits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="pool=0.51,pc=0.17,c1=0.15", help="share of the board each world stands for")
    ap.add_argument("--role-weights", default="", help="e.g. gold=0.5,bronze=0.4,silver=0.1: what the selection number averages")
    ap.add_argument("--trials", type=int, default=10); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--neg-frac", type=float, default=0.35, help="training only: share of the easy negatives kept")
    ap.add_argument("--ablate", action="store_true", help="also: the chosen settings without each feature family")
    ap.add_argument("--ablate-families", default="", help="only these families (comma list), e.g. popularity")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--drop", default=r"^pop_(np|src_mask)(_|$)",
                    help="features left out (regex). Default: the natural-product / database membership flags, which the way "
                         "the query molecules were chosen (all from COCONUT) turns into a label")
    ap.add_argument("--stage1", default="", help="kp_scores.parquet of a first-stage ranker: this run is the second stage")
    ap.add_argument("--topk", type=int, default=15, help="second stage: candidates per molecule it reorders (the rest keep "
                    "the first stage's order, below them)")
    ap.add_argument("--config", default="", help="fixed settings (JSON, e.g. the CHOSEN line of an earlier run): no search")
    ap.add_argument("--fwd-roles", default="gold,silver", help="roles whose ICEBERG / GLACIER scores are kept: the shipped "
                    "models were trained on MassSpecGym (public libraries), which holds many bronze molecules")
    a = ap.parse_args()
    import xgboost as xgb
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    W = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    if a.role_weights:
        ROLE_W.clear(); ROLE_W.update({k: float(v) for k, v in (x.split("=") for x in a.role_weights.split(","))})
    d = pd.read_parquet(a.cands).drop(columns=["smiles", "cmass", "exact_mass", "ans_ik"], errors="ignore")
    # an answer in neither table's mass window (wrong adduct, mass error) cannot be listed on Kaggle either: its
    # hand-added row is dropped in every world (the molecule stays, as a miss), else its mass error would give it away
    out_of_reach = (d.y == 1) & ~d.in_pool.astype(bool) & ~d.in_pc.astype(bool)
    lost = set(d.mol[out_of_reach])
    d = d[~out_of_reach].drop(columns=["added"], errors="ignore")
    per_world = []
    for f in a.feat:
        if not Path(f).is_file():
            log(f"feature file {f} is missing, skipped"); continue
        x = pd.read_parquet(f)
        if "world" in x.columns:                      # a feature that depends on the world (merged once the worlds exist)
            per_world.append((f, x)); continue
        new = [c for c in x.columns if c not in d.columns or c in ("mol", "key")]
        d = d.merge(x[new].drop_duplicates(["mol", "key"]), on=["mol", "key"], how="left")
        log(f"{Path(f).name}: {[c for c in new if c not in ('mol', 'key')]}")
    ev = pd.read_csv(Path(a.splits) / "splitk_eval.csv").drop_duplicates("metric_key").set_index("metric_key")
    d["role"], d["fold"] = d.mol.map(ev.role), d.mol.map(ev.fold)
    d = d[d.role.notna()].copy(); d["fold"] = d.fold.astype(int)
    log(f"answers outside every mass window (never listed): {d[d.mol.isin(lost)].drop_duplicates('mol').role.value_counts().to_dict()} "
        f"of {d.drop_duplicates('mol').role.value_counts().to_dict()}")
    fr = [r for r in a.fwd_roles.split(",") if r]
    for c in ("ice", "gl"):
        if c in d:
            log(f"{c}: scored share by role before the role filter "
                f"{d[d.y == 1].groupby('role')[c].apply(lambda v: round(float(v.notna().mean()), 3)).to_dict()} (answers)")
            d.loc[~d.role.isin(fr), c] = np.nan
    X = pd.concat([world(d, w) for w in W], ignore_index=True)
    del d
    for f, x in per_world:
        new = [c for c in x.columns if c not in X.columns or c in ("world", "mol", "key")]
        X = X.merge(x[new].drop_duplicates(["world", "mol", "key"]), on=["world", "mol", "key"], how="left")
        log(f"{Path(f).name} (per world): {[c for c in new if c not in ('world', 'mol', 'key')]}")
    for c in ("in_pc", "src_train", "in_pool"):                                # sources: answers vs the others
        if c in X:
            g = X.groupby(["world", X.y.astype(bool)])[c].mean().unstack()
            log(f"SOURCE CHECK {c}: share, answers vs other candidates, per world: "
                + ", ".join(f"{w} {g.loc[w, True]:.2f} vs {g.loc[w, False]:.2f}" for w in g.index))
    for c in [c for c in X.columns if re.match(r"^pop_(np|src_mask)$", c)]:     # how much a membership flag gives away
        g = X.groupby(["world", X.y.astype(bool)])[c].mean().unstack()
        log(f"LEAK CHECK {c}: share with the flag, answers vs other candidates, per world: "
            + ", ".join(f"{w} {g.loc[w, True]:.2f} vs {g.loc[w, False]:.2f}" for w in g.index))
    s1np = None
    if a.stage1:
        s1 = pd.read_parquet(a.stage1, columns=["qid", "key", "score"]).rename(columns={"score": "s1"})
        X = X.merge(s1.drop_duplicates(["qid", "key"]), on=["qid", "key"], how="left")
        log(f"stage 1 scores for {float(X.s1.notna().mean()):.3f} of the rows")
    X, feats = features(X)
    if a.drop:
        gone = [f for f in feats if re.search(a.drop, f)]
        feats = [f for f in feats if f not in gone]
        log(f"left out ({a.drop}): {gone}")
    singles = ([c for c in ("s1", "ice", "gl") if c in X] + [c for c in ("fp_score", "sc_score") if c in X]
               + [c for c in X.columns if re.fullmatch(r"(?!sc|pcr_|poolr_).+_cos", c)][:3])
    topk = np.ones(len(X), bool)
    if a.stage1:
        topk = (X.s1_rank <= a.topk).to_numpy()
        s1np = X.s1.fillna(-1e9).to_numpy(np.float64)
        inside = X[X.y == 1].assign(t=topk[X.y.to_numpy() == 1]).groupby("role").t.mean().round(3).to_dict()
        log(f"second stage over the first {a.topk} by stage 1: {int(topk.sum())} of {len(X)} rows; answers inside: {inside}")
    log(f"{len(X)} rows, {X.qid.nunique()} groups, {len(feats)} features; worlds {X.groupby('world').qid.nunique().to_dict()}")
    hasans = (X.y.where(topk, 0)).groupby(X.qid).transform("max") > 0
    comb = (lambda P: np.where(topk, P.astype(np.float64) + 1e6, s1np - 1e6)) if a.stage1 else (lambda P: P)
    ng = X[hasans].groupby("world").qid.nunique()
    gw = {w: W[w] / max(int(ng.get(w, 1)), 1) * float(ng.sum()) for w in W}
    rng = np.random.default_rng(0)
    br = X["best_rank"] if "best_rank" in X else pd.Series(1.0, index=X.index)
    keep_tr = (hasans & ((X.y == 1) | (br <= 60) | (rng.random(len(X)) < a.neg_frac))).to_numpy()
    if a.stage1:
        keep_tr = hasans.to_numpy() & topk
    dev = a.device
    if dev == "auto":
        import shutil
        import subprocess
        smi = shutil.which("nvidia-smi")
        dev = "cuda" if smi and subprocess.run([smi], capture_output=True).returncode == 0 else "cpu"
    log(f"xgboost {xgb.__version__} on {dev}")

    def dmat(fr, cols, label=True):
        d = xgb.DMatrix(fr[cols].to_numpy(np.float32), feature_names=list(cols), nthread=a.threads)
        if label:
            gs = fr.groupby("qid", sort=False)
            d.set_label(fr.y.to_numpy(np.float32)); d.set_group(gs.size().to_numpy())
            d.set_weight(gs.world.first().map(gw).to_numpy(np.float32))        # one weight per group
        return d

    def fit(tr, cfg, cols):
        """The native interface (no scikit-learn wrapper)."""
        params = {"objective": cfg["objective"], "eta": cfg["learning_rate"], "max_depth": cfg["max_depth"],
                  "subsample": cfg["subsample"], "colsample_bytree": cfg["colsample_bytree"],
                  "min_child_weight": cfg["min_child_weight"], "lambda": cfg["reg_lambda"], "tree_method": "hist",
                  "device": dev, "nthread": a.threads, "seed": 0}
        return xgb.train(params, dmat(tr, cols), num_boost_round=max(cfg["rounds"]))

    def oof(cfg, cols, folds=(0, 1, 2, 3, 4)):
        """Out-of-fold scores at each number of rounds in cfg['rounds']."""
        P = {r: np.full(len(X), np.nan, np.float32) for r in cfg["rounds"]}
        for k in folds:
            te = (X.fold == k).to_numpy()
            if not te.any():
                continue
            m = fit(X[keep_tr & ~te & (X.fold >= 0).to_numpy()], cfg, cols)
            dte = dmat(X[te], cols, label=False)
            for r in cfg["rounds"]:
                P[r][te] = m.predict(dte, iteration_range=(0, r))
        return {r: comb(v) for r, v in P.items()}

    cv = (X.fold >= 0).to_numpy()
    base = dict(objective="rank:ndcg", max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5, reg_lambda=2.0, rounds=(200, 400, 800))
    trials = [base]
    if a.config:
        c = json.loads(a.config)
        c["rounds"] = tuple(c.get("rounds", (400,)))
        trials, a.trials = [c], 1
    for _ in range(max(a.trials - 1, 0)):
        trials.append(dict(objective=str(rng.choice(["rank:ndcg", "rank:pairwise"])), max_depth=int(rng.choice([4, 6, 8])),
                           learning_rate=float(rng.choice([0.03, 0.06, 0.1])), subsample=float(rng.choice([0.7, 0.9])),
                           colsample_bytree=float(rng.choice([0.4, 0.6, 0.8])), min_child_weight=int(rng.choice([2, 5, 15])),
                           reg_lambda=float(rng.choice([1.0, 3.0, 10.0])), rounds=(200, 400, 800)))
    best, hist = None, []
    for i, cfg in enumerate(trials):
        t0 = time.time()
        P = oof(cfg, feats)
        for r, s in P.items():
            t = mrr_table(per_query(X[cv], s[cv]))
            sel = selection(t, W)
            hist.append(dict(trial=i, rounds=r, selection=round(sel, 5), **{k: v for k, v in cfg.items() if k != "rounds"}))
            if best is None or sel > best[0]:
                best = (sel, cfg, r, s)
        log(f"trial {i + 1}/{len(trials)}: {hist[-len(P):][0]['objective']} depth {cfg['max_depth']} eta {cfg['learning_rate']} -> "
            + ", ".join(f"{h['rounds']}: {h['selection']:.4f}" for h in hist[-len(P):]) + f" ({time.time() - t0:.0f} s)")
    sel, cfg, rounds, s = best
    cfg = {**cfg, "rounds": (rounds,)}
    pd.DataFrame(hist).sort_values("selection", ascending=False).to_csv(out / "kp_trials.csv", index=False)
    q = per_query(X[cv], s[cv], singles)
    t = mrr_table(q)
    print(f"\nCHOSEN {json.dumps(cfg)} selection {sel:.4f}")
    print(f"selection = sum over worlds of share x ({', '.join(f'{v} {k}' for k, v in ROLE_W.items())}) MRR@25")
    print("OUT OF FOLD (folds 0-4). listed = the answer is among the candidates; mrr_<score> = that score alone")
    print(t.to_string(index=False))
    for role, gq in t.groupby("role"):
        w = gq.world.map(W).fillna(0.0)
        print(f"WEIGHTED {role}: ranker {float((w * gq.mrr_ranker).sum()):.4f}"
              + "".join(f" | {c[4:]} alone {float((w * gq[c]).sum()):.4f}" for c in t.columns if c.startswith("mrr_") and c != "mrr_ranker")
              + f"  (shares {a.weights}; they sum to {sum(W.values()):.2f} of the board)")
    oo = X.loc[cv, ["qid", "world", "mol", "role", "fold", "key", "y"]].assign(score=s[cv])
    _top(oo).to_parquet(out / "kp_oof.parquet", index=False)
    result = dict(config=cfg, selection=sel, oof=t.to_dict("records"), weights=W, role_weights=dict(ROLE_W), features=feats,
                  singles=singles, drop=a.drop, stage1=a.stage1, topk=a.topk if a.stage1 else None, fwd_roles=fr)
    if a.ablate:
        rows = []
        only = [x for x in a.ablate_families.split(",") if x]
        for fam, cols in families(feats).items():
            if only and fam not in only:
                continue
            rest = [f for f in feats if f not in cols]
            P = oof(cfg, rest)
            ta = mrr_table(per_query(X[cv], P[rounds][cv]))
            rows.append(dict(without=fam, features=len(cols), selection=round(selection(ta, W), 4), change=round(selection(ta, W) - sel, 4),
                             **{f"{w}": round(float(ta[ta.world == w].mrr_ranker.mean()), 4) for w in W}))
            log(f"without {fam}: {rows[-1]['selection']:.4f} ({rows[-1]['change']:+.4f})")
        ab = pd.DataFrame(rows).sort_values("change")
        print("\nABLATION (the chosen settings without one feature family; change < 0 = the family helps)")
        print(ab.to_string(index=False))
        result["ablation"] = ab.to_dict("records")
    if (X.fold == -1).any():
        m = fit(X[keep_tr & cv], cfg, feats)
        se = (X.fold == -1).to_numpy()
        ps = comb_se = m.predict(dmat(X[se], feats, label=False))
        if a.stage1:
            ps = np.where(topk[se], ps.astype(np.float64) + 1e6, s1np[se] - 1e6)
        ts = mrr_table(per_query(X[se], ps, singles))
        # honest scores for every query (out of fold, and the sealed fold by the folds 0-4 model): what a later
        # stage (ICEBERG / GLACIER on the first candidates) starts from
        _top(pd.concat([oo, X.loc[se, ["qid", "world", "mol", "role", "fold", "key", "y"]].assign(score=ps)],
                       ignore_index=True)).to_parquet(out / "kp_scores.parquet", index=False)
        print("\nSEALED (fold -1, read once: model trained on folds 0-4 with the chosen settings)")
        print(ts.to_string(index=False))
        print(f"SEALED selection {selection(ts, W):.4f} (out of fold {sel:.4f})")
        result["sealed"] = ts.to_dict("records")
    m = fit(X[keep_tr], cfg, feats)
    m.save_model(str(out / "kp_ranker.json"))
    imp = pd.Series(m.get_score(importance_type="total_gain")).sort_values(ascending=False)
    (imp / imp.sum()).round(4).to_csv(out / "kp_importance.csv", header=["share_of_gain"])
    print("\nIMPORTANCE (share of the total gain), first 25:", (imp / imp.sum()).round(3).head(25).to_dict())
    fam = {k: round(float(imp.reindex(v).fillna(0).sum() / imp.sum()), 3) for k, v in families(feats).items()}
    print("by family:", fam)
    result.update(xgboost=xgb.__version__, rounds=rounds, importance_by_family=fam)
    (out / "kp_features.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"MODEL saved in {out}: {len(feats)} features, {rounds} rounds")


if __name__ == "__main__":
    main()
