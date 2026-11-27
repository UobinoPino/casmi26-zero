"""The unified reranker (plan, Phase 3): one LightGBM ranker over every candidate the channels
propose, trained on the offline cases at the class mix the calibration measured, scored by fold.

build   one row per (case, molecule, candidate). A candidate is a metric identity proposed by
        any of: Engine 1 (its dumped ranker inputs, about 225 features, and its ranker score;
        kagglenb's e1-dump patch), Engine 2 (its list, rank and any per-candidate numbers it
        carries), the PubChem channel (rank, f.z, f.z above the best pool candidate), E006's list
        before its final merge and E006's final list (ranks). Label: the candidate is the answer.
        Runs come as CASE=RUN[+RUN...] (e.g. the five fold runs of one case), with the Engine 1
        dumps found next to them (e1dump/<run name>).
cv      for each splitK fold k, a ranker trained on the other folds' molecules (all cases, each
        molecule weighted by its case's share over the case's molecule count) reranks fold k's
        molecules; the out-of-fold lists give MRR@25 per case, next to E006's final list, and the
        calibrated score sum_c w_c * MRR_c (+ the library-hit share at E006's own score, which the
        reranker does not see), with a bootstrap interval on the gain over E006 (molecules resampled
        within each case). --drop/--keep REGEX... restrict the features (ablations).
train   one ranker on every fold (the shipped model): LightGBM text file, features in it.
apply   rerank a finished E006 run folder (submission.csv, e004_candidate_inputs.json, Engine 1
        dumps) with a trained model and rewrite its submission.csv; molecules in `keep` (e.g.
        library hits, which the offline cases never contain) keep E006's list. Needs only numpy,
        pandas, lightgbm and RDKit, so a Kaggle notebook can import it from a dataset.
score   a trained model on other rows (Gate 2: the holdout's cases), the same table and interval as cv.
rule    board probes that are fixed rules, not learned (scored offline here; on Kaggle via
        `edits --rule`): e2first = E006's list, with Engine 2's first pick put first when Engine 1
        does not know it (the learned reranker's main move); pcdeep = the PubChem channel's ranks
        26-50 (are answers just below its top 25?).
recall  where the answer sits in each channel's list, per case and role (and the lists' lengths).
diagnose  checks for artifacts of how the offline cases are built: single-rule baselines per case,
        how often the answer (vs. the strong wrong candidates) is missing from the other engine's
        list, and the single features that alone put the answer first among Engine 1's candidates.

    uv run python -m casmi26.rerank build --case both=R1+R2 ... --dumps E1DUMP_ROOT --out rows.parquet --procs 16
    uv run python -m casmi26.rerank cv --rows rows.parquet --weights both=0.29 e1only=0.056 ... --lib 0.024:0.954
    uv run python -m casmi26.rerank cv ... --drop '^e1f_'          (no Engine 1 ranker inputs)
    uv run python -m casmi26.rerank diagnose --rows rows.parquet
"""

from __future__ import annotations

import argparse
import json
import re
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

DEPTH = 25


def _as_list(v) -> list[str]:
    if isinstance(v, str):
        return [s for s in v.split(";") if s]
    if isinstance(v, dict):
        for k in ("smiles", "pc", "list", "cands"):
            if k in v:
                return _as_list(v[k])
        return []
    if isinstance(v, (list, tuple)):
        return [x if isinstance(x, str) else (x[0] if x else "") for x in v]
    return []


def _numeric_lists(v: dict, n: int) -> dict[str, list[float]]:
    """Per-candidate numbers a channel's entry carries next to its SMILES (same length)."""
    out = {}
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(x, list) and len(x) == n and n and all(isinstance(t, (int, float)) for t in x):
                out[k] = [float(t) for t in x]
    return out


def _mk(smi):
    from casmi26.metric import metric_key

    return smi, metric_key(smi)


def _keys(smiles: set, procs: int) -> dict:
    if procs <= 1:
        return dict(_mk(s) for s in smiles)
    # spawn, not fork: a forked child of a big notebook process (E006 holds the library and the
    # pools in memory) copies the parent's pages as soon as its garbage collector walks them
    with get_context("spawn").Pool(procs) as p:
        return dict(p.map(_mk, sorted(smiles), chunksize=256))


def _run_groups(case: str, run: Path, dumps: Path | None) -> list[dict]:
    """One dict per molecule of a run: its truth and each source's candidate list."""
    sub = pd.read_csv(run / "submission.csv", dtype=str)
    if (run / "truth.csv").exists():
        truth = pd.read_csv(run / "truth.csv")
    else:                                   # the real test: no answers, no folds
        truth = pd.DataFrame({"molecule_id": sub["molecule_id"], "metric_key": None, "role": "test", "fold": -1})
    final = {m: _as_list(s) for m, s in zip(sub["molecule_id"], sub["smiles"])}
    inp = json.loads((run / "e004_candidate_inputs.json").read_text())
    pre, eng, pcs = inp.get("prefusion", {}), inp.get("engine2", {}), inp.get("pubchem", {})
    ddir = (dumps / run.name) if dumps else None
    out = []
    for mid, key, role, fold in zip(truth["molecule_id"], truth["metric_key"], truth["role"], truth["fold"]):
        key = key if isinstance(key, str) else None
        g = {"case": case, "run": run.name, "molecule_id": mid, "truth": key, "role": role, "fold": int(fold),
             "final": final.get(mid, []), "prefusion": _as_list(pre.get(mid, [])), "e2": [], "e2num": {},
             "pc": [], "pcnum": {}, "e1": None}
        e = eng.get(mid)
        if e is not None:
            g["e2"] = _as_list(e)
            g["e2num"] = _numeric_lists(e, len(g["e2"]))
        p = pcs.get(mid)
        if p:
            g["pc"] = _as_list(p)
            g["pcnum"] = _numeric_lists(p, len(g["pc"]))
            g["pc_best_pool_fz"] = float(p["best_pool_fz"]) if isinstance(p.get("best_pool_fz"), (int, float)) else np.nan
        if ddir is not None and (ddir / f"{mid}.npz").exists():
            z = np.load(ddir / f"{mid}.npz", allow_pickle=False)
            g["e1"] = {"X": z["X"], "names": [str(x) for x in z["names"]], "smiles": [str(s) for s in z["smiles"]],
                       "score": z["score"]}
        out.append(g)
    return out


def build(cases: dict[str, str], dumps=None, procs: int = 8) -> pd.DataFrame:
    dumps = Path(dumps) if dumps else None
    groups = []
    for case, spec in cases.items():
        for r in spec.split("+"):
            groups += _run_groups(case, Path(r), dumps)
    return _rows(groups, procs)


def _rows(groups: list[dict], procs: int, smiles_col: bool = False) -> pd.DataFrame:
    smiles = set()
    for g in groups:
        for src in ("final", "prefusion", "e2", "pc"):
            smiles.update(g[src])
        if g["e1"]:
            smiles.update(g["e1"]["smiles"])
    key = _keys(smiles, procs)
    e1_names = next((g["e1"]["names"] for g in groups if g["e1"]), [])
    rows, xs = [], []
    for g in groups:
        cand: dict[str, dict] = {}

        def put(k, field, value, better=min, cand=cand):
            if k is None:
                return
            c = cand.setdefault(k, {})
            c[field] = value if field not in c else better(c[field], value)

        for src in ("final", "prefusion", "e2", "pc"):
            for r, s in enumerate(g[src], start=1):
                put(key.get(s), f"{src}_rank", r)
                if smiles_col and key.get(s) is not None:
                    cand[key[s]].setdefault("smiles", s)          # first seen: E006's own drawing
        for name, vals in g["e2num"].items():
            for s, v in zip(g["e2"], vals):
                put(key.get(s), f"e2_{name}", v, better=max)
        for name, vals in g["pcnum"].items():
            for s, v in zip(g["pc"], vals):
                put(key.get(s), f"pc_{name}", v, better=max)
        if g["e1"]:
            sc = g["e1"]["score"]
            order = np.argsort(-sc, kind="stable")
            rank = np.empty(len(sc), int)
            rank[order] = np.arange(1, len(sc) + 1)
            for i, s in enumerate(g["e1"]["smiles"]):
                k = key.get(s)
                if k is None:
                    continue
                c = cand.setdefault(k, {})
                if smiles_col:
                    c.setdefault("smiles", s)
                if "e1_score" not in c or sc[i] > c["e1_score"]:
                    c["e1_score"], c["e1_rank"] = float(sc[i]), int(rank[i])
                    c["e1_x"] = (g["e1"]["X"], i)
        n_src = {src: len(g[src]) for src in ("final", "prefusion", "e2", "pc")}
        for k, c in cand.items():
            r = {"case": g["case"], "run": g["run"], "molecule_id": g["molecule_id"], "role": g["role"],
                 "fold": g["fold"], "key": k, "label": int(g["truth"] is not None and k == g["truth"]),
                 **{f"n_{s}": n for s, n in n_src.items()}, "n_e1": len(g["e1"]["smiles"]) if g["e1"] else 0}
            xs.append(c.pop("e1_x", None))
            r.update(c)
            if "pc_pc_fz" in r and np.isfinite(g.get("pc_best_pool_fz", np.nan)):
                r["pc_fz_over_pool"] = r["pc_pc_fz"] - g["pc_best_pool_fz"]
            rows.append(r)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    if e1_names:      # Engine 1's ranker inputs as one float32 block (not 270 Python floats per row)
        e = np.full((len(t), len(e1_names)), np.nan, np.float32)
        for j, x in enumerate(xs):
            if x is not None:
                e[j] = x[0][x[1]]
        t = pd.concat([t, pd.DataFrame(e, columns=[f"e1f_{n}" for n in e1_names])], axis=1)
    for src in ("final", "prefusion", "e2", "pc", "e1"):
        col = f"{src}_rank"
        if col in t:
            t[f"in_{src}"] = t[col].notna().astype(np.int8)
    t["n_sources"] = t[[c for c in t.columns if c.startswith("in_")]].sum(axis=1)
    return t


ID_COLS = ["case", "run", "molecule_id", "role", "fold", "key", "label", "smiles"]


def _mrr(df: pd.DataFrame, score_col: str, ascending: bool = False) -> pd.Series:
    """MRR@25 per (case, run, molecule) of the list ordered by `score_col` (NaN last)."""
    d = df.sort_values(["case", "run", "molecule_id", score_col], ascending=[True, True, True, ascending],
                       na_position="last")
    d = d[d[score_col].notna()]
    d["pos"] = d.groupby(["case", "run", "molecule_id"]).cumcount() + 1
    hit = d[(d.label == 1) & (d.pos <= DEPTH)].set_index(["case", "run", "molecule_id"])["pos"]
    groups = df.groupby(["case", "run", "molecule_id"]).size().index
    return (1.0 / hit).reindex(groups).fillna(0.0)


def features(columns, drop=(), keep=()) -> list[str]:
    f = [c for c in columns if c not in ID_COLS and c != "oof"]
    if keep:
        f = [c for c in f if any(re.search(k, c) for k in keep)]
    return [c for c in f if not any(re.search(d, c) for d in drop)]


def _boot(new: pd.Series, old: pd.Series, weights: dict[str, float], n: int = 1000, seed: int = 0) -> tuple:
    """95% interval of sum_c w_c * mean(new - old) over case c's molecules, resampled within each case."""
    rng = np.random.default_rng(seed)
    d = (new - old).groupby(level="case")
    tot = np.zeros(n)
    for c, x in d:
        x = x.to_numpy()
        tot += weights.get(c, 0.0) * x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.quantile(tot, 0.025)), float(np.quantile(tot, 0.975))


def cv(rows: pd.DataFrame, weights: dict[str, float], lib=None, rounds: int = 400, seed: int = 0,
       log=print, drop=(), keep=()) -> dict:
    import lightgbm as lgb

    feats = features(rows.columns, drop, keep)
    log(f"{len(feats)} features")
    rows = rows.sort_values(["case", "run", "molecule_id"]).reset_index(drop=True)
    gid = rows.groupby(["case", "run", "molecule_id"], sort=False).ngroup().to_numpy()
    n_case = rows[["case", "run", "molecule_id"]].drop_duplicates().groupby("case").size()
    w_case = {c: weights.get(c, 0.0) / max(1, n_case.get(c, 1)) for c in n_case.index}
    rows["oof"] = np.nan
    params = _params(seed)
    b = None
    for k in sorted(rows["fold"].unique()):
        tr, te = rows["fold"] != k, rows["fold"] == k
        if not te.any() or not tr.any():
            continue
        d = rows[tr]
        grp = np.bincount(pd.factorize(gid[tr.to_numpy()])[0])
        w = d["case"].map(w_case).to_numpy()
        ds = lgb.Dataset(d[feats], d["label"], group=grp, weight=w, free_raw_data=False)
        b = lgb.train(params, ds, num_boost_round=rounds)
        rows.loc[te, "oof"] = b.predict(rows.loc[te, feats])
        log(f"fold {k}: trained on {int(tr.sum()):,} rows, scored {int(te.sum()):,}")
    r = _report(rows, weights, lib)
    imp = pd.Series(b.feature_importance("gain"), index=feats) if b else None
    if imp is not None:
        imp = (100 * imp / max(imp.sum(), 1e-12)).sort_values(ascending=False).head(25)
    return {**r, "importance": imp}


def train(rows: pd.DataFrame, weights: dict[str, float], out, rounds: int = 400, seed: int = 0, drop=(), keep=(),
          log=print):
    """The shipped ranker: the cv recipe on every fold's molecules, saved as a LightGBM text model."""
    import lightgbm as lgb

    feats = features(rows.columns, drop, keep)
    rows = rows.sort_values(["case", "run", "molecule_id"]).reset_index(drop=True)
    gid = rows.groupby(["case", "run", "molecule_id"], sort=False).ngroup().to_numpy()
    n_case = rows[["case", "run", "molecule_id"]].drop_duplicates().groupby("case").size()
    w = rows["case"].map({c: weights.get(c, 0.0) / max(1, n_case.get(c, 1)) for c in n_case.index}).to_numpy()
    ds = lgb.Dataset(rows[feats], rows["label"], group=np.bincount(gid), weight=w)
    b = lgb.train(_params(seed), ds, num_boost_round=rounds)
    b.save_model(str(out))
    log(f"{out}: {len(feats)} features, {rounds} rounds, {len(n_case)} cases, {rows.groupby(['case', 'run', 'molecule_id']).ngroups:,} molecule-cases")
    return b


def score(rows: pd.DataFrame, model, weights: dict[str, float], lib=None) -> dict:
    """A trained model on rows it never saw (e.g. the holdout's cases): MRR per case next to E006's."""
    import lightgbm as lgb

    b = lgb.Booster(model_file=str(model))
    rows = rows.copy()
    for c in b.feature_name():
        if c not in rows:
            rows[c] = np.nan
    rows["oof"] = b.predict(rows[b.feature_name()])
    return _report(rows, weights, lib)


def _report(rows: pd.DataFrame, weights: dict[str, float], lib=None) -> dict:
    rr_new = _mrr(rows, "oof")
    rr_e006 = _mrr(rows, "final_rank", ascending=True)
    t = pd.DataFrame({"reranker": rr_new.groupby(level="case").mean(), "e006": rr_e006.groupby(level="case").mean()})
    first = rows.sort_values(["case", "run", "molecule_id", "oof"], ascending=[True, True, True, False]) \
        .groupby(["case", "run", "molecule_id"]).head(1)
    t["top1_changed"] = first.assign(ch=first["final_rank"] != 1).groupby("case")["ch"].mean()
    t["molecules"] = rr_new.groupby(level="case").size()
    t["weight"] = [weights.get(c, 0.0) for c in t.index]
    cal = {m: float((t[m] * t["weight"]).sum()) for m in ("reranker", "e006")}
    if lib:
        share, sc = lib
        cal = {m: v + share * sc for m, v in cal.items()}
    gain = (round(cal["reranker"] - cal["e006"], 4), *(round(x, 4) for x in _boot(rr_new, rr_e006, weights)))
    return {"table": t.round(4), "calibrated": {m: round(v, 4) for m, v in cal.items()}, "gain": gain, "rows": rows}


def _rss_gb() -> float:
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**30
    except (OSError, ValueError, IndexError):
        return float("nan")


def _peak_gb() -> float:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20      # KB on Linux
    except (ImportError, OSError):
        return float("nan")


def apply_dir(run, dumps, model, out="submission.csv", keep=(), procs: int = 4, log=print) -> pd.DataFrame:
    """Rerank a finished E006 run (its folder: submission.csv, e004_candidate_inputs.json; Engine 1's
    dumps in `dumps`) and write the new submission to `out` (relative to the run folder). `model`
    may be a dict {out file: model file}: several variants from one set of rows, each starting from
    E006's own submission. Returns the last variant's submission."""
    import lightgbm as lgb

    run = Path(run)
    base = pd.read_csv(run / "submission.csv", dtype=str)
    groups = _run_groups("test", run, Path(dumps) if dumps else None)
    for g in groups:                                    # _run_groups looks for dumps/<run name>/
        f = Path(dumps) / f"{g['molecule_id']}.npz" if dumps else None
        if g["e1"] is None and f is not None and f.exists():
            z = np.load(f, allow_pickle=False)
            g["e1"] = {"X": z["X"], "names": [str(x) for x in z["names"]], "smiles": [str(x) for x in z["smiles"]],
                       "score": z["score"]}
    rss0 = _rss_gb()
    rows = _rows(groups, procs, smiles_col=True)
    log(f"RERANK rows: {len(rows):,} candidates of {len(groups)} molecules, {rows.shape[1]} columns; "
        f"memory {rss0:.1f} -> {_rss_gb():.1f} GB, peak so far {_peak_gb():.1f} GB")
    keep = set(keep)
    n = len(base)
    sub = base
    for o, m in (model.items() if isinstance(model, dict) else [(out, model)]):
        b = lgb.Booster(model_file=str(m))
        feats = b.feature_name()
        x = rows.reindex(columns=list(dict.fromkeys(list(rows.columns) + feats)))
        x["oof"] = b.predict(x[feats]) if len(x) else []
        new, changed, e2_unknown = {}, 0, 0
        for mid, d in x.groupby("molecule_id", sort=False):
            if mid in keep or d["smiles"].isna().all():
                continue
            d = d[d["smiles"].notna()].sort_values(["oof", "final_rank"], ascending=[False, True], na_position="last")
            new[mid] = ";".join(d["smiles"].head(DEPTH))
            changed += int(d["final_rank"].iloc[0] != 1)
            if "e2_rank" in d and d["e2_rank"].notna().any():
                e2_first = d.loc[d["e2_rank"].idxmin()]
                e2_unknown += int("e1_rank" not in d or pd.isna(e2_first["e1_rank"]))
        sub = base.copy()
        sub["smiles"] = [new.get(k, v) for k, v in zip(sub["molecule_id"], sub["smiles"])]
        sub.to_csv(run / o, index=False)
        log(f"RERANK {Path(m).name} -> {o}: {len(new)} of {n} molecules reranked "
            f"({len(keep & set(sub.molecule_id))} kept as E006's), first candidate changed for {changed} "
            f"({changed / max(n, 1):.1%}), Engine 2's first unknown to Engine 1 for {e2_unknown} "
            f"({e2_unknown / max(n, 1):.1%}), {len(feats)} features, Engine 1 dumps for "
            f"{sum(g['e1'] is not None for g in groups)}")
    return sub


RULES = ("e2first", "pcdeep")
PC_DEPTH_ANCHOR = "K = 25"


def _rule_order(d: pd.DataFrame, rule: str) -> list:
    """Row labels of one molecule's candidates, in the rule's order (at most DEPTH)."""
    fin = d[d["final_rank"].notna()].sort_values("final_rank") if "final_rank" in d else d.iloc[:0]
    if rule == "e2first":
        e2 = d[d["e2_rank"].notna()] if "e2_rank" in d else d.iloc[:0]
        if len(e2):
            top = e2.loc[e2["e2_rank"].idxmin()]
            unknown = "e1_rank" not in d or pd.isna(top["e1_rank"])
            if unknown and top.get("final_rank") != 1:
                return [top.name] + [i for i in fin.index if i != top.name][: DEPTH - 1]
        return list(fin.index[:DEPTH])
    if rule == "pcdeep":
        if "pc_rank" not in d:
            return []
        q = d[(d["pc_rank"] > DEPTH) & (d["pc_rank"] <= 2 * DEPTH)].sort_values("pc_rank")
        return list(q.index)
    raise ValueError(f"unknown rule {rule}")


def rule_report(rows: pd.DataFrame, rule: str, weights: dict[str, float], lib=None) -> dict:
    """A rule's MRR@25 per case next to E006's, the calibrated scores and the gain's interval."""
    g = ["case", "run", "molecule_id"]
    rr, trig = {}, {}
    for k, d in rows.groupby(g, sort=False):
        order = _rule_order(d, rule)
        lab = d.loc[order, "label"].to_numpy() if order else np.zeros(0)
        hit = np.flatnonzero(lab == 1)
        rr[k] = 1.0 / (hit[0] + 1) if len(hit) else 0.0
        fin = list(d[d["final_rank"].notna()].sort_values("final_rank").index[:DEPTH])
        trig[k] = order != fin
    rr = pd.Series(rr).rename_axis(g)
    trig = pd.Series(trig).rename_axis(g)
    base = _mrr(rows, "final_rank", ascending=True)
    t = pd.DataFrame({"rule": rr.groupby(level="case").mean(), "e006": base.groupby(level="case").mean(),
                      "changed": trig.groupby(level="case").mean()})
    t["weight"] = [weights.get(c, 0.0) for c in t.index]
    cal = {m: float((t[m] * t["weight"]).sum()) for m in ("rule", "e006")}
    if lib:
        share, sc = lib
        cal = {m: v + share * (sc if m == "e006" or rule != "pcdeep" else 0.0) for m, v in cal.items()}
    gain = (round(cal["rule"] - cal["e006"], 4), *(round(x, 4) for x in _boot(rr, base.reindex(rr.index), weights)))
    return {"table": t.round(4), "calibrated": {m: round(v, 4) for m, v in cal.items()}, "gain": gain}


def recall(rows: pd.DataFrame, depths=(1, DEPTH)) -> pd.DataFrame:
    """Per case and role: where the answer sits in each channel's list (share of molecules with it
    at rank <= each depth, and anywhere), and the lists' lengths."""
    g = ["case", "run", "molecule_id"]
    t = rows[rows["label"] == 1].set_index(g)
    m = rows.groupby(g).agg(role=("role", "first"),
                            **{f"n_{s}": (f"n_{s}", "first") for s in ("final", "e2", "pc", "e1") if f"n_{s}" in rows})
    for c in ("final_rank", "e1_rank", "e2_rank", "pc_rank"):
        r = t[c] if c in t else pd.Series(dtype=float)
        r = r.reindex(m.index)
        for dpt in depths:
            m[f"{c[:-5]}_top{dpt}"] = r.le(dpt)
        m[f"{c[:-5]}_any"] = r.notna()
    m["any_channel"] = m[[c for c in m.columns if c.endswith("_any") and not c.startswith("final")]].any(axis=1)
    m = m.reset_index()
    out = m.groupby(["case", "role"]).agg(
        molecules=("role", "size"),
        **{c: (c, "mean") for c in m.columns if "_top" in c or c.endswith(("_any", "any_channel"))},
        **{f"{c}_median": (c, "median") for c in m.columns if c.startswith("n_")},
        **{f"{c}_max": (c, "max") for c in m.columns if c.startswith("n_")})
    return out.round(3)


def apply_rule(run, dumps, rule, out="submission.csv", keep=(), procs: int = 4, log=print) -> pd.DataFrame:
    """A probe rule on a finished E006 run (see apply_dir); molecules in `keep` stay E006's, and a
    molecule the rule has no candidate for gets a placeholder (pcdeep)."""
    run = Path(run)
    base = pd.read_csv(run / "submission.csv", dtype=str)
    groups = _run_groups("test", run, Path(dumps) if dumps else None)
    for g in groups:
        f = Path(dumps) / f"{g['molecule_id']}.npz" if dumps else None
        if g["e1"] is None and f is not None and f.exists():
            z = np.load(f, allow_pickle=False)
            g["e1"] = {"X": z["X"][:, :0], "names": [], "smiles": [str(x) for x in z["smiles"]], "score": z["score"]}
    rows = _rows(groups, procs, smiles_col=True)
    if rule == "pcdeep":
        deep = sum(len(g["pc"]) > DEPTH for g in groups)
        if not deep:      # the notebook's PubChem lists stop at 25 (its edit did not take): keep E006's file
            log(f"RULE pcdeep: no PubChem list longer than {DEPTH}; submission.csv stays E006's own")
            return base
        log(f"RULE pcdeep: {deep} of {len(groups)} molecules have PubChem ranks beyond {DEPTH}")
    keep, new, changed = set(keep), {}, 0
    for mid, d in rows.groupby("molecule_id", sort=False):
        if mid in keep:
            continue
        order = _rule_order(d, rule)
        fin = list(d[d["final_rank"].notna()].sort_values("final_rank").index[:DEPTH])
        if rule == "e2first" and order == fin:
            continue
        new[mid] = ";".join(d.loc[order, "smiles"].dropna()) or "CCO"
        changed += 1
    sub = base.copy()
    default = (lambda v: v) if rule == "e2first" else (lambda v: "CCO")
    sub["smiles"] = [new.get(k, v if k in keep else default(v)) for k, v in zip(sub["molecule_id"], sub["smiles"])]
    sub.to_csv(run / out, index=False)
    log(f"RULE {rule} -> {out}: changed {changed} of {len(sub)} molecules ({len(keep & set(sub.molecule_id))} kept "
        f"as E006's), Engine 1 dumps for {sum(g['e1'] is not None for g in groups)}, peak {_peak_gb():.1f} GB")
    return sub


E1_ANCHOR = "                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))"
END_ANCHOR = "del _factorial_entry"
VARIANT_MODELS = {"ranks": "model.txt", "all": "model_all.txt", "nolib": "model_nolib.txt", "noe1": "model_noe1.txt"}


def kaggle_code(models: dict | None, procs: int = 4, dump="/tmp/e1dump", rule: str | None = None) -> tuple[str, str]:
    """The two pieces of code E006 gets (plain text): Engine 1's dump, right after its ranker score
    (indented as that line; a failure only prints, so Engine 1 never loses a molecule), and the
    reranker after the notebook's last line (a failure prints its traceback and leaves E006's own
    submission.csv: on the board, exactly E006's score then means the reranker did not run)."""
    i16, i20 = " " * 16, " " * 20
    e1 = (f"\n{i16}try:\n{i20}__import__('os').makedirs('{dump}', exist_ok=True); "
          f"np.savez_compressed(__import__('os').path.join('{dump}', f'{{mid}}.npz'), "
          "X=np.concatenate([X, F], 1).astype(np.float32), names=np.array(list(FEATURES) + list(names)), "
          "smiles=np.array([str(s) for s in C.smiles]), score=np.asarray(score, np.float32))"
          f"\n{i16}except Exception as _de:\n{i20}print('E1DUMP failed', mid, repr(_de), flush=True)")
    if rule:
        keep = "_rk" if rule == "e2first" else "set()"
        call = (f"\n    from casmi26.rerank import apply_rule as _rad"
                f"\n    _rad('.', '{dump}', '{rule}', 'submission.csv', keep={keep}, procs={procs})")
    else:
        mp = ", ".join(f"'{o}': '{m}'" for o, m in sorted(models.items(), key=lambda kv: kv[0] == "submission.csv"))
        call = ("\n    from casmi26.rerank import apply_dir as _rad"
                f"\n    _rad('.', '{dump}', {{o: _ro.path.join(_ro.path.dirname(_rm), f) for o, f in {{{mp}}}.items()}},"
                f" keep=_rk, procs={procs})")
    epi = ("\ntry:"
           "\n    import os as _ro, sys as _rs, glob as _rg, pandas as _rp"
           "\n    _rm = sorted(_rg.glob('/kaggle/input/casmi26-rerank/**/model.txt', recursive=True)"
           " + _rg.glob('/kaggle/input/datasets/robertomanea/casmi26-rerank/**/model.txt', recursive=True))[0]"
           "\n    _rs.path.insert(0, _ro.path.dirname(_rm))"
           "\n    _rk = {m for m in _rp.read_csv('submission.csv', dtype=str).molecule_id"
           " if float(BASE.get(m, ([], [], 0.0))[2]) >= LIB_TAU}"
           + call +
           "\nexcept Exception as _re:"
           "\n    import traceback as _rt; _rt.print_exc()"
           "\n    print('RERANK FAILED: submission.csv stays E006 own list:', repr(_re), flush=True)")
    return e1, epi


def kaggle_edits(models: dict | None, procs: int = 4, dump="/tmp/e1dump", rule=None) -> list[tuple[str, str]]:
    """The same code as literal edits of the notebook's raw .ipynb text (JSON-escaped), for
    scripts/adopt_multi.sh ("OLD=>NEW") or `apply_edits`."""
    e1, epi = kaggle_code(models, procs, dump, rule)
    esc = lambda t: json.dumps(t)[1:-1]
    edits = [(E1_ANCHOR, E1_ANCHOR + esc(e1)), (END_ANCHOR, END_ANCHOR + esc(epi))]
    if rule == "pcdeep":      # the PubChem channel's list length (probe_core2.py, written by the notebook)
        edits.append((PC_DEPTH_ANCHOR, f"K = {2 * DEPTH}"))
    return edits


def apply_edits(notebook, out, edits) -> None:
    text = Path(notebook).read_text()
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise ValueError(f"edit must occur exactly once, found {n}: {old!r}")
        text = text.replace(old, new)
    json.loads(text)                                    # still a valid notebook
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text)


def _params(seed: int = 0) -> dict:
    return {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 5, 25], "learning_rate": 0.05,
            "num_leaves": 31, "min_data_in_leaf": 40, "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambdarank_truncation_level": 30, "label_gain": [0, 1], "verbose": -1,
            "seed": seed, "num_threads": 8}


def diagnose(rows: pd.DataFrame, log=print) -> dict:
    """Artifacts of the offline cases: things a learner could use offline that the test set would not show."""
    g = ["case", "run", "molecule_id"]
    out = {}
    r = rows.copy()
    for c in ("e1_rank", "e2_rank", "final_rank", "prefusion_rank", "pc_rank"):
        if c not in r:
            r[c] = np.nan
    r["in_e1"] = r["e1_rank"].notna().astype(int)
    r["in_e2"] = r["e2_rank"].notna().astype(int)
    # rules: each engine alone, and each engine's list with the other engine's unknowns moved first
    r["e2_absent_first"] = np.where(r["e2_rank"].notna(), r["e2_rank"] + 1000 * r["in_e1"], np.nan)
    r["e1_absent_first"] = np.where(r["e1_rank"].notna(), r["e1_rank"] + 1000 * r["in_e2"], np.nan)
    rules = {c: _mrr(r, c, ascending=True).groupby(level="case").mean()
             for c in ("final_rank", "prefusion_rank", "e1_rank", "e2_rank", "pc_rank", "e2_absent_first",
                       "e1_absent_first")}
    out["rules"] = pd.DataFrame(rules).round(4)
    # how often a candidate is unknown to the other engine: the answer vs the other engine's top-5 wrong ones
    t = r[r.label == 1]
    w2 = r[(r.label == 0) & (r.e2_rank <= 5)]
    w1 = r[(r.label == 0) & (r.e1_rank <= 5)]
    out["absent"] = pd.DataFrame({
        "answer_not_in_e1": t.groupby("case")["in_e1"].apply(lambda x: 1 - x.mean()),
        "e2_top5_wrong_not_in_e1": w2.groupby("case")["in_e1"].apply(lambda x: 1 - x.mean()),
        "answer_not_in_e2": t.groupby("case")["in_e2"].apply(lambda x: 1 - x.mean()),
        "e1_top5_wrong_not_in_e2": w1.groupby("case")["in_e2"].apply(lambda x: 1 - x.mean()),
    }).round(3)
    # single features that put the answer first among Engine 1's top 50 (either direction, missing last)
    e = r[r.e1_rank <= 50]
    e = e[e.groupby(g)["label"].transform("max") == 1]
    rate = {}
    for c in [c for c in e.columns if c.startswith("e1f_")]:
        best = 0.0
        for asc in (True, False):
            d = e.sort_values(g + [c], ascending=[True, True, True, asc], na_position="last")
            first = d.groupby(g, sort=False).head(1)
            best = max(best, float(first.groupby("case")["label"].mean().mean()))
        rate[c] = best
    out["features"] = pd.Series(rate, dtype=float).sort_values(ascending=False).head(20).round(3)
    for k, v in out.items():
        log(f"\n{k}:\n{v.to_string()}")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--case", action="append", required=True, help="NAME=RUN[+RUN...]")
    b.add_argument("--dumps", default=None, help="folder of Engine 1 dumps, one subfolder per run name")
    b.add_argument("--out", required=True)
    b.add_argument("--procs", type=int, default=8)
    c = sub.add_parser("cv")
    c.add_argument("--rows", required=True)
    c.add_argument("--weights", nargs="+", required=True, help="CASE=SHARE ...")
    c.add_argument("--lib", default=None, help="SHARE:MRR of the library-hit case, added to both scores")
    c.add_argument("--rounds", type=int, default=400)
    c.add_argument("--out", default=None, help="out-of-fold scores (parquet)")
    c.add_argument("--drop", nargs="*", default=[], help="feature REGEX to leave out")
    c.add_argument("--keep", nargs="*", default=[], help="feature REGEX to keep (all if none)")
    t = sub.add_parser("train")
    t.add_argument("--rows", required=True)
    t.add_argument("--weights", nargs="+", required=True, help="CASE=SHARE ...")
    t.add_argument("--rounds", type=int, default=400)
    t.add_argument("--out", required=True, help="model file (LightGBM text)")
    t.add_argument("--drop", nargs="*", default=[])
    t.add_argument("--keep", nargs="*", default=[])
    sc = sub.add_parser("score")
    sc.add_argument("--rows", required=True)
    sc.add_argument("--model", required=True)
    sc.add_argument("--weights", nargs="+", required=True, help="CASE=SHARE ...")
    sc.add_argument("--lib", default=None, help="SHARE:MRR of the library-hit case")
    ap_ = sub.add_parser("apply")
    ap_.add_argument("--run", required=True, help="finished E006 run folder")
    ap_.add_argument("--dumps", default=None, help="Engine 1 dumps of that run (one npz per molecule)")
    ap_.add_argument("--model", required=True)
    ap_.add_argument("--out", default="submission_rerank.csv", help="written in the run folder")
    ap_.add_argument("--procs", type=int, default=4)
    ed = sub.add_parser("edits", help="E006's edits for the reranker (Kaggle)")
    ed.add_argument("--variant", default="ranks", choices=sorted(VARIANT_MODELS),
                    help="the model that writes submission.csv")
    ed.add_argument("--extra", nargs="*", default=[], choices=sorted(VARIANT_MODELS),
                    help="also write submission_<variant>.csv (not submitted)")
    ed.add_argument("--rule", choices=RULES, default=None, help="a probe rule instead of a model")
    ed.add_argument("--procs", type=int, default=4)
    ed.add_argument("--dump", default="/tmp/e1dump", help="Engine 1's dump folder")
    ed.add_argument("--format", choices=["adopt", "plain"], default="adopt")
    ed.add_argument("--apply", nargs=2, metavar=("NOTEBOOK", "OUT"), help="write the edited notebook")
    ru = sub.add_parser("rule")
    ru.add_argument("--rows", required=True)
    ru.add_argument("--rule", choices=RULES, required=True)
    ru.add_argument("--weights", nargs="+", required=True, help="CASE=SHARE ...")
    ru.add_argument("--lib", default=None, help="SHARE:MRR of the library-hit case")
    rc = sub.add_parser("recall")
    rc.add_argument("--rows", required=True)
    rc.add_argument("--depths", default="1,25", help="ranks to report, e.g. 1,5,25,50,100,200")
    dg = sub.add_parser("diagnose")
    dg.add_argument("--rows", required=True)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220)
    if a.cmd == "build":
        t = build(dict(x.split("=", 1) for x in a.case), a.dumps, a.procs)
        t.to_parquet(a.out, index=False)
        print(f"{len(t):,} rows, {t.groupby(['case', 'run', 'molecule_id']).ngroups:,} molecule-cases, "
              f"{t.shape[1] - len(ID_COLS)} features; answer among the candidates: "
              f"{t.groupby(['case', 'run', 'molecule_id'])['label'].max().groupby(level='case').mean().round(3).to_dict()}")
    elif a.cmd == "train":
        w = {k: float(v) for k, v in (x.split("=", 1) for x in a.weights)}
        train(pd.read_parquet(a.rows), w, a.out, a.rounds, drop=a.drop, keep=a.keep)
    elif a.cmd == "score":
        w = {k: float(v) for k, v in (x.split("=", 1) for x in a.weights)}
        r = score(pd.read_parquet(a.rows), a.model, w, tuple(float(x) for x in a.lib.split(":")) if a.lib else None)
        print(r["table"].to_string())
        print("calibrated score:", r["calibrated"], " gain [95% interval]:", r["gain"])
    elif a.cmd == "apply":
        apply_dir(a.run, a.dumps, a.model, a.out, procs=a.procs)
    elif a.cmd == "edits":
        models = {"submission.csv": VARIANT_MODELS[a.variant],
                  **{f"submission_{v}.csv": VARIANT_MODELS[v] for v in a.extra}}
        if a.apply:
            apply_edits(a.apply[0], a.apply[1], kaggle_edits(models, a.procs, a.dump, a.rule))
            print(f"{a.apply[1]}: E006 + {a.rule or 'reranker ' + a.variant}")
        elif a.format == "adopt":
            for old, new in kaggle_edits(models, a.procs, a.dump, a.rule):
                print(f"{old}=>{new}")
        else:
            e1, epi = kaggle_code(models, a.procs, a.dump, a.rule)
            print(f"# 1. Engine 1: replace the line with /tmp/e1dump after\n#{E1_ANCHOR}\n# by:{e1}\n")
            print(f"# 2. last cell: replace everything after `{END_ANCHOR}` by:{epi}")
    elif a.cmd == "rule":
        w = {k: float(v) for k, v in (x.split("=", 1) for x in a.weights)}
        r = rule_report(pd.read_parquet(a.rows), a.rule, w, tuple(float(x) for x in a.lib.split(":")) if a.lib else None)
        print(r["table"].to_string())
        print(f"calibrated score ({a.rule}):", r["calibrated"], " gain [95% interval]:", r["gain"])
    elif a.cmd == "recall":
        print(recall(pd.read_parquet(a.rows), tuple(int(x) for x in a.depths.split(","))).T.to_string())
    elif a.cmd == "diagnose":
        diagnose(pd.read_parquet(a.rows))
    else:
        w = {k: float(v) for k, v in (x.split("=", 1) for x in a.weights)}
        lib = tuple(float(x) for x in a.lib.split(":")) if a.lib else None
        r = cv(pd.read_parquet(a.rows), w, lib, a.rounds, drop=a.drop, keep=a.keep)
        print(r["table"].to_string())
        print("calibrated score:", r["calibrated"], " gain [95% interval]:", r["gain"])
        if r["importance"] is not None:
            print("\nmost used features (last fold, % of gain):\n" + r["importance"].round(1).to_string())
        if a.out:
            r["rows"][ID_COLS + ["oof", "final_rank"]].to_parquet(a.out, index=False)


if __name__ == "__main__":
    cli()
