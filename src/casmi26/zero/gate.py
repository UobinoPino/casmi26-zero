"""The gate that reads the sets: how likely each set of a query is to hold the answer, from what the set looks like.

casmi26.zero.rank merges the sets of candidates of a query (K the known structures, P PubChem without them, D the
derivatives) with constants: the chance that K holds the answer is the board's share of the worlds whose answer is
known, whatever K looks like. Its log says what a gate that knew better could add (ZRANK headroom). This module
measures how much of that a gate that reads the sets gets, on the files of Phase 1 and without changing any of them.

Chain    three small models, each asked about the queries the ones before it leave open:
             pK = P(K holds the answer)                       on every query that has known structures
             pP = P(P holds the answer | K does not)          on the queries whose K does not hold it
             pD = P(D holds the answer | K and P do not)      on the queries where neither does (lane 4 in the table)
         so P(K) = pK, P(P) = (1 - pK) pP, P(D) = (1 - pK)(1 - pP) pD x DISCOUNT, and inside a set the softmax of its
         ranker, as before. A model that is not clearly more likely out of fold than the share of its sets that hold
         the answer (MARGIN: on noise a model comes out up to 3% worse, never 0.1% better) is left for that share, so a
         chain that learns nothing gives back what the constants stand for.
Reads    of every set: the score its first candidate is listed by, its lead on the second, its chance in the softmax,
         the size of the set, and what the spectra say of that candidate and of the best one of the set (the encoder's
         scores, the library's similarity, the pieces, the judge, the simulator: the columns of the table that compare
         nothing with the others of the set); of the query: number of spectra, of peaks, mass. More of a set's own
         evidence can only speak for the set. Nothing says how many structures the databases hold around the query:
         next to the size of a set it would give the world away (the bench counts them before it hides the answer).
Variants `by the columns`: a set is summarised in the encoder's order, so the gate reads what the rankers read and the
         pipeline keeps its two levels. `by the rankers`: in the order of the rankers' out-of-fold scores, a third
         level. Each at full strength and at half (the geometric mean with the constants; --strengths for others).
Folds    as the rankers: the model for fold f never sees fold f and stops on the fold after it. The rankers' scores it
         reads are out of fold themselves, but the rankers that scored the other folds saw the molecules of fold f:
         the small optimism of every stack, which `by the columns` does not have.
Queries  one per molecule and world; a world weighs its share of the board, a molecule its role's weight. A molecule
         PubChem does not hold cannot live in world C and is left out of it, as the bench leaves it out.
Checks   the constant gate must score what Phase 1 wrote; a chain on noise must tell nothing of the sets (AUC 0.5), and
         what it does to the lists is what a chain's own noise does: a gain counts beyond it; the gate that knows which
         set holds the answer is the ceiling.
Besides  two looks at the constant gate itself. Inside a set that holds the answer: how often the first and the second
         candidate are right, next to what the softmax says of them (the gate multiplies that chance by the set's).
         And the constants with PubChem's share halved, doubled, quadrupled: the crudest gate there is after the
         constants. Where a tilt gains, the softmaxes already say something of which set holds the answer (a flat one
         holds it less often) that constants cannot use; a chain is worth its models by what it adds to the best tilt.

    python -m casmi26.zero.gate --rank RANK --folds SPLIT --lanes BENCH --out OUT [--procs 28]
RANK is the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json). Writes OUT/gate.json and the chains fit
on every fold (gate_LIST_BY_SET.txt: LIST main or derived, BY columns or rankers), which no kernel reads yet. The log
ends with the lines to read (ZGATE).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench, rank

PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 40, "feature_fraction": 0.8, "lambda_l2": 1.0,
          "max_bin": 63, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True,
          "monotone_constraints_method": "intermediate"}
ROUNDS, PATIENCE, FLAT = 400, 30, 60                          # FLAT: the rounds of a fold that has nothing to stop on
EVIDENCE = ["logit", "fp", "emb", "lib_best", "frag_pars", "frag_one", "x", "s"]   # of one candidate, on no scale of its set
MADE = {"D": ["d_votes", "d_pscore", "d_gain"]}               # of a derivative: its parents' votes, its parent's score, what it adds
ABOUT = ["q_nspec", "q_peaks", "q_mass", "q_tims"]            # the query: the same in every world
UP = {"top", "lead", "ptop", *(f"{a}_{c}" for c in EVIDENCE for a in ("first", "best"))}   # more of it can only speak for the set
STRENGTHS = (1.0, 0.5)
LISTS = {"main": ("K", "P"), "derived": ("K", "P", "D")}      # the lists of casmi26.zero.infer and the sets each merges
BY = {"columns": "encoder", "rankers": "ranker"}              # a variant and the score it summarises a set by
CLIP = 1e-6
MARGIN = 0.005                                                # a model is kept when its loss out of fold is this much under its share's
TILTS = (0.5, 2.0, 4.0)                                       # the constants again, with PubChem's share times these
NOISE = 6


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- what a set looks like ----------------------------------------------------------------------------
def summary(score, starts, sizes, temp: float = 1.0, columns: dict | None = None) -> dict:
    """What a set looks like to the gate, one value per set (the rows of a set contiguous). score: what its candidates
    are listed by; temp: the temperature of that score's softmax; columns: {name: the table's column}, of which the
    gate reads the value of the first candidate and the best value of the set."""
    columns = columns or {}
    s = np.asarray(score, np.float64) / temp
    starts, sizes = np.asarray(starts, np.int64), np.asarray(sizes, np.int64)
    if not len(starts):
        return {name: np.zeros(0) for name in ("top", "lead", "ptop", "lsize", *(f"{a}_{c}" for c in columns for a in ("first", "best")))}
    order = np.lexsort((-s, np.repeat(np.arange(len(starts)), sizes)))
    first = order[starts]
    second = np.where(sizes > 1, s[order[np.minimum(starts + 1, len(s) - 1)]], np.nan)
    out = {"top": s[first], "lead": s[first] - second, "ptop": rank.softmax(s, starts, sizes)[first], "lsize": np.log(sizes.astype(np.float64))}
    for name, v in columns.items():
        v = np.asarray(v, np.float64)
        out[f"first_{name}"] = v[first]
        out[f"best_{name}"] = np.fmax.reduceat(v, starts)     # the best value any candidate has; NaN when none has one
    return out


def queries(sets: dict, in_pubchem: set) -> tuple[pd.DataFrame, dict]:
    """One row per (molecule, world) that has a set: role, fold, what the query looks like, which sets it has and which
    hold the answer, whether the molecule can live in that world. And {kind: the query of every set, in the sets'
    order}."""
    firsts = [s.t.iloc[s.starts][["mol", "world", "role", "fold", *ABOUT]] for s in sets.values()]
    q = pd.concat(firsts, ignore_index=True).drop_duplicates(["mol", "world"]).sort_values(["mol", "world"], kind="stable").reset_index(drop=True)
    at = {mw: i for i, mw in enumerate(zip(q["mol"], q["world"]))}
    where = {}
    for kind, s in sets.items():
        idx = np.fromiter((at[mw] for mw in zip(s.t["mol"].to_numpy()[s.starts], s.world)), np.int64, len(s.starts))
        has, there = np.zeros(len(q), bool), np.zeros(len(q), bool)
        has[idx], there[idx] = s.has, True
        q[f"has_{kind}"], q[f"set_{kind}"], where[kind] = has, there, idx
    q["lives"] = ((q["world"] != "C") | q["mol"].isin(in_pubchem)).to_numpy()
    return q, where


def weights(q: pd.DataFrame, worlds) -> np.ndarray:
    """What a query counts for the chain: its role's weight, every world scaled to its share of the board (the share
    of a world without a database answer that the bench did not run goes to the ones it ran); 0 for a molecule that
    cannot live in its world. Mean 1 over the queries that count."""
    quota = {w: bench.QUOTA[w] for w in worlds}
    here = [w for w in rank.NOWHERE if w in quota]
    gone = sum(bench.QUOTA[w] for w in rank.NOWHERE if w not in quota)
    if here and gone:
        total = sum(quota[w] for w in here)
        for w in here:
            quota[w] *= (total + gone) / total
    lives = q["lives"].to_numpy(bool)
    w = np.array([rank.ROLE_WEIGHT.get(r, 1.0) for r in q["role"]], np.float64) * lives
    for world, share in quota.items():
        sel = lives & (q["world"] == world).to_numpy()
        if sel.any():
            w[sel] *= share / w[sel].sum()
    return w / w[w > 0].mean() if (w > 0).any() else w


def features(q: pd.DataFrame, where: dict, sets: dict, scores: dict, temps: dict) -> tuple[np.ndarray, list]:
    """The chain's columns, one row per query: the summary of each of its sets (NaN where it has none) and the query's
    own facts. scores, temps: {kind: what the set's candidates are listed by, its temperature}."""
    names, cols = [], []
    for kind, s in sets.items():
        ev = {c: s.t[c].to_numpy(np.float64) for c in [*EVIDENCE, *MADE.get(kind, [])] if c in s.t.columns}
        ev = {c: v for c, v in ev.items() if np.isfinite(v).any()}
        for name, v in summary(scores[kind], s.starts, s.sizes, temps[kind], ev).items():
            full = np.full(len(q), np.nan)
            full[where[kind]] = v
            names.append(f"{kind}_{name}")
            cols.append(full)
    for c in ABOUT:
        names.append(c)
        cols.append(q[c].to_numpy(np.float64))
    return np.column_stack(cols).astype(np.float32), names


# ---- the chain ----------------------------------------------------------------------------------------
def monotone(names, kind: str) -> list[int]:
    """+1 for the evidence of the set the model is asked about, 0 elsewhere (its size, the other sets, the query)."""
    return [1 if n.startswith(f"{kind}_") and n[len(kind) + 1:] in UP else 0 for n in names]


def fit(x, y, w, names, kind: str, rounds: int, valid=None, procs: int = 1):
    """Trees for `does the set hold the answer`, by the weighted log loss. valid = (x, y, w): stop on its loss."""
    import lightgbm as lgb

    p = {**PARAMS, "num_threads": procs, "monotone_constraints": monotone(names, kind)}
    train = lgb.Dataset(x, label=y, weight=w, feature_name=list(names), free_raw_data=False)
    if valid is None:
        return lgb.train(p, train, num_boost_round=rounds), rounds
    vx, vy, vw = valid
    booster = lgb.train({**p, "metric": "binary_logloss"}, train, num_boost_round=rounds,
                        valid_sets=[lgb.Dataset(vx, label=vy, weight=vw, reference=train)], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return booster, int(booster.best_iteration or rounds)


def _two(y, rows) -> bool:
    return bool(rows.any()) and 0 < y[rows].sum() < rows.sum()


def _share(y, w, rows) -> float:
    return float((y[rows] * w[rows]).sum() / max(w[rows].sum(), 1e-12)) if rows.any() else 0.0


def cross_fit(x, y, w, fold, train, names, kind: str, rounds: int = 0, procs: int = 1) -> tuple[np.ndarray, list]:
    """Every query's probability from a model that did not see its fold, and the rounds each fold chose. train: the
    queries the model learns from; a fold whose others hold one answer only gets their share."""
    out, chosen = np.zeros(len(y)), []
    for f in sorted(set(fold[fold >= 0])):
        test = fold == f
        rows = train & ~test
        if not _two(y, rows):
            out[test] = _share(y, w, rows)
            continue
        n = rounds
        if not n:
            inner = train & (fold == (f + 1) % rank.FOLDS)
            rest = rows & ~inner
            n = fit(x[rest], y[rest], w[rest], names, kind, ROUNDS, (x[inner], y[inner], w[inner]), procs)[1] if _two(y, inner) and _two(y, rest) else FLAT
        chosen.append(n)
        out[test] = fit(x[rows], y[rows], w[rows], names, kind, n, procs=procs)[0].predict(x[test])
    return out, chosen


def auc(score, y, rows) -> float | None:
    """The chance that a query whose set holds the answer has a higher probability than one whose set does not."""
    a, b = score[rows & (y > 0)], score[rows & (y == 0)]
    if not len(a) or not len(b):
        return None
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return round(float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))), 4)


def log_loss(p, y, w, rows) -> float | None:
    if not rows.any():
        return None
    p = np.clip(p[rows], CLIP, 1 - CLIP)
    return round(float(-(w[rows] * (y[rows] * np.log(p) + (1 - y[rows]) * np.log(1 - p))).sum() / max(w[rows].sum(), 1e-12)), 4)


def chain(q: pd.DataFrame, x: np.ndarray, names: list, kinds, rounds: int = 0, procs: int = 1, final: bool = False, guard: bool = True):
    """The chain out of fold: {kind: P(the set holds the answer | the sets before it do not), one per query; 0 where
    the query has no such set}, what each model learnt, and (final) the models fit on every fold. guard: a model that
    is not clearly more likely out of fold than the share of its sets that hold the answer is left for that share."""
    fold, w = q["fold"].to_numpy(np.int64), q["weight"].to_numpy(np.float64)
    out, info, models = {}, {}, {}
    free = w > 0                                              # the queries no earlier set holds the answer of
    for kind in kinds:
        y, there = q[f"has_{kind}"].to_numpy(np.float64), q[f"set_{kind}"].to_numpy(bool)
        train = free & there
        p, chosen = cross_fit(x, y, w, fold, train, names, kind, rounds, procs)
        flat = np.zeros(len(y))                               # the share of the other folds' sets that hold the answer
        for f in sorted(set(fold[fold >= 0])):
            flat[fold == f] = _share(y, w, train & (fold != f))
        loss, loss_flat, told = log_loss(p, y, w, train), log_loss(flat, y, w, train), auc(p, y, train)
        learnt = bool(chosen) and loss is not None and loss < (1.0 - MARGIN) * loss_flat
        if guard and not learnt:
            p = flat
        out[kind] = np.where(there & (p > 0), np.clip(p, CLIP, 1 - CLIP), 0.0)
        share = _share(y, w, train)
        info[kind] = {"queries": int(train.sum()), "hold_the_answer": int(y[train].sum()), "share": round(share, 6), "rounds": chosen,
                      "auc": told, "loss": loss, "loss_constant": loss_flat,
                      "by": "model" if learnt or not guard else "share", "mean": round(_share(out[kind], w, train), 4)}
        if final and learnt:
            n = int(np.median(chosen)) if chosen else FLAT
            models[kind] = fit(x[train], y[train], w[train], names, kind, n, procs=procs)[0]
            g = models[kind].feature_importance("gain")
            info[kind].update(final_rounds=n, gain={f: round(float(v / max(g.sum(), 1e-12)), 4)
                                                    for f, v in sorted(zip(names, g), key=lambda fv: -fv[1]) if v > 0})
        free = free & ~(y > 0)
    return out, info, models


def posterior(p: dict, kinds) -> dict:
    """The chain's answers -> P(the answer is in the set), one per query: each set takes its chance of what the sets
    before it leave, the derivatives discounted as casmi26.zero.rank discounts them."""
    out, left = {}, 1.0
    for kind in kinds:
        out[kind] = left * p[kind] * (rank.DISCOUNT if kind == "D" else 1.0)
        left = left * (1.0 - p[kind])
    return out


def blend(post: dict, priors: dict, strength: float) -> dict:
    """The geometric mean of the constants and the chain's probabilities: strength 1 is the chain, 0 the constants."""
    return {kind: np.where(v > 0, float(priors.get(kind, 0.0)) ** (1.0 - strength) * v ** strength, 0.0) for kind, v in post.items()}


def inside(sets, score, temp: float) -> dict | None:
    """In the sets the ranker of this kind trains on (they hold the answer): how often the first and the second
    candidate are right, and the chance the softmax gives them (means by the sets' weights)."""
    use = sets.use
    if not use.any():
        return None
    s, sizes = np.asarray(score, np.float64) / temp, sets.sizes
    order = np.lexsort((-s, np.repeat(np.arange(len(sets.starts)), sizes)))
    p, w = rank.softmax(s, sets.starts, sizes), sets.weight[use]
    out = {"sets": int(use.sum())}
    for name, at in (("first", 0), ("second", 1)):
        rows = order[np.minimum(sets.starts + at, len(s) - 1)][use]
        has = (sizes > at)[use]
        out[name] = {"right": round(float((w * has * (sets.y[rows] > 0)).sum() / w.sum()), 4), "says": round(float((w * has * p[rows]).sum() / w.sum()), 4)}
    return out


# ---- the lab ------------------------------------------------------------------------------------------
def line(name: str, r: dict) -> str:
    return rank.line(name, r).replace(f"ZRANK {name:24}", f"ZGATE {name:30}", 1)


def read(rank_dir) -> tuple[pd.DataFrame, dict, dict, dict]:
    """The files of Phase 1: the table, its report, and per set the candidates' out-of-fold scores in the table's order
    ({kind: {"ranker", "encoder"}}), the sets themselves ({kind: rank.Sets})."""
    rank_dir = Path(rank_dir)
    for name in ("table.parquet", "oof.parquet", "rank.json"):
        if not (rank_dir / name).exists():
            raise SystemExit(f"ZGATE FAILED: no {name} in {rank_dir}: Phase 1 did not finish there (cluster/zero_rank.sh)")
    t = pd.read_parquet(rank_dir / "table.parquet")
    oof = pd.read_parquet(rank_dir / "oof.parquet")
    report = json.loads((rank_dir / "rank.json").read_text())
    sets, scores = {}, {}
    for kind in ("K", "P", "D"):
        if not (t["set"] == kind).any() or kind not in report["kaggle"]:
            continue
        s, o = rank.Sets(t, kind), oof[oof["set"] == kind].reset_index(drop=True)
        same = len(o) == len(s.t) and all((o[c].to_numpy() == s.t[c].to_numpy()).all() for c in ("mol", "world", "key14"))
        if not same:
            raise SystemExit(f"ZGATE FAILED: oof.parquet and table.parquet in {rank_dir} do not hold the same candidates of the set {kind}: "
                             "they are of two runs of Phase 1 (cluster/zero_rank.sh writes both)")
        sets[kind], scores[kind] = s, {"ranker": o["score"].to_numpy(np.float64), "encoder": o["encoder"].to_numpy(np.float64)}
    return t, report, sets, scores


def run(rank_dir, folds, lanes, out, procs: int = 1, rounds: int = 0, seed: int = 0, strengths=None) -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, all_sets, all_scores = read(rank_dir)
    kag, temp1 = report["kaggle"], report["temperature"]
    judge = rank.Judge(folds, lanes, t, procs)
    rng = np.random.default_rng(seed)
    strengths = tuple(float(a) for a in (strengths or STRENGTHS))
    label = {a: "" if a == 1 else ", half" if a == 0.5 else f", x{a:g}" for a in strengths}
    res = {"lists": {}, "strengths": list(strengths), "params": PARAMS, "rank": str(rank_dir), "discount": rank.DISCOUNT}
    _log(f"table: {len(t):,} rows, sets " + ", ".join(f"{k} {len(s.starts):,}" for k, s in all_sets.items()) + f", worlds {''.join(judge.worlds)}", start)
    said, written = [], set()
    print("ZGATE MRR@25 out of fold by role and world, then what the list would score on the board if the worlds' shares are right", flush=True)

    for which, kinds in LISTS.items():
        if not all(k in all_sets for k in kinds):
            continue
        sets = {k: all_sets[k] for k in kinds}
        # the list as Phase 1 wrote it for Kaggle: every set by the score and the temperature of rank.json, the constants as priors
        parts = [(sets[k], all_scores[k][kag[k]["by"]], float(kag[k]["temperature"] or 1.0)) for k in kinds]
        priors = {k: float(kag["priors"].get(k, 0.0)) for k in kinds}
        q, where = queries(sets, judge.in_pubchem)
        q["weight"] = weights(q, judge.worlds)
        got = {"variants": {}, "chains": {}, "changes": {}, "priors": priors, "queries": int(len(q)), "counted": int((q["weight"] > 0).sum())}
        res["lists"][which] = got

        def measure(name: str, post: dict) -> dict:
            rows = rank.gated(parts, {k: v if np.ndim(v) == 0 else np.asarray(v, np.float64)[where[k]] for k, v in post.items()})
            r = judge(rows, f"{which}: {name}")
            got["variants"][name] = r
            print(line(f"{which}: {name}", r), flush=True)
            return r

        const = measure("constant (phase 1)", priors)
        got["inside"] = {k: inside(s, score, temp) for k, (s, score, temp) in zip(kinds, parts)}
        for by, source in BY.items():
            temps = {k: float(temp1.get(f"encoder_{k}" if by == "columns" else k) or 1.0) for k in kinds}
            x, names = features(q, where, sets, {k: all_scores[k][source] for k in kinds}, temps)
            p, info, models = chain(q, x, names, kinds, rounds, procs, final=True)
            got["chains"][by] = {"sets": info, "features": names, "temperatures": temps}
            for kind, model in models.items():
                model.save_model(str(out / f"gate_{which}_{by}_{kind}.txt"))
                written.add(f"gate_{which}_{by}_{kind}.txt")
            post = posterior(p, kinds)
            for strength in strengths:
                r = measure(f"by the {by}{label[strength]}", blend(post, priors, strength))
                got["changes"][f"by the {by}{label[strength]}"] = {role: rank.change(r, const, role) for role in ("every", "gold")}
            _log(f"{which}, by the {by}: " + "; ".join(f"{k} rounds {i['rounds']}" for k, i in info.items()), start)
        # the same chain on columns of noise: it has nothing to read, and must score what the constants score
        noise = [f"noise{j}" for j in range(NOISE)]
        p, info, _ = chain(q, rng.normal(size=(len(q), NOISE)).astype(np.float32), noise, kinds, rounds or FLAT, procs, guard=False)
        control = measure("control (noise)", posterior(p, kinds))
        got["chains"]["noise"] = {"sets": info}
        knows = measure("knows the set", {k: q[f"has_{k}"].to_numpy(np.float64) for k in kinds})
        got["tilts"] = {}
        for tilt in TILTS if priors.get("P", 0) > 0 else ():
            r = judge(rank.gated(parts, {**priors, "P": priors["P"] * tilt}))
            got["tilts"][f"{tilt:g}"] = {role: rank.change(r, const, role) for role in ("every", "gold")}
        got["changes"]["knows the set"] = {role: rank.change(knows, const, role) for role in ("every", "gold")}
        got["changes"]["control (noise)"] = {role: rank.change(control, const, role) for role in ("every", "gold")}
        name1 = ("ranker K and P" if kag["P"]["by"] == "ranker" else "ranker K, encoder P") if which == "main" else \
            f"lane 4 by {'its ranker' if kag['D']['by'] == 'ranker' else 'the encoder'}"
        wrote = (report["variants"].get(name1) or {}).get("board")
        # (rank.json keeps the temperatures to three decimals, as the kernel reads them: a list may differ in a near tie)
        same = bool(wrote) and all(abs(wrote[role] - v) <= 5e-4 for role, v in const["board"].items())
        got["check"] = {"phase1": wrote, "here": const["board"], "same": same, "variant": name1}

        for by in BY:
            said.append(f"ZGATE {which}, by the {by}, does the set hold the answer, out of fold: " + " | ".join(
                f"{k}: {i['hold_the_answer']:,} of {i['queries']:,} queries"
                + ("" if i["loss"] is None else f", loss {i['loss']:.4f} (their share alone {i['loss_constant']:.4f})")
                + (f", AUC {i['auc']:.3f}" if i["auc"] is not None and i["by"] == "model" else "")
                + (", reads " + ", ".join(f"{f} {v:.2f}" for f, v in list(i["gain"].items())[:4]) if i.get("gain") else "")
                + ("" if i["by"] == "model" else " > nothing learnt: the share stands for it")
                for k, i in got["chains"][by]["sets"].items()))
        for name, by_role in got["changes"].items():
            said.append(f"ZGATE {which}, {name}, against the constant gate: " + " | ".join(
                f"{role}: " + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items()) + f" > on the board {c['board']:+.4f}"
                + (f", {c['board_calibrated']:+.4f} as September paid it" if name.startswith("by the") else "") for role, c in by_role.items()))
        short = []
        for by in BY:
            cells = [f"{'x1' if a == 1 else f'x{a:g}'} {c['board']:+.4f} ({c['board_calibrated']:+.4f})"
                     for a in strengths for c in [got["changes"][f"by the {by}{label[a]}"]["every"]]]
            short.append(f"by the {by} " + ", ".join(cells))
        said.append(f"ZGATE {which}, in short, on the board against the constant gate as the bench measures it (as September paid it: gains x "
                    f"{rank.DISCOUNT}, costs x {rank.COST}): " + " | ".join(short)
                    + f" | a gate that knew the set {got['changes']['knows the set']['every']['board']:+.4f}")
        said.append(f"ZGATE {which}, inside a set that holds the answer, how often a candidate is right (what its softmax says): " + " | ".join(
            f"{k} first {i['first']['right']:.1%} ({i['first']['says']:.1%}), second {i['second']['right']:.1%} ({i['second']['says']:.1%}) "
            f"over {i['sets']:,} sets" for k, i in got["inside"].items() if i))
        if got["tilts"]:
            said.append(f"ZGATE {which}, the constants with PubChem's share x" + " / x".join(got["tilts"])
                        + ", on the board against the constant gate (as September paid it): "
                        + " / ".join(f"{c['every']['board']:+.4f} ({c['every']['board_calibrated']:+.4f})" for c in got["tilts"].values())
                        + "; in world B and C: " + " / ".join(f"{c['every']['worlds'].get('B', 0):+.3f} {c['every']['worlds'].get('C', 0):+.3f}"
                                                              for c in got["tilts"].values()))
        blind = got["chains"]["noise"]["sets"]
        said.append(f"ZGATE {which}, checks: the constant gate scores {const['board']['every']:.4f} here and "
                    + ("nothing" if not wrote else f"{wrote['every']:.4f}") + f" in Phase 1 ({name1})"
                    + ("" if got["check"]["same"] else " > NOT THE SAME: these are not the files Phase 1 scored")
                    + " | a chain on noise tells nothing of the sets (AUC " + ", ".join(f"{k} {i['auc']:.3f}" for k, i in blind.items() if i["auc"] is not None)
                    + f": must be about 0.5) and changes the board by {got['changes']['control (noise)']['every']['board']:+.4f} (what noise alone "
                    "does to the lists: a chain's gain counts beyond it)")

    if not res["lists"]:
        raise SystemExit(f"ZGATE FAILED: the table of {rank_dir} has not both the sets K and P with their rankers: there is nothing to gate")
    for which in LISTS:                                       # a chain of an earlier run that this one did not learn is not kept
        for name in (f"gate_{which}_{by}_{kind}.txt" for by in BY for kind in ("K", "P", "D")):
            if name not in written:
                (out / name).unlink(missing_ok=True)
    judge.cache.save()
    worst = max((n for v in judge.leaks.values() for n in v.values()), default=0)
    res.update(leaks=judge.leaks, worlds=judge.worlds, seconds=round(time.time() - start, 1))
    (out / "gate.json").write_text(json.dumps(res, indent=1) + "\n")
    for text in said:
        print(text, flush=True)
    print(f"ZGATE leaks (must be 0): {worst} | {res['seconds']:.0f} s", flush=True)
    print("ZGATE json", json.dumps({which: {"constant": got["variants"]["constant (phase 1)"]["board"]["every"],
                                            **{name: c["every"]["board"] for name, c in got["changes"].items()}}
                                    for which, got in res["lists"].items()}), flush=True)
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="the folder of casmi26.zero.rank"); ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=0, help="a fixed number of rounds (default: each fold chooses on the next one)")
    ap.add_argument("--strengths", default=",".join(f"{a:g}" for a in STRENGTHS), help="1 is the chain, 0 the constants")
    a = ap.parse_args(argv)
    run(a.rank, a.folds, a.lanes, a.out, a.procs, a.rounds, strengths=[float(x) for x in a.strengths.split(",") if x.strip()])


if __name__ == "__main__":
    cli()
