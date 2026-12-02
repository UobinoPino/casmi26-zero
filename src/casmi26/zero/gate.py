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
Shares   a chain also says what a file is made of: the share of its queries whose set holds the answer, read from the
         mean of what it says of them, placed between what it says on the bench of a set that holds the answer and of
         one that does not. That is the file's share as far as a set looks in the file as its kind does on the bench.
         The lab checks the reading where it knows the answer: the panel weighed again so that a set holds the answer
         of fewer or of more queries, what the chain reads then (each fold against the others' means), and how far the
         reading of a file of 400 queries goes by chance (ZGATE ..., what a file is made of).
Kernel   --pack copies one chain (BY) into a pack of cluster/zero_pack.sh: gate.json, the models' files and the strength
         the lists `chain` and `chain4` of casmi26.zero.infer follow it with. Every list of such a pack that goes
         through the gate says what the chain reads of its file (ZINFER gate); the lists main and derived keep the
         constants. A chain is of one Phase 1: a pack whose rank.json is of another is refused.

    python -m casmi26.zero.gate --rank RANK --folds SPLIT --lanes BENCH --out OUT [--procs 28]
    python -m casmi26.zero.gate --out OUT --pack PACK --by columns|rankers --strength 0.5
RANK is the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json). Writes OUT/gate.json and the chains fit
on every fold (gate_LIST_BY_SET.txt: LIST main or derived, BY columns or rankers), which a kernel reads only from a pack
they were copied into. The log ends with the lines to read (ZGATE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from casmi26.zero import bench, rank, table

PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 40, "feature_fraction": 0.8, "lambda_l2": 1.0,
          "max_bin": 63, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True,
          "monotone_constraints_method": "intermediate"}
ROUNDS, PATIENCE, FLAT = 400, 30, 60                          # FLAT: the rounds of a fold that has nothing to stop on
EVIDENCE = ["logit", "fp", "emb", "lib_best", "frag_pars", "frag_one", "x", "s"]   # of one candidate, on no scale of its set
# of a derivative: its parents' votes, its parent's score, what it adds; of a writing (lane 5 in the set): how sure the generator is
MADE = {"D": ["d_votes", "d_pscore", "d_gain", "g_score"], "P": ["g_score"]}
ABOUT = ["q_nspec", "q_peaks", "q_mass", "q_tims"]            # the query: the same in every world
UP = {"top", "lead", "ptop", *(f"{a}_{c}" for c in EVIDENCE for a in ("first", "best"))}   # more of it can only speak for the set
STRENGTHS = (1.0, 0.5)
LISTS = {"main": ("K", "P"), "derived": ("K", "P", "D")}      # the lists of casmi26.zero.infer and the sets each merges
BY = {"columns": "encoder", "rankers": "ranker"}              # a variant and the score it summarises a set by
CLIP = 1e-6
MARGIN = 0.005                                                # a model is kept when its loss out of fold is this much under its share's
TILTS = (0.5, 2.0, 4.0)                                       # the constants again, with PubChem's share times these
NOISE = 6
FILE, DRAWS = 400, 200                                        # the size of the file the shares' reading is checked for, and its draws
SAID = {"K": "K", "P": "P where K does not hold it", "D": "D where neither does"}   # what each model of the chain is asked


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


def features(q: pd.DataFrame, where: dict, sets: dict, scores: dict, temps: dict, names=None) -> tuple[np.ndarray, list]:
    """The chain's columns, one row per query: the summary of each of its sets (NaN where it has none) and the query's
    own facts. scores, temps: {kind: what the set's candidates are listed by, its temperature}. names: the columns a
    saved chain reads, in its order (one the table cannot give is an error); None: every column the table has a value
    for, as the lab fits a chain."""
    got = {}
    for kind, s in sets.items():
        ev = {c: s.t[c].to_numpy(np.float64) for c in [*EVIDENCE, *MADE.get(kind, [])] if c in s.t.columns}
        if names is None:
            ev = {c: v for c, v in ev.items() if np.isfinite(v).any()}
        for name, v in summary(scores[kind], s.starts, s.sizes, temps[kind], ev).items():
            full = np.full(len(q), np.nan)
            full[where[kind]] = v
            got[f"{kind}_{name}"] = full
    for c in ABOUT:
        got[c] = q[c].to_numpy(np.float64)
    names = list(got) if names is None else list(names)
    missing = [n for n in names if n not in got]
    if missing:
        raise KeyError(f"the chain reads {missing}, which the table of this file does not hold: the pack's rankers and its gate "
                       "are not of the same Phase 1")
    return np.column_stack([got[n] for n in names]).astype(np.float32), names


def file_sets(t: pd.DataFrame, kinds) -> tuple[pd.DataFrame, dict, dict]:
    """The sets of a query file's table (casmi26.zero.infer: one query per molecule, the rows of a set together, the
    sets numbered by gid) as `features` takes them: the queries (one row per molecule that has a set), {kind: the query
    of every set, in the sets' order} and {kind: the set's rows with their starts and sizes}."""
    q = t.drop_duplicates("mol")[["mol", *ABOUT]].sort_values("mol", kind="stable").reset_index(drop=True)
    at = q["mol"].to_numpy()
    where, sets = {}, {}
    for kind in kinds:
        rows = t[t["set"] == kind]
        starts, sizes = table.groups(rows["gid"].to_numpy())
        sets[kind] = SimpleNamespace(kind=kind, t=rows, starts=starts, sizes=sizes)
        where[kind] = np.searchsorted(at, rows["mol"].to_numpy()[starts]).astype(np.int64)
    return q, where, sets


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
            # what the model says on the bench of a set that holds the answer and of one that does not (p: its answers
            # out of fold), and how well a file's share is read from that
            try:
                info[kind].update(means=means(p, y, w, train), shift=reading_check(p, y, w, fold, train))
            except Exception as err:  # noqa: BLE001  (a look aside: the chain and its measure stand without it)
                info[kind].update(means=None, shift=None)
                print(f"ZGATE warning: what a file is made of could not be read for the set {kind} ({type(err).__name__}: {err})", flush=True)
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


# ---- what a file is made of ---------------------------------------------------------------------------
def means(p, y, w, rows) -> dict | None:
    """What a model of the chain says on average of the sets that hold the answer (with) and of those that do not
    (without), over the queries `rows` by their weights; None when one of the two is not among them."""
    p, y, w = np.asarray(p, np.float64), np.asarray(y, np.float64), np.asarray(w, np.float64) * rows
    a, b = float((w * (y > 0)).sum()), float((w * (y == 0)).sum())
    if not a > 0 or not b > 0:
        return None
    return {"with": round(float((w * p * (y > 0)).sum() / a), 6), "without": round(float((w * p * (y == 0)).sum() / b), 6)}


def shares(p, w, told: dict | None) -> float | None:
    """The share of the queries whose set holds the answer, read from the mean of what the model says of them: on the
    bench it says told["with"] on average of a set that holds the answer and told["without"] of one that does not, so
    a file whose mean stands between the two holds the answer in that proportion. It is the file's share when a set
    looks in the file as its kind does on the bench; a model whose two means are not apart reads nothing (None).
    w: what each query counts."""
    p, w = np.asarray(p, np.float64), np.asarray(w, np.float64)
    if not told or not len(p) or not w.sum() > 0 or told["with"] - told["without"] < 0.01:
        return None
    return float(np.clip(((w * p).sum() / w.sum() - told["without"]) / (told["with"] - told["without"]), 0.0, 1.0))


def moved(p, prior: float, share: float) -> np.ndarray:
    """Probabilities learnt where the share was `prior`, as they are where it is `share` (Bayes' rule)."""
    p = np.asarray(p, np.float64)
    a, b = share / prior * p, (1 - share) / (1 - prior) * (1 - p)
    return a / np.maximum(a + b, 1e-300)


def file_shares(p: dict, told: dict, kinds) -> dict:
    """What a file is made of, as a chain reads it as a whole: {kind: the share of its queries whose set of that kind
    holds the answer, "nowhere": the share no set does}. p: the chain's answers, one per query (0: no such set);
    told: {kind: {"by": "model" or "share", "share": the share the model learnt with, "means": what it says on the
    bench}}. A set left to its share, or whose model reads nothing, counts that share of the queries the sets before
    it leave. A query counts for a set by the chance that no set before holds its answer."""
    n = len(next(iter(p.values()))) if p else 0
    left, out = np.ones(n), {}
    for kind in kinds:
        there, prior, r = p[kind] > 0, float(told[kind]["share"]), p[kind]
        share = shares(p[kind][there], left[there], told[kind].get("means")) if told[kind]["by"] == "model" and 0 < prior < 1 else None
        if share is None:
            out[kind] = round(float((left * r).sum() / max(n, 1)), 4)
        else:                                                 # the share read, of the queries that have such a set and are still open
            out[kind] = round(float(share * left[there].sum() / max(n, 1)), 4)
            r = np.where(there, moved(np.clip(p[kind], CLIP, 1 - CLIP), prior, float(np.clip(share, 0.001, 0.999))), 0.0)
        left = left * (1.0 - r)
    out["nowhere"] = round(max(1.0 - sum(out.values()), 0.0), 4)
    return out


def reading_check(p, y, w, fold, rows, n: int = FILE, draws: int = DRAWS, seed: int = 0) -> dict | None:
    """Whether a model of the chain reads what a file is made of, where the answer is known: the queries it was asked
    (rows), weighed again so that the set holds the answer of fewer, of as many and of more of them (true); the share
    read from their out-of-fold answers, each against the means of the folds it is not in (read); and how far the
    reading of a file of n queries drawn from them goes (spread: its standard deviation over the draws)."""
    p, y, w, fold = np.asarray(p, np.float64), np.asarray(y, np.float64), np.asarray(w, np.float64), np.asarray(fold)
    rows = rows & (fold >= 0)
    base = _share(y, w, rows)
    m1, m0 = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for f in sorted(set(fold[rows])):
        told = means(p, y, w, rows & (fold != f))
        if told is not None:
            m1[rows & (fold == f)], m0[rows & (fold == f)] = told["with"], told["without"]
    rows = rows & np.isfinite(m1)
    if not 0 < base < 1 or not rows.any() or float(np.nanmean(m1[rows] - m0[rows])) < 0.01:
        return None
    p, y, w, gap, off = p[rows], y[rows], w[rows], (m1 - m0)[rows], (p - m0)[rows]
    rng = np.random.default_rng(seed)
    out = {"true": [], "read": [], "spread": [], "n": int(n)}
    for target in (0.6 * base, base, 1.0 - 0.6 * (1.0 - base)):
        again = w * np.where(y > 0, target / base, (1.0 - target) / (1.0 - base))
        out["true"].append(round(float((again * y).sum() / again.sum()), 4))
        out["read"].append(round(float(np.clip((again * off).sum() / (again * gap).sum(), 0.0, 1.0)), 4))
        pick = rng.choice(len(p), size=(draws, n), p=again / again.sum())
        out["spread"].append(round(float(np.std(np.clip(off[pick].sum(axis=1) / gap[pick].sum(axis=1), 0.0, 1.0))), 4))
    return out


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


def mark(report: dict) -> str:
    """What tells one Phase 1 from another (rank.json): the rounds its folds chose, its temperatures, its columns, its
    priors. A chain reads sets summarised with them, so it is of that Phase 1 only."""
    told = {name: report.get(name) for name in ("kaggle", "temperature", "features", "rounds", "final_rounds")}
    return hashlib.md5(json.dumps(told, sort_keys=True, default=str).encode()).hexdigest()[:12]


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
    res = {"lists": {}, "strengths": list(strengths), "params": PARAMS, "rank": str(rank_dir), "discount": rank.DISCOUNT,
           "phase1": mark(report)}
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
            cells = [f"{SAID[k]}: the set holds the answer of " + " / ".join(f"{v:.0%}" for v in s["true"]) + " of the queries > read as "
                     + " / ".join(f"{v:.0%}" for v in s["read"]) + f" (a file of {s['n']}: within {max(s['spread']):.0%}, two times in three)"
                     for k, i in got["chains"][by]["sets"].items() if (s := i.get("shift"))]
            if cells:
                said.append(f"ZGATE {which}, by the {by}, what a file is made of as the chain reads it, on the panel weighed again: "
                            + " | ".join(cells))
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


# ---- a chain in a pack, and a query file read with it -------------------------------------------------
def _same_phase1(res: dict, report: dict) -> bool:
    """Whether the lab's chains are of the Phase 1 of this rank.json (a gate.json written before the mark existed: by
    its priors and temperatures)."""
    if res.get("phase1"):
        return res["phase1"] == mark(report)
    got = (res.get("lists") or {}).get("main") or {}
    kag, temp = report.get("kaggle") or {}, report.get("temperature") or {}
    return got.get("priors") == {k: float((kag.get("priors") or {}).get(k, 0.0)) for k in LISTS["main"]} and all(
        float(v) == float(temp.get(f"encoder_{k}" if by == "columns" else k) or 1.0)
        for by in BY for k, v in ((got.get("chains") or {}).get(by) or {}).get("temperatures", {}).items())


def pack(lab, to, by: str, strength: float) -> dict:
    """One chain of the lab into a pack (cluster/zero_pack.sh, which has put Phase 1's files there): gate.json (what
    the chain reads, per set its model's file or the share that stands for it, the strength the lists that follow the
    chain use, what the bench said of it) and the models' files."""
    lab, to, strength = Path(lab), Path(to), float(strength)
    if by not in BY:
        raise SystemExit(f"ZPACK FAILED: a chain is by the {' or by the '.join(BY)}, not {by!r} (ZPACK_GATE=columns:0.5)")
    if not 0 < strength <= 1:
        raise SystemExit(f"ZPACK FAILED: the strength a list follows the chain with is above 0 and at most 1, not {strength:g} (ZPACK_GATE={by}:0.5)")
    for folder, name, then in ((lab, "gate.json", "the lab did not run there (bash cluster/zero_gate.sh --submit)"), (to, "rank.json", "it is no pack")):
        if not (folder / name).exists():
            raise SystemExit(f"ZPACK FAILED: no {name} in {folder}: {then}")
    res, report = json.loads((lab / "gate.json").read_text()), json.loads((to / "rank.json").read_text())
    if not _same_phase1(res, report):
        raise SystemExit(f"ZPACK FAILED: the chains of {lab} are not of the Phase 1 this pack holds (Phase 1 ran again after the lab): "
                         "bash cluster/zero_gate.sh --submit, then the pack again")
    label = "" if strength == 1 else ", half" if strength == 0.5 else f", x{strength:g}"
    use = {"by": by, "strength": strength, "phase1": mark(report), "lab": str(lab), "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "discount": rank.DISCOUNT, "lists": {}}
    for which, got in res["lists"].items():
        c = (got.get("chains") or {}).get(by)
        if which not in LISTS or not c:
            continue
        sets = {}
        for kind, i in c["sets"].items():
            sets[kind] = {"by": i["by"], "share": i["share"], "auc": i.get("auc"), "means": i.get("means"), "shift": i.get("shift")}
            if i["by"] == "model":
                name = f"gate_{which}_{by}_{kind}.txt"
                if not (lab / name).exists():
                    raise SystemExit(f"ZPACK FAILED: gate.json of {lab} names a model for the set {kind} of the list {which} and there is no {name}")
                shutil.copyfile(lab / name, to / f"{name}.tmp")
                os.replace(to / f"{name}.tmp", to / name)
                sets[kind].update(file=name, rounds=i.get("final_rounds"))
        change = ((got.get("changes") or {}).get(f"by the {by}{label}") or {}).get("every")
        ceiling = ((got.get("changes") or {}).get("knows the set") or {}).get("every")
        use["lists"][which] = {"kinds": list(LISTS[which]), "features": c["features"], "temperatures": c["temperatures"], "sets": sets,
                               "bench": {"constant": got["variants"]["constant (phase 1)"]["board"]["every"],
                                         "change": change and {k: change[k] for k in ("board", "board_calibrated")},
                                         "ceiling": ceiling and ceiling["board"]}}
    main = use["lists"].get("main")
    if not main or not any(i["by"] == "model" for i in main["sets"].values()):
        raise SystemExit(f"ZPACK FAILED: the chain by the {by} of {lab} learnt nothing of the sets K and P (ZGATE: nothing learnt): "
                         "a gate that reads them would be the constants again")
    (to / "gate.json").write_text(json.dumps(use, indent=1) + "\n")
    for which, c in use["lists"].items():
        ch = c["bench"]["change"]
        print(f"ZPACK gate, the chain by the {by} of the list {which}: "
              + ", ".join(f"{k} " + (f"a model of {i['rounds']} rounds" if i["by"] == "model" else f"the share {i['share']:.3f}") for k, i in c["sets"].items())
              + f"; the list {'chain' if which == 'main' else 'chain4'} follows it at strength {strength:g}: on the bench "
              + (f"{ch['board']:+.4f} against the constants ({ch['board_calibrated']:+.4f} as September paid it)" if ch else
                 "not measured at this strength (ZGATE_ARGS='--strengths ...' for cluster/zero_gate.sh)"), flush=True)
    return use


def packed(use: dict, kinds) -> tuple[str, dict]:
    """The chain of a pack for a list that merges the sets `kinds`."""
    name = next((w for w, ks in LISTS.items() if ks == tuple(kinds)), None)
    if name is None or name not in (use.get("lists") or {}):
        raise KeyError(f"the pack's gate.json has no chain for the sets {', '.join(kinds)} (it has the lists: "
                       f"{', '.join(use.get('lists') or {}) or 'none'}): cluster/zero_gate.sh after the Phase 1 that has them, then the pack again")
    return name, use["lists"][name]


def read_file(use: dict, pack_dir, t: pd.DataFrame, kinds, scores: dict, priors: dict, procs: int = 1):
    """A pack's chain on the sets of a query file. use: the pack's gate.json; t: the file's table (casmi26.zero.infer);
    scores: {kind: what the chain summarises the candidates of the set by, in the order of the set's rows}; priors:
    the constants. Gives {kind: P(the answer is in the set), one per query, as the chain says it}, the same at the
    pack's strength (the geometric mean with the constants), {kind: the query of every set} and what the chain read."""
    import lightgbm as lgb

    name, c = packed(use, kinds)
    q, where, sets = file_sets(t, kinds)
    x, names = features(q, where, sets, scores, {k: float(c["temperatures"][k]) for k in kinds}, c["features"])
    p = {}
    for kind in kinds:
        told, there = c["sets"][kind], np.zeros(len(q), bool)
        there[where[kind]] = True
        if told["by"] == "model":
            model = lgb.Booster(model_file=str(Path(pack_dir) / told["file"]))
            if model.feature_name() != names:
                raise ValueError(f"{told['file']} reads {model.feature_name()}, gate.json says {names}")
            v = model.predict(x, num_threads=max(1, procs)) if len(q) else np.zeros(0)
        else:
            v = np.full(len(q), float(told["share"]))
        p[kind] = np.where(there & (v > 0), np.clip(v, CLIP, 1 - CLIP), 0.0)
    post = posterior(p, kinds)
    strength, const = float(use.get("strength") or 0.0), {k: float(priors.get(k, 0.0)) for k in kinds}
    n = max(len(q), 1)
    info = {"chain": name, "by": use.get("by"), "strength": strength, "queries": int(len(q)), "discount": rank.DISCOUNT,
            "learnt": {k: c["sets"][k]["by"] for k in kinds}, "one_by_one": {k: round(float(post[k].sum() / n), 4) for k in kinds},
            "as_a_whole": file_shares(p, c["sets"], kinds), "constants": {k: round(v, 4) for k, v in const.items()},
            "spread": {k: round(max(s["spread"]) * float(np.sqrt(s["n"] / n)), 4) for k in kinds if (s := c["sets"][k].get("shift"))},
            "bench": c.get("bench")}
    return post, blend(post, const, strength), where, info


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", help="the folder of casmi26.zero.rank"); ap.add_argument("--folds"); ap.add_argument("--lanes")
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=0, help="a fixed number of rounds (default: each fold chooses on the next one)")
    ap.add_argument("--strengths", default=",".join(f"{a:g}" for a in STRENGTHS), help="1 is the chain, 0 the constants")
    ap.add_argument("--pack", help="copy a chain of OUT into this pack, for the kernel (nothing is measured)")
    ap.add_argument("--by", choices=list(BY), default="columns"); ap.add_argument("--strength", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.pack:
        pack(a.out, a.pack, a.by, a.strength)
        return
    if not (a.rank and a.folds and a.lanes):
        ap.error("--rank, --folds and --lanes say what to measure (or --pack PACK, to copy a chain of --out into a pack)")
    run(a.rank, a.folds, a.lanes, a.out, a.procs, a.rounds, strengths=[float(x) for x in a.strengths.split(",") if x.strip()])


if __name__ == "__main__":
    cli()
