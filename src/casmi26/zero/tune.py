"""Do the rankers' settings deserve to change? A nested search for every set, and the average of several seeds.

The rankers of Phase 1 (casmi26.zero.rank) all train with the same settings, written once by hand (rank.PARAMS) and
never searched: only the number of rounds is chosen on data. This module searches them for each set (K, P, D) without
letting the search grade itself, and measures the average of several seeds next to it.

Nested   for every fold f of the panel (the outer fold) a search runs on the other four alone. A trial trains on three
         of them and is read on the fourth, in turn, so every molecule of the four gets a score from trees that did
         not see it; the trial's two numbers are read on those scores. The settings the search prefers are then refit
         on the four folds and score fold f, which no step of the search has seen. So a search of many trials cannot
         flatter itself: what it gains on the folds it looked at is not what is reported.
Two aims  every trial is read twice, and the search (Optuna's TPE with two objectives) looks for both at once:
           loss  the cross-entropy the trees are trained with, at its fitted temperature (rank.nll);
           MRR   the reciprocal rank of the answer in the merged list after the gate: the set's new scores next to
                 the other sets' scores of today, through the gate's constant priors, the first TOP places, the
                 worlds in the board's shares and the roles at the rankers' weights (Board, below).
         `tuned on the loss` and `tuned on the MRR` are the trial that is best on each. Trials that are worse than
         half of the finished ones on both numbers after half of their folds are stopped there.
Seeds    the same settings trained with SEEDS seeds (the columns each tree draws change) and their scores averaged.
Verdict  every variant replaces one set's scores in today's list and goes through the bench's own judge (rank.Judge),
         the other sets as they are today. It is worth a pack when the gold molecules' board gains at least MARGIN and
         the list is better in all the outer folds but one at most; else today's settings stay.
Final    the settings a pack would be built with come from one more search on all five folds (ZTUNE final). Its own
         numbers are the ones a search flatters, and they are not reported as an estimate.

Today's list is the one Phase 1 wrote (oof.parquet, rank.json): K and P, and D when the table holds lane 4, through the
gate's constant priors. The lists for Kaggle go through the learned gate (casmi26.zero.gate): a variant chosen here
still needs its Phase 1, gate and pack before it is a list.

    python -m casmi26.zero.tune --rank RANK --folds SPLIT --lanes BENCH --out OUT [--procs 28] [--minutes 480]
Writes OUT/tune.json and OUT/studies (one file per search: a job that is stopped goes on from the searches it
finished). No file of Phase 1 or of the bench is written. The log ends with the lines to read (ZTUNE).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench, rank

# what a trial may change, and between which values (log: drawn on a logarithmic scale)
SPACE = {"learning_rate": (0.02, 0.2, "log"), "num_leaves": (4, 63, "logint"), "min_data_in_leaf": (5, 300, "logint"),
         "feature_fraction": (0.4, 1.0, "float"), "lambda_l2": (0.01, 50.0, "log"), "min_sum_hessian_in_leaf": (1e-4, 1.0, "log")}
CAP = 2500              # rounds a trial may take (a low learning rate needs more than rank.ROUNDS)
SEEDS = 5
TRIALS = 100            # trials a search may run when the time allows
STARTUP = 14            # trials drawn at random before the sampler reads the ones done
PRUNE_AFTER = 8         # finished trials before any is stopped early
MARGIN = 0.003          # what the gold board must gain before settings change
KINDS = ("K", "P", "D")
VARIANTS = ("today, the search's rounds", "today, 5 seeds", "tuned on the loss", "tuned on the loss, 5 seeds", "tuned on the MRR",
            "tuned on the MRR, 5 seeds")
_W: dict = {}           # what the processes of a set's pool share: its rows, columns and threads


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def today() -> dict:
    """Today's value of everything a trial may change."""
    return {name: rank.PARAMS[name] for name in SPACE}


def brief(params: dict) -> str:
    short = {"learning_rate": "rate", "num_leaves": "leaves", "min_data_in_leaf": "leaf", "feature_fraction": "columns", "lambda_l2": "l2",
             "min_sum_hessian_in_leaf": "hessian"}
    return ", ".join(f"{short[name]} {params[name]:.3g}" for name in SPACE if name in params)


# ---- the gate on every list, fast -----------------------------------------------------------------------------------
class Board:
    """Today's list of every (molecule, world), and what it scores when one set's scores change.

    The same list rank.gated and the bench's judge make (log prior of the set + log softmax inside it; an answer from a
    lane that may not know it in its world is dropped; a structure counts once), read without building it: the place
    of the answer is one more than the structures above it. Structures are told apart by the first block of the
    InChIKey, the judge by the metric's key, so the two can differ by a place on a few lists.
    """

    def __init__(self, parts: dict, priors: dict, eligible: dict | None = None, top: int = bench.TOP):
        self.sets = {kind: p[0] for kind, p in parts.items()}
        self.priors = {kind: float(priors.get(kind, 0) or 0) for kind in parts}
        self.top = top
        self.span, at = {}, 0
        for kind, sets in self.sets.items():
            self.span[kind] = (at, at + len(sets.t))
            at += len(sets.t)
        col = lambda name: np.concatenate([s.t[name].to_numpy() for s in self.sets.values()]) if at else np.zeros(0)  # noqa: E731
        mol, world = col("mol"), col("world").astype(object)
        self.worlds = [w for w in bench.WORLDS if w in set(world)]
        wcode = pd.Series(world).map({w: j for j, w in enumerate(bench.WORLDS)}).to_numpy(np.int64)
        self.lid, first = pd.factorize(pd.factorize(mol)[0].astype(np.int64) * len(bench.WORLDS) + wcode)
        self.n = len(first)
        self.key = pd.factorize(col("key14"))[0].astype(np.int64)
        self.nkeys = int(self.key.max()) + 2 if at else 1
        lane = col("lane").astype(np.int64)
        allowed = np.fromiter((ln in bench.ANSWER_FROM[w] for w, ln in zip(world, lane)), bool, at)
        y = np.concatenate([s.y > 0 for s in self.sets.values()]) if at else np.zeros(0, bool)
        self.y = y & allowed
        self.drop = y & ~allowed                                   # the bench's enforce: neither the answer nor a rival
        self.row_fold = col("fold").astype(np.int64)
        head = np.zeros(self.n, np.int64)
        head[self.lid[::-1]] = np.arange(at)[::-1]                 # the first row of every list
        self.world = world[head]
        self.fold = self.row_fold[head]
        self.mol = mol[head]
        self.role = col("role").astype(object)[head]
        self.rw = np.array([rank.ROLE_WEIGHT.get(r, 1.0) for r in self.role])
        self.counts = self.fold >= 0
        for w, lives in (eligible or {}).items():                  # the molecules that cannot live in a world are left out of it
            self.counts &= ~((self.world == w) & ~np.isin(self.mol, list(lives)))
        self.logp = np.full(at, -np.inf)
        for kind, (sets, score, temp) in parts.items():
            a, b = self.span[kind]
            self.logp[a:b] = self.logp_of(kind, score, temp)
        self.logp[self.drop] = -np.inf

    def logp_of(self, kind: str, score, temp: float) -> np.ndarray:
        """log P(candidate) of every row of a set from its scores: the gate's constant prior, the softmax inside."""
        sets = self.sets[kind]
        if self.priors[kind] <= 0 or not len(sets.t):
            return np.full(len(sets.t), -np.inf)
        p = rank.softmax(np.asarray(score, np.float64) / temp, sets.starts, sets.sizes)
        return np.log(self.priors[kind]) + np.log(np.maximum(p, 1e-300))

    def rr(self, new: dict | None = None, folds=None) -> np.ndarray:
        """Per list, 1 / the place of the answer (0 beyond `top`, or when no set holds it). new: {kind: log P of its rows}
        in place of today's; folds: only the lists of these folds are read (the others say 0)."""
        logp = self.logp
        if new:
            logp = logp.copy()
            for kind, v in new.items():
                a, b = self.span[kind]
                logp[a:b] = np.where(self.drop[a:b], -np.inf, v)
        live = np.ones(len(logp), bool) if folds is None else np.isin(self.row_fold, list(folds))
        ans = np.full(self.n, -np.inf)
        yi = np.flatnonzero(self.y & live)
        np.maximum.at(ans, self.lid[yi], logp[yi])
        mine = ans[self.lid]
        above = np.flatnonzero(live & ~self.y & np.isfinite(mine) & (logp > mine))
        pairs = np.unique(self.lid[above].astype(np.int64) * self.nkeys + self.key[above])
        place = 1 + np.bincount(pairs // self.nkeys, minlength=self.n)
        return np.where(np.isfinite(ans) & (place <= self.top), 1.0 / place, 0.0)

    def value(self, rr: np.ndarray, folds=None) -> float:
        """The lists' MRR as the board would weigh it: each world its share, inside a world each molecule its role's weight."""
        sel = self.counts if folds is None else self.counts & np.isin(self.fold, list(folds))
        total = 0.0
        for w in self.worlds:
            m = sel & (self.world == w)
            if m.any():
                total += bench.QUOTA[w] * float((self.rw[m] * rr[m]).sum() / self.rw[m].sum())
        return total

    def sums(self, rr: np.ndarray) -> dict:
        """{world: {role: sum of 1/place over its lists}}: what the judge's MRR times its molecules must be."""
        out = {}
        for w in self.worlds:
            m = self.counts & (self.world == w)
            out[w] = {r: float(rr[m & (self.role == r)].sum()) for r in sorted(set(self.role[m]))}
        return out


def judged(judge, rows: pd.DataFrame) -> dict:
    """The bench's report of a list, as rank.Judge gives it: the same keys, the same dropping of the answers a lane may
    not know, one line per structure, bench.score. (bench.merge also writes which lanes proposed every line, one group
    at a time; the score does not read that, and on the real table it is most of a call's minutes.)"""
    rows = rows.copy()
    rows["metric_key"] = judge.cache.get(rows["smiles"], judge.procs)
    rows, _ = bench.enforce(rows, judge.panel)
    rows = rows[rows["metric_key"].notna()].sort_values(["mol", "world", "final"], ascending=[True, True, False], kind="stable")
    lists = rows.drop_duplicates(["mol", "world", "metric_key"]).copy()
    lists["rank"] = lists.groupby(["mol", "world"], sort=False).cumcount() + 1
    r = bench.score(lists, judge.panel, judge.worlds, eligible=judge.eligible)
    r["board"] = {role: round(sum(bench.QUOTA[w] * r["worlds"][w][role]["mrr"] for w in judge.worlds if role in r["worlds"][w]), 4)
                  for role in ("gold", "silver", "bronze", "every")}
    return r


def temperature(s, y, starts, sizes, weight=None) -> tuple[float, float]:
    """(T, the loss at T): rank.temperature's answer on its own grid, found with a third of its looks (every sixth
    value first, then the ones around the best; the loss has one valley along T)."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(10.0), 93))
    seen: dict = {}

    def at(j: int) -> float:
        if j not in seen:
            seen[j] = rank.nll(s / grid[j], y, starts, sizes, weight)
        return seen[j]

    coarse = list(range(0, len(grid), 6))
    best = min(coarse, key=at)
    best = min(range(max(best - 5, 0), min(best + 6, len(grid))), key=at)
    return float(grid[best]), float(seen[best])


def measure(sets, board: Board, kind: str, s: np.ndarray, folds) -> tuple[float, float, float]:
    """(loss, MRR, temperature) of a set's scores on the folds named: the temperature is fitted on them."""
    tr = sets.use & np.isin(sets.fold, list(folds))
    if not tr.any():
        return float("nan"), float("nan"), 1.0
    temp, loss = temperature(np.asarray(s, np.float64)[sets.rows(tr)], *sets.targets(tr))
    return loss, board.value(board.rr({kind: board.logp_of(kind, s, temp)}, folds), folds), temp


# ---- who proposes the trials ------------------------------------------------------------------------------------------
class Sampler:
    """Trials for one search: Optuna's TPE with two objectives when Optuna is there, plain random draws when it is not.
    The first trial asked is always today's settings."""

    def __init__(self, seed: int = 0, how: str = "auto", startup: int = STARTUP):
        self.rng = np.random.default_rng(seed)
        self.first, self.study, self.name = True, None, "random draws"
        if how in ("auto", "optuna"):
            try:
                import optuna

                optuna.logging.set_verbosity(optuna.logging.WARNING)
                import warnings

                warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
                self.optuna = optuna
                self.study = optuna.create_study(directions=["minimize", "maximize"],
                                                 sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup, multivariate=True))
                self.study.enqueue_trial(today())
                d = optuna.distributions
                self.space = {name: (d.IntDistribution(int(lo), int(hi), log=True) if how_ == "logint" else d.FloatDistribution(lo, hi, log=how_ == "log"))
                              for name, (lo, hi, how_) in SPACE.items()}
                self.name = f"optuna {optuna.__version__} (TPE, two objectives)"
            except ImportError:
                if how == "optuna":
                    raise

    def _draw(self) -> dict:
        out = {}
        for name, (lo, hi, how) in SPACE.items():
            if how == "float":
                out[name] = float(self.rng.uniform(lo, hi))
            else:
                v = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
                out[name] = int(min(max(round(v), lo), hi)) if how == "logint" else v
        return out

    def ask(self, n: int) -> list:
        """n trials: (handle, settings)."""
        out = []
        for _ in range(n):
            if self.study is not None:
                t = self.study.ask(self.space)
                out.append((t, dict(t.params)))
            else:
                out.append((None, today() if self.first else self._draw()))
            self.first = False
        return out

    def tell(self, handle, loss: float | None = None, mrr: float | None = None) -> None:
        """What a trial gave; nothing: it was stopped early, or it failed."""
        if self.study is None:
            return
        if loss is None or not np.isfinite(loss) or mrr is None or not np.isfinite(mrr):
            self.study.tell(handle, state=self.optuna.trial.TrialState.PRUNED)
        else:
            self.study.tell(handle, [float(loss), float(mrr)])


# ---- the fits, in the processes of a set's pool -----------------------------------------------------------------------
def _fit_inner(task: tuple) -> tuple:
    """(trial, settings, outer fold or None, fold g): trees on the set's other folds, stopped on g -> g's scores."""
    i, params, outer, g = task
    sets, x = _W["sets"], _W["x"]
    try:
        test = sets.fold == g
        valid = sets.use & test
        train = sets.use & ~test & (sets.fold != (-9 if outer is None else outer))
        if not valid.any() or not train.any():
            return i, g, None, 0, None
        model, n = rank.fit(*sets.part(x, train), _W["features"], _W["cap"], sets.part(x, valid), _W["threads"], params)
        return i, g, model.predict(x[sets.rows(test)], num_iteration=n).astype(np.float32), n, None
    except Exception as err:  # noqa: BLE001  (settings the trees refuse are a trial lost, not a search lost)
        return i, g, None, 0, f"{type(err).__name__}: {err}"[:300]


def _fit_outer(task: tuple) -> tuple:
    """(name, seed, settings, outer fold, rounds): trees on every fold but the outer one -> the outer fold's scores."""
    name, seed, params, outer, rounds = task
    sets, x = _W["sets"], _W["x"]
    test = sets.fold == outer
    model, _ = rank.fit(*sets.part(x, sets.use & ~test), _W["features"], rounds, None, _W["threads"], {**params, "seed": seed})
    return name, seed, model.predict(x[sets.rows(test)]).astype(np.float32)


def _map(pool, fn, tasks: list):
    return pool.imap_unordered(fn, tasks) if pool is not None else map(fn, tasks)


# ---- one search -------------------------------------------------------------------------------------------------------
def search(kind: str, sets, board: Board, pool, outer, folds: list, sampler: Sampler, trials: int = TRIALS, seconds: float = 0.0,
           batch: int = 4) -> dict:
    """The search of one set on the folds other than `outer` (None: on every fold). Returns the trials and the two
    chosen: {"trials": [...], "today": trial, "loss": trial, "mrr": trial, ...}; a trial: settings, loss, mrr, rounds."""
    inner = [g for g in folds if g != outer]
    first, second = inner[: max(1, len(inner) // 2)], inner[max(1, len(inner) // 2):]
    done, stopped, failed, begun = [], 0, [], time.time()
    while len(done) + stopped + len(failed) < trials and (not done or time.time() - begun < seconds):
        asked = sampler.ask(min(batch, trials - len(done) - stopped - len(failed)))
        base = len(done) + stopped + len(failed)
        live = {base + j: {"id": base + j, "params": p, "rounds": {}, "handle": h} for j, (h, p) in enumerate(asked)}
        score = {i: np.zeros(len(sets.t), np.float32) for i in live}

        def stage(which: list, ids: list) -> None:
            for i, g, pred, n, err in _map(pool, _fit_inner, [(i, live[i]["params"], outer, g) for i in ids for g in which]):
                if err:
                    live[i]["error"] = err
                elif pred is not None:
                    score[i][sets.rows(sets.fold == g)] = pred
                    live[i]["rounds"][int(g)] = int(n)

        stage(first, list(live))
        for i, t in live.items():
            if "error" not in t:
                t["loss_half"], t["mrr_half"], _ = measure(sets, board, kind, score[i], first)
        ready = [t for t in done if np.isfinite(t["loss_half"]) and np.isfinite(t["mrr_half"])]
        if len(ready) >= PRUNE_AFTER and second:                   # worse than half of the finished ones on both numbers: stopped here
            lo, hi = np.median([t["loss_half"] for t in ready]), np.median([t["mrr_half"] for t in ready])
            for t in live.values():
                if "error" not in t and t["id"] != 0 and t["loss_half"] > lo and t["mrr_half"] < hi:
                    t["stopped"] = True
        if second:
            stage(second, [i for i, t in live.items() if "error" not in t and not t.get("stopped")])
        for i, t in live.items():
            handle = t.pop("handle")
            if "error" in t:
                failed.append({"params": t["params"], "error": t["error"]})
                sampler.tell(handle)
            elif t.get("stopped"):
                stopped += 1
                sampler.tell(handle)
            else:
                t["loss"], t["mrr"], t["temperature"] = measure(sets, board, kind, score[i], inner)
                if np.isfinite(t["loss"]) and np.isfinite(t["mrr"]):
                    done.append(t)
                    sampler.tell(handle, t["loss"], t["mrr"])
                else:
                    failed.append({"params": t["params"], "error": "no fold of the search holds a set to train or to read"})
                    sampler.tell(handle)
        del score
    if not done:
        raise RuntimeError(f"the search of {kind} (outer fold {outer}) finished no trial: " + (failed[0]["error"] if failed else "nothing to train on"))
    for t in done:
        t["rounds_fit"] = int(np.median(list(t["rounds"].values()))) if t["rounds"] else 100
    base = next((t for t in done if t["id"] == 0), None)
    if base is None:
        raise RuntimeError(f"today's settings failed in the search of {kind} (outer fold {outer}): " + (failed[0]["error"] if failed else "?"))
    by_loss = min(done, key=lambda t: (t["loss"], -t["mrr"]))
    by_mrr = max(done, key=lambda t: (t["mrr"], -t["loss"]))
    return {"kind": kind, "outer": outer, "trials": done, "stopped": stopped, "failed": failed, "today": base, "loss": by_loss, "mrr": by_mrr,
            "seconds": round(time.time() - begun, 1), "sampler": sampler.name}


def outer_scores(pool, study: dict, outer, seeds: int = SEEDS) -> dict:
    """The settings a search chose, refit on its folds with every seed -> {choice: (seeds, rows of the outer fold)}."""
    cfgs = {name: study[name] for name in ("today", "loss", "mrr")}
    fits = {}                                                      # two choices that are the same trial are fit once
    for name, t in cfgs.items():
        fits.setdefault(t["id"], name)
    tasks = [(name, seed, cfgs[name]["params"], outer, cfgs[name]["rounds_fit"]) for name in fits.values() for seed in range(seeds)]
    got: dict = {}
    for name, seed, pred in _map(pool, _fit_outer, tasks):
        got.setdefault(name, {})[seed] = pred
    return {name: np.stack([got[fits[t["id"]]][s] for s in range(seeds)]) for name, t in cfgs.items()}


def _plain(study: dict) -> dict:
    """A search as it is written to its file."""
    slim = lambda t: {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in t.items() if k != "handle"}  # noqa: E731
    return {**{k: v for k, v in study.items() if k not in ("trials", "today", "loss", "mrr")}, "trials": [slim(t) for t in study["trials"]],
            "today": slim(study["today"]), "loss": slim(study["loss"]), "mrr": slim(study["mrr"])}


# ---- the whole measurement --------------------------------------------------------------------------------------------
def run(rank_dir, folds, lanes, out, procs: int = 1, minutes: float = 480.0, trials: int = TRIALS, threads: int = 0, seeds: int = SEEDS,
        kinds=KINDS, sampler: str = "auto", seed: int = 0, margin: float = MARGIN, cap: int = CAP) -> dict:
    start = time.time()
    rank_dir, out = Path(rank_dir), Path(out)
    (out / "studies").mkdir(parents=True, exist_ok=True)
    rj = json.loads((rank_dir / "rank.json").read_text())
    t = pd.read_parquet(rank_dir / "table.parquet")
    oof = pd.read_parquet(rank_dir / "oof.parquet")
    kg = rj["kaggle"]
    listed = [k for k in KINDS if k in kg and k in kg["priors"] and (t["set"] == k).any()]       # the sets of today's list
    sets = {k: rank.Sets(t, k) for k in listed}
    judge = rank.Judge(folds, lanes, t, procs)
    feats = {k: list(rj["features"][k]) for k in listed}
    x = {k: sets[k].t[feats[k]].to_numpy(np.float32) for k in listed}
    del t
    parts = {}
    for k in listed:                                                # today's scores, in the table's order
        o = oof[oof["set"] == k].reset_index(drop=True)
        if len(o) != len(sets[k].t) or not (o["key14"].to_numpy() == sets[k].t["key14"].to_numpy()).all() \
                or not (o["mol"].to_numpy() == sets[k].t["mol"].to_numpy()).all():
            raise RuntimeError(f"oof.parquet and table.parquet of {rank_dir} do not hold the same rows for the set {k}: Phase 1 again")
        by = kg[k].get("by", "ranker")
        parts[k] = (sets[k], o["score" if by == "ranker" else "encoder"].to_numpy(np.float64), float(kg[k].get("temperature") or 1.0))
    del oof
    priors = {k: float(kg["priors"][k]) for k in listed}
    panel_mols = judge.panel.frame["mol"].to_numpy()
    board = Board(parts, priors, {w: set(panel_mols[np.asarray(m, bool)]) for w, m in judge.eligible.items()})
    folds_ = sorted({int(f) for s in sets.values() for f in s.fold[s.fold >= 0]})
    kinds = [k for k in kinds if k in listed and sets[k].use.any()]
    threads = threads or (4 if procs >= 8 else 1)
    workers = max(1, procs // threads)
    rows = {k: int(sets[k].sizes[sets[k].use].sum()) for k in kinds}
    share = {k: rows[k] / max(sum(rows.values()), 1) for k in kinds}
    probe = Sampler(seed, sampler)
    print(f"ZTUNE search of {', '.join(kinds)} on {rank_dir.name}: " + ", ".join(f"{k} trains on {int(sets[k].use.sum()):,} sets ({rows[k]:,} rows)" for k in kinds)
          + f"; folds {folds_}; a search for every outer fold and one on all of them, {trials} trials at most each, {minutes:g} minutes of search in all; "
          f"{workers} fits at a time on {threads} threads; trials by {probe.name}", flush=True)
    if probe.study is None and sampler == "auto":
        print("ZTUNE warning: Optuna is not in this environment: the trials are drawn at random (the nested measurement is the same)", flush=True)
    res = {"params": {"rank": str(rank_dir), "minutes": minutes, "trials": trials, "seeds": seeds, "threads": threads, "workers": workers, "cap": cap,
                      "margin": margin, "sampler": probe.name, "space": {k: list(v) for k, v in SPACE.items()}, "today": today(), "folds": folds_},
           "sets": {}, "final": {}}

    # ---- today's list, by the bench's judge and by the fast board
    def gate(swap: dict | None = None) -> pd.DataFrame:
        return rank.gated([(sets[k], *(swap[k] if swap and k in swap else parts[k][1:])) for k in listed], priors)

    said = judged(judge, gate())
    res["today"] = said
    was = (f"lane 4 by {'its ranker' if kg['D'].get('by') == 'ranker' else 'the encoder'}" if "D" in listed
           else "ranker K and P" if kg["P"].get("by") == "ranker" else "ranker K, encoder P")
    phase1 = (rj.get("variants", {}).get(was) or {}).get("board", {}).get("gold")
    rr0 = board.rr()
    fast0 = {f: board.value(rr0, [f]) for f in folds_}
    print(rank.line("today's list", said).replace("ZRANK", "ZTUNE", 1) + f" | Phase 1 said gold {phase1}", flush=True)
    sums = board.sums(rr0)
    gap = max((abs(sums[w].get("gold", 0.0) - said["worlds"][w]["gold"]["mrr"] * said["worlds"][w]["gold"]["n"]) / max(said["worlds"][w]["gold"]["n"], 1)
               for w in board.worlds if "gold" in said["worlds"].get(w, {})), default=0.0)
    print(f"ZTUNE the fast board the trials are read on against the judge, today's list, gold: the worlds' MRR differ by {gap:.4f} at most "
          "(must be about 0)", flush=True)
    res["fast_board_gap"] = round(float(gap), 5)

    # ---- the searches, set by set
    import multiprocessing as mp

    scores: dict = {}
    for k in kinds:
        s = sets[k]
        _W.clear()
        _W.update(sets=s, x=x[k], features=feats[k], threads=threads, cap=cap)
        pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
        budget = minutes * 60.0 * share[k] / (len(folds_) + 1)
        choice = {name: np.zeros((seeds, len(s.t)), np.float32) for name in ("today", "loss", "mrr")}
        info = {"studies": {}, "budget_seconds_a_search": round(budget, 1)}
        try:
            for outer in [*folds_, None]:
                tag = f"{k}_{'all' if outer is None else outer}"
                fj, fz = out / "studies" / f"{tag}.json", out / "studies" / f"{tag}.npz"
                study, got = None, None
                if fj.exists() and (outer is None or fz.exists()):          # a search an earlier job finished
                    study = json.loads(fj.read_text())
                    if study.get("rows") != len(s.t) or study.get("cap") != cap:
                        study = None
                    elif outer is not None:
                        z = np.load(fz)
                        got = {name: z[name] for name in ("today", "loss", "mrr")}
                        if any(v.shape != (seeds, int(s.rows(s.fold == outer).sum())) for v in got.values()):
                            study, got = None, None
                    if study is not None:
                        _log(f"{tag}: read from {fj} (an earlier job finished it)", start)
                if study is None:
                    made = search(k, s, board, pool, outer, folds_, Sampler(seed + 1000 * KINDS.index(k) + (0 if outer is None else outer + 1), sampler),
                                  trials, budget, max(2, workers))
                    if outer is not None:
                        got = outer_scores(pool, made, outer, seeds)
                        np.savez(fz, **got)
                    study = {**_plain(made), "rows": len(s.t), "cap": cap}
                    fj.write_text(json.dumps(study, indent=1) + "\n")
                if outer is None:
                    res["final"][k] = {name: {"params": study[name]["params"], "inner_loss": study[name]["loss"], "inner_mrr": study[name]["mrr"]}
                                       for name in ("today", "loss", "mrr")}
                else:
                    for name in choice:
                        choice[name][:, s.rows(s.fold == outer)] = got[name]
                info["studies"]["all" if outer is None else str(outer)] = {
                    "trials": len(study["trials"]), "stopped": study["stopped"], "failed": len(study["failed"]), "seconds": study["seconds"],
                    **{name: {"params": study[name]["params"], "loss": study[name]["loss"], "mrr": study[name]["mrr"], "rounds": study[name]["rounds_fit"]}
                       for name in ("today", "loss", "mrr")}}
                b, lo, hi = study["today"], study["loss"], study["mrr"]
                print(f"ZTUNE {k} {'all folds' if outer is None else f'outer fold {outer}'}: {len(study['trials'])} trials finished, {study['stopped']} stopped "
                      f"early, {len(study['failed'])} failed, {study['seconds']:.0f} s | on the folds of the search, today's: loss {b['loss']:.4f} MRR "
                      f"{b['mrr']:.4f} | best by the loss: {lo['loss']:.4f} (MRR {lo['mrr']:.4f}; {brief(lo['params'])}; {lo['rounds_fit']} rounds) | best by "
                      f"the MRR: {hi['mrr']:.4f} (loss {hi['loss']:.4f}; {brief(hi['params'])}; {hi['rounds_fit']} rounds)", flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        scores[k] = {"today, the search's rounds": choice["today"][0], "today, 5 seeds": choice["today"].mean(0),
                     "tuned on the loss": choice["loss"][0], "tuned on the loss, 5 seeds": choice["loss"].mean(0),
                     "tuned on the MRR": choice["mrr"][0], "tuned on the MRR, 5 seeds": choice["mrr"].mean(0)}
        res["sets"][k] = info
        _log(f"{k}: searched", start)
    _W.clear()

    # ---- every variant in today's list: the bench's judge, and the outer folds one by one
    def tempered(k: str, s: np.ndarray) -> tuple[float, float]:
        tr = sets[k].use & (sets[k].fold >= 0)
        r = sets[k].rows(tr)
        return temperature(s[r], *sets[k].targets(tr))

    def weigh(name: str, swap: dict) -> dict:
        r = judged(judge, gate(swap))
        rr = board.rr({k: board.logp_of(k, *v) for k, v in swap.items()})
        fast = {f: board.value(rr, [f]) for f in folds_}
        better = int(sum(fast[f] > fast0[f] + 1e-9 for f in folds_))
        gain = round(r["board"]["gold"] - said["board"]["gold"], 4)
        print(rank.line(name, r).replace("ZRANK", "ZTUNE", 1) + f" | gold against today's {gain:+.4f}; better in {better} outer folds of {len(folds_)}", flush=True)
        return {"board": r["board"], "worlds": {w: {role: d[role]["mrr"] for role in d} for w, d in r["worlds"].items()}, "gain_gold": gain,
                "folds_better": better, "folds": {str(f): round(fast[f] - fast0[f], 4) for f in folds_}}

    need = max(len(folds_) - 1, 1)
    res["chosen"] = {}
    print(f"ZTUNE MRR@25 out of fold by role and world, then on the board if the worlds' shares are right: one set's scores replaced, the others "
          f"as today. A variant is worth a pack when gold gains {margin:g} and {need} outer folds of {len(folds_)} are better", flush=True)
    swaps: dict = {}
    for k in kinds:
        t0, l0 = tempered(k, parts[k][1])
        info = res["sets"][k]
        info["today"] = {"loss": round(l0, 4), "temperature": round(t0, 3)}
        info["variants"] = {}
        for name in VARIANTS:
            s = scores[k][name].astype(np.float64)
            temp, loss = tempered(k, s)
            swaps[(k, name)] = (s, temp)
            info["variants"][name] = {"loss": round(loss, 4), "temperature": round(temp, 3), **weigh(f"{k} {name}", {k: (s, temp)})}
        good = {n: v for n, v in info["variants"].items() if v["gain_gold"] >= margin and v["folds_better"] >= need}
        best = max(good, key=lambda n: good[n]["gain_gold"]) if good else None
        res["chosen"][k] = best
        print(f"ZTUNE {k} loss out of fold: today's {l0:.4f} | " + " | ".join(f"{n} {v['loss']:.4f}" for n, v in info["variants"].items()), flush=True)
        print(f"ZTUNE verdict {k}: " + (f"`{best}` is worth a pack: gold {good[best]['gain_gold']:+.4f}, better in {good[best]['folds_better']} outer folds of "
                                        f"{len(folds_)}" if best else f"today's settings stay (no variant gains {margin:g} on gold and {need} outer folds of {len(folds_)})"),
              flush=True)
    res["all"] = {}
    if len(kinds) > 1:
        for name in VARIANTS:
            res["all"][name] = weigh(f"all sets {name}", {k: swaps[(k, name)] for k in kinds})
        picked = {k: swaps[(k, v)] for k, v in res["chosen"].items() if v}
        if len(picked) > 1:
            res["all"]["the verdicts together"] = weigh("the verdicts together", picked)
    for k in kinds:
        f = res["final"].get(k)
        if f:
            print(f"ZTUNE final {k}, the search on all the folds (what a pack would be built with; its own numbers are flattered): by the loss "
                  f"{brief(f['loss']['params'])} | by the MRR {brief(f['mrr']['params'])} | today {brief(today())}", flush=True)
    res["seconds"] = round(time.time() - start, 1)
    (out / "tune.json").write_text(json.dumps(res, indent=1) + "\n")
    print("ZTUNE json", json.dumps({"today_gold": said["board"]["gold"], "chosen": res["chosen"],
                                    "gain_gold": {k: {n: v["gain_gold"] for n, v in res["sets"][k]["variants"].items()} for k in kinds},
                                    "seconds": res["seconds"]}), flush=True)
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="Phase 1 of the run: table.parquet, oof.parquet, rank.json")
    ap.add_argument("--folds", required=True); ap.add_argument("--lanes", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=480.0, help="the time all the searches may take together (the refits and the judge come on top)")
    ap.add_argument("--trials", type=int, default=TRIALS, help="trials a search may run at most")
    ap.add_argument("--threads", type=int, default=0, help="threads of a fit (default 4; procs / threads fits run at a time)")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--sets", default=",".join(KINDS))
    ap.add_argument("--sampler", default="auto", choices=("auto", "optuna", "random"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--cap", type=int, default=CAP, help="rounds a trial may take")
    a = ap.parse_args(argv)
    run(a.rank, a.folds, a.lanes, a.out, a.procs, a.minutes, a.trials, a.threads, a.seeds, tuple(x for x in a.sets.split(",") if x.strip()),
        a.sampler, a.seed, a.margin, a.cap)


if __name__ == "__main__":
    cli()
