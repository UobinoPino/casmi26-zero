"""The rankers of the evidence table and the gate that merges their sets, measured out of fold on the bench.

Rankers  one per set of candidates (casmi26.zero.table: K the known structures, P PubChem without them): boosted trees
         trained with the cross-entropy of the softmax over the candidates of a set, on the sets that hold the answer.
         So exp(score) is proportional to the chance that a candidate is the answer, given that its set holds it; one
         temperature per set, fitted out of fold, makes the softmax honest. Columns that can only speak for a candidate
         are held monotone. K trains on worlds A and B in the board's proportion, P on world C.
Folds    the panel's five folds. For fold f the trees stop on fold f+1 and are refit on the four folds without f for
         that many rounds, so no score of a panel molecule comes from a model that saw it or its relatives. The models
         for Kaggle are refit on all five (median number of rounds): no offline number of them means anything.
Gate     where a candidate comes from is a prior, not a column:
             P(candidate) = P(the answer is in its set) x softmax of its set
         with P(K) = the board's shares of worlds A and B, P(P) = the share of world C times how often the PubChem
         set holds the answer. The list of a query is its candidates by that probability: the order that maximises the
         expected reciprocal rank if the shares are right. The shares are deductions from the board (bench.QUOTA).
Checks   the same harness run on columns replaced by noise must score what a random order scores (`control` against
         `chance`); the encoder's own order goes through the same gate, so a gain is the ranker's, not the gate's.
Columns  the rankers read the table's base columns and every optional group the table holds (casmi26.zero.table.OPTIONAL:
         the fragments' evidence); each group is also left out once (`ranker without NAME`), so its worth is on the page.
         The pieces' evidence is two groups, `frag` (what a candidate explains) and `feas` (the same read against the
         query's other candidates): where the table holds both, one more line leaves out both (`ranker without the pieces`).
Lane 4   when the table holds the set D (the derivatives of known structures, casmi26.zero.lane4), a third ranker
         trains on world D, where the answer is in no database, and the same gate takes the set with
             P(D) = DISCOUNT x (the share of world D x how often the derivatives hold the answer there, and E's alike).
         The variants above stay as they are, K and P alone; the ones with the derivatives come after them, with what
         they change in every world: a derivative can only win where the databases have nothing, and costs a place
         wherever they have the answer. DISCOUNT is September's lesson: the bench's world D is made of molecules
         whose relatives are known, and a generator that reached 68% of them reached none on the board.
Headroom the gate's priors are constants: they do not read whether a set looks as if it held the answer. Two lines say
         what such a reading could add, before anyone builds it: the same rankers through a gate that knows which set
         holds the answer (the most any reading can give, by world), and how well the best score of a set alone
         tells whether the set holds the answer (ZRANK headroom, ZRANK presence). They are no variant: no list of
         theirs can be written.
Settings by default every ranker trains with PARAMS, chosen by hand, and each fold chooses its rounds. --tune reads the
         settings a nested search chose (casmi26.zero.tune: tune.json, the search on all five folds, by the MRR or by
         the loss) for the sets it names: their main rankers then train with those settings and those rounds, and
         --seeds of them with as many seeds, their scores averaged, out of fold and for Kaggle (the seeds' trees are
         merged into one model file whose score is their mean: the kernel reads it as any other). The rankers that
         only measure a group of columns keep PARAMS.

    python -m casmi26.zero.rank --table TABLE --folds SPLIT --lanes BENCH --out OUT [--procs 28]
        [--tune TUNE/tune.json [--tune-pick mrr] [--tune-sets K,P,D] [--seeds 5]]
Writes OUT/rank.json (every variant by world and role, rounds, temperatures, priors, columns by gain), rank_K.txt and
rank_P.txt (the models for Kaggle; rank_D.txt with lane 4), lists_rank.parquet (the lists of the main variant;
lists_rank4.parquet the ones with lane 4), oof.parquet (every candidate's out-of-fold score). The log ends with the
lines to read (ZRANK).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench, table

PARAMS = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 30, "feature_fraction": 0.8, "lambda_l2": 1.0,
          "min_sum_hessian_in_leaf": 1e-3, "max_bin": 255, "verbosity": -1, "metric": "None", "seed": 0, "deterministic": True,
          "force_row_wise": True, "monotone_constraints_method": "intermediate"}
ROUNDS, PATIENCE = 800, 50
ROLE_WEIGHT = {"gold": 3.0, "silver": 1.0, "bronze": 0.5}     # per molecule: the nearer to the test, the more it counts
TRAIN_WORLDS = {"K": ("A", "B"), "P": ("C",), "D": ("D", "E")}
NOWHERE = ("D", "E")                                          # the worlds whose answer no database holds: lane 4's
DISCOUNT, COST = 0.34, 1.95                                   # September on the board: a gain there was 0.34 of the bench's, a cost 1.95
SHORT = 50                                                    # candidates per list whose metric key is computed
CONTROL_DRAWS = 3
FOLDS = 5


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the listwise loss ------------------------------------------------------------------------------
def softmax(s: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The softmax of the scores inside every set (sets contiguous)."""
    if not len(s):
        return np.zeros(0)
    s = np.asarray(s, np.float64)
    e = np.exp(s - np.repeat(np.maximum.reduceat(s, starts), sizes))
    return e / np.repeat(np.add.reduceat(e, starts), sizes)


def nll(s, y, starts, sizes, weight=None) -> float:
    """Mean of -log P(the answer) over the sets that hold it (several right candidates: their probabilities add)."""
    if not len(s):
        return float("nan")
    hit = np.add.reduceat(softmax(s, starts, sizes) * y, starts)
    has = np.add.reduceat(y.astype(np.float64), starts) > 0
    w = np.ones(len(starts)) if weight is None else np.asarray(weight, np.float64)
    return float((-np.log(np.maximum(hit[has], 1e-12)) * w[has]).sum() / max(w[has].sum(), 1e-12))


def temperature(s, y, starts, sizes, weight=None) -> float:
    """The T that makes softmax(s / T) most likely on the sets that hold the answer."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(10.0), 93))
    return float(grid[int(np.argmin([nll(s / t, y, starts, sizes, weight) for t in grid]))])


def fit(x, y, starts, sizes, weight, features, rounds: int, valid=None, procs: int = 1, params=None):
    """Trees on whole sets with the listwise loss. valid = (x, y, starts, sizes, weight): stop on its loss."""
    import lightgbm as lgb

    target = y / np.repeat(np.maximum(np.add.reduceat(y.astype(np.float64), starts), 1), sizes)
    wr = np.repeat(np.asarray(weight, np.float64), sizes)

    def loss(pred, _):
        p = softmax(pred, starts, sizes)
        return wr * (p - target), wr * np.maximum(p * (1 - p), 1e-6)

    p = {**PARAMS, **(params or {}), "objective": loss, "num_threads": procs, "monotone_constraints": table.monotone(features)}
    train = lgb.Dataset(x, label=y, feature_name=list(features), free_raw_data=False)
    if valid is None:
        return lgb.train(p, train, num_boost_round=rounds), rounds
    vx, vy, vs, vn, vw = valid

    def held(pred, _):
        return "nll", nll(pred, vy, vs, vn, vw), False

    booster = lgb.train(p, train, num_boost_round=rounds, valid_sets=[lgb.Dataset(vx, label=vy, reference=train)], feval=held,
                        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return booster, int(booster.best_iteration or rounds)


def merged(models: list):
    """One booster whose score is the mean of the models' scores: their trees side by side, every leaf divided by their
    number. The models must read the same columns."""
    import re

    import lightgbm as lgb

    if len(models) == 1:
        return models[0]
    n, head, blocks, tail = len(models), None, [], ""
    for m in models:
        text = m.model_to_string()
        first, end = text.find("\nTree=0\n"), text.find("\nend of trees")
        if first < 0 or end < 0:
            raise ValueError("a model without trees cannot be merged")
        top = "\n".join(line for line in text[:first].split("\n") if not line.startswith("tree_sizes="))
        if head is None:
            head, tail = top, "\nend of trees\n\n" + text[text.index("\nparameters:") + 1:]
        elif [x for x in top.split("\n") if x.startswith("feature_names=")] != [x for x in head.split("\n") if x.startswith("feature_names=")]:
            raise ValueError("the models do not read the same columns")
        for block in re.split(r"(?m)^Tree=\d+\n", text[first + 1:end])[1:]:
            blocks.append(re.sub(r"(?m)^leaf_value=(.*)$",
                                 lambda g: "leaf_value=" + " ".join("%.17g" % (float(v) / n) for v in g.group(1).split()), block))
    return lgb.Booster(model_str=head + "\n\n" + "".join(f"Tree={i}\n{b}" for i, b in enumerate(blocks)) + tail)


def tuned_from(path, pick: str = "mrr", kinds=("K", "P", "D")) -> dict:
    """{set: {"params", "rounds", "inner_mrr", "inner_loss"}} of a tune.json (casmi26.zero.tune): the search on all five
    folds, its trial best by the MRR (pick mrr) or by the loss (pick loss), for the sets named that it searched."""
    if pick not in ("mrr", "loss"):
        raise ValueError(f"--tune-pick is mrr or loss, not {pick!r}")
    res = json.loads(Path(path).read_text())
    out = {}
    for k in kinds:
        final = (res.get("final") or {}).get(k, {}).get(pick)
        study = ((res.get("sets") or {}).get(k, {}).get("studies") or {}).get("all", {}).get(pick)
        if not final or not study:
            raise ValueError(f"{path} holds no search of the set {k} on all the folds: name the sets it searched (--tune-sets)")
        params = {name: (int(round(v)) if name in ("num_leaves", "min_data_in_leaf") else float(v)) for name, v in final["params"].items()}
        unknown = sorted(set(params) - set(PARAMS))
        if unknown:
            raise ValueError(f"{path}: the set {k}'s settings name {unknown}, which the rankers do not have")
        out[k] = {"params": params, "rounds": int(study["rounds"]), "inner_mrr": final.get("inner_mrr"), "inner_loss": final.get("inner_loss")}
    return out


# ---- one set of the table -----------------------------------------------------------------------------
class Sets:
    """The rows of one kind of set (K or P), in the table's order, with what training needs."""

    def __init__(self, t: pd.DataFrame, kind: str):
        self.kind = kind
        self.t = t[t["set"] == kind].reset_index(drop=True)
        self.y = self.t["y"].to_numpy(np.float64)
        self.starts, self.sizes = table.groups(self.t["gid"].to_numpy())
        first = self.t.iloc[self.starts] if len(self.starts) else self.t.iloc[:0]
        self.world = first["world"].to_numpy(dtype=object)
        self.fold = first["fold"].to_numpy(np.int64)
        self.role = first["role"].to_numpy(dtype=object)
        self.has = (np.add.reduceat(self.y, self.starts) > 0) if len(self.starts) else np.zeros(0, bool)
        self.use = self.has & np.isin(self.world, TRAIN_WORLDS[kind])     # the sets a ranker of this kind trains on
        w = np.array([ROLE_WEIGHT.get(r, 1.0) for r in self.role])
        for world in TRAIN_WORLDS[kind]:                                  # each world weighs its share of the board
            sel = self.use & (self.world == world)
            if sel.any():
                w[sel] *= bench.QUOTA[world] / w[sel].sum()
        self.weight = np.where(self.use, w / max(w[self.use].mean(), 1e-12) if self.use.any() else w, 0.0)

    def rows(self, sets: np.ndarray) -> np.ndarray:
        """Row mask of the sets flagged."""
        return np.repeat(sets, self.sizes)

    def targets(self, sets: np.ndarray):
        """(y, starts, sizes, weight) of the sets flagged, as the loss takes them."""
        sizes = self.sizes[sets]
        return self.y[self.rows(sets)], np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64), sizes, self.weight[sets]

    def part(self, x: np.ndarray, sets: np.ndarray):
        """(x, y, starts, sizes, weight) of the sets flagged, as `fit` takes them."""
        return (x[self.rows(sets)], *self.targets(sets))

    def cross_fit(self, features, x=None, rounds: int = 0, procs: int = 1, params=None, seeds: int = 1, x_fold=None) -> tuple[np.ndarray, list]:
        """Every row's score from a model that did not see its fold; the rounds each fold chose. params: settings over
        PARAMS; seeds: that many models with seeds 0, 1, ..., their scores averaged (with rounds fixed). x_fold: {fold:
        the columns that fold's models train and score on} (a column stacked out of fold two levels down)."""
        x0 = self.t[list(features)].to_numpy(np.float32) if x is None else x
        out, chosen = np.zeros(len(self.t)), []
        for f in sorted(set(self.fold[self.fold >= 0])):
            x = x_fold[f] if x_fold is not None else x0
            test = self.fold == f
            if not test.any() or not (self.use & ~test).any():
                continue
            n = rounds
            if not n:
                inner = self.use & (self.fold == (f + 1) % FOLDS)
                rest = self.use & ~test & ~inner
                n = fit(*self.part(x, rest), features, ROUNDS, self.part(x, inner), procs)[1] if inner.any() and rest.any() else 100
            chosen.append(n)
            rows = self.rows(test)
            for seed in range(max(1, seeds)):
                model, _ = fit(*self.part(x, self.use & ~test), features, n, procs=procs, params={**(params or {}), "seed": seed})
                out[rows] += model.predict(x[rows]) / max(1, seeds)
        return out, chosen

    def final(self, features, rounds: int, procs: int = 1, params=None, seeds: int = 1):
        x = self.t[list(features)].to_numpy(np.float32)
        return merged([fit(*self.part(x, self.use), features, rounds, procs=procs, params={**(params or {}), "seed": seed})[0]
                       for seed in range(max(1, seeds))])


# ---- from scores to lists and to the bench ------------------------------------------------------------
def gate_priors(sets_p: Sets, eligible_c: set) -> dict:
    """P(the answer is in the set): K takes worlds A and B, P world C times how often it holds the answer there."""
    c = sets_p.world == "C"
    lives = np.fromiter((m in eligible_c for m in sets_p.t["mol"].to_numpy()[sets_p.starts]), bool, len(sets_p.starts)) if len(sets_p.starts) else c
    held = float(sets_p.has[c & lives].sum() / max(len(eligible_c), 1)) if len(eligible_c) else 0.0
    return {"K": bench.QUOTA["A"] + bench.QUOTA["B"], "P": bench.QUOTA["C"] * held, "pubchem_set_holds_the_answer": round(held, 4)}


def derived_prior(sets_d: Sets, molecules: int) -> dict:
    """P(the answer is in the set D): for each world without a database answer, its share of the board times how often
    the derivatives hold the answer there (over the `molecules` lane 4 ran on), times DISCOUNT."""
    held = {}
    for w in NOWHERE:
        sel = sets_d.world == w
        if sel.any():
            held[w] = float(sets_d.has[sel].sum() / max(molecules, 1))
    measured = float(sum(bench.QUOTA[w] * v for w, v in held.items()))
    return {"D": DISCOUNT * measured, "D_measured": measured, "derivatives_hold_the_answer": {w: round(v, 4) for w, v in held.items()}}


def change(new: dict, old: dict, role: str = "every") -> dict:
    """What a variant changes against another, by world and on the board: as the bench measures it, and as September
    says the board pays it (a gain DISCOUNT of the bench's, a cost COST times)."""
    by = {w: round(new["worlds"][w][role]["mrr"] - old["worlds"][w][role]["mrr"], 4) for w in new["worlds"]
          if role in new["worlds"][w] and role in old["worlds"].get(w, {})}
    raw = sum(bench.QUOTA[w] * v for w, v in by.items())
    cal = sum(bench.QUOTA[w] * v * (DISCOUNT if v > 0 else COST) for w, v in by.items())
    return {"worlds": by, "board": round(raw, 4), "board_calibrated": round(cal, 4)}


def shortlist(parts: list) -> pd.DataFrame:
    """parts: (Sets, the value a candidate is listed by; NaN leaves it out) -> the first SHORT candidates of every list."""
    frames = []
    for sets, final in parts:
        f = sets.t[["mol", "world", "lane", "key14", "smiles"]].copy()
        f["final"] = np.asarray(final, np.float64)
        frames.append(f[np.isfinite(f["final"])])
    if not frames:
        return pd.DataFrame(columns=["mol", "world", "lane", "key14", "smiles", "final"])
    rows = pd.concat(frames, ignore_index=True).sort_values(["mol", "world", "final"], ascending=[True, True, False], kind="stable")
    return rows[rows.groupby(["mol", "world"], sort=False).cumcount() < SHORT].reset_index(drop=True)


def gated(parts: list, priors: dict) -> pd.DataFrame:
    """parts: (Sets, scores, temperature) per kind -> the candidates by log P(candidate) = log prior of the set + log
    softmax inside it. A prior is one number for a kind of set or, for a gate that reads the sets, one per set (in the
    sets' order; a set with none is left out)."""
    out = []
    for sets, score, temp in parts:
        prior = priors.get(sets.kind, 0)
        if not len(sets.t):
            continue
        if np.ndim(prior):
            p = softmax(np.asarray(score, np.float64) / temp, sets.starts, sets.sizes)
            with np.errstate(divide="ignore"):
                out.append((sets, np.log(np.repeat(np.asarray(prior, np.float64), sets.sizes)) + np.log(np.maximum(p, 1e-300))))
        elif prior > 0:
            p = softmax(np.asarray(score, np.float64) / temp, sets.starts, sets.sizes)
            out.append((sets, np.log(priors[sets.kind]) + np.log(np.maximum(p, 1e-300))))
    return shortlist(out)


def tells(sets: Sets, score, yes, no) -> float | None:
    """How well the best score of a set alone tells whether the set holds the answer: the chance that a set of the
    worlds `yes` that holds it has a higher best score than a set of the worlds `no` that does not (0.5: it tells
    nothing; None: the table has no such sets)."""
    if not len(sets.starts):
        return None
    top = np.maximum.reduceat(np.asarray(score, np.float64), sets.starts)
    a, b = top[sets.has & np.isin(sets.world, yes)], top[~sets.has & np.isin(sets.world, no)]
    if not len(a) or not len(b):
        return None
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return round(float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))), 4)


def stacked(parts: list) -> pd.DataFrame:
    """parts: (Sets, scores) in order -> every candidate of the first set before any of the second: no gate."""
    return shortlist([(sets, np.asarray(score, np.float64) - 1e6 * j) for j, (sets, score) in enumerate(parts)])


class Judge:
    """Lists -> the bench's report, with the metric keys cached between variants."""

    def __init__(self, folds, lanes, t: pd.DataFrame, procs: int = 1):
        self.panel = bench.load_panel(folds)
        self.cache = bench.KeyCache(Path(lanes) / "keycache.parquet")
        self.procs = procs
        self.worlds = [w for w in bench.WORLDS if w in set(t["world"])]
        reach = pd.read_csv(Path(lanes) / "reach.csv", usecols=["mol", "in_pubchem"])
        in_pc = set(reach.loc[reach["in_pubchem"].astype(bool), "mol"])
        in_a = set(t.loc[t["world"] == "A", "mol"])
        mols = self.panel.frame["mol"]
        self.in_pubchem = in_pc & set(mols)
        self.eligible = {"A": mols.isin(in_a).to_numpy(), "C": mols.isin(in_pc).to_numpy()}
        self.leaks: dict = {}

    def lists(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        rows["metric_key"] = self.cache.get(rows["smiles"], self.procs)
        rows, _ = bench.enforce(rows, self.panel)
        return bench.merge(rows, "final")

    def __call__(self, rows: pd.DataFrame, name: str | None = None) -> dict:
        lists = self.lists(rows)
        r = bench.score(lists, self.panel, self.worlds, eligible=self.eligible)
        r["board"] = {role: round(sum(bench.QUOTA[w] * r["worlds"][w][role]["mrr"] for w in self.worlds if role in r["worlds"][w]), 4)
                      for role in ("gold", "silver", "bronze", "every")}
        if name:
            self.leaks[name] = bench.leaks(lists, self.panel)
        return r


def mean_report(reports: list) -> dict:
    """The mean of several reports of the same harness (draws of a random order)."""
    out = {"worlds": {}, "board": {}}
    for w, d in reports[0]["worlds"].items():
        out["worlds"][w] = {role: {"n": v["n"], "mrr": round(float(np.mean([r["worlds"][w][role]["mrr"] for r in reports])), 4)}
                            for role, v in d.items()}
    out["board"] = {role: round(float(np.mean([r["board"][role] for r in reports])), 4) for role in reports[0]["board"]}
    return out


def line(name: str, r: dict) -> str:
    cells = []
    for role in ("gold", "silver", "bronze"):
        got = [f"{w} {d[role]['mrr']:.3f}" for w, d in r["worlds"].items() if role in d]
        if got:
            cells.append(f"{role} " + " ".join(got) + f" > {r['board'][role]:.3f}")
    return f"ZRANK {name:24} | " + " | ".join(cells)


def run(table_dir, folds, lanes, out, procs: int = 1, rounds: int = 0, seed: int = 0, tuned: dict | None = None, seeds: int = 1) -> dict:
    """tuned: {set: {"params", "rounds"}} (tuned_from) for the sets whose main ranker trains with searched settings and
    `seeds` seeds; the others, and every ranker that measures a group of columns, train with PARAMS."""
    start = time.time()
    tuned = tuned or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(Path(table_dir) / "table.parquet")
    k, p = Sets(t, "K"), Sets(t, "P")
    d = Sets(t, "D") if (t["set"] == "D").any() else None               # the table was built with lane 4
    judge = Judge(folds, lanes, t, procs)
    priors = gate_priors(p, judge.in_pubchem)
    _log(f"table: {len(t):,} rows; K trains on {int(k.use.sum()):,} sets (" + ", ".join(f"{w} {int((k.use & (k.world == w)).sum()):,}"
         for w in TRAIN_WORLDS["K"]) + f"), P on {int(p.use.sum()):,} (C); gate priors K {priors['K']:.3f}, P {priors['P']:.3f} "
         f"(the PubChem set holds the answer of {priors['pubchem_set_holds_the_answer']:.1%} of world C)", start)
    made, prior_d = {}, {}
    if d is not None:
        path = Path(table_dir) / "table.json"
        made = (json.loads(path.read_text()).get("lane4") or {}) if path.exists() else {}
        ran = int(made.get("molecules") or 0) or int(pd.unique(d.t["mol"]).size)
        prior_d = derived_prior(d, ran)
        _log(f"lane 4: D trains on {int(d.use.sum()):,} sets (" + ", ".join(f"{w} {int((d.use & (d.world == w)).sum()):,}" for w in NOWHERE)
             + f"); the derivatives hold the answer of " + ", ".join(f"{v:.1%} of world {w}" for w, v in
                                                                       prior_d["derivatives_hold_the_answer"].items())
             + f" ({ran:,} molecules); gate prior D {prior_d['D']:.4f} ({DISCOUNT} of the {prior_d['D_measured']:.4f} measured)", start)
    rng = np.random.default_rng(seed)
    res = {"variants": {}, "priors": priors, "rounds": {}, "temperature": {}, "nll": {},
           "tuned": {k: {**v, "seeds": seeds} for k, v in tuned.items()}}
    for k_, v in tuned.items():
        _log(f"the {k_} ranker trains with searched settings: {', '.join(f'{n} {x:g}' for n, x in v['params'].items())}; {v['rounds']} rounds; "
             f"{seeds} seed{'s' if seeds > 1 else ''}", start)
    scores: dict = {}

    def measure(name: str, rows: pd.DataFrame) -> dict:
        r = judge(rows, name)
        res["variants"][name] = r
        print(line(name, r), flush=True)
        return r

    def tempered(sets: Sets, s: np.ndarray, name: str) -> float:
        tr = sets.use
        temp = temperature(s[sets.rows(tr)], *sets.targets(tr)) if tr.any() else 1.0
        res["temperature"][name] = round(temp, 3)
        res["nll"][name] = round(nll(s[sets.rows(tr)] / temp, *sets.targets(tr)), 4) if tr.any() else None
        return temp

    print("ZRANK MRR@25 out of fold by role and world, then what the list would score on the board if the worlds' shares are right "
          + ("(D and E count 0)" if d is None else "(E counts 0, D what lane 4 reaches on the bench)"), flush=True)
    # ---- the encoder's own order through the same gate: what the gate alone gives
    base = "logit" if np.isfinite(t["logit"]).any() else "fp"
    enc = {s.kind: np.nan_to_num(s.t[base].to_numpy(np.float64), nan=-50.0) for s in (k, p)}
    t_enc = {s.kind: tempered(s, enc[s.kind], f"encoder_{s.kind}") for s in (k, p)}
    measure("encoder, K then P", stacked([(k, enc["K"]), (p, enc["P"])]))         # no gate: every known structure before PubChem
    measure("encoder + gate", gated([(k, enc["K"], t_enc["K"]), (p, enc["P"], t_enc["P"])], priors))

    # ---- the rankers, out of fold
    def ranker(sets: Sets, features, name: str, x=None):
        mine = tuned.get(name) if name == sets.kind else None          # the set's own ranker, not one that measures columns
        s, chosen = (sets.cross_fit(features, x, mine["rounds"], procs, mine["params"], seeds) if mine else sets.cross_fit(features, x, rounds, procs))
        res["rounds"][name] = chosen
        scores[name] = s
        return s, tempered(sets, s, name)

    feats_k, feats_p = table.features("K", t.columns), table.features("P", t.columns)
    # a group only the set D reads is not measured here: the list of K and P is the same without it
    optional = [name for name, group in table.OPTIONAL.items() if all(c in t.columns for c in group)
                and set(table.ONLY.get(name, ("K", "P"))) & {"K", "P"}]
    s_p, t_p = ranker(p, feats_p, "P")
    _log(f"P ranker: rounds {res['rounds']['P']}, temperature {t_p:.2f}", start)
    no_lib = [f for f in feats_k if f not in table.LIB]
    s_k0, t_k0 = ranker(k, no_lib, "K_no_library")
    measure("ranker, no library", gated([(k, s_k0, t_k0), (p, s_p, t_p)], priors))
    s_k, t_k = ranker(k, feats_k, "K")
    _log(f"K ranker: rounds {res['rounds']['K']}, temperature {t_k:.2f}", start)
    measure("ranker K, encoder P", gated([(k, s_k, t_k), (p, enc["P"], t_enc["P"])], priors))
    measure("ranker K and P", gated([(k, s_k, t_k), (p, s_p, t_p)], priors))
    for name in optional:                                 # what a group of columns is worth: the same rankers without it
        less_k, less_p = table.features("K", t.columns, without=(name,)), table.features("P", t.columns, without=(name,))
        s_k1, t_k1 = (s_k, t_k) if less_k == feats_k else ranker(k, less_k, f"K_no_{name}")      # a set that does not read the group: as it is
        s_p1, t_p1 = (s_p, t_p) if less_p == feats_p else ranker(p, less_p, f"P_no_{name}")
        measure(f"ranker without {name}", gated([(k, s_k1, t_k1), (p, s_p1, t_p1)], priors))
    if {"frag", "feas"} <= set(optional):                 # the pieces' evidence is two groups: what the two are worth together
        less_k, less_p = table.features("K", t.columns, without=("frag", "feas")), table.features("P", t.columns, without=("frag", "feas"))
        s_k1, t_k1 = (s_k, t_k) if less_k == feats_k else ranker(k, less_k, "K_no_pieces")
        s_p1, t_p1 = (s_p, t_p) if less_p == feats_p else ranker(p, less_p, "P_no_pieces")
        measure("ranker without the pieces", gated([(k, s_k1, t_k1), (p, s_p1, t_p1)], priors))
    if {"fpn", "e2"} <= set(optional):                    # the second engine reads FPNet too: what the two are worth together
        less_k, less_p = table.features("K", t.columns, without=("fpn", "e2")), table.features("P", t.columns, without=("fpn", "e2"))
        s_k1, t_k1 = (s_k, t_k) if less_k == feats_k else ranker(k, less_k, "K_no_fpnet")
        s_p1, t_p1 = (s_p, t_p) if less_p == feats_p else ranker(p, less_p, "P_no_fpnet")
        measure("ranker without FPNet", gated([(k, s_k1, t_k1), (p, s_p1, t_p1)], priors))
    if "e2" in feats_k:                                   # the checks of the second engine (casmi26.zero.engine2 --checks)
        j = feats_k.index("e2")
        base_x = k.t[feats_k].to_numpy(np.float32)
        for c in sorted(c for c in t.columns if c.startswith("e2alt_")):
            x = base_x.copy()
            x[:, j] = k.t[c].to_numpy(np.float32)
            s_k1, t_k1 = ranker(k, feats_k, f"K_{c}", x)
            measure(f"ranker, e2 as {c}", gated([(k, s_k1, t_k1), (p, s_p, t_p)], priors))
        if all(f"e2n_{f}" in t.columns for f in range(FOLDS)):
            xs = {}
            for f in range(FOLDS):
                xs[f] = base_x.copy()
                xs[f][:, j] = k.t[f"e2n_{f}"].to_numpy(np.float32)
            s_k1, chosen = k.cross_fit(feats_k, base_x, rounds, procs, x_fold=xs)
            res["rounds"]["K_e2_nested"], scores["K_e2_nested"] = chosen, s_k1
            measure("ranker, e2 nested", gated([(k, s_k1, tempered(k, s_k1, "K_e2_nested")), (p, s_p, t_p)], priors))
    # PubChem's candidates have the encoder's columns only: its ranker is kept when it is the more likely of the two out of fold
    p_by = "ranker" if p.use.any() and (res["nll"]["P"] or np.inf) < (res["nll"]["encoder_P"] or np.inf) else "encoder"
    best_p = (p, s_p, t_p) if p_by == "ranker" else (p, enc["P"], t_enc["P"])
    main = res["variants"]["ranker K and P" if p_by == "ranker" else "ranker K, encoder P"]
    measure("ranker, K only", shortlist([(k, s_k)]))
    measure("library only", shortlist([(k, k.t["lib_best"].to_numpy(np.float64))]))    # the candidates with a reference, by similarity

    # ---- lane 4: the same list with the derivatives as a third set
    best_d, d_by, feats_d, with_d, changes = None, None, [], None, {}
    if d is not None:
        feats_d = table.features("D", t.columns)
        enc["D"] = np.nan_to_num(d.t[base].to_numpy(np.float64), nan=-50.0)
        t_enc["D"] = tempered(d, enc["D"], "encoder_D")
        s_d, t_d = ranker(d, feats_d, "D")
        _log(f"D ranker: rounds {res['rounds']['D']}, temperature {t_d:.2f}", start)
        d_by = "ranker" if d.use.any() and (res["nll"]["D"] or np.inf) < (res["nll"]["encoder_D"] or np.inf) else "encoder"
        best_d = (d, s_d, t_d) if d_by == "ranker" else (d, enc["D"], t_enc["D"])
        both = {**priors, "D": prior_d["D"]}
        got = {"lane 4 by the encoder": measure("lane 4 by the encoder", gated([(k, s_k, t_k), best_p, (d, enc["D"], t_enc["D"])], both)),
               "lane 4 by its ranker": measure("lane 4 by its ranker", gated([(k, s_k, t_k), best_p, (d, s_d, t_d)], both)),
               "lane 4, measured prior": measure("lane 4, measured prior", gated([(k, s_k, t_k), best_p, best_d],
                                                                                         {**priors, "D": prior_d["D_measured"]}))}
        with_d = got[f"lane 4 by {'its ranker' if d_by == 'ranker' else 'the encoder'}"]
        changes = {name: {role: change(r, main, role) for role in ("every", "gold")} for name, r in got.items()}
        for name in ("ana", "pspec"):                         # what the neighbours by spectrum are worth to the derivatives' ranker
            less_d = table.features("D", t.columns, without=(name,))
            if less_d != feats_d:
                s_d1, t_d1 = ranker(d, less_d, f"D_no_{name}")
                measure(f"lane 4 by its ranker, without {name}", gated([(k, s_k, t_k), best_p, (d, s_d1, t_d1)], both))

    # ---- what a gate that read the sets could add: the same rankers, a gate that knows which set holds the answer
    head, presence = {}, {}
    try:                                                      # a look aside: it may not cost the run its rankers
        know = {"K": k.has.astype(np.float64), "P": p.has.astype(np.float64)}
        head["K and P"] = {role: change(judge(gated([(k, s_k, t_k), best_p], know)), main, role) for role in ("every", "gold")}
        no_k = ("C",) if "C" in judge.worlds else NOWHERE
        presence["K"] = {"ranker": tells(k, s_k, TRAIN_WORLDS["K"], no_k), "encoder": tells(k, enc["K"], TRAIN_WORLDS["K"], no_k),
                         "library": tells(k, np.nan_to_num(k.t["lib_best"].to_numpy(np.float64), nan=-1.0), TRAIN_WORLDS["K"], no_k)}
        presence["P"] = {"ranker": tells(p, s_p, TRAIN_WORLDS["P"], TRAIN_WORLDS["K"]), "encoder": tells(p, enc["P"], TRAIN_WORLDS["P"], TRAIN_WORLDS["K"])}
        if d is not None:
            know4 = judge(gated([(k, s_k, t_k), best_p, best_d], {**know, "D": d.has.astype(np.float64)}))
            head["K, P and D"] = {role: change(know4, with_d, role) for role in ("every", "gold")}
            elsewhere = (*TRAIN_WORLDS["K"], *TRAIN_WORLDS["P"])
            presence["D"] = {"ranker": tells(d, s_d, NOWHERE, elsewhere), "encoder": tells(d, enc["D"], NOWHERE, elsewhere)}
        res["headroom"] = {"oracle": head, "presence": presence}
    except Exception as err:  # noqa: BLE001
        head, presence = {}, {}
        res["headroom"] = {"error": f"{type(err).__name__}: {err}"}
        print(f"ZRANK headroom: not measured ({res['headroom']['error'][:200]})", flush=True)

    # ---- the harness on noise, and a random order: three draws of each, their means side by side
    names = [f"noise{j}" for j in range(6)]
    draws = {"control (noise columns)": [], "chance (random order)": []}
    for _ in range(CONTROL_DRAWS):
        c_k, _ = k.cross_fit(names, rng.normal(size=(len(k.t), 6)).astype(np.float32), rounds or 60, procs)
        c_p, _ = p.cross_fit(names, rng.normal(size=(len(p.t), 6)).astype(np.float32), rounds or 60, procs)
        draws["control (noise columns)"].append(judge(gated([(k, c_k, 1.0), (p, c_p, 1.0)], priors), "control"))
        draws["chance (random order)"].append(judge(gated([(k, rng.normal(size=len(k.t)), 1.0), (p, rng.normal(size=len(p.t)), 1.0)], priors)))
    for name, got in draws.items():
        res["variants"][name] = mean_report(got)
        print(line(name, res["variants"][name]), flush=True)
    control, chance = res["variants"]["control (noise columns)"], res["variants"]["chance (random order)"]

    # ---- the models for Kaggle, the files
    final_rounds, gain = {}, {}
    for sets, feats, name in ((k, feats_k, "K"), (p, feats_p, "P"), (d, feats_d, "D")):
        if sets is None or not sets.use.any():
            continue
        final_rounds[name] = int(np.median(res["rounds"][name])) if res["rounds"][name] else 100
        mine = tuned.get(name)
        model = sets.final(feats, mine["rounds"], procs, mine["params"], seeds) if mine else sets.final(feats, final_rounds[name], procs)
        model.save_model(str(out / f"rank_{name}.txt"))
        g = model.feature_importance("gain")
        gain[name] = {f: round(float(v / max(g.sum(), 1e-12)), 4) for f, v in sorted(zip(feats, g), key=lambda fv: -fv[1])}
    lists = judge.lists(gated([(k, s_k, t_k), best_p], priors))
    lists.to_parquet(out / "lists_rank.parquet", index=False)
    oof = [k.t[["mol", "world", "set", "key14", "y", "fold"]].assign(score=s_k, encoder=enc["K"]),
           p.t[["mol", "world", "set", "key14", "y", "fold"]].assign(score=s_p, encoder=enc["P"])]
    if d is not None:
        judge.lists(gated([(k, s_k, t_k), best_p, best_d], {**priors, "D": prior_d["D"]})).to_parquet(out / "lists_rank4.parquet", index=False)
        oof.append(d.t[["mol", "world", "set", "key14", "y", "fold"]].assign(score=s_d, encoder=enc["D"]))
    pd.concat(oof, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    judge.cache.save()
    kaggle = {"K": {"by": "ranker", "temperature": res["temperature"].get("K")},
              "P": {"by": p_by, "temperature": res["temperature"].get("P" if p_by == "ranker" else "encoder_P")},
              "encoder_column": base, "priors": {"K": priors["K"], "P": priors["P"]}}
    features = {"K": feats_k, "P": feats_p}
    if d is not None:                                         # what the list `derived` of casmi26.zero.infer needs
        kaggle["D"] = {"by": d_by if "D" in final_rounds else "encoder",
                       "temperature": res["temperature"].get("D" if d_by == "ranker" and "D" in final_rounds else "encoder_D")}
        kaggle["priors"]["D"] = prior_d["D"]
        kaggle["lane4"] = {name: made.get(name) for name in ("choice", "share", "top", "per_parent", "ppm", "order") if made.get(name) is not None}
        features["D"] = feats_d
        res.update(lane4={"prior": prior_d, "by": d_by, "changes": changes, "run": made, "discount": DISCOUNT, "cost": COST})
    res.update(final_rounds=final_rounds, gain=gain, leaks=judge.leaks, features=features, optional=optional, kaggle=kaggle,
               role_weight=ROLE_WEIGHT, quota=bench.QUOTA, params={k_: v for k_, v in PARAMS.items()}, table=str(table_dir),
               params_by_set={k_: ({**PARAMS, **tuned[k_]["params"]} if k_ in tuned else dict(PARAMS)) for k_ in final_rounds},
               seconds=round(time.time() - start, 1))
    (out / "rank.json").write_text(json.dumps(res, indent=1) + "\n")
    for name in ("K", "P", "D"):
        if name in gain:
            top = list(gain[name].items())[:8]
            print(f"ZRANK {name}: rounds by fold {res['rounds'][name]}, for Kaggle {final_rounds[name]}; temperature "
                  f"{res['temperature'][name]}; loss out of fold {res['nll'][name]} (encoder {res['nll'][f'encoder_{name}']}); columns by gain: "
                  + ", ".join(f"{f} {v:.2f}" for f, v in top), flush=True)
    worst = max((n for v in judge.leaks.values() for n in v.values()), default=0)
    gap = {role: round(control["board"][role] - chance["board"][role], 4) for role in ("gold", "silver", "bronze")}
    print(f"ZRANK control minus chance, on the board's scale (must be about 0): {gap} | leaks (must be 0): {worst} | {res['seconds']:.0f} s",
          flush=True)
    print(f"ZRANK the list for Kaggle: K by its ranker, P by its {p_by}; on the board if the shares are right: "
          + ", ".join(f"{role} {v:.3f}" for role, v in main["board"].items()), flush=True)
    if d is not None:
        held = ", ".join(f"{v:.1%} of world {w}" for w, v in prior_d["derivatives_hold_the_answer"].items())
        wrote = "g_score" in d.t.columns and bool(d.t["g_score"].notna().any())     # lane 5 in the set: the generator's writings
        print(f"ZRANK lane 4: the derivatives{' and the writings of lane 5' if wrote else ''} hold the answer of {held or 'no world'}; prior of the set {prior_d['D']:.4f} ({DISCOUNT} of the "
              f"{prior_d['D_measured']:.4f} measured" + ("" if "E" in prior_d["derivatives_hold_the_answer"] else "; world E is not on this bench")
              + f"); D by its {d_by}", flush=True)
        for name, by_role in changes.items():
            for role, c in by_role.items():
                print(f"ZRANK {name}, against the list without it, {role}: " + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items())
                      + f" > on the board {c['board']:+.4f} as the bench measures it, {c['board_calibrated']:+.4f} as September paid it "
                      f"(gains x {DISCOUNT}, costs x {COST})", flush=True)
        print(f"ZRANK the list with lane 4 for Kaggle (--list derived): D by its {kaggle['D']['by']}; on the board if the shares are right: "
              + ", ".join(f"{role} {v:.3f}" for role, v in with_d["board"].items()), flush=True)
    for name, by_role in head.items():
        print(f"ZRANK headroom, sets {name}: the same rankers through a gate that knew which set holds the answer, against the list for "
              "Kaggle (the most a gate that reads the sets can add): "
              + " | ".join(f"{role}: " + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items()) + f" > on the board {c['board']:+.4f}"
                           for role, c in by_role.items()), flush=True)
    if presence:
        print("ZRANK presence, how well a set's best score alone tells that the set holds the answer (0.5: nothing, 1: always): "
              + " | ".join(f"{kind} " + ", ".join(f"by its {by} {v:.3f}" if by == "ranker" else f"by the {by} {v:.3f}"
                                                    for by, v in d_.items() if v is not None) for kind, d_ in presence.items()), flush=True)
    if tuned:
        print("ZRANK settings searched (casmi26.zero.tune): " + "; ".join(f"{k_} {v['rounds']} rounds, {seeds} seed{'s' if seeds > 1 else ''}, "
              + ", ".join(f"{n} {x:g}" for n, x in v["params"].items()) for k_, v in tuned.items()) + "; the other sets PARAMS", flush=True)
    print("ZRANK json", json.dumps({"board": main["board"], "priors": priors, "leaks": worst, "P_by": p_by,
                                    **({"tuned": {k_: v["rounds"] for k_, v in tuned.items()}, "seeds": seeds} if tuned else {}),
                                    **({"lane4": {"board": with_d["board"], "prior": prior_d["D"], "by": d_by}} if d is not None else {})}),
          flush=True)
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=0, help="a fixed number of rounds (default: each fold chooses on the next one)")
    ap.add_argument("--tune", default=None, help="tune.json of casmi26.zero.tune: the searched settings for the sets of --tune-sets")
    ap.add_argument("--tune-pick", default="mrr", choices=("mrr", "loss"), help="the trial best by the MRR or by the loss")
    ap.add_argument("--tune-sets", default="K,P,D", help="the sets whose main ranker takes the searched settings (a set the table lacks is skipped)")
    ap.add_argument("--seeds", type=int, default=1, help="models with as many seeds for every tuned set, their scores averaged")
    a = ap.parse_args(argv)
    if a.seeds < 1:
        ap.error("--seeds is 1 or more")
    if a.seeds > 1 and not a.tune:
        ap.error("--seeds is for the sets of --tune: the measurement found no gain for several seeds of today's settings")
    tuned = None
    if a.tune:
        sets = [x.strip() for x in a.tune_sets.split(",") if x.strip()]
        bad = [x for x in sets if x not in ("K", "P", "D")]
        if bad or not sets:
            ap.error(f"--tune-sets names sets among K, P and D, not {a.tune_sets!r}")
        has = set(pd.read_parquet(Path(a.table) / "table.parquet", columns=["set"])["set"].unique())
        tuned = tuned_from(a.tune, a.tune_pick, [x for x in sets if x in has])
    run(a.table, a.folds, a.lanes, a.out, a.procs, a.rounds, tuned=tuned, seeds=a.seeds)


if __name__ == "__main__":
    cli()
