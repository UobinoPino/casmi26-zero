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

    python -m casmi26.zero.rank --table TABLE --folds SPLIT --lanes BENCH --out OUT [--procs 28]
Writes OUT/rank.json (every variant by world and role, rounds, temperatures, priors, columns by gain), rank_K.txt and
rank_P.txt (the models for Kaggle), lists_rank.parquet (the lists of the main variant), oof.parquet (every candidate's
out-of-fold score). The log ends with the lines to read (ZRANK).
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
TRAIN_WORLDS = {"K": ("A", "B"), "P": ("C",)}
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

    def cross_fit(self, features, x=None, rounds: int = 0, procs: int = 1) -> tuple[np.ndarray, list]:
        """Every row's score from a model that did not see its fold; the rounds each fold chose."""
        x = self.t[list(features)].to_numpy(np.float32) if x is None else x
        out, chosen = np.zeros(len(self.t)), []
        for f in sorted(set(self.fold[self.fold >= 0])):
            test = self.fold == f
            if not test.any() or not (self.use & ~test).any():
                continue
            n = rounds
            if not n:
                inner = self.use & (self.fold == (f + 1) % FOLDS)
                rest = self.use & ~test & ~inner
                n = fit(*self.part(x, rest), features, ROUNDS, self.part(x, inner), procs)[1] if inner.any() and rest.any() else 100
            chosen.append(n)
            model, _ = fit(*self.part(x, self.use & ~test), features, n, procs=procs)
            out[self.rows(test)] = model.predict(x[self.rows(test)])
        return out, chosen

    def final(self, features, rounds: int, procs: int = 1):
        x = self.t[list(features)].to_numpy(np.float32)
        return fit(*self.part(x, self.use), features, rounds, procs=procs)[0]


# ---- from scores to lists and to the bench ------------------------------------------------------------
def gate_priors(sets_p: Sets, eligible_c: set) -> dict:
    """P(the answer is in the set): K takes worlds A and B, P world C times how often it holds the answer there."""
    c = sets_p.world == "C"
    lives = np.fromiter((m in eligible_c for m in sets_p.t["mol"].to_numpy()[sets_p.starts]), bool, len(sets_p.starts)) if len(sets_p.starts) else c
    held = float(sets_p.has[c & lives].sum() / max(len(eligible_c), 1)) if len(eligible_c) else 0.0
    return {"K": bench.QUOTA["A"] + bench.QUOTA["B"], "P": bench.QUOTA["C"] * held, "pubchem_set_holds_the_answer": round(held, 4)}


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
    softmax inside it."""
    out = []
    for sets, score, temp in parts:
        if len(sets.t) and priors.get(sets.kind, 0) > 0:
            p = softmax(np.asarray(score, np.float64) / temp, sets.starts, sets.sizes)
            out.append((sets, np.log(priors[sets.kind]) + np.log(np.maximum(p, 1e-300))))
    return shortlist(out)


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


def run(table_dir, folds, lanes, out, procs: int = 1, rounds: int = 0, seed: int = 0) -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(Path(table_dir) / "table.parquet")
    k, p = Sets(t, "K"), Sets(t, "P")
    judge = Judge(folds, lanes, t, procs)
    priors = gate_priors(p, judge.in_pubchem)
    _log(f"table: {len(t):,} rows; K trains on {int(k.use.sum()):,} sets (" + ", ".join(f"{w} {int((k.use & (k.world == w)).sum()):,}"
         for w in TRAIN_WORLDS["K"]) + f"), P on {int(p.use.sum()):,} (C); gate priors K {priors['K']:.3f}, P {priors['P']:.3f} "
         f"(the PubChem set holds the answer of {priors['pubchem_set_holds_the_answer']:.1%} of world C)", start)
    rng = np.random.default_rng(seed)
    res = {"variants": {}, "priors": priors, "rounds": {}, "temperature": {}, "nll": {}}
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
          "(D and E count 0)", flush=True)
    # ---- the encoder's own order through the same gate: what the gate alone gives
    base = "logit" if np.isfinite(t["logit"]).any() else "fp"
    enc = {s.kind: np.nan_to_num(s.t[base].to_numpy(np.float64), nan=-50.0) for s in (k, p)}
    t_enc = {s.kind: tempered(s, enc[s.kind], f"encoder_{s.kind}") for s in (k, p)}
    measure("encoder, K then P", stacked([(k, enc["K"]), (p, enc["P"])]))         # no gate: every known structure before PubChem
    measure("encoder + gate", gated([(k, enc["K"], t_enc["K"]), (p, enc["P"], t_enc["P"])], priors))

    # ---- the rankers, out of fold
    def ranker(sets: Sets, features, name: str, x=None):
        s, chosen = sets.cross_fit(features, x, rounds, procs)
        res["rounds"][name] = chosen
        scores[name] = s
        return s, tempered(sets, s, name)

    feats_k, feats_p = table.features("K", t.columns), table.features("P", t.columns)
    optional = [name for name, group in table.OPTIONAL.items() if all(c in t.columns for c in group)]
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
        s_k1, t_k1 = ranker(k, table.features("K", t.columns, without=(name,)), f"K_no_{name}")
        s_p1, t_p1 = ranker(p, table.features("P", t.columns, without=(name,)), f"P_no_{name}")
        measure(f"ranker without {name}", gated([(k, s_k1, t_k1), (p, s_p1, t_p1)], priors))
    # PubChem's candidates have the encoder's columns only: its ranker is kept when it is the more likely of the two out of fold
    p_by = "ranker" if p.use.any() and (res["nll"]["P"] or np.inf) < (res["nll"]["encoder_P"] or np.inf) else "encoder"
    best_p = (p, s_p, t_p) if p_by == "ranker" else (p, enc["P"], t_enc["P"])
    main = res["variants"]["ranker K and P" if p_by == "ranker" else "ranker K, encoder P"]
    measure("ranker, K only", shortlist([(k, s_k)]))
    measure("library only", shortlist([(k, k.t["lib_best"].to_numpy(np.float64))]))    # the candidates with a reference, by similarity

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
    for sets, feats, name in ((k, feats_k, "K"), (p, feats_p, "P")):
        if not sets.use.any():
            continue
        final_rounds[name] = int(np.median(res["rounds"][name])) if res["rounds"][name] else 100
        model = sets.final(feats, final_rounds[name], procs)
        model.save_model(str(out / f"rank_{name}.txt"))
        g = model.feature_importance("gain")
        gain[name] = {f: round(float(v / max(g.sum(), 1e-12)), 4) for f, v in sorted(zip(feats, g), key=lambda fv: -fv[1])}
    lists = judge.lists(gated([(k, s_k, t_k), best_p], priors))
    lists.to_parquet(out / "lists_rank.parquet", index=False)
    oof = pd.concat([k.t[["mol", "world", "set", "key14", "y", "fold"]].assign(score=s_k, encoder=enc["K"]),
                     p.t[["mol", "world", "set", "key14", "y", "fold"]].assign(score=s_p, encoder=enc["P"])], ignore_index=True)
    oof.to_parquet(out / "oof.parquet", index=False)
    judge.cache.save()
    res.update(final_rounds=final_rounds, gain=gain, leaks=judge.leaks, features={"K": feats_k, "P": feats_p}, optional=optional,
               kaggle={"K": {"by": "ranker", "temperature": res["temperature"].get("K")},
                       "P": {"by": p_by, "temperature": res["temperature"].get("P" if p_by == "ranker" else "encoder_P")},
                       "encoder_column": base, "priors": {"K": priors["K"], "P": priors["P"]}},
               role_weight=ROLE_WEIGHT, quota=bench.QUOTA, params={k_: v for k_, v in PARAMS.items()}, table=str(table_dir),
               seconds=round(time.time() - start, 1))
    (out / "rank.json").write_text(json.dumps(res, indent=1) + "\n")
    for name in ("K", "P"):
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
    print("ZRANK json", json.dumps({"board": main["board"], "priors": priors, "leaks": worst, "P_by": p_by}), flush=True)
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=0, help="a fixed number of rounds (default: each fold chooses on the next one)")
    a = ap.parse_args(argv)
    run(a.table, a.folds, a.lanes, a.out, a.procs, a.rounds)


if __name__ == "__main__":
    cli()
