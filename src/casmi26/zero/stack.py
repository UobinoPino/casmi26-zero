"""The second stage: one small re-ranker of a finished list's first places (casmi26.zero.after, the step stack).

The rankers order a set, the gate says how much each set counts, and the list is the two multiplied. casmi26.zero.errs
measured where that goes wrong: the answer is in the list, a candidate of another set stands before it, and no single
column mends it. A small model that reads every candidate of the first places next to the others does: its place, its
chance and its gap to the first, the set it comes from, the formula it shares, and the columns the rankers read, each
also against the other candidates of the list. It was worth the most where it may change the first place, and it costs
where the first was right: so the first candidate keeps its place unless another beats its score by BONUS, and (when
the fit says so) a list the library recognises is not touched.

Fit      on the bench's lists as casmi26.zero.errs makes them (the sets by their rankers out of fold, merged by the
         pack's chain fitted out of fold or by the constants, with the shipped evidence), out of fold by molecule: the
         measure. Every bonus of BONUSES, on every list and on the lists the library does not recognise; gains and costs
         apart, and what they come to as September paid them (a gain GAIN of the bench's, a cost COST). The setting
         with the most of that is the one written; then one model on every list, for Kaggle.
Reads    nothing a file does not have: the list's own `final`, `set` and `smiles`, and COLS of the table. No
         documentation (gold's molecules are famous ones: the bench flatters it), no public simulator.
Kernel   rerank(lists, folder): the lists of casmi26.zero.infer in their order, through the model of `folder`
         (stack.txt, stack.json). A stack is of one Phase 1 (casmi26.zero.gate.mark): another pack's is refused.

    python -m casmi26.zero.stack --rank RANK --folds SPLIT --lanes BENCH --out OUT [--docs docs.parquet]
                                 [--gate columns|rankers:STRENGTH] [--procs N]
Writes OUT/stack.txt (the model), OUT/stack.json (its columns, the setting, the measure). Every line of the log to
read starts with ZSTACK.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEPTH = 25                    # the places it orders again (the list for Kaggle is that long)
KINDS = ("K", "P", "D")
COLS = ("lib_best", "lib_mean", "lib_same", "x", "s", "s_min", "s_max", "frag_pars", "frag_one", "emb", "fp", "logit", "a_best", "d_votes", "d_pscore",
        "d_gain")           # the table's columns it reads of a candidate, as they are and against the list's others
BONUSES = (0.0, 0.5, 1.0, 2.0, 4.0)   # what the first candidate's score is raised by, in the model's own units
STRONG = 0.825                # a list with a library match this good is one the library recognises
GAIN, COST = 0.34, 1.95       # September on the board (casmi26.zero.rank.DISCOUNT, COST): what a bench gain paid, what a cost charged
NEEDED = 0.01                 # a column with this share of the model's gain must be in the file's lists
PARAMS = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 40, "feature_fraction": 0.8, "lambda_l2": 1.0,
          "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True, "lambdarank_truncation_level": DEPTH}
ROUNDS = 300                  # fixed: nothing is chosen on the folds it is measured on
READ = ("gold", "silver")


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def names() -> list[str]:
    """The model's columns, in their order: the same for the bench's lists and for a file's."""
    out = ["place", "gap", "share", "first_share", "lead", "same_set", "same_formula", "of_formula", "inset"]
    out += [f"is_{k}" for k in KINDS] + [f"first_{k}" for k in KINDS]
    return out + [c for c in COLS] + [f"{c}_z" for c in COLS]


def spans(g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(where each list starts, its length, for every row the row its list starts at) of rows sorted by list."""
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, np.int64)
    size = np.diff(np.r_[start, len(g)])
    return start, size, np.repeat(start, size)


def features(f: pd.DataFrame) -> np.ndarray:
    """f: the first places of every list, sorted by list (`li`) and place, with `final` (the logarithm of the candidate's
    chance), `set`, `formula` and whichever of COLS the table has. One row of names() per candidate."""
    g = f["li"].to_numpy()
    start, size, first = spans(g)
    fin = f["final"].to_numpy(np.float64)
    fin = np.where(np.isfinite(fin), fin, -700.0)
    e = np.exp(np.clip(fin - fin[first], -700.0, 50.0))
    total = np.repeat(np.add.reduceat(e, start), size) if len(g) else e
    second = np.where(size > 1, fin[np.minimum(start + 1, max(len(g) - 1, 0))], np.nan) if len(g) else np.zeros(0)
    kind, formula = f["set"].to_numpy(dtype=object), f["formula"].to_numpy(dtype=object)
    read = pd.notna(formula)                                  # a structure whose formula could not be read shares none
    formula = np.where(read, formula, "").astype(object)
    x = {"place": (np.arange(len(g)) - first + 1).astype(np.float64), "gap": fin - fin[first], "share": e / total, "first_share": 1.0 / total,
         "lead": np.repeat(fin[start] - second, size), "same_set": (kind == kind[first]).astype(np.float64),
         "same_formula": (read & read[first] & (formula == formula[first])).astype(np.float64),
         "of_formula": np.where(read, pd.Series(formula).groupby([g, formula], sort=False).transform("size").to_numpy(np.float64), np.nan),
         "inset": (pd.Series(kind).groupby([g, kind.astype(str)], sort=False).cumcount() + 1).to_numpy(np.float64)}   # its place among the list's candidates of its set
    for k in KINDS:
        x[f"is_{k}"] = (kind == k).astype(np.float64)
        x[f"first_{k}"] = (kind[first] == k).astype(np.float64)
    for c in COLS:
        v = f[c].to_numpy(np.float64) if c in f.columns else np.full(len(g), np.nan)
        ok = np.isfinite(v)
        n = np.maximum(np.add.reduceat(ok.astype(np.float64), start), 1.0) if len(g) else np.ones(0)
        mean = np.add.reduceat(np.where(ok, v, 0.0), start) / n if len(g) else np.zeros(0)
        sd = np.sqrt(np.maximum(np.add.reduceat(np.where(ok, v, 0.0) ** 2, start) / n - mean ** 2, 0.0)) if len(g) else np.zeros(0)
        x[c] = v
        x[f"{c}_z"] = np.where(ok, (v - np.repeat(mean, size)) / np.repeat(np.where(sd < 1e-8, 1.0, sd), size), np.nan)
    return np.column_stack([x[n] for n in names()]).astype(np.float32)


def ordered(pred: np.ndarray, g: np.ndarray, bonus: float = 0.0, touch: np.ndarray | None = None) -> np.ndarray:
    """Every row's new place in its list (0-based) by the model's scores: the first candidate's raised by bonus; touch
    (one per row): False keeps a list as it is. Ties keep their order. Rows sorted by list and place."""
    start, size, first = spans(g)
    place = np.arange(len(g)) - first
    key = np.where(place == 0, pred + bonus, pred).astype(np.float64)
    key = np.where(np.isfinite(key), key, -np.inf)
    if touch is not None:
        key = np.where(touch, key, -place.astype(np.float64))
    order = np.lexsort((place, -key, g))
    new = np.empty(len(g), np.int64)
    new[order] = np.arange(len(g)) - first
    return new


# ---- the kernel's step ------------------------------------------------------------------------------------------------
def load(folder) -> tuple:
    """(the model, stack.json) of a folder; FileNotFoundError when it holds none."""
    import lightgbm as lgb

    folder = Path(folder)
    if not (folder / "stack.json").exists() or not (folder / "stack.txt").exists():
        raise FileNotFoundError(f"no stack in {folder} (stack.json and stack.txt: bash cluster/zero_stack.sh --submit writes them)")
    info = json.loads((folder / "stack.json").read_text())
    if info.get("features") != names():
        raise ValueError(f"the stack of {folder} reads other columns than this code makes: it is of another version")
    return lgb.Booster(model_file=str(folder / "stack.txt")), info


def frame_of(lists: dict, procs: int = 1) -> pd.DataFrame:
    """The first DEPTH places of every list as one frame, sorted by list and place, with the formula of every candidate."""
    from casmi26.zero import isosim

    parts = []
    for i in sorted(lists):
        g = lists[i].head(DEPTH)
        if not len(g):
            continue
        f = pd.DataFrame({"li": i, "final": g["final"].to_numpy(np.float64) if "final" in g else np.nan,
                          "set": g["set"].to_numpy(dtype=object) if "set" in g else "K", "smiles": g["smiles"].to_numpy(dtype=object)})
        for c in COLS:
            f[c] = g[c].to_numpy(np.float64) if c in g else np.nan
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["li", "final", "set", "smiles", "formula", *COLS])
    f = pd.concat(parts, ignore_index=True)
    f["formula"] = isosim.formulas(f["smiles"].to_numpy(dtype=object), procs)
    return f


def rerank(lists: dict, folder, mark: str | None = None, procs: int = 1) -> tuple[dict, dict]:
    """The lists ({molecule: frame in its order}) with their first DEPTH places ordered again by the stack of `folder`.
    mark: casmi26.zero.gate.mark of the pack's Phase 1; a stack of another Phase 1 is refused (ValueError)."""
    model, info = load(folder)
    if mark is not None and info.get("phase1") and info["phase1"] != mark and not info.get("any_phase1"):
        raise ValueError(f"the stack of {folder} is of another Phase 1 than the pack's ({info['phase1']}, the pack's is {mark}): "
                         "bash cluster/zero_stack.sh --submit on the pack's own run")
    began = time.time()
    f = frame_of(lists, procs)
    if not len(f):
        return dict(lists), {"lists": int(len(lists)), "scored": 0, "changed": 0, "firsts_changed": 0, "strong": 0, "bonus": info["bonus"],
                             "skip_strong": bool(info["skip_strong"]), "seconds": 0.0}
    gain = dict(info.get("gain") or {})
    missing = [c for c in COLS if not np.isfinite(f[c].to_numpy(np.float64)).any() and max(gain.get(c, 0.0), gain.get(f"{c}_z", 0.0)) >= NEEDED]
    if missing:
        raise ValueError(f"the stack reads {missing} and the file's lists do not have them: the pack's table is not the one it was fitted on")
    g = f["li"].to_numpy()
    start, size, first = spans(g)
    pred = model.predict(features(f))
    lib = f["lib_best"].to_numpy(np.float64)
    top = np.maximum.reduceat(np.where(np.isfinite(lib), lib, -np.inf), start)
    strong = top >= float(info.get("strong", STRONG))
    touch = (size >= 2) & ~(strong & bool(info["skip_strong"]))
    new = ordered(pred, g, float(info["bonus"]), np.repeat(touch, size))
    out, changed, firsts = {}, 0, 0
    at = dict(zip(g[start].tolist(), zip(start.tolist(), size.tolist())))
    for i, frame in lists.items():
        if i not in at:
            out[i] = frame
            continue
        s, n = at[i]
        order = np.empty(n, np.int64)
        order[new[s:s + n]] = np.arange(n)
        if (order != np.arange(n)).any():
            changed += 1
            firsts += int(order[0] != 0)
            out[i] = pd.concat([frame.iloc[order], frame.iloc[n:]]) if len(frame) > n else frame.iloc[order]
        else:
            out[i] = frame
    return out, {"lists": int(len(lists)), "scored": int(touch.sum()), "strong": int(strong.sum()), "changed": int(changed), "firsts_changed": int(firsts),
                 "bonus": float(info["bonus"]), "skip_strong": bool(info["skip_strong"]), "depth": DEPTH, "seconds": round(time.time() - began, 1)}


# ---- the fit, on the bench ----------------------------------------------------------------------------------------------
def bench_lists(rank_dir, folds, lanes, docs=None, procs: int = 1, chain=None, start: float | None = None) -> tuple:
    """The bench's lists as casmi26.zero.errs makes them: (f: the first DEPTH places of every list the bench scores,
    sorted by list and place, with `hit`; L: one row per list; the board; the answer's place now, 0-based and -1 when
    the first DEPTH do not hold it; rank.json; what the gate is)."""
    from casmi26.zero import errs, rank

    start = time.time() if start is None else start
    a, _, kinds, _, with_docs, report, told = errs.candidates(rank_dir, docs, procs, None, start, chain, folds, lanes)
    judge = rank.Judge(folds, lanes, a, procs)
    L, a, _ = errs.lists_of(a, judge, kinds, procs)
    wide = a.sort_values(["lid", "final"], ascending=[True, False], kind="stable")
    wide = wide[wide.groupby("lid", sort=False).cumcount() < rank.SHORT].reset_index(drop=True)
    m = judge.lists(wide)
    at = judge.panel.index()
    m["hit"] = np.fromiter((k in judge.panel.answers[at[x]] for x, k in zip(m["mol"], m["metric_key"])), bool, len(m))
    where = pd.Series(np.arange(len(L)), index=pd.MultiIndex.from_arrays([L["mol"].to_numpy(dtype=object), L["world"].to_numpy(dtype=object)]))
    f = m[m["rank"] <= DEPTH]
    li = where.reindex(pd.MultiIndex.from_arrays([f["mol"].to_numpy(dtype=object), f["world"].to_numpy(dtype=object)])).to_numpy(np.float64)
    f = f[np.isfinite(li)].copy()
    f["li"] = li[np.isfinite(li)].astype(np.int64)
    f = f.sort_values(["li", "rank"], kind="stable").reset_index(drop=True)
    now = np.full(len(L), -1, np.int64)
    hit = f["hit"].to_numpy(bool)
    now[f["li"].to_numpy()[hit]] = f["rank"].to_numpy(np.int64)[hit] - 1
    told["docs"] = bool(with_docs)
    return f, L, errs.Board(L, judge.worlds), now, report, told


def fit(rank_dir, folds, lanes, out, docs=None, procs: int = 1, chain=None, rounds: int = ROUNDS, any_phase1: bool = False) -> dict:
    import lightgbm as lgb

    from casmi26.zero import bench, errs, gate, rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f, L, board, now, report, told = bench_lists(rank_dir, folds, lanes, docs, procs, chain, start)
    g = f["li"].to_numpy()
    starts, size, first = spans(g)
    X, y = features(f), f["hit"].to_numpy(np.int32)
    cols = names()
    lists = g[starts]
    fold = L["fold"].to_numpy(np.int64)[lists]
    world, role = L["world"].to_numpy(dtype=object)[lists], L["role"].to_numpy(dtype=object)[lists]
    w = np.array([rank.ROLE_WEIGHT.get(q, 1.0) for q in role], np.float64)
    for wd in set(world):                                     # a world weighs its share of the board, as the gate's queries do
        sel = world == wd
        w[sel] *= bench.QUOTA.get(wd, 0.0) / w[sel].sum()
    w = w / w[w > 0].mean() if (w > 0).any() else np.ones(len(w))
    teaches = (w > 0) & (np.add.reduceat(y, starts) > 0)      # a list whose first places do not hold the answer teaches no order
    rows_of = np.repeat(np.arange(len(starts)), size)
    params = {**PARAMS, "num_threads": max(1, procs)}

    def grown(train: np.ndarray):
        tr = train[rows_of]
        data = lgb.Dataset(X[tr], label=y[tr], group=size[train], weight=np.repeat(w[train], size[train]), feature_name=cols, free_raw_data=False)
        return lgb.train(params, data, num_boost_round=rounds)

    held = sorted(int(v) for v in set(fold[fold >= 0]))
    if len(held) < 2:
        raise SystemExit("ZSTACK FAILED: the panel has fewer than two folds: nothing to hold out")
    pred = np.full(len(g), np.nan)
    for v in held:
        test = fold == v
        if (teaches & ~test).any() and test.any():
            pred[test[rows_of]] = grown(teaches & ~test).predict(X[test[rows_of]])
    scored = np.isfinite(pred)
    lib = f["lib_best"].to_numpy(np.float64) if "lib_best" in f.columns else np.full(len(g), np.nan)
    strong = np.maximum.reduceat(np.where(np.isfinite(lib), lib, -np.inf), starts) >= STRONG
    official = errs.rr(now + 1)
    hit = y > 0
    res: dict = {"rank": str(rank_dir), "gate": told, "lists": int(len(L)), "scored_lists": int(np.add.reduceat(scored.astype(np.int64), starts).astype(bool).sum()),
                 "strong_lists": float(strong.mean()), "grid": {}}
    print(f"ZSTACK the lists: {len(L):,} the bench scores, {res['scored_lists']:,} scored out of fold, {strong.mean():.1%} with a library match of {STRONG:g} "
          f"or more; the gate: " + ("the constants" if told["by"] == "constants" else f"the chain by the {told['by']} at strength {told['strength']:g}")
          + ("" if told["docs"] else "; NO docs table (docs 0)"), flush=True)
    print(f"ZSTACK the first {DEPTH} places ordered again, out of fold. bonus: what the first candidate's score is raised by; `weak lists only`: a list "
          f"with a library match of {STRONG:g} or more is not touched. gains and costs apart; `as September paid`: gains x {GAIN:g} + costs x {COST:g}", flush=True)
    best = None
    for skip in (False, True):
        for bonus in BONUSES:
            touch = scored & ~(np.repeat(strong, size) & skip)
            new = ordered(np.where(scored, pred, 0.0), g, bonus, touch)
            place = now.copy()
            place[g[hit]] = new[hit]
            d = errs.rr(place + 1) - official
            cell = {"bonus": bonus, "skip_strong": skip, "made_first": int(((place == 0) & (now != 0)).sum()), "lost_first": int(((place != 0) & (now == 0)).sum())}
            for r in READ:
                up, down = board(np.maximum(d, 0.0), r), board(np.minimum(d, 0.0), r)
                cell[r] = {"change": round(board(d, r), 4), "gains": round(up, 4), "costs": round(down, 4), "paid": round(GAIN * up + COST * down, 4),
                           "worlds": {k: round(v, 4) for k, v in board.worlds(d, r).items()}}
            cell["paid"] = round(sum(cell[r]["paid"] for r in READ), 4)
            res["grid"][f"{'weak' if skip else 'every'} {bonus:g}"] = cell
            print(f"ZSTACK {'weak lists only' if skip else 'every list     '}, bonus {bonus:>3g}: " + " | ".join(
                f"{r} {cell[r]['change']:+.4f} (" + " ".join(f"{k} {v:+.3f}" for k, v in cell[r]["worlds"].items())
                + f"; gains {cell[r]['gains']:+.4f}, costs {cell[r]['costs']:+.4f}; as September paid {cell[r]['paid']:+.4f})" for r in READ)
                + f" | made first {cell['made_first']:,}, taken from the first {cell['lost_first']:,}", flush=True)
            if best is None or cell["paid"] > best["paid"] + 1e-9:
                best = cell
    model = grown(teaches)
    gain = model.feature_importance("gain").astype(np.float64)
    gain = {n: round(float(v / max(gain.sum(), 1e-12)), 4) for n, v in zip(cols, gain) if v > 0}
    model.save_model(str(out / "stack.txt"))
    use = {"features": cols, "depth": DEPTH, "bonus": float(best["bonus"]), "skip_strong": bool(best["skip_strong"]), "strong": STRONG,
           "phase1": gate.mark(report), "any_phase1": bool(any_phase1), "rounds": rounds, "gain": gain, "gate": {k: told[k] for k in ("by", "strength") if k in told},
           "made": time.strftime("%Y-%m-%d %H:%M:%S"), "bench": {"chosen": best, "grid": res["grid"]}, "lists": int(teaches.sum())}
    (out / "stack.json").write_text(json.dumps(use, indent=1) + "\n")
    res.update(chosen=best, gain=gain, seconds=round(time.time() - start, 1))
    print("ZSTACK what it reads (share of the gain): " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(gain.items(), key=lambda nv: -nv[1])[:14]), flush=True)
    print(f"ZSTACK chosen (the most as September paid, gold + silver): {'the weak lists only' if best['skip_strong'] else 'every list'}, bonus "
          f"{best['bonus']:g}: " + ", ".join(f"{r} {best[r]['change']:+.4f} on the bench, {best[r]['paid']:+.4f} as September paid" for r in READ), flush=True)
    print(f"ZSTACK written: {out / 'stack.txt'} and stack.json (one model on {int(teaches.sum()):,} lists, {rounds} rounds; Phase 1 {use['phase1']}) "
          f"in {res['seconds']:.0f} s", flush=True)
    return res


def lines(d: dict) -> str:
    """The kernel's line for the step (casmi26.zero.after.lines)."""
    return (f"ZINFER after stack: the first {d.get('depth', DEPTH)} places of {d['scored']:,} of {d['lists']:,} lists ordered again in {d['seconds']:.0f} s "
            f"(bonus {d['bonus']:g} to the first" + (f"; {d['strong']:,} lists the library recognises not touched" if d["skip_strong"] else "")
            + f"): {d['changed']:,} lists changed, {d['firsts_changed']:,} first places")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=None)
    ap.add_argument("--gate", default=None, help="BY:STRENGTH, the pack's chain (casmi26.zero.gate); left out: the constants of rank.json")
    ap.add_argument("--any-phase1", action="store_true", help="the stack may order the lists of a pack of another Phase 1")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZSTACK FAILED: --gate is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1, not {a.gate}")
        chain = (by, float(strength or 1))
    fit(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, chain, any_phase1=a.any_phase1)


if __name__ == "__main__":
    main()
