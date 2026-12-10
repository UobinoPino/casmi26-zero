"""The promotion of a candidate of PubChem over a first of the known structures, learned: what takes the place of the
step xdocs (casmi26.zero.after) and of its two thresholds set by hand (a lead in documentation, a documentation of its
own: casmi26.zero.xdlab chose them on the bench's own molecules).

The question is one per list: the first comes from K, a candidate of P stands among the first places; does it go first?
A small model answers it from what the kernel has for the two candidates and nothing else (BASE): how documented each
is, count by count (deposits, articles and, when the table has them, names and patents: casmi26.zero.docs), what each
one's own ranker said of it inside its set, the library's match, how natural each looks, the place and the gap in the
list. The candidate goes first when the model's chance for it is TAU or more.

What keeps the measure honest:
  folds     by molecule, the bench's own: the lists are made by rankers that did not see the molecule, and the model
            that judges a molecule's lists was grown on the other folds' lists.
  blind     nothing is chosen on the molecules it is read on. For every held fold the set of columns and TAU are chosen
            on the other folds, with models that saw neither the held fold nor the fold they score (a fit inside the
            fit), and applied to the held fold. The line `blind` is the whole procedure's worth, the one to believe.
            The hand rule goes through the same: its two thresholds chosen on four folds, read on the fifth, so the
            two are compared as equals. The lines `open` (one setting chosen on every fold at once) are there to show
            how much choosing on the same molecules flatters.
  control   scores drawn at random go through both: blind must give nothing, open shows what luck alone finds.
  columns   only what a file on Kaggle has, and nothing that knows what the bench hid: no membership of a catalogue
            of natural products, no deposit by a spectral library (casmi26.zero.docs says why). The documentation
            itself is not clean of this: the gold are famous molecules, more documented than a test molecule that is
            only in PubChem can be. So the silver (the molecules only Enveda measured, the test's kind) weigh as much
            as the gold and the bronze together in every fit, a setting is taken only if the silver does not lose
            (FLOOR), and the lines `fame` show what a model grown on the famous molecules alone does to the silver.
            More documented never speaks against a promotion (UP: the model is held monotone in the lead and in the
            candidate's own documentation), so a fit cannot carve a hole around a few gold molecules.

The weight of the NP-likeness (--np of the kernel; 1 in the bench's lists, casmi26.zero.isosim.SHIPPED) changes the
lists the promotion is read on: the order inside the sets, the gap, which candidate of P comes first. --np-weights
W1,W2,... measures the lists at every weight (each one's board, with no promotion: the weight alone) and the learned
promotion fitted again on each (blind, as above); then the weight is chosen two ways, each blind (on the other folds,
read on the held one) and open: by the lists alone, and by the lists with their promotion. The model written is the
one of the weight chosen with the promotion on every fold, and promo.json says its weight (np_w): the kernel refuses
another --np.

    python -m casmi26.zero.promo --rank RANK --folds SPLIT --lanes BENCH --out OUT --docs docs.parquet
                                 [--gate columns|rankers:STRENGTH] [--np-weights 0.5,1,1.5,2,3] [--procs N]
Writes OUT/promo.txt (the model on every fold), OUT/promo.json (its columns, TAU, the measure), OUT/promo_lines.txt.
The lines to read start with ZPROMO. Kernel: apply(lists, folder), the lists of casmi26.zero.infer in their order.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import errs, xdlab

OVER = ("K",)                 # the sets whose first candidate may be passed (a derivative or a writing has no documentation)
DEPTH = errs.TOP              # P's candidate is looked for among these first places
CANDS = (1, 3)                # P's candidates of a list a promotion may take, in the list's order: its first (the hand rule's), its first three
COUNTS = ("d_sids", "d_pmids", "d_syns", "d_pats")   # casmi26.zero.docs.more: the documentation count by count
BASE = ("docs", *COUNTS, "set_z", "set_p", "lib_best", "np")   # what is read of each of the two candidates, by the names the kernel's lists have
ON_BENCH = {"set_z": "sc_z", "set_p": "sc_p"}        # ... and the names casmi26.zero.xdlab.marks gives the same on the bench
LIST = ("c_place", "c_k", "n_p", "gap", "lib_top", "same_formula")   # of the pair in its list
UP = ("lead", "c_docs")       # the model's chance never falls as these rise
SETS = ("docs", "counts", "all")
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 25, "feature_fraction": 0.9, "lambda_l2": 5.0,
          "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True, "monotone_constraints_method": "basic"}
ROUNDS = 150                  # fixed: nothing is chosen on the folds it is measured on
TAUS = tuple(round(float(v), 3) for v in np.arange(0.05, 0.96, 0.025))
FLOOR = xdlab.SAFE            # a setting leaves the silver where it was when it loses less than this (on every fold; a share of it on fewer)
FAME = {"every": ("gold", "silver", "bronze"), "famous": ("gold", "bronze"), "silver": ("silver",)}   # the roles a fit is grown on
MARGIN = 0.002                # the learned promotion is worth a submission when its blind gold beats the hand rule's blind gold by this
SEED = 11


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the pairs ----------------------------------------------------------------------------------------------------------
def names(which: str, have=COUNTS) -> list[str]:
    """The model's columns of a set of SETS, in their order. have: the counts the table gave."""
    docs = ["lead", "c_docs", "f_docs"]
    if which == "docs":
        return docs
    counts = docs + [f"{s}_{c}" for c in COUNTS if c in have for s in ("c", "f", "l")]
    if which == "counts":
        return counts
    if which != "all":
        raise ValueError(f"the sets of columns are {', '.join(SETS)}, not {which}")
    return counts + list(LIST) + [f"{s}_{c}" for c in ("set_z", "set_p", "lib_best", "np") for s in ("c", "f")]


def reads(cols) -> list[str]:
    """The columns of BASE the model's columns are made of."""
    out = []
    for n in cols:
        c = "docs" if n == "lead" else n[2:] if n[:2] in ("c_", "f_", "l_") and n[2:] in BASE else None
        if c and c not in out:
            out.append(c)
    return out


def design(P: pd.DataFrame, cols) -> np.ndarray:
    """The pairs (c_X and f_X of every X of BASE, and LIST) as the model's columns: lead and l_X are the candidate's
    minus the first's."""
    x = {}
    for n in cols:
        if n == "lead":
            x[n] = P["c_docs"].to_numpy(np.float64) - P["f_docs"].to_numpy(np.float64)
        elif n.startswith("l_"):
            x[n] = P[f"c_{n[2:]}"].to_numpy(np.float64) - P[f"f_{n[2:]}"].to_numpy(np.float64)
        else:
            x[n] = P[n].to_numpy(np.float64)
    return np.column_stack([x[n] for n in cols]).astype(np.float32) if len(cols) else np.zeros((len(P), 0), np.float32)


def events(L: pd.DataFrame, a: pd.DataFrame, depth: int = DEPTH, cands: int = 1) -> pd.DataFrame:
    """One row per list and candidate of P among its first `depth` places (the first `cands` of them, in the list's
    order; k: 0 the first), for the lists whose first is of another set: what casmi26.zero.xdlab.events gives of P's
    first, for each, with the list's fold and how many candidates of P stand among the first places."""
    n = len(L)
    g = a["lid"].to_numpy(np.int64)
    o, pos, _ = errs.ordered(g, a["final"].to_numpy(np.float64))
    go = g[o]
    kind = a["set"].to_numpy(dtype=object)
    idx = np.flatnonzero((kind[o] == "P") & (pos < depth))
    gi = go[idx]
    new = np.r_[True, gi[1:] != gi[:-1]] if len(idx) else np.zeros(0, bool)
    k = np.arange(len(idx)) - np.maximum.accumulate(np.where(new, np.arange(len(idx)), 0)) if len(idx) else np.zeros(0, np.int64)
    n_p = np.bincount(gi, minlength=n)
    frow = L["first_row"].to_numpy(np.int64)[gi]
    ok = (k < cands) & (frow >= 0) & (kind[np.maximum(frow, 0)] != "P")
    lists, ch, fr, pos_ch, k = gi[ok], o[idx[ok]], frow[ok], pos[idx[ok]], k[ok]
    lib = a["lib_best"].to_numpy(np.float64) if "lib_best" in a.columns else np.full(len(a), np.nan)
    near = pos < depth
    top = np.zeros(n)
    best = pd.Series(lib[o][near]).groupby(go[near]).max()
    top[best.index.to_numpy()] = np.nan_to_num(best.to_numpy(), nan=0.0)
    docs = a["docs"].to_numpy(np.float64)
    place = L["place"].to_numpy(np.int64)[lists]
    won = a["y"].to_numpy(bool)[ch]
    new_place = np.where(won, 1, np.where((place >= 1) & (place <= pos_ch), place + 1, place))
    return pd.DataFrame({
        "lid": lists, "k": k, "role": L["role"].to_numpy(dtype=object)[lists], "world": L["world"].to_numpy(dtype=object)[lists],
        "fold": L["fold"].to_numpy(np.int64)[lists], "first_row": fr, "first_set": kind[fr], "cand_row": ch, "cand_place": pos_ch + 1,
        "n_p": n_p[lists], "lead": docs[ch] - docs[fr], "pop": docs[ch], "z": a["sc_z"].to_numpy(np.float64)[ch],
        "p": a["sc_p"].to_numpy(np.float64)[ch], "lib_first": np.nan_to_num(lib[fr], nan=0.0), "lib_top": top[lists],
        "place": place, "new_place": new_place, "first_right": place == 1, "now_right": won})


def pairs(a: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    """The bench's pairs: every event's candidate and first, as the kernel's lists would give them (pairs_of)."""
    ch, fr = E["cand_row"].to_numpy(np.int64), E["first_row"].to_numpy(np.int64)
    final = a["final"].to_numpy(np.float64)
    formula = a["formula"].to_numpy(dtype=object) if "formula" in a.columns else np.full(len(a), None, object)
    read = pd.notna(formula)
    P = {"c_place": E["cand_place"].to_numpy(np.float64), "c_k": E["k"].to_numpy(np.float64), "n_p": E["n_p"].to_numpy(np.float64),
         "gap": final[fr] - final[ch], "lib_top": E["lib_top"].to_numpy(np.float64),
         "same_formula": (read[ch] & read[fr] & (formula[ch] == formula[fr])).astype(np.float64)}
    for c in BASE:
        src = ON_BENCH.get(c, c)
        v = a[src].to_numpy(np.float64) if src in a.columns else np.full(len(a), np.nan)
        P[f"c_{c}"], P[f"f_{c}"] = v[ch], v[fr]
    return pd.DataFrame(P)


def pairs_of(lists: dict, over=OVER, depth: int = DEPTH, cands: int = 1, procs: int = 1) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The kernel's pairs: (the pairs, the list of each, the candidate's position in its list) for every list whose
    first is of a set of `over` and that has a candidate of P among its first `depth` places."""
    from casmi26.zero import isosim

    rows, li, at_, smiles = [], [], [], []
    for i, g in lists.items():
        if not len(g) or "set" not in g or g["set"].iloc[0] not in over:
            continue
        h = g.iloc[:depth]
        where = np.flatnonzero(h["set"].to_numpy(dtype=object) == "P")
        if not len(where):
            continue
        final = h["final"].to_numpy(np.float64) if "final" in h else np.full(len(h), np.nan)
        lib = h["lib_best"].to_numpy(np.float64) if "lib_best" in h else np.full(len(h), np.nan)
        top = float(np.nanmax(lib)) if np.isfinite(lib).any() else 0.0
        base = {c: (h[c].to_numpy(np.float64) if c in h else np.full(len(h), np.nan)) for c in BASE}
        s = h["smiles"].to_numpy(dtype=object) if "smiles" in h else np.full(len(h), None, object)
        for k, c in enumerate(where[:cands]):
            row = {"c_place": float(c + 1), "c_k": float(k), "n_p": float(len(where)), "gap": float(final[0] - final[c]), "lib_top": top}
            for name, v in base.items():
                row[f"c_{name}"], row[f"f_{name}"] = float(v[c]), float(v[0])
            rows.append(row)
            li.append(i)
            at_.append(int(c))
            smiles.append((s[c], s[0]))
    cols = ["c_place", "c_k", "n_p", "gap", "lib_top", "same_formula", *(f"{s}_{c}" for c in BASE for s in ("c", "f"))]
    if not rows:
        return pd.DataFrame(columns=cols), np.zeros(0, object), np.zeros(0, np.int64)
    P = pd.DataFrame(rows)
    flat = np.array([x for pair in smiles for x in pair], dtype=object)
    known = pd.notna(flat)
    formula = np.full(len(flat), None, object)
    if known.any():
        formula[known] = isosim.formulas(flat[known], procs)
    fc, ff = formula[0::2], formula[1::2]
    P["same_formula"] = (pd.notna(fc) & pd.notna(ff) & (fc == ff)).astype(np.float64)
    return P[cols], np.array(li, dtype=object), np.array(at_, np.int64)


# ---- the model ----------------------------------------------------------------------------------------------------------
def weights(role: np.ndarray, train: np.ndarray) -> np.ndarray:
    """One weight per pair: the silver pairs of `train` weigh together as much as the others (never less than one each)."""
    w = np.ones(len(role))
    s, o = train & (role == "silver"), train & (role != "silver")
    if s.any() and o.any():
        w[s] = max(1.0, o.sum() / s.sum())
    return w


def grow(X: np.ndarray, y: np.ndarray, w: np.ndarray, cols: list, procs: int = 1, rounds: int = ROUNDS):
    """One model on the pairs given; None when they do not hold both answers."""
    import lightgbm as lgb

    if not len(y) or y.all() or not y.any():
        return None
    data = lgb.Dataset(X, label=y.astype(np.int32), weight=w, feature_name=list(cols), free_raw_data=False)
    params = {**PARAMS, "monotone_constraints": [1 if c in UP else 0 for c in cols], "num_threads": max(1, procs)}
    return lgb.train(params, data, num_boost_round=rounds)


def oof(X, y, role, fold, held, cols, teach=None, skip=None, procs: int = 1, rounds: int = ROUNDS) -> np.ndarray:
    """The model's chance for every pair out of fold by molecule (NaN where no model could be grown, and for a pair of
    no fold). skip: a fold no model sees and no pair of which is scored. teach: the pairs a model may be grown on."""
    out = np.full(len(y), np.nan)
    teach = np.ones(len(y), bool) if teach is None else teach
    for v in held:
        if v == skip:
            continue
        test = fold == v
        train = teach & ~test & (fold != skip if skip is not None else True)
        if not test.any():
            continue
        m = grow(X[train], y[train], weights(role, train)[train], cols, procs, rounds)
        if m is not None:
            out[test] = m.predict(X[test])
    return out


def best_of(score: np.ndarray, lid: np.ndarray) -> np.ndarray:
    """One flag per pair: its list's pair with the highest score (the earlier of equals), when that is a number."""
    s = np.where(np.isfinite(score), score, -np.inf)
    order = np.lexsort((np.arange(len(s)), -s, lid))
    first = np.r_[True, lid[order][1:] != lid[order][:-1]] if len(s) else np.zeros(0, bool)
    out = np.zeros(len(s), bool)
    out[order[first]] = True
    return out & np.isfinite(score)


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return None
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---- the choice, and the choice made blind ------------------------------------------------------------------------------
def pick(options: list, floor: float = FLOOR):
    """options: (key, gold, silver). The key with the most gold among those whose silver is `floor` or more; None when
    none gains on the gold (no promotion is a setting too)."""
    ok = [o for o in options if o[2] >= floor - 1e-12]
    if not ok:
        return None
    top = max(ok, key=lambda o: (round(o[1], 9), o[2]))
    return top[0] if top[1] > 1e-9 else None


def blind(lab, fold: np.ndarray, held: list, options, floor: float = FLOOR) -> tuple[np.ndarray, dict]:
    """The promotions of a procedure that chooses its setting without the fold it is read on. options(k): the settings
    for the held fold k, as (key, the pairs it promotes as judged without k, the pairs it promotes with the models that
    did not see k). (The pairs promoted, the key chosen for each fold.)"""
    take, said = np.zeros(len(fold), bool), {}
    for k in held:
        inn, out = (fold != k) & (fold >= 0), fold == k
        share = max(len(held) - 1, 1) / max(len(held), 1)
        opts = options(k)
        key = pick([(key, float(lab.dw["gold"][ti & inn].sum()), float(lab.dw["silver"][ti & inn].sum())) for key, ti, _ in opts], floor * share)
        said[int(k)] = key
        if key is not None:
            take |= next(to for kk, _, to in opts if kk == key) & out
    return take, said


def open_best(lab, options: list, floor: float = FLOOR):
    """The setting chosen on every fold at once: (key, the pairs it promotes) or (None, nothing)."""
    key = pick([(key, float(lab.dw["gold"][t].sum()), float(lab.dw["silver"][t].sum())) for key, t in options], floor)
    return key, (next(t for kk, t in options if kk == key) if key is not None else np.zeros(len(lab.d), bool))


def hand_options(lab, first: np.ndarray) -> list:
    """The hand rule's settings (the lead over T, the candidate's own documentation V or more; over K, P's first)."""
    return [((t, v), lab.take("K", t, v) & first) for t in xdlab.TS for v in xdlab.POPS if not (t is None and v is None)]


def said_hand(key) -> str:
    return "no promotion" if key is None else "lead over " + ("-" if key[0] is None else f"{key[0]:g}") + ", own " + ("-" if key[1] is None else f"{key[1]:g}")


def said_model(key) -> str:
    return "no promotion" if key is None else f"[{key[0]}] chance {key[1]:g} or more"


# ---- the kernel's step --------------------------------------------------------------------------------------------------
def load(folder) -> tuple:
    """(the model, promo.json) of a folder; FileNotFoundError when it holds none."""
    import lightgbm as lgb

    folder = Path(folder)
    if not (folder / "promo.json").exists() or not (folder / "promo.txt").exists():
        raise FileNotFoundError(f"no promotion in {folder} (promo.json and promo.txt: bash cluster/zero_promo.sh --submit writes them)")
    info = json.loads((folder / "promo.json").read_text())
    if info.get("set") not in SETS or info.get("features") != names(info["set"], info.get("counts") or ()):
        raise ValueError(f"the promotion of {folder} reads other columns than this code makes: it is of another version")
    return lgb.Booster(model_file=str(folder / "promo.txt")), info


def same_phase1(info: dict, folder, mark: str | None) -> None:
    """ValueError when the promotion (promo.json) is of another Phase 1 than the one `mark` tells (casmi26.zero.gate.mark;
    None: not asked)."""
    if mark is not None and info.get("phase1") and info["phase1"] != mark and not info.get("any_phase1"):
        raise ValueError(f"the promotion of {folder} is of another Phase 1 than the pack's ({info['phase1']}, the pack's is {mark}): "
                         "bash cluster/zero_promo.sh --submit on the pack's own run")


def apply(lists: dict, folder, mark: str | None = None, procs: int = 1) -> tuple[dict, dict]:
    """The lists ({molecule: frame in its order}) with the candidate of P the promotion of `folder` takes put first, the
    others one place down. mark: casmi26.zero.gate.mark of the pack's Phase 1; a promotion of another is refused."""
    model, info = load(folder)
    same_phase1(info, folder, mark)
    cols, tau = list(info["features"]), float(info["tau"])
    P, li, at = pairs_of(lists, tuple(info.get("over") or OVER), int(info.get("depth", DEPTH)), int(info.get("cands", 1)), procs)
    out = dict(lists)
    told = {"lists": int(len(lists)), "with_p": int(len(set(li.tolist()))), "moved": 0, "deeper": 0, "tau": tau, "set": info["set"],
            "cands": int(info.get("cands", 1)), "over": list(info.get("over") or OVER), "chance_median": None}
    if not len(P):
        return out, told
    lacks = [c for c in reads(cols) if not any(c in g for g in lists.values())]
    if lacks:
        raise ValueError(f"the promotion reads {lacks} and the file's lists do not have them: the documentation comes with --docs (names and patents "
                         "with the table that has them), the ranker's word and the NP-likeness with the step and --np")
    s = model.predict(design(P, cols))
    best = best_of(s, pd.factorize(li)[0])
    chances = []
    for r in np.flatnonzero(best & (s >= tau)):
        g, c = lists[li[r]], int(at[r])
        out[li[r]] = g.iloc[np.r_[c, np.delete(np.arange(len(g)), c)]]
        told["moved"] += 1
        told["deeper"] += int(P["c_k"].to_numpy()[r] > 0)
        chances.append(float(s[r]))
    told["chance_median"] = float(np.median(chances)) if chances else None
    return out, told


def lines(d: dict) -> str:
    """The kernel's line for the step (casmi26.zero.after.lines)."""
    return (f"ZINFER after promo: {d['with_p']:,} of {d['lists']:,} lists have a first of {' or '.join(d['over'])} and a candidate of P among the first "
            f"places; the model (the columns of the set {d['set']}, P's first {d['cands']}) gave {d['moved']:,} of them a chance of {d['tau']:g} or more: "
            f"they went first" + (f" (median chance {d['chance_median']:.2f}; {d['deeper']:,} were not P's first)" if d["moved"] else ""))


# ---- the measure, on the bench ------------------------------------------------------------------------------------------
def shipped_np() -> float:
    """The weight of the NP-likeness in the bench's lists (and in the kernel's, --np 1)."""
    from casmi26.zero import isosim

    return float(isosim.SHIPPED["np"])


def _log_softmax(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """log softmax inside every group (any order), floored as casmi26.zero.errs.candidates floors it."""
    x = np.asarray(x, np.float64)
    top = pd.Series(x).groupby(group, sort=False).transform("max").to_numpy(np.float64)
    e = np.exp(x - top)
    return np.log(np.maximum(e / pd.Series(e).groupby(group, sort=False).transform("sum").to_numpy(np.float64), 1e-300))


def reweigh(a: pd.DataFrame, w: float) -> pd.DataFrame:
    """The rows of casmi26.zero.errs.candidates with the NP-likeness weighed at `w` inside every set in place of the
    shipped weight: final, f_nomass, f_nodocs and e_np as the bench would have made them (the set's chance, the
    ranker, the documentation and the mass are kept)."""
    sid = a["sid"].to_numpy(np.int64)
    sc = a["sc"].to_numpy(np.float64)
    ev = a["e_np"].to_numpy(np.float64) / shipped_np()
    e_docs = a["e_docs"].to_numpy(np.float64)
    e_mass = a["e_mass"].to_numpy(np.float64)
    lp = a["f_ranker"].to_numpy(np.float64) - _log_softmax(sc, sid)        # the set's chance, as the chain gave it
    b = a.copy()
    b["e_np"] = w * ev
    b["f_nomass"] = lp + _log_softmax(sc + w * ev + e_docs, sid)
    b["f_nodocs"] = lp + _log_softmax(sc + w * ev, sid) + e_mass
    b["final"] = b["f_nomass"].to_numpy(np.float64) + e_mass
    return b


def _ready(rank_dir, folds, lanes, docs, procs, start, chain):
    """The rows of Phase 1 with the ranker's word inside the sets and the documentation count by count."""
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid

    a, _, kinds, _, with_docs, report, told = errs.candidates(rank_dir, docs, procs, None, start, chain, folds, lanes)
    if not with_docs or "P" not in kinds or "q_mass" not in a.columns:
        raise SystemExit("ZPROMO FAILED: the promotion compares the documentation of K's and P's candidates: it needs --docs and a set P")
    a = xdlab.marks(a)
    q = a["q_mass"].to_numpy(np.float64)
    table = zdocs.read(docs, np.unique(q[np.isfinite(q)]), evid.DOCS_PPM)
    documented = a["set"].isin(evid.DOCS_KINDS).to_numpy()
    have = []
    for name, v in zdocs.more(table, a["key14"].to_numpy(dtype=object)).items():
        a[name] = np.where(documented, v, np.nan)
        have.append(name)
    return a, kinds, have, report, told


def _learned(L, a, board, held, cands, have, procs, rounds):
    """The learned promotion on one set of lists, out of fold: (the lab, the pairs promoted blind, the key chosen for each
    fold, the scores and best pairs of every set of columns, the columns of each)."""
    E = events(L, a, DEPTH, cands)
    E = E[E["first_set"].isin(OVER)].reset_index(drop=True)
    lab = xdlab.Lab(E, board, len(L))
    P = pairs(a, E)
    y, role, fold, lid = E["now_right"].to_numpy(bool), E["role"].to_numpy(dtype=object), E["fold"].to_numpy(np.int64), E["lid"].to_numpy(np.int64)
    scores, inner, kept = {}, {}, {}
    for name in SETS:
        cols = names(name, have)
        X = design(P, cols)
        scores[name] = oof(X, y, role, fold, held, cols, procs=procs, rounds=rounds)
        inner[name] = {k: oof(X, y, role, fold, held, cols, skip=k, procs=procs, rounds=rounds) for k in held}
        kept[name] = (X, cols)
    top = {name: best_of(scores[name], lid) for name in SETS}
    top_in = {name: {k: best_of(inner[name][k], lid) for k in held} for name in SETS}

    def options(k):
        return [((name, tau), top_in[name][k] & (inner[name][k] >= tau), top[name] & (scores[name] >= tau)) for name in SETS for tau in TAUS]

    take, chose = blind(lab, fold, held, options)
    return lab, take, chose, scores, top, kept


def _write(out, lab, scores, top, kept, cands, have, report, told, any_phase1, rounds, procs, bench: dict, np_w: float, say) -> dict | None:
    """The model of the setting chosen on every fold, grown on every pair, and promo.json; None when no setting gains."""
    from casmi26.zero import gate

    key, take = open_best(lab, [((name, tau), top[name] & (scores[name] >= tau)) for name in SETS for tau in TAUS])
    if key is None:
        return None
    name, tau = key
    X, cols = kept[name]
    E = lab.E
    y, role = E["now_right"].to_numpy(bool), E["role"].to_numpy(dtype=object)
    model = grow(X, y, weights(role, np.ones(len(y), bool)), cols, procs, rounds)
    if model is None:
        return None
    gain = model.feature_importance("gain").astype(np.float64)
    gain = {n: round(float(v / max(gain.sum(), 1e-12)), 4) for n, v in zip(cols, gain) if v > 0}
    model.save_model(str(Path(out) / "promo.txt"))
    use = {"features": cols, "set": name, "counts": have, "tau": float(tau), "cands": int(cands), "over": list(OVER), "depth": DEPTH,
           "phase1": gate.mark(report), "any_phase1": bool(any_phase1), "rounds": rounds, "gain": gain, "np_w": float(np_w),
           "gate": {k: told[k] for k in ("by", "strength") if k in told}, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "bench": {**bench, "open": lab.cell(take, worlds=True)}, "pairs": int(len(y))}
    (Path(out) / "promo.json").write_text(json.dumps(use, indent=1, default=_plain) + "\n")
    say("what it reads (share of the gain): " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(gain.items(), key=lambda nv: -nv[1])[:12]))
    say(xdlab.line(f"written: {said_model(key)}, P's first {cands}, the NP-likeness at {np_w:g}, one model on {len(y):,} pairs (this line is open: "
                   "chosen on every fold)", lab.cell(take, worlds=True)))
    return {"set": name, "tau": float(tau), "gain": gain}


def run(rank_dir, folds, lanes, out, docs, procs: int = 1, chain=None, rounds: int = ROUNDS, any_phase1: bool = False) -> dict:
    from casmi26.zero import rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    said: list[str] = []

    def say(text: str) -> None:
        said.append("ZPROMO " + text)
        print("ZPROMO " + text, flush=True)

    a, kinds, have, report, told = _ready(rank_dir, folds, lanes, docs, procs, start, chain)
    judge = rank.Judge(folds, lanes, a, procs)
    L, a, _ = errs.lists_of(a, judge, kinds, procs)
    board = errs.Board(L, judge.worlds)
    base = {r: board(errs.rr(L["place"].to_numpy()), r) for r in errs.READ}
    held = sorted(int(v) for v in set(L["fold"].to_numpy(np.int64).tolist()) if v >= 0)
    if len(held) < 3:
        raise SystemExit("ZPROMO FAILED: the panel has fewer than three folds: a choice cannot be made blind")
    say("the gate: " + ("the constants of rank.json" if told["by"] == "constants" else f"the chain by the {told['by']} at strength {told['strength']:g}"))
    say(f"{len(L):,} lists in {len(held)} folds, board " + ", ".join(f"{r} {base[r]:.4f}" for r in errs.READ) + "; the documentation count by count: "
        + ", ".join(have) + ("" if {"d_syns", "d_pats"} <= set(have) else " (the table has NO names or patents: bash cluster/zero_docs2.sh --submit builds the one that has)"))
    res: dict = {"rank": str(rank_dir), "gate": told, "lists": int(len(L)), "folds": held, "board": base, "counts": have, "cands": {}}
    rng = np.random.default_rng(SEED)
    kept: dict = {}

    for cands in CANDS:
        E = events(L, a, DEPTH, cands)
        E = E[E["first_set"].isin(OVER)].reset_index(drop=True)
        lab = xdlab.Lab(E, board, len(L))
        P = pairs(a, E)
        y, role, fold, lid = E["now_right"].to_numpy(bool), E["role"].to_numpy(dtype=object), E["fold"].to_numpy(np.int64), E["lid"].to_numpy(np.int64)
        first = E["k"].to_numpy() == 0
        out_c: dict = {"pairs": int(len(E)), "lists": int(first.sum()), "answers": {r: int((y & (role == r)).sum()) for r in errs.ROLES}}
        say(f"== P's first {cands}: {len(E):,} pairs in {int(first.sum()):,} lists with a first of {' or '.join(OVER)} and a candidate of P in the first "
            f"{DEPTH}; the candidate is the answer in " + ", ".join(f"{r} {out_c['answers'][r]:,} of {int((role == r).sum()):,}" for r in errs.ROLES))

        if cands == CANDS[0]:
            say("-- the hand rule (the step xdocs): the lead over T, the candidate's own documentation V or more")
            opts = hand_options(lab, first)
            take, chose = blind(lab, fold, held, lambda k, opts=opts: [(key, t, t) for key, t in opts])
            out_c["hand_blind"] = {"cell": lab.cell(take, worlds=True), "chosen": {str(k): said_hand(v) for k, v in chose.items()}}
            say(xdlab.line("blind (thresholds chosen on the other folds)", out_c["hand_blind"]["cell"]) + " | by fold: "
                + "; ".join(f"{k}: {v}" for k, v in out_c["hand_blind"]["chosen"].items()))
            key, take = open_best(lab, opts)
            out_c["hand_open"] = {"cell": lab.cell(take, worlds=True), "chosen": said_hand(key)}
            say(xdlab.line(f"open (chosen on every fold at once: {said_hand(key)})", out_c["hand_open"]["cell"]))
            from casmi26.zero import after as zafter

            now = lab.take("K", zafter.XDOCS_T, zafter.XDOCS_POP) & first if (zafter.XDOCS_T in xdlab.TS and zafter.XDOCS_POP in xdlab.POPS) else None
            if now is not None:
                out_c["hand_kernel"] = lab.cell(now, worlds=True)
                say(xdlab.line(f"the kernel's thresholds ({said_hand((zafter.XDOCS_T, zafter.XDOCS_POP))}; chosen on every fold on 10 Dec)", out_c["hand_kernel"]))

        say("-- the model, out of fold by molecule")
        scores, inner = {}, {}
        for name in SETS:
            cols = names(name, have)
            X = design(P, cols)
            scores[name] = oof(X, y, role, fold, held, cols, procs=procs, rounds=rounds)
            inner[name] = {k: oof(X, y, role, fold, held, cols, skip=k, procs=procs, rounds=rounds) for k in held}
            kept[(cands, name)] = (X, cols)
            say(f"[{name:<6}] {len(cols)} columns; how well its chance tells the answer apart (AUC): "
                + ", ".join(f"{r} " + ("-" if (v := auc(y[role == r], scores[name][role == r])) is None else f"{v:.3f}") for r in errs.ROLES))
        _log(f"P's first {cands}: {len(SETS) * (len(held) + len(held) * (len(held) - 1))} models grown", start)
        top = {name: best_of(scores[name], lid) for name in SETS}
        top_in = {name: {k: best_of(inner[name][k], lid) for k in held} for name in SETS}

        def options(k, scores=scores, inner=inner, top=top, top_in=top_in):
            return [((name, tau), top_in[name][k] & (inner[name][k] >= tau), top[name] & (scores[name] >= tau)) for name in SETS for tau in TAUS]

        take, chose = blind(lab, fold, held, options)
        out_c["blind"] = {"cell": lab.cell(take, worlds=True), "chosen": {str(k): said_model(v) for k, v in chose.items()}}
        say(xdlab.line("blind (columns and chance chosen on the other folds)", out_c["blind"]["cell"]) + " | by fold: "
            + "; ".join(f"{k}: {v}" for k, v in out_c["blind"]["chosen"].items()))
        out_c["open"] = {}
        for name in SETS:
            key, take = open_best(lab, [((name, tau), top[name] & (scores[name] >= tau)) for tau in TAUS])
            out_c["open"][name] = {"cell": lab.cell(take, worlds=True), "tau": None if key is None else key[1]}
            say(xdlab.line(f"open [{name}] ({said_model(key)}, chosen on every fold at once)", out_c["open"][name]["cell"]))
        kept[(cands, "scores")] = (scores, top, lab)

        if cands == CANDS[0]:
            say("-- control: chances drawn at random, through the same two procedures (blind must give nothing; open shows what luck finds)")
            noise = rng.random(len(E))
            tn = best_of(noise, lid)
            take, _ = blind(lab, fold, held, lambda k, tn=tn, noise=noise: [(("noise", tau), tn & (noise >= tau), tn & (noise >= tau)) for tau in TAUS])
            out_c["control_blind"] = lab.cell(take)
            say(xdlab.line("blind", out_c["control_blind"]))
            key, take = open_best(lab, [(("noise", tau), tn & (noise >= tau)) for tau in TAUS], floor=-np.inf)
            out_c["control_open"] = lab.cell(take)
            say(xdlab.line("open, whatever the silver does", out_c["control_open"]))

            say("-- fame: the model of all the columns grown on some roles only, read on every role (out of fold alike)")
            X, cols = kept[(cands, "all")]
            out_c["fame"] = {}
            for fit, roles in FAME.items():
                s = scores["all"] if fit == "every" else oof(X, y, role, fold, held, cols, teach=np.isin(role, roles), procs=procs, rounds=rounds)
                t = best_of(s, lid)
                gold_only = max(((tau, float(lab.dw["gold"][t & (s >= tau)].sum())) for tau in TAUS), key=lambda v: v[1])
                key, take = open_best(lab, [(("all", tau), t & (s >= tau)) for tau in TAUS])
                free = lab.cell(t & (s >= gold_only[0]))
                out_c["fame"][fit] = {"auc": {r: auc(y[role == r], s[role == r]) for r in errs.ROLES}, "by_gold_alone": free, "silver_kept": lab.cell(take)}
                say(f"grown on {' and '.join(roles)}: AUC " + ", ".join(f"{r} " + ("-" if v is None else f"{v:.3f}") for r, v in out_c["fame"][fit]["auc"].items())
                    + f" | the chance chosen by the gold alone ({gold_only[0]:g}): gold {free['gold']:+.4f}, silver {free['silver']:+.4f} "
                    f"({free['moved_silver']:,} silver lists moved, {free['was_silver']:,} were right) | with the silver kept ({said_model(key)}): "
                    f"gold {out_c['fame'][fit]['silver_kept']['gold']:+.4f}, silver {out_c['fame'][fit]['silver_kept']['silver']:+.4f}")
        res["cands"][str(cands)] = out_c

    # ---- the model for Kaggle, and the verdict ----
    hand = res["cands"][str(CANDS[0])]["hand_blind"]["cell"]
    ok = [c for c in CANDS if res["cands"][str(c)]["blind"]["cell"]["silver"] >= FLOOR - 1e-12]
    cands = max(ok, key=lambda c: (round(res["cands"][str(c)]["blind"]["cell"]["gold"], 9), -c)) if ok else CANDS[0]
    learned = res["cands"][str(cands)]["blind"]["cell"]
    scores, top, lab = kept[(cands, "scores")]
    key, take = open_best(lab, [((name, tau), top[name] & (scores[name] >= tau)) for name in SETS for tau in TAUS])
    say("== the choice")
    say(f"blind, the learned promotion (P's first {cands}): gold {learned['gold']:+.4f}, silver {learned['silver']:+.4f}; blind, the hand rule: "
        f"gold {hand['gold']:+.4f}, silver {hand['silver']:+.4f}; the difference on the gold {learned['gold'] - hand['gold']:+.4f}")
    good = key is not None and learned["silver"] >= FLOOR - 1e-12 and learned["gold"] >= hand["gold"] + MARGIN
    res.update(chosen_cands=int(cands), hand_blind=hand, learned_blind=learned, worth=bool(good), written=False)
    if key is not None:
        made = _write(out, lab, scores, top, {name: kept[(cands, name)] for name in SETS}, cands, have, report, told, any_phase1, rounds, procs,
                      {"blind": learned, "hand_blind": hand, "worth": bool(good)}, shipped_np(), say)
        if made is not None:
            res.update(written=True, **made)
    if not res["written"]:
        say("no setting gains on the gold with the silver kept: nothing was written")
    say("verdict: " + (f"blind, it beats the hand rule by {MARGIN:g} or more on the gold and keeps the silver: worth one submission in place of xdocs" if good else
                       f"blind, it does NOT beat the hand rule by {MARGIN:g} on the gold with the silver kept: the hand rule stays"))
    say(f"done in {time.time() - start:.0f}s")
    (out / "promo_lines.txt").write_text("\n".join(said) + "\n")
    (out / "promo_measure.json").write_text(json.dumps(res, indent=1, default=_plain))
    return res


def pick_weight(gain: dict, ref: float, held: list, floor: float = FLOOR) -> tuple[dict, float | None]:
    """gain: {w: {role: {fold: board}}}. The weight chosen blind (for every held fold, on the other folds: the most gold
    with the silver no more than `floor` under the weight ref's; ref when none gains) and the one chosen on every fold."""
    def d(w, r, ks):
        return float(sum(gain[w][r][k] - gain[ref][r][k] for k in ks))

    def choose(ks, share):
        ok = [w for w in gain if d(w, "silver", ks) >= floor * share - 1e-12]
        best = max(ok, key=lambda w: (round(d(w, "gold", ks), 9), d(w, "silver", ks), -abs(w - ref))) if ok else ref
        return best if d(best, "gold", ks) > 1e-9 else ref

    share = max(len(held) - 1, 1) / max(len(held), 1)
    return {k: choose([j for j in held if j != k], share) for k in held}, choose(held, 1.0)


def sweep(rank_dir, folds, lanes, out, docs, ws, procs: int = 1, chain=None, rounds: int = ROUNDS, any_phase1: bool = False,
          cands: int = CANDS[-1], only_np: bool = False) -> dict:
    """The NP-likeness at every weight of `ws` and the learned promotion fitted again on each (the module's text).
    only_np: the lists alone, no promotion fitted and nothing written but the lines."""
    from casmi26.zero import rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    said: list[str] = []

    def say(text: str) -> None:
        said.append("ZPROMO " + text)
        print("ZPROMO " + text, flush=True)

    ref = shipped_np()
    ws = sorted({float(w) for w in ws} | {ref})
    if ws[0] <= 0:
        raise SystemExit("ZPROMO FAILED: --np-weights are above 0 (the kernel weighs no NP-likeness at 0, and the model reads it)")
    a0, kinds, have, report, told = _ready(rank_dir, folds, lanes, docs, procs, start, chain)
    judge = rank.Judge(folds, lanes, a0, procs)
    say("the gate: " + ("the constants of rank.json" if told["by"] == "constants" else f"the chain by the {told['by']} at strength {told['strength']:g}"))
    say(f"the NP-likeness at {', '.join(f'{w:g}' for w in ws)} (the lists shipped today: {ref:g}); the promotion fitted again on each, P's first {cands}; "
        "the documentation count by count: " + ", ".join(have))
    lists, promo_g, total, per = {}, {}, {}, {}
    held: list = []
    for w in ws:
        L, a, _ = errs.lists_of(reweigh(a0, w), judge, kinds, procs)
        board = errs.Board(L, judge.worlds)
        if not held:
            held = sorted(int(v) for v in set(L["fold"].to_numpy(np.int64).tolist()) if v >= 0)
            if len(held) < 3:
                raise SystemExit("ZPROMO FAILED: the panel has fewer than three folds: a choice cannot be made blind")
        r_ = errs.rr(L["place"].to_numpy())
        fl = L["fold"].to_numpy(np.int64)
        lists[w] = {r: {k: board(r_, r, only=fl == k) for k in held} for r in errs.READ}
        whole = {r: board(r_, r) for r in errs.READ}
        if only_np:
            promo_g[w] = {r: {k: 0.0 for k in held} for r in errs.READ}
            total[w] = lists[w]
            per[w] = {"board": whole}
            say(f"np {w:g}: the lists alone, board " + ", ".join(f"{r} {whole[r]:.4f}" for r in errs.READ) + " | by world: " + " | ".join(
                f"{r} " + " ".join(f"{k} {v:.3f}" for k, v in board.worlds(r_, r).items()) for r in errs.READ))
            _log(f"np {w:g} done", start)
            continue
        lab, take, chose, scores, top, kept = _learned(L, a, board, held, cands, have, procs, rounds)
        ef = lab.E["fold"].to_numpy(np.int64)
        promo_g[w] = {r: {k: float(lab.dw[r][take & (ef == k)].sum()) for k in held} for r in errs.READ}
        total[w] = {r: {k: lists[w][r][k] + promo_g[w][r][k] for k in held} for r in errs.READ}
        cell = lab.cell(take, worlds=True)
        per[w] = {"board": whole, "promo_blind": cell, "chosen": {str(k): said_model(v) for k, v in chose.items()}, "kept": (lab, scores, top, kept)}
        say(f"np {w:g}: the lists alone, board " + ", ".join(f"{r} {whole[r]:.4f}" for r in errs.READ) + " | "
            + xdlab.line("the promotion fitted on them, blind", cell))
        _log(f"np {w:g} done", start)

    say("== the weight, against the lists shipped today (np " + f"{ref:g}" + ", no promotion)")
    for w in ws:
        dl = {r: sum(lists[w][r].values()) - sum(lists[ref][r].values()) for r in errs.READ}
        dt = {r: sum(total[w][r].values()) - sum(lists[ref][r].values()) for r in errs.READ}
        say(f"np {w:g}: the lists alone gold {dl['gold']:+.4f}, silver {dl['silver']:+.4f}" + ("" if only_np else
            f" | with their promotion (blind) gold {dt['gold']:+.4f}, silver {dt['silver']:+.4f}"))
    res: dict = {"rank": str(rank_dir), "gate": told, "weights": ws, "ref": ref, "folds": held, "cands": int(cands), "counts": have,
                 "per": {str(w): {k: v for k, v in per[w].items() if k != "kept"} for w in ws}}

    def blind_read(gain, base, chosen):
        return {r: float(sum(gain[chosen[k]][r][k] - base[r][k] for k in held)) for r in errs.READ}

    alone_k, alone_open = pick_weight(lists, ref, held)
    if only_np:
        alone = blind_read(lists, lists[ref], alone_k)
        say("== the choice of the weight, the lists alone (no promotion)")
        say(f"blind (chosen on the other folds, read on the held one): gold {alone['gold']:+.4f}, silver {alone['silver']:+.4f} against np {ref:g} | by fold: "
            + "; ".join(f"{k}: {w:g}" for k, w in alone_k.items()))
        say(f"open (chosen on every fold): np {alone_open:g}")
        res.update(alone_blind=alone, alone_by_fold=alone_k, alone_open=alone_open, written=False)
        say(f"done in {time.time() - start:.0f}s")
        (out / "promo_np_lines.txt").write_text("\n".join(said) + "\n")
        (out / "promo_np.json").write_text(json.dumps(res, indent=1, default=_plain))
        return res
    joint_k, joint_open = pick_weight(total, ref, held)
    alone = blind_read(lists, lists[ref], alone_k)
    joint = blind_read(total, lists[ref], joint_k)
    joint_vs = blind_read(total, total[ref], joint_k)
    seq = {r: sum(total[alone_open][r].values()) - sum(lists[ref][r].values()) for r in errs.READ}
    say("== the choice, blind (the weight chosen on the other folds, read on the held one)")
    say(f"the NP-likeness alone: gold {alone['gold']:+.4f}, silver {alone['silver']:+.4f} | by fold: " + "; ".join(f"{k}: {w:g}" for k, w in alone_k.items())
        + f" | open: {alone_open:g}")
    say(f"the NP-likeness and the promotion together: gold {joint['gold']:+.4f}, silver {joint['silver']:+.4f} against the lists of today; "
        f"gold {joint_vs['gold']:+.4f}, silver {joint_vs['silver']:+.4f} against today's lists with the promotion of np {ref:g} | by fold: "
        + "; ".join(f"{k}: {w:g}" for k, w in joint_k.items()) + f" | open: {joint_open:g}")
    say(f"np first, then the promotion (the weight chosen open by the lists alone, {alone_open:g}, and its promotion blind): gold {seq['gold']:+.4f}, "
        f"silver {seq['silver']:+.4f}")
    res.update(alone_blind=alone, alone_by_fold=alone_k, alone_open=alone_open, joint_blind=joint, joint_vs_promo=joint_vs, joint_by_fold=joint_k,
               joint_open=joint_open, sequential=seq, written=False)
    moves = joint_open != ref and joint_vs["gold"] > 1e-9 and joint_vs["silver"] >= FLOOR - 1e-12   # blind, it must beat np ref with its promotion
    w = joint_open if moves else ref
    lab, scores, top, kept = per[w]["kept"]
    made = _write(out, lab, scores, top, kept, cands, have, report, told, any_phase1, rounds, procs,
                  {"blind": per[w]["promo_blind"], "np_joint_blind": joint, "np_alone_blind": alone}, w, say)
    res["np_moves"] = bool(moves)
    if made is not None:
        res.update(written=True, np_w=w, **made)
        say(f"verdict: ship with --np {w:g} and --after promo,... (the model of the lists at np {w:g} is in {out})" + (
            "" if moves else f": blind, no other weight beats np {ref:g} with its promotion on the gold with the silver kept"))
    else:
        say("no setting of the promotion gains at the weight chosen: nothing was written")
    say(f"done in {time.time() - start:.0f}s")
    (out / "promo_lines.txt").write_text("\n".join(said) + "\n")
    (out / "promo_measure.json").write_text(json.dumps(res, indent=1, default=_plain))
    return res


def _plain(v):
    return float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else bool(v) if isinstance(v, np.bool_) else str(v)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json)")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True, help="the bench's folder (reach.csv, keycache.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", required=True, help="the table of casmi26.zero.docs (with the names and the patents when it has them)")
    ap.add_argument("--gate", default=None, help="BY:STRENGTH (columns:0.5, rankers:1, ...), as casmi26.zero.errs; left out: the constants of rank.json")
    ap.add_argument("--any-phase1", action="store_true", help="the promotion may be applied to the lists of a pack of another Phase 1")
    ap.add_argument("--np-weights", default=None, help="W1,W2,...: the NP-likeness at every weight, with the promotion fitted again on each")
    ap.add_argument("--np-only", action="store_true", help="with --np-weights: the lists alone, no promotion fitted, nothing written but the lines")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZPROMO FAILED: --gate is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1, not {a.gate}")
        chain = (by, float(strength or 1))
    if a.np_weights:
        try:
            ws = [float(x) for x in a.np_weights.split(",") if x.strip()]
        except ValueError:
            raise SystemExit(f"ZPROMO FAILED: --np-weights is W1,W2,... like 0.5,1,2, not {a.np_weights}") from None
        sweep(a.rank, a.folds, a.lanes, a.out, a.docs, ws, a.procs, chain, any_phase1=a.any_phase1, only_np=a.np_only)
    else:
        run(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, chain, any_phase1=a.any_phase1)


if __name__ == "__main__":
    main()
