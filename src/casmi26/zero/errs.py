"""Where the lists go wrong, by how much, and why: a reading of Phase 1's files, list by list and ranker by ranker.

No file of Phase 1 changes. The lists are the ones the board's 0.478 is made of, as far as the bench can make them:
every set by its ranker out of fold, the sets merged by the constants of rank.json or, with --gate BY:STRENGTH, by the
chain of casmi26.zero.gate fitted out of fold here (the kernel's lists chain and chain4 follow such a chain), with the
evidence the lists for Kaggle take (mass 1, docs 0.2, np 1: casmi26.zero.isosim.SHIPPED). Every candidate is kept, not
the first 25 alone, so the answer's place is known however deep it stands.

What the log says (every line starts with ZERRS; the sections in this order):
  check     the board of these lists by the bench's own judge and by this module's rows: they must agree
  reach     how often each set holds the answer, by world and role (the ceiling of a ranker: no set is whole)
  depth     the answer's place in the merged list (1, 2, 3-5, ... 26-50, 51-100, ... in no set), and inside its own set
            by the ranker and by the encoder alone: what a longer list or a deeper re-ranking could reach
  loss      what stands between the lists and 1.0, list by list, as shares of the board: no set holds the answer, the
            answer past 25, a candidate of another set first (the gate), an isomer of the answer first in its own
            set (the fragmentation), another formula first in its own set (the mass, the formula)
  oracle    the board if one thing were perfect and the rest as it is: the gate, the order among isomers, the order
            among formulas, a re-ranker of the first k places; what each kind of fix can pay at most
  evidence  the lists without the mass, without the documentation, without the NP-likeness, and by the rankers alone
  blocker   when the answer is listed and not first: what the first candidate is next to it (an isomer or not; a twin,
            a relative or another molecule by Tanimoto), from which set, and how far ahead (the gap in log-chance)
  rankers   one block per set: the answer's place by the ranker, the isomers it stands among, its place among its
            isomers and among the formulas, and the same split of the ranker's own mistakes
  votes     every column against the ranker's mistakes: when the ranker puts a wrong candidate before the answer, how
            often the column alone prefers the answer (isomer mistakes and formula mistakes apart), next to how often
            it agrees when the ranker is right; and how often the column alone picks the answer among its isomers
  rerank    every column as a re-ranker of the merged list, the public notebooks' way (-place + W x z inside a block):
            the isomers of the first or every candidate, the places 2-25 or 3-25, on every list, on the lists without
            a strong library match (the notebooks' weak group) and on the lists the first candidate is not sure of
  formula   the formulas of the first 25: how often the answer has the first candidate's formula or the likeliest one,
            and what the notebooks' formula-consensus order (the formulas by their summed chance) would change
  agree     the public rank-1 swap: a same-formula candidate that several columns all put above the first one takes
            the first place; how often that is right, and what it changes
  library   the best library match of a list by its similarity: how often it is the answer, where it stands now
  sure      how sure the first candidate is (its chance, its lead) against how often it is right: where a re-ranker
            may touch the first place and where it must not
  slices    the board by what the query looks like (spectra, peaks, mass, the size of the list, the library's match)
  unique    the same structure first in several lists (the test's molecules are distinct: at most one is right)
  wasted    places of the first 25 taken by a structure the list already holds under another drawing
  stack     one small re-ranker of the merged first 5, 10, 25 places, trained out of fold on what every candidate brings
            (its set, its chance, its place in its set, the evidence, the columns): what a second stage over the merged
            list pays, next to the oracle's ceiling, and what it reads

    python -m casmi26.zero.errs --rank RANK --folds SPLIT --lanes BENCH --out OUT [--docs docs.parquet]
                                [--sim NAME=FILE:COLUMN ...] [--gate columns|rankers:STRENGTH] [--procs N]
--sim adds a column no ranker read (a public simulator's similarity, as casmi26.zero.isosim reads it): it stands in
votes, rerank, agree and stack next to the table's own. A file asked for one set says nothing of the others: where
under isosim.FLOOR of a set's candidates have a value the column is left empty there (the few that have one are the
answers themselves, asked for in the world whose known structures hold them). Writes OUT/errs.json (every number), errs_lists.parquet (one row per
list), errs_sets.parquet (one row per set that holds the answer) and errs.txt (the lines).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

TOP = 25
EDGES = (1, 2, 5, 10, 25, 50, 100, 250)                 # the answer's place, as buckets: up to each
NAMES = ("1", "2", "3-5", "6-10", "11-25", "26-50", "51-100", "101-250", "251+")
ROLES = ("gold", "silver", "bronze")
READ = ("gold", "silver")                               # the roles a decision is read from (casmi26.zero.evid)
STRONG = 0.825                                          # the public notebooks' strong library match
TWIN, RELATIVE = 0.8, 0.5                               # Tanimoto to the answer: a twin, a relative, another molecule
WEIGHTS = (1.0, 3.0, 5.0)
SIGNALS = ("s", "x", "frag_pars", "a_best", "emb", "fp", "lib_best")   # the table's columns the swap by agreement may read
TAUS = (0.5, 0.6, 0.7, 0.8, 0.825, 0.9, 0.95)
SURE = (0.2, 0.4, 0.6, 0.8, 0.9, 0.97)
VOTES_SHOWN, RERANK_SHOWN, TOGETHER_SHOWN = 22, 24, 12
STACK = ("lib_best", "lib_mean", "lib_same", "x", "s", "s_min", "s_max", "frag_pars", "frag_one", "emb", "fp", "logit", "a_best", "d_votes", "d_pscore",
         "d_gain", "g_score")   # the table's columns the stack reads of a candidate (with the evidence and every --sim)
STACK_DEPTHS = (5, 10, 25)
STACK_PARAMS = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 40, "feature_fraction": 0.8, "lambda_l2": 1.0,
                "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}
STACK_BONUS = (0.5, 1.0, 2.0, 4.0)                                     # what the first candidate's score is raised by, in the stack's own units
STACK_ROUNDS = 300                                                    # fixed: nothing is chosen on the folds it is measured on   # lines of a block the log shows (errs.json has every one)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _where(e: BaseException) -> str:
    """An error in one line: its kind, its words, the line of this file it came through and the deepest line."""
    tb = traceback.extract_tb(e.__traceback__)
    here = [f.lineno for f in tb if f.filename == __file__]
    deep = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "?"
    return f"{type(e).__name__}: {e} [errs.py line {here[-1] if here else '?'}, raised at {deep}]"


class Page:
    """The lines of the report, printed as they come and kept for errs.txt."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        line = f"ZERRS {text}".rstrip()
        self.lines.append(line)
        print(line, flush=True)

    def head(self, title: str) -> None:
        self(f"== {title}")


# ---- small tools ------------------------------------------------------------------------------------
def bucket(place) -> np.ndarray:
    """A place (1 = first; 0 or less: none) -> the index of its bucket in NAMES; len(NAMES) for none."""
    place = np.asarray(place, np.int64)
    return np.where(place > 0, np.searchsorted(np.asarray(EDGES), place, side="left"), len(NAMES))


def ordered(group: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows sorted by group, the highest score first (a score that is not a number last, ties in the rows' order):
    (the order, each sorted row's position in its group, each group's first sorted row). Groups are 0..n-1, all present
    or not."""
    s = np.where(np.isfinite(score), score, -np.inf)
    order = np.lexsort((-s, group))
    g = group[order]
    new = np.r_[True, g[1:] != g[:-1]] if len(g) else np.zeros(0, bool)
    start = np.flatnonzero(new)
    pos = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
    return order, pos, start


def first_flag(g: np.ndarray, pos: np.ndarray, flag: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """In sorted rows: per group, the position of its first flagged row (-1: none) and that row's index among the
    sorted rows."""
    at, row = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    idx = np.flatnonzero(flag)
    if len(idx):
        gi = g[idx]
        first = np.r_[True, gi[1:] != gi[:-1]]
        at[gi[first]], row[gi[first]] = pos[idx[first]], idx[first]
    return at, row


def tanimoto_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto of packed fingerprints, row by row."""
    from casmi26.zero.bench import _POP

    inter = _POP[a & b].sum(1)
    union = _POP[a | b].sum(1)
    return inter / np.maximum(union, 1)


def oriented(name: str, v: np.ndarray) -> np.ndarray:
    """A column so that higher speaks for the candidate (the table's DOWN columns are turned)."""
    from casmi26.zero import table

    return -v if name in table.DOWN else v


# ---- every candidate of every list ------------------------------------------------------------------
def candidates(rank_dir, docs=None, procs: int = 1, sims=None, start: float | None = None, chain=None, folds=None, lanes=None) -> tuple:
    """Every candidate of Phase 1 with what the lists for Kaggle order it by, piece by piece: (the rows, the columns a
    vote may read, the kinds, what each simulator found, docs read or not, rank.json, what the gate is). chain: (BY,
    strength) merges the sets by the chain of casmi26.zero.gate, fitted out of fold here, in place of the constants."""
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid, gate, isosim, nplike, rank, table

    start = time.time() if start is None else start
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    if not kinds:
        raise SystemExit(f"ZERRS FAILED: rank.json in {rank_dir} lists no set with a prior")
    temp = {k: float(kag[k]["temperature"] or 1.0) for k in kinds}
    prior = {k: float(kag["priors"][k]) for k in kinds}
    told = {"by": "constants", "priors": prior}
    of_set = {k: None for k in kinds}                         # the chain's chance of every set, one per set; None: the constant
    if chain:
        by, strength = chain
        judge = rank.Judge(folds, lanes, t, procs)
        use = {k: sets[k] for k in kinds}
        q, where = gate.queries(use, judge.in_pubchem)
        q["weight"] = gate.weights(q, judge.worlds)
        temps = {k: float(report["temperature"].get(f"encoder_{k}" if by == "columns" else k) or 1.0) for k in kinds}
        x, names = gate.features(q, where, use, {k: scores[k][gate.BY[by]] for k in kinds}, temps)
        p, info, _ = gate.chain(q, x, names, kinds, 0, procs)
        post = gate.blend(gate.posterior(p, kinds), prior, float(strength))
        of_set = {k: np.asarray(post[k], np.float64)[where[k]] for k in kinds}
        told = {"by": by, "strength": float(strength), "priors": prior,
                "sets": {k: {"by": i["by"], "auc": i.get("auc"), "share": i.get("share"), "queries": i.get("queries")} for k, i in info.items()}}
        _log(f"the gate: the chain by the {by} at strength {float(strength):g}, out of fold: " + "; ".join(
            f"{k} " + (f"a model (AUC {i['auc']:.3f})" if i["by"] == "model" and i.get("auc") is not None else f"its share {i['share']:.3f}")
            for k, i in info.items()), start)
    sims = sims or {}
    empty = {n: {} for n in sims}
    value = {n: isosim.values_of(sets, kinds, col, path, empty[n]) for n, (path, col) in sims.items()}
    found = {n: {k: round(float(np.isfinite(value[n][k]).mean()), 4) for k in kinds} for n in sims}
    for n, (path, col) in sims.items():
        _log(f"the column {n}: {col} of {path or 'the table of Phase 1'}; known for " + ", ".join(f"{k} {v:.1%}" for k, v in found[n].items())
             + ("; left empty (only the answers had a value): " + ", ".join(f"{k} {v:.2%}" for k, v in empty[n].items()) if empty[n] else ""), start)
    told["left_empty"] = {n: d for n, d in empty.items() if d}
    about = [c for c in table.ABOUT if c in t.columns]
    groups = [g for g in (table.ENC, table.LIB, table.DER, *table.OPTIONAL.values())]
    cols = [c for c in dict.fromkeys(c for g in groups for c in g) if c in t.columns]
    q = t["q_mass"].to_numpy(np.float64) if "q_mass" in t.columns else np.zeros(0)
    d = zdocs.read(docs, np.unique(q[np.isfinite(q)]), evid.DOCS_PPM) if docs else None
    frames, at = [], 0
    for k in kinds:
        s = sets[k]
        f = s.t[["mol", "world", "lane", "key14", "smiles", *cols, *about]].copy()
        f["set"] = k
        f["y"] = s.y > 0
        f["role"] = np.repeat(s.role, s.sizes)
        f["sid"] = at + np.repeat(np.arange(len(s.sizes)), s.sizes)
        at += len(s.sizes)
        f["sc"] = np.asarray(scores[k][kag[k]["by"]], np.float64) / temp[k]
        f["enc"] = np.asarray(scores[k]["encoder"], np.float64)
        f["ppm"] = evid.ppm_of(s.t)
        f["np"] = nplike.scores(s.t["smiles"].to_numpy(dtype=object), procs)
        f["e_np"] = isosim.SHIPPED["np"] * nplike.evidence(f["np"].to_numpy(), f["sid"].to_numpy())
        f["docs"] = zdocs.of(d, s.t["key14"].to_numpy(dtype=object)) if d is not None and k in evid.DOCS_KINDS else np.nan
        f["e_docs"] = isosim.SHIPPED["docs"] * np.nan_to_num(f["docs"].to_numpy(), nan=0.0)
        for n in sims:
            f[f"v_{n}"] = value[n][k]
        st, sz = s.starts, s.sizes
        sc, e_np, e_docs = f["sc"].to_numpy(), f["e_np"].to_numpy(), f["e_docs"].to_numpy()

        with np.errstate(divide="ignore"):
            chance = np.log(prior[k]) if of_set[k] is None else np.log(np.repeat(of_set[k], sz))

        def inside(x, st=st, sz=sz, lp=chance):
            return lp + np.log(np.maximum(rank.softmax(x, st, sz), 1e-300))

        f["inset"] = (np.lexsort((-sc, f["sid"].to_numpy())).argsort() - np.repeat(st, sz) + 1).astype(np.float64)   # its place in its set, by the ranker

        f["f_ranker"] = inside(sc)
        f["f_nomass"] = inside(sc + e_np + e_docs)
        f["f_nonp"] = inside(sc + e_docs)
        f["f_nodocs"] = inside(sc + e_np)
        frames.append(f)
    a = pd.concat(frames, ignore_index=True)
    a = a[np.isfinite(a["f_ranker"].to_numpy())].reset_index(drop=True)      # a set the chain gives no chance is left out, as rank.gated leaves it
    group = (a["mol"].astype(str) + "|" + a["world"].astype(str)).to_numpy()
    a["e_mass"] = isosim.SHIPPED["mass"] * evid.evidence(group, a["ppm"].to_numpy(np.float64), evid.MU, evid.SIGMA, evid.EPS)
    a["mass_fit"] = evid.loglike(a["ppm"].to_numpy(np.float64), evid.MU, evid.SIGMA, evid.EPS)
    a["final"] = a["f_nomass"] + a["e_mass"]
    a["f_nonp"] += a["e_mass"]
    a["f_nodocs"] += a["e_mass"]
    a["formula"] = isosim.formulas(a["smiles"].to_numpy(dtype=object), procs)
    votes = cols + ["sc", "enc", "mass_fit", "np"] + (["docs"] if d is not None else []) + [f"v_{n}" for n in sims]
    _log(f"{len(a):,} candidates of the sets {', '.join(kinds)}; formulas read for {a['formula'].notna().mean():.1%}; "
         f"{len(votes)} columns to vote" + ("" if d is not None else "; no documentation table (docs 0)"), start)
    return a, votes, kinds, found, d is not None, report, told


# ---- one row per list ------------------------------------------------------------------------------
def lists_of(a: pd.DataFrame, judge, kinds, procs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(L: one row per list the bench scores, with where its answer stands and what stands before it; the rows of `a`
    that belong to such a list, with their list `lid`; S: one row per set that holds the answer)."""
    from casmi26.zero import fp as zfp

    panel = judge.panel
    rows = []
    for w in judge.worlds:
        lives = judge.eligible[w] if w in judge.eligible else np.ones(len(panel), bool)
        f = panel.frame.loc[lives, ["mol", "role", "fold", "query_lib", "mass"]].copy()
        f["world"] = w
        rows.append(f)
    L = pd.concat(rows, ignore_index=True)
    at = pd.Series(np.arange(len(L)), index=pd.MultiIndex.from_arrays([L["mol"].to_numpy(dtype=object), L["world"].to_numpy(dtype=object)]))
    lid = at.reindex(pd.MultiIndex.from_arrays([a["mol"].to_numpy(dtype=object), a["world"].to_numpy(dtype=object)])).to_numpy(np.float64)
    a = a[np.isfinite(lid)].reset_index(drop=True)
    a["lid"] = lid[np.isfinite(lid)].astype(np.int64)
    n = len(L)
    g = a["lid"].to_numpy()
    y = a["y"].to_numpy(bool)
    fcode = pd.factorize(a["formula"])[0]                                    # -1: no formula
    scode = pd.factorize(a["set"])[0]
    final = a["final"].to_numpy(np.float64)

    L["n"] = np.bincount(g, minlength=n)
    for k in kinds:
        m = a["set"].to_numpy() == k
        L[f"n_{k}"] = np.bincount(g[m], minlength=n)
        L[f"has_{k}"] = np.bincount(g[m & y], minlength=n) > 0
    L["held"] = np.bincount(g[y], minlength=n) > 0
    # the query, as the table says it (the same on every row of a list)
    first_row = pd.Series(np.arange(len(a)), index=g).groupby(level=0).first()
    for c in ("q_nspec", "q_peaks", "q_mass", "q_tims"):
        if c in a.columns:
            v = np.full(n, np.nan)
            v[first_row.index.to_numpy()] = a[c].to_numpy(np.float64)[first_row.to_numpy()]
            L[c] = v
    if "lib_best" in a.columns:
        lib = a["lib_best"].to_numpy(np.float64)
        top = pd.Series(lib).groupby(g).max()
        v = np.full(n, np.nan)
        v[top.index.to_numpy()] = top.to_numpy()
        L["lib_top"] = v

    def places(score) -> np.ndarray:
        o, pos, _ = ordered(g, score)
        return first_flag(g[o], pos, y[o], n)[0] + 1                         # 0: the answer is in no set

    for name in ("f_ranker", "f_nomass", "f_nonp", "f_nodocs"):
        L["place_" + name[2:]] = places(a[name].to_numpy(np.float64))
    o, pos, start = ordered(g, final)
    go = g[o]
    apos, arow = first_flag(go, pos, y[o], n)
    L["place"] = apos + 1
    have = np.flatnonzero(apos >= 0)
    ans = np.full(n, -1, np.int64)
    ans[have] = o[arow[have]]                                                # the answer's row in `a`
    L["ans_row"] = ans
    L["ans_set"] = None
    L.loc[have, "ans_set"] = a["set"].to_numpy(dtype=object)[ans[have]]
    # what stands before the answer
    af, aset = np.full(n, -2, np.int64), np.full(n, -2, np.int64)
    af[have], aset[have] = fcode[ans[have]], scode[ans[have]]
    above = pos < apos[go]
    fo, so = fcode[o], scode[o]
    iso = (fo == af[go]) & (fo >= 0)
    own = so == aset[go]
    L["above_other_set"] = np.bincount(go[above & ~own], minlength=n)
    L["above_isomer"] = np.bincount(go[above & own & iso], minlength=n)
    L["above_formula"] = np.bincount(go[above & own & ~iso], minlength=n)
    L["above_isomer_any"] = np.bincount(go[above & iso], minlength=n)
    # the first candidate of the list, how sure it is, and its lead
    lists = go[start]
    top = o[start]
    f1 = np.full(n, np.nan)
    f1[lists] = final[top]
    size = np.diff(np.r_[start, len(go)])
    second = np.where(size > 1, final[o[np.minimum(start + 1, len(o) - 1)]], -np.inf)
    lead = np.full(n, np.nan)
    lead[lists] = final[top] - second
    L["lead"] = lead
    mx = np.repeat(final[top], size)
    total = np.add.reduceat(np.exp(final[o] - mx), start) if len(start) else np.zeros(0)
    sure = np.full(n, np.nan)
    sure[lists] = 1.0 / total
    L["sure"] = sure
    frow = np.full(n, -1, np.int64)
    frow[lists] = top
    L["first_row"] = frow
    L["first_set"] = None
    L.loc[lists, "first_set"] = a["set"].to_numpy(dtype=object)[top]
    L["first_key"] = None
    L.loc[lists, "first_key"] = a["key14"].to_numpy(dtype=object)[top]
    wrong = np.flatnonzero((apos > 0))                                       # listed, not first
    L["gap"] = np.nan
    L.loc[wrong, "gap"] = final[frow[wrong]] - final[ans[wrong]]
    L["first_isomer"] = False
    L.loc[wrong, "first_isomer"] = (fcode[frow[wrong]] == fcode[ans[wrong]]) & (fcode[ans[wrong]] >= 0)
    L["first_own_set"] = False
    L.loc[wrong, "first_own_set"] = scode[frow[wrong]] == scode[ans[wrong]]

    # ---- inside every set that holds the answer: the ranker alone -----------------------------------
    sid = a["sid"].to_numpy()
    ns = int(sid.max()) + 1 if len(sid) else 0
    sc = a["sc"].to_numpy(np.float64)
    o2, pos2, start2 = ordered(sid, sc)
    s2 = sid[o2]
    ap2, ar2 = first_flag(s2, pos2, y[o2], ns)
    held = np.flatnonzero(ap2 >= 0)
    arow2 = o2[ar2[held]]
    S = pd.DataFrame({"sid": held, "lid": g[arow2], "set": a["set"].to_numpy(dtype=object)[arow2], "ans_row": arow2,
                      "size": np.bincount(sid, minlength=ns)[held], "place": ap2[held] + 1})
    o3, pos3, _ = ordered(sid, a["enc"].to_numpy(np.float64))
    S["place_enc"] = first_flag(sid[o3], pos3, y[o3], ns)[0][held] + 1
    af2 = np.full(ns, -2, np.int64)
    af2[held] = fcode[arow2]
    f2 = fcode[o2]
    iso2 = (f2 == af2[s2]) & (f2 >= 0)
    S["isomers"] = np.bincount(s2[iso2], minlength=ns)[held]                 # the answer among them
    above2 = pos2 < ap2[s2]
    S["place_isomer"] = np.bincount(s2[above2 & iso2], minlength=ns)[held] + 1
    lead_f = ~pd.DataFrame({"s": s2, "f": f2}).duplicated().to_numpy()       # the best candidate of every formula of a set
    S["formulas"] = np.bincount(s2[lead_f], minlength=ns)[held]
    S["place_formula"] = np.bincount(s2[above2 & lead_f & ~iso2], minlength=ns)[held] + 1
    first2 = o2[start2]
    frow2 = np.full(ns, -1, np.int64)
    frow2[s2[start2]] = first2
    S["first_row"] = frow2[held]
    bad = S["place"].to_numpy() > 1
    S["first_isomer"] = False
    S.loc[bad, "first_isomer"] = (fcode[S["first_row"].to_numpy()[bad]] == fcode[arow2[bad]]) & (fcode[arow2[bad]] >= 0)
    S["gap"] = np.where(bad, sc[S["first_row"].to_numpy()] - sc[arow2], np.nan)
    S["lane"] = a["lane"].to_numpy()[arow2]
    for c in ("world", "role"):
        S[c] = L[c].to_numpy(dtype=object)[S["lid"].to_numpy()]

    # ---- how alike the first candidate and the answer are (lists and sets whose first is wrong) -----
    smiles = a["smiles"].to_numpy(dtype=object)
    pairs = [(frow[wrong], ans[wrong]), (S["first_row"].to_numpy()[bad], arow2[bad])]
    need = pd.unique(np.concatenate([smiles[p] for pair in pairs for p in pair])) if len(wrong) or bad.any() else np.zeros(0, object)
    fps, ok = zfp.packed_many(list(need), procs) if len(need) else (np.zeros((0, zfp.NBYTES), np.uint8), np.zeros(0, bool))
    where = {s: i for i, s in enumerate(need)}

    def alike(x, yy) -> np.ndarray:
        i = np.fromiter((where[s] for s in smiles[x]), np.int64, len(x))
        j = np.fromiter((where[s] for s in smiles[yy]), np.int64, len(yy))
        return np.where(ok[i] & ok[j], tanimoto_rows(fps[i], fps[j]), np.nan) if len(x) else np.zeros(0)

    L["first_tanimoto"] = np.nan
    L.loc[wrong, "first_tanimoto"] = alike(*pairs[0])
    S["first_tanimoto"] = np.nan
    S.loc[bad, "first_tanimoto"] = alike(*pairs[1])
    return L, a, S


def xdocs(L: pd.DataFrame, a: pd.DataFrame, t: float, depth: int = TOP) -> tuple[pd.DataFrame, dict]:
    """The lists as the kernel's step xdocs leaves them (casmi26.zero.after.xdocs): where the first comes from K and the
    first candidate of P in the first `depth` places is more documented by more than t, that candidate goes first and
    the others move down by one. Returns `a` with `final` raised for those candidates (lists_of reads the lists again
    from it) and what the step did."""
    if "docs" not in a.columns or not np.isfinite(a["docs"].to_numpy(np.float64)).any():
        raise SystemExit("ZERRS FAILED: --xdocs compares the documentation across the sets: it needs --docs")
    g = a["lid"].to_numpy()
    final = a["final"].to_numpy(np.float64)
    o, pos, _ = ordered(g, final)
    p_rows = o[(a["set"].to_numpy(dtype=object)[o] == "P") & (pos < depth)]
    first_p = pd.Series(p_rows).groupby(g[p_rows]).first()                 # sorted rows: the first of each list is its best
    frow = L["first_row"].to_numpy()
    lists = first_p.index.to_numpy()
    fr = frow[lists]
    ok = fr >= 0
    lists, fr, ch = lists[ok], fr[ok], first_p.to_numpy()[ok]
    of_k = a["set"].to_numpy(dtype=object)[fr] == "K"
    docs = a["docs"].to_numpy(np.float64)
    lead = docs[ch] - docs[fr]
    take = of_k & np.isfinite(lead) & (lead > t)
    a = a.copy()
    new = a["final"].to_numpy(np.float64).copy()
    new[ch[take]] = final[fr[take]] + 1e-6
    a["final"] = new
    role = L["role"].to_numpy(dtype=object)[lists[take]]
    right = L["place"].to_numpy()[lists[take]] == 1
    won = a["y"].to_numpy(bool)[ch[take]]
    return a, {"t": t, "first_of_k": int((a["set"].to_numpy(dtype=object)[frow[frow >= 0]] == "K").sum()), "with_p": int(of_k.sum()),
               "moved": {r: int((role == r).sum()) for r in ROLES}, "first_was_right": {r: int((right & (role == r)).sum()) for r in ROLES},
               "now_right": {r: int((won & (role == r)).sum()) for r in ROLES}}


def xdocs_line(d: dict) -> str:
    return (f"the lists as the step xdocs leaves them (T {d['t']:g}): of {d['with_p']:,} lists with a first of K and a candidate of P, P's first went "
            f"first in " + ", ".join(f"{r} {d['moved'][r]:,} (the first was right in {d['first_was_right'][r]:,}, now right in {d['now_right'][r]:,})"
                                    for r in READ))


def kind_of_first(isomer, tanimoto) -> np.ndarray:
    """What a wrong first candidate is next to the answer, as one of six words."""
    isomer, tanimoto = np.asarray(isomer, bool), np.asarray(tanimoto, np.float64)
    near = np.where(tanimoto >= TWIN, "twin", np.where(tanimoto >= RELATIVE, "relative", "other molecule"))
    near = np.where(np.isfinite(tanimoto), near, "unread")
    return np.char.add(np.where(isomer, "isomer, ", "other formula, "), near.astype(str))


# ---- the board from one number per list ------------------------------------------------------------
class Board:
    """Means by world and role over the lists the bench scores, and the board (the worlds by bench.QUOTA)."""

    def __init__(self, L: pd.DataFrame, worlds):
        from casmi26.zero import bench

        self.quota = {w: bench.QUOTA[w] for w in worlds}
        self.cell = {(w, r): np.flatnonzero((L["world"].to_numpy() == w) & (L["role"].to_numpy() == r)) for w in worlds for r in ROLES}
        self.n = len(L)

    def __call__(self, value, role: str, only=None) -> float:
        """The board of `value` (one per list) for a role; only: lists outside it count as `value` 0 does."""
        v = np.asarray(value, np.float64)
        if only is not None:
            v = np.where(np.asarray(only, bool), v, 0.0)
        return float(sum(q * v[self.cell[(w, role)]].mean() for w, q in self.quota.items() if len(self.cell[(w, role)])))

    def covered(self, role: str) -> float:
        """The share of the board the worlds that have lists of this role weigh."""
        return float(sum(q for w, q in self.quota.items() if len(self.cell[(w, role)])))

    def worlds(self, value, role: str) -> dict:
        v = np.asarray(value, np.float64)
        return {w: float(v[self.cell[(w, role)]].mean()) for w in self.quota if len(self.cell[(w, role)])}


def rr(place, top: int = TOP) -> np.ndarray:
    place = np.asarray(place, np.float64)
    return np.where((place >= 1) & (place <= top), 1.0 / np.maximum(place, 1), 0.0)


# ---- the merged list's first places, as arrays -------------------------------------------------------
def top_arrays(m: pd.DataFrame, L: pd.DataFrame, cols, depth: int = TOP) -> dict:
    """The judge's lists (one row per metric key, rank 1 = first) as arrays [lists, depth]: which places are taken, the
    places with the first candidate's formula, each column's values, and the answer's place (-1: not in the first depth)."""
    at = pd.Series(np.arange(len(L)), index=pd.MultiIndex.from_arrays([L["mol"].to_numpy(dtype=object), L["world"].to_numpy(dtype=object)]))
    m = m[m["rank"] <= depth]
    li = at.reindex(pd.MultiIndex.from_arrays([m["mol"].to_numpy(dtype=object), m["world"].to_numpy(dtype=object)])).to_numpy(np.float64)
    keep = np.isfinite(li)
    m, li = m[keep], li[keep].astype(np.int64)
    p = m["rank"].to_numpy(np.int64) - 1
    n = len(L)
    ok = np.zeros((n, depth), bool)
    ok[li, p] = True
    fc = np.full((n, depth), -1, np.int64)
    fc[li, p] = pd.factorize(m["formula"])[0]
    same = ok & (fc == fc[:, :1]) & (fc[:, :1] >= 0)
    hit = np.full(n, -1, np.int64)
    h = m["hit"].to_numpy(bool)
    hit[li[h]] = p[h]
    vals = {}
    for c in cols:
        v = np.full((n, depth), np.nan)
        v[li, p] = oriented(c, m[c].to_numpy(np.float64))
        vals[c] = v
    key = np.full((n, depth), None, dtype=object)
    key[li, p] = m["key14"].to_numpy(dtype=object)
    return {"ok": ok, "same": same, "hit": hit, "vals": vals, "depth": depth, "key": key, "fc": fc}


def zs(v: np.ndarray, block: np.ndarray) -> np.ndarray:
    """z-scores of v inside each row's block (casmi26.zero.isosim.zscore, row by row): NaN where v is not a number or
    outside the block; 0 where the block's spread is under 1e-8."""
    x = np.where(block & np.isfinite(v), v, np.nan)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        mean, sd = np.nanmean(x, axis=1, keepdims=True), np.nanstd(x, axis=1, keepdims=True)
    return np.where(np.isfinite(x), np.where(sd < 1e-8, 0.0, (x - mean) / np.where(sd < 1e-8, 1.0, sd)), np.nan)


def reranked(arr: dict, cols, w: float, keep: int, iso: bool) -> np.ndarray:
    """The answer's place (0-based, -1: none) after the public notebooks' re-ranking of the block (the places past
    `keep`; with iso, only the ones with the first candidate's formula): inside the block by -place + w x z, z the mean
    of the columns' z-scores a candidate has. As casmi26.zero.isosim.order, for every list at once."""
    ok, hit, depth = arr["ok"], arr["hit"], arr["depth"]
    pos = np.arange(depth)[None, :]
    block = ok & (pos >= keep)
    if iso:
        block &= arr["same"]
    block &= block.sum(1, keepdims=True) >= 2
    z = np.stack([zs(arr["vals"][c], block) for c in cols])
    have = np.isfinite(z).sum(0)
    z = np.where(have > 0, np.nansum(z, axis=0) / np.maximum(have, 1), 0.0)
    key = np.where(block, -(pos + 1.0) + w * z, -np.inf)
    rows = np.arange(len(hit))
    j = np.maximum(hit, 0)
    moves = (hit >= 0) & block[rows, j]
    kj = key[rows, j][:, None]
    ahead = (block & ((key > kj) | ((key == kj) & (pos < j[:, None])))).sum(1)
    nth = np.cumsum(block, axis=1)
    new = np.argmax(nth == (ahead + 1)[:, None], axis=1)
    return np.where(moves, new, hit)


def stack(m: pd.DataFrame, L: pd.DataFrame, kinds, cols, depth: int, procs: int = 1, rounds: int = STACK_ROUNDS, without=(), roles=None):
    """A re-ranker of the merged first `depth` places, out of fold: its scores and what `stack_places` needs to turn
    them into the answer's new place, the columns it reads by their gain, the lists it scored. m: the judge's lists
    (one row per metric key, rank 1 = first) with `hit`; a list's fold is its molecule's, a list of no fold is trained
    on and left as it is. without: columns it must not read (a name, or the start of one); roles: the roles it is
    trained on (every role when None; every list is scored). None when there are not two folds to hold out."""
    import lightgbm as lgb

    from casmi26.zero import bench, rank

    at = pd.Series(np.arange(len(L)), index=pd.MultiIndex.from_arrays([L["mol"].to_numpy(dtype=object), L["world"].to_numpy(dtype=object)]))
    f = m[m["rank"] <= depth]
    li = at.reindex(pd.MultiIndex.from_arrays([f["mol"].to_numpy(dtype=object), f["world"].to_numpy(dtype=object)])).to_numpy(np.float64)
    f = f[np.isfinite(li)].copy()
    f["li"] = li[np.isfinite(li)].astype(np.int64)
    f = f.sort_values(["li", "rank"], kind="stable").reset_index(drop=True)
    g, r = f["li"].to_numpy(), f["rank"].to_numpy(np.int64)
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    size = np.diff(np.r_[start, len(g)])
    first = np.repeat(start, size)
    fin = f["final"].to_numpy(np.float64)
    e = np.exp(fin - fin[first])
    total = np.repeat(np.add.reduceat(e, start), size)
    second = np.where(size > 1, fin[np.minimum(start + 1, len(g) - 1)], np.nan)
    kind, formula = f["set"].to_numpy(dtype=object), f["formula"].to_numpy(dtype=object)
    x = {"place": r.astype(np.float64), "gap": fin - fin[first], "share": e / total, "first_share": 1.0 / total, "lead": np.repeat(fin[start] - second, size),
         "same_set": (kind == kind[first]).astype(np.float64), "same_formula": (formula == formula[first]).astype(np.float64),
         "of_formula": f.groupby(["li", "formula"], sort=False, dropna=False)["rank"].transform("size").to_numpy(np.float64)}
    for k in kinds:
        x[f"is_{k}"] = (kind == k).astype(np.float64)
        x[f"first_{k}"] = (kind[first] == k).astype(np.float64)
    own = [c for c in ("f_ranker", "sc", "enc", "inset", "e_mass", "mass_fit", "np", "docs", *cols) if c in f.columns]
    for c in own:
        x[c] = f[c].to_numpy(np.float64)
    for c in [c for c in ("sc", "enc", "np", "docs", *cols) if c in f.columns]:      # the same, against the others of the list's first places
        v = x[c]
        ok = np.isfinite(v)
        n = np.maximum(np.add.reduceat(ok.astype(np.float64), start), 1.0)
        mean = np.add.reduceat(np.where(ok, v, 0.0), start) / n
        sd = np.sqrt(np.maximum(np.add.reduceat(np.where(ok, v, 0.0) ** 2, start) / n - mean ** 2, 0.0))
        x[f"{c}_z"] = np.where(ok, (v - np.repeat(mean, size)) / np.repeat(np.where(sd < 1e-8, 1.0, sd), size), np.nan)
    names = [n for n in x if not any(n == c or n.startswith(f"{c}_") for c in without)]
    X = np.column_stack([x[n] for n in names]).astype(np.float32)
    y = f["hit"].to_numpy(np.int32)
    fold = L["fold"].to_numpy(np.int64)[g[start]]
    world, role = L["world"].to_numpy(dtype=object)[g[start]], L["role"].to_numpy(dtype=object)[g[start]]
    w = np.array([rank.ROLE_WEIGHT.get(q, 1.0) for q in role], np.float64)
    for wd in set(world):                                     # a world weighs its share of the board, as the gate's queries do
        sel = world == wd
        w[sel] *= bench.QUOTA.get(wd, 0.0) / w[sel].sum()
    w = w / w[w > 0].mean() if (w > 0).any() else np.ones(len(w))
    held = sorted(int(v) for v in set(fold[fold >= 0]))
    if len(held) < 2:
        return None
    pred = np.full(len(g), np.nan)
    gain = np.zeros(len(names))
    params = {**STACK_PARAMS, "num_threads": max(1, procs), "lambdarank_truncation_level": depth}
    rows_of = np.repeat(np.arange(len(start)), size)
    for v in held:
        test = fold == v
        train = ~test & (w > 0) & (np.add.reduceat(y, start) > 0)          # a list whose first places do not hold the answer teaches no order
        if roles is not None:
            train &= np.isin(role, list(roles))
        if not train.any() or not test.any():
            continue
        tr, te = train[rows_of], test[rows_of]
        data = lgb.Dataset(X[tr], label=y[tr], group=size[train], weight=np.repeat(w[train], size[train]), feature_name=names, free_raw_data=False)
        model = lgb.train(params, data, num_boost_round=rounds)
        pred[te] = model.predict(X[te])
        gain += model.feature_importance("gain")
    scored = np.isfinite(pred)
    lists = np.zeros(len(L), bool)
    lists[g[start][np.add.reduceat(scored.astype(np.int64), start) > 0]] = True
    top = sorted(zip(names, gain / max(gain.sum(), 1e-12)), key=lambda nv: -nv[1])
    return {"pred": pred, "scored": scored, "g": g, "r": r, "first": first, "y": y, "n": len(L), "lists": lists,
            "columns": [(n, round(float(v), 4)) for n, v in top if v > 0]}


def stack_places(st: dict, kept: bool = False, bonus: float = 0.0) -> np.ndarray:
    """The answer's place (0-based, -1: not in the stack's places) by the stack's scores. kept: the first place stays;
    bonus: what the first candidate's score is raised by before the others may pass it (how sure the stack must be)."""
    g, r = st["g"], st["r"]
    key = np.where(st["scored"], st["pred"], -r.astype(np.float64))      # a list of no fold keeps its order
    if kept:
        key = np.where(r == 1, np.inf, key)
    elif bonus:
        key = np.where((r == 1) & st["scored"], key + bonus, key)
    order = np.lexsort((r, -key, g))
    new = np.empty(len(g), np.int64)
    new[order] = np.arange(len(g)) - st["first"]
    place = np.full(st["n"], -1, np.int64)
    hit = st["y"] > 0
    place[g[hit]] = new[hit]
    return place


# ---- the report ---------------------------------------------------------------------------------------
def shares(counts, total) -> str:
    return " ".join(f"{name} {c / max(total, 1):.1%}" for name, c in zip((*NAMES, "none"), counts) if c)


def depth_line(place, sel) -> tuple[str, list]:
    b = np.bincount(bucket(np.asarray(place)[sel]), minlength=len(NAMES) + 1)
    return shares(b, int(sel.sum())), b.tolist()


def run(rank_dir, folds, lanes, out, docs=None, procs: int = 1, sims=None, chain=None, xd: float | None = None) -> dict:
    from casmi26.zero import rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    say = Page()
    failed: list[str] = []
    a, votes, kinds, found, with_docs, report, told = candidates(rank_dir, docs, procs, sims, start, chain, folds, lanes)
    judge = rank.Judge(folds, lanes, a, procs)
    L, a, S = lists_of(a, judge, kinds, procs)
    xd_said = None
    if xd is not None:                                      # the lists as the kernel's step xdocs leaves them
        a, xd_said = xdocs(L, a, float(xd))
        L, a, S = lists_of(a, judge, kinds, procs)
    board = Board(L, judge.worlds)
    worlds = list(judge.worlds)
    res: dict = {"rank": str(rank_dir), "kinds": kinds, "worlds": worlds, "docs": with_docs, "sims": {k: list(v) for k, v in (sims or {}).items()},
                 "found": found, "gate": told, "xdocs": xd_said, "lists": int(len(L)), "candidates": int(len(a)), "quota_covered": {r: round(board.covered(r), 2) for r in ROLES}}
    world, role = L["world"].to_numpy(dtype=object), L["role"].to_numpy(dtype=object)
    place = L["place"].to_numpy()
    base = rr(place)

    # the bench's own judge on the first SHORT of every list: the official places, and the arrays of the first 25
    wide = a.sort_values(["lid", "final"], ascending=[True, False], kind="stable")
    wide = wide[wide.groupby("lid", sort=False).cumcount() < rank.SHORT].reset_index(drop=True)
    ref = judge(wide)
    m = judge.lists(wide)
    at = judge.panel.index()
    m["hit"] = np.fromiter((k in judge.panel.answers[at[x]] for x, k in zip(m["mol"], m["metric_key"])), bool, len(m))
    arr = top_arrays(m, L, [*votes, "final"])
    official = rr(arr["hit"] + 1)
    say.head("check: the lists are the shipped evidence's (mass 1, np 1" + (", docs 0.2)" if with_docs else ", NO docs table: docs 0)"))
    say("the gate: " + ("the constants of rank.json (" + ", ".join(f"{k} {v:.3f}" for k, v in told["priors"].items()) + ")" if told["by"] == "constants" else
                        f"the chain by the {told['by']} at strength {told['strength']:g}, fitted out of fold ("
                        + ", ".join(f"{k} " + (f"a model, AUC {i['auc']:.3f}" if i["by"] == "model" and i.get("auc") is not None else "its share") for k, i in told["sets"].items()) + ")"))
    for n, d in told["left_empty"].items():
        say(f"the column {n} is left empty in the sets {', '.join(d)}: there only the answers had a value (the file was asked for the known structures)")
    if xd_said:
        say(xdocs_line(xd_said))
    say(f"{len(L):,} lists the bench scores ({', '.join(f'{w} {int((world == w).sum()):,}' for w in worlds)}), {len(a):,} candidates, sets "
        + ", ".join(f"{k} {int(L[f'n_{k}'].gt(0).sum()):,}" for k in kinds))
    for r in READ:
        say(f"board {r}: the bench's judge {ref['board'][r]:.4f} | this module by metric key {board(official, r):.4f} | by the table's rows "
            f"{board(base, r):.4f} (rows count every drawing of a structure: a little lower)")
    res["check"] = {r: {"judge": ref["board"][r], "by_key": round(board(official, r), 4), "by_rows": round(board(base, r), 4)} for r in ROLES}

    # ---- reach
    try:
        say.head("reach: how often a set holds the answer (of the lists the bench scores, by world and role)")
        res["reach"] = {}
        for r in READ:
            for w in worlds:
                sel = (world == w) & (role == r)
                if not sel.any():
                    continue
                d = {k: float(L.loc[sel, f"has_{k}"].mean()) for k in kinds}
                d["any"] = float(L.loc[sel, "held"].mean())
                d["median_candidates"] = float(L.loc[sel, "n"].median())
                res["reach"][f"{r} {w}"] = d
                say(f"{r:6} world {w} ({int(sel.sum()):,} lists): " + ", ".join(f"{k} {d[k]:.1%}" for k in kinds) + f" | any set {d['any']:.1%} | "
                    f"candidates a list (median) {d['median_candidates']:.0f}: " + ", ".join(f"{k} {L.loc[sel, f'n_{k}'].median():.0f}" for k in kinds))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("reach")
        say(f"FAILED the section reach: {_where(e)} (the other sections go on)")

    # ---- depth
    try:
        say.head("depth: where the answer stands in the merged list, every candidate kept (rows; `none`: no set holds it)")
        res["depth"] = {}
        for r in READ:
            for w in worlds:
                sel = (world == w) & (role == r)
                if sel.any():
                    text, b = depth_line(place, sel)
                    res["depth"][f"{r} {w}"] = b
                    say(f"{r:6} world {w}: {text}")
        say("-- and inside its own set, by the ranker | by the encoder alone (the sets that hold the answer)")
        res["depth_set"] = {}
        for r in READ:
            for k in kinds:
                sel = (S["set"].to_numpy() == k) & (S["role"].to_numpy() == r)
                if sel.any():
                    t1, b1 = depth_line(S["place"].to_numpy(), sel)
                    t2, b2 = depth_line(S["place_enc"].to_numpy(), sel)
                    res["depth_set"][f"{r} {k}"] = {"ranker": b1, "encoder": b2, "sets": int(sel.sum())}
                    say(f"{r:6} set {k} ({int(sel.sum()):,} sets, median size {S.loc[sel, 'size'].median():.0f}): {t1} | encoder: {t2}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("depth")
        say(f"FAILED the section depth: {_where(e)} (the other sections go on)")

    # ---- loss
    try:
        wrong = (place > 1) & (place <= TOP)
        cause = np.full(len(L), "first", dtype=object)
        cause[place == 0] = "no set holds the answer"
        cause[(place > TOP) & (place <= 50)] = "listed at 26-50"
        cause[(place > 50) & (place <= 100)] = "listed at 51-100"
        cause[place > 100] = "listed past 100"
        own, isomer = L["first_own_set"].to_numpy(bool), L["first_isomer"].to_numpy(bool)
        cause[wrong & ~own] = "2-25, a candidate of another set first (gate)"
        cause[wrong & own & isomer] = "2-25, an isomer of its own set first"
        cause[wrong & own & ~isomer] = "2-25, another formula of its own set first"
        L["cause"] = cause
        order = ["no set holds the answer", "listed past 100", "listed at 51-100", "listed at 26-50", "2-25, a candidate of another set first (gate)",
                 "2-25, an isomer of its own set first", "2-25, another formula of its own set first"]
        say.head("loss: what is missing to a board of 1.0, by the reason a list loses (board points; the share of the lists it is)")
        res["loss"] = {}
        for r in READ:
            total = board(1.0 - base, r)
            say(f"{r}: the board is {board(base, r):.4f}, missing {total:.4f} to the {board.covered(r):.2f} its worlds weigh")
            res["loss"][r] = {}
            for c in order:
                sel = cause == c
                v = board(1.0 - base, r, sel)
                cell = np.concatenate([board.cell[(w, r)] for w in worlds])
                res["loss"][r][c] = {"board": round(v, 4), "lists": round(float(sel[cell].mean()), 4)}
                say(f"{r:6} {c:48} {v:.4f} ({v / max(total, 1e-12):.1%} of the missing) | {sel[cell].mean():.1%} of the lists | by world: "
                    + " ".join(f"{w} {x:.3f}" for w, x in board.worlds(np.where(sel, 1.0 - base, 0.0), r).items()))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("loss")
        say(f"FAILED the section loss: {_where(e)} (the other sections go on)")

    # ---- oracle
    try:
        say.head("oracle: the board if one thing were perfect and the rest stayed (gain on the board; what a fix of that kind can pay at most)")
        aa, ai, af_, ao = (L[c].to_numpy() for c in ("above_isomer_any", "above_isomer", "above_formula", "above_other_set"))
        listed = place > 0
        oracles = {
            "the gate (no candidate of another set before the answer)": np.where(listed, place - ao, 0),
            "the isomers (the answer first among its isomers)": np.where(listed, place - aa, 0),
            "the formulas (no other formula before the answer)": np.where(listed, 1 + aa, 0),
            "the isomers of its own set only": np.where(listed, place - ai, 0),
            "the other formulas of its own set only": np.where(listed, place - af_, 0),
        }
        for k_ in (2, 3, 5, 10, 25, 50, 100):
            oracles[f"a perfect re-ranker of the first {k_}"] = np.where(listed & (place <= k_), 1, place)
        oracles["every answer a set holds, first"] = np.where(listed, 1, 0)
        res["oracle"] = {}
        for name, pl in oracles.items():
            gain = {r: board(rr(pl) - base, r) for r in READ}
            res["oracle"][name] = {r: round(v, 4) for r, v in gain.items()}
            say(f"{name:58} " + " | ".join(f"{r} +{gain[r]:.4f} (" + " ".join(f"{w} {x:+.3f}" for w, x in board.worlds(rr(pl) - base, r).items()) + ")" for r in READ))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("oracle")
        say(f"FAILED the section oracle: {_where(e)} (the other sections go on)")

    # ---- evidence
    try:
        say.head("evidence: the same lists without one piece (board by rows; the difference is what the piece is worth)")
        res["evidence"] = {}
        for name, col in (("without the mass", "place_nomass"), ("without the NP-likeness", "place_nonp"), ("without the documentation", "place_nodocs"),
                          ("the rankers and the gate alone", "place_ranker")):
            other = rr(L[col].to_numpy())
            res["evidence"][name] = {r: round(board(other, r), 4) for r in READ}
            moved = {r: (int(((L[col].to_numpy() > place) & (place > 0) & (role == r)).sum()), int(((L[col].to_numpy() < place) & (place > 0) & (role == r)).sum())) for r in READ}
            say(f"{name:32} " + " | ".join(f"{r} {board(other, r):.4f} ({board(base, r) - board(other, r):+.4f} with it; the answer higher with it in "
                                             f"{moved[r][0]:,} lists, lower in {moved[r][1]:,})" for r in READ))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("evidence")
        say(f"FAILED the section evidence: {_where(e)} (the other sections go on)")

    # ---- blocker
    try:
        say.head("blocker: the answer is at the places 2-25; what the first candidate is next to it")
        kind = np.full(len(L), "", dtype=object)
        kind[wrong] = kind_of_first(isomer[wrong], L["first_tanimoto"].to_numpy()[wrong])
        L["first_kind"] = kind
        res["blocker"] = {}
        for r in READ:
            sel = wrong & (role == r)
            if not sel.any():
                continue
            tot = board(1.0 - base, r, sel)
            say(f"{r}: {int(sel.sum()):,} lists, {tot:.4f} of the board")
            d = {}
            for name in sorted(set(kind[sel]), key=lambda x: -board(1.0 - base, r, sel & (kind == x))):
                s2 = sel & (kind == name)
                gap = L["gap"].to_numpy()[s2]
                d[name] = {"lists": int(s2.sum()), "board": round(board(1.0 - base, r, s2), 4), "own_set": round(float(own[s2].mean()), 4),
                           "gap_median": round(float(np.median(gap)), 3), "gap_under_1": round(float((gap < 1).mean()), 4),
                           "answer_place_median": float(np.median(place[s2]))}
                say(f"{r:6} {name:32} {int(s2.sum()):>5,} lists, {d[name]['board']:.4f} of the board | from the answer's own set {own[s2].mean():.0%} | "
                    f"the answer's place (median) {np.median(place[s2]):.0f} | gap in log-chance: median {np.median(gap):.2f}, under 1 in {(gap < 1).mean():.0%}, "
                    f"over 3 in {(gap > 3).mean():.0%}")
            fs = pd.crosstab(L.loc[sel, "ans_set"], L.loc[sel, "first_set"])
            say(f"{r:6} the answer's set (rows) against the first candidate's (columns): " + "; ".join(
                f"{i} -> " + ", ".join(f"{j} {int(fs.loc[i, j]):,}" for j in fs.columns if fs.loc[i, j]) for i in fs.index))
            res["blocker"][r] = d
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("blocker")
        say(f"FAILED the section blocker: {_where(e)} (the other sections go on)")

    # ---- rankers
    try:
        say.head("rankers: every ranker inside its own sets (the sets that hold the answer; the ranker's score alone, no evidence)")
        res["rankers"] = {}
        skind = np.full(len(S), "", dtype=object)
        sbad = S["place"].to_numpy() > 1
        skind[sbad] = kind_of_first(S["first_isomer"].to_numpy()[sbad], S["first_tanimoto"].to_numpy()[sbad])
        S["first_kind"] = skind
        for k in kinds:
            for r in READ:
                sel = (S["set"].to_numpy() == k) & (S["role"].to_numpy() == r)
                if not sel.any():
                    continue
                p, pi, pf, iso_n = (S[c].to_numpy()[sel] for c in ("place", "place_isomer", "place_formula", "isomers"))
                d = {"sets": int(sel.sum()), "first": float((p == 1).mean()), "mrr25": float(rr(p).mean()),
                     "first_among_isomers": float((pi == 1).mean()), "first_formula": float((pf == 1).mean()),
                     "isomers_median": float(np.median(iso_n)), "alone_in_formula": float((iso_n == 1).mean()),
                     "mrr25_if_isomers_right": float(rr(p - pi + 1).mean()), "mrr25_if_formulas_right": float(rr(pi).mean())}
                res["rankers"][f"{k} {r}"] = d
                say(f"set {k} {r:6} {d['sets']:>5,} sets | the answer first {d['first']:.1%}, MRR@25 {d['mrr25']:.3f} | isomers of the answer in the set "
                    f"(median, itself counted) {d['isomers_median']:.0f}, alone in its formula {d['alone_in_formula']:.1%} | first among its isomers "
                    f"{d['first_among_isomers']:.1%}, its formula first {d['first_formula']:.1%} | MRR@25 if the isomers were right "
                    f"{d['mrr25_if_isomers_right']:.3f}, if the formulas were right {d['mrr25_if_formulas_right']:.3f}")
                if k == "D":
                    say(f"set {k} {r:6} the lane the answer came from: " + ", ".join(f"lane {int(x)} {int(v):,}" for x, v in pd.Series(S["lane"].to_numpy()[sel]).value_counts().items())
                        + " (4 the derivatives, 5 the generator's writings)")
                sb = sel & sbad
                if sb.any():
                    c = pd.Series(skind[sb]).value_counts()
                    gap = S["gap"].to_numpy()[sb]
                    say(f"set {k} {r:6} the ranker's first is wrong in {int(sb.sum()):,}: " + ", ".join(f"{n_} {v / sb.sum():.0%}" for n_, v in c.items())
                        + f" | gap in the score: median {np.median(gap):.2f}, under 1 in {(gap < 1).mean():.0%}, over 3 in {(gap > 3).mean():.0%}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("rankers")
        say(f"FAILED the section rankers: {_where(e)} (the other sections go on)")

    # ---- votes
    try:
        say.head("votes: each column alone against the ranker (higher = for the candidate; the table's `lower is better` columns turned)")
        say("for every set that holds the answer: the answer against the ranker's best other candidate. `right`: the ranker has the answer first, "
            "the column agrees; `isomer` / `formula`: the ranker has a wrong isomer / another formula first, the column prefers the answer "
            "(a column over 50% there knows something the ranker does not use); `pick`: the column alone picks the answer among its isomers "
            "(next to it, chance); `has`: the pairs both candidates have a value for. The columns by the mistakes they would mend, net of the ones "
            f"they would make worse; the first {VOTES_SHOWN} of a block (errs.json has every one)")
        res["votes"] = {}
        sid = a["sid"].to_numpy()
        sc = a["sc"].to_numpy(np.float64)
        y = a["y"].to_numpy(bool)
        o2, pos2, start2 = ordered(sid, np.where(y, -np.inf, sc))                # the best candidate that is not the answer
        rival = np.full(int(sid.max()) + 1, -1, np.int64)
        rival[sid[o2][start2]] = o2[start2]
        riv = rival[S["sid"].to_numpy()]
        usable = (riv >= 0) & ~y[np.maximum(riv, 0)]
        arow = S["ans_row"].to_numpy()
        fcode = pd.factorize(a["formula"])[0]
        riv_iso = usable & (fcode[np.maximum(riv, 0)] == fcode[arow]) & (fcode[arow] >= 0)
        af2 = np.full(int(sid.max()) + 1, -2, np.int64)
        af2[S["sid"].to_numpy()] = fcode[arow]
        in_block = (fcode == af2[sid]) & (fcode >= 0)                            # the answer's isomers in its set, itself too
        for k in kinds:
            for r in READ:
                sel = (S["set"].to_numpy() == k) & (S["role"].to_numpy() == r) & usable
                if sel.sum() < 20:
                    continue
                right = sel & (S["place"].to_numpy() == 1)
                w_iso, w_for = sel & sbad & riv_iso, sel & sbad & ~riv_iso
                multi = sel & (S["isomers"].to_numpy() > 1)
                say(f"-- set {k} {r}: {int(sel.sum()):,} sets; the ranker right in {int(right.sum()):,}, a wrong isomer first in {int(w_iso.sum()):,}, "
                    f"another formula first in {int(w_for.sum()):,}; sets where the answer has isomers {int(multi.sum()):,} "
                    f"(chance to pick it {np.mean(1.0 / S['isomers'].to_numpy()[multi]) if multi.any() else 0:.1%})")
                rows = []
                block_rows = np.flatnonzero(in_block & np.isin(sid, S["sid"].to_numpy()[multi]))
                for c in votes:
                    v = oriented(c, a[c].to_numpy(np.float64))
                    va, vr = v[arow], v[np.maximum(riv, 0)]
                    both = np.isfinite(va) & np.isfinite(vr)

                    def acc(mask, va=va, vr=vr, both=both):
                        mm = mask & both
                        return (float(((va[mm] > vr[mm]) + 0.5 * (va[mm] == vr[mm])).mean()), int(mm.sum())) if mm.any() else (np.nan, 0)

                    vb, sb_ = v[block_rows], sid[block_rows]
                    best = pd.Series(vb).groupby(sb_).max()
                    at_best = pd.Series(vb >= best.reindex(sb_).to_numpy()).groupby(sb_).sum()      # candidates that share the best value
                    ans_v = pd.Series(va[multi], index=S["sid"].to_numpy()[multi])
                    bb, nb = best.reindex(ans_v.index).to_numpy(), at_best.reindex(ans_v.index).to_numpy(np.float64)
                    okp = np.isfinite(ans_v.to_numpy()) & np.isfinite(bb)
                    pick = float(((ans_v.to_numpy()[okp] >= bb[okp]) / np.maximum(nb[okp], 1)).mean()) if okp.any() else np.nan
                    rows.append((c, acc(right), acc(w_iso), acc(w_for), pick, int(okp.sum()), float(both[sel].mean())))
                res["votes"][f"{k} {r}"] = {c: {"right": x[0], "isomer": i[0], "isomer_n": i[1], "formula": f_[0], "formula_n": f_[1], "pick": p_, "pick_n": pn, "has": h}
                                             for c, x, i, f_, p_, pn, h in rows}
                net = lambda z: (np.nan_to_num(z[2][0], nan=0.5) - 0.5) * z[2][1] + (np.nan_to_num(z[3][0], nan=0.5) - 0.5) * z[3][1]  # noqa: E731
                shown = [z for z in sorted(rows, key=lambda z: -net(z)) if z[6] >= 0.02]
                for c, x, i, f_, p_, pn, h in shown[:VOTES_SHOWN]:
                    say(f"set {k} {r:6} {c:12} right {x[0]:5.1%} | isomer {i[0]:5.1%} (n {i[1]:>4,}) | formula {f_[0]:5.1%} (n {f_[1]:>4,}) | "
                        f"pick {p_:5.1%} (n {pn:>4,}) | has {h:.0%}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("votes")
        say(f"FAILED the section votes: {_where(e)} (the other sections go on)")

    # ---- rerank
    try:
        say.head("rerank: each column as a re-ranker of the merged first 25 (-place + W x z in a block; change on the board against the lists as they are)")
        say("blocks: `iso 2-25` the isomers of the first, the first kept (the notebooks' isomer fusion); `iso 3-25` the first two kept; `all 2-25` / "
            "`all 3-25` every candidate (FR 3-25's way). Lists: every list | weak (no library match of 0.825 or more) | unsure (the first candidate's "
            "chance under 0.5). Each line: the column's best block and W by gold + silver on every list, then the same block on the other lists")
        lib_top = L["lib_top"].to_numpy(np.float64) if "lib_top" in L.columns else np.full(len(L), np.nan)
        weak = ~(lib_top >= STRONG)
        unsure = ~(L["sure"].to_numpy(np.float64) >= 0.5)
        blocks = {"iso 2-25": (1, True), "iso 3-25": (2, True), "all 2-25": (1, False), "all 3-25": (2, False)}
        res["rerank"] = {"weak_lists": float(weak.mean()), "unsure_lists": float(unsure.mean()), "columns": {}}
        say(f"weak lists: {weak.mean():.1%} of all ({', '.join(f'{r} {weak[role == r].mean():.1%}' for r in READ)}); unsure lists: {unsure.mean():.1%}")
        table_rows = []
        for c in votes:
            best = None
            for bname, (keep, iso_) in blocks.items():
                for w_ in WEIGHTS:
                    new = rr(reranked(arr, [c], w_, keep, iso_) + 1) - official
                    g_, s_ = board(new, "gold"), board(new, "silver")
                    res["rerank"]["columns"].setdefault(c, {})[f"{bname}, W {w_:g}"] = {"gold": round(g_, 4), "silver": round(s_, 4)}
                    if best is None or g_ + s_ > best[0]:
                        best = (g_ + s_, bname, w_, new)
            table_rows.append((c, best))
        by_gain = sorted(table_rows, key=lambda z: -z[1][0])
        for c, (tot, bname, w_, new) in (by_gain if len(by_gain) <= RERANK_SHOWN + 6 else by_gain[:RERANK_SHOWN] + by_gain[-6:]):
            cells = [f"{name} " + ", ".join(f"{r} {board(new, r, sel):+.4f}" for r in READ)
                     for name, sel in (("every list", None), ("weak", weak), ("strong", ~weak), ("unsure", unsure), ("sure", ~unsure))]
            say(f"{c:12} {bname}, W {w_:g}: " + " | ".join(cells))
        lead_cols = [c for c, (tot, *_rest) in by_gain if tot > 0][:6]
        if len(lead_cols) >= 2:
            say(f"-- the columns that gain most, two and three together (the mean of their z-scores), iso 2-25 and all 3-25; the best {TOGETHER_SHOWN}")
            res["rerank"]["together"] = {}
            lines_ = []
            for size in (2, 3):
                for combo in combinations(lead_cols, size):
                    for bname in ("iso 2-25", "all 3-25"):
                        keep, iso_ = blocks[bname]
                        got = max(((board(nw := rr(reranked(arr, list(combo), w_, keep, iso_) + 1) - official, "gold"), board(nw, "silver"), w_, nw) for w_ in WEIGHTS),
                                  key=lambda z: z[0] + z[1])
                        res["rerank"]["together"][f"{'+'.join(combo)}, {bname}"] = {"gold": round(got[0], 4), "silver": round(got[1], 4), "w": got[2]}
                        lines_.append((got[0] + got[1], f"{'+'.join(combo):40} {bname}, W {got[2]:g}: gold {got[0]:+.4f}, silver {got[1]:+.4f} | weak gold "
                                                        f"{board(got[3], 'gold', weak):+.4f}, silver {board(got[3], 'silver', weak):+.4f}"))
            for _, text in sorted(lines_, key=lambda z: -z[0])[:TOGETHER_SHOWN]:
                say(text)
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("rerank")
        say(f"FAILED the section rerank: {_where(e)} (the other sections go on)")

    # ---- formula
    try:
        say.head("formula: the formulas of the merged first 25 (the notebooks' formula-consensus overlay)")
        fin = arr["vals"]["final"]
        ok_, hit_, depth_ = arr["ok"], arr["hit"], arr["depth"]
        fcs = arr["fc"]
        with np.errstate(invalid="ignore", over="ignore"):
            chance = np.where(ok_, np.exp(fin - np.max(np.where(ok_, fin, -np.inf), axis=1, keepdims=True)), 0.0)
        new_all, new_keep1 = hit_.copy(), hit_.copy()
        lead_is, mass_is, n_form = np.zeros(len(hit_), bool), np.zeros(len(hit_), bool), np.zeros(len(hit_), np.int64)
        for i in np.flatnonzero(ok_.any(1)):
            k_ = int(ok_[i].sum())
            f_row, c_row = fcs[i, :k_], chance[i, :k_]
            total = {}
            for f_, c_ in zip(f_row.tolist(), c_row.tolist()):
                total[f_] = total.get(f_, 0.0) + c_
            n_form[i] = len(total)
            h_ = int(hit_[i])
            if h_ < 0:
                continue
            lead_is[i] = f_row[h_] == f_row[0] and f_row[h_] >= 0
            mass_is[i] = f_row[h_] == max(total, key=total.get) and f_row[h_] >= 0
            for keep_, into in ((0, new_all), (1, new_keep1)):
                idx_ = list(range(keep_, k_))
                idx_.sort(key=lambda j: (-total[int(f_row[j])] if f_row[j] >= 0 else 0.0, j))
                order_ = list(range(keep_)) + idx_
                into[i] = order_.index(h_)
        listed25 = hit_ >= 0
        res["formula"] = {}
        for r in READ:
            sel = listed25 & (role == r)
            if not sel.any():
                continue
            d_all, d_keep = rr(new_all + 1) - official, rr(new_keep1 + 1) - official
            res["formula"][r] = {"lists": int(sel.sum()), "answer_has_the_firsts_formula": float(lead_is[sel].mean()), "answer_has_the_likeliest_formula": float(mass_is[sel].mean()),
                                 "formulas_a_list": float(np.median(n_form[sel])), "consensus": round(board(d_all, r), 4), "consensus_keep1": round(board(d_keep, r), 4),
                                 "consensus_weak": round(board(d_all, r, weak), 4), "consensus_keep1_weak": round(board(d_keep, r, weak), 4)}
            f_ = res["formula"][r]
            say(f"{r:6} {f_['lists']:,} lists with the answer in the first 25 ({f_['formulas_a_list']:.0f} formulas a list, median): the answer has the first "
                f"candidate's formula in {f_['answer_has_the_firsts_formula']:.1%}, the formula with the largest summed chance in {f_['answer_has_the_likeliest_formula']:.1%} | "
                f"the formulas by their summed chance, inside each the list's order: board {f_['consensus']:+.4f}; the first kept: {f_['consensus_keep1']:+.4f} | "
                f"on the weak lists only: {f_['consensus_weak']:+.4f}, the first kept {f_['consensus_keep1_weak']:+.4f}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("formula")
        say(f"FAILED the section formula: {_where(e)} (the other sections go on)")

    # ---- agree
    try:
        say.head("agree: a same-formula candidate of the places 2-25 that every column named puts above the first takes the first place")
        say("`fired`: lists with such a candidate (the best-placed one is taken); then how often the challenger is the answer, the first was the answer, "
            "neither; and the change on the board. Lists: every list, then the weak ones only")
        sig = [c for c in (*SIGNALS, *[f"v_{n}" for n in (sims or {})]) if c in arr["vals"]]
        res["agree"] = {}
        ok, same, hit = arr["ok"], arr["same"], arr["hit"]
        pos = np.arange(arr["depth"])[None, :]
        combos = [(c,) for c in sig] + [x for size in (2, 3, 4) for x in combinations(sig, size)]
        scored = []
        for combo in combos:
            beat = same & (pos >= 1)
            for c in combo:
                v = arr["vals"][c]
                beat &= np.isfinite(v) & np.isfinite(v[:, :1]) & (v > v[:, :1])
            fired = beat.any(1)
            if fired.sum() < 5:
                continue
            ch = np.argmax(beat, axis=1)
            new = np.where(fired, np.where(hit == ch, 0, np.where((hit >= 0) & (hit < ch), hit + 1, hit)), hit)
            d = rr(new + 1) - official
            row = {"fired": int(fired.sum()), "challenger_right": float((hit[fired] == ch[fired]).mean()), "first_right": float((hit[fired] == 0).mean()),
                   "gold": round(board(d, "gold"), 4), "silver": round(board(d, "silver"), 4),
                   "weak_gold": round(board(d, "gold", weak), 4), "weak_silver": round(board(d, "silver", weak), 4),
                   "weak_fired": int((fired & weak).sum()),
                   "weak_challenger_right": float((hit[fired & weak] == ch[fired & weak]).mean()) if (fired & weak).any() else None}
            res["agree"]["+".join(combo)] = row
            scored.append(("+".join(combo), row))
        shown = [x for x in scored if "+" not in x[0]] + sorted((x for x in scored if "+" in x[0]), key=lambda z: -(z[1]["gold"] + z[1]["silver"]))[:14]
        for name, row in shown:
            say(f"{name:36} fired {row['fired']:>5,}: challenger right {row['challenger_right']:.1%}, the first was right {row['first_right']:.1%} | board gold "
                f"{row['gold']:+.4f}, silver {row['silver']:+.4f} | weak lists: fired {row['weak_fired']:,}, gold {row['weak_gold']:+.4f}, silver {row['weak_silver']:+.4f}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("agree")
        say(f"FAILED the section agree: {_where(e)} (the other sections go on)")

    # ---- library
    try:
        if "lib_best" in a.columns:
            say.head("library: the best library match of a list (the known candidate the reference spectra fit best), by its similarity")
            say("of the lists whose best match is at least that similar: how often that candidate is the answer, how often it is first now, how often the "
                "answer is another candidate of the list; a promotion to the first place gains where `is the answer` is above `first right now`")
            lib = a["lib_best"].to_numpy(np.float64)
            g = a["lid"].to_numpy()
            ok_l = np.isfinite(lib)
            best_row = pd.Series(np.flatnonzero(ok_l), index=g[ok_l]).groupby(level=0).apply(lambda x: x.iloc[np.argmax(lib[x.to_numpy()])])
            br = np.full(len(L), -1, np.int64)
            br[best_row.index.to_numpy()] = best_row.to_numpy()
            has = br >= 0
            b_sim = np.where(has, lib[np.maximum(br, 0)], np.nan)
            b_right = has & y[np.maximum(br, 0)]
            b_first = has & (br == L["first_row"].to_numpy())
            res["library"] = {}
            for r in READ:
                for w in worlds:
                    cells = []
                    for tau in TAUS:
                        sel = (world == w) & (role == r) & (b_sim >= tau)
                        if sel.sum() < 5:
                            continue
                        cell = {"lists": int(sel.sum()), "is_answer": float(b_right[sel].mean()), "is_first": float(b_first[sel].mean()),
                                "first_right": float((place[sel] == 1).mean()), "answer_elsewhere": float(((place[sel] > 0) & ~b_right[sel]).mean())}
                        res["library"][f"{r} {w} {tau}"] = cell
                        cells.append(f">={tau:g}: {cell['lists']:,} lists, is the answer {cell['is_answer']:.0%}, is first now {cell['is_first']:.0%}, "
                                     f"first right now {cell['first_right']:.0%}")
                    if cells:
                        n_w = int(((world == w) & (role == r)).sum())
                        say(f"{r:6} world {w} ({n_w:,} lists): " + " | ".join(cells))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("library")
        say(f"FAILED the section library: {_where(e)} (the other sections go on)")

    # ---- sure
    try:
        say.head("sure: the first candidate's chance in its list and its lead on the second, against how often it is right")
        res["sure"] = {}
        sure = L["sure"].to_numpy(np.float64)
        lead = L["lead"].to_numpy(np.float64)
        for r in READ:
            cells = []
            lo = 0.0
            for hi in (*SURE, 1.0001):
                sel = (role == r) & (sure >= lo) & (sure < hi) & (L["n"].to_numpy() > 0)
                if sel.any():
                    cell = {"lists": int(sel.sum()), "first_right": float((place[sel] == 1).mean()), "answer_2_25": float(((place[sel] > 1) & (place[sel] <= TOP)).mean()),
                            "mean_chance": float(sure[sel].mean())}
                    res["sure"][f"{r} {lo:g}-{min(hi, 1):g}"] = cell
                    cells.append(f"{lo:g}-{min(hi, 1):g}: {cell['lists']:,} lists, right {cell['first_right']:.0%} (says {cell['mean_chance']:.0%}), answer at 2-25 {cell['answer_2_25']:.0%}")
                lo = hi
            say(f"{r:6} chance of the first | " + " | ".join(cells))
            cells = []
            lo = 0.0
            for hi in (0.25, 0.5, 1.0, 2.0, 4.0, np.inf):
                sel = (role == r) & (lead >= lo) & (lead < hi)
                if sel.any():
                    cells.append(f"{lo:g}-{hi:g}: {int(sel.sum()):,} lists, right {(place[sel] == 1).mean():.0%}")
                lo = hi
            say(f"{r:6} lead on the second (log-chance) | " + " | ".join(cells))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("sure")
        say(f"FAILED the section sure: {_where(e)} (the other sections go on)")

    # ---- slices
    try:
        say.head("slices: the lists by what the query looks like (lists, MRR@25 by rows, first, at 2-25, past 25, in no set)")
        res["slices"] = {}

        def cut(name, values, edges, labels):
            v = np.asarray(values, np.float64)
            code = np.where(np.isfinite(v), np.searchsorted(np.asarray(edges, np.float64), v, side="right"), -1)
            for r in READ:
                cells = []
                for i, lab in enumerate(labels):
                    sel = (role == r) & (code == i)
                    if sel.sum() < 10:
                        continue
                    p = place[sel]
                    cell = {"lists": int(sel.sum()), "mrr": float(base[sel].mean()), "first": float((p == 1).mean()), "at_2_25": float(((p > 1) & (p <= TOP)).mean()),
                            "past_25": float((p > TOP).mean()), "none": float((p == 0).mean())}
                    res["slices"][f"{name} {r} {lab}"] = cell
                    cells.append(f"{lab}: {cell['lists']:,}, {cell['mrr']:.3f}, {cell['first']:.0%}, {cell['at_2_25']:.0%}, {cell['past_25']:.0%}, {cell['none']:.0%}")
                if cells:
                    say(f"{name:22} {r:6} | " + " | ".join(cells))

        if "q_nspec" in L.columns:
            cut("spectra of the query", L["q_nspec"], (2, 3, 6), ("1", "2", "3-5", "6+"))
        if "q_peaks" in L.columns:
            qs = np.nanquantile(L["q_peaks"].to_numpy(np.float64), (0.25, 0.5, 0.75)) if L["q_peaks"].notna().any() else (1, 2, 3)
            cut("peaks of the query", L["q_peaks"], qs, tuple(f"quarter {i}" for i in range(1, 5)))
        cut("mass of the query", L["mass"], (200, 300, 400, 500, 700), ("<200", "200-300", "300-400", "400-500", "500-700", "700+"))
        cut("candidates of the list", L["n"], (1, 26, 101, 501, 2001), ("none", "1-25", "26-100", "101-500", "501-2000", "2001+"))
        cut("best library match", np.where(np.isfinite(lib_top), lib_top, 0.0), (0.3, 0.6, STRONG), ("<0.3 or none", "0.3-0.6", f"0.6-{STRONG:g}", f">={STRONG:g}"))
        cut("chance of the first", sure, (0.3, 0.6, 0.9), ("<0.3", "0.3-0.6", "0.6-0.9", ">=0.9"))
        for r in READ:
            cells = []
            for w in worlds:
                sel = (role == r) & (world == w)
                if sel.any():
                    p = place[sel]
                    cells.append(f"{w}: {int(sel.sum()):,}, {base[sel].mean():.3f}, {(p == 1).mean():.0%}, {((p > 1) & (p <= TOP)).mean():.0%}, {(p > TOP).mean():.0%}, {(p == 0).mean():.0%}")
            say(f"{'world':22} {r:6} | " + " | ".join(cells))
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("slices")
        say(f"FAILED the section slices: {_where(e)} (the other sections go on)")

    # ---- unique
    try:
        say.head("unique: the same structure first in several lists of a world (the panel's molecules are distinct, as the test's are)")
        res["unique"] = {}
        fk = L["first_key"].to_numpy(dtype=object)
        for w in worlds:
            sel = (world == w) & pd.notna(fk)
            if not sel.any():
                continue
            cnt = pd.Series(fk[sel]).map(pd.Series(fk[sel]).value_counts()).to_numpy()
            dup = cnt > 1
            pl = place[sel]
            cell = {"lists": int(sel.sum()), "shared_first": float(dup.mean()), "right_if_shared": float((pl[dup] == 1).mean()) if dup.any() else None,
                    "right_if_alone": float((pl[~dup] == 1).mean()) if (~dup).any() else None}
            res["unique"][w] = cell
            say(f"world {w}: {cell['lists']:,} lists, the first structure is also another list's first in {cell['shared_first']:.1%}; the first is right in "
                + (f"{cell['right_if_shared']:.1%}" if dup.any() else "-") + " of those, in " + (f"{cell['right_if_alone']:.1%}" if (~dup).any() else "-") + " of the others")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("unique")
        say(f"FAILED the section unique: {_where(e)} (the other sections go on)")

    # ---- wasted
    try:
        say.head("wasted: places of the first 25 rows taken by a structure the list already holds (the same metric key, another drawing)")
        w25 = wide[wide.groupby("lid", sort=False).cumcount() < TOP].copy()
        w25["metric_key"] = judge.cache.get(w25["smiles"], procs)
        dupe = w25.duplicated(["lid", "metric_key"]) & w25["metric_key"].notna()
        per = dupe.groupby(w25["lid"]).sum()
        res["wasted"] = {"lists": int(len(per)), "lists_with_a_copy": float((per > 0).mean()), "places_a_list": float(per.mean()),
                         "short_lists": float((L["n"].to_numpy() < TOP).mean())}
        say(f"{len(per):,} lists: a copy in the first 25 of {res['wasted']['lists_with_a_copy']:.1%}, {res['wasted']['places_a_list']:.2f} places a list; "
            f"lists with fewer than 25 candidates: {res['wasted']['short_lists']:.1%}")
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("wasted")
        say(f"FAILED the section wasted: {_where(e)} (the other sections go on)")

    # ---- stack
    try:
        say.head("stack: one small re-ranker of the merged first places, out of fold (what a second stage over the merged list pays; the oracle is its ceiling)")
        say("It reads of every candidate: its place, its chance and its gap to the first, its set, its place in its set, the evidence, the table's columns "
            "and the --sim ones, each also against the other first places of its list. `every place`: it may change the first; `first kept`: the places "
            "from 2 on. `gains` and `costs`: the lists it moves the answer up in and down in, apart (September paid a gain 0.34 and charged a cost 1.95). "
            "`bonus B`: the first candidate keeps its place unless another beats its score by B (how sure the stack must be to change the first)")
        res["stack"] = {}
        hit0 = arr["hit"]
        cols = [c for c in (*STACK, *[f"v_{n}" for n in (sims or {})]) if c in m.columns and np.isfinite(m[c].to_numpy(np.float64)).any()]
        v_cols = tuple(f"v_{n}" for n in (sims or {}))

        def told(st, depth, kept=False, bonus=0.0):
            new = stack_places(st, kept, bonus)
            new = np.where((hit0 >= 0) & (hit0 < depth), new, hit0)
            d = rr(new + 1) - official
            moved = st["lists"] & (hit0 >= 0) & (hit0 < depth)
            c = {r: round(board(d, r), 4) for r in READ}
            c.update(worlds={r: {w: round(v, 4) for w, v in board.worlds(d, r).items()} for r in READ},
                     gains={r: round(board(np.maximum(d, 0.0), r), 4) for r in READ}, costs={r: round(board(np.minimum(d, 0.0), r), 4) for r in READ},
                     first_gained=int((moved & (new == 0) & (hit0 != 0)).sum()), first_lost=int((moved & (new != 0) & (hit0 == 0)).sum()))
            return c

        def line(c):
            return " | ".join(f"{r} {c[r]:+.4f} (" + " ".join(f"{w} {v:+.3f}" for w, v in c["worlds"][r].items())
                              + f"; gains {c['gains'][r]:+.4f}, costs {c['costs'][r]:+.4f})" for r in READ) \
                + f" | the answer made first in {c['first_gained']:,} lists, taken from the first place in {c['first_lost']:,}"

        variants = [("every column", (), None, STACK_DEPTHS),
                    ("no documentation", ("docs",), None, (STACK_DEPTHS[-1],)),
                    ("no documentation, no --sim column (what the kernel has)", ("docs", *v_cols), None, (STACK_DEPTHS[-1],)),
                    ("no documentation, no --sim column, trained without gold", ("docs", *v_cols), ("silver", "bronze"), (STACK_DEPTHS[-1],)),
                    ("no documentation, no --sim column, no chance of the list (share, gap, lead, place: the columns alone)",
                     ("docs", *v_cols, "share", "gap", "lead", "place", "first_share", "f_ranker"), None, (STACK_DEPTHS[-1],))]
        for name, without, roles, depths in variants:
            say(f"-- {name}")
            for depth in depths:
                st = stack(m, L, kinds, cols, depth, procs, without=without, roles=roles)
                if st is None:
                    say("the panel has fewer than two folds: nothing to hold out")
                    break
                cell = {"columns": st["columns"][:20], "lists": int(st["lists"].sum()), "every place": told(st, depth), "first kept": told(st, depth, kept=True),
                        "bonus": {f"{b:g}": told(st, depth, bonus=b) for b in STACK_BONUS}}
                say(f"first {depth:>2}, every place: " + line(cell["every place"]))
                say(f"first {depth:>2}, first kept : " + line(cell["first kept"]))
                if depth == depths[-1]:
                    for b, c in cell["bonus"].items():
                        say(f"first {depth:>2}, bonus {b:>3}  : " + line(c))
                say(f"first {depth:>2}, what it reads (share of the gain): " + ", ".join(f"{n} {v:.2f}" for n, v in cell["columns"][:14]))
                res["stack"][f"{name} | {depth}"] = cell
    except Exception as e:  # one section that fails must not take the others with it
        failed.append("stack")
        say(f"FAILED the section stack: {_where(e)} (the other sections go on)")

    keep = [c for c in L.columns if c not in ("ans_row", "first_row")]
    L[keep].to_parquet(out / "errs_lists.parquet", index=False)
    S.drop(columns=["ans_row", "first_row"]).to_parquet(out / "errs_sets.parquet", index=False)
    res["failed"] = failed
    res["seconds"] = round(time.time() - start, 1)
    (out / "errs.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    say(f"done in {res['seconds']:.0f} s: {out / 'errs.json'}, errs_lists.parquet, errs_sets.parquet, errs.txt")
    (out / "errs.txt").write_text("\n".join(say.lines) + "\n")
    return res


def main(argv=None) -> None:
    from casmi26.zero import isosim

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json)")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True, help="the bench's folder (reach.csv, keycache.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=None, help="docs.parquet of casmi26.zero.docs (without it the lists take no documentation)")
    ap.add_argument("--sim", action="append", default=[], help="NAME=FILE:COLUMN or NAME=table:COLUMN, a column no ranker read; may be repeated")
    ap.add_argument("--gate", default=None, help="BY:STRENGTH (columns:0.5, rankers:1, ...): the sets merged by the chain of casmi26.zero.gate, fitted "
                                                 "out of fold, as the kernel's lists chain and chain4 merge them; left out: the constants of rank.json")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--xdocs", type=float, default=None, help="T: the lists as the kernel's step xdocs leaves them (--after xdocs; 3 there)")
    a = ap.parse_args(argv)
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZERRS FAILED: --gate is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1, not {a.gate}")
        chain = (by, float(strength or 1))
    run(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, isosim.parse_sims(a.sim), chain, a.xdocs)


if __name__ == "__main__":
    main()
