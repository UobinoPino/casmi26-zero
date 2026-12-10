"""Why the lists put the wrong candidate first: every wrong first candidate next to the answer, as structures, as
spectra and as votes. A reading of Phase 1's files, with the lists casmi26.zero.errs makes (the same gate, the same
evidence: mass 1, docs 0.2, np 1). No file of Phase 1 changes.

The pairs (the answer against the candidate that stands first in its place):
  list  a list whose answer is listed and not first: the list's first candidate. Its scope says why it is first:
        gate (it comes from another set than the answer), isomer (the answer's set, the answer's formula), formula
        (the answer's set, another formula)
  set   a set that holds the answer and whose ranker alone puts an isomer of it first: that isomer (the mistakes of
        the rankers inside K, P and D, before the gate merges them)
What every pair says:
  kind      what tells the two apart, the first that holds: rings (another number of rings or of aromatic rings),
            skeleton (another Murcko scaffold, the rings the same), substituent (the same scaffold, other functional
            groups by GROUPS), position (the same scaffold and the same groups, at other places); `other formula`
            when the two are not isomers, `unread` when RDKit cannot read one of them
  structure Tanimoto; the same scaffold (exact, generic); the share of the larger molecule the largest common
            substructure covers (MCS, at most MCS_SECONDS a pair); heavy atoms, nitrogen, a sugar ring, the sp3 share
  spectrum  (--cache: the encoder's cache, where the query's spectra are) the query's intensity under the precursor
            that the fragments (casmi26.zero.frag, two cleavages) of both explain, of the answer alone, of the first
            alone, of neither. The spectrum speaks for the answer when the answer alone explains more than the first
            alone, by more than SPEAKS of the intensity
  votes     every column the errs module reads: does it prefer the answer to the first (lower-is-better turned)
  gate      for the scope gate: from which set to which, isomer or not, and the first's documentation, NP-likeness
            and library match against the answer's
What the log says (every line starts with ZISO): pairs, kinds, chemistry, spectrum, votes, gate, crossdocs (the
documentation of a challenger from another set against the first, when the first is right and when it is wrong, and
the board of putting it first: what a gate that compares the documentation across sets could pay). The board of a list
pair is what the list loses (1 - 1/place), as a share of the board (bench.QUOTA), so the kinds of a scope add up to
what errs's loss says of it.

    python -m casmi26.zero.isodiag --rank RANK --folds SPLIT --lanes BENCH --out OUT [--docs docs.parquet]
                                   [--sim NAME=FILE:COLUMN ...] [--gate BY:STRENGTH] [--cache CACHE] [--procs N]
Writes OUT/isodiag.json (every number), isodiag_pairs.parquet (one row per pair) and isodiag.txt (the lines).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("position", "substituent", "skeleton", "rings", "other formula", "unread")
ISOMER_KINDS = KINDS[:4]
SCOPES = ("isomer", "gate", "formula")
GROUPS = {                                   # functional groups, as SMARTS (counts of matches)
    "hydroxyl": "[OX2H][CX4]",
    "phenol": "[OX2H]c",
    "methoxy": "[OX2]([CH3])[#6]",
    "acid": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[#6][CX3](=O)[OX2][#6]",
    "amide": "[CX3](=O)[NX3]",
    "amine": "[NX3;!$(N[CX3]=O);!$(N=*);!$(N#*);!$([N+])]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ether": "[OD2;!$(OC=O)]([#6])[#6]",
    "alkene": "[CX3]=[CX3]",
    "halogen": "[F,Cl,Br,I]",
    "sulfur": "[#16]",
    "phosphorus": "[#15]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
}
SUGARS = ("[OX2;R]1[CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1",       # a pyranose
          "[OX2;R]1[CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1")                       # a furanose
MCS_SECONDS = 2
SPEAKS = 0.02                                # of the query's intensity: less is no word either way
BELOW = 1.5                                  # Da under the precursor, as casmi26.zero.frag.BELOW
COLS_GATE = ("docs", "np", "lib_best", "sc", "enc")
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


class Page:
    """The lines of the report, printed as they come and kept for isodiag.txt."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        line = f"ZISO {text}".rstrip()
        self.lines.append(line)
        print(line, flush=True)

    def head(self, title: str) -> None:
        self(f"== {title}")


# ---- one structure ----------------------------------------------------------------------------------
def _patterns() -> tuple:
    if "patterns" not in _STATE:
        from rdkit import Chem

        _STATE["patterns"] = ({k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}, [Chem.MolFromSmarts(s) for s in SUGARS])
    return _STATE["patterns"]


def facts(smiles: str) -> dict | None:
    """What one structure is: scaffold (exact, generic), rings, aromatic rings, heavy atoms, nitrogen, sugar, sp3
    share, the functional groups' counts. None when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smiles)) if smiles is not None else None
    if m is None:
        return None
    groups, sugars = _patterns()
    try:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        exact = Chem.MolToSmiles(sc) if sc.GetNumAtoms() else ""
        generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)) if sc.GetNumAtoms() else ""
    except Exception:  # noqa: BLE001  (a scaffold RDKit cannot make: the pair is told apart by the rest)
        exact = generic = None
    return {"scaffold": exact, "generic": generic, "rings": int(rdMolDescriptors.CalcNumRings(m)),
            "aromatic": int(rdMolDescriptors.CalcNumAromaticRings(m)), "heavy": int(m.GetNumHeavyAtoms()),
            "nitrogen": int(sum(a.GetAtomicNum() == 7 for a in m.GetAtoms())),
            "sugar": bool(any(m.HasSubstructMatch(p) for p in sugars)), "fsp3": float(rdMolDescriptors.CalcFractionCSP3(m)),
            "groups": tuple(len(m.GetSubstructMatches(p)) for p in groups.values())}


def kind(fa: dict | None, fb: dict | None, isomer: bool) -> str:
    """What tells two structures apart (KINDS), the first that holds."""
    if fa is None or fb is None:
        return "unread"
    if not isomer:
        return "other formula"
    if fa["rings"] != fb["rings"] or fa["aromatic"] != fb["aromatic"]:
        return "rings"
    if fa["scaffold"] is None or fb["scaffold"] is None or fa["scaffold"] != fb["scaffold"]:
        return "skeleton"
    if fa["groups"] != fb["groups"]:
        return "substituent"
    return "position"


def changed_groups(fa: dict | None, fb: dict | None) -> str:
    """The functional groups whose counts differ, the answer's count first ('hydroxyl 2>1, methoxy 0>1')."""
    if fa is None or fb is None:
        return ""
    return ", ".join(f"{g} {x}>{y}" for g, x, y in zip(GROUPS, fa["groups"], fb["groups"]) if x != y)


def mcs_share(pair: tuple) -> float:
    """The share of the larger molecule's heavy atoms the largest common substructure covers (complete rings only)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS

    RDLogger.DisableLog("rdApp.*")
    a, b = (Chem.MolFromSmiles(str(s)) for s in pair)
    if a is None or b is None:
        return float("nan")
    try:
        r = rdFMCS.FindMCS([a, b], timeout=MCS_SECONDS, ringMatchesRingOnly=True, completeRingsOnly=True)
    except Exception:  # noqa: BLE001
        return float("nan")
    return float(r.numAtoms) / max(a.GetNumHeavyAtoms(), b.GetNumHeavyAtoms(), 1)


def _many(fn, items: list, procs: int, chunk: int = 20) -> list:
    if procs > 1 and len(items) > 4 * chunk:
        with Pool(procs) as pool:
            return pool.map(fn, items, chunksize=chunk)
    return [fn(x) for x in items]


# ---- the query's spectra ----------------------------------------------------------------------------
def _spec_start(cache) -> None:
    from casmi26.zero.encoder import Data

    _STATE["data"] = Data(cache)
    _STATE["index"] = {m: i for i, m in enumerate(_STATE["data"].mols["mol"])}


def shares(got: list, spectra: list, ia: int, ib: int) -> np.ndarray:
    """[both, the answer alone, the first alone, neither, peaks]: the query's intensity under the precursor each
    explains, the mean over its spectra (NaN when no spectrum has a peak there)."""
    acc, used, peaks = np.zeros(4), 0, 0
    for k, (mz, it, _, prec) in enumerate(spectra):
        keep = mz < prec - BELOW if np.isfinite(prec) else np.ones(len(mz), bool)
        it = np.maximum(np.asarray(it, np.float64)[keep], 0.0)
        total = it.sum()
        if not len(it) or total <= 0:
            continue
        ea, eb = got[k][ia, keep] > 0, got[k][ib, keep] > 0
        acc += np.array([it[ea & eb].sum(), it[ea & ~eb].sum(), it[~ea & eb].sum(), it[~ea & ~eb].sum()]) / total
        used += 1
        peaks += int(len(it))
    return np.r_[acc / used, peaks] if used else np.r_[np.full(4, np.nan), 0]


def _spec_one(job) -> tuple:
    """One query: (mol, [(pair, shares)], error or None)."""
    from casmi26.zero import frag

    mol, pairs = job
    try:
        data = _STATE["data"]
        i = _STATE["index"].get(mol)
        if i is None:
            return mol, [], "not in the cache"
        rows = data.query_rows(i, frag.MAX_SPEC)
        spectra = frag.spectra_of(data, rows)
        uniq = list(dict.fromkeys(s for _, a, b in pairs for s in (a, b)))
        at = {s: j for j, s in enumerate(uniq)}
        frs = [frag.pieces(s) for s in uniq]
        got = frag.spectrum_codes(frs, spectra)
        out = []
        for p, a, b in pairs:
            v = shares(got, spectra, at[a], at[b])
            if not len(frs[at[a]]) or not len(frs[at[b]]):
                v[:4] = np.nan
            out.append((p, v))
        return mol, out, None
    except Exception as err:  # noqa: BLE001  (a query that breaks loses its own numbers)
        return mol, [], f"{type(err).__name__}: {err}"


def spectra(cache, P: pd.DataFrame, procs: int, start: float) -> tuple[np.ndarray, dict]:
    """[pairs, 5] (both, answer alone, first alone, neither, peaks) of every pair, by its query's spectra."""
    out = np.full((len(P), 5), np.nan)
    jobs = [(m, list(zip(g.index, g["smiles_ans"], g["smiles_first"]))) for m, g in P.groupby("mol", sort=True)]
    errors: dict = {}
    if procs > 1 and len(jobs) > 1:
        with Pool(procs, initializer=_spec_start, initargs=(cache,)) as pool:
            got = pool.imap_unordered(_spec_one, jobs, chunksize=4)
            done = list(got)
    else:
        _spec_start(cache)
        done = [_spec_one(j) for j in jobs]
    for mol, rows, err in done:
        if err:
            errors[str(mol)] = err
        for p, v in rows:
            out[p] = v
    _log(f"the spectra of {len(jobs):,} queries read ({len(errors)} could not be)", start)
    return out, errors


# ---- the pairs --------------------------------------------------------------------------------------
def pairs_of(L: pd.DataFrame, a: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """One row per pair (see the module's text): where, which rows of `a`, why."""
    wrong = L["place"].to_numpy() > 1
    lp = pd.DataFrame({"pair": "list", "lid": np.flatnonzero(wrong), "ans_row": L["ans_row"].to_numpy()[wrong],
                       "first_row": L["first_row"].to_numpy()[wrong], "place": L["place"].to_numpy()[wrong],
                       "set": L["ans_set"].to_numpy(dtype=object)[wrong], "first_set": L["first_set"].to_numpy(dtype=object)[wrong],
                       "isomer": L["first_isomer"].to_numpy(bool)[wrong], "tanimoto": L["first_tanimoto"].to_numpy(np.float64)[wrong],
                       "gap": L["gap"].to_numpy(np.float64)[wrong], "sure": L["sure"].to_numpy(np.float64)[wrong]})
    own = L["first_own_set"].to_numpy(bool)[wrong]
    lp["scope"] = np.where(~own, "gate", np.where(lp["isomer"].to_numpy(bool), "isomer", "formula"))
    bad = (S["place"].to_numpy() > 1) & S["first_isomer"].to_numpy(bool)
    sp = pd.DataFrame({"pair": "set", "lid": S["lid"].to_numpy()[bad], "ans_row": S["ans_row"].to_numpy()[bad],
                       "first_row": S["first_row"].to_numpy()[bad], "place": S["place"].to_numpy()[bad],
                       "set": S["set"].to_numpy(dtype=object)[bad], "first_set": S["set"].to_numpy(dtype=object)[bad],
                       "isomer": True, "tanimoto": S["first_tanimoto"].to_numpy(np.float64)[bad],
                       "gap": S["gap"].to_numpy(np.float64)[bad], "sure": np.nan, "scope": "isomer"})
    P = pd.concat([lp, sp], ignore_index=True)
    for c in ("mol", "world", "role"):
        P[c] = L[c].to_numpy(dtype=object)[P["lid"].to_numpy()]
    smiles = a["smiles"].to_numpy(dtype=object)
    P["smiles_ans"], P["smiles_first"] = smiles[P["ans_row"].to_numpy()], smiles[P["first_row"].to_numpy()]
    return P


def describe(P: pd.DataFrame, procs: int, start: float) -> pd.DataFrame:
    """The structures of every pair: kind, scaffolds, rings, groups, MCS, chemistry of both."""
    uniq = list(pd.unique(np.r_[P["smiles_ans"].to_numpy(dtype=object), P["smiles_first"].to_numpy(dtype=object)]))
    got = dict(zip(uniq, _many(facts, uniq, procs, chunk=200)))
    fa = [got[s] for s in P["smiles_ans"]]
    fb = [got[s] for s in P["smiles_first"]]
    P["kind"] = [kind(x, y, i) for x, y, i in zip(fa, fb, P["isomer"].to_numpy(bool))]
    P["groups_changed"] = [changed_groups(x, y) for x, y in zip(fa, fb)]

    def val(f, key, default=np.nan):
        return [default if x is None else x[key] for x in f]

    P["same_scaffold"] = [x is not None and y is not None and x["scaffold"] is not None and x["scaffold"] == y["scaffold"] for x, y in zip(fa, fb)]
    P["same_generic"] = [x is not None and y is not None and x["generic"] is not None and x["generic"] == y["generic"] for x, y in zip(fa, fb)]
    for side, f in (("ans", fa), ("first", fb)):
        for key in ("rings", "aromatic", "heavy", "nitrogen", "fsp3"):
            P[f"{key}_{side}"] = np.asarray(val(f, key), np.float64)
        P[f"sugar_{side}"] = np.asarray(val(f, "sugar", False), bool)
    _log(f"{len(uniq):,} structures read ({sum(v is None for v in got.values())} unreadable)", start)
    iso = np.flatnonzero(P["isomer"].to_numpy(bool))
    keys = list(dict.fromkeys(zip(P["smiles_ans"].to_numpy(dtype=object)[iso], P["smiles_first"].to_numpy(dtype=object)[iso])))
    m = dict(zip(keys, _many(mcs_share, keys, procs, chunk=8)))
    P["mcs"] = np.nan
    P.loc[iso, "mcs"] = [m[k] for k in zip(P["smiles_ans"].to_numpy(dtype=object)[iso], P["smiles_first"].to_numpy(dtype=object)[iso])]
    _log(f"the largest common substructure of {len(keys):,} isomer pairs (at most {MCS_SECONDS} s each)", start)
    return P


def voted(P: pd.DataFrame, a: pd.DataFrame, votes: list) -> list:
    """For every column: 1 where it prefers the answer to the first, 0 where the first, NaN where it cannot say
    (a tie, a value missing). Written in P as vote_COLUMN."""
    from casmi26.zero import errs

    ia, ib = P["ans_row"].to_numpy(), P["first_row"].to_numpy()
    done = []
    for c in votes:
        if c not in a.columns:
            continue
        v = errs.oriented(c, a[c].to_numpy(np.float64))
        x, y = v[ia], v[ib]
        say = np.isfinite(x) & np.isfinite(y) & (x != y)
        P[f"vote_{c}"] = np.where(say, (x > y).astype(np.float64), np.nan)
        done.append(c)
    return done


# ---- the report -------------------------------------------------------------------------------------
def pct(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.0%}"


def num(x, f: str = ".2f") -> str:
    return "-" if x is None or not np.isfinite(x) else format(x, f)


def blocks(P: pd.DataFrame, roles=("gold", "silver")) -> list[tuple[str, np.ndarray]]:
    """The groups of pairs a section reads: the list pairs by scope and the set pairs by set, by role."""
    out = []
    for r in roles:
        rr = P["role"].to_numpy(dtype=object) == r
        lst = P["pair"].to_numpy(dtype=object) == "list"
        for s in SCOPES:
            sel = rr & lst & (P["scope"].to_numpy(dtype=object) == s)
            if sel.any():
                out.append((f"{r} list {s}", sel))
        for k in sorted(set(P.loc[rr & ~lst, "set"].dropna())):
            sel = rr & ~lst & (P["set"].to_numpy(dtype=object) == k)
            out.append((f"{r} set {k}", sel))
    return out


# ---- the documentation across sets ------------------------------------------------------------------
CROSS_T = (0.0, 1.0, 2.0, 3.0, 5.0)          # docs units (ln deposits + ln(1 + articles)) the challenger must lead by
CROSS_SURE = (1.0, 0.8, 0.6)                 # and the first's chance under this (1: any)


def challengers(L: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """For every list and every set other than its first's: two challengers of the first, `top` (the set's first in
    the merged list) and `docs` (the set's most documented isomer of the first). One row per (list, set, way), with
    the challenger's place in the merged list, its documentation, the first's, and whether it is the answer."""
    from casmi26.zero import errs

    g = a["lid"].to_numpy()
    o, pos, _ = errs.ordered(g, a["final"].to_numpy(np.float64))
    place = np.empty(len(a), np.int64)
    place[o] = pos + 1
    frow = L["first_row"].to_numpy()
    fset = np.where(frow >= 0, a["set"].to_numpy(dtype=object)[np.maximum(frow, 0)], None)
    fform = np.where(frow >= 0, a["formula"].to_numpy(dtype=object)[np.maximum(frow, 0)], None)
    docs = np.nan_to_num(a["docs"].to_numpy(np.float64), nan=-np.inf) if "docs" in a.columns else np.full(len(a), -np.inf)
    d = pd.DataFrame({"lid": g, "set": a["set"].to_numpy(dtype=object), "place": place, "docs": docs, "y": a["y"].to_numpy(bool),
                      "formula": a["formula"].to_numpy(dtype=object), "row": np.arange(len(a))})
    d = d[d["set"].to_numpy(dtype=object) != fset[g]]
    top = d.loc[d.groupby(["lid", "set"], sort=False)["place"].idxmin()].assign(way="top")
    iso = d[(d["formula"].to_numpy(dtype=object) == fform[d["lid"].to_numpy()]) & np.isfinite(d["docs"].to_numpy())]
    best = iso.loc[iso.groupby(["lid", "set"], sort=False)["docs"].idxmax()].assign(way="docs") if len(iso) else iso.assign(way="docs")
    C = pd.concat([top, best], ignore_index=True)
    lid = C["lid"].to_numpy()
    C["first_docs"] = docs[frow[lid]]
    C["first_set"] = fset[lid]
    C["lead"] = C["docs"] - C["first_docs"]               # -inf / NaN where one of the two has no documentation
    C["first_right"] = L["place"].to_numpy()[lid] == 1
    C["role"] = L["role"].to_numpy(dtype=object)[lid]
    return C


def swapped(place: np.ndarray, C: pd.DataFrame, take: np.ndarray) -> np.ndarray:
    """The answer's place in every list once the taken challengers stand first (one challenger a list at most)."""
    new = place.astype(np.int64).copy()
    c = C[take]
    lid, cp, cy = c["lid"].to_numpy(), c["place"].to_numpy(), c["y"].to_numpy(bool)
    old = new[lid]
    new[lid] = np.where(cy, 1, np.where((old > 0) & (old < cp), old + 1, old))
    return new


def cross(L: pd.DataFrame, a: pd.DataFrame, board, say) -> dict:
    """The section crossdocs: how often a challenger from another set is more documented than the first, when the
    first is right and when the challenger is the answer, and the board of putting it first above a lead."""
    from casmi26.zero import errs

    C = challengers(L, a)
    place = L["place"].to_numpy()
    sure = L["sure"].to_numpy(np.float64)
    base = errs.rr(place)
    res: dict = {}
    for way in ("top", "docs"):
        for k in sorted(set(C["set"])):
            c = C[(C["way"] == way) & (C["set"] == k)]
            known = np.isfinite(c["lead"].to_numpy())
            for r in ("gold", "silver"):
                m = (c["role"] == r).to_numpy() & known
                if not m.any():
                    continue
                x = c[m]
                more = x["lead"].to_numpy() > 0
                right, ans = x["first_right"].to_numpy(bool), x["y"].to_numpy(bool)
                d = {"lists": int(m.sum()), "first_right": float(right.mean()), "is_answer": float(ans.mean()),
                     "more_if_first_right": float(more[right].mean()) if right.any() else None,
                     "more_if_answer": float(more[ans].mean()) if ans.any() else None,
                     "more_if_neither": float(more[~right & ~ans].mean()) if (~right & ~ans).any() else None, "rules": {}}
                say(f"{r:6} {way:4} of {k} ({d['lists']:,} lists, docs known for both; the first right {pct(d['first_right'])}, the challenger the answer "
                    f"{pct(d['is_answer'])}): more documented than the first when the first is right {pct(d['more_if_first_right'])}, when it is the "
                    f"answer {pct(d['more_if_answer'])}, when neither {pct(d['more_if_neither'])}")
                cells = []
                for cap in CROSS_SURE:
                    for t in CROSS_T:
                        take = np.zeros(len(C), bool)
                        idx = np.flatnonzero(((C["way"] == way) & (C["set"] == k)).to_numpy())
                        lead = C["lead"].to_numpy()[idx]
                        ok = np.isfinite(lead) & (lead > t) & (sure[C["lid"].to_numpy()[idx]] < cap if cap < 1 else True)
                        take[idx[ok]] = True
                        new = errs.rr(swapped(place, C, take))
                        delta = new - base
                        cell = {"t": t, "sure_under": cap, "changed": int(take.sum()), "board": round(board(delta, r), 4),
                                "gains": round(board(np.maximum(delta, 0), r), 4), "costs": round(board(np.minimum(delta, 0), r), 4)}
                        d["rules"][f"{t:g}|{cap:g}"] = cell
                        cells.append(cell)
                best = max(cells, key=lambda z: z["board"])
                say(f"{r:6} {way:4} of {k}   put it first when it leads by more than T: " + ", ".join(
                    f"T {z['t']:g} {z['board']:+.4f}" for z in cells if z["sure_under"] == 1.0)
                    + f" | best {best['board']:+.4f} (gains {best['gains']:+.4f}, costs {best['costs']:+.4f}, {best['changed']:,} lists) at T "
                      f"{best['t']:g}" + (f", the first's chance under {best['sure_under']:g}" if best["sure_under"] < 1 else ""))
                res[f"{r} {way} {k}"] = d
    return res


def run(rank_dir, folds, lanes, out, docs=None, procs: int = 1, sims=None, chain=None, cache=None, xd: float | None = None) -> dict:
    from casmi26.zero import errs, rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    say = Page()
    a, votes, kinds, found, with_docs, report, told = errs.candidates(rank_dir, docs, procs, sims, start, chain, folds, lanes)
    judge = rank.Judge(folds, lanes, a, procs)
    L, a, S = errs.lists_of(a, judge, kinds, procs)
    xd_said = None
    if xd is not None:                                      # the lists as the kernel's step xdocs leaves them
        a, xd_said = errs.xdocs(L, a, float(xd))
        L, a, S = errs.lists_of(a, judge, kinds, procs)
    board = errs.Board(L, judge.worlds)
    P = pairs_of(L, a, S)
    _log(f"{len(P):,} pairs: {int((P['pair'] == 'list').sum()):,} lists whose first is wrong, {int((P['pair'] == 'set').sum()):,} sets whose ranker "
         "puts an isomer of the answer first", start)
    P = describe(P, procs, start)
    cols = voted(P, a, votes)
    spec_err: dict = {}
    if cache and Path(cache).exists():
        sp, spec_err = spectra(cache, P, procs, start)
        for j, name in enumerate(("spec_both", "spec_ans", "spec_first", "spec_neither", "spec_peaks")):
            P[name] = sp[:, j]
    for c in COLS_GATE:
        if c in a.columns:
            P[f"{c}_ans"] = a[c].to_numpy(np.float64)[P["ans_row"].to_numpy()]
            P[f"{c}_first"] = a[c].to_numpy(np.float64)[P["first_row"].to_numpy()]
    has_spec = "spec_both" in P.columns
    res: dict = {"rank": str(rank_dir), "kinds": kinds, "docs": with_docs, "gate": told, "pairs": int(len(P)), "spectra": bool(has_spec),
                 "spectra_failed": len(spec_err), "xdocs": xd_said}
    place = P["place"].to_numpy(np.float64)
    P["loss"] = np.where(P["pair"] == "list", 1.0 - errs.rr(place), np.nan)

    say.head("pairs: the answer against the candidate first in its place (list: the merged list; set: the ranker of a set alone)")
    say(f"{len(L):,} lists, {len(a):,} candidates, the gate: {told['by']}" + ("" if with_docs else ", NO documentation (docs 0)")
        + ("" if has_spec else ", NO spectra (no --cache: the section spectrum is left out)"))
    if xd_said:
        say(errs.xdocs_line(xd_said))
    res["pairs_by"] = {}
    for r in ("gold", "silver"):
        sel = P["role"].to_numpy(dtype=object) == r
        lst = sel & (P["pair"] == "list").to_numpy()
        lost = {s: board(np.bincount(P["lid"].to_numpy()[lst & (P["scope"] == s).to_numpy()],
                                     weights=P["loss"].to_numpy()[lst & (P["scope"] == s).to_numpy()], minlength=len(L)), r) for s in SCOPES}
        sets = {k: int((sel & (P["pair"] == "set").to_numpy() & (P["set"] == k).to_numpy()).sum()) for k in kinds}
        res["pairs_by"][r] = {"lists": {s: int((lst & (P["scope"] == s).to_numpy()).sum()) for s in SCOPES}, "board": lost, "sets": sets}
        say(f"{r:6} lists whose first is wrong: " + ", ".join(f"{s} {res['pairs_by'][r]['lists'][s]:,} (board {lost[s]:.4f})" for s in SCOPES)
            + " | sets whose ranker puts an isomer first: " + ", ".join(f"{k} {v:,}" for k, v in sets.items()))

    # ---- kinds
    say.head("kinds: what tells the answer from the first (position < substituent < skeleton < rings: the first that holds)")
    res["kinds_of"] = {}
    for name, sel in blocks(P):
        k = P.loc[sel, "kind"].to_numpy(dtype=object)
        n = int(sel.sum())
        d = {x: {"share": float((k == x).mean()), "n": int((k == x).sum())} for x in KINDS if (k == x).any()}
        if name.split()[1] == "list":
            r = name.split()[0]
            for x in d:
                m = sel & (P["kind"].to_numpy(dtype=object) == x)
                d[x]["board"] = round(board(np.bincount(P["lid"].to_numpy()[m], weights=P["loss"].to_numpy()[m], minlength=len(L)), r), 4)
        tan = P.loc[sel, "tanimoto"].to_numpy(np.float64)
        mcs = P.loc[sel, "mcs"].to_numpy(np.float64)
        res["kinds_of"][name] = {"n": n, "kinds": d, "tanimoto_median": float(np.nanmedian(tan)) if np.isfinite(tan).any() else None,
                                 "mcs_median": float(np.nanmedian(mcs)) if np.isfinite(mcs).any() else None,
                                 "same_scaffold": float(P.loc[sel, "same_scaffold"].mean()), "same_generic": float(P.loc[sel, "same_generic"].mean())}
        say(f"{name:19} {n:5,} pairs: " + ", ".join(f"{x} {pct(v['share'])}" + (f" ({v['board']:.4f})" if "board" in v else "") for x, v in d.items())
            + f" | Tanimoto {num(res['kinds_of'][name]['tanimoto_median'])}, MCS {num(res['kinds_of'][name]['mcs_median'])}, "
              f"same scaffold {pct(res['kinds_of'][name]['same_scaffold'])}")
    sub = P[P["kind"] == "substituent"]
    if len(sub):
        swaps = sub["groups_changed"].value_counts().head(12)
        res["substituent_swaps"] = {str(k): int(v) for k, v in swaps.items()}
        say("the groups a substituent isomer changes most (the answer's count > the first's; every scope and role): "
            + "; ".join(f"{k} x{v}" for k, v in swaps.items()))

    # ---- chemistry
    say.head("chemistry: what the answers are where the first is an isomer (lists and sets), against every answer listed")
    res["chemistry"] = {}
    held = L["ans_row"].to_numpy() >= 0
    every = pd.DataFrame({"role": L["role"].to_numpy(dtype=object)[held], "smiles": a["smiles"].to_numpy(dtype=object)[L["ans_row"].to_numpy()[held]]})
    every_facts = dict(zip(pd.unique(every["smiles"]), _many(facts, list(pd.unique(every["smiles"])), procs, chunk=200)))
    for r in ("gold", "silver"):
        f = [every_facts[s] for s in every.loc[every["role"] == r, "smiles"]]
        f = [x for x in f if x is not None]
        if not f:
            continue
        base = {"sugar": float(np.mean([x["sugar"] for x in f])), "nitrogen": float(np.mean([x["nitrogen"] > 0 for x in f])),
                "heavy": float(np.median([x["heavy"] for x in f])), "rings": float(np.median([x["rings"] for x in f]))}
        res["chemistry"][f"{r} every answer listed"] = base
        say(f"{r:6} every answer listed ({len(f):,}): a sugar {pct(base['sugar'])}, nitrogen {pct(base['nitrogen'])}, heavy atoms {base['heavy']:.0f}, "
            f"rings {base['rings']:.0f}")
    for name, sel in blocks(P):
        s = sel & P["isomer"].to_numpy(bool)
        if not s.any():
            continue
        d = {"n": int(s.sum()), "sugar": float(P.loc[s, "sugar_ans"].mean()), "nitrogen": float((P.loc[s, "nitrogen_ans"] > 0).mean()),
             "heavy": float(P.loc[s, "heavy_ans"].median()), "rings": float(P.loc[s, "rings_ans"].median()),
             "sugar_first_only": float((P.loc[s, "sugar_first"] & ~P.loc[s, "sugar_ans"]).mean()),
             "sugar_ans_only": float((~P.loc[s, "sugar_first"] & P.loc[s, "sugar_ans"]).mean())}
        res["chemistry"][name] = d
        say(f"{name:19} {d['n']:5,} isomer pairs: a sugar {pct(d['sugar'])} (the answer alone {pct(d['sugar_ans_only'])}, the first alone "
            f"{pct(d['sugar_first_only'])}), nitrogen {pct(d['nitrogen'])}, heavy atoms {d['heavy']:.0f}, rings {d['rings']:.0f}")

    # ---- spectrum
    if has_spec:
        say.head(f"spectrum: the query's intensity the fragments explain (both | the answer alone | the first alone | neither); the spectrum "
                 f"speaks for the answer when it alone explains {SPEAKS:.0%} more")
        res["spectrum"] = {}
        for name, sel in blocks(P):
            for kd in ("every", *ISOMER_KINDS):
                s = sel & (True if kd == "every" else (P["kind"] == kd).to_numpy()) & np.isfinite(P["spec_both"].to_numpy())
                if s.sum() < (1 if kd == "every" else 5):
                    continue
                q = P.loc[s, ["spec_both", "spec_ans", "spec_first", "spec_neither"]].mean()
                diff = (P.loc[s, "spec_ans"] - P.loc[s, "spec_first"]).to_numpy()
                d = {"n": int(s.sum()), "both": float(q.iloc[0]), "ans": float(q.iloc[1]), "first": float(q.iloc[2]), "neither": float(q.iloc[3]),
                     "for_answer": float((diff > SPEAKS).mean()), "for_first": float((diff < -SPEAKS).mean()), "silent": float((np.abs(diff) <= SPEAKS).mean())}
                res["spectrum"][f"{name} | {kd}"] = d
                say(f"{name:19} {kd:12} {d['n']:5,}: {d['both']:.0%} | {d['ans']:.0%} | {d['first']:.0%} | {d['neither']:.0%} (means) | speaks for "
                    f"the answer {pct(d['for_answer'])}, for the first {pct(d['for_first'])}, silent {pct(d['silent'])}")
        if spec_err:
            say(f"{len(spec_err)} queries could not be read: " + "; ".join(f"{k}: {v}" for k, v in list(spec_err.items())[:3]))

    # ---- votes
    say.head("votes: how often a column prefers the answer to the first (of the pairs where it can say), by kind of isomer")
    res["votes"] = {}
    for name, sel in blocks(P):
        row = {}
        for kd in ("every", *ISOMER_KINDS):
            s = sel & (True if kd == "every" else (P["kind"] == kd).to_numpy())
            if s.sum() < (1 if kd == "every" else 5):
                continue
            row[kd] = {"n": int(s.sum()), **{c: (float(np.nanmean(P.loc[s, f"vote_{c}"])) if P.loc[s, f"vote_{c}"].notna().any() else None) for c in cols}}
            row[kd]["spectrum"] = (float((P.loc[s, "spec_ans"] - P.loc[s, "spec_first"] > SPEAKS).sum() /
                                         max(int((np.abs(P.loc[s, "spec_ans"] - P.loc[s, "spec_first"]) > SPEAKS).sum()), 1))
                                   if has_spec and np.isfinite(P.loc[s, "spec_ans"].to_numpy()).any() else None)
        res["votes"][name] = row
        for kd, d in row.items():
            best = sorted(((c, v) for c, v in d.items() if c not in ("n",) and v is not None), key=lambda x: -x[1])
            say(f"{name:19} {kd:12} {d['n']:5,}: " + ", ".join(f"{c} {pct(v)}" for c, v in best))

    # ---- gate
    say.head("gate: the lists whose first comes from another set than the answer")
    g = P[(P["pair"] == "list") & (P["scope"] == "gate")]
    res["gate_pairs"] = {}
    for r in ("gold", "silver"):
        x = g[g["role"] == r]
        if not len(x):
            continue
        moves = x.groupby(["first_set", "set"]).size().sort_values(ascending=False)
        d = {"n": int(len(x)), "moves": {f"{f}>{s}": int(v) for (f, s), v in moves.items()}, "isomer": float(x["isomer"].mean()),
             "tanimoto": float(x["tanimoto"].median()) if x["tanimoto"].notna().any() else None,
             "gap": float(x["gap"].median()), "sure": float(x["sure"].median())}
        for c in COLS_GATE:
            if f"{c}_first" in x.columns:
                fa, an = x[f"{c}_first"].to_numpy(np.float64), x[f"{c}_ans"].to_numpy(np.float64)
                ok = np.isfinite(fa) & np.isfinite(an)
                if not (np.isfinite(fa).any() or np.isfinite(an).any()):
                    continue                                    # a column these lists do not have (docs 0)
                d[c] = {"first": float(np.nanmedian(fa)) if np.isfinite(fa).any() else None, "answer": float(np.nanmedian(an)) if np.isfinite(an).any() else None,
                        "first_higher": float((fa[ok] > an[ok]).mean()) if ok.any() else None, "known": float(ok.mean())}
        res["gate_pairs"][r] = d
        say(f"{r:6} {d['n']:,} lists: from set > to the answer's set " + ", ".join(f"{k} {v}" for k, v in list(d["moves"].items())[:6])
            + f" | an isomer {pct(d['isomer'])}, Tanimoto {num(d['tanimoto'])}, gap {num(d['gap'])}, the first's chance {num(d['sure'])} (medians)")
        say(f"{r:6} the first against the answer (medians; how often the first's is higher, of the pairs where both have one): "
            + ", ".join(f"{c} {num(d[c]['first'], '.3g')} vs {num(d[c]['answer'], '.3g')} ({pct(d[c]['first_higher'])})" for c in COLS_GATE if c in d))
        for kd in ("every", *ISOMER_KINDS, "other formula"):
            s = (x["kind"] == kd) if kd != "every" else np.ones(len(x), bool)
            if kd != "every" and s.sum() >= 5:
                say(f"{r:6}   {kd:13} {int(s.sum()):4,} ({pct(s.mean())})")

    # ---- crossdocs
    say.head("crossdocs: a challenger from another set (top: the set's first; docs: its most documented isomer of the first) against "
             "the list's first, by the documentation (no documentation in D)")
    try:
        res["crossdocs"] = cross(L, a, board, say) if with_docs else {}
        if not with_docs:
            say("no documentation table: nothing to say")
    except Exception as e:  # a section that breaks must not take the files with it
        from casmi26.zero import errs as _errs

        res["crossdocs_failed"] = _errs._where(e)
        say(f"FAILED the section crossdocs: {res['crossdocs_failed']}")

    P.drop(columns=["ans_row", "first_row"]).to_parquet(out / "isodiag_pairs.parquet", index=False)
    res["seconds"] = round(time.time() - start, 1)
    (out / "isodiag.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    say(f"done in {res['seconds']:.0f} s: {out / 'isodiag.json'}, isodiag_pairs.parquet, isodiag.txt")
    (out / "isodiag.txt").write_text("\n".join(say.lines) + "\n")
    return res


def main(argv=None) -> None:
    from casmi26.zero import isosim

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json)")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True, help="the bench's folder (reach.csv, keycache.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=None, help="docs.parquet of casmi26.zero.docs")
    ap.add_argument("--sim", action="append", default=[], help="NAME=FILE:COLUMN, a column no ranker read, as casmi26.zero.errs")
    ap.add_argument("--gate", default=None, help="BY:STRENGTH, as casmi26.zero.errs (left out: the constants of rank.json)")
    ap.add_argument("--cache", default=None, help="the encoder's cache, where the queries' spectra are (left out: no section spectrum)")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--xdocs", type=float, default=None, help="T: the lists as the kernel's step xdocs leaves them (--after xdocs; 3 there)")
    a = ap.parse_args(argv)
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZISO FAILED: --gate is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1, not {a.gate}")
        chain = (by, float(strength or 1))
    run(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, isosim.parse_sims(a.sim), chain, a.cache, a.xdocs)


if __name__ == "__main__":
    main()
