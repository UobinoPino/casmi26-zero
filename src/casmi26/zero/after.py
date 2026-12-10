"""After the gate: the finished lists ordered again by evidence no ranker reads.

The rankers and the gate judge every molecule alone, by its own spectra, and no column says where a candidate comes
from. Four kinds of evidence are left out by that, and each is a step here (casmi26.zero.infer --after net,uniq or
--after adducts,synth):

  net      the file as a network. Two molecules of the file whose spectra are alike under the modified cosine (the same
           adduct, MATCHES peaks in common or more, EDGE or more; the precursor's own peak is left out, it is alike in
           any two spectra) are likely relatives, so a candidate gains when it resembles what the gate believes of the
           neighbours:
               N = sum over the neighbours of edge^4 x sum over the neighbour's first NEAR candidates of
                   (their probability x their Tanimoto to the candidate)
           A candidate that is the neighbour's very structure counts nothing there: see uniq.
               score += NET_W x (N's z inside the list)
  adducts  which adducts the molecule showed, and which it did not. A structure with a carboxylic acid is seen as
           [M-H]-, a polyol as [M+Na]+ or with formate; a molecule that never showed in negative mode is less likely an
           acid. One LightGBM classifier per adduct of WATCHED is grown here, from the pack's own table, on the
           molecules Enveda measured in the training file (the test's platform): structure -> the adduct was observed.
               L = sum over the watched adducts of ln p when the molecule showed it, ln (1 - p) when it did not
               score += ADDUCT_W x L
  uniq     one structure, one molecule. The molecules of a file are different molecules, so what the gate believes of one
           is evidence about the others: when molecule j holds the structure with probability q, the odds that it is
           molecule i's answer are multiplied by (1 - SAME x q). SAME is below one because two molecules of a file can
           be stereoisomers of one drawing. Two rounds, each from the scores the step found: the second reads what the
           molecules believe after the first, so the one that keeps a structure is not charged for a claim the other
           has given up.
  synth    the training file's synthetic compounds. The test is made of natural products; the set K also holds every
           compound of Enveda's own synthetic library and of the public libraries. A candidate of K that the training
           file holds, that COCONUT does not list, that Enveda did not file as a natural product and whose NP-likeness
           is zero or less goes to the end of the list: from any place when only Enveda's synthetic library measured
           it, from the second place on otherwise.
  swap     the first place by the members' agreement. Each candidate carries what the scorers the rankers read say of
           it on their own: the encoder's fingerprint score (fp), its embedding's cosine (emb), the simulator s and the
           reader X (x). When every one of them rates a candidate further down the list above the first one, and the
           two have the same formula, the scorers agree against the ranker: that candidate goes first and the first one
           second. Only on lists the library does not recognise (no candidate with lib_best of SWAP_LIB or more), the
           nearest such candidate, and at most SWAP_MAX lists of the file, those whose candidate the gate believed most.
  d2       the second place for a derivative. On a list the library does not recognise (no candidate with lib_best of
           D2_LIB or more) the gate's best derivative of a known structure (set D) goes to the second place when it is
           further down; the lists whose derivative the gate believed most, D2_SHARE of those that have one.
  lib      the first place to the library. The candidate the reference spectra match best, when that match is LIB_FROM
           or more and better than the first one's, goes first; when it is LIB_SECOND or more (but under LIB_FROM) it
           goes second and the first stays. A first place the library already matches at LIB_SHIELD or more is a
           shield: nothing moves it. The others keep their order.
  libx     the public notebooks' library overlay, rule for rule: every query spectrum against every reference spectrum of
           its polarity whose precursor is within LIBX_PPM ppm + LIBX_DA Da of its own (the training file's, through
           the pack's cache, and the bank of casmi26.zero.extlib), by the cosine of the square-rooted intensities (peaks
           matched one to one within LIBX_TOL Da, the strongest products first), counted only on LIBX_PEAKS matched
           peaks or more. The structure of the best pair, when its mass is within LIBX_MASS_PPM ppm of the query's
           neutral mass, goes first at LIBX_FROM or more (the first one goes second) and second at LIBX_SECOND or more
           (the first stays), from anywhere in the list or from outside it: it is the one step that adds a structure
           (the list keeps 25). A first place matched at LIBX_SHIELD or more is not moved. lib does the same with the
           entropy similarity the rankers read, on the list's candidates only; libx is their measure, not ours.
  stack    the second stage (casmi26.zero.stack): one small model, fitted on the bench's lists out of fold, orders the
           first 25 places again from what every candidate brings next to the others (its chance and its gap to the first,
           its set, its formula, the columns the rankers read). The first keeps its place unless another beats it by the
           bonus the fit chose. Its files (stack.txt, stack.json) are in the pack, or in the folder --stack names; a stack
           of another Phase 1 is refused. It runs before libx.
  xdocs    the documentation across the sets. The documentation weighs in inside a set (casmi26.zero.evid), never
           between sets: the gate alone says how much of the list K and P take. When the first comes from K and the
           first candidate of P in the list is more documented by more than XDOCS_T (ln deposits + ln(1 + articles))
           and is itself documented XDOCS_POP or more, that candidate goes first and the others move down by one. Only
           the first place; the lists carry the documentation (column docs) only with --docs. On the bench
           (casmi26.zero.isodiag, crossdocs) the answer in P is more documented than a wrong first of K in 85% of the
           gold lists, a right first of K is less documented than P's first in 99%. The two thresholds are the bench's
           (casmi26.zero.xdlab): any lead and 8 or more of its own gains more on the gold than the lead over 3 the step
           began with, and moves no silver list. The public pipeline's own promotion asks other things, and the step
           can ask them too (the constants XDOCS_*; the bench found no use for them, they are off): the spectrum's word
           for the candidate on the scale of the ranker P, as a z-score inside its whole set (XDOCS_Z) or as its chance
           inside its set (XDOCS_P; the lists carry set_z and set_p), and the library's guard: no promotion on a list
           the library recognises (XDOCS_LIB: the strongest match of the list, or the first candidate's own with
           XDOCS_LIB_BY 'first'). XDOCS_OVER names the sets whose first may be passed.
           It runs after stack and before libx.
  promo    the same promotion, learned (casmi26.zero.promo): a small model fitted on the bench's lists out of fold says
           whether a candidate of P among the first places goes over a first of K, from the documentation of the two
           count by count, what each one's ranker said inside its set, the library's match, the NP-likeness, the gap in
           the list; the candidate goes first when the model's chance is the one the fit chose or more. In place of
           xdocs, not with it (named together, xdocs runs first and promo finds a first of P where it moved one). Its
           files (promo.txt, promo.json) are in the pack, or in the folder --promo names; a promotion of another
           Phase 1 is refused. It needs --docs, and --np when the model reads the NP-likeness. Before libx.
  fr325    the public notebooks' FR 3-25 (casmi26.zero.fr325): their FRNet scores how well every candidate's fragment graph
           explains the query's unprocessed peaks, and places 3 to 25 are ordered by -place + 3 x the score's z inside
           the list; places 1 and 2 never move. Their weights, pinned by hash; it runs last, after libx.
  keep1    the first place the gate gave. The evidence weighed in before the cut (mass, documentation, NP-likeness:
           casmi26.zero.evid) may have changed a list's first structure; keep1 gives the first place back to the
           gate's, and no later step that sorts (net, adducts, uniq) or sinks (synth) moves it. Only swap and lib, whose
           very purpose is the first place, still may. The thresholds of lib, keep1 and the guards of swap and d2 are
           the public notebooks' (their rank-1 promotion of direct library hits, the shield, KEEP1, the guards).

No step but libx adds a structure to a list, none takes one away: only the order changes, and a list no step has anything to say
about keeps the gate's order. A candidate's score starts as the logarithm of the probability the gate gave it (the
number the list is ordered by), so a first place the gate is sure of takes strong evidence to move, and
one it was unsure of moves easily. A first place the library recognises (lib_best of FIRM or more) never moves. The steps
run in this order whatever order they are named in: net and adducts add to the score, uniq reads the probabilities the
score then stands for, synth moves places; then swap, d2 and lib move single candidates, lib last. keep1, when named,
runs before all of them.

The ideas are those of the public notebooks of the competition (a network inside the test, an adduct-pattern prior, a
uniqueness constraint, the demotion of the synthetic library, the rank-1 swap by the neural scorers' agreement, an
analogue at the second place, the lock of a library match); the code, the features, the classifiers and the way the
evidence joins the gate's probabilities are written here, and nothing of theirs is read. None of the steps can be
measured on the bench (its molecules are not one file of relatives, and all of them are in the training file): the
board says what each is worth, next to the list without it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = ("keep1", "net", "adducts", "uniq", "synth", "swap", "d2", "lib", "stack", "xdocs", "promo", "libx", "iso", "fr325")       # the order they run in
FLOOR = 1e-12       # the least probability a listed candidate is read with
FIRM = 0.90         # a first place the library recognises this well never moves

TOL = 0.02          # net: the peaks of two spectra match within this many Da, as they are or moved by the precursors' difference
MATCHES = 6         # ... an edge needs this many matched peaks
EDGE = 0.60         # ... and this modified cosine
NEAR = 5            # ... a neighbour speaks through its first candidates
NET_W = 0.3         # ... what one standard deviation of N inside a list is worth, in the score's units (natural logs)
NET_SPECTRA = 3     # ... spectra a molecule brings per adduct (the ones with most peaks)
NET_FAR = 400.0     # ... two precursors further apart than this many Da are not compared
NET_PREC = 1.5      # ... a peak this close under the precursor, or above it, is the precursor: not a fragment
NET_SECONDS = 900.0  # ... the comparisons stop after this long; the edges found until then are used

WATCHED = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")   # adducts: the four the test shows most
ADDUCT_W = 0.5      # ... what the adducts' log-likelihood is worth next to the gate's
ADDUCT_CLIP = 0.02  # ... no classifier is believed beyond 2% or 98%
ADDUCT_MOLS = 60_000  # ... molecules the classifiers are grown on, at most
ADDUCT_MIN = 40     # ... an adduct needs this many molecules with it and without it
NBITS = 1024        # ... the width of the structure's count fingerprint

SAME = 0.8          # uniq: how sure it is that two molecules of a file do not share a structure
ROUNDS = 2

SWAP_COLS = ("fp", "emb", "s", "x")   # swap: the scorers that must all rate the candidate above the first one
SWAP_LIB = 0.825    # ... not on a list with a candidate the library matches this well
SWAP_MAX = 15       # ... at most this many lists of a file
D2_LIB = 0.80       # d2: not on a list with a candidate the library matches this well
D2_SHARE = 0.5      # ... the share of the lists with a derivative whose derivative goes to the second place
LIB_FROM = 0.80     # lib: the library's match that takes the first place
LIB_SECOND = 0.72   # ... one this good (under LIB_FROM) takes the second place
LIB_SHIELD = 0.90   # ... a first place the library matches this well is not moved
LIBX_FROM = 0.80    # libx: the cosine that takes the first place
LIBX_SECOND = 0.72  # ... the one that takes the second place
LIBX_SHIELD = 0.90  # ... a first place matched this well is not moved
LIBX_PEAKS = 4      # ... a pair counts with this many matched peaks or more
LIBX_TOL = 0.015    # ... Da, two peaks match within this
# xdocs: the lead and the candidate's own documentation are the bench's choice (casmi26.zero.xdlab on e6s3x, 27,002 cells):
# with a lead over 0 and 8 or more of its own the gold gains 0.0345 (84 lists moved, 83 of them right now) and no silver
# list moves; the lead over 3 alone gained 0.0285 and moved 7 silver lists, 4 of them right before. The library's guard
# and the ranker's word inside P took right promotions away at every threshold and saved none: they stay off.
XDOCS_T = 0.0       # xdocs: the documentation (ln deposits + ln(1 + articles)) PubChem's candidate must lead the first by (None: not asked)
XDOCS_OVER = ("K",)  # ... the sets whose first candidate may be passed (("K", "D"): a derivative's too)
XDOCS_POP = 8.0     # ... the candidate's own documentation, this or more (None: not asked); 8 is about 150 deposits and 20 articles
XDOCS_Z = None      # ... its score by the ranker P as a z-score inside its whole set, this or more (None: not asked)
XDOCS_P = None      # ... its chance inside its set P by the ranker alone, this or more (None: not asked)
XDOCS_LIB = None    # ... no promotion on a list the library matches this well (None: no guard)
XDOCS_LIB_BY = "top"  # ... "top": the strongest match among the list's candidates; "first": the first candidate's own
LIBX_PPM, LIBX_DA = 10.0, 0.002    # ... a reference is compared when its precursor is this near the query's
LIBX_MASS_PPM = 15.0               # ... the structure's mass against the query's neutral mass
LIBX_KEEP = 25                     # ... the list's length after a structure came in


def _say(text: str, start: float | None) -> None:
    print(f"[{time.time() - start:7.1f}s] {text}" if start is not None else text, flush=True)


# ---- the lists as the steps hold them --------------------------------------------------------------------------------
class State:
    """Every molecule's list: the structures in the gate's order, their keys, the score (the log of the gate's
    probability, to which the steps add), what the library says of each, the set each comes from."""

    def __init__(self, lists: dict, final: str = "final"):
        """final: the column the lists are ordered by, the logarithm of the probability the gate gave each candidate."""
        self.ids = sorted(lists)
        self.smiles, self.key, self.key14, self.score, self.lib, self.kind, self.mass = {}, {}, {}, {}, {}, {}, {}
        self.cols: dict = {}          # swap: what each scorer of SWAP_COLS says of each candidate (NaN: nothing)
        self.gate_first: dict = {}    # keep1: True for the candidate the gate put first (column gate_first; else the first row)
        for i in self.ids:
            g = lists[i]
            s = g[final].to_numpy(np.float64) if final in g else np.full(len(g), np.nan)
            if not np.isfinite(s).all() or (len(s) > 1 and (np.diff(s) > 1e-9).any()) or (len(s) and s.max() > 1e-9):
                s = -np.log(np.arange(1, len(g) + 1, dtype=np.float64)) - 1.0   # not a list by its log-probabilities: its places speak
            p = np.exp(s)
            self.smiles[i] = g["smiles"].astype(object).tolist()
            self.key[i] = g["metric_key"].astype(object).tolist()
            self.key14[i] = g["key14"].astype(object).tolist() if "key14" in g else [None] * len(g)
            self.score[i] = np.maximum(s, np.log(FLOOR))
            self.mass[i] = float(np.clip(p.sum(), FLOOR, 1.0))           # what the gate gave the listed candidates together
            self.lib[i] = g["lib_best"].to_numpy(np.float64) if "lib_best" in g else np.full(len(g), np.nan)
            self.kind[i] = g["set"].astype(object).tolist() if "set" in g else ["K"] * len(g)
            self.cols[i] = {c: g[c].to_numpy(np.float64) if c in g else np.full(len(g), np.nan) for c in SWAP_COLS}
            self.gate_first[i] = (g["gate_first"].to_numpy(bool) if "gate_first" in g else np.arange(len(g)) == 0)
        self.order = {i: np.arange(len(self.smiles[i])) for i in self.ids}      # the list now, as places of the first list
        self.fixed = {i: bool(len(self.lib[i]) and np.isfinite(self.lib[i][0]) and self.lib[i][0] >= FIRM) for i in self.ids}

    def prob(self, i: int) -> np.ndarray:
        """The probabilities the scores stand for: the listed candidates share what the gate gave them together."""
        s = self.score[i]
        if not len(s):
            return s
        e = np.exp(s - s.max())
        return self.mass[i] * e / e.sum()

    def sort(self, i: int) -> bool:
        """Order the list by its scores (ties keep their places); a first place the library recognises stays. True when
        the list changed."""
        old = self.order[i]
        if len(old) < 2:
            return False
        rest = old[1:] if self.fixed[i] else old
        new = rest[np.argsort(-self.score[i][rest], kind="stable")]
        new = np.concatenate([old[:1], new]) if self.fixed[i] else new
        self.order[i] = new
        return bool((new != old).any())

    def sort_all(self) -> dict:
        firsts = {i: self.order[i][0] for i in self.ids if len(self.order[i])}
        changed = sum(self.sort(i) for i in self.ids)
        return {"lists_changed": int(changed), "firsts_changed": int(sum(self.order[i][0] != f for i, f in firsts.items()))}


# ---- net -------------------------------------------------------------------------------------------------------------
def modified_cosine(a: tuple, b: tuple, shift: float, tol: float = TOL) -> tuple[float, int]:
    """(score, matched peaks) of two spectra given as (m/z ascending, weights of unit length): every peak of a may
    pair with one peak of b at its own m/z or at its m/z plus shift (b's precursor minus a's); the pairs are taken from
    the largest product down, each peak once."""
    ma, wa = a
    mb, wb = b
    if not len(ma) or not len(mb):
        return 0.0, 0
    d = mb[None, :] - ma[:, None]
    ok = (np.abs(d) <= tol) | (np.abs(d - shift) <= tol)
    ia, ib = np.nonzero(ok)
    if not len(ia):
        return 0.0, 0
    prod = wa[ia] * wb[ib]
    used_a, used_b = np.zeros(len(ma), bool), np.zeros(len(mb), bool)
    total, n = 0.0, 0
    for k in np.argsort(-prod, kind="stable"):
        i, j = ia[k], ib[k]
        if prod[k] <= 0:
            break
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = used_b[j] = True
        total += float(prod[k])
        n += 1
    return total, n


def _vector(store, row: int):
    """The spectrum as the comparison reads it: its fragments' m/z ascending, the square roots of their heights at unit
    length. None when it has none."""
    lo, hi = int(store.off[row]), int(store.off[row + 1])
    mz = np.asarray(store.mz[lo:hi], np.float64)
    w = np.sqrt(np.maximum(np.asarray(store.it[lo:hi], np.float64), 0.0))
    keep = mz < float(store.row_prec[row]) - NET_PREC
    mz, w = mz[keep], w[keep]
    norm = float(np.linalg.norm(w))
    if not len(mz) or norm <= 0:
        return None
    order = np.argsort(mz, kind="stable")
    return mz[order], w[order] / norm


def edges(store, ids: list, n_adducts: int, seconds: float = NET_SECONDS) -> tuple[dict, dict]:
    """{(i, j): the best modified cosine of two spectra of molecules i < j with the same adduct}, for the pairs that reach
    MATCHES and EDGE, and what was compared."""
    began = time.time()
    by_adduct: dict = {}
    for i in ids:
        rows = store.rows_of(i)
        for a in np.unique(store.row_adduct[rows]) if len(rows) else []:
            if a >= n_adducts:
                continue
            mine = rows[store.row_adduct[rows] == a]
            lens = store.off[mine + 1] - store.off[mine]
            for r in mine[np.argsort(-lens, kind="stable")][:NET_SPECTRA]:
                v = _vector(store, int(r))
                if v is not None and len(v[0]) >= MATCHES:
                    by_adduct.setdefault(int(a), []).append((i, float(store.row_prec[r]), v))
    out: dict = {}
    pairs, left = 0, 0
    for a in sorted(by_adduct, key=lambda a: len(by_adduct[a])):          # the small adducts first: they are done whatever the time
        entries = sorted(by_adduct[a], key=lambda t: t[1])
        prec = np.array([t[1] for t in entries])
        stop = np.searchsorted(prec, prec + NET_FAR, side="right")
        for x in range(len(entries)):
            if time.time() - began > seconds:
                left += sum(int(stop[y]) - y - 1 for y in range(x, len(entries)))
                break
            i, pi, vi = entries[x]
            for y in range(x + 1, int(stop[x])):
                j, pj, vj = entries[y]
                if i == j:
                    continue
                pairs += 1
                score, n = modified_cosine(vi, vj, pj - pi)
                if n >= MATCHES and score >= EDGE:
                    k = (i, j) if i < j else (j, i)
                    if score > out.get(k, 0.0):
                        out[k] = min(float(score), 1.0)
    return out, {"pairs": int(pairs), "pairs_left": int(left), "spectra": int(sum(len(v) for v in by_adduct.values())),
                 "seconds": round(time.time() - began, 1)}


def _fingerprints(smiles: list) -> list:
    """RDKit's Morgan fingerprint (radius 2, 2048 bits) of every SMILES; None where it cannot be read."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        try:
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            out.append(gen.GetFingerprint(mol) if mol is not None else None)
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def net(state: State, store, n_adducts: int, failed: list | None = None, seconds: float = NET_SECONDS, weight: float | None = None) -> dict:
    """weight: what one standard deviation of N inside a list is worth (None: NET_W)."""
    from rdkit import DataStructs

    worth = NET_W if weight is None else float(weight)

    found, info = edges(store, state.ids, n_adducts, seconds)
    near: dict = {}
    for (i, j), w in found.items():
        near.setdefault(i, []).append((j, w))
        near.setdefault(j, []).append((i, w))
    fps = {i: _fingerprints(state.smiles[i]) for i in set(near) | {j for v in near.values() for j, _ in v}}
    probs = {j: state.prob(j) for j in fps}                              # every molecule speaks as the gate left it
    firsts = {j: state.order[j][:NEAR].copy() for j in fps}
    gain: dict = {}
    for i, neighbours in near.items():
        try:
            mine, keys = fps[i], state.key[i]
            if len(mine) < 2:
                continue
            total = np.zeros(len(mine))
            for j, w in neighbours:
                for c in firsts[j]:
                    other = fps[j][c]
                    if other is None:
                        continue
                    sim = np.array([0.0 if f is None or keys[k] == state.key[j][c] else DataStructs.TanimotoSimilarity(f, other)
                                    for k, f in enumerate(mine)])
                    total += (w ** 4) * float(probs[j][c]) * sim
            sd = float(total.std())
            if sd > 1e-9:
                gain[i] = worth * (total - total.mean()) / sd
        except Exception as err:  # noqa: BLE001
            if failed is None:
                raise
            failed.append((i, "after: net", f"{type(err).__name__}: {err}"))
    for i, add in gain.items():
        state.score[i] = state.score[i] + add
    spoke = len(gain)
    moved = state.sort_all()
    degree = np.array([len(v) for v in near.values()]) if near else np.zeros(0)
    return {**info, "edges": int(len(found)), "molecules_with_a_neighbour": int(len(near)), "molecules_moved_by_it": int(spoke),
            "neighbours_median": float(np.median(degree)) if len(degree) else 0.0, "weight": worth, **moved}


# ---- adducts -----------------------------------------------------------------------------------------------------------
GROUPS = {   # the groups that decide how a molecule takes or loses a charge, counted
    "carboxylic_acid": "[CX3](=O)[OX2H1,OX1-]",
    "phenol": "[OX2H1]c",
    "alcohol": "[OX2H1][CX4]",
    "enol": "[OX2H1][CX3]=[CX3]",
    "primary_amine": "[NX3;H2;!$(NC=[O,S,N])][#6]",
    "secondary_amine": "[NX3;H1;!$(NC=[O,S,N])]([#6])[#6]",
    "tertiary_amine": "[NX3;H0;!$(NC=[O,S,N])]([#6])([#6])[#6]",
    "aromatic_n": "[nX2]",
    "ring_nh": "[nX3;H1]",
    "amide": "[NX3][CX3]=[OX1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "lactone": "[#6][CX3;R](=O)[OX2;R][#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ether": "[OD2]([#6])[#6]",
    "acetal": "[CX4]([OX2])[OX2]",
    "sulfate_or_sulfonate": "[SX4](=O)(=O)[OX2,OX1-]",
    "phosphate": "[PX4](=O)[OX2,OX1-]",
    "nitro": "[N+](=O)[O-]",
    "halogen": "[F,Cl,Br,I]",
    "fixed_charge_n": "[NX4+,nX3+]",
    "amidine_or_guanidine": "[NX3][CX3]=[NX2]",
    "sulfur": "[SX2]",
    "enone": "[CX3]=[CX3][CX3]=O",
}
N_DESC = 13
WIDTH = NBITS + len(GROUPS) + N_DESC
_PATTERNS: list = []


def features(smiles: str) -> np.ndarray | None:
    """What the adduct classifiers read of a structure: its Morgan count fingerprint (radius 2, NBITS wide), how often it
    holds each group of GROUPS, and thirteen numbers of its size and polarity. None when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

    if not _PATTERNS:
        RDLogger.DisableLog("rdApp.*")
        _PATTERNS.append(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS))
        _PATTERNS.extend(Chem.MolFromSmarts(s) for s in GROUPS.values())
    try:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        if mol is None or not mol.GetNumAtoms():
            return None
        out = np.zeros(WIDTH, np.float32)
        out[:NBITS] = np.minimum(_PATTERNS[0].GetCountFingerprintAsNumPy(mol), 255)
        for k, patt in enumerate(_PATTERNS[1:]):
            out[NBITS + k] = len(mol.GetSubstructMatches(patt, maxMatches=64))
        symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        out[NBITS + len(GROUPS):] = [
            mol.GetNumHeavyAtoms(), Descriptors.ExactMolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
            Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol), rdMolDescriptors.CalcFractionCSP3(mol),
            symbols.count("O"), symbols.count("N"), sum(a.GetFormalCharge() for a in mol.GetAtoms())]
        return out if np.isfinite(out).all() else None
    except Exception:  # noqa: BLE001
        return None


def _features_chunk(chunk: list) -> tuple[np.ndarray, np.ndarray]:
    rows = [features(s) for s in chunk]
    ok = np.array([r is not None for r in rows], bool)
    return ok, np.stack([r for r in rows if r is not None]) if ok.any() else np.zeros((0, WIDTH), np.float32)


def features_many(smiles: list, procs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(which SMILES could be read, the features of those), on procs cores."""
    chunks = [smiles[k : k + 500] for k in range(0, len(smiles), 500)]
    parts = None
    if procs > 1 and len(chunks) > 1:
        try:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(min(procs, len(chunks))) as pool:
                parts = pool.map(_features_chunk, chunks)
        except Exception:  # noqa: BLE001
            parts = None                                                # one core does the same work
    if parts is None:
        parts = [_features_chunk(c) for c in chunks]
    if not parts:
        return np.zeros(0, bool), np.zeros((0, WIDTH), np.float32)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def adduct_table(pack: Path) -> tuple[pd.DataFrame, list]:
    """Per molecule Enveda measured in the training file (the pack's rows.parquet and mols.parquet): its structure and,
    for each of the pack's adducts, whether one of Enveda's spectra of it has that adduct. And the adducts' names."""
    pack = Path(pack)
    root = pack / "lib" if (pack / "lib" / "meta.json").exists() else pack
    meta = json.loads((root / "meta.json").read_text())
    libs, names = list(meta["libs"]), list(meta["adducts"])
    rows = pd.read_parquet(root / "rows.parquet", columns=["mol", "lib", "adduct"])
    ours = np.array([str(x).lower().startswith("enveda") for x in libs] + [False], bool)
    rows = rows[ours[np.clip(rows["lib"].to_numpy(np.int64), -1, len(libs) - 1)]]
    mols = pd.read_parquet(root / "mols.parquet", columns=["parent"])
    seen = np.zeros((len(mols), len(names)), bool)
    seen[rows["mol"].to_numpy(np.int64), rows["adduct"].to_numpy(np.int64)] = True
    have = np.flatnonzero(seen.any(axis=1) & mols["parent"].notna().to_numpy())
    out = pd.DataFrame({"smiles": mols["parent"].to_numpy(dtype=object)[have]})
    for k, name in enumerate(names):
        out[name] = seen[have, k]
    return out, names


def grow(pack: Path, procs: int = 1, start: float | None = None, seed: int = 0) -> tuple[dict, dict]:
    """The classifiers of the watched adducts ({adduct: booster}) and what they were grown on."""
    import lightgbm as lgb

    table, _ = adduct_table(pack)
    if len(table) > ADDUCT_MOLS:
        table = table.sample(ADDUCT_MOLS, random_state=seed).reset_index(drop=True)
    ok, x = features_many(table["smiles"].tolist(), procs)
    table = table[ok].reset_index(drop=True)
    _say(f"after adducts: {len(table):,} molecules Enveda measured, {x.shape[1]} numbers of each", start)
    rng = np.random.default_rng(seed)
    held = rng.random(len(table)) < 0.1                                  # read once, to say how well each classifier tells
    models, info = {}, {"molecules": int(len(table)), "adducts": {}}
    for name in WATCHED:
        if name not in table:
            continue
        y = table[name].to_numpy(bool)
        note = {"share": round(float(y.mean()), 4) if len(y) else 0.0}
        if min(int(y[~held].sum()), int((~y[~held]).sum())) < ADDUCT_MIN:
            info["adducts"][name] = {**note, "left_out": "too few molecules with it or without it"}
            continue
        booster = lgb.train({"objective": "binary", "learning_rate": 0.06, "num_leaves": 31, "min_data_in_leaf": 20, "feature_fraction": 0.3,
                             "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 63, "verbosity": -1, "seed": seed,
                             "num_threads": max(1, procs), "deterministic": True, "force_row_wise": True},
                            lgb.Dataset(x[~held], label=y[~held].astype(np.float32)), num_boost_round=250)
        if held.any() and 0 < y[held].sum() < held.sum():
            p = booster.predict(x[held], num_threads=max(1, procs))
            rank = pd.Series(p).rank().to_numpy()
            pos = y[held]
            note["auc"] = round(float((rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())), 4)
        models[name] = booster
        info["adducts"][name] = note
    return models, info


def adducts(state: State, store, pack: Path, names: list, procs: int = 1, failed: list | None = None, start: float | None = None,
            models: dict | None = None) -> dict:
    """names: the adducts as the store's codes number them (casmi26.zero.encdata.ADDUCTS)."""
    info: dict = {}
    if models is None:
        models, info = grow(pack, procs, start)
    if not models:
        return {**info, "watched": [], "lists_changed": 0, "firsts_changed": 0, "molecules_read": 0}
    code = {name: names.index(name) for name in models if name in names}
    every = sorted({s for i in state.ids for s in state.smiles[i]})
    ok, x = features_many(every, procs)
    at = {s: k for k, s in enumerate(np.array(every, dtype=object)[ok])}
    logp, lognot = {}, {}
    for name, booster in models.items():
        p = np.clip(booster.predict(x, num_threads=max(1, procs)), ADDUCT_CLIP, 1.0 - ADDUCT_CLIP) if len(x) else np.zeros(0)
        logp[name], lognot[name] = np.log(p), np.log1p(-p)
    read, shown = 0, {name: 0 for name in code}
    for i in state.ids:
        try:
            rows = store.rows_of(i)
            if not len(rows) or len(state.smiles[i]) < 2:
                continue
            mine = set(store.row_adduct[rows].tolist())
            where = np.array([at.get(s, -1) for s in state.smiles[i]])
            got = where >= 0
            if not got.any():
                continue
            like = np.zeros(len(where))
            for name, c in code.items():
                has = c in mine
                shown[name] += int(has)
                like[got] += (logp if has else lognot)[name][where[got]]
            like[~got] = like[got].mean()                                # a structure that cannot be read: no evidence either way
            state.score[i] = state.score[i] + ADDUCT_W * like
            read += 1
        except Exception as err:  # noqa: BLE001
            if failed is None:
                raise
            failed.append((i, "after: adducts", f"{type(err).__name__}: {err}"))
    moved = state.sort_all()
    return {**info, "watched": list(code), "molecules_read": int(read), "shown": shown, "weight": ADDUCT_W, **moved}


# ---- uniq --------------------------------------------------------------------------------------------------------------
def uniq(state: State, rounds: int = ROUNDS) -> dict:
    held0 = None
    firsts = {i: state.order[i][0] for i in state.ids if len(state.order[i])}
    base = {i: state.score[i].copy() for i in state.ids}                 # every round charges these, by the beliefs of the round before
    for _ in range(rounds):
        probs = {i: state.prob(i) for i in state.ids}
        claims: dict = {}
        for i in state.ids:
            for k, key in enumerate(state.key[i]):
                if key is not None:
                    claims.setdefault(key, []).append((i, k, float(probs[i][k])))
        shared = {key: v for key, v in claims.items() if len({i for i, _, _ in v}) > 1}
        if held0 is None:
            held0 = (len(shared), sum(1 for key, v in shared.items()
                                      if sum(1 for i, k, _ in v if state.order[i][0] == k) > 1))
        if not shared:
            break
        new = {i: s.copy() for i, s in base.items()}
        for key, v in shared.items():
            lose = np.log1p(-SAME * np.clip(np.array([p for _, _, p in v]), 0.0, 1.0 - 1e-9))
            total = lose.sum()
            for (i, k, _), mine in zip(v, lose):
                new[i][k] += total - mine                               # the odds, by what the others believe of the same structure
        for i in state.ids:
            state.score[i] = new[i]
        state.sort_all()
    return {"structures_in_several_lists": int(held0[0]) if held0 else 0, "first_in_several_lists": int(held0[1]) if held0 else 0,
            "same": SAME, "rounds": rounds,
            "firsts_changed": int(sum(state.order[i][0] != f for i, f in firsts.items()))}


# ---- synth -------------------------------------------------------------------------------------------------------------
def synthetic(pack: Path) -> dict:
    """{InChIKey first block: 'A' or 'B'} for the training file's molecules that read as synthetic: not in COCONUT, not
    among Enveda's natural-product examples, NP-likeness zero or less. A: measured only by Enveda's other libraries
    (its synthetic library); B: measured by a public library too. A block the file holds under several structures is
    synthetic only when all of them are, and A only when all of them are A."""
    m = pd.read_parquet(Path(pack) / "molecules.parquet", columns=["inchikey14", "libs", "np_score", "in_coconut"])
    libs = m["libs"].fillna("").astype(str).str.lower()
    natural = (m["in_coconut"].fillna(False).astype(bool) | (m["np_score"].fillna(-9.0) > 0) | libs.str.contains("enveda-np")).to_numpy()
    parts = [[x for x in s.split(";") if x] for s in libs]
    only_enveda = np.array([bool(p) and all(x.startswith("enveda") for x in p) for p in parts], bool)
    by = pd.DataFrame({"key": m["inchikey14"].to_numpy(dtype=object), "natural": natural, "a": only_enveda}).groupby("key").agg(
        natural=("natural", "any"), a=("a", "all"))
    by = by[~by["natural"]]
    return {key: ("A" if a else "B") for key, a in zip(by.index, by["a"])}


def synth(state: State, pack: Path, table: dict | None = None) -> dict:
    table = synthetic(pack) if table is None else table
    sunk = {"A": 0, "B": 0}
    lists_changed = firsts = 0
    for i in state.ids:
        order = state.order[i]
        if len(order) < 2:
            continue
        tiers = [table.get(state.key14[i][c]) if state.kind[i][c] == "K" else None for c in order]
        down = np.array([t == "A" or (t == "B" and place > 0) for place, t in enumerate(tiers)], bool)
        if state.fixed[i]:
            down[0] = False                                             # the library recognises the first structure: it stays
        if not down.any() or down.all():
            continue
        for place in np.flatnonzero(down):
            sunk[tiers[place]] += 1
        new = np.concatenate([order[~down], order[down]])
        firsts += int(new[0] != order[0])
        lists_changed += int((new != order).any())
        state.order[i] = new
    return {"synthetic_in_the_file": int(len(table)), "sunk_only_enveda": int(sunk["A"]), "sunk_public": int(sunk["B"]),
            "lists_changed": int(lists_changed), "firsts_changed": int(firsts)}


# ---- swap, d2, lib: single candidates moved -----------------------------------------------------------------------------
def _move(state: State, i: int, at: int, to: int) -> None:
    """The candidate at place `at` of list i goes to place `to`; the others keep their order."""
    order = list(state.order[i])
    c = order.pop(at)
    order.insert(to, c)
    state.order[i] = np.array(order, dtype=state.order[i].dtype)


def _lib_max(state: State, i: int) -> float:
    lib = state.lib[i]
    return float(np.nanmax(lib)) if len(lib) and np.isfinite(lib).any() else float("nan")


def _formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def swap(state: State, cols=SWAP_COLS, lib_from: float = SWAP_LIB, most: int = SWAP_MAX) -> dict:
    """The first place to the nearest candidate of the same formula that every scorer of cols rates above it (the first
    one goes second), on the lists without a library match of lib_from or more; at most `most` lists, those whose
    candidate the gate believed most."""
    found = []                                         # (the gate's chance of the candidate, list, place)
    read = 0
    for i in state.ids:
        order = state.order[i]
        if len(order) < 2:
            continue
        top = _lib_max(state, i)
        if np.isfinite(top) and top >= lib_from:
            continue
        read += 1
        lead = order[0]
        have = [state.cols[i][c] for c in cols]
        if not all(np.isfinite(v[lead]) for v in have):
            continue
        formula = _formula(state.smiles[i][lead])
        if formula is None:
            continue
        prob = state.prob(i)
        for place in range(1, len(order)):
            c = order[place]
            if all(np.isfinite(v[c]) and v[c] > v[lead] for v in have) and _formula(state.smiles[i][c]) == formula:
                found.append((float(prob[c]), i, place))
                break
    found.sort(key=lambda x: -x[0])
    for _, i, place in found[:most]:
        _move(state, i, place, 0)
    return {"read": int(read), "agreed": int(len(found)), "moved": int(min(len(found), most)), "most": int(most),
            "lib": lib_from, "scorers": list(cols), "firsts_changed": int(min(len(found), most)),
            "lists_changed": int(min(len(found), most))}


def d2(state: State, lib_from: float = D2_LIB, share: float = D2_SHARE) -> dict:
    """The gate's best derivative to the second place, on the lists without a library match of lib_from or more: the
    share of the lists with a derivative whose derivative the gate believed most (those already first or second count
    among them and stay)."""
    found = []                                         # (the gate's chance of the derivative, list, place)
    for i in state.ids:
        order = state.order[i]
        top = _lib_max(state, i)
        if len(order) < 3 or (np.isfinite(top) and top >= lib_from):
            continue
        places = [p for p in range(len(order)) if state.kind[i][order[p]] == "D"]
        if places:
            found.append((float(state.prob(i)[order[places[0]]]), i, places[0]))
    found.sort(key=lambda x: -x[0])
    take = int(np.ceil(share * len(found)))
    moved = 0
    for _, i, place in found[:take]:
        if place >= 2:
            _move(state, i, place, 1)
            moved += 1
    return {"with_a_derivative": int(len(found)), "taken": int(take), "lib": lib_from, "share": share,
            "lists_changed": int(moved), "firsts_changed": 0}


def lib(state: State, start: float = LIB_FROM, second: float = LIB_SECOND, shield: float = LIB_SHIELD) -> dict:
    """The candidate the library matches best goes first when that match is `start` or more and beats the first one's,
    second when it is `second` or more; a first place matched at `shield` or more is not moved."""
    over, moved, seconds, shielded, kinds = 0, 0, 0, 0, {}
    for i in state.ids:
        order = state.order[i]
        if not len(order):
            continue
        lib_now = state.lib[i][order]
        known = np.where(np.isfinite(lib_now), lib_now, -np.inf)
        place = int(np.argmax(known))
        if known[place] < second:
            continue
        over += 1
        if known[0] >= shield:
            shielded += 1
            continue
        if known[place] >= start:
            if place > 0 and known[place] > known[0]:
                kinds[state.kind[i][order[0]]] = kinds.get(state.kind[i][order[0]], 0) + 1
                _move(state, i, place, 0)
                moved += 1
        elif place >= 2:
            _move(state, i, place, 1)
            seconds += 1
    return {"over": int(over), "start": start, "second": second, "shield": shield, "shielded": int(shielded),
            "seconds": int(seconds), "lists_changed": int(moved + seconds), "firsts_changed": int(moved),
            "first_was": dict(sorted(kinds.items()))}


def keep1(state: State) -> dict:
    """The gate's first structure back to the first place, and the first place of every list held for the steps that
    sort or sink."""
    moved, lost = 0, 0
    for i in state.ids:
        order = state.order[i]
        if not len(order):
            continue
        mine = np.flatnonzero(state.gate_first[i][order])
        if not len(mine):
            lost += 1                                  # the gate's first is not in the list the evidence left
        elif mine[0] > 0:
            _move(state, i, int(mine[0]), 0)
            moved += 1
        state.fixed[i] = True
    return {"lists": int(len(state.ids)), "firsts_changed": int(moved), "lists_changed": int(moved), "not_in_the_list": int(lost)}


def mark_gate_first(lists: dict, bare: dict | None) -> dict:
    """The lists with the column gate_first: True for the structure (metric key) the list without the evidence (bare,
    the gate's) has first; without bare, the list's own first row."""
    out = {}
    for i, g in lists.items():
        b = (bare or {}).get(i)
        if b is not None and len(b) and "metric_key" in g:
            flag = (g["metric_key"].to_numpy(dtype=object) == b["metric_key"].iloc[0])
        else:
            flag = np.arange(len(g)) == 0
        out[i] = g.assign(gate_first=flag)
    return out


# ---- libx: the public notebooks' library overlay --------------------------------------------------------------------------
def cosine(qm, qi, rm, ri, tol: float = LIBX_TOL) -> tuple[float, int]:
    """(the cosine of the square-rooted intensities, the peaks matched): pairs within tol, one to one, the strongest
    products first."""
    qm, qi, rm, ri = (np.asarray(x, np.float64) for x in (qm, qi, rm, ri))
    q, r = qi > 0, ri > 0
    qm, qi, rm, ri = qm[q], qi[q], rm[r], ri[r]
    if not len(qm) or not len(rm):
        return 0.0, 0
    o = np.argsort(rm, kind="stable")
    rm, ri = rm[o], ri[o]
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa, ra = qa / (np.linalg.norm(qa) + 1e-12), ra / (np.linalg.norm(ra) + 1e-12)
    lo, hi = np.searchsorted(rm, qm - tol, "left"), np.searchsorted(rm, qm + tol, "right")
    n = hi - lo
    if not n.sum():
        return 0.0, 0
    qi_idx = np.repeat(np.arange(len(qm)), n)
    rj_idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    prod = qa[qi_idx] * ra[rj_idx]
    used_q, used_r, total, k = set(), set(), 0.0, 0
    for x in np.lexsort((rj_idx, qi_idx, -prod)):
        a, b = int(qi_idx[x]), int(rj_idx[x])
        if a in used_q or b in used_r:
            continue
        used_q.add(a); used_r.add(b)
        total += float(prod[x]); k += 1
    return total, k


class Refs:
    """Reference spectra of both polarities sorted by precursor, from several sources. A source: (off, mz, it) of its
    spectra, per spectrum its precursor, polarity and structure, per structure its SMILES and mass."""

    def __init__(self, sources: list):
        self.sources = sources
        parts = []
        for s, src in enumerate(sources):
            prec = np.asarray(src["prec"], np.float64)
            parts.append(pd.DataFrame({"src": s, "row": np.arange(len(prec)), "prec": prec,
                                       "pol": np.asarray(src["pol"], np.int8), "mol": np.asarray(src["mol"], np.int64)}))
        t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["src", "row", "prec", "pol", "mol"])
        t = t[np.isfinite(t["prec"].to_numpy(np.float64))]
        self.n = int(len(t))
        self.by_pol = {}
        for p in (-1, 1):
            g = t[(t["pol"] == p) | (t["pol"] == 0)].sort_values("prec", kind="stable")
            self.by_pol[p] = tuple(g[c].to_numpy() for c in ("prec", "src", "row", "mol"))

    def near(self, pol: int, prec: float) -> tuple:
        precs, src, row, mol = self.by_pol[1 if pol >= 0 else -1]
        tol = prec * LIBX_PPM * 1e-6 + LIBX_DA
        a, b = np.searchsorted(precs, prec - tol, "left"), np.searchsorted(precs, prec + tol, "right")
        return src[a:b], row[a:b], mol[a:b]

    def peaks(self, s: int, r: int) -> tuple:
        src = self.sources[s]
        lo, hi = int(src["off"][r]), int(src["off"][r + 1])
        return np.asarray(src["mz"][lo:hi], np.float64), np.asarray(src["it"][lo:hi], np.float64)

    def structure(self, s: int, m: int) -> tuple:
        src = self.sources[s]
        return str(src["smiles"][m]), float(src["mass"][m])


def refs_of(pack, extlib=None) -> Refs:
    """The references of the kernel: the training file's spectra (the pack's cache) and the bank's, when there is one."""
    from casmi26.zero.encoder import Data

    pack = Path(pack)
    d = Data(pack / "lib" if (pack / "lib" / "meta.json").exists() else pack)
    pol = pd.read_parquet(Path(d.cache) / "rows.parquet", columns=["pol"])["pol"].to_numpy(np.int8)
    sources = [{"off": d.off, "mz": d.mz, "it": d.it, "prec": d.row_prec, "pol": pol, "mol": d.row_mol,
                "smiles": d.mols["parent"].astype(object).to_numpy(), "mass": d.mol_mass}]
    if extlib is not None and (Path(extlib) / "ext_meta.json").exists():
        from casmi26.zero.extlib import ExtData

        e = ExtData(extlib)
        prec = pd.read_parquet(Path(extlib) / "ext_rows.parquet", columns=["precursor"])["precursor"].to_numpy(np.float64)
        sources.append({"off": e.off, "mz": e.mz, "it": e.it, "prec": prec, "pol": e.row_pol, "mol": e.row_mol,
                        "smiles": e.mols["smiles"].astype(object).to_numpy(), "mass": e.mols["mass"].to_numpy(np.float64)})
    return Refs(sources)


def _with(g: pd.DataFrame, place: int, smiles: str, key: str, at: int) -> pd.DataFrame:
    """The list with the structure at place `at`: moved there when it is in the list (place >= 0), else put there."""
    rows = list(range(len(g)))
    if place >= 0:
        rows.pop(place)
        rows.insert(at, place)
        return g.iloc[rows]
    new = pd.DataFrame([{c: np.nan for c in g.columns}]).astype(object)
    new.loc[0, "smiles"], new.loc[0, "metric_key"] = smiles, key
    if "set" in g:
        new.loc[0, "set"] = "L"
    if "key14" in g:
        new.loc[0, "key14"] = None
    out = pd.concat([g.iloc[:at].astype(object), new, g.iloc[at:].astype(object)], ignore_index=True)
    return out.iloc[:LIBX_KEEP]


def libx(lists: dict, store, refs: Refs, key_of=None) -> tuple[dict, dict]:
    """The public notebooks' library overlay on the finished lists ({molecule: frame}): the frames, and what it did."""
    if key_of is None:
        from casmi26.metric import metric_key as key_of
    began = time.time()
    keys_cache: dict = {}

    def key(smiles):
        if smiles not in keys_cache:
            try:
                keys_cache[smiles] = key_of(smiles)
            except Exception:  # noqa: BLE001
                keys_cache[smiles] = None
        return keys_cache[smiles]

    out = dict(lists)
    c = {"lists": len(lists), "with_a_match": 0, "shielded": 0, "mass_rejected": 0, "hits": 0, "first_already": 0, "moved_first": 0,
         "put_first": 0, "tier2_hits": 0, "second_already": 0, "moved_second": 0, "put_second": 0, "pairs": 0}
    row_mass = getattr(store, "row_mass", None)
    row_pol = getattr(store, "row_pol", None)
    for i, g in lists.items():
        rows = store.rows_of(i) if store is not None else []
        if not len(g) or not len(rows):
            continue
        best: dict = {}                               # (source, structure) -> (cosine, the query's neutral mass)
        for r in rows:
            r = int(r)
            prec = float(store.row_prec[r])
            pol = int(row_pol[r]) if row_pol is not None else 1
            lo, hi = int(store.off[r]), int(store.off[r + 1])
            qm, qi = np.asarray(store.mz[lo:hi], np.float64), np.asarray(store.it[lo:hi], np.float64)
            q_nm = float(row_mass[r]) if row_mass is not None and np.isfinite(row_mass[r]) else prec - (1.007276 if pol >= 0 else -1.007276)
            src, ref_rows, mols = refs.near(pol, prec)
            for s, rr, m in zip(src, ref_rows, mols):
                rm, ri = refs.peaks(int(s), int(rr))
                if len(rm) < 3:
                    continue
                cos, k = cosine(qm, qi, rm, ri)
                c["pairs"] += 1
                if k >= LIBX_PEAKS and cos > best.get((int(s), int(m)), (-1.0, 0.0))[0]:
                    best[(int(s), int(m))] = (cos, q_nm)
        if not best:
            continue
        listed = g["metric_key"].astype(object).tolist()
        first_cos = max((v[0] for (s, m), v in best.items() if v[0] >= LIBX_SHIELD and key(refs.structure(s, m)[0]) == listed[0]), default=0.0)
        top = max(best.items(), key=lambda kv: kv[1][0])
        (s, m), (cos, q_nm) = top
        if cos < LIBX_SECOND:
            continue
        c["with_a_match"] += 1
        if first_cos >= LIBX_SHIELD:
            c["shielded"] += 1
            continue
        smiles, mass = refs.structure(s, m)
        if q_nm > 0 and np.isfinite(mass) and abs(mass - q_nm) / q_nm > LIBX_MASS_PPM * 1e-6:
            c["mass_rejected"] += 1
            continue
        k = key(smiles)
        if k is None:
            continue
        place = listed.index(k) if k in listed else -1
        if cos >= LIBX_FROM:
            c["hits"] += 1
            if place == 0:
                c["first_already"] += 1
            else:
                out[i] = _with(g, place, smiles, k, 0)
                c["moved_first" if place > 0 else "put_first"] += 1
        else:
            c["tier2_hits"] += 1
            if place in (0, 1):
                c["second_already"] += 1
            elif len(g) >= 1:
                out[i] = _with(g, place, smiles, k, 1)
                c["moved_second" if place > 1 else "put_second"] += 1
    c["refs"] = refs.n
    c["seconds"] = round(time.time() - began, 1)
    c["firsts_changed"] = c["moved_first"] + c["put_first"]
    c["lists_changed"] = c["firsts_changed"] + c["moved_second"] + c["put_second"]
    return out, c


# ---- all of them -------------------------------------------------------------------------------------------------------
def parse(text) -> tuple:
    """The steps named in 'net,uniq' (or a list), in the order they run. An unknown name is an error."""
    names = [x.strip() for x in (text.split(",") if isinstance(text, str) else list(text or [])) if x and x.strip()]
    wrong = [x for x in names if x not in STEPS]
    if wrong:
        raise ValueError(f"--after names steps among {', '.join(STEPS)}, not {wrong}")
    return tuple(s for s in STEPS if s in names)


def check_net_w(net_w, steps) -> float | None:
    """The weight asked for the step net: None when none was (the step then takes NET_W). An error when it is not a
    weight, or when the steps do not hold net."""
    if net_w is None or float(net_w) == 0.0:
        return None
    net_w = float(net_w)
    if not np.isfinite(net_w) or net_w < 0:
        raise ValueError(f"--net-w is the weight of the step net, above 0, not {net_w}")
    if "net" not in parse(steps):
        raise ValueError("--net-w is the weight of the step net: --after does not name it")
    return net_w


def inside_marks(group: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every candidate's score inside its own set (`group`: one number per set), two ways: as a z-score over the whole
    set (0 in a set of one candidate or of one value) and as its chance by the set's softmax. A score that is not a
    number has neither."""
    _, g = np.unique(np.asarray(group), return_inverse=True)
    sc = np.asarray(sc, np.float64)
    ok = np.isfinite(sc)
    n = int(g.max()) + 1 if len(g) else 0
    v = np.where(ok, sc, 0.0)
    cnt = np.maximum(np.bincount(g[ok], minlength=n).astype(np.float64), 1.0)
    mean = np.bincount(g[ok], v[ok], minlength=n) / cnt
    sd = np.sqrt(np.bincount(g[ok], (v[ok] - mean[g[ok]]) ** 2, minlength=n) / cnt)
    wide = sd[g] > 1e-8
    z = np.where(ok, np.where(wide, (v - mean[g]) / np.where(wide, sd[g], 1.0), 0.0), np.nan)
    top = np.full(n, -np.inf)
    np.maximum.at(top, g[ok], v[ok])
    e = np.where(ok, np.exp(v - np.where(np.isfinite(top[g]), top[g], 0.0)), 0.0)
    total = np.bincount(g, e, minlength=n)
    return z, np.where(ok, e / np.maximum(total[g], 1e-300), np.nan)


def xdocs(lists: dict, t: float | None = XDOCS_T, pop: float | None = None, z: float | None = None, p: float | None = None,
          lib: float | None = None, lib_by: str = "top", over=("K",)) -> tuple[dict, dict]:
    """P's first candidate goes first in a list whose first comes from a set of `over` when every condition asked holds:
    it is more documented than the first by more than t; its own documentation is pop or more; its z-score inside its
    whole set (the lists' column set_z) is z or more; its chance inside its set (set_p) is p or more; and the library
    does not recognise the list (no match of lib or more: the strongest of the list, or the first candidate's own with
    lib_by 'first'). None: not asked; one of t, pop, z, p must be."""
    if t is None and pop is None and z is None and p is None:
        raise ValueError("xdocs asks nothing of PubChem's candidate: one of XDOCS_T, XDOCS_POP, XDOCS_Z, XDOCS_P must be set")
    if lib_by not in ("top", "first"):
        raise ValueError(f"XDOCS_LIB_BY is 'top' or 'first', not {lib_by!r}")
    over = tuple(over)
    out, firsts, with_p, moved, leads = {}, 0, 0, 0, []
    short = {"lead": 0, "pop": 0, "spectrum": 0, "library": 0}             # the lists each condition stopped, in this order
    for i, g in lists.items():
        out[i] = g
        if not len(g) or "set" not in g or g["set"].iloc[0] not in over:
            continue
        if "docs" not in g:
            raise ValueError("the lists carry no documentation: xdocs needs --docs")
        firsts += 1
        at = np.flatnonzero(g["set"].to_numpy(dtype=object) == "P")
        if not len(at):
            continue
        with_p += 1
        c = int(at[0])
        d = g["docs"].to_numpy(np.float64)
        lead = d[c] - d[0]
        if t is not None and not (np.isfinite(lead) and lead > t):
            short["lead"] += 1
            continue
        if pop is not None and not (np.isfinite(d[c]) and d[c] >= pop):
            short["pop"] += 1
            continue
        for name, least in (("set_z", z), ("set_p", p)):
            if least is not None and name not in g:
                raise ValueError(f"the lists carry no {name}: the step's condition on the ranker's score needs it (casmi26.zero.infer writes it)")
        said = [float(g[name].to_numpy(np.float64)[c]) for name, least in (("set_z", z), ("set_p", p)) if least is not None]
        asked = [least for least in (z, p) if least is not None]
        if any(not (np.isfinite(v) and v >= least) for v, least in zip(said, asked)):
            short["spectrum"] += 1
            continue
        if lib is not None:
            m = np.nan_to_num(g["lib_best"].to_numpy(np.float64), nan=0.0) if "lib_best" in g else np.zeros(len(g))
            if (m[0] if lib_by == "first" else m.max()) >= lib:
                short["library"] += 1
                continue
        out[i] = g.iloc[np.r_[c, np.delete(np.arange(len(g)), c)]]
        moved += 1
        if np.isfinite(lead):
            leads.append(float(lead))
    return out, {"t": t, "pop": pop, "z": z, "p": p, "lib": lib, "lib_by": lib_by, "over": list(over), "lists": int(len(lists)),
                 "first_of_k": int(firsts), "with_p": int(with_p), "moved": int(moved), "short": short,
                 "lead_median": float(np.median(leads)) if leads else None}


def apply(steps, lists: dict, store, pack, adduct_names: list, n_adducts: int, final: str = "final", procs: int = 1,
          failed: list | None = None, start: float | None = None, on_error=None, net_w: float | None = None,
          extlib=None, refs: Refs | None = None, fr=None, test=None, scorer=None, iso=None, iso_w: float | None = None,
          stack=None, promo=None) -> tuple[dict, dict]:
    """The lists ({molecule: frame in the gate's order}) through the steps named: the same frames with their rows in the new
    order, and what each step did. A step that breaks as a whole leaves the lists as they were before it and is named in
    the second value (on_error(step, err) is called; with none, the error is raised). net_w: the weight of the step net
    (None or 0: NET_W). libx reads the pack's cache and the bank of extlib (refs: references already read) and runs last,
    on the frames the other steps left; fr325 after it reads the files of casmi26.zero.fr325 in fr and the query file test
    (scorer: one already made). iso, after libx and before fr325: the isomers of a list's first, from the place 2 on,
    ordered again by the similarity of the simulators named (casmi26.zero.isosim: 'glacier', 'glacier+s', ...; the lists
    carry their columns) with the weight iso_w (None or 0: casmi26.zero.isosim.SHIP_W). stack, before libx: the first
    places through the model of the folder `stack` (None: the pack's own; casmi26.zero.stack). promo, after xdocs: the
    learned promotion of the folder `promo` (None: the pack's own; casmi26.zero.promo)."""
    steps = parse(steps)
    net_w = check_net_w(net_w, steps)
    state = State(lists, final)
    first0 = {i: (state.key[i][0] if state.key[i] else None) for i in state.ids}
    info: dict = {"steps": list(steps), "failed_steps": []}
    for step in steps:
        if step in ("stack", "xdocs", "promo", "libx", "iso", "fr325"):
            continue
        keep = ({i: s.copy() for i, s in state.score.items()}, {i: o.copy() for i, o in state.order.items()})
        try:
            if step == "net":
                info[step] = net(state, store, n_adducts, failed, weight=net_w)
            elif step == "adducts":
                info[step] = adducts(state, store, Path(pack), adduct_names, procs, failed, start)
            elif step == "uniq":
                info[step] = uniq(state)
            elif step == "synth":
                info[step] = synth(state, Path(pack))
            elif step == "swap":
                info[step] = swap(state)
            elif step == "d2":
                info[step] = d2(state)
            elif step == "keep1":
                info[step] = keep1(state)
            else:
                info[step] = lib(state)
            _say(f"after {step}: done", start)
        except Exception as err:  # noqa: BLE001
            state.score, state.order = keep
            info["failed_steps"].append(step)
            info[step] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error(step, err)
    out = {i: lists[i].iloc[state.order[i]] for i in state.ids}
    if "stack" in steps:
        from casmi26.zero import stack as zstack

        try:
            mark = None
            if pack is not None and (Path(pack) / "rank.json").exists():
                from casmi26.zero import gate as zgate

                mark = zgate.mark(json.loads((Path(pack) / "rank.json").read_text()))
            out, info["stack"] = zstack.rerank(out, stack if stack is not None else pack, mark, procs)
            _say("after stack: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("stack")
            info["stack"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("stack", err)
    if "xdocs" in steps:
        try:
            out, info["xdocs"] = xdocs(out, XDOCS_T, XDOCS_POP, XDOCS_Z, XDOCS_P, XDOCS_LIB, XDOCS_LIB_BY, XDOCS_OVER)
            _say("after xdocs: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("xdocs")
            info["xdocs"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("xdocs", err)
    if "promo" in steps:
        from casmi26.zero import promo as zpromo

        try:
            mark = None
            if pack is not None and (Path(pack) / "rank.json").exists():
                from casmi26.zero import gate as zgate

                mark = zgate.mark(json.loads((Path(pack) / "rank.json").read_text()))
            out, info["promo"] = zpromo.apply(out, promo if promo is not None else pack, mark, procs)
            _say("after promo: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("promo")
            info["promo"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("promo", err)
    if "libx" in steps:
        try:
            out, info["libx"] = libx(out, store, refs if refs is not None else refs_of(pack, extlib))
            _say("after libx: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("libx")
            info["libx"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("libx", err)
    if "iso" in steps:
        from casmi26.zero import isosim as ziso

        try:
            out, info["iso"] = ziso.rerank(out, [ziso.column_of(x) for x in ziso.sources(iso)], float(iso_w or ziso.SHIP_W))
            info["iso"]["sources"] = list(ziso.sources(iso))
            _say("after iso: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("iso")
            info["iso"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("iso", err)
    if "fr325" in steps:
        from casmi26.zero import fr325 as zfr

        try:
            sc = scorer if scorer is not None else zfr.Scorer(fr, test)
            out, info["fr325"] = zfr.rerank(out, store.molecules, sc)
            _say("after fr325: done", start)
        except Exception as err:  # noqa: BLE001
            info["failed_steps"].append("fr325")
            info["fr325"] = {"error": f"{type(err).__name__}: {err}"}
            if on_error is None:
                raise
            on_error("fr325", err)
    info["lists"] = int(len(state.ids))
    info["lists_changed"] = int(sum(out[i]["metric_key"].tolist() != lists[i]["metric_key"].tolist() for i in state.ids))
    info["firsts_changed"] = int(sum(1 for i in state.ids if len(out[i]) and out[i]["metric_key"].iloc[0] != first0[i]))
    return out, info


def lines(info: dict) -> list[str]:
    """What the steps did, for the log (ZINFER after ...)."""
    out = []
    for step in info.get("steps", []):
        d = info.get(step) or {}
        if "error" in d:
            out.append(f"ZINFER after {step}: FAILED ({d['error'][:200]}): the lists are as they were before it")
        elif step == "net":
            out.append(f"ZINFER after net: {d['spectra']:,} spectra, {d['pairs']:,} pairs compared in {d['seconds']:.0f} s"
                       + (f" ({d['pairs_left']:,} left for lack of time)" if d.get("pairs_left") else "")
                       + f"; {d['edges']:,} edges (modified cosine of {EDGE} or more on {MATCHES} peaks or more), {d['molecules_with_a_neighbour']:,} "
                       f"molecules have a neighbour (median {d['neighbours_median']:.0f}); weight {d['weight']:g}: {d['lists_changed']:,} lists changed, "
                       f"{d['firsts_changed']:,} first places")
        elif step == "adducts":
            told = ", ".join(f"{name} {v.get('share', 0):.0%}" + (f" AUC {v['auc']:.2f}" if "auc" in v else " LEFT OUT" if "left_out" in v else "")
                             for name, v in (d.get("adducts") or {}).items())
            out.append(f"ZINFER after adducts: classifiers grown on {d.get('molecules', 0):,} molecules Enveda measured (observed for: {told or 'none'}); "
                       f"{d['molecules_read']:,} lists read with {len(d['watched'])} adducts at weight {d.get('weight', ADDUCT_W)}: "
                       f"{d['lists_changed']:,} lists changed, {d['firsts_changed']:,} first places")
        elif step == "uniq":
            out.append(f"ZINFER after uniq: {d['structures_in_several_lists']:,} structures are in more than one list, {d['first_in_several_lists']:,} "
                       f"are first in more than one; another molecule's belief counts at {d['same']}: {d['firsts_changed']:,} first places changed")
        elif step == "swap":
            out.append(f"ZINFER after swap: {d['read']:,} lists without a library match of {d['lib']:g} or more; on {d['agreed']:,} of them "
                       f"{', '.join(d['scorers'])} all rate a candidate of the same formula above the first: {d['moved']:,} first places "
                       f"changed (at most {d['most']})")
        elif step == "d2":
            out.append(f"ZINFER after d2: {d['with_a_derivative']:,} lists without a library match of {d['lib']:g} or more have a derivative; "
                       f"the {d['taken']:,} whose derivative the gate believed most take it second: {d['lists_changed']:,} lists changed")
        elif step == "lib":
            was = ", ".join(f"{k} {v}" for k, v in d["first_was"].items())
            out.append(f"ZINFER after lib: {d['over']:,} lists have a library match of {d['second']:g} or more, {d['shielded']:,} of them "
                       f"with a first place matched at {d['shield']:g} or more (shield); the match went first in {d['firsts_changed']:,} "
                       f"(of {d['start']:g} or more" + (f"; the first was of {was}" if was else "") + f"), second in {d['seconds']:,}")
        elif step == "libx":
            out.append(f"ZINFER after libx: {d['refs']:,} reference spectra, {d['pairs']:,} pairs in {d['seconds']:.0f} s; {d['with_a_match']:,} lists "
                       f"with a match of {LIBX_SECOND:g} or more ({d['shielded']:,} shielded, {d['mass_rejected']:,} off in mass); "
                       f"{d['hits']:,} of {LIBX_FROM:g} or more: {d['moved_first']:,} moved first, {d['put_first']:,} put first, {d['first_already']:,} "
                       f"already first; {d['tier2_hits']:,} of {LIBX_SECOND:g} to {LIBX_FROM:g}: {d['moved_second']:,} moved second, "
                       f"{d['put_second']:,} put second, {d['second_already']:,} already first or second")
        elif step == "stack":
            from casmi26.zero import stack as zstack

            out.append(zstack.lines(d))
        elif step == "promo":
            from casmi26.zero import promo as zpromo

            out.append(zpromo.lines(d))
        elif step == "xdocs":
            asks = ([f"more documented by more than {d['t']:g}"] if d.get("t") is not None else []) + [
                f"{what} {d[k]:g} or more" for k, what in (("pop", "its own documentation"), ("z", "its z-score in its set"), ("p", "its chance in its set"))
                if d.get(k) is not None] + ([f"no library match of {d['lib']:g} or more ({d.get('lib_by', 'top')})"] if d.get("lib") is not None else [])
            short = d.get("short") or {}
            out.append(f"ZINFER after xdocs: {d['first_of_k']:,} of {d['lists']:,} lists have a first of {' or '.join(d.get('over') or ['K'])}, "
                       f"{d['with_p']:,} of them a candidate of P; P's first {', '.join(asks)} went first in {d['moved']:,}"
                       + (f" (its lead, median {d['lead_median']:.1f})" if d["lead_median"] is not None else "")
                       + ("; stopped by " + ", ".join(f"the {k} {v:,}" for k, v in short.items() if v) if any(short.values()) else ""))
        elif step == "iso":
            out.append(f"ZINFER after iso: {'+'.join(d['sources'])} (W {d['weight']:g}, the isomers of the first from the place {d['keep'] + 1} on): "
                       f"{d['with_value']:,} of {d['lists']:,} lists have a value, {d['changed']:,} changed, the place {d['keep'] + 1} in {d['second_changed']:,}")
        elif step == "fr325":
            out.append(f"ZINFER after fr325: {d['scored']:,} of {d['lists']:,} lists scored by FRNet in {d['seconds']:.0f} s (weight {d['weight']:g}; "
                       f"{d['few_peaks']:,} with too few peaks, {d['no_scores']:,} without scores, {d['short']:,} short, {d['over_budget']:,} past the "
                       f"budget, {d['errors']:,} errors): {d['changed']:,} lists changed, {d['third_changed']:,} third places")
        elif step == "keep1":
            out.append(f"ZINFER after keep1: the gate's first structure back first in {d['firsts_changed']:,} of {d['lists']:,} lists"
                       + (f" ({d['not_in_the_list']:,} lists no longer hold it)" if d["not_in_the_list"] else "")
                       + "; no step that sorts or sinks moves a first place")
        else:
            out.append(f"ZINFER after synth: {d['synthetic_in_the_file']:,} molecules of the training file read as synthetic; "
                       f"{d['sunk_only_enveda']:,} candidates only Enveda's synthetic library measured and {d['sunk_public']:,} of the public "
                       f"libraries went to the end of their lists: {d['lists_changed']:,} lists changed, {d['firsts_changed']:,} first places")
    if info.get("steps"):
        out.append(f"ZINFER after ({', '.join(info['steps'])}): {info['lists_changed']:,} of {info['lists']:,} lists changed, "
                   f"{info['firsts_changed']:,} first structures are other than the gate's")
    return out
