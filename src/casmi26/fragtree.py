"""Deep fragmentation and isomer-contrastive evidence (class 2: telling constitutional isomers apart).

Once the formula is right, the winner of a class-2 miss is a same-formula isomer 99% of the time,
and the 3rd-placed team found the remaining gains in evidence that depends on how atoms connect.
fragments.py (MetFrag-lite) cuts one or two acyclic bonds and one ring; its explained share ranks
the answer among its isomers at 0.31 (chance 0.19, the fingerprint 0.52). Three things were
missing, and this module adds them:

1. Depth. Natural products lose sugars, then water, then open a ring. Every fragment released by
   up to three cleavage events is enumerated:
     * acyclic bonds are bridges of the molecular graph, so cutting them never needs a search:
       rooted at atom 0, each bridge has a "down side" and the sides form a laminar family (nested
       or disjoint). A set T of cut bridges leaves components "side(e) minus the largest sides of T
       inside it", whose compositions follow by adding and subtracting precomputed side
       compositions (no graph traversal per fragment). Every component released by <= 3 cuts;
     * ring fission (two bonds of one ring, retro-Diels-Alder and the like), alone or with one
       further bridge cut on either part.
   Each fragment keeps its depth (bonds on its boundary) and a cleavage cost (sum of per-bond
   costs: glycosidic and ester bonds are cheap, aryl C-C expensive; MetFrag's bond-energy idea).
2. Formula-level precision. A peak is explained when some fragment ion (neutral composition +-2 H
   rearrangements, protonated / deprotonated / adduct-retaining) lies within max(tol_da, tol_ppm)
   of it; the best (shallowest, cheapest) explanation is kept per peak.
3. Contrast. A peak every isomer explains says nothing about which isomer is right. Peaks are
   weighted by how few candidates of the same query explain them (an inverse document frequency,
   log((N + 1) / (n_p + 1))), so the score rests on the peaks that separate the isomers.
   Complementary pairs (both sides of one cut observed) are counted separately: they pin a bond.

Scores per candidate (all in [0, 1] except the cost), computed over the query's candidate set:
    fx_expl   MetFrag-weighted (m/z^0.6 x I^0.5) share of the spectrum explained
    fx_d1     the same with single-cleavage fragments only (depth 1)
    fx_disc   the isomer-contrastive share: explained weight x idf / total weight x idf
    fx_top    explained share of the five heaviest peaks (by MetFrag weight)
    fx_cost   weighted mean cleavage cost of the explained peaks (unexplained: the maximum)
    fx_pair   share of peak weight in complementary pairs explained by one cut
    fx_nfrag  log number of distinct fragment compositions (a size control for the ranker)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from casmi26.chem import ELECTRON, MONOISOTOPIC, PROTON

H = MONOISOTOPIC["H"]
ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "Se", "B", "As")
EL_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
EL_MASS = np.array([MONOISOTOPIC[e] for e in ELEMENTS])
SHIFTS = np.arange(-2, 3)  # hydrogen rearrangements around the plain cleavage
FX_BASE = ("fx_expl", "fx_d1", "fx_disc", "fx_top", "fx_cost", "fx_pair", "fx_nfrag")
# Parsimony (the 72nd/5th-place thread, held out on four panels): "how few cleavages does this
# candidate need" carries the signal. One-bond fragments count 1, two-bond 0.6, three-bond ones not at
# all (allowing them cost -0.031 there: too many chance matches); linear intensity; 0.005 Da; H shifts
# -2..+3. Hand-written bond propensities did nothing there, so no cost enters these scores.
PARSIMONY_WEIGHT = {0: 1.0, 1: 1.0, 2: 0.6}
PARSIMONY_TOL_DA = 0.005
PARSIMONY_SHIFTS = np.arange(-2, 4)
FX_PARS = ("fx_pars", "fx_pars_sq", "fx_pars_disc", "fx_pars_top", "fx_ncut")
FX_NAMES = FX_BASE + FX_PARS
MAX_DEPTH = 3
MIN_FRAGMENT_MASS = 28.0


# ---- chemistry of atoms and bonds ----------------------------------------------------------------
ATOM_PROPS = ("aromatic", "ring", "c_sp3", "c_carbonyl", "n_basic", "n_aromatic", "n_amide",
              "o_phenol", "o_acid", "o_alcohol", "o_ether", "sugar")  # fmt: skip
BOND_CLASSES = ("glycosidic", "ester", "amide", "c_o", "aryl_o", "c_n", "c_c", "c_c_alpha",
                "c_c_aryl", "c_hetero", "hetero_hetero", "ring")  # fmt: skip
BOND_COST = {"glycosidic": 1.2, "ester": 2.0, "amide": 2.4, "c_o": 3.0, "aryl_o": 3.6, "c_n": 3.0,
             "c_c": 3.5, "c_c_alpha": 3.2, "c_c_aryl": 4.0, "c_hetero": 2.6,
             "hetero_hetero": 1.8}  # fmt: skip
ENV_BUCKETS = 32  # hashed atom environments, radius 1 and radius 2 (Weisfeiler-Lehman / GIN-style
# message passing without learned weights: the reaction centre's neighbourhood, for the model)
BOUNDARY = (list(BOND_CLASSES) + [f"env1_{i}" for i in range(ENV_BUCKETS)]
            + [f"env2_{i}" for i in range(ENV_BUCKETS)])  # fmt: skip
FEATURES = list(ATOM_PROPS) + BOUNDARY  # per-fragment additive features (Fragments.feat)


@lru_cache(maxsize=1)
def _sugar_pattern():
    from rdkit import Chem

    return [Chem.MolFromSmarts("[OX2;R]1[CX4;R][CX4;R][CX4;R][CX4;R][CX4;R]1"),
            Chem.MolFromSmarts("[OX2;R]1[CX4;R][CX4;R][CX4;R][CX4;R]1")]  # fmt: skip


def _double_to(atom, symbols=("O", "S", "N")) -> bool:
    mol = atom.GetOwningMol()
    return any(nb.GetSymbol() in symbols
               and mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 2
               for nb in atom.GetNeighbors())  # fmt: skip


def _atom_props(mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    out = np.zeros((n, len(ATOM_PROPS)))
    col = {k: i for i, k in enumerate(ATOM_PROPS)}
    sugar = set()
    for patt in _sugar_pattern():
        for match in mol.GetSubstructMatches(patt):
            sugar.update(match)
    for atom in mol.GetAtoms():
        i, sym = atom.GetIdx(), atom.GetSymbol()
        out[i, col["aromatic"]] = atom.GetIsAromatic()
        out[i, col["ring"]] = atom.IsInRing()
        out[i, col["sugar"]] = i in sugar
        nbs = list(atom.GetNeighbors())
        if sym == "C":
            out[i, col["c_sp3"]] = str(atom.GetHybridization()) == "SP3"
            out[i, col["c_carbonyl"]] = _double_to(atom, ("O",))
        elif sym == "N":
            if atom.GetIsAromatic():
                out[i, col["n_aromatic"]] = 1
            elif any(nb.GetSymbol() == "C" and _double_to(nb, ("O", "S")) for nb in nbs):
                out[i, col["n_amide"]] = 1
            elif not any(nb.GetSymbol() == "O" for nb in nbs):
                out[i, col["n_basic"]] = 1
        elif sym == "O" and not atom.GetIsAromatic():
            if atom.GetTotalNumHs() > 0:
                if any(nb.GetIsAromatic() for nb in nbs):
                    out[i, col["o_phenol"]] = 1
                elif any(nb.GetSymbol() == "C" and _double_to(nb, ("O",)) for nb in nbs):
                    out[i, col["o_acid"]] = 1
                else:
                    out[i, col["o_alcohol"]] = 1
            elif len(nbs) == 2:
                out[i, col["o_ether"]] = 1
    return out


def _bond_class(bond) -> str:
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if bond.GetIsAromatic() or bond.GetBondTypeAsDouble() >= 2:
        return "ring" if bond.IsInRing() else "c_hetero"
    pair = {a.GetSymbol(), b.GetSymbol()}
    hetero = pair - {"C"}
    if not hetero:
        if a.GetIsAromatic() or b.GetIsAromatic():
            return "c_c_aryl"
        return "c_c_alpha" if _double_to(a, ("O",)) or _double_to(b, ("O",)) else "c_c"
    if "C" in pair:
        c = a if a.GetSymbol() == "C" else b
        if "O" in hetero:
            n_het = sum(1 for nb in c.GetNeighbors() if nb.GetSymbol() in ("O", "N")
                        and c.GetOwningMol().GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx())
                        .GetBondTypeAsDouble() == 1)  # fmt: skip
            if not c.GetIsAromatic() and n_het >= 2:
                return "glycosidic"
            if _double_to(c, ("O",)):
                return "ester"
            return "aryl_o" if c.GetIsAromatic() else "c_o"
        if "N" in hetero:
            return "amide" if _double_to(c, ("O", "S")) else "c_n"
        return "c_hetero"
    return "hetero_hetero"


def _bond_cost(bond) -> float:
    """Relative cleavage cost (lower breaks more easily): MetFrag's bond-energy idea, by class."""
    if bond.GetIsAromatic():
        return 5.0
    if bond.GetBondTypeAsDouble() >= 2:
        return 4.5
    cls = _bond_class(bond)
    return BOND_COST.get(cls, 3.0 if cls != "ring" else 3.5)


def _env_hashes(mol) -> tuple[np.ndarray, np.ndarray]:
    """Per atom: radius-1 and radius-2 environment buckets (stable hashes, WL refinement)."""
    import zlib

    n = mol.GetNumAtoms()
    r0 = []
    for atom in mol.GetAtoms():
        r0.append(f"{atom.GetSymbol()}{int(atom.GetIsAromatic())}{atom.GetDegree()}"
                  f"{atom.GetTotalNumHs()}{int(atom.IsInRing())}{atom.GetFormalCharge()}")  # fmt: skip
    r1 = []
    for atom in mol.GetAtoms():
        nb = sorted(f"{mol.GetBondBetweenAtoms(atom.GetIdx(), x.GetIdx()).GetBondTypeAsDouble()}"
                    f"{r0[x.GetIdx()]}" for x in atom.GetNeighbors())  # fmt: skip
        r1.append(r0[atom.GetIdx()] + "|" + ",".join(nb))
    r2 = []
    for atom in mol.GetAtoms():
        nb = sorted(r1[x.GetIdx()] for x in atom.GetNeighbors())
        r2.append(r1[atom.GetIdx()] + "||" + ";".join(nb))
    h1 = np.array([zlib.crc32(x.encode()) % ENV_BUCKETS for x in r1], np.int64)
    h2 = np.array([zlib.crc32(x.encode()) % ENV_BUCKETS for x in r2], np.int64)
    return h1.reshape(n), h2.reshape(n)


# ---- the fragment set ---------------------------------------------------------------------------
@dataclass
class Fragments:
    comp: np.ndarray  # (F, len(ELEMENTS)) neutral compositions, one row per distinct composition
    mass: np.ndarray  # (F,) neutral monoisotopic masses
    depth: np.ndarray  # (F,) fewest bonds on the boundary of a fragment with this composition
    cost: np.ndarray  # (F,) lowest cleavage cost
    pairs: np.ndarray  # (Q, 2) fragment rows of complementary sides of single cuts
    whole: np.ndarray  # composition of the molecule
    feat: np.ndarray | None = None  # (F, len(FEATURES)) float16: of the shallowest, cheapest route
    n_heavy: int = 0
    atoms: np.ndarray | None = None  # (F, n_heavy) bool: the atoms of that route (fragments(atoms=True))
    graph: dict | None = None  # the molecule's atoms and bonds as small integers (fragments(atoms=True))

    def __len__(self) -> int:
        return len(self.mass)


EMPTY = Fragments(np.zeros((0, len(ELEMENTS))), np.zeros(0), np.zeros(0, np.int8), np.zeros(0),
                  np.zeros((0, 2), np.int64), np.zeros(len(ELEMENTS)),
                  np.zeros((0, len(FEATURES)), np.float16), 0)  # fmt: skip


def _flood(start: int, adj: list[list[tuple[int, int]]], removed: set, n: int) -> np.ndarray:
    seen = np.zeros(n, bool)
    seen[start] = True
    stack = [start]
    while stack:
        u = stack.pop()
        for v, b in adj[u]:
            if not seen[v] and b not in removed:
                seen[v] = True
                stack.append(v)
    return seen


GRAPH_ATOM = ("element", "degree", "hydrogens", "charge", "aromatic", "ring")
GRAPH_BOND = ("order", "ring", "class")  # order: 0 single, 1 double, 2 triple, 3 aromatic


def _graph(mol) -> dict:
    """The molecule as small integers, atoms and bonds in RDKit's order (the order of Fragments.atoms):
    atom [n, len(GRAPH_ATOM)] (element: its row in ELEMENTS; charge: formal charge + 2, clipped to 0..4),
    bond [m, 2] (the two atoms), bond_feat [m, len(GRAPH_BOND)] (class: its row in BOND_CLASSES)."""
    cls_index = {c: i for i, c in enumerate(BOND_CLASSES)}
    atom = np.array([(EL_INDEX[a.GetSymbol()], min(a.GetDegree(), 6), min(a.GetTotalNumHs(), 4),
                      min(max(a.GetFormalCharge() + 2, 0), 4), int(a.GetIsAromatic()), int(a.IsInRing()))
                     for a in mol.GetAtoms()], np.int8).reshape(-1, len(GRAPH_ATOM))  # fmt: skip
    bond, feat = [], []
    for b in mol.GetBonds():
        order = 3 if b.GetIsAromatic() else min(int(round(b.GetBondTypeAsDouble())), 3) - 1
        bond.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        feat.append((max(order, 0), int(b.IsInRing()), cls_index[_bond_class(b)]))
    return {"atom": atom, "bond": np.array(bond, np.int32).reshape(-1, 2),
            "bond_feat": np.array(feat, np.int8).reshape(-1, len(GRAPH_BOND)),
            "hydrogens": np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], np.int16)}  # fmt: skip


@lru_cache(maxsize=2048)
def fragments(smiles: str, max_depth: int = MAX_DEPTH, max_triples: int = 20000,
              atoms: bool = False) -> Fragments:  # fmt: skip
    """Every fragment released by <= max_depth bridge cuts, ring fissions (+ one bridge cut), with
    depth, cost and additive features; one row per distinct composition (its shallowest, then
    cheapest, route). EMPTY if the SMILES can't be read. With `atoms`, also which atoms each kept
    route holds (Fragments.atoms) and the molecule's graph (Fragments.graph); nothing else changes."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() < 2:
        return EMPTY
    n = mol.GetNumAtoms()
    ne, na, nbd = len(ELEMENTS), len(ATOM_PROPS), len(BOUNDARY)
    atom_row = np.zeros((n, ne + na))  # composition | atom properties: additive over atoms
    for atom in mol.GetAtoms():
        j = EL_INDEX.get(atom.GetSymbol())
        if j is None:
            return EMPTY
        atom_row[atom.GetIdx(), j] += 1
        atom_row[atom.GetIdx(), EL_INDEX["H"]] += atom.GetTotalNumHs()
    atom_row[:, ne:] = _atom_props(mol)
    whole_row = atom_row.sum(0)
    h1, h2 = _env_hashes(mol)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    cost_of, ends, cls_of = {}, {}, {}
    cls_index = {c: i for i, c in enumerate(BOND_CLASSES)}
    for bond in mol.GetBonds():
        a, b, i = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adj[a].append((b, i))
        adj[b].append((a, i))
        cost_of[i] = _bond_cost(bond)
        ends[i] = (a, b)
        cls_of[i] = cls_index[_bond_class(bond)]

    def bvec(bond: int, atom: int, ring: bool = False) -> np.ndarray:
        """Boundary features of one cut bond, seen from the fragment holding `atom`."""
        v = np.zeros(nbd)
        v[cls_of[bond]] += 1
        if ring:
            v[cls_index["ring"]] += 1
        v[len(BOND_CLASSES) + h1[atom]] += 1
        v[len(BOND_CLASSES) + ENV_BUCKETS + h2[atom]] += 1
        return v

    bridges = [bd.GetIdx() for bd in mol.GetBonds() if not bd.IsInRing()]
    zero_b = np.zeros(nbd)
    rows = [np.r_[whole_row, zero_b]]
    masks = [np.ones(n, bool)] if atoms else None  # one per row, in the order of `rows`
    depths, costs = [0.0], [0.0]
    pairs_rows: list[tuple[np.ndarray, np.ndarray]] = []

    # 1. bridge cuts: down sides (away from atom 0) form a laminar family
    nb = len(bridges)
    side = np.zeros((nb, n), bool)
    bcost = np.zeros(nb)
    if nb:
        down, up = np.zeros(nb, np.int64), np.zeros(nb, np.int64)
        for r, e in enumerate(bridges):
            a, b = ends[e]
            s = _flood(b, adj, {e}, n)
            side[r] = ~s if s[0] else s  # the side without atom 0
            down[r], up[r] = (a, b) if side[r][a] else (b, a)
        size = side.sum(1)
        srow = side.astype(np.float64) @ atom_row
        bcost = np.array([cost_of[e] for e in bridges])
        bd_down = np.array([bvec(e, down[r]) for r, e in enumerate(bridges)])
        bd_up = np.array([bvec(e, up[r]) for r, e in enumerate(bridges)])
        inter = side.astype(np.int32) @ side.T.astype(np.int32)
        inside = (inter == size[None, :]) & ~np.eye(nb, dtype=bool)  # inside[e, f]: side f in e
        rows += list(np.hstack([srow, bd_down])) + list(np.hstack([whole_row - srow, bd_up]))
        if atoms:
            masks += list(side) + list(~side)
        depths += [1.0] * (2 * nb)
        costs += list(bcost) * 2
        pairs_rows = [(srow[r, :ne], whole_row[:ne] - srow[r, :ne]) for r in range(nb)]

        combos = []
        if max_depth >= 2:
            combos += list(combinations(range(nb), 2))
        if max_depth >= 3 and nb * (nb - 1) * (nb - 2) // 6 <= max_triples:
            combos += list(combinations(range(nb), 3))
        for cut in combos:
            tops = [e for e in cut if not any(inside[f, e] for f in cut if f != e)]
            for e in cut:  # the piece hanging below e: side(e) minus its largest cut sides
                kids = [f for f in cut if f != e and inside[e, f]
                        and not any(inside[g, f] and inside[e, g] for g in cut if g not in (e, f))]  # fmt: skip
                if not kids:
                    continue  # depth 1: listed above
                row = np.r_[srow[e] - srow[kids].sum(0), bd_down[e] + bd_up[kids].sum(0)]
                rows.append(row)
                if atoms:
                    masks.append(side[e] & ~side[kids].any(0))
                depths.append(1.0 + len(kids))
                costs.append(bcost[e] + bcost[kids].sum())
            if len(tops) >= 2:  # the piece holding atom 0
                rows.append(np.r_[whole_row - srow[tops].sum(0), bd_up[tops].sum(0)])
                if atoms:
                    masks.append(~side[tops].any(0))
                depths.append(float(len(tops)))
                costs.append(bcost[tops].sum())

    # 2. ring fission: two bonds of one ring (alone, or with one more bridge cut on either part)
    ring_pairs = set()
    for ring in mol.GetRingInfo().BondRings():
        for pr in combinations(sorted(ring), 2):
            ring_pairs.add(pr)
    for b1, b2 in ring_pairs:
        part = _flood(ends[b1][0], adj, {b1, b2}, n)
        if part.all():
            continue  # a fused neighbour keeps the ring system in one piece
        rc = cost_of[b1] + cost_of[b2]
        for p in (part, ~part):
            ring_atoms = [x for bnd in (b1, b2) for x in ends[bnd] if p[x]]
            bd = sum(bvec(bnd, x, ring=True) for bnd in (b1, b2) for x in ends[bnd] if p[x])
            prow = p.astype(np.float64) @ atom_row
            rows.append(np.r_[prow, bd])
            if atoms:
                masks.append(p.copy())
            depths.append(2.0)
            costs.append(rc)
            if nb and max_depth >= 3:  # a bridge inside this part splits it: keep the ring piece
                for r in range(nb):
                    e = bridges[r]
                    if not (p[ends[e][0]] and p[ends[e][1]]):
                        continue
                    below = side[r] & p
                    if below[ring_atoms].any():
                        hold, extra_b = below, bd_down[r]
                    else:
                        hold, extra_b = p & ~side[r], bd_up[r]
                    rows.append(np.r_[hold.astype(np.float64) @ atom_row, bd + extra_b])
                    if atoms:
                        masks.append(hold.copy())
                    depths.append(3.0)
                    costs.append(rc + bcost[r])

    allrows = np.array(rows)
    depth = np.array(depths)
    cost = np.array(costs)
    comp = allrows[:, :ne]
    mass = comp @ EL_MASS
    keep = mass >= MIN_FRAGMENT_MASS
    allrows, comp, depth, cost = allrows[keep], comp[keep], depth[keep], cost[keep]
    # one row per composition: the shallowest, then cheapest route (and its features)
    icomp = np.rint(comp).astype(np.int32)
    uniq_comp, inv = np.unique(icomp, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.lexsort((cost, depth, inv))
    first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    best = order[first]  # sorted by inv: best[k] is the route of uniq_comp[k]
    out_comp = uniq_comp.astype(np.float64)
    row_of = {k.tobytes(): i for i, k in enumerate(uniq_comp)}

    def row(c: np.ndarray) -> int:
        return row_of.get(np.rint(c).astype(np.int32).tobytes(), -1)

    pairs = np.array([(row(a), row(b)) for a, b in pairs_rows], np.int64).reshape(-1, 2)
    pairs = pairs[(pairs >= 0).all(1)] if len(pairs) else pairs
    out = Fragments(out_comp, out_comp @ EL_MASS, depth[best].astype(np.int8), cost[best], pairs,
                    whole_row[:ne], allrows[best, ne:].astype(np.float16), n)  # fmt: skip
    if atoms:
        out.atoms = np.array(masks, bool).reshape(-1, n)[keep][best]
        out.graph = _graph(mol)
    return out


# ---- explaining a spectrum ----------------------------------------------------------------------
def ion_offsets(polarity: int, adduct: str | None = None) -> np.ndarray:
    """m/z - neutral fragment mass for the ions a fragment can form (before H shifts)."""
    if polarity < 0:
        return np.array([-PROTON])
    out = [PROTON]
    add = str(adduct or "")
    if "Na" in add:
        out.append(MONOISOTOPIC["Na"] - ELECTRON)
    if "+K]" in add:
        out.append(MONOISOTOPIC["K"] - ELECTRON)
    return np.array(out)


@dataclass
class Explanation:
    """Per candidate x peak: the best explanation (inf / nan where none)."""

    depth: np.ndarray  # (C, P) shallowest depth explaining the peak
    cost: np.ndarray  # (C, P) cheapest cost among the shallowest-first matches
    frag: np.ndarray  # (C, P) fragment row used (-1: none)


def explain(frags: list[Fragments], mz: np.ndarray, polarity: int, adduct: str | None = None,
            tol_da: float = 0.003, tol_ppm: float = 15.0, shifts: np.ndarray = SHIFTS,
            max_depth: int | None = None) -> Explanation:  # fmt: skip
    """Which peaks each candidate's fragments explain, and how (depth, cost, fragment); only
    fragments up to `max_depth` cleavages, with the hydrogen `shifts` given."""
    shifts = np.asarray(shifts)
    mz = np.asarray(mz, np.float64)
    c, p = len(frags), len(mz)
    depth = np.full((c, p), np.inf)
    cost = np.full((c, p), np.inf)
    frag = np.full((c, p), -1, np.int64)
    if p == 0:
        return Explanation(depth, cost, frag)
    tol = np.maximum(tol_da, mz * tol_ppm * 1e-6)
    offsets = ion_offsets(polarity, adduct)
    n_off = len(offsets)
    for i, fr in enumerate(frags):
        keep = np.arange(len(fr)) if max_depth is None else np.flatnonzero(fr.depth <= max_depth)
        nf = len(keep)
        if not nf:
            continue
        ion = (fr.mass[keep, None, None] + shifts[None, :, None] * H + offsets[None, None, :])
        k = len(shifts) * n_off
        shift_pen = np.repeat(np.abs(shifts), n_off)  # (k,)
        cst = fr.cost[keep, None] + 0.5 * shift_pen[None, :]  # (nf, k)
        dep = np.repeat(fr.depth[keep, None].astype(np.int64), k, 1)
        rows = np.repeat(keep[:, None], k, 1)
        # one integer per explanation, smaller = better: depth, then cost, then the row
        code = (dep * 10**12 + np.rint(np.minimum(cst, 9999) * 100).astype(np.int64) * 10**6
                + rows).ravel()  # fmt: skip
        flat = ion.reshape(nf, k).ravel()
        order = np.argsort(flat, kind="stable")
        flat, code = flat[order], code[order]
        lo = np.searchsorted(flat, mz - tol, "left")
        hi = np.searchsorted(flat, mz + tol, "right")
        found = hi > lo
        if not found.any():
            continue
        # minimum over each [lo, hi) window: reduceat on interleaved bounds
        bounds = np.stack([lo[found], np.minimum(hi[found], len(flat) - 1)], 1).ravel()
        mins = np.minimum.reduceat(code, bounds)[::2]
        last = hi[found] == len(flat)  # window running to the end: reduceat stopped one short
        if last.any():
            tail = np.minimum.accumulate(code[::-1])[::-1]
            mins[last] = tail[lo[found][last]]
        j = np.flatnonzero(found)
        depth[i, j] = mins // 10**12
        cost[i, j] = (mins % 10**12) // 10**6 / 100.0
        frag[i, j] = mins % 10**6
    return Explanation(depth, cost, frag)


def peak_weights(mz: np.ndarray, intensity: np.ndarray, mz_power: float = 0.6) -> np.ndarray:
    return np.asarray(mz, np.float64) ** mz_power * np.sqrt(np.maximum(intensity, 0.0))


FL_NAMES = ("fl_expl", "fl_disc", "fl_prec", "fl_miss", "fl_cos")


def _idf(hit: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(C, P) inverse document frequency of each peak among the candidate's own formula group
    (isomers: the contrast that matters in class 2); a lone formula uses the whole set."""
    c = len(hit)
    out = np.empty(hit.shape)
    whole = np.log((c + 1.0) / (hit.sum(0) + 1.0))
    for g in np.unique(groups):
        m = groups == g
        k = m.sum()
        out[m] = np.log((k + 1.0) / (hit[m].sum(0) + 1.0)) if k >= 2 else whole
    return out


def contrast_scores(frags: list[Fragments], mz, intensity, polarity: int, adduct=None,
                    precursor: float | None = None, tol_da: float = 0.003,
                    tol_ppm: float = 15.0, probs: list | None = None,
                    groups: np.ndarray | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """FX_NAMES (and FL_NAMES with `probs`, each candidate's fragment probabilities) per candidate
    for one spectrum, the candidates being one query's set."""
    mz = np.asarray(mz, np.float64)
    intensity = np.asarray(intensity, np.float64)
    c = len(frags)
    names = FX_NAMES + (FL_NAMES if probs is not None else ())
    out = {k: np.full(c, np.nan) for k in names}
    out["fx_nfrag"] = np.array([np.log1p(len(f)) for f in frags])
    if precursor is not None and np.isfinite(precursor):
        keep = mz < precursor - 1.5  # the precursor region: every candidate explains it
        mz, intensity = mz[keep], intensity[keep]
    if len(mz) == 0 or c == 0:
        return out
    w = peak_weights(mz, intensity)
    if w.sum() <= 0:
        return out
    if groups is None:
        groups = np.array([hash(tuple(np.rint(f.whole).astype(int))) for f in frags])
    ex = explain(frags, mz, polarity, adduct, tol_da, tol_ppm)
    hit = np.isfinite(ex.depth)
    idf = _idf(hit, groups)
    total = w.sum()
    out["fx_expl"] = (hit * w).sum(1) / total
    out["fx_d1"] = ((ex.depth <= 1) * w).sum(1) / total
    wd = w[None, :] * idf
    den = wd.sum(1)
    out["fx_disc"] = np.where(den > 0, (hit * wd).sum(1) / np.maximum(den, 1e-12), 0.0)
    top = np.argsort(-w)[:5]
    out["fx_top"] = (hit[:, top] * w[top]).sum(1) / w[top].sum()
    worst = float(np.max(ex.cost[hit])) if hit.any() else 10.0
    cst = np.where(hit, ex.cost, worst + 1.0)
    out["fx_cost"] = (cst * w).sum(1) / total
    pair = np.zeros(c)
    for i, fr in enumerate(frags):
        if not len(fr.pairs):
            continue
        used = ex.frag[i]
        seen = set(used[used >= 0].tolist())
        both = [(a, b) for a, b in fr.pairs if a in seen and b in seen]
        if both:
            rows = {x for ab in both for x in ab}
            pair[i] = w[np.isin(used, list(rows))].sum() / total
    out["fx_pair"] = pair
    out.update(parsimony_scores(frags, mz, intensity, polarity, adduct, groups))
    if probs is not None:
        from casmi26.fragmodel import observed

        q = np.zeros(hit.shape)  # probability of the fragment explaining each peak
        for i, pr in enumerate(probs):
            if pr is None or not len(pr):
                continue
            rows_i = ex.frag[i]
            ok = rows_i >= 0
            q[i, ok] = pr[rows_i[ok]]
        out["fl_expl"] = (q * w).sum(1) / total
        out["fl_disc"] = np.where(den > 0, (q * wd).sum(1) / np.maximum(den, 1e-12), 0.0)
        prec, miss, cos = np.zeros(c), np.zeros(c), np.zeros(c)
        for i, (fr, pr) in enumerate(zip(frags, probs)):
            if pr is None or not len(pr):
                continue
            y = observed(fr, mz, polarity, adduct, tol_da, tol_ppm)
            prec[i] = (pr * y).sum() / max(pr.sum(), 1e-9)
            top10 = np.argsort(-pr)[:10]
            miss[i] = (pr[top10] * ~y[top10]).mean()  # confident predictions that are absent
            cos[i] = (q[i] * w).sum() / max(np.sqrt((pr**2).sum()) * np.sqrt((w**2).sum()), 1e-12)
        out["fl_prec"], out["fl_miss"], out["fl_cos"] = prec, miss, cos
    return out


def parsimony_scores(frags: list[Fragments], mz, intensity, polarity: int, adduct,
                     groups: np.ndarray) -> dict[str, np.ndarray]:  # fmt: skip
    """FX_PARS for one spectrum (precursor region already removed): the explained share weighted
    by how few cleavages each peak needs (PARSIMONY_WEIGHT), linear and square-root intensity, its
    isomer-contrastive version, the five strongest peaks, and the intensity-weighted mean number of
    cleavages the candidate needs (unexplained peaks count 3)."""
    c = len(frags)
    it = np.maximum(np.asarray(intensity, np.float64), 0.0)
    if c == 0 or it.sum() <= 0:
        return {k: np.full(c, np.nan) for k in FX_PARS}
    ex = explain(frags, mz, polarity, adduct, PARSIMONY_TOL_DA, 0.0, PARSIMONY_SHIFTS,
                 max_depth=max(PARSIMONY_WEIGHT))  # fmt: skip
    a = np.zeros(ex.depth.shape)
    for d, wt in PARSIMONY_WEIGHT.items():
        a[ex.depth == d] = wt
    hit = a > 0
    sq = np.sqrt(it)
    idf = _idf(hit, groups)
    wd = it[None, :] * idf
    den = wd.sum(1)
    top = np.argsort(-it)[:5]
    ncut = np.where(np.isfinite(ex.depth), np.maximum(ex.depth, 1), 3.0)
    return {
        "fx_pars": (a * it).sum(1) / it.sum(),
        "fx_pars_sq": (a * sq).sum(1) / sq.sum(),
        "fx_pars_disc": np.where(den > 0, (a * wd).sum(1) / np.maximum(den, 1e-12), 0.0),
        "fx_pars_top": (a[:, top] * it[top]).sum(1) / it[top].sum(),
        "fx_ncut": (ncut * it).sum(1) / it.sum(),
    }


def prob_key(polarity: int, adduct, ce: float) -> tuple:
    """Cache key of fragment-model probabilities (they depend on these and the structure)."""
    return (int(polarity), str(adduct), float(round(ce)) if np.isfinite(ce) else None)


def query_scores(smiles, spectra_peaks, polarities, adducts, precursors=None,
                 tol_da: float = 0.003, tol_ppm: float = 15.0, model=None,
                 ces=None, prob_cache: dict | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """FX_NAMES (+ FL_NAMES with a fragmodel.FragModel) per candidate for one query: each
    spectrum scored over the whole candidate set, then averaged over the spectra. prob_cache:
    the fragment model's probabilities per (polarity, adduct, collision energy), one entry per
    candidate of this same `smiles` list; pass the same dict to casmi26.fwdmodel.scores to
    predict them once."""
    frags = [fragments(s) if isinstance(s, str) else EMPTY for s in smiles]
    c = len(frags)
    names = FX_NAMES + (FL_NAMES if model is not None else ())
    acc = {k: np.zeros(c) for k in names}
    groups = np.array([hash(tuple(np.rint(f.whole).astype(int))) for f in frags])
    total = 0.0
    prob_cache = {} if prob_cache is None else prob_cache
    for j, (mz, it) in enumerate(spectra_peaks):
        if len(mz) == 0:
            continue
        pre = None if precursors is None else precursors[j]
        pol = int(polarities[j]) if polarities is not None else 1
        pol = pol if pol != 0 else 1
        add = adducts[j] if adducts is not None else None
        probs = None
        if model is not None:
            ce = float(ces[j]) if ces is not None and ces[j] is not None else np.nan
            key = prob_key(pol, add, ce)
            if key not in prob_cache:
                prob_cache[key] = [model.fragment_proba(f, pol, add, ce) if len(f) else None
                                   for f in frags]  # fmt: skip
            probs = prob_cache[key]
        sc = contrast_scores(frags, mz, it, pol, add, pre, tol_da, tol_ppm, probs, groups)
        if not np.isfinite(sc["fx_expl"]).any():
            continue
        for k in names:
            acc[k] += np.nan_to_num(sc[k])
        total += 1.0
    if total == 0:
        return {k: np.full(c, np.nan) for k in names}
    return {k: v / total for k, v in acc.items()}
