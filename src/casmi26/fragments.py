"""In-silico fragmentation ("MetFrag-lite"): how much of a spectrum a candidate's bond cleavages
can explain. Independent of analog propagation (the public notebook measured a correlation of
0.06 between the two on true structures and +0.024 class-2 MRR from blending them).

Fragments come from cutting every acyclic bond, every pair of acyclic bonds, and every pair of
bonds in the same ring (ring opening). Unlike the notebook's version, large molecules are not
skipped, which matters for glycosylated natural products. A peak counts as explained when it lies
within `tol` of some fragment ion, allowing +-2 hydrogen transfers.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from casmi26.chem import MONOISOTOPIC, PROTON

H = MONOISOTOPIC["H"]


def _components(n: int, adjacency: list[list[tuple[int, int]]], cut: frozenset) -> list[list[int]]:
    seen = [False] * n
    out = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        stack, comp = [start], [start]
        while stack:
            u = stack.pop()
            for v, b in adjacency[u]:
                if not seen[v] and b not in cut:
                    seen[v] = True
                    stack.append(v)
                    comp.append(v)
        out.append(comp)
    return out


@lru_cache(maxsize=200_000)
def fragment_masses(smiles: str) -> np.ndarray:
    """Sorted neutral masses of the molecule and its one- and two-cut fragments."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return np.zeros(0)
    n = mol.GetNumAtoms()
    weights = np.zeros(n)
    for atom in mol.GetAtoms():
        mass = MONOISOTOPIC.get(atom.GetSymbol())
        if mass is None:
            return np.zeros(0)
        weights[atom.GetIdx()] = mass + atom.GetTotalNumHs() * H
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    acyclic = []
    for bond in mol.GetBonds():
        a, b, i = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adjacency[a].append((b, i))
        adjacency[b].append((a, i))
        if not bond.IsInRing():
            acyclic.append((i, a))
    total = float(weights.sum())
    masses = [np.array([total])]

    # Acyclic bonds are bridges: one cut splits the molecule in two, and two cuts give the
    # intersections of those sides, so all pairs follow from the single cuts by matrix algebra.
    if acyclic:
        side = np.zeros((len(acyclic), n))
        for r, (bond, atom) in enumerate(acyclic):
            comp = next(c for c in _components(n, adjacency, frozenset([bond])) if atom in c)
            side[r, comp] = 1.0
        mass_side = side @ weights
        both = (side * weights) @ side.T
        first_only = mass_side[:, None] - both
        second_only = mass_side[None, :] - both
        neither = total - both - first_only - second_only
        masses += [mass_side, total - mass_side, both.ravel(), first_only.ravel(),
                   second_only.ravel(), neither.ravel()]  # fmt: skip

    # Two cuts in the same ring open it (BFS: rings are few).
    for ring in mol.GetRingInfo().BondRings():
        for pair in combinations(ring, 2):
            comps = _components(n, adjacency, frozenset(pair))
            masses.append(np.array([weights[c].sum() for c in comps]))

    out = np.unique(np.round(np.concatenate(masses), 6))
    return out[out > 1.0]


def explained(frag: np.ndarray, peak_mz, peak_int, polarity: int, tol: float = 0.01) -> float:
    """Fraction of sqrt-intensity at m/z values some fragment ion can account for."""
    peak_mz = np.asarray(peak_mz, np.float64)
    if len(frag) == 0 or len(peak_mz) == 0:
        return 0.0
    charge = PROTON if polarity >= 0 else -PROTON
    ions = np.sort((frag[:, None] + np.arange(-2, 3)[None, :] * H + charge).ravel())
    pos = np.searchsorted(ions, peak_mz)
    left = np.abs(peak_mz - ions[np.clip(pos - 1, 0, len(ions) - 1)])
    right = np.abs(peak_mz - ions[np.clip(pos, 0, len(ions) - 1)])
    hit = np.minimum(left, right) <= tol
    weight = np.sqrt(np.asarray(peak_int, np.float64))
    total = weight.sum()
    return float(weight[hit].sum() / total) if total > 0 else 0.0


def explained_weighted(frag: np.ndarray, peak_mz, peak_int, polarity: int, tol: float = 0.01,
                       mz_power: float = 0.6, shifts=(-2, -1, 0, 1, 2)) -> float:  # fmt: skip
    """Explained share with MetFrag's peak weights (m/z^0.6 x intensity^0.5: large fragments keep
    more of the connectivity, so they separate isomers better than the small ions every isomer
    shares), counting only the given hydrogen shifts (shifts=(0,): no rearrangement)."""
    peak_mz = np.asarray(peak_mz, np.float64)
    if len(frag) == 0 or len(peak_mz) == 0:
        return 0.0
    charge = PROTON if polarity >= 0 else -PROTON
    ions = np.sort((frag[:, None] + np.asarray(shifts)[None, :] * H + charge).ravel())
    pos = np.searchsorted(ions, peak_mz)
    left = np.abs(peak_mz - ions[np.clip(pos - 1, 0, len(ions) - 1)])
    right = np.abs(peak_mz - ions[np.clip(pos, 0, len(ions) - 1)])
    hit = np.minimum(left, right) <= tol
    weight = peak_mz**mz_power * np.sqrt(np.asarray(peak_int, np.float64))
    total = weight.sum()
    return float(weight[hit].sum() / total) if total > 0 else 0.0
