"""How a candidate's pieces explain a peak, in more words than how deep: the codes the judge X1 reads.

casmi26.zero.frag gives every (candidate, peak) two bits: the pieces do not explain the peak, or the peak is the whole
molecule, or a piece of one cleavage, or of two. The judge trained on them cannot tell a sugar that leaves from a
carbon chain that breaks. Here the same explanation (the shallowest piece, then the cheapest, within the same
tolerance) keeps what the fragmenter already knows about it, sixteen bits a peak:

  depth    bits 0-1    frag's code, unchanged: `rich & 3` is casmi26.zero.frag.codes
  cut_a    bits 2-5    the class of the bond cut (casmi26.fragtree.BOND_CLASSES, 1..12); 0: none (unexplained, or the
                       whole molecule)
  cut_b    bits 6-9    the class of the second bond of a piece of two cleavages (1..11); 13: the piece comes from a
                       ring opened at two single bonds, 14: at a bond that is aromatic or double; 0: none
  shift    bits 10-12  the hydrogens moved, 1..6 for -2..+3; 0: unexplained
  metal    bit 13      the ion keeps the adduct's sodium or potassium
  several  bit 14      more than one ion of the candidate stands within the tolerance of the peak
  pair     bit 15      the piece comes from one cleavage and its other side is in the same spectrum too

The judge gives every peak one value per word of every group (N_VALUES in all); a candidate's score is the sum, over
the peaks and the groups, of the value of its word there (`total`). With the first group alone it is the judge of two
bits.

The judge X2 reads a simulator as well (casmi26.zero.sim.peak_table): what the spectrum it predicts for the candidate
puts on each peak. Eight more bits a (candidate, peak), kept in a byte of their own (`share_bytes`) and joined to the
sixteen above as bits 16-23 (`join`):

  share    bits 16-19  how much of the predicted spectrum falls on the peak, in 16 steps (SHARE_EDGES; the predicted
                       spectrum has length 1, so the cosine is the sum of these over the peaks, each times the
                       measured peak); 0: no ion of the candidate falls there, or the simulator is not asked about it
  lost     bits 20-22  how much of the spectrum predicted for the candidate falls on no peak of this peak's spectrum,
                       in 7 steps (LOST_EDGES), the same on every peak of the spectrum; 0: the simulator says nothing
                       (a structure it cannot read, a spectrum with no peak below its precursor)

A judge of both gives every peak N_VALUES + S_VALUES values. It still never sees a structure: only what the simulator
makes of it against this spectrum. Two candidates with the same sixteen bits on every peak no longer tie.
"""

from __future__ import annotations

import numpy as np

from casmi26 import fragtree
from casmi26.zero import frag
from casmi26.zero.encdata import ADDUCTS

# (name, first bit, bits, words)
GROUPS = (("depth", 0, 2, 4), ("cut_a", 2, 4, 16), ("cut_b", 6, 4, 16), ("shift", 10, 3, 8), ("metal", 13, 1, 2), ("several", 14, 1, 2),
          ("pair", 15, 1, 2))
N_VALUES = sum(g[3] for g in GROUPS)
S_GROUPS = (("share", 16, 4, 16), ("lost", 20, 3, 8))    # what a simulator adds (the judge X2); bits of the joined code
S_VALUES = sum(g[3] for g in S_GROUPS)
SHARE_EDGES = np.array([1e-4, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9])   # step k: (edge k-1, edge k]
LOST_EDGES = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85])                                                         # step 1 + k
RING_SINGLE, RING_OTHER = 13, 14            # cut_b of a piece from an opened ring
_NA, _NC = len(fragtree.ATOM_PROPS), len(fragtree.BOND_CLASSES)


def cuts(fr) -> tuple[np.ndarray, np.ndarray]:
    """(cut_a, cut_b) of every piece of a structure, from the boundary the fragmenter kept (Fragments.feat)."""
    n = len(fr)
    if not n or fr.feat is None:
        return np.zeros(n, np.int64), np.zeros(n, np.int64)
    cnt = np.rint(np.asarray(fr.feat[:, _NA : _NA + _NC], np.float32)).astype(np.int64)
    plain, ring = cnt[:, : _NC - 1], cnt[:, _NC - 1]          # the last class, "ring", also counts the bonds of an opened ring
    opened = ring > 0
    has = plain.sum(1) > 0
    first = (plain > 0).argmax(1)
    rest = plain.copy()
    rest[np.arange(n), first] -= has
    second = (rest > 0).argmax(1)
    a = np.where(has, first + 1, np.where(opened, _NC, 0))
    b = np.where(opened, np.where(ring > 2, RING_OTHER, RING_SINGLE), np.where(rest.sum(1) > 0, second + 1, 0))
    return a, b


def codes(frs: list, mz: np.ndarray, adduct: int) -> np.ndarray:
    """[candidates, peaks] uint16: how each candidate explains each peak of one spectrum (the module's text)."""
    return explain(frs, mz, adduct)[0]


def explain(frs: list, mz: np.ndarray, adduct: int) -> tuple[np.ndarray, np.ndarray]:
    """(codes, rows): `codes` and, for every (candidate, peak), the row of the candidate's Fragments whose piece
    explains the peak (int32, -1 where none does): casmi26.zero.xform reads that piece's formula."""
    mz = np.asarray(mz, np.float64)
    out = np.zeros((len(frs), len(mz)), np.uint16)
    rows = np.full((len(frs), len(mz)), -1, np.int32)
    if not len(frs) or not len(mz):
        return out, rows
    offsets = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])
    shifts = np.asarray(frag.SHIFTS)
    n_off, tol = len(offsets), frag.TOL_DA
    k = len(shifts) * n_off
    delta = (shifts[:, None] * fragtree.H + offsets[None, :]).ravel()            # [k]: what an ion adds to its piece's mass
    by_mz = np.argsort(mz, kind="stable")
    sorted_mz, place = mz[by_mz], np.argsort(by_mz, kind="stable")              # place: where each peak stands among the sorted ones
    lo_mz, hi_mz = mz - tol, mz + tol
    for i, fr in enumerate(frs):
        keep = np.flatnonzero(fr.depth <= frag.DEPTH)
        nf = len(keep)
        if not nf:
            continue
        ion = (fr.mass[keep, None] + delta[None, :]).ravel()
        cost = fr.cost[keep, None] + 0.5 * np.repeat(np.abs(shifts), n_off)[None, :]
        # one integer per explanation, smaller = better: depth, then cost, then the piece (as casmi26.fragtree.explain), then the ion
        key = (fr.depth[keep].astype(np.int64)[:, None] * 10**14 + np.rint(np.minimum(cost, 9999) * 100).astype(np.int64) * 10**8
               + keep[:, None] * 100 + np.arange(k)[None, :]).ravel()
        order = np.argsort(ion, kind="stable")
        ion, key = ion[order], key[order]
        lo, hi = np.searchsorted(ion, lo_mz, "left"), np.searchsorted(ion, hi_mz, "right")
        found = hi > lo
        if not found.any():
            continue
        bounds = np.stack([lo[found], np.minimum(hi[found], len(ion) - 1)], 1).ravel()
        best = np.minimum.reduceat(key, bounds)[::2]
        last = hi[found] == len(ion)                         # a window running to the end: reduceat stopped one short
        if last.any():
            best[last] = np.minimum.accumulate(key[::-1])[::-1][lo[found][last]]
        j = np.flatnonzero(found)
        depth, row, which = best // 10**14, (best % 10**8) // 100, best % 100
        a, b = cuts(fr)
        word = (depth + 1) | (a[row] << 2) | (b[row] << 6) | ((which // n_off + 1) << 10) | ((which % n_off > 0).astype(np.int64) << 13) \
            | ((hi[found] - lo[found] > 1).astype(np.int64) << 14)
        one = depth == 1                                     # a piece of one cleavage: is its other side in the spectrum?
        if one.any():
            other = frag.mass_of(fr) - fr.mass[row[one]]
            target = other[:, None] + delta[None, :]
            first, after = np.searchsorted(sorted_mz, target - tol, "left"), np.searchsorted(sorted_mz, target + tol, "right")
            own = place[j[one]][:, None]
            seen = ((after - first) - ((first <= own) & (own < after))) > 0     # a peak other than this one
            pair = seen.any(1) & (other >= fragtree.MIN_FRAGMENT_MASS)
            word[one] |= pair.astype(np.int64) << 15
        out[i, j] = word.astype(np.uint16)
        rows[i, j] = row
    return out, rows


def spectrum_codes(frs: list, spectra: list[tuple]) -> list:
    """For every spectrum of the query, [candidates, its peaks] uint16."""
    return [codes(frs, mz, adduct) for mz, _, adduct, _ in spectra]


def query_codes(frs: list, spectra: list[tuple], got: list | None = None) -> np.ndarray:
    """[candidates, every peak of the query's spectra in order] uint16."""
    got = spectrum_codes(frs, spectra) if got is None else got
    return np.concatenate(got, 1) if got else np.zeros((len(frs), 0), np.uint16)


def plain(rich) -> np.ndarray:
    """casmi26.zero.frag's codes (0..3) of rich codes."""
    return (np.asarray(rich) & 3).astype(np.uint8)


def groups(shares: bool = False) -> tuple:
    """The groups a judge reads: xrich's, and with `shares` the simulator's two."""
    return GROUPS + S_GROUPS if shares else GROUPS


def n_values(shares: bool = False) -> int:
    return N_VALUES + S_VALUES if shares else N_VALUES


def share_bytes(share: np.ndarray, lost: np.ndarray, sizes) -> np.ndarray:
    """[candidates, peaks] uint8: the simulator's byte of every (candidate, peak), from casmi26.zero.sim.peak_table's
    share [candidates, peaks] and lost [candidates, spectra]; sizes: the peaks of each spectrum, in order."""
    share = np.asarray(share, np.float64)
    out = np.searchsorted(SHARE_EDGES, share, "left").astype(np.uint8)                 # 0..15
    lost = np.asarray(lost, np.float64)
    step = np.where(np.isfinite(lost), 1 + np.searchsorted(LOST_EDGES, np.nan_to_num(lost, nan=0.0), "left"), 0).astype(np.uint8)   # 0, 1..7
    if out.shape[1]:
        out |= np.repeat(step, np.asarray(sizes, np.int64), axis=1) << 4
    return out


def join(rich: np.ndarray, sbytes: np.ndarray) -> np.ndarray:
    """The code a judge of both reads: xrich's sixteen bits and the simulator's byte above them (int64, same shape)."""
    rich, sbytes = np.asarray(rich), np.asarray(sbytes)
    if rich.shape != sbytes.shape:
        raise ValueError(f"the codes are {rich.shape} and the simulator's bytes {sbytes.shape}: not the same candidates and peaks")
    return rich.astype(np.int64) | (sbytes.astype(np.int64) << 16)


def words(rich, shares: bool = False) -> list:
    """For every group, where the value of each code's word stands among the values of a peak (same shape as rich).
    With `shares` the codes are joined ones (`join`) and the simulator's groups follow xrich's."""
    c = np.asarray(rich).astype(np.int64)
    out, at = [], 0
    for _, first, bits, size in groups(shares):
        out.append(((c >> first) & ((1 << bits) - 1)) + at)
        at += size
    return out


def total(values: np.ndarray, rich: np.ndarray) -> np.ndarray:
    """[candidates] float32: the sum over the peaks and the groups of the value of each candidate's word (values
    [peaks, N_VALUES], rich [candidates, peaks]; values [peaks, N_VALUES + S_VALUES] with joined codes)."""
    if not rich.shape[1]:
        return np.zeros(len(rich), np.float32)
    if values.shape[1] not in (N_VALUES, N_VALUES + S_VALUES):
        raise ValueError(f"{values.shape[1]} values a peak: a judge of rich codes gives {N_VALUES}, one that reads a simulator {N_VALUES + S_VALUES}")
    peaks = np.arange(rich.shape[1])[None, :]
    return sum(values[peaks, w] for w in words(rich, values.shape[1] != N_VALUES)).sum(1).astype(np.float32)


def describe(word: int) -> dict:
    """One code in words (for the tests and for a person reading a file)."""
    w = int(word)
    get = {name: (w >> first) & ((1 << bits) - 1) for name, first, bits, _ in GROUPS}
    classes = {0: None, **{i + 1: c for i, c in enumerate(fragtree.BOND_CLASSES)}, RING_SINGLE: "ring opened", RING_OTHER: "ring opened (aromatic or double)"}
    return {"depth": get["depth"], "cut_a": classes.get(get["cut_a"]), "cut_b": classes.get(get["cut_b"]),
            "shift": int(frag.SHIFTS[get["shift"] - 1]) if get["shift"] else None, "metal": bool(get["metal"]), "several": bool(get["several"]),
            "pair": bool(get["pair"]), **({"share": (w >> 16) & 15, "lost": (w >> 20) & 7} if w >> 16 else {})}
