"""The formula of the piece that explains a peak: the sixteen more bits a (candidate, peak) the judge X3 reads.

casmi26.zero.xrich says how a candidate's best piece explains a peak (how deep, which bond, which hydrogens). It does
not say what the piece is made of. Here that piece's neutral composition (casmi26.fragtree.Fragments.comp) and what
the cut took away from the whole molecule (the neutral loss) become sixteen bits:

  p_o     bits 0-2    oxygens of the piece, 0..7 (7: seven or more)
  p_n     bits 3-4    nitrogens of the piece, 0..3
  p_x     bits 5-6    another heteroatom in the piece: 0 none, 1 sulfur, 2 phosphorus (and no sulfur), 3 a halogen or
                      another element (and neither)
  p_dbe   bits 7-9    rings plus double bonds of the piece, C + Si - (H + halogens) / 2 + (N + P) / 2 + 1, rounded
                      down, 0..7
  l_o     bits 10-12  oxygens the cut took away (the molecule's less the piece's), 0..7
  l_n     bits 13-14  nitrogens it took away, 0..3
  l_x     bit 15      it took away a sulfur, a phosphorus, a halogen or another element

A peak no piece explains, and the whole molecule, have all sixteen at 0 except the piece's own (the whole molecule's
formula, nothing taken away); xrich's depth tells those apart. The candidate's formula is the candidate's own, so the
judge reads nothing it could not read of a structure never measured: a sugar that leaves (five oxygens away, none in
the piece) no longer looks like a carbon chain that breaks.

The judge X3 reads xrich's codes and these bits as one integer: `join` puts them above xrich's sixteen (bits 16-31),
and `total` sums the values of every group's word over the peaks, as xrich.total does for X1.
"""

from __future__ import annotations

import numpy as np

from casmi26 import fragtree
from casmi26.zero import xrich

# (name, first bit, bits, words), in the sixteen bits of this module
F_GROUPS = (("p_o", 0, 3, 8), ("p_n", 3, 2, 4), ("p_x", 5, 2, 4), ("p_dbe", 7, 3, 8), ("l_o", 10, 3, 8), ("l_n", 13, 2, 4), ("l_x", 15, 1, 2))
F_VALUES = sum(g[3] for g in F_GROUPS)
GROUPS3 = xrich.GROUPS + tuple((name, 16 + first, bits, words) for name, first, bits, words in F_GROUPS)   # of the joined code
N_VALUES3 = xrich.N_VALUES + F_VALUES
_E = fragtree.EL_INDEX
_HAL = [_E[e] for e in ("F", "Cl", "Br", "I")]
_OTHER = [i for e, i in _E.items() if e not in ("C", "H", "N", "O", "S", "P")]          # halogens and the rest


def bits(comp: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """[n] uint16: the sixteen bits of pieces of neutral composition comp [n, elements] cut from a molecule of
    composition whole [elements]."""
    c = np.rint(np.asarray(comp, np.float64)).astype(np.int64).reshape(-1, len(fragtree.ELEMENTS))
    if not len(c):
        return np.zeros(0, np.uint16)
    loss = np.maximum(np.rint(np.asarray(whole, np.float64)).astype(np.int64)[None, :] - c, 0)
    o, n = np.minimum(c[:, _E["O"]], 7), np.minimum(c[:, _E["N"]], 3)
    x = np.where(c[:, _E["S"]] > 0, 1, np.where(c[:, _E["P"]] > 0, 2, np.where(c[:, _OTHER].sum(1) > 0, 3, 0)))
    dbe = c[:, _E["C"]] + c[:, _E["Si"]] - (c[:, _E["H"]] + c[:, _HAL].sum(1)) / 2 + (c[:, _E["N"]] + c[:, _E["P"]]) / 2 + 1
    dbe = np.clip(np.floor(dbe), 0, 7).astype(np.int64)
    lo, ln = np.minimum(loss[:, _E["O"]], 7), np.minimum(loss[:, _E["N"]], 3)
    lx = ((loss[:, _E["S"]] + loss[:, _E["P"]] + loss[:, _OTHER].sum(1)) > 0).astype(np.int64)
    return (o | (n << 3) | (x << 5) | (dbe << 7) | (lo << 10) | (ln << 13) | (lx << 15)).astype(np.uint16)


def form(frs: list, rows: np.ndarray) -> np.ndarray:
    """[candidates, peaks] uint16: the bits of the piece at rows [candidates, peaks] (casmi26.zero.xrich.explain; -1:
    no piece, bits 0)."""
    rows = np.asarray(rows)
    out = np.zeros(rows.shape, np.uint16)
    for i, fr in enumerate(frs):
        j = np.flatnonzero(rows[i] >= 0)
        if len(j):
            out[i, j] = bits(np.asarray(fr.comp)[rows[i, j]], fr.whole)
    return out


def spectrum_codes(frs: list, spectra: list[tuple]) -> tuple[list, list]:
    """For every spectrum of the query: xrich's codes [candidates, its peaks] and these bits, same shape."""
    rich, got = [], []
    for mz, _, adduct, _ in spectra:
        c, rows = xrich.explain(frs, mz, adduct)
        rich.append(c)
        got.append(form(frs, rows))
    return rich, got


def join(rich, fbits) -> np.ndarray:
    """The code X3 reads: xrich's sixteen bits and these sixteen above them (int64, same shape)."""
    rich, fbits = np.asarray(rich), np.asarray(fbits)
    if rich.shape != fbits.shape:
        raise ValueError(f"the codes are {rich.shape} and the formula's bits {fbits.shape}: not the same candidates and peaks")
    return rich.astype(np.int64) | (fbits.astype(np.int64) << 16)


def words(joined) -> list:
    """For every group of GROUPS3, where the value of each code's word stands among the values of a peak."""
    c = np.asarray(joined).astype(np.int64)
    out, at = [], 0
    for _, first, nbits, size in GROUPS3:
        out.append(((c >> first) & ((1 << nbits) - 1)) + at)
        at += size
    return out


def total(values: np.ndarray, joined: np.ndarray) -> np.ndarray:
    """[candidates] float32: the sum over the peaks and the groups of the value of each candidate's word (values
    [peaks, N_VALUES3], joined [candidates, peaks])."""
    if values.shape[1] != N_VALUES3:
        raise ValueError(f"{values.shape[1]} values a peak: the judge X3 gives {N_VALUES3}")
    if not joined.shape[1]:
        return np.zeros(len(joined), np.float32)
    peaks = np.arange(joined.shape[1])[None, :]
    return sum(values[peaks, w] for w in words(joined)).sum(1).astype(np.float32)


def describe(word: int) -> dict:
    """The sixteen bits of one piece in words (for the tests and for a person reading a file)."""
    w = int(word)
    get = {name: (w >> first) & ((1 << nbits) - 1) for name, first, nbits, _ in F_GROUPS}
    return {**get, "p_x": {0: None, 1: "S", 2: "P", 3: "other"}[get["p_x"]], "l_x": bool(get["l_x"])}
