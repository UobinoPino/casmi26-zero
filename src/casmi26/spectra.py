"""Peak lists stored as one CSR block, vectorised cleaning, and spectral entropy similarity.

Many spectra live in three flat arrays: ``offsets`` (n + 1), ``mz`` and ``intensity``; spectrum ``i``
is ``mz[offsets[i]:offsets[i + 1]]``. Cleaning follows the entropy-search recipe (Li et al. 2021,
2023; the `ms_entropy` package) in the same order: drop peaks near or above the precursor, merge
peaks closer than twice the matching tolerance, drop peaks under 1% of the base peak, keep the
strongest peaks, normalise to sum 1 and apply entropy weighting. Once peaks within a spectrum are at
least ``2 * tol`` apart, each peak matches at most one peak of the other spectrum, so similarity
reduces to a vectorised sum over matched pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Spectra:
    offsets: np.ndarray  # int64, length n + 1
    mz: np.ndarray  # float32, sorted within each spectrum after `clean`
    intensity: np.ndarray  # float32

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.mz[a:b], self.intensity[a:b]

    def subset(self, idx) -> Spectra:
        """Spectra idx[0], idx[1], ... (repeats allowed) as a new block."""
        idx = np.asarray(idx, dtype=np.int64)
        starts, lens = self.offsets[idx], self.lengths()[idx]
        gather = _ranges(starts, lens)
        return Spectra(_offsets(lens), self.mz[gather], self.intensity[gather])

    @staticmethod
    def empty() -> Spectra:
        return Spectra(np.zeros(1, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32))

    @staticmethod
    def concat(parts: list[Spectra]) -> Spectra:
        if not parts:
            return Spectra.empty()
        return Spectra(
            _offsets(np.concatenate([p.lengths() for p in parts])),
            np.concatenate([p.mz for p in parts]),
            np.concatenate([p.intensity for p in parts]),
        )

    @staticmethod
    def from_lists(mz_lists, intensity_lists) -> Spectra:
        """From per-spectrum sequences, e.g. two columns of a small DataFrame."""
        mz_lists, intensity_lists = list(mz_lists), list(intensity_lists)
        if not mz_lists:
            return Spectra.empty()
        lens = np.array([min(len(m), len(v)) for m, v in zip(mz_lists, intensity_lists)], np.int64)
        mz = np.concatenate([np.asarray(m, np.float64)[:n] for m, n in zip(mz_lists, lens)])
        it = np.concatenate([np.asarray(v, np.float64)[:n] for v, n in zip(intensity_lists, lens)])
        return Spectra(_offsets(lens), mz.astype(np.float32), it.astype(np.float32))


def _offsets(lengths: np.ndarray) -> np.ndarray:
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return offsets


def _ranges(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + l) for every (s, l), without a Python loop."""
    starts = np.asarray(starts, dtype=np.int64)
    lens = np.asarray(lens, dtype=np.int64)
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(lens)
    return np.repeat(starts - (ends - lens), lens) + np.arange(total, dtype=np.int64)


def clean(
    raw: Spectra,
    precursor_mz=None,
    tol_da: float = 0.02,
    min_diff_da: float | None = None,
    noise: float = 0.01,
    max_peaks: int = 100,
    precursor_window_da: float = 1.6,
    weighting: bool = True,
    centroid: str = "greedy",
) -> Spectra:
    """Clean every spectrum at once; returns float32 spectra sorted by m/z whose intensities sum to 1.

    Steps, per spectrum: keep positive finite peaks; drop m/z > precursor - 1.6 (skipped where the
    precursor is unknown or not positive); centroid peaks closer than ``min_diff_da`` (default
    ``2 * tol_da``); drop peaks under ``noise`` x the base peak; keep the
    ``max_peaks`` strongest; normalise; if the spectral entropy is below 3, raise intensities to
    the power 0.25 + 0.25 * entropy and renormalise. A spectrum can end up empty.

    centroid="greedy" merges like ms_entropy (strongest peak first; a Python loop over the few
    spectra that need it); centroid="merge" merges every run of close peaks at once (vectorised,
    for bulk use where exact ms_entropy parity does not matter).
    """
    n = len(raw)
    min_diff = 2 * tol_da if min_diff_da is None else min_diff_da
    spec = np.repeat(np.arange(n, dtype=np.int64), raw.lengths())
    mz = np.asarray(raw.mz, dtype=np.float64)
    it = np.asarray(raw.intensity, dtype=np.float64)

    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if precursor_mz is not None and precursor_window_da is not None:
        limit = np.asarray(precursor_mz, dtype=np.float64) - precursor_window_da
        limit = np.where(np.isfinite(limit) & (limit > 0), limit, np.inf)
        keep &= mz <= limit[spec]
    spec, mz, it = spec[keep], mz[keep], it[keep]

    # Centroid the spectra that have peaks closer than min_diff (usually few), as ms_entropy does.
    order = np.lexsort((mz, spec))
    spec, mz, it = spec[order], mz[order], it[order]
    if len(mz) and min_diff > 0 and centroid == "merge":
        starts = np.ones(len(mz), dtype=bool)
        starts[1:] = (spec[1:] != spec[:-1]) | (np.diff(mz) >= min_diff)
        cluster = np.cumsum(starts) - 1
        merged = np.bincount(cluster, weights=it)
        mz = np.bincount(cluster, weights=mz * it) / merged
        spec, it = spec[starts], merged
    elif len(mz) and min_diff > 0:
        close = (spec[1:] == spec[:-1]) & (np.diff(mz) < min_diff)
        if close.any():
            need = np.zeros(n, dtype=bool)
            need[spec[1:][close]] = True
            ids = np.flatnonzero(need)
            lo, hi = np.searchsorted(spec, ids, "left"), np.searchsorted(spec, ids, "right")
            done = [_centroid(mz[a:b], it[a:b], min_diff) for a, b in zip(lo, hi)]
            rest = ~need[spec]
            spec = np.concatenate([spec[rest], np.repeat(ids, [len(m) for m, _ in done])])
            mz = np.concatenate([mz[rest], *(m for m, _ in done)])
            it = np.concatenate([it[rest], *(v for _, v in done)])
            order = np.lexsort((mz, spec))
            spec, mz, it = spec[order], mz[order], it[order]

    if noise > 0 and len(it):
        base = np.zeros(n)
        np.maximum.at(base, spec, it)
        keep = it >= noise * base[spec]
        spec, mz, it = spec[keep], mz[keep], it[keep]

    if max_peaks and max_peaks > 0 and len(it):
        order = np.lexsort((-it, spec))  # strongest first within each spectrum
        spec_sorted = spec[order]
        rank = np.arange(len(order)) - np.searchsorted(spec_sorted, spec_sorted, side="left")
        keep = np.zeros(len(it), dtype=bool)
        keep[order[rank < max_peaks]] = True
        spec, mz, it = spec[keep], mz[keep], it[keep]

    if len(it):
        it = it / np.bincount(spec, weights=it, minlength=n)[spec]
        if weighting:
            entropy = np.bincount(spec, weights=-it * np.log(it), minlength=n)
            power = np.where(entropy < 3.0, 0.25 + 0.25 * entropy, 1.0)
            it = it ** power[spec]
            it = it / np.bincount(spec, weights=it, minlength=n)[spec]

    return Spectra(
        _offsets(np.bincount(spec, minlength=n)), mz.astype(np.float32), it.astype(np.float32)
    )


def _centroid(mz: np.ndarray, it: np.ndarray, min_diff: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy centroiding of one m/z-sorted spectrum, as in ms_entropy: from the strongest peak
    down, merge every peak within min_diff of it into one intensity-weighted peak; repeat until
    all gaps are at least min_diff."""
    while len(mz) > 1 and np.diff(mz).min() < min_diff:
        work = it.copy()
        new_mz, new_it = [], []
        for i in np.argsort(it)[::-1]:
            if work[i] <= 0:
                continue
            a = np.searchsorted(mz, mz[i] - min_diff, "left")
            b = np.searchsorted(mz, mz[i] + min_diff, "right")
            total = work[a:b].sum()
            new_mz.append((mz[a:b] * work[a:b]).sum() / total)
            new_it.append(total)
            work[a:b] = 0
        order = np.argsort(new_mz)
        mz, it = np.asarray(new_mz)[order], np.asarray(new_it)[order]
    return mz, it


def _xlog2x(x: np.ndarray) -> np.ndarray:
    return x * np.log2(x)


def entropy_similarity(q_mz, q_int, refs: Spectra, tol_da: float = 0.02) -> np.ndarray:
    """Entropy similarity (0-1) of one cleaned query spectrum against every cleaned reference.

    S = 1/2 * sum over matched peak pairs of f(a + b) - f(a) - f(b), with f(x) = x log2 x.
    Both sides must come from `clean` with the same tolerance, so that matches are unique; with
    `weighting=True` there this is the weighted entropy similarity of Li et al. (2021).
    """
    n_ref = len(refs)
    q_mz = np.asarray(q_mz, dtype=np.float64)
    if n_ref == 0 or len(q_mz) == 0 or len(refs.mz) == 0:
        return np.zeros(n_ref)
    q_int = np.asarray(q_int, dtype=np.float64)
    r_mz = refs.mz.astype(np.float64)

    pos = np.searchsorted(q_mz, r_mz)
    left = np.clip(pos - 1, 0, len(q_mz) - 1)
    right = np.clip(pos, 0, len(q_mz) - 1)
    d_left, d_right = np.abs(r_mz - q_mz[left]), np.abs(r_mz - q_mz[right])
    nearest = np.where(d_left <= d_right, left, right)
    matched = np.minimum(d_left, d_right) <= tol_da
    if not matched.any():
        return np.zeros(n_ref)

    a = q_int[nearest[matched]]
    b = refs.intensity[matched].astype(np.float64)
    gain = _xlog2x(a + b) - _xlog2x(a) - _xlog2x(b)
    owner = np.repeat(np.arange(n_ref), refs.lengths())[matched]
    return np.clip(0.5 * np.bincount(owner, weights=gain, minlength=n_ref), 0.0, 1.0)
