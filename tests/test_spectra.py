"""Vectorised cleaning and entropy similarity, cross-checked against the ms_entropy reference."""

import numpy as np
import pytest

from casmi26.spectra import Spectra, _ranges, clean, entropy_similarity

TOL = 0.02


def random_spectrum(rng, precursor, n_peaks=40, close_pairs=3):
    """Peaks at least 0.1 Da apart, plus a few isolated pairs closer than 2 * TOL."""
    grid = np.sort(rng.choice(np.arange(50.0, precursor + 3.0, 0.1), n_peaks, replace=False))
    mz = grid + rng.uniform(-0.01, 0.01, n_peaks)
    intensity = rng.lognormal(0, 1.5, n_peaks)
    pairs = rng.choice(n_peaks, close_pairs, replace=False)
    mz = np.concatenate([mz, mz[pairs] + 0.015])
    intensity = np.concatenate([intensity, intensity[pairs] * 0.5])
    return mz, intensity


def reference_clean(mz, intensity, precursor, ms_entropy):
    peaks = np.column_stack([mz, intensity]).astype(np.float32)
    peaks = ms_entropy.clean_spectrum(
        peaks,
        max_mz=precursor - 1.6,
        noise_threshold=0.01,
        min_ms2_difference_in_da=2 * TOL,
        max_peak_num=100,
    )
    return ms_entropy.apply_weight_to_intensity(peaks)


def test_ranges():
    np.testing.assert_array_equal(
        _ranges(np.array([5, 0, 9]), np.array([2, 0, 3])), [5, 6, 9, 10, 11]
    )
    assert len(_ranges(np.array([], np.int64), np.array([], np.int64))) == 0


def test_subset_and_concat():
    s = Spectra.from_lists([[1.0, 2.0], [], [3.0, 4.0, 5.0]], [[1, 1], [], [1, 2, 3]])
    sub = s.subset([2, 0, 2])
    assert list(sub.lengths()) == [3, 2, 3]
    np.testing.assert_array_equal(sub.peaks(1)[0], [1.0, 2.0])
    both = Spectra.concat([s, sub])
    assert len(both) == 6 and both.peaks(5)[1].tolist() == [1, 2, 3]


def test_clean_matches_ms_entropy():
    ms_entropy = pytest.importorskip("ms_entropy")
    rng = np.random.default_rng(0)
    precursors = rng.uniform(250, 900, 25)
    raw = [random_spectrum(rng, p, n_peaks=int(rng.integers(5, 150))) for p in precursors]
    ours = clean(Spectra.from_lists(*zip(*raw)), precursors, tol_da=TOL)
    for i, ((mz, it), p) in enumerate(zip(raw, precursors)):
        expected = reference_clean(mz, it, p, ms_entropy)
        got_mz, got_it = ours.peaks(i)
        np.testing.assert_allclose(got_mz, expected[:, 0], atol=1e-4)
        np.testing.assert_allclose(got_it, expected[:, 1], rtol=1e-4, atol=1e-6)


def test_similarity_matches_ms_entropy():
    ms_entropy = pytest.importorskip("ms_entropy")
    rng = np.random.default_rng(1)
    query_mz, query_it = random_spectrum(rng, 500.0)
    refs_raw = []
    for _ in range(30):  # references sharing part of the query's peaks, shifted within tolerance
        mz, it = random_spectrum(rng, 500.0, n_peaks=30)
        shared = rng.random(len(query_mz)) < rng.uniform(0, 1)
        mz = np.concatenate([mz, query_mz[shared] + rng.uniform(-0.015, 0.015, shared.sum())])
        it = np.concatenate([it, query_it[shared] * rng.lognormal(0, 0.3, shared.sum())])
        refs_raw.append((mz, it))
    precursors = np.full(len(refs_raw), 500.0)

    query = clean(Spectra.from_lists([query_mz], [query_it]), [500.0], tol_da=TOL)
    refs = clean(Spectra.from_lists(*zip(*refs_raw)), precursors, tol_da=TOL)
    sims = entropy_similarity(*query.peaks(0), refs, tol_da=TOL)

    q_ref = reference_clean(query_mz, query_it, 500.0, ms_entropy)
    for i, (mz, it) in enumerate(refs_raw):
        r_ref = reference_clean(mz, it, 500.0, ms_entropy)
        expected = ms_entropy.calculate_unweighted_entropy_similarity(
            q_ref, r_ref, ms2_tolerance_in_da=TOL, clean_spectra=False
        )
        assert sims[i] == pytest.approx(expected, abs=2e-4)
    assert sims.max() > 0.3 and sims.min() >= 0.0


def test_identity_and_edge_cases():
    rng = np.random.default_rng(2)
    mz, it = random_spectrum(rng, 400.0)
    s = clean(Spectra.from_lists([mz, [], [399.5]], [it, [], [1.0]]), [400.0, 300.0, 400.0])
    assert s.lengths()[1] == 0 and s.lengths()[2] == 0  # empty input; only a precursor-region peak
    assert np.isclose(s.peaks(0)[1].sum(), 1.0)
    sims = entropy_similarity(*s.peaks(0), s)
    assert sims[0] == pytest.approx(1.0, abs=1e-5) and sims[1] == 0 and sims[2] == 0
    assert entropy_similarity(np.zeros(0), np.zeros(0), s).tolist() == [0, 0, 0]


def test_unknown_precursor_keeps_peaks():
    s = clean(Spectra.from_lists([[100.0, 200.0]], [[1.0, 1.0]]), [np.nan])
    assert s.lengths()[0] == 2


def test_clean_matches_ms_entropy_on_dense_spectra():
    """Chains of close peaks (profile-like data) are centroided greedily, as ms_entropy does."""
    ms_entropy = pytest.importorskip("ms_entropy")
    rng = np.random.default_rng(3)
    raw = [
        (np.array([100.000, 100.035, 100.070, 100.105]), np.array([10.0, 1.0, 1.0, 10.0])),
    ]
    for _ in range(40):
        centres = rng.uniform(60, 480, int(rng.integers(3, 40)))
        mz = np.concatenate([c + np.arange(-4, 5) * rng.uniform(0.004, 0.02) for c in centres])
        it = np.concatenate(
            [rng.lognormal(0, 1) * np.exp(-0.5 * np.arange(-4, 5) ** 2) for _ in centres]
        )
        raw.append((mz, it))
    precursors = np.full(len(raw), 500.0)
    ours = clean(Spectra.from_lists(*zip(*raw)), precursors, tol_da=TOL)
    for i, (mz, it) in enumerate(raw):
        expected = reference_clean(mz, it, 500.0, ms_entropy)
        got_mz, got_it = ours.peaks(i)
        assert len(got_mz) == len(expected), i
        np.testing.assert_allclose(got_mz, expected[:, 0], atol=1e-3)
        np.testing.assert_allclose(got_it, expected[:, 1], rtol=1e-3, atol=1e-5)
    assert len(ours.peaks(0)[0]) == 2  # two strong peaks bridged by weak ones stay apart


def test_non_positive_precursor_disables_the_filter():
    s = clean(Spectra.from_lists([[100.0, 200.0]], [[1.0, 1.0]]), [0.0])
    assert s.lengths()[0] == 2
