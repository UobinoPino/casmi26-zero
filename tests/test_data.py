"""Streaming peak loader and metadata helpers."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi26.chem import ADDUCT_DELTA
from casmi26.data import (
    _take_lists,
    load_meta,
    load_peaks,
    neutral_masses,
    peak_columns,
    polarity,
    unknown_adducts,
)
from casmi26.spectra import Spectra, clean


def test_load_peaks_matches_direct_read(synthetic_data):
    path = synthetic_data / "train.parquet"
    table = pq.read_table(path, columns=["ms2_mzs", "ms2_normalized_intensities"]).to_pydict()
    n = len(table["ms2_mzs"])
    rows = np.random.default_rng(0).choice(n, 40, replace=True)  # unsorted, with repeats
    got = load_peaks(path, rows, batch_size=7)
    assert len(got) == len(rows)
    for i, r in enumerate(rows):
        mz, it = got.peaks(i)
        np.testing.assert_allclose(mz, table["ms2_mzs"][r], rtol=1e-6)
        np.testing.assert_allclose(it, table["ms2_normalized_intensities"][r], rtol=1e-6)


def test_load_peaks_cleans_on_the_fly(synthetic_data):
    path = synthetic_data / "train.parquet"
    meta = load_meta(path)
    rows = np.array([5, 1, 3])
    precursor = meta["precursor_mz"].to_numpy()[rows]
    raw = load_peaks(path, rows)
    cleaned = load_peaks(path, rows, precursor, {"tol_da": 0.02})
    expected = clean(raw, precursor, tol_da=0.02)
    np.testing.assert_array_equal(cleaned.offsets, expected.offsets)
    np.testing.assert_allclose(cleaned.intensity, expected.intensity, rtol=1e-6)
    assert all(np.isclose(cleaned.peaks(i)[1].sum(), 1.0) for i in range(3))
    assert all(cleaned.peaks(i)[0].max() <= precursor[i] - 1.6 for i in range(3))


def test_out_of_range_rows(synthetic_data):
    with pytest.raises(IndexError):
        load_peaks(synthetic_data / "train.parquet", [10**9])


def test_take_lists_on_sliced_array_with_nulls():
    arr = pa.array([[1.0, 2.0], [3.0], None, [4.0, 5.0, 6.0]], type=pa.list_(pa.float32())).slice(
        1, 3
    )
    starts, lens, values = _take_lists(arr, np.array([0, 1, 2]))
    assert lens.tolist() == [1, 0, 3]
    assert values[starts[2] : starts[2] + 3].tolist() == [4.0, 5.0, 6.0]
    assert values[starts[0]] == 3.0


def test_meta_polarity_and_masses(synthetic_data):
    meta = load_meta(synthetic_data / "train.parquet")
    assert isinstance(meta["inchikey14"].dtype, pd.CategoricalDtype)
    pol = polarity(meta)
    positive = meta["adduct"].astype(str).str.endswith("+").to_numpy()
    assert (pol[positive] == 1).all() and (pol[~positive] == -1).all()

    frame = pd.DataFrame(
        {
            "precursor_mz": [181.0712, 179.0561, 300.0],
            "adduct": ["[M+H]+", "[M-H]-", "[M+weird]-"],
            "ionization_mode": ["Positive", "NEGATIVE", None],
        }
    )
    masses, known = neutral_masses(frame)
    assert masses[0] == pytest.approx(181.0712 - ADDUCT_DELTA["[M+H]+"])
    assert masses[2] == pytest.approx(300.0 - ADDUCT_DELTA["[M-H]-"])  # unknown: polarity default
    assert known.tolist() == [True, True, False]
    assert polarity(frame).tolist() == [1, -1, -1]
    assert unknown_adducts(frame) == {"[M+weird]-": 1}


def test_peak_column_fallback(tmp_path):
    table = pa.table(
        {
            "mz_values": pa.array([[100.0]], type=pa.list_(pa.float64())),
            "intensity_values": pa.array([[1.0]], type=pa.list_(pa.float64())),
            "precursor_mz": [200.0],
        }
    )
    pq.write_table(table, tmp_path / "x.parquet")
    assert peak_columns(tmp_path / "x.parquet") == ("mz_values", "intensity_values")
    got = load_peaks(tmp_path / "x.parquet", [0])
    assert isinstance(got, Spectra) and got.peaks(0)[0].tolist() == [100.0]
