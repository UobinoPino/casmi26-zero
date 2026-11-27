"""Library search on the synthetic dataset."""

import numpy as np
import pandas as pd
import pytest

from casmi26.chem import ADDUCT_DELTA, formula_mass
from casmi26.data import TEST, TRAIN, load_queries
from casmi26.library import LibrarySearch, SearchParams, main, make_queries
from casmi26.metric import metric_key, mrr_at_25, split_guesses
from casmi26.spectra import Spectra, clean
from casmi26.submission import validate
from casmi26.synthetic import truth


def solution() -> pd.DataFrame:
    t = truth()
    return pd.DataFrame({"molecule_id": list(t), "smiles": list(t.values())})


def test_structures_and_candidates(synthetic_data):
    search = LibrarySearch(synthetic_data / TRAIN)
    s = search.structures
    assert len(s) == len(set(s.key14)) and s.n_spectra.sum() == (s.row_struct >= 0).sum()
    assert np.all(np.diff(s.sorted_mass) >= 0)
    x = int(np.flatnonzero(s.smiles == "CCOC(=O)c1ccccc1")[0])
    ids, tier = search.candidates(s.mass[x])
    assert x in ids[tier == 0]
    assert set(s.formula[ids[tier == 0]]) == {"C9H10O2"}
    assert len(ids) == 3 * search.params.k or len(ids) == len(s)
    ids_hidden, _ = search.candidates(s.mass[x], hidden_structs=[x])
    assert x not in ids_hidden


def test_library_search_finds_known_molecules(synthetic_data, tmp_path):
    out = main(["--data", str(synthetic_data), "--out", str(tmp_path / "sub.csv")])
    sub = pd.read_csv(out)
    validate(sub, list(truth()))
    guesses = dict(zip(sub["molecule_id"], sub["smiles"].map(split_guesses)))
    for molecule_id, smiles in list(truth().items())[:-1]:  # the last one is absent from train
        assert metric_key(guesses[molecule_id][0]) == metric_key(smiles), molecule_id
    assert mrr_at_25(solution(), sub) == 5 / 6


def test_spectra_beat_popularity(synthetic_data, tmp_path):
    main(["--data", str(synthetic_data), "--out", str(tmp_path / "lib.csv")])
    main(["--data", str(synthetic_data), "--out", str(tmp_path / "pop.csv"), "--no-spectra"])
    library = mrr_at_25(solution(), pd.read_csv(tmp_path / "lib.csv"))
    popularity = mrr_at_25(solution(), pd.read_csv(tmp_path / "pop.csv"))
    assert library > popularity


def test_hidden_rows_and_extra_candidates(synthetic_data):
    search = LibrarySearch(synthetic_data / TRAIN, SearchParams())
    meta, spectra, _ = load_queries(synthetic_data / TEST)
    query = next(q for q in make_queries(meta, spectra) if q.molecule_id == "m002")
    s = search.structures
    x = int(np.flatnonzero(s.smiles == "COC(=O)Cc1ccccc1")[0])

    table = search.rank(query, details=True)
    assert table.loc[0, "struct"] == x and table.loc[0, "score"] > 0.5

    hidden = s.rows_of([x])  # all spectra hidden: X keeps its place in the pool, with no evidence
    table = search.rank(query, hidden_rows=hidden, details=True)
    row = table[table["struct"] == x].iloc[0]
    assert row["score"] == 0 and row["n_spectra"] == 0

    extra = pd.DataFrame({"smiles": ["CCCCCCCCCC"], "mass": [query.mass]})
    table = search.rank(query, hidden_structs=[x], extra=extra, details=True)
    assert x not in set(table["struct"]) and "CCCCCCCCCC" in set(table["smiles"])
    assert table.loc[table["smiles"] == "CCCCCCCCCC", "tier"].item() == 0


def _tiny_library(tmp_path):
    """X measured in positive mode only; its isomer Y in both polarities."""
    x, y = "OCCc1ccccc1", "CC(O)c1ccccc1"
    mass = formula_mass("C8H10O")
    pos, neg = mass + ADDUCT_DELTA["[M+H]+"], mass + ADDUCT_DELTA["[M-H]-"]
    peaks_a = ([51.02, 77.04, 91.05, 105.07], [0.2, 0.5, 1.0, 0.3])
    peaks_b = ([51.02, 65.04, 79.05, 103.05], [0.2, 1.0, 0.6, 0.4])  # shares one peak with A
    peaks_c = ([59.01, 71.01, 93.03], [1.0, 0.4, 0.7])
    rows = [(x, peaks_a, pos, "[M+H]+"), (y, peaks_b, pos, "[M+H]+"), (y, peaks_c, neg, "[M-H]-")]
    pd.DataFrame(
        {
            "ms2_mzs": [p[0] for _, p, _, _ in rows],
            "ms2_normalized_intensities": [p[1] for _, p, _, _ in rows],
            "precursor_mz": [m for _, _, m, _ in rows],
            "adduct": [a for *_, a in rows],
            "ionization_mode": ["positive", "positive", "negative"],
            "inchikey14": ["XXXXXXXXXXXXXX", "YYYYYYYYYYYYYY", "YYYYYYYYYYYYYY"],
            "normalized_smiles": [s for s, *_ in rows],
            "molecular_formula": "C8H10O",
            "ingest_lib": "lib",
        }
    ).to_parquet(tmp_path / "train.parquet")
    query = pd.DataFrame(
        {
            "molecule_id": ["q", "q", "q"],
            "precursor_mz": [pos, neg, pos + 5.0],
            "adduct": ["[M+H]+", "[M-H]-", "[M+strange]+"],  # the last one must not move the mass
            "ionization_mode": ["positive", "negative", "positive"],
        }
    )
    spectra = Spectra.from_lists([peaks_a[0], peaks_c[0], []], [peaks_a[1], peaks_c[1], []])
    return tmp_path / "train.parquet", query, spectra, mass


def test_one_polarity_references_are_not_penalised(tmp_path):
    path, query_meta, raw, mass = _tiny_library(tmp_path)
    search = LibrarySearch(path, SearchParams(alpha=0.5))
    query = make_queries(query_meta, clean(raw, query_meta["precursor_mz"].to_numpy()))[0]
    assert query.mass == pytest.approx(mass, abs=1e-6)  # the unknown adduct was ignored
    table = search.rank(query, details=True)
    top = table.iloc[0]
    assert top["smiles"] == "OCCc1ccccc1" and top["score"] == pytest.approx(1.0, abs=1e-6)
    assert table.iloc[1]["smiles"] == "CC(O)c1ccccc1" and table.iloc[1]["score"] < 1.0


def test_reference_cache_follows_cleaning_settings(tmp_path):
    path, *_ = _tiny_library(tmp_path)
    search = LibrarySearch(path)
    search.prepare([formula_mass("C8H10O")])
    assert len(search.loaded_rows) == 3
    search.params.max_peaks = 2
    search._ensure_loaded(np.array([0]))
    assert search.loaded_rows.tolist() == [0] and search.refs.lengths().max() <= 2
