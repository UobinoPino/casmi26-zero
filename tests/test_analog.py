"""Analog propagation: the inverted peak index and the hybrid search."""

import numpy as np
import pandas as pd
import pytest

from casmi26.analog import AnalogIndex, AnalogParams, HybridSearch, fingerprint, tanimoto
from casmi26.data import TRAIN
from casmi26.library import main as library_main
from casmi26.spectra import Spectra, clean, entropy_similarity
from casmi26.submission import validate as validate_submission
from casmi26.synthetic import truth
from casmi26.validate import main as validate_main

TOL = 0.01


def random_spectra(rng, n, precursor=400.0):
    mzs, its = [], []
    for _ in range(n):
        k = int(rng.integers(5, 30))
        mzs.append(np.sort(rng.choice(np.arange(50.0, precursor, 0.05), k, replace=False)))
        its.append(rng.lognormal(0, 1, k))
    return Spectra.from_lists(mzs, its)


def test_index_matches_direct_and_shifted_similarity():
    rng = np.random.default_rng(0)
    reps = clean(random_spectra(rng, 40), np.full(40, 400.0), tol_da=TOL)
    masses = rng.uniform(300, 500, 40)
    index = AnalogIndex(np.arange(40), np.arange(40), masses, reps, TOL)
    # a query built from representative 7, shifted by +14.016 (one CH2) on half of its peaks
    mz, it = reps.peaks(7)
    q_mass = masses[7] + 14.01565
    q_mz = np.where(np.arange(len(mz)) % 2 == 0, mz + 14.01565, mz)
    query = clean(Spectra.from_lists([q_mz], [it]), [np.inf], tol_da=TOL, weighting=False)
    q_mz, q_it = query.peaks(0)

    sims = index.similarity(q_mz, q_it, q_mass)
    direct = entropy_similarity(q_mz, q_it, reps, TOL)
    shifted_reps = Spectra(
        reps.offsets, reps.mz + np.repeat(q_mass - masses, reps.lengths()), reps.intensity
    )
    shifted = entropy_similarity(q_mz, q_it, shifted_reps, TOL)
    np.testing.assert_allclose(sims, np.maximum(direct, shifted), atol=1e-5)
    assert np.argmax(sims) == 7 and 0.2 < sims[7] < 1.0


def test_fingerprints_and_tanimoto():
    a = np.unpackbits(fingerprint("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"))[None].astype(np.float32)
    b = np.unpackbits(fingerprint("O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12"))[None].astype(np.float32)
    assert tanimoto(a, a)[0, 0] == pytest.approx(1.0)
    assert 0.2 < tanimoto(a, b)[0, 0] < 0.9
    assert fingerprint("not a smiles") is None


def write_database(path):
    pd.DataFrame(
        {
            "smiles": [
                "O=C(OCC)c1ccccc1",  # a gold answer
                "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",  # a gold answer, with stereo
                "OC(=O)Cc1ccc(C)cc1",
                "COC(=O)c1ccc(C)cc1",
                "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            ],
            "formula": ["C9H10O2", "C6H12O6", "C9H10O2", "C9H10O2", "C15H10O6"],
        }
    ).to_csv(path, index=False)


def test_hybrid_validation_has_no_leaks(synthetic_data, tmp_path):
    write_database(tmp_path / "db.csv")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    record = validate_main([*args, "--database", str(tmp_path / "db.csv"), "--tag", "h"])
    summary = record["summary"]
    assert summary["C3"]["mrr"] == 0.0  # the stereo copy of glucose must be recognised as X
    assert summary["C1"]["mrr"] > 0.8
    assert summary["C2"]["mrr"] > 0.0
    assert record["params"]["analog"]["n_analogs"] == AnalogParams.from_defaults().n_analogs


def test_hybrid_search_ranks_database_candidates(synthetic_data):
    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20))
    from casmi26.data import TEST, load_queries
    from casmi26.library import make_queries

    meta, spectra, raw = load_queries(synthetic_data / TEST)
    query = make_queries(meta, spectra, raw=raw)[0]
    search.prepare([query.mass])
    extra = pd.DataFrame({"smiles": ["CCCCCCCCCC(=O)O"], "mass": [query.mass]})
    table = search.rank(query, extra=extra, details=True)
    assert {"library", "analog", "score"} <= set(table.columns)
    assert table["score"].is_monotonic_decreasing or table["tier"].nunique() > 1
    assert (table.loc[table["struct"] == -1, "library"] == 0).all()


def test_submission_with_database(synthetic_data, tmp_path):
    write_database(tmp_path / "db.csv")
    out = library_main(
        ["--data", str(synthetic_data), "--out", str(tmp_path / "sub.csv"),
         "--database", str(tmp_path / "db.csv")]
    )  # fmt: skip
    validate_submission(pd.read_csv(out), list(truth()))


def test_hybrid_mode_counts_each_query_peak_once():
    rng = np.random.default_rng(1)
    reps = clean(random_spectra(rng, 30), np.full(30, 400.0), tol_da=TOL)
    masses = rng.uniform(300, 500, 30)
    index = AnalogIndex(np.arange(30), np.arange(30), masses, reps, TOL)
    mz, it = reps.peaks(3)
    shift = 15.9949
    q_mz = np.where(np.arange(len(mz)) % 2 == 0, mz + shift, mz)
    query = clean(Spectra.from_lists([q_mz], [it]), [np.inf], tol_da=TOL, weighting=False)
    best_of_two = index.similarity(*query.peaks(0), masses[3] + shift, "max")
    hybrid = index.similarity(*query.peaks(0), masses[3] + shift, "hybrid")
    assert np.all(hybrid >= best_of_two - 1e-9)
    assert hybrid[3] > best_of_two[3] + 0.1  # both halves of the spectrum now count
    assert hybrid[3] == pytest.approx(1.0, abs=0.05)


def test_fragments_explain_their_own_ions():
    from casmi26.chem import PROTON
    from casmi26.fragments import explained, fragment_masses

    frag = fragment_masses("OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O")  # arbutin: sugar + hydroquinone
    hydroquinone = 110.0368
    assert (
        np.min(np.abs(frag - hydroquinone)) < 0.01
        or np.min(np.abs(frag - hydroquinone + 1.008)) < 0.01
    )
    assert explained(frag, [hydroquinone + PROTON], [1.0], +1) == 1.0
    assert explained(frag, [77.777], [1.0], +1) == 0.0


def test_parallel_ranking_matches_serial(synthetic_data):
    from casmi26.analog import rank_all
    from casmi26.data import TEST, load_queries
    from casmi26.library import make_queries

    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20))
    meta, spectra, raw = load_queries(synthetic_data / TEST)
    queries = make_queries(meta, spectra, raw=raw)
    search.prepare([q.mass for q in queries])
    assert rank_all(search, queries, workers=2) == rank_all(search, queries, workers=1)


def test_sweep_runs_and_writes_nothing_by_default(synthetic_data, tmp_path):
    write_database(tmp_path / "db.csv")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    record = validate_main([*args, "--database", str(tmp_path / "db.csv"), "--sweep", "--tag", "s"])
    sweep = record["sweep"]
    assert sweep["tuned"]["objective"] >= sweep["default"]["objective"]
    assert set(sweep) >= {"cv_default", "cv_tuned", "default", "tuned"}
    assert record["summary"]["C3"]["mrr"] == 0.0


def test_one_failing_molecule_falls_back_alone(synthetic_data, monkeypatch):
    from casmi26.analog import rank_all
    from casmi26.data import TEST, load_queries
    from casmi26.library import make_queries

    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20))
    meta, spectra, raw = load_queries(synthetic_data / TEST)
    queries = make_queries(meta, spectra, raw=raw)
    search.prepare([q.mass for q in queries])
    normal = rank_all(search, queries, workers=1)
    bad = queries[1].molecule_id
    original = HybridSearch.evidence

    def broken(self, query, *args, **kwargs):
        if query.molecule_id == bad:
            raise ValueError("boom")
        return original(self, query, *args, **kwargs)

    monkeypatch.setattr(HybridSearch, "evidence", broken)
    logs = []
    out = rank_all(search, queries, workers=1, log=logs.append)
    assert out[0] == normal[0] and out[2:] == normal[2:]
    assert out[1][0] and "library only" in logs[0] and "boom" in logs[1]
    with pytest.raises(ValueError):
        rank_all(search, queries, workers=1, strict=True)


def test_hard_class2_hides_relatives(synthetic_data, tmp_path):
    write_database(tmp_path / "db.csv")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    args += ["--database", str(tmp_path / "db.csv"), "--classes", "C2,C2h"]
    record = validate_main([*args, "--hard-tanimoto", "0.3", "--tag", "hard"])
    results = pd.read_csv(next(tmp_path.glob("*_hard.csv")))
    c2 = results[results["class"] == "C2"].set_index("molecule")
    c2h = results[results["class"] == "C2h"].set_index("molecule")
    assert (c2["n_relatives_hidden"] == 0).all() and (c2h["n_relatives_hidden"] > 0).any()
    assert record["summary"]["C2h"]["n"] == record["summary"]["C2"]["n"]
    assert c2h["n_database"].ge(1).all()  # X still reachable through the database


def test_pool_probes_split_candidates(synthetic_data, tmp_path):
    from casmi26.analog import rank_all
    from casmi26.data import TEST, load_queries
    from casmi26.databases import load_database
    from casmi26.library import make_queries

    write_database(tmp_path / "db.csv")
    search = HybridSearch(
        synthetic_data / TRAIN,
        analog=AnalogParams(n_analogs=20),
        database=load_database(tmp_path / "db.csv"),
    )
    meta, spectra, raw = load_queries(synthetic_data / TEST)
    queries = make_queries(meta, spectra, raw=raw)
    search.prepare([q.mass for q in queries])
    train_smiles = set(search.structures.smiles)
    full = rank_all(search, queries, workers=1)
    train = rank_all(search, queries, workers=1, pool="train")
    db = rank_all(search, queries, workers=1, pool="database")
    for (smiles, _), (t_smiles, _), (d_smiles, _) in zip(full, train, db):
        assert set(t_smiles) <= train_smiles and not set(d_smiles) & train_smiles
        assert set(t_smiles) | set(d_smiles) >= set(smiles[:5])
    with pytest.raises(ValueError):
        rank_all(search, queries, workers=1, pool="chemspider")

    out = tmp_path / "s.csv"
    args = ["--data", str(synthetic_data), "--out", str(out), "--no-ranker", "--pool", "train"]
    library_main([*args, "--database", str(tmp_path / "db.csv")])
    guesses = {g for field in pd.read_csv(out)["smiles"] for g in field.split(";")}
    assert guesses <= train_smiles | {"C"}


def test_pubchem_route_stage_one_and_sources(synthetic_data, tmp_path):
    """COCONUT + a mass-sorted PubChem file: windows, source labels, the stage-one cut (its
    recall is reported, the answer is never protected) and the PubChem penalty."""
    import gzip

    import pyarrow.parquet as pq
    from rdkit import Chem

    from casmi26.databases import build_pubchem, build_pubchem_smiles
    from casmi26.fpmodel import random_model

    write_database(tmp_path / "coconut.csv")
    isomers = [
        "CCOC(=O)c1ccccc1",
        "CC(=O)OCc1ccccc1",
        "COC(=O)Cc1ccccc1",
        "Cc1ccc(C(=O)OC)cc1",
        "CC(C)(O)c1ccccc1O",
        "COc1ccccc1CC=O",
        "CCc1ccc(C(=O)O)cc1",
        "Cc1cccc(C)c1C(=O)O",
        "OCC1OC(O)C(O)C(O)C1O",
        "OC1OC(CO)C(O)C(O)C1O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
        "O=c1cc(-c2ccccc2O)oc2cc(O)cc(O)c12",
        "O=c1cc(-c2ccc(O)cc2)oc2ccc(O)c(O)c12",
    ]
    with gzip.open(tmp_path / "keys.gz", "wt") as fh, gzip.open(tmp_path / "smi.gz", "wt") as fs:
        for cid, s in enumerate(isomers, start=1):
            m = Chem.MolFromSmiles(s)
            fh.write(f"{cid}\t{Chem.MolToInchi(m)}\t{Chem.MolToInchiKey(m)}\n")
            fs.write(f"{cid}\t{s}\n")
    build_pubchem(tmp_path / "keys.gz", tmp_path / "pubchem.parquet")
    pubchem = tmp_path / "pubchem_smiles.parquet"
    build_pubchem_smiles(tmp_path / "smi.gz", tmp_path / "pubchem.parquet", pubchem, row_group=3)
    assert pq.ParquetFile(pubchem).metadata.num_row_groups > 1

    random_model().save(tmp_path / "m.npz")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid",
            "--database", str(tmp_path / "coconut.csv"), "--database", str(pubchem),
            "--fp-model", str(tmp_path / "m.npz"), "--classes", "C1,C2"]  # fmt: skip
    full = validate_main([*args, "--tag", "pc"])
    cut = validate_main([*args, "--set", "db_keep=1", "--tag", "pc1"])
    assert cut["summary"]["C2"]["stage_one_recall"] < 1.0  # three flavone isomers, one kept
    assert "stage_one_recall" in cut["summary"]["C2"]
    assert cut["summary"]["C2"]["stage_one_recall"] <= full["summary"]["C2"]["stage_one_recall"]
    assert full["summary"]["C2"]["stage_one_recall"] == 1.0
    results = pd.read_csv(next(tmp_path.glob("*_pc.csv")))
    assert set(results["answer_source"].dropna()) <= {"coconut", "pubchem", "appended"}
    assert "pubchem" in set(results["answer_source"].dropna())
    penalised = validate_main([*args, "--set", "pubchem_penalty=100", "--tag", "pen"])
    assert penalised["summary"]["C2"]["mrr"] <= full["summary"]["C2"]["mrr"]

    out = tmp_path / "probe.csv"
    library_main(["--data", str(synthetic_data), "--out", str(out), "--no-ranker", "--pool",
                  "pubchem", "--database", str(tmp_path / "coconut.csv"), "--database",
                  str(pubchem), "--fp-model", str(tmp_path / "m.npz")])  # fmt: skip
    guesses = {x for field in pd.read_csv(out)["smiles"] for x in field.split(";")}
    coconut = set(pd.read_csv(tmp_path / "coconut.csv")["smiles"])
    assert guesses - {"C"} and guesses <= set(isomers) | {"C"} and not guesses & coconut


def test_p3_summary():
    from casmi26.analog import p3_summary

    assert p3_summary([None, None]) == ""
    line = p3_summary([0.1, 0.2, 0.5, None, 1.0], threshold=0.3)
    assert "P3 on 4 of 5 molecules" in line and "opened (>= 0.3) 2" in line
    assert ">= 0.5: 50%" in line and "mean 0.45" in line
