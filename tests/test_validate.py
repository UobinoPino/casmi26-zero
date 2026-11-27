"""Class-simulation harness on the synthetic dataset."""

import json

import numpy as np
import pandas as pd

from casmi26.data import TRAIN
from casmi26.library import LibrarySearch
from casmi26.metric import metric_key
from casmi26.synthetic import NP_ONLY
from casmi26.validate import compare, gold_set, main, same_answer


def test_gold_set_groups_tautomers(synthetic_data):
    search = LibrarySearch(synthetic_data / TRAIN)
    s = search.structures
    golds, skipped = gold_set(search)
    assert skipped == 0 and len(golds) == 9
    keto = next(g for g in golds if g.smiles == "CC(=O)c1ccccc1")
    enol = int(np.flatnonzero(s.smiles == "C=C(O)c1ccccc1")[0])
    assert enol in keto.same and len(keto.same) == 2  # different inchikey14, same metric key
    assert set(keto.all_rows) == set(s.rows_of(keto.same))
    x = int(np.flatnonzero(s.smiles == "OCCc1ccccc1")[0])
    assert same_answer(s, x, metric_key("OCCc1ccccc1")).tolist() == [x]  # isomers stay apart


def test_validate_end_to_end(synthetic_data, tmp_path):
    record = main(["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--tag", "lib"])
    summary = record["summary"]
    assert summary["C1"]["n"] == 8  # the np-examples-only molecule cannot be class 1
    assert summary["C1"]["mrr"] > 0.9
    assert summary["C2"]["mrr"] == summary["C3"]["mrr"] == 0.0  # no database: X is unreachable
    assert set(summary["mixes"]) == {"15/55/30", "15/45/40", "15/35/50"}

    oracle = main(
        ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--database", "oracle"]
    )
    assert summary["C1"]["mrr"] > oracle["summary"]["C2"]["mrr"] > 0.0  # X back, without spectra
    assert oracle["summary"]["C3"]["mrr"] == 0.0

    results = pd.read_csv(next(tmp_path.glob("*_lib.csv")))
    assert NP_ONLY not in set(results.loc[results["class"] == "C1", "smiles"])
    c1 = results[results["class"] == "C1"]
    assert (c1["score_true"] > c1["score_best_other"]).all()
    assert json.loads(next(tmp_path.glob("*_lib.json")).read_text())["summary"] == summary

    main(["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "popularity"])
    table = compare(
        [str(next(tmp_path.glob("*popularity*.csv"))), str(next(tmp_path.glob("*_lib.csv")))]
    )
    c1_row = table[table["class"] == "C1"].iloc[0]
    assert c1_row["diff"] > 0 and c1_row["a_better"] == 0


def test_query_library_is_hidden_in_c1(synthetic_data, tmp_path):
    """Queries drawn from enveda-180 must not find themselves among the references."""
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--lib", "enveda-180"]
    record = main([*args, "--classes", "C1", "--tag", "e180"])
    results = pd.read_csv(next(tmp_path.glob("*_e180.csv")))
    assert record["summary"]["C1"]["n"] == len(results) > 5
    assert (results["score_true"] < 0.999).all()  # an identical spectrum would score 1.0


def test_database_file(synthetic_data, tmp_path):
    db = pd.DataFrame(
        {
            "smiles": [
                "O=C(OCC)c1ccccc1",  # a gold answer (ethyl benzoate), written differently
                "OC(=O)Cc1ccc(C)cc1",  # isomers absent from train
                "COC(=O)c1ccc(C)cc1",
                "CCCCCCCCCCCCCCCCCC",
            ],
            "formula": ["C9H10O2", "C9H10O2", "C9H10O2", "C18H38"],
        }
    )
    db.to_csv(tmp_path / "db.csv", index=False)
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--database"]
    record = main([*args, str(tmp_path / "db.csv"), "--tag", "db"])
    results = pd.read_csv(next(tmp_path.glob("*_db.csv")))
    ester = results[results["smiles"] == "CCOC(=O)c1ccccc1"].set_index("class")
    assert ester.loc["C2", "n_database"] == 3  # the file's own copy of X is used, not a duplicate
    assert ester.loc["C3", "n_database"] == 2 and ester.loc["C3", "rr"] == 0  # X removed
    assert ester.loc["C2", "rr"] > 0
    assert record["summary"]["C3"]["mrr"] == 0 and record["summary"]["C1"]["mrr"] > 0.9
    other = results[
        (results["class"] == "C2") & (results["smiles"] == "Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    ]
    assert other["n_database"].item() == 1 and other["rr"].item() > 0  # X added to the database


def test_metric_dedupe_and_isomer_stats():
    import numpy as np
    import pandas as pd

    from casmi26.analog import dedupe_metric
    from casmi26.validate import isomer_stats, rank_of_answer

    # acetone's enol has its own InChIKey but the same tautomer-canonical metric key
    t = pd.DataFrame(
        {
            "smiles": ["C=C(C)O", "CC(C)=O", "CCC=O", "CCCO", "OC1CC1"],
            "key14": ["NARVIWMVBMUEOG", "CSCPPACGZOOCGX", "k3", "k4", "k5"],
            "struct": [0, 1, 2, 3, 4],
            "is_x": [False] * 5,
        }
    )
    out = dedupe_metric(t)
    assert out["smiles"].tolist() == ["C=C(C)O", "CCC=O", "CCCO", "OC1CC1"]
    assert rank_of_answer(out, np.array([3])) == 3
    # answer propanol (C3H8O): the two C3H6O candidates above it are not its isomers
    assert isomer_stats(out, 3, "CCCO") == (1, 0.0)
    # answer cyclopropanol (C3H6O): both C3H6O candidates above it are isomers
    assert isomer_stats(out, 4, "OC1CC1") == (3, 1.0)
    assert np.isnan(isomer_stats(out, 1, "C=C(C)O")[1])
