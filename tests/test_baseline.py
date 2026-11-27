"""End-to-end check of the baseline on a tiny synthetic dataset."""

import pandas as pd

from casmi26.baseline import main
from casmi26.chem import ADDUCT_DELTA, formula_mass
from casmi26.metric import metric_key, mrr_at_25
from casmi26.submission import validate

STRUCTURES = [  # inchikey14 placeholder, SMILES, formula
    ("GLUCOSE", "OCC1OC(O)C(O)C(O)C1O", "C6H12O6"),
    ("FRUCTOSE", "OCC1(O)OCC(O)C(O)C1O", "C6H12O6"),
    ("CAFFEINE", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "C8H10N4O2"),
    ("ETHANOL", "CCO", "C2H6O"),
]


def test_baseline_end_to_end(tmp_path):
    train = pd.DataFrame(
        [(k, s, f) for k, s, f in STRUCTURES for _ in range(2)],
        columns=["inchikey14", "normalized_smiles", "molecular_formula"],
    )
    train.to_parquet(tmp_path / "train.parquet")

    glucose, caffeine = formula_mass("C6H12O6"), formula_mass("C8H10N4O2")
    test = pd.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m2"],
            "precursor_mz": [
                glucose + ADDUCT_DELTA["[M+Na]+"],
                glucose + ADDUCT_DELTA["[M-H]-"],
                caffeine + ADDUCT_DELTA["[M+H]+"],
            ],
            "adduct": ["[M+Na]+", "[M-H]-", "[M+H]+"],
            "ionization_mode": ["positive", "negative", "positive"],
        }
    )
    test.to_parquet(tmp_path / "test.parquet")

    out = main(["--data", str(tmp_path), "--out", str(tmp_path / "submission.csv")])
    sub = pd.read_csv(out)
    validate(sub, ["m1", "m2"])

    first_guesses = dict(zip(sub["molecule_id"], sub["smiles"].str.split(";")))
    assert {metric_key(s) for s in first_guesses["m1"][:2]} == {
        metric_key("OCC1OC(O)C(O)C(O)C1O"),
        metric_key("OCC1(O)OCC(O)C(O)C1O"),
    }
    solution = pd.DataFrame({"molecule_id": ["m2"], "smiles": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C"]})
    assert mrr_at_25(solution, sub[sub["molecule_id"] == "m2"]) == 1.0
