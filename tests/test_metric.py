import pandas as pd
import pytest

from casmi26.metric import metric_key, mrr_at_25

GLUCOSE_STEREO = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
GLUCOSE_FLAT = "OCC1OC(O)C(O)C(O)C1O"
ETHANOL = "CCO"


def test_example_from_competition_page():
    # Both forms must reduce to the same first block (the page quotes WQZGKKKJIJFFOK).
    assert metric_key(GLUCOSE_STEREO) == "WQZGKKKJIJFFOK"
    assert metric_key(GLUCOSE_FLAT) == "WQZGKKKJIJFFOK"


def test_invalid_smiles_never_matches():
    assert metric_key("not a smiles") is None
    assert metric_key("") is None


def test_mrr():
    solution = pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": [GLUCOSE_FLAT] * 3})
    submission = pd.DataFrame(
        {
            "molecule_id": ["a", "b", "c"],
            "smiles": [GLUCOSE_STEREO, f"{ETHANOL};{GLUCOSE_FLAT}", ETHANOL],
        }
    )
    assert mrr_at_25(solution, submission) == pytest.approx((1 + 0.5 + 0) / 3)


def test_too_many_guesses_rejected():
    solution = pd.DataFrame({"molecule_id": ["a"], "smiles": [GLUCOSE_FLAT]})
    submission = pd.DataFrame({"molecule_id": ["a"], "smiles": [";".join([ETHANOL] * 26)]})
    with pytest.raises(ValueError):
        mrr_at_25(solution, submission)
