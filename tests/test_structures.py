"""The structure table picks one formula and SMILES per inchikey14."""

import pandas as pd
import pytest

from casmi26.chem import formula_mass
from casmi26.structures import Structures


def test_formula_choice_ignores_stray_ion_rows():
    meta = pd.DataFrame(
        {
            "inchikey14": ["BENZOIC", "BENZOIC", "BENZOIC", "BENZOIC", "NOFORMULA", None],
            "normalized_smiles": [
                "[O-]C(=O)c1ccccc1",  # first row: the anion
                "OC(=O)c1ccccc1",
                "OC(=O)c1ccccc1",
                "OC(=O)c1ccccc1",
                "CCO",
                "CC",
            ],
            "molecular_formula": ["C7H5O2-", "C7H6O2", "C7H6O2", "C7H6O2", None, "C2H6"],
        }
    ).astype("category")
    s = Structures.from_meta(meta)
    assert list(s.key14) == ["BENZOIC", "NOFORMULA"]
    assert s.formula[0] == "C7H6O2" and s.smiles[0] == "OC(=O)c1ccccc1"
    assert s.mass[0] == pytest.approx(formula_mass("C7H6O2"))
    assert s.formula[1] == "C2H6O" and s.mass[1] == pytest.approx(formula_mass("C2H6O"))  # RDKit
    assert s.n_spectra.tolist() == [4, 1] and s.row_struct.tolist() == [0, 0, 0, 0, 1, -1]
    assert sorted(s.rows_of([1, 0]).tolist()) == [0, 1, 2, 3, 4]
    assert s.window(formula_mass("C7H6O2"), 1.0).tolist() == [0]


def test_charged_formula_used_when_it_is_the_only_one():
    meta = pd.DataFrame(
        {"inchikey14": ["CHOLINE"], "smiles": ["C[N+](C)(C)CCO"], "molecular_formula": ["C5H14NO+"]}
    )
    s = Structures.from_meta(meta)
    assert s.mass[0] == pytest.approx(formula_mass("C5H14NO"))
