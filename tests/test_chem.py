import math

import pytest

from casmi26.chem import ADDUCT_DELTA, H, formula_mass, is_charged, neutral_mass, parse_adduct, ppm

GLUCOSE = 180.0633881  # C6H12O6


def test_formula_mass():
    assert formula_mass("C6H12O6") == pytest.approx(GLUCOSE, abs=1e-6)
    assert formula_mass("C8H10N4O2") == pytest.approx(194.0803756, abs=1e-6)  # caffeine
    assert math.isnan(formula_mass("C6H12Xx"))
    assert math.isnan(formula_mass(""))
    assert formula_mass("[C7H5O2]-") == pytest.approx(formula_mass("C7H6O2") - H, abs=1e-9)
    assert formula_mass("CH6N+") == formula_mass("CH6N")
    assert is_charged("C7H5O2-") and is_charged("[C7H5O2]-") and not is_charged("C6H12O6")


def test_adduct_round_trip():
    for adduct, delta in ADDUCT_DELTA.items():
        assert neutral_mass(GLUCOSE + delta, adduct) == pytest.approx(GLUCOSE, abs=1e-9)


def test_adduct_parser_agrees_with_the_table():
    for adduct, delta in ADDUCT_DELTA.items():
        _, groups, charge = parse_adduct(adduct)
        assert (GLUCOSE + delta) * abs(charge) - groups + charge * 0.000548579909 == pytest.approx(
            GLUCOSE, abs=1e-9
        )


def test_other_adduct_spellings():
    proton = ADDUCT_DELTA["[M+H]+"]
    assert neutral_mass(GLUCOSE + ADDUCT_DELTA["[M-H2O+H]+"], "[M+H-H2O]+") == pytest.approx(
        GLUCOSE
    )
    assert neutral_mass((GLUCOSE + 2 * proton) / 2, "[M+2H]2+") == pytest.approx(GLUCOSE)
    assert neutral_mass(2 * GLUCOSE + proton, "[2M+H]+") == pytest.approx(GLUCOSE)
    assert neutral_mass(GLUCOSE + ADDUCT_DELTA["[M+CH2O2-H]-"], "[M+FA-H]-") == pytest.approx(
        GLUCOSE
    )
    assert math.isnan(neutral_mass(200.0, "M+H")) and parse_adduct("[M+Xx]+") is None


def test_known_ion_masses():
    assert GLUCOSE + ADDUCT_DELTA["[M+Na]+"] == pytest.approx(203.0526, abs=1e-4)
    assert GLUCOSE + ADDUCT_DELTA["[M-H]-"] == pytest.approx(179.0561, abs=1e-4)
    assert GLUCOSE + ADDUCT_DELTA["[M+CH2O2-H]-"] == pytest.approx(225.0616, abs=1e-4)


def test_ppm():
    assert ppm(350.0035, 350.0) == pytest.approx(10.0, rel=1e-6)
