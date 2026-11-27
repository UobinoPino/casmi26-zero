"""Exact masses, formula parsing and adduct arithmetic."""

from __future__ import annotations

import math
import re
from functools import lru_cache

ELECTRON = 0.000548579909
H = 1.00782503207
PROTON = H - ELECTRON

MONOISOTOPIC = {
    "H": H,
    "D": 2.01410177812,
    "B": 11.0093054,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "Na": 22.9897692809,
    "Si": 27.9769265325,
    "P": 30.97376163,
    "S": 31.97207100,
    "Cl": 34.96885268,
    "K": 38.96370668,
    "As": 74.9215965,
    "Se": 79.9165213,
    "Br": 78.9183371,
    "I": 126.904473,
}

H2O = 2 * H + MONOISOTOPIC["O"]
NH3 = MONOISOTOPIC["N"] + 3 * H
HCOOH = MONOISOTOPIC["C"] + 2 * H + 2 * MONOISOTOPIC["O"]

# Delta = ion m/z - neutral monoisotopic mass M, for the ten adducts in the test set (z = 1).
ADDUCT_DELTA = {
    "[M+H]+": PROTON,
    "[M+NH4]+": NH3 + PROTON,
    "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O,
    "[M+Na]+": MONOISOTOPIC["Na"] - ELECTRON,
    "[M+K]+": MONOISOTOPIC["K"] - ELECTRON,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -H2O - PROTON,
    "[M+CH2O2-H]-": HCOOH - PROTON,
    "[M+Cl]-": MONOISOTOPIC["Cl"] + ELECTRON,
}

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


_CHARGE = re.compile(r"[+-]\d*$")  # a trailing charge: "-", "+", "+2"


def is_charged(formula: str) -> bool:
    return isinstance(formula, str) and bool(_CHARGE.search(formula.strip().rstrip("]")))


def formula_mass(formula: str) -> float:
    """Monoisotopic mass of a formula such as 'C6H12O6' (brackets and a trailing charge such as
    '[C7H5O2]-' are ignored; electrons are not counted). NaN if it can't be parsed."""
    if not isinstance(formula, str) or not formula.strip():
        return math.nan
    core = _CHARGE.sub("", re.sub(r"[\[\]\s]", "", formula))
    total, consumed = 0.0, 0
    for element, count in _TOKEN.findall(core):
        if element not in MONOISOTOPIC:
            return math.nan
        n = int(count) if count else 1
        total += MONOISOTOPIC[element] * n
        consumed += len(element) + len(count)
    return total if core and consumed == len(core) else math.nan


# Abbreviations that appear in library adduct strings.
_GROUP_ALIASES = {
    "ACN": "C2H3N",
    "FA": "CH2O2",
    "HCOOH": "CH2O2",
    "HAc": "C2H4O2",
    "Hac": "C2H4O2",
    "MeOH": "CH4O",
    "TFA": "C2HF3O2",
    "DMSO": "C2H6OS",
}
_ADDUCT = re.compile(r"^\[(\d*)M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*)\](\d*)([+-])$")
_GROUP = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")


@lru_cache(maxsize=4096)
def parse_adduct(adduct: str) -> tuple[int, float, int] | None:
    """'[nM+A-B]z+' -> (n, mass(A) - mass(B), signed charge z), or None if it can't be parsed."""
    match = _ADDUCT.match(str(adduct).replace(" ", ""))
    if match is None:
        return None
    total = 0.0
    for sign, count, group in _GROUP.findall(match.group(2)):
        mass = formula_mass(_GROUP_ALIASES.get(group, group))
        if math.isnan(mass):
            return None
        total += (1 if sign == "+" else -1) * int(count or 1) * mass
    charge = int(match.group(3) or 1) * (1 if match.group(4) == "+" else -1)
    return int(match.group(1) or 1), total, charge


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Neutral monoisotopic mass M from the precursor m/z and its adduct; NaN if the adduct is unknown.

    For '[nM+A-B]z' the ion weighs n*M + A - B - z*electron, and m/z = ion / |z|.
    """
    if adduct in ADDUCT_DELTA:
        return precursor_mz - ADDUCT_DELTA[adduct]
    parsed = parse_adduct(adduct)
    if parsed is None:
        return math.nan
    n, groups, charge = parsed
    return (precursor_mz * abs(charge) - groups + charge * ELECTRON) / n


def ppm(observed: float, reference: float) -> float:
    return (observed - reference) / reference * 1e6
