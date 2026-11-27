"""casmi26.v29: adduct reconciliation of the public notebook "CASMI 26 | Apex v180 Sovereign Titan" (verbatim).

When the neutral masses of a molecule's spectra disagree by more than 15 ppm, each outlying spectrum is given the
adduct of its ionisation mode whose neutral mass is closest to the molecule's median (if within 10 ppm); the target
is the median of the corrected masses."""
import numpy as np


def adduct_table():
    M = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
         "Na": 22.9897692809, "K": 38.96370668, "Cl": 34.96885268, "Br": 78.9183371}
    E = 0.00054857990
    proton = M["H"] - E
    h2o = 2 * M["H"] + M["O"]
    nh4 = M["N"] + 4 * M["H"]
    formate = M["C"] + 2 * M["H"] + 2 * M["O"]
    acetate = 2 * M["C"] + 4 * M["H"] + 2 * M["O"]
    return {
        "[M+H]+": (1, 1, proton), "[M+NH4]+": (1, 1, nh4 - E), "[M+Na]+": (1, 1, M["Na"] - E),
        "[M+K]+": (1, 1, M["K"] - E), "[M-H2O+H]+": (1, 1, proton - h2o), "[M]+": (1, 1, -E),
        "[M-H]-": (1, 1, -proton), "[M-H2O-H]-": (1, 1, -proton - h2o),
        "[M+CH2O2-H]-": (1, 1, formate - proton), "[M+C2H4O2-H]-": (1, 1, acetate - proton),
        "[M+Cl]-": (1, 1, M["Cl"] + E), "[M+Br]-": (1, 1, M["Br"] + E), "[M]-": (1, 1, E),
        "[2M+H]+": (2, 1, proton), "[2M+Na]+": (2, 1, M["Na"] - E), "[2M-H]-": (2, 1, -proton),
        "[2M+CH2O2-H]-": (2, 1, formate - proton),
    }


_ADDUCTS = adduct_table()
_POS_CONF = ("[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M]+", "[2M+H]+", "[2M+Na]+")
_NEG_CONF = ("[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M-H2O-H]-", "[M]-", "[2M-H]-", "[M+Br]-")


def neutral_of(mz, adduct):
    spec = _ADDUCTS.get(str(adduct))
    if spec is None:
        return float("nan")
    n, z, d = spec
    return (float(mz) * z - d) / n


def reconcile_targets(mzs, adducts, declared):
    mzs = np.asarray(mzs, np.float64)
    adducts = [str(a) for a in adducts]
    declared = np.asarray(declared, np.float64)
    ok = np.isfinite(declared) & np.isfinite(mzs) & (mzs > 0)
    if int(ok.sum()) == 0:
        return []
    base = declared[ok]
    med = float(np.median(base))
    if np.all(np.abs(base - med) <= abs(med) * 15.0 / 1e6):
        return [med]
    fixed = declared.copy()
    for i in np.where(ok & (np.abs(declared - med) > abs(med) * 15.0 / 1e6))[0]:
        conf = _POS_CONF if "+" in adducts[i] else _NEG_CONF
        best, bestd = float(declared[i]), abs(float(declared[i]) - med)
        for a in conf:
            nm = neutral_of(mzs[i], a)
            if nm == nm and abs(nm - med) < bestd:
                best, bestd = nm, abs(nm - med)
        if bestd <= abs(med) * 10.0 / 1e6:
            fixed[i] = best
    return [float(np.median(fixed[ok]))]
