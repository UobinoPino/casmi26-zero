"""The stages ported from "Apex v180 Sovereign Titan" (formula diversity) and "V1.1 metric audit and safe tail"."""
import numpy as np

from casmi26.v29 import adducts, fusion_core, safe_tail


def test_diversify_moves_the_sixth_structure_of_an_undecided_formula_behind():
    smis = [f"s{i}" for i in range(14)]
    forms = ["A"] * 12 + ["B", "B"]                       # formula A: 12 structures, GLACIER cannot tell them apart
    gl = {s: 1.0 + 0.01 * (i % 2) for i, s in enumerate(smis)} | {"s12": 5.0, "s13": 0.0}
    o = fusion_core.diversify(smis, forms, gl)
    assert o[:7] == list(range(7))                        # ranks 1-7 never move
    assert sorted(o) == list(range(14))
    assert o == list(range(7)) + [12, 13] + list(range(7, 12))   # A's ranks 1-7 count towards the cap of 5: A moves behind B
    # a formula GLACIER decides (big gap between its best two) keeps every structure in place
    gl2 = dict(gl, s0=50.0)
    assert fusion_core.diversify(smis, forms, gl2) == list(range(14))
    assert fusion_core.diversify(smis, forms, {}) == list(range(14))


def test_safe_tail_rewrites_in_the_metric_identity_and_never_loses_a_rank():
    # (R)- and (S)-lactic acid are one identity for the metric; '?' is not a structure
    lst = ["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "?", "CCO", "CCCO"]
    out, st = safe_tail.apply({1: lst}, {1: ["CCCO", "CCCCO", "OCCO"]}, {1: 46.0419},
                              mass=np.array([46.0419, 46.0420, 300.0]), mass_smiles=np.array(["COC", "CCO", "c1ccccc1"], dtype=object),
                              limit=7)
    r = out[1]
    assert r[:4] == ["C[C@H](O)C(=O)O", "CCO", "CCCO", "CCCCO"] and r[4] == "OCCO"
    assert r[5] == "COC" and len(r) == 6                  # the mass-matched tail: dimethyl ether (ethanol is listed)
    assert st["duplicates"] == 1 and st["invalid"] == 1 and st["mass_added"] == 1
    safe_tail.assert_monotone(lst, r)


def test_adduct_reconciliation_fixes_a_mislabelled_spectrum():
    m = 300.0
    mzs = [m + 1.007276, m + 1.007276, m + 22.989218]     # the third is a sodium adduct labelled [M+H]+
    declared = [m, m, m + 22.989218 - 1.007276]
    t = adducts.reconcile_targets(mzs, ["[M+H]+"] * 3, declared)
    assert abs(t[0] - m) < 1e-3
    assert adducts.reconcile_targets(mzs[:2], ["[M+H]+"] * 2, declared[:2]) == [m]
