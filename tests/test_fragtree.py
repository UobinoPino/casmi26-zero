"""Deep fragmentation and isomer-contrastive scores (casmi26.fragtree)."""

import numpy as np

from casmi26.chem import PROTON
from casmi26.fragtree import EL_INDEX, EMPTY, FX_NAMES, explain, fragments, query_scores

Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"  # quercetin 3-O-glucoside
Q7G = "OCC1OC(Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)c(O)c4)oc3c2)C(O)C(O)C1O"  # quercetin 7-O-glucoside


def comp_set(f):
    return {tuple(np.rint(r).astype(int)) for r in f.comp}


def test_fragments_depths_and_compositions():
    f = fragments("CCOC(=O)c1ccccc1")  # ethyl benzoate
    assert len(f) > 5 and f.depth.min() == 0 and set(np.unique(f.depth)) <= {0, 1, 2, 3}
    whole = tuple(np.rint(f.whole).astype(int))
    assert whole in comp_set(f)  # the precursor itself (depth 0)
    benzoyl = np.zeros(len(f.whole), int)
    benzoyl[[EL_INDEX["C"], EL_INDEX["H"], EL_INDEX["O"]]] = (7, 5, 1)
    assert tuple(benzoyl) in comp_set(f)  # C6H5CO from the ester bond
    # ring fission: cyclohexene opens into two pieces (retro-Diels-Alder shape)
    g = fragments("C1=CCCCC1")
    assert (g.depth == 2).any()
    assert fragments("not a smiles") is EMPTY


def test_bridges_up_to_three_cuts():
    # heptane: cutting the 2nd and 5th bonds frees the middle C3H6 (two bonds on its boundary)
    f = fragments("CCCCCCC")
    c3h6 = np.zeros(len(f.whole), int)
    c3h6[[EL_INDEX["C"], EL_INDEX["H"]]] = (3, 6)
    depth = {tuple(np.rint(r).astype(int)): d for r, d in zip(f.comp, f.depth)}
    assert depth[tuple(c3h6)] == 2  # (a terminal propyl is C3H7, one cut)
    g = fragments("CCCC(CCC)CCC")  # 4-propylheptane: C4H7 around the branch needs three cuts
    c4h7 = np.zeros(len(g.whole), int)
    c4h7[[EL_INDEX["C"], EL_INDEX["H"]]] = (4, 7)
    assert {tuple(np.rint(r).astype(int)): d for r, d in zip(g.comp, g.depth)}[tuple(c4h7)] == 3
    shallow = fragments("CCCC(CCC)CCC", max_depth=1)
    assert shallow.depth.max() <= 1 and len(shallow) < len(g)


def test_glycosides_explained_and_contrasted():
    f3, f7 = fragments(Q3G), fragments(Q7G)
    aglycone = 302.0427 + PROTON  # quercetin [M+H]+
    ex = explain([f3, f7], np.array([aglycone]), +1, "[M+H]+")
    assert np.isfinite(ex.depth).all() and (ex.depth == 1).all()  # one glycosidic cut
    # a peak only one isomer explains carries the contrast; shared peaks carry none
    mz = np.array([aglycone, 153.0182, 127.0390])
    sc = query_scores([Q3G, Q7G], [(mz, np.ones(3))], [1], ["[M+H]+"], [465.1028])
    assert set(sc) == set(FX_NAMES)
    assert sc["fx_expl"][0] >= sc["fx_expl"][1] and sc["fx_disc"][0] > sc["fx_disc"][1]
    assert np.all(np.isfinite(sc["fx_cost"]))


def test_no_peaks_gives_nan_and_empty_candidates_are_safe():
    sc = query_scores([Q3G, None], [(np.zeros(0), np.zeros(0))], [1], ["[M+H]+"], [465.1])
    assert all(np.isnan(v).all() for v in sc.values())
    sc = query_scores([Q3G, None], [(np.array([303.05]), np.ones(1))], [1], ["[M+H]+"], [465.1])
    assert sc["fx_expl"][0] > 0 and sc["fx_expl"][1] == 0


def test_parsimony_scores():
    from casmi26.fragtree import FX_PARS, parsimony_scores

    f3, f7 = fragments(Q3G), fragments(Q7G)
    aglycone = 302.0427 + PROTON  # one glycosidic cut for both: parsimony 1
    mz = np.array([aglycone, 500.0])  # 500: no fragment of either
    sc = parsimony_scores([f3, f7], mz, np.array([3.0, 1.0]), +1, "[M+H]+", np.array([0, 0]))
    assert set(sc) == set(FX_PARS)
    assert np.allclose(sc["fx_pars"], 0.75) and np.allclose(sc["fx_pars_sq"], 3**0.5 / (3**0.5 + 1))
    assert np.allclose(sc["fx_ncut"], (1 * 3 + 3 * 1) / 4)  # unexplained peaks count 3 cuts
    assert np.allclose(sc["fx_pars_disc"], 0.0)  # both explain the same peak: no contrast
