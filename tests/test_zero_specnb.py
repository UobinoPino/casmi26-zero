"""The query's neighbours in the library (casmi26.zero.specnb): the similarity with moved peaks, the bank, the neighbours."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi26.spectra import Spectra, _offsets, entropy_similarity
from casmi26.zero import specnb


def source(spectra: list, mol, adduct, prec):
    """Something that holds spectra as the encoder's data does."""
    lens = np.array([len(m) for m, _ in spectra], np.int64)
    return SimpleNamespace(off=_offsets(lens), mz=np.concatenate([np.asarray(m, np.float32) for m, _ in spectra]),
                           it=np.concatenate([np.asarray(i, np.float32) for _, i in spectra]), row_mol=np.asarray(mol, np.int64),
                           row_adduct=np.asarray(adduct, np.int64), row_prec=np.asarray(prec, np.float64))


def spectrum(rng, n: int = 12, top: float = 380.0):
    mz = np.sort(rng.uniform(60.0, top, n))
    while (np.diff(mz) < 0.5).any():
        mz = np.sort(rng.uniform(60.0, top, n))
    return mz, rng.uniform(0.2, 1.0, n)


def moved(spec, shift: float, which):
    """The spectrum of the same molecule with a group of `shift` Da more: the fragments in `which` carry it."""
    mz, it = spec
    mz = mz.copy()
    mz[which] += shift
    order = np.argsort(mz)
    return mz[order], it[order]


def test_equal_precursors_give_the_entropy_similarity():
    rng = np.random.default_rng(0)
    a, b = spectrum(rng), spectrum(rng)
    b = (np.r_[b[0][:6], a[0][:6] + 0.004], np.r_[b[1][:6], a[1][:6]])           # half of b's peaks are a's
    b = (np.sort(b[0]), b[1][np.argsort(b[0])])
    s = source([a, b, a], [0, 1, 2], [0, 0, 0], [400.0, 400.0, 400.0])
    sp = specnb.ready(s, [0, 1, 2])
    mz, it = sp.peaks(0)
    sim, direct, n = specnb.shifted_similarity(mz, it, 400.0, sp, s.row_prec)
    want = entropy_similarity(mz, it, sp, specnb.TOL)
    assert np.allclose(sim, want, atol=1e-6) and np.allclose(direct, want, atol=1e-6)
    assert sim[0] == pytest.approx(1.0, abs=1e-5) and sim[2] == pytest.approx(1.0, abs=1e-5) and 0.2 < sim[1] < 0.9
    assert n[0] == len(mz) and n[1] == 6


def test_a_group_that_moved_half_the_fragments_is_found():
    rng = np.random.default_rng(1)
    a = spectrum(rng, 14)
    shift = 162.0528
    b = moved(a, shift, np.arange(0, 14, 2))
    other = spectrum(rng, 14)
    s = source([a, b, other], [0, 1, 2], [0, 0, 0], [400.0, 400.0 + shift, 400.0 + shift])
    sp = specnb.ready(s, [0, 1, 2])
    mz, it = sp.peaks(0)
    sim, direct, n = specnb.shifted_similarity(mz, it, 400.0, sp, s.row_prec)
    assert sim[1] > 0.95 and n[1] == 14 and 0.2 < direct[1] < 0.75             # all of it with the moved peaks, half without
    assert sim[2] < 0.2 and sim[0] == pytest.approx(1.0, abs=1e-5)
    # the other way round: the query is the heavier one
    mz, it = sp.peaks(1)
    back, _, n = specnb.shifted_similarity(mz, it, 400.0 + shift, sp, s.row_prec)
    assert back[0] > 0.95 and n[0] == 14


def test_the_precursor_is_no_fragment():
    rng = np.random.default_rng(2)
    a, b = spectrum(rng, 8, 300.0), spectrum(rng, 8, 300.0)
    a = (np.r_[a[0], 400.0], np.r_[a[1], 5.0])                                  # both spectra keep their precursor, the tallest peak
    b = (np.r_[b[0], 450.0], np.r_[b[1], 5.0])
    s = source([a, b], [0, 1], [0, 0], [400.0, 450.0])
    sp = specnb.ready(s, [0, 1])
    assert sp.lengths().tolist() == [8, 8]
    mz, it = sp.peaks(0)
    sim, _, n = specnb.shifted_similarity(mz, it, 400.0, sp, s.row_prec)
    assert sim[1] < 0.2 and n[1] <= 2


def bank_source():
    rng = np.random.default_rng(3)
    q = spectrum(rng, 14)
    shift = 14.0157
    near = moved(q, shift, np.arange(1, 14, 3))                                  # molecule 1: the query with a methyl more
    far = moved(q, 300.0, np.arange(0, 14, 2))                                   # molecule 2: alike, but its precursor is 300 Da away
    poor = (near[0][:3], near[1][:3])                                            # molecule 1 again, three peaks: not compared
    rest = [spectrum(rng, 14) for _ in range(5)]                                 # molecules 3..7
    wrong = moved(q, shift, np.arange(1, 14, 3))                                 # molecule 8: the same peaks under another adduct
    spectra = [q, q, near, poor, far, *rest, wrong, near]
    mol = [0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 1]
    adduct = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    prec = [400.0, 400.0, 400.0 + shift, 400.0 + shift, 700.0, 380.0, 390.0, 410.0, 420.0, 430.0, 400.0 + shift, 400.0 + shift]
    return source(spectra, mol, adduct, prec), shift


def test_the_bank_and_the_neighbours():
    s, shift = bank_source()
    bank = specnb.Bank(s, per_mol=2)
    assert (np.diff(bank.prec[bank.adduct == 0]) >= 0).all()
    assert (np.bincount(bank.mol[bank.adduct == 0]) <= 2).all() and 3 not in bank.rows      # at most two of a molecule; the poor one is out
    rows = specnb.pick_query(s, np.array([0, 1]), per_adduct=1)
    assert len(rows) == 1
    q = specnb.ready(s, rows)
    got = specnb.neighbours(bank, q, s.row_adduct[rows], s.row_prec[rows], exclude=np.array([0]))
    assert got["mol"][0] == 1 and got["sim"][0] > 0.95 and got["n"][0] == 14
    assert got["shift"][0] == pytest.approx(-shift, abs=1e-3) and got["direct"][0] < got["sim"][0]
    assert 0 not in got["mol"] and 2 not in got["mol"] and 8 not in got["mol"]   # itself, the one too far, the other adduct
    assert len(set(got["mol"].tolist())) == len(got["mol"])                      # a molecule once
    both = specnb.neighbours(bank, q, s.row_adduct[rows], s.row_prec[rows])
    assert both["mol"][0] == 0 and both["sim"][0] == pytest.approx(1.0, abs=1e-5)
    wide = specnb.neighbours(bank, q, s.row_adduct[rows], s.row_prec[rows], exclude=np.array([0]), far=400.0)
    assert 2 in wide["mol"]


def test_compare_reads_the_same_adduct_only():
    s, shift = bank_source()
    q = specnb.ready(s, [0])
    refs = specnb.ready(s, [2, 10])
    best = specnb.compare(q, s.row_adduct[[0]], s.row_prec[[0]], refs, s.row_adduct[[2, 10]], s.row_prec[[2, 10]])
    assert best[0] > 0.95 and best[2] == 14 and best[3] == pytest.approx(-shift, abs=1e-3)
    none = specnb.compare(q, s.row_adduct[[0]], s.row_prec[[0]], specnb.ready(s, [10]), s.row_adduct[[10]], s.row_prec[[10]])
    assert none == (0.0, 0.0, 0, 0.0)


def test_an_empty_side_gives_nothing():
    empty = Spectra.empty()
    sim, direct, n = specnb.shifted_similarity(np.array([100.0]), np.array([1.0]), 200.0, empty, np.zeros(0))
    assert len(sim) == len(direct) == len(n) == 0


# ---- the neighbours in the evidence table (casmi26.zero.table) -----------------------------------------------------
def test_a_candidate_against_the_neighbours():
    import pandas as pd

    from casmi26.zero import fp as zfp
    from casmi26.zero import table

    smi = {"q": "COc1ccc(C=CC(=O)O)cc1O", "n1": "COc1ccc(C=CC(=O)OC)cc1O", "n2": "O=C(O)C=Cc1ccc(O)c(O)c1", "far": "CCCCCCCCCCCCCCCC(=O)O",
           "c3": "COc1ccc(C=CC(=O)OCC)cc1O", "d4": "COc1ccc(C=CC(=O)OC)cc1OC", "d5": "COc1ccc(C=CC(=O)N)cc1O"}
    key = {m: f"KEY{m.upper()}" for m in smi}
    fp = {m: np.unpackbits(zfp.packed(s)).astype(bool) for m, s in smi.items()}

    def tani(a, b):
        return float((fp[a] & fp[b]).sum()) / float((fp[a] | fp[b]).sum())

    nb = pd.DataFrame({"mol": ["q"] * 4 + ["other"], "nb": ["n1", "n2", "far", "q", "n1"], "own": [False, False, False, True, False],
                       "sim": np.array([0.8, 0.6, 0.3, 0.9, 0.99], np.float32)})
    rows = []
    for world in ("A", "B"):
        rows += [("q", world, "K", key[c], smi[c], None) for c in ("q", "n1", "c3")]
    rows += [("q", "B", "D", key["d4"], smi["d4"], key["n1"]), ("q", "B", "D", key["d5"], smi["d5"], key["q"]),
             ("q", "A", "D", key["d5"], smi["d5"], key["q"]), ("q", "A", "D", key["d4"], smi["d4"], "KEYNOBODY")]
    rows += [("lonely", "B", "K", key["c3"], smi["c3"], None)]
    t = pd.DataFrame(rows, columns=["mol", "world", "set", "key14", "smiles", "parent"])
    t = t.sort_values(["mol", "world", "set", "key14"], kind="stable").reset_index(drop=True)
    t["gid"] = pd.factorize(pd.MultiIndex.from_frame(t[["mol", "world", "set"]]))[0]
    got = table.neighbour_columns(t, nb, smi, key)
    v = t.assign(**got)
    v = v[v["mol"] == "q"].set_index(["world", "set", "key14"]).sort_index()

    # world B: the three neighbours of another molecule; a neighbour says nothing of itself
    b = v.loc[("B", "K")]
    assert b.loc[key["c3"], "a_best"] == pytest.approx(max(0.8 * tani("c3", "n1"), 0.6 * tani("c3", "n2"), 0.3 * tani("c3", "far")), abs=1e-5)
    assert b.loc[key["n1"], "a_best"] == pytest.approx(max(0.6 * tani("n1", "n2"), 0.3 * tani("n1", "far")), abs=1e-5)
    w = np.array([0.8, 0.6, 0.3]) ** 2
    assert b.loc[key["c3"], "a_mean"] == pytest.approx(float((w * [tani("c3", "n1"), tani("c3", "n2"), tani("c3", "far")]).sum() / w.sum()), abs=1e-5)
    # world A: the molecule's own spectra are a neighbour too, but not of the molecule itself
    a = v.loc[("A", "K")]
    assert a.loc[key["c3"], "a_best"] == pytest.approx(max(0.9 * tani("c3", "q"), 0.8 * tani("c3", "n1")), abs=1e-5)
    assert a.loc[key["q"], "a_best"] == pytest.approx(b.loc[key["q"], "a_best"], abs=1e-6)
    assert a.loc[key["c3"], "a_best"] > b.loc[key["c3"], "a_best"]
    # against the others of the set, over the ones that have a value
    z = b["a_z"].to_numpy(np.float64)
    assert abs(z.mean()) < 1e-5 and z.std() == pytest.approx(1.0, abs=1e-4)
    # the parent's spectra: of a derivative only; the molecule's own in world A only; a parent nobody measured has none
    assert v.loc[("B", "D", key["d4"]), "d_pspec"] == pytest.approx(0.8) and np.isnan(v.loc[("B", "D", key["d5"]), "d_pspec"])
    assert v.loc[("A", "D", key["d5"]), "d_pspec"] == pytest.approx(0.9) and np.isnan(v.loc[("A", "D", key["d4"]), "d_pspec"])
    assert v.loc[("B", "K"), "d_pspec"].isna().all()
    # a molecule without neighbours: no value, and the columns are the table's
    lonely = t.assign(**got)[t["mol"] == "lonely"]
    assert lonely[["a_best", "a_mean", "a_z", "d_pspec"]].isna().all().all()
    assert set(got) == {*table.ANA, *table.PSPEC} and all(got[c].dtype == np.float32 and len(got[c]) == len(t) for c in got)
    assert table.features("K", [*t.columns, *got]) [-3:] == table.ANA and "d_pspec" not in table.features("P", [*t.columns, *got])
    assert table.features("D", [*t.columns, *got])[-4:] == [*table.ANA, *table.PSPEC]
    assert table.features("K", t.columns) == table.FEATURES["K"]            # a table without them: the rankers read what they read before
    none = table.analog_columns(np.zeros((2, zfp.NBYTES), np.uint8), np.zeros((0, zfp.NBYTES), np.uint8), np.zeros(0))
    assert np.isnan(none["a_best"]).all() and len(none["a_mean"]) == 2


def test_the_neighbours_of_a_query_file():
    import pandas as pd

    # the library: molecule 0 with a spectrum a, molecule 1 with a's glycoside (half of the fragments moved), molecule 2 another
    rng = np.random.default_rng(5)
    a, other = spectrum(rng, 14), spectrum(rng, 14)
    shift = 162.0528
    lib = source([a, moved(a, shift, np.arange(0, 14, 2)), other], [0, 1, 2], [0, 0, 0], [400.0, 400.0 + shift, 410.0])
    lib.mols = pd.DataFrame({"mol": ["m0", "m1", "m2"]})
    # the file: query 0 is a measured again, query 1 has no spectrum, query 2 is something of its own, query 3 has the other adduct
    again = (a[0] + 0.003, a[1] * rng.uniform(0.9, 1.1, 14))
    file = source([again, spectrum(rng, 14), again], [0, 2, 3], [0, 0, 1], [400.0, 395.0, 400.0])
    asked = [np.array([0]), np.zeros(0, np.int64), np.array([1]), np.array([2])]
    rows, info = specnb.of_queries(lib, file, asked, procs=1)
    assert list(rows.columns) == ["mol", "nb", "own", "sim", "direct", "n", "shift"] and not rows["own"].any()
    mine = rows[rows["mol"] == 0]
    assert mine["nb"].tolist()[:2] == ["m0", "m1"]                        # itself in the library first, then its glycoside
    assert mine["sim"].iloc[0] > 0.9 and mine["sim"].iloc[1] > 0.6 and mine["shift"].iloc[1] == pytest.approx(-shift, abs=1e-3)
    assert 3 not in set(rows["mol"])                                      # no reference has that adduct
    assert info["queries"] == 3 and info["references"] == 3 and info["left"] == [] and info["failed"] == []
    assert info["with_a_neighbour"] == rows["mol"].nunique()
    # several processes give the same rows
    again_rows, _ = specnb.of_queries(lib, file, asked, procs=2)
    pd.testing.assert_frame_equal(rows, again_rows)
    # no time at all: the first query asked is done, the others are named
    _, short = specnb.of_queries(lib, file, asked, procs=1, seconds=0.0)
    assert short["left"] == [2, 3]
    # a file whose queries have no spectrum gives an empty table with the same columns
    none, info0 = specnb.of_queries(lib, file, [np.zeros(0, np.int64)] * 2)
    assert len(none) == 0 and list(none.columns) == list(rows.columns) and info0["queries"] == 0
