"""The steps after the gate (casmi26.zero.after): each moves a list only where it has evidence, and never its structures.

Hand-made lists and spectra, where the right move is known: a spectrum's neighbour pulls up the candidate that
resembles what the neighbour is believed to be; a molecule seen without a proton lifts the acid; a structure two
molecules hold goes to the one that believes it more; a synthetic compound of the training file leaves the first place.
And the guards: a first place the library recognises stays, a list without evidence is the gate's list to the letter,
a step that breaks leaves the lists as they were before it.
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi26.zero import after

ADDUCTS = ["[M+H]+", "[M+Na]+", "[M-H]-", "other+", "other-"]            # the store's codes, as casmi26.zero.encdata numbers them
N_TEST = 3


class Store:
    """What the steps read of a query file: the spectra (peaks one after the other), each one's precursor and adduct,
    and the rows of every molecule."""

    def __init__(self, spectra: list):
        """spectra: (molecule, adduct code, precursor, [m/z], [intensity])"""
        self.off = np.cumsum([0] + [len(s[3]) for s in spectra])
        self.mz = np.concatenate([np.asarray(s[3], np.float64) for s in spectra]) if spectra else np.zeros(0)
        self.it = np.concatenate([np.asarray(s[4], np.float16) for s in spectra]) if spectra else np.zeros(0, np.float16)
        self.row_prec = np.array([s[2] for s in spectra], np.float64)
        self.row_adduct = np.array([s[1] for s in spectra], np.int64)
        self._mol = np.array([s[0] for s in spectra], np.int64)

    def rows_of(self, i: int) -> np.ndarray:
        return np.flatnonzero(self._mol == i)


def a_list(rows: list) -> pd.DataFrame:
    """rows: (smiles, probability[, set[, lib_best[, key14]]]) in the gate's order."""
    full = [(*r, *("K", np.nan, None)[len(r) - 2:]) for r in rows]
    return pd.DataFrame({"smiles": [r[0] for r in full], "metric_key": [f"key:{r[0]}" for r in full],
                         "final": np.log([r[1] for r in full]), "set": [r[2] for r in full], "lib_best": [r[3] for r in full],
                         "key14": [r[4] for r in full]})


def order(frames: dict) -> dict:
    return {i: g["smiles"].tolist() for i, g in frames.items()}


PEAKS = [65.039, 82.065, 96.044, 111.044, 127.039, 145.05, 163.075, 181.086]      # no two of them one CH2 apart
HEIGHTS = [0.3, 1.0, 0.5, 0.8, 0.2, 0.6, 0.4, 0.9]
OTHER = [60.045, 72.081, 88.076, 102.092, 116.107, 130.123, 144.138, 158.154]


def test_the_modified_cosine():
    def unit(mz, w):
        w = np.sqrt(np.asarray(w, np.float64))
        return np.asarray(mz, np.float64), w / np.linalg.norm(w)

    a = unit(PEAKS, HEIGHTS)
    score, n = after.modified_cosine(a, a, 0.0)
    assert score == pytest.approx(1.0) and n == len(PEAKS)
    moved = unit([m + 14.0157 for m in PEAKS], HEIGHTS)                      # every peak carries one CH2 more
    assert after.modified_cosine(a, moved, 0.0) == (0.0, 0)
    score, n = after.modified_cosine(a, moved, 14.0157)
    assert score == pytest.approx(1.0) and n == len(PEAKS)
    half = unit(PEAKS[:4] + [m + 14.0157 for m in PEAKS[4:]], HEIGHTS)       # half the peaks moved: all found, as they are or moved
    score, n = after.modified_cosine(a, half, 14.0157)
    assert score == pytest.approx(1.0) and n == len(PEAKS)
    assert after.modified_cosine(a, unit(OTHER, HEIGHTS), 3.0) == (0.0, 0)
    # a peak pairs once: two peaks of one spectrum within the tolerance of one peak of the other take the best pair only
    one = unit([100.0], [1.0])
    two = unit([100.0, 100.01], [1.0, 1.0])
    score, n = after.modified_cosine(one, two, 0.0)
    assert n == 1 and score == pytest.approx(1 / np.sqrt(2))
    # a pair with nothing in it (a peak of no height) is no matched peak
    score, n = after.modified_cosine(unit([100.0, 200.0], [1.0, 0.0]), unit([100.0, 200.0], [1.0, 0.0]), 0.0)
    assert n == 1 and score == pytest.approx(1.0)
    assert after.modified_cosine((np.zeros(0), np.zeros(0)), a, 0.0) == (0.0, 0)


FLAVONE = "O=c1cc(-c2ccccc2)oc2ccccc12"
HYDROXY = "O=c1cc(-c2ccc(O)cc2)oc2ccccc12"
METHOXY = "COc1ccc(-c2cc(=O)c3ccccc3o2)cc1"
ALKANE = "CCCCCCCCCCCCCCCC"
PEPTIDE = "NC(C)C(=O)NC(CC(C)C)C(=O)O"
SUGAR = "OCC1OC(O)C(O)C(O)C1O"


def test_the_network_pulls_a_candidate_towards_what_the_neighbour_is_believed_to_be():
    store = Store([
        (0, 0, 239.07, PEAKS, HEIGHTS),
        (1, 0, 253.086, PEAKS[:4] + [m + 14.0157 for m in PEAKS[4:]], HEIGHTS),   # a relative: half its peaks one CH2 further
        (2, 0, 300.0, OTHER, HEIGHTS),                                           # nobody's relative
        (3, 2, 239.07, PEAKS, HEIGHTS),                                          # alike, but another adduct: not compared
    ])
    lists = {
        0: a_list([(ALKANE, 0.40), (HYDROXY, 0.35), (PEPTIDE, 0.10)]),           # the gate just prefers the alkane
        1: a_list([(METHOXY, 0.90), (SUGAR, 0.05)]),                             # the neighbour is a methoxyflavone, surely
        2: a_list([(SUGAR, 0.50), (FLAVONE, 0.30)]),
        3: a_list([(ALKANE, 0.50), (HYDROXY, 0.45)]),
    }
    found, told = after.edges(store, sorted(lists), N_TEST)
    assert list(found) == [(0, 1)] and found[(0, 1)] == pytest.approx(1.0) and told["spectra"] == 4 and told["pairs"] == 3
    out, info = after.apply("net", lists, store, None, ADDUCTS, N_TEST)
    got = order(out)
    assert got[0] == [HYDROXY, ALKANE, PEPTIDE]                               # the flavone goes first: its neighbour is one
    assert got[1] == [METHOXY, SUGAR]                                         # (the neighbour agrees with itself)
    assert got[2] == order(lists)[2] and got[3] == order(lists)[3]            # no neighbour, no move
    assert out[2] is not lists[2] and out[2].equals(lists[2])
    d = info["net"]
    assert d["edges"] == 1 and d["molecules_with_a_neighbour"] == 2 and d["lists_changed"] == 1 and d["firsts_changed"] == 1
    assert info["lists"] == 4 and info["lists_changed"] == 1 and info["firsts_changed"] == 1 and info["failed_steps"] == []
    said = after.lines(info)
    assert len(said) == 2 and said[0].startswith("ZINFER after net: 4 spectra, 3 pairs compared in ") and "; 1 edges (" in said[0]
    assert said[0].endswith("weight 0.3: 1 lists changed, 1 first places")
    assert said[1] == "ZINFER after (net): 1 of 4 lists changed, 1 first structures are other than the gate's"
    # the weight asked for: a light one leaves the gate's order, a heavy one is said in the log; none is the module's own
    assert d["weight"] == after.NET_W
    light, told = after.apply("net", lists, store, None, ADDUCTS, N_TEST, net_w=0.01)
    assert order(light) == order(lists) and told["net"]["weight"] == 0.01 and told["lists_changed"] == 0
    heavy, told = after.apply("net", lists, store, None, ADDUCTS, N_TEST, net_w=0.6)
    assert order(heavy)[0] == [HYDROXY, ALKANE, PEPTIDE] and told["net"]["weight"] == 0.6
    assert after.lines(told)[0].endswith("weight 0.6: 1 lists changed, 1 first places")
    assert after.apply("net", lists, store, None, ADDUCTS, N_TEST, net_w=0.0)[1]["net"]["weight"] == after.NET_W
    assert after.check_net_w(None, "net") is None and after.check_net_w(0, "uniq") is None and after.check_net_w("0.6", "uniq,net") == 0.6
    with pytest.raises(ValueError, match="--net-w is the weight of the step net: --after does not name it"):
        after.apply("uniq", lists, store, None, ADDUCTS, N_TEST, net_w=0.6)
    with pytest.raises(ValueError, match="--net-w is the weight of the step net, above 0"):
        after.check_net_w(-1.0, "net")

    # the neighbour's very structure says nothing for itself: two molecules of a file are two molecules
    same = {0: a_list([(ALKANE, 0.40), (METHOXY, 0.35), (PEPTIDE, 0.10)]), 1: a_list([(METHOXY, 0.90)])}
    two = Store([(0, 0, 239.07, PEAKS, HEIGHTS), (1, 0, 239.07, PEAKS, HEIGHTS)])
    assert order(after.apply("net", same, two, None, ADDUCTS, N_TEST)[0])[0] == [ALKANE, METHOXY, PEPTIDE]

    # a first place the library recognises stays, whatever the neighbours say; the others still move
    firm = dict(lists)
    firm[0] = a_list([(ALKANE, 0.40, "K", 0.95), (PEPTIDE, 0.30), (HYDROXY, 0.20)])
    out, info = after.apply("net", firm, store, None, ADDUCTS, N_TEST)
    assert order(out)[0] == [ALKANE, HYDROXY, PEPTIDE] and info["firsts_changed"] == 0 and info["lists_changed"] == 1
    # the precursor's own peak (and what lies above it) is no fragment: two spectra are not alike for having one
    lone = Store([(0, 0, 239.07, PEAKS + [238.2, 239.07, 240.073], HEIGHTS + [0.5, 9.0, 1.0]),
                  (1, 0, 253.086, OTHER + [253.086], HEIGHTS + [9.0])])
    mz, w = after._vector(lone, 0)
    assert mz.tolist() == PEAKS and np.linalg.norm(w) == pytest.approx(1.0) and after._vector(lone, 1)[0].tolist() == OTHER
    assert after.edges(lone, [0, 1], N_TEST)[0] == {}
    assert after._vector(Store([(0, 0, 100.0, [100.0, 101.0], [1.0, 0.1])]), 0) is None
    # a spectrum of few peaks makes no edge
    thin = Store([(0, 0, 239.07, PEAKS[:5], HEIGHTS[:5]), (1, 0, 239.07, PEAKS[:5], HEIGHTS[:5])])
    assert after.edges(thin, [0, 1], N_TEST)[0] == {}
    # time over: what was not compared is counted, and nothing breaks
    found, told = after.edges(store, sorted(lists), N_TEST, seconds=-1.0)
    assert found == {} and told["pairs"] == 0 and told["pairs_left"] == 3


class Stub:
    """A classifier that reads one number of the features: sure when it is there."""

    def __init__(self, column: int, yes: float = 0.9, no: float = 0.1):
        self.column, self.yes, self.no = column, yes, no

    def predict(self, x, num_threads=1):
        return np.where(np.asarray(x)[:, self.column] > 0, self.yes, self.no)


ACID = "CCCCCCCC(=O)O"
AMINE = "CCCCCCCCN"
ACID_AT = after.NBITS + list(after.GROUPS).index("carboxylic_acid")


def test_the_features_of_a_structure():
    x = after.features(ACID)
    assert x.shape == (after.WIDTH,) == (after.NBITS + len(after.GROUPS) + after.N_DESC,) and x.dtype == np.float32
    groups = dict(zip(after.GROUPS, x[after.NBITS:after.NBITS + len(after.GROUPS)]))
    assert groups["carboxylic_acid"] == 1 and groups["primary_amine"] == 0 and groups["phenol"] == 0
    y = dict(zip(after.GROUPS, after.features("NCCc1ccc(O)c(O)c1")[after.NBITS:after.NBITS + len(after.GROUPS)]))
    assert y["primary_amine"] == 1 and y["phenol"] == 2 and y["carboxylic_acid"] == 0
    assert x[after.NBITS + len(after.GROUPS)] == 10 and x[-3] == 2 and x[-2] == 0          # heavy atoms, oxygens, nitrogens
    assert after.features("not a structure") is None and after.features("") is None and after.features(None) is None
    ok, many = after.features_many([ACID, "nonsense", AMINE], procs=1)
    assert ok.tolist() == [True, False, True] and many.shape == (2, after.WIDTH) and np.array_equal(many[0], x)
    ok2, many2 = after.features_many([ACID, "nonsense", AMINE] * 400, procs=2)   # several cores give the same numbers, in order
    assert ok2.tolist() == [True, False, True] * 400 and np.array_equal(many2[:2], many) and np.array_equal(many2[-2:], many)
    assert after.features_many([], 2)[1].shape == (0, after.WIDTH)


def test_the_adducts_a_molecule_showed_and_did_not_show():
    models = {"[M-H]-": Stub(ACID_AT)}
    store = Store([(0, 0, 145.1, PEAKS, HEIGHTS), (0, 2, 143.1, PEAKS, HEIGHTS),     # 0 was seen with a proton and without one
                   (1, 0, 145.1, PEAKS, HEIGHTS),                                    # 1 only with a proton
                   (2, 3, 145.1, PEAKS, HEIGHTS)])                                   # 2 with an adduct nobody watches
    lists = {0: a_list([(AMINE, 0.5), (ACID, 0.3)]), 1: a_list([(ACID, 0.5), (AMINE, 0.3)]),
             2: a_list([(ACID, 0.5), (AMINE, 0.3)]), 3: a_list([(AMINE, 0.5), (ACID, 0.3)])}   # 3 has no spectrum: nothing to read

    def run(them, **more):
        state = after.State(them)
        return state, after.adducts(state, store, None, ADDUCTS, models=models, **more)

    state, d = run(lists)
    w = after.ADDUCT_W
    assert state.score[0] == pytest.approx(np.log([0.5, 0.3]) + w * np.log([0.1, 0.9]))     # shown: ln p
    assert state.score[1] == pytest.approx(np.log([0.5, 0.3]) + w * np.log([0.1, 0.9]))     # not shown: ln (1 - p)
    assert state.score[2] == pytest.approx(np.log([0.5, 0.3]) + w * np.log([0.1, 0.9]))
    assert state.score[3] == pytest.approx(np.log([0.5, 0.3]))
    assert [state.order[i].tolist() for i in range(4)] == [[1, 0], [1, 0], [1, 0], [0, 1]]   # the acid first where it lost a proton, last elsewhere
    assert d["watched"] == ["[M-H]-"] and d["molecules_read"] == 3 and d["shown"] == {"[M-H]-": 1}
    assert d["lists_changed"] == 3 and d["firsts_changed"] == 3

    # what the gate is sure of takes more than that to move
    sure = {0: a_list([(AMINE, 0.9), (ACID, 0.05)])}
    assert run(sure)[0].order[0].tolist() == [0, 1]
    # a classifier is believed between 2% and 98%, and a structure that cannot be read takes the list's mean: no evidence
    models["[M-H]-"] = Stub(ACID_AT, 1.0, 0.0)
    state, _ = run({0: a_list([(AMINE, 0.5), (ACID, 0.3), ("nonsense", 0.1)])})
    like = np.log([after.ADDUCT_CLIP, 1 - after.ADDUCT_CLIP])
    assert state.score[0] == pytest.approx(np.log([0.5, 0.3, 0.1]) + w * np.array([like[0], like[1], like.mean()]))
    # a watched adduct the store does not number is left out; without classifiers nothing moves
    models = {"[M-H]-": Stub(ACID_AT), "[M+K]+": Stub(ACID_AT)}
    assert run(lists)[1]["watched"] == ["[M-H]-"]
    models = {}
    state, d = run(lists)
    assert d["watched"] == [] and d["lists_changed"] == 0 and all(state.order[i].tolist() == [0, 1] for i in range(4))
    # one molecule breaking costs that molecule only
    models = {"[M-H]-": Stub(ACID_AT)}

    class Breaks(Store):
        def rows_of(self, i):
            if i == 1:
                raise RuntimeError("no rows")
            return super().rows_of(i)

    bad, failed = Breaks([(0, 2, 143.1, PEAKS, HEIGHTS), (1, 2, 143.1, PEAKS, HEIGHTS)]), []
    state = after.State({0: lists[0], 1: lists[0]})
    after.adducts(state, bad, None, ADDUCTS, models=models, failed=failed)
    assert state.order[0].tolist() == [1, 0] and state.order[1].tolist() == [0, 1]
    assert failed == [(1, "after: adducts", "RuntimeError: no rows")]
    with pytest.raises(RuntimeError, match="no rows"):
        after.adducts(after.State({0: lists[0], 1: lists[0]}), bad, None, ADDUCTS, models=models)


def a_pack(tmp, n: int = 150):
    """A pack's tables with molecules whose adducts follow their groups: the acids were seen without a proton, the amines
    with one, and one molecule in three with sodium whatever it is (by chance). The public libraries measured the opposite:
    not read."""
    lightgbm = pytest.importorskip("lightgbm")  # noqa: F841
    chains = ["C" * k for k in range(1, 11)]
    rings = ["", "c1ccccc1", "C1CCCCC1", "c1ccc(C)cc1", "C1CCCC1", "c1ccc(OC)cc1", "C(C)", "C(CC)", "OC", "c1ccc(Cl)cc1", "C(C)(C)", "c1ccsc1",
             "C=C", "CC=C", "c1ccc(F)cc1"]
    acids = [c + r + "C(=O)O" for c in chains for r in rings][:n]
    amines = [c + r + "CN" for c in chains for r in rings][:n]
    parents = acids + amines + [None]
    names = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M-H]-", "other+", "other-"]
    libs = ["gnps", "enveda-180", "enveda-np-examples"]
    sodium = np.random.default_rng(0).random(len(parents) - 1) < 1 / 3
    rows = []
    for m, s in enumerate(parents[:-1]):
        acid = m < len(acids)
        rows.append((m, 1 + m % 2, names.index("[M-H]-" if acid else "[M+H]+")))
        rows.append((m, 0, names.index("[M+H]+" if acid else "[M-H]-")))           # a public library: the other way round
        if sodium[m]:
            rows.append((m, 2, names.index("[M+Na]+")))
    rows.append((len(parents) - 1, 1, 0))                                        # a molecule without a structure
    pack = tmp / "pack"
    pack.mkdir()
    (pack / "meta.json").write_text(json.dumps({"libs": libs, "adducts": names}))
    pd.DataFrame(rows, columns=["mol", "lib", "adduct"]).astype({"mol": "int32", "lib": "int16", "adduct": "int8"}).to_parquet(pack / "rows.parquet")
    pd.DataFrame({"parent": parents}).to_parquet(pack / "mols.parquet")
    return pack, acids, amines, names, int(sodium.sum())


def test_the_adduct_classifiers_are_grown_from_the_packs_own_tables(tmp_path):
    pack, acids, amines, names, sodium = a_pack(tmp_path)
    table, got = after.adduct_table(pack)
    assert got == names and len(table) == len(acids) + len(amines) and table["smiles"].tolist() == acids + amines
    assert table["[M-H]-"].tolist() == [True] * len(acids) + [False] * len(amines)          # Enveda's spectra only
    assert table["[M+H]+"].tolist() == [False] * len(acids) + [True] * len(amines)
    assert table["[M+Na]+"].sum() == sodium > 1.5 * after.ADDUCT_MIN and not table["[M+NH4]+"].any()
    lib = tmp_path / "under" / "lib"                                              # a pack that keeps the tables under lib/
    lib.parent.mkdir()
    pack.rename(lib)
    pack = lib.parent
    assert after.adduct_table(pack)[0].equals(table)

    models, info = after.grow(pack, procs=2)
    assert info["molecules"] == len(table) and set(models) == {"[M+H]+", "[M-H]-", "[M+Na]+"}      # formate is not in this pack's names
    assert list(info["adducts"]) == ["[M+H]+", "[M-H]-", "[M+Na]+"]
    assert info["adducts"]["[M-H]-"]["share"] == 0.5 and info["adducts"]["[M-H]-"]["auc"] > 0.99 and info["adducts"]["[M+H]+"]["auc"] > 0.99
    assert info["adducts"]["[M+Na]+"]["share"] == round(sodium / len(table), 4)  # (sodium follows nothing of the structure)
    x = np.stack([after.features(s) for s in ("OC(=O)CCc1ccc(CC)cc1", "NCCCc1ccc(CC)cc1")])
    p = models["[M-H]-"].predict(x)
    assert p[0] > 0.9 and p[1] < 0.1
    again, _ = after.grow(pack, procs=1)
    assert np.allclose(again["[M-H]-"].predict(x), p, atol=1e-6)                 # the same classifiers whatever the cores

    # the whole step: the classifiers grown here move the acid as the stubs did
    code = {n: k for k, n in enumerate(ADDUCTS)}
    store = Store([(0, code["[M-H]-"], 143.1, PEAKS, HEIGHTS), (1, code["[M+H]+"], 145.1, PEAKS, HEIGHTS)])
    lists = {0: a_list([("NCCCc1ccc(CC)cc1", 0.5), ("OC(=O)CCc1ccc(CC)cc1", 0.3)]),
             1: a_list([("OC(=O)CCc1ccc(CC)cc1", 0.5), ("NCCCc1ccc(CC)cc1", 0.3)])}
    out, info = after.apply("adducts", lists, store, pack, ADDUCTS, N_TEST, procs=2)
    assert order(out) == {0: order(lists)[0][::-1], 1: order(lists)[1][::-1]}
    said = after.lines(info)
    assert said[0].startswith(f"ZINFER after adducts: classifiers grown on {len(table)} molecules Enveda measured (observed for: [M+H]+ 50% AUC 1.00, "
                              "[M-H]- 50% AUC 1.00, [M+Na]+ ")
    assert said[0].endswith("; 2 lists read with 3 adducts at weight 0.5: 2 lists changed, 2 first places")

    # an adduct too few molecules showed has no classifier, and the log says so
    for name in ("none", "few"):
        (tmp_path / name).mkdir()
    models, info = after.grow(a_pack(tmp_path / "none", 0)[0])
    assert models == {} and info["molecules"] == 0
    pack2 = a_pack(tmp_path / "few", 30)[0]
    models, info = after.grow(pack2)
    assert models == {} and all("left_out" in v for v in info["adducts"].values()) and list(info["adducts"]) == ["[M+H]+", "[M-H]-", "[M+Na]+"]
    out, info = after.apply("adducts", lists, store, pack2, ADDUCTS, N_TEST)
    assert order(out) == order(lists) and info["lists_changed"] == 0
    assert "[M-H]- 50% LEFT OUT" in after.lines(info)[0] and "0 lists read with 0 adducts" in after.lines(info)[0]


def test_one_structure_one_molecule():
    lists = {0: a_list([(FLAVONE, 0.6), (ALKANE, 0.3)]),                      # two molecules hold the flavone first:
             1: a_list([(FLAVONE, 0.9), (SUGAR, 0.05)]),                      # this one believes it more, and keeps it
             2: a_list([(PEPTIDE, 0.7), (SUGAR, 0.2)])}
    state = after.State(lists)
    d = after.uniq(state, rounds=1)
    s = after.SAME
    assert state.score[0] == pytest.approx([np.log(0.6) + np.log(1 - s * 0.9), np.log(0.3)])
    assert state.score[1] == pytest.approx([np.log(0.9) + np.log(1 - s * 0.6), np.log(0.05) + np.log(1 - s * 0.2)])
    assert state.score[2] == pytest.approx([np.log(0.7), np.log(0.2) + np.log(1 - s * 0.05)])
    assert [state.order[i].tolist() for i in range(3)] == [[1, 0], [0, 1], [0, 1]]
    assert d == {"structures_in_several_lists": 2, "first_in_several_lists": 1, "same": s, "rounds": 1, "firsts_changed": 1}
    # the second round charges the gate's scores again, by what the molecules believe after the first: the molecule that
    # keeps the flavone pays less (the other has given it up), the other pays about the same
    state = after.State(lists)
    after.uniq(state, rounds=2)
    q0 = 0.9 * 0.6 * (1 - s * 0.9) / (0.6 * (1 - s * 0.9) + 0.3)                 # what molecule 0 believes of the flavone after round 1
    q1 = 0.95 * 0.9 * (1 - s * 0.6) / (0.9 * (1 - s * 0.6) + 0.05 * (1 - s * 0.2))
    assert state.score[0][0] == pytest.approx(np.log(0.6) + np.log(1 - s * q1)) and state.score[0][1] == pytest.approx(np.log(0.3))
    assert state.score[1][0] == pytest.approx(np.log(0.9) + np.log(1 - s * q0)) and q0 < 0.6 < q1
    out, info = after.apply("uniq", lists, None, None, ADDUCTS, N_TEST)
    assert order(out) == {0: [ALKANE, FLAVONE], 1: [FLAVONE, SUGAR], 2: [PEPTIDE, SUGAR]}
    assert after.lines(info)[0] == ("ZINFER after uniq: 2 structures are in more than one list, 1 are first in more than one; another molecule's "
                                    "belief counts at 0.8: 1 first places changed")
    # the same drawing under another SMILES is the same structure: the metric key speaks
    twice = {0: a_list([("OCC", 0.6), (ALKANE, 0.3)]), 1: a_list([("CCO", 0.9), (SUGAR, 0.05)])}
    for g in twice.values():
        g["metric_key"] = g["metric_key"].replace({"key:OCC": "key:CCO"})
    assert order(after.apply("uniq", twice, None, None, ADDUCTS, N_TEST)[0])[0] == [ALKANE, "OCC"]
    # three molecules with one structure: each loses by what the two others believe
    three = {i: a_list([(FLAVONE, p), (ALKANE, 0.2)]) for i, p in enumerate((0.7, 0.5, 0.3))}
    state = after.State(three)
    after.uniq(state, rounds=1)
    assert state.score[0][0] == pytest.approx(np.log(0.7) + np.log(1 - s * 0.5) + np.log(1 - s * 0.3))
    assert state.score[2][0] == pytest.approx(np.log(0.3) + np.log(1 - s * 0.7) + np.log(1 - s * 0.5))
    # a first place the library recognises is not given up
    firm = {0: a_list([(FLAVONE, 0.6, "K", 0.97), (ALKANE, 0.3)]), 1: lists[1]}
    assert order(after.apply("uniq", firm, None, None, ADDUCTS, N_TEST)[0])[0] == [FLAVONE, ALKANE]
    # nothing shared, nothing moved
    alone = {0: lists[0], 2: lists[2]}
    out, info = after.apply("uniq", alone, None, None, ADDUCTS, N_TEST)
    assert order(out) == order(alone) and info["uniq"]["structures_in_several_lists"] == 0 and info["lists_changed"] == 0


def test_the_training_files_synthetic_compounds_go_to_the_end(tmp_path):
    rows = [  # inchikey14, libs, np_score, in_coconut
        ("AAAAAAAAAAAAAA", "enveda-180", -1.2, False),                  # Enveda's synthetic library only: A
        ("BBBBBBBBBBBBBB", "enveda-180;gnps", -0.4, False),             # a public library too: B
        ("CCCCCCCCCCCCCC", "mona", 0.0, False),                         # public only: B
        ("NNNNNNNNNNNNNN", "enveda-np-examples;enveda-180", -1.0, False),   # Enveda filed it as a natural product
        ("OOOOOOOOOOOOOO", "enveda-180", -1.0, True),                   # COCONUT lists it
        ("PPPPPPPPPPPPPP", "enveda-180", 0.3, False),                   # NP-like
        ("QQQQQQQQQQQQQQ", "enveda-180", np.nan, False),                # no NP-likeness: read as synthetic
        ("RRRRRRRRRRRRRR", "enveda-180", -1.0, False), ("RRRRRRRRRRRRRR", "gnps", 0.8, False),     # two structures, one NP-like: not synthetic
        ("SSSSSSSSSSSSSS", "enveda-180", -1.0, False), ("SSSSSSSSSSSSSS", "gnps", -0.8, False),    # two structures, one public: B
    ]
    pd.DataFrame(rows, columns=["inchikey14", "libs", "np_score", "in_coconut"]).to_parquet(tmp_path / "molecules.parquet")
    table = after.synthetic(tmp_path)
    assert table == {"AAAAAAAAAAAAAA": "A", "BBBBBBBBBBBBBB": "B", "CCCCCCCCCCCCCC": "B", "QQQQQQQQQQQQQQ": "A", "SSSSSSSSSSSSSS": "B"}

    def c(name, p, key=None, kind="K", lib=np.nan):
        return (name, p, kind, lib, key)

    a, b, n = "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "NNNNNNNNNNNNNN"
    lists = {
        0: a_list([c("a", 0.5, a), c("x", 0.3), c("y", 0.1)]),                    # A leaves the first place
        1: a_list([c("b", 0.5, b), c("x", 0.3), c("y", 0.1)]),                    # B keeps the first place
        2: a_list([c("x", 0.5), c("b", 0.3, b), c("y", 0.1), c("a", 0.05, a)]),   # further down both go, in their order
        3: a_list([c("a", 0.5, a, "P"), c("x", 0.3), c("a2", 0.1, a, "D")]),      # the same block from PubChem or lane 4: not the file's compound
        4: a_list([c("a", 0.5, a, "K", 0.95), c("b", 0.3, b), c("x", 0.1)]),      # the library recognises the first: it stays
        5: a_list([c("a", 0.5, a), c("b", 0.3, b)]),                              # all synthetic: nothing to put first
        6: a_list([c("n", 0.5, n), c("x", 0.3)]),                                 # a natural product of the file
        7: a_list([c("a", 0.9, a)]),
    }
    out, info = after.apply("synth", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["x", "y", "a"], 1: ["b", "x", "y"], 2: ["x", "y", "b", "a"], 3: ["a", "x", "a2"], 4: ["a", "x", "b"], 5: ["a", "b"],
                          6: ["n", "x"], 7: ["a"]}
    assert info["synth"] == {"synthetic_in_the_file": 5, "sunk_only_enveda": 2, "sunk_public": 2, "lists_changed": 3, "firsts_changed": 1}
    assert info["lists_changed"] == 3 and info["firsts_changed"] == 1
    assert after.lines(info)[0] == ("ZINFER after synth: 5 molecules of the training file read as synthetic; 2 candidates only Enveda's synthetic "
                                    "library measured and 2 of the public libraries went to the end of their lists: 3 lists changed, 1 first places")


def test_the_steps_named_and_their_order():
    assert after.parse("synth, net") == ("net", "synth") and after.parse(["uniq", "adducts"]) == ("adducts", "uniq")
    assert after.parse("lib,net,adducts,uniq,synth,swap,d2,keep1,libx,iso,fr325,promo,stack,xdocs") == after.STEPS and after.parse("net,net") == ("net",)
    assert after.parse("libx,xdocs,stack") == ("stack", "xdocs", "libx") and after.parse("fr325,iso,promo,xdocs") == ("xdocs", "promo", "iso", "fr325")
    assert after.parse("libx,lib") == ("lib", "libx") and after.parse("fr325,libx,stack") == ("stack", "libx", "fr325")
    assert after.parse("") == () and after.parse(None) == () and after.parse(()) == ()
    assert after.parse("lib,swap,d2,synth,keep1") == ("keep1", "synth", "swap", "d2", "lib")
    with pytest.raises(ValueError, match="--after names steps among keep1, net, adducts, uniq, synth, swap, d2, lib, stack, xdocs, promo, libx, iso, fr325, not \\['sink'\\]"):
        after.parse("net,sink")


def test_a_list_without_evidence_is_the_gates_list(tmp_path):
    pd.DataFrame([("AAAAAAAAAAAAAA", "enveda-np-examples", 1.0, True)],
                 columns=["inchikey14", "libs", "np_score", "in_coconut"]).to_parquet(tmp_path / "molecules.parquet")
    store = Store([(0, 0, 239.07, PEAKS, HEIGHTS), (1, 0, 300.0, OTHER, HEIGHTS)])
    lists = {
        0: a_list([(ALKANE, 0.25), (FLAVONE, 0.25), (SUGAR, 0.25), (PEPTIDE, 1e-30)]),      # ties, and a chance of nothing
        1: a_list([(HYDROXY, 0.5), (METHOXY, 0.5)]),
        5: a_list([(ACID, 1.0)]),
        7: a_list([]),                                                                      # a molecule without a list
    }
    for steps in ("net", "uniq", "synth", "net,uniq,synth"):
        out, info = after.apply(steps, lists, store, tmp_path, ADDUCTS, N_TEST)
        assert list(out) == [0, 1, 5, 7] and all(out[i].equals(lists[i]) for i in lists), steps
        assert info["lists_changed"] == 0 and info["firsts_changed"] == 0 and info["steps"] == list(after.parse(steps))
    # the steps add to the number the list is ordered by: a list ordered by something else is read by its places
    odd = {0: a_list([(ALKANE, 0.2), (FLAVONE, 0.6), (SUGAR, 0.1)]), 1: a_list([(HYDROXY, 0.5), (METHOXY, 0.4)]).drop(columns="final")}
    odd[1]["final"] = [3.0, 2.0]
    state = after.State(odd)
    assert state.score[0] == pytest.approx(-np.log([1, 2, 3]) - 1) and state.score[1] == pytest.approx(-np.log([1, 2]) - 1)
    out, info = after.apply("net,uniq,synth", odd, store, tmp_path, ADDUCTS, N_TEST)
    assert all(out[i].equals(odd[i]) for i in odd) and info["lists_changed"] == 0
    # what the listed candidates hold together stays theirs
    state = after.State(lists)
    assert state.prob(0)[:3] == pytest.approx([0.25, 0.25, 0.25]) and state.prob(1).sum() == pytest.approx(1.0) and len(state.prob(7)) == 0
    state.score[0] = state.score[0] + np.array([0.0, 1.0, 0.0, 0.0])
    assert state.prob(0).sum() == pytest.approx(0.75) and state.prob(0)[1] == pytest.approx(0.75 * np.e / (np.e + 2), rel=1e-6)


def test_a_step_that_breaks_leaves_the_lists_as_they_were(monkeypatch, tmp_path):
    lists = {0: a_list([(FLAVONE, 0.6), (ALKANE, 0.3)]), 1: a_list([(FLAVONE, 0.9), (SUGAR, 0.05)]),
             2: a_list([("a", 0.5, "K", np.nan, "AAAAAAAAAAAAAA"), ("x", 0.3)])}
    pd.DataFrame([("AAAAAAAAAAAAAA", "enveda-180", -1.0, False)],
                 columns=["inchikey14", "libs", "np_score", "in_coconut"]).to_parquet(tmp_path / "molecules.parquet")
    good, _ = after.apply("uniq,synth", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(good) == {0: [ALKANE, FLAVONE], 1: [FLAVONE, SUGAR], 2: ["x", "a"]}

    def breaks(state, *args, **kwargs):
        for i in state.ids:                                                   # half done, then gone
            state.score[i] = state.score[i][::-1].copy()
            state.order[i] = state.order[i][::-1].copy()
        raise RuntimeError("out of luck")

    monkeypatch.setattr(after, "uniq", breaks)
    seen = []
    out, info = after.apply("uniq,synth", lists, None, tmp_path, ADDUCTS, N_TEST, on_error=lambda step, err: seen.append((step, str(err))))
    assert order(out) == {0: [FLAVONE, ALKANE], 1: [FLAVONE, SUGAR], 2: ["x", "a"]}       # the step before and after it stand
    assert seen == [("uniq", "out of luck")] and info["failed_steps"] == ["uniq"] and info["uniq"] == {"error": "RuntimeError: out of luck"}
    said = after.lines(info)
    assert said[0] == "ZINFER after uniq: FAILED (RuntimeError: out of luck): the lists are as they were before it"
    assert said[1].startswith("ZINFER after synth: ") and said[2] == "ZINFER after (uniq, synth): 1 of 3 lists changed, 1 first structures are other than the gate's"
    with pytest.raises(RuntimeError, match="out of luck"):
        after.apply("uniq,synth", lists, None, tmp_path, ADDUCTS, N_TEST)


def test_no_step_adds_or_takes_a_structure(tmp_path):
    rng = np.random.default_rng(3)
    pool = [FLAVONE, HYDROXY, METHOXY, ALKANE, PEPTIDE, SUGAR, ACID, AMINE, "CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "CN1CCCC1c1cccnc1"]
    keys = [chr(65 + k) * 14 for k in range(len(pool))]
    pd.DataFrame({"inchikey14": keys, "libs": ["enveda-180", "gnps"] * 6, "np_score": rng.normal(size=len(pool)),
                  "in_coconut": [False] * len(pool)}).to_parquet(tmp_path / "molecules.parquet")
    lists, spectra = {}, []
    for i in range(12):
        take = rng.permutation(len(pool))[: rng.integers(1, 9)]
        p = np.sort(rng.dirichlet(np.ones(len(take))))[::-1] * rng.uniform(0.3, 1.0)
        lists[i] = a_list([(pool[k], float(q), "KPD"[k % 3], float(rng.uniform(0, 1)), keys[k]) for k, q in zip(take, p)])
        for _ in range(int(rng.integers(1, 4))):
            spectra.append((i, int(rng.integers(0, 3)), 200.0 + i, [m + (14.0157 if rng.random() < 0.3 else 0.0) for m in PEAKS],
                            (np.array(HEIGHTS) * rng.uniform(0.5, 1.5, len(PEAKS))).tolist()))
    store = Store(spectra)
    models = {"[M-H]-": Stub(ACID_AT), "[M+H]+": Stub(after.NBITS + list(after.GROUPS).index("primary_amine"), 0.8, 0.4)}
    state = after.State(lists)
    after.net(state, store, N_TEST)
    after.adducts(state, store, None, ADDUCTS, models=models)
    after.uniq(state)
    after.synth(state, tmp_path)
    moved = 0
    for i, g in lists.items():
        assert sorted(state.order[i].tolist()) == list(range(len(g)))         # every list is its own structures, each once
        moved += int((state.order[i] != np.arange(len(g))).any())
        if len(g) and g["lib_best"].iloc[0] >= after.FIRM:
            assert state.order[i][0] == 0
    assert moved >= 6
    out, info = after.apply("net,uniq,synth", lists, store, tmp_path, ADDUCTS, N_TEST)
    for i, g in lists.items():
        assert sorted(out[i]["smiles"]) == sorted(g["smiles"]) and list(out[i].columns) == list(g.columns)
        assert out[i].loc[g.index].equals(g)                                     # the very rows, in another order
    assert [x.split(":")[0] for x in after.lines(info)] == ["ZINFER after net", "ZINFER after uniq", "ZINFER after synth", "ZINFER after (net, uniq, synth)"]


def with_scores(g: pd.DataFrame, scores: dict) -> pd.DataFrame:
    """The list with the scorers' columns of swap: {column: values in the list's order}."""
    for c in after.SWAP_COLS:
        g[c] = list(scores.get(c, np.zeros(len(g))))[: len(g)]
    return g


def test_the_scorers_agreement_the_derivative_second_and_the_library_first(tmp_path):
    up = {c: [0.0, 0.5, 1.0, 2.0] for c in after.SWAP_COLS}                       # every scorer prefers the last ones
    lists = {
        0: with_scores(a_list([("CCO", 0.4), ("CCCC", 0.3), ("COC", 0.2), ("OCC", 0.1)]), dict(up)),       # COC: same formula, all agree
        1: with_scores(a_list([("CCO", 0.4), ("CCCC", 0.3), ("COC", 0.2)]), {**up, "x": [0.0, 0.5, -1.0]}),   # x does not agree
        2: with_scores(a_list([("CCO", 0.4, "K", 0.83), ("CCCC", 0.3), ("COC", 0.2)]), dict(up)),      # the library knows it
        3: with_scores(a_list([("CCO", 0.4), ("CCCC", 0.3), ("CCCCO", 0.2)]), dict(up)),               # no candidate of its formula
    }
    out, info = after.apply("swap", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["COC", "CCO", "CCCC", "OCC"], 1: ["CCO", "CCCC", "COC"], 2: ["CCO", "CCCC", "COC"], 3: ["CCO", "CCCC", "CCCCO"]}
    assert info["swap"]["read"] == 3 and info["swap"]["agreed"] == 1 and info["firsts_changed"] == 1
    many = {i: with_scores(a_list([("CCO", 0.5), ("COC", 0.1 + 0.01 * i)]), {c: [0.0, 1.0] for c in after.SWAP_COLS}) for i in range(20)}
    out, info = after.apply("swap", many, None, tmp_path, ADDUCTS, N_TEST)
    moved = sorted(i for i, g in out.items() if g["smiles"].iloc[0] == "COC")
    assert moved == list(range(20 - after.SWAP_MAX, 20)) and info["swap"]["agreed"] == 20      # the ones believed most

    lists = {
        0: a_list([("a", 0.5), ("b", 0.2), ("c", 0.1), ("d", 0.05, "D")]),                       # its derivative goes second
        1: a_list([("a", 0.5), ("b", 0.2, "D"), ("c", 0.1), ("d", 0.05, "D")]),                  # already second
        2: a_list([("a", 0.5, "K", 0.85), ("b", 0.2), ("c", 0.1), ("d", 0.05, "D")]),            # the library knows it
        3: a_list([("a", 0.5), ("b", 0.2), ("c", 0.1), ("d", 0.001, "D")]),                       # believed least: not taken
        4: a_list([("a", 0.5), ("b", 0.2), ("c", 0.1)]),                                         # no derivative
    }
    out, info = after.apply("d2", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["a", "d", "b", "c"], 1: ["a", "b", "c", "d"], 2: ["a", "b", "c", "d"], 3: ["a", "b", "c", "d"], 4: ["a", "b", "c"]}
    assert info["d2"]["with_a_derivative"] == 3 and info["d2"]["taken"] == 2 and info["firsts_changed"] == 0

    lists = {
        0: a_list([("a", 0.5, "P"), ("b", 0.2, "K", 0.70), ("c", 0.1, "K", 0.82)]),               # the best match goes first
        1: a_list([("a", 0.5, "K", 0.91), ("b", 0.2, "K", 0.99)]),                               # the shield: it stays
        2: a_list([("a", 0.5, "P"), ("b", 0.2), ("c", 0.1, "K", 0.75)]),                         # a weaker match goes second
        3: a_list([("a", 0.5, "K", 0.85), ("b", 0.2, "K", 0.89), ("c", 0.1, "D")]),
        4: a_list([("a", 0.5, "P"), ("b", 0.2, "K", 0.71)]),                                     # under LIB_SECOND
        5: a_list([("a", 0.5, "K", 0.86), ("b", 0.2, "K", 0.86)]),                               # a tie: the first stays
    }
    out, info = after.apply("lib", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["c", "a", "b"], 1: ["a", "b"], 2: ["a", "c", "b"], 3: ["b", "a", "c"], 4: ["a", "b"], 5: ["a", "b"]}
    d = info["lib"]
    assert (d["over"], d["shielded"], d["seconds"], d["first_was"], info["firsts_changed"]) == (5, 1, 1, {"K": 1, "P": 1}, 2)
    said = after.lines(info)
    assert said[0] == ("ZINFER after lib: 5 lists have a library match of 0.72 or more, 1 of them with a first place matched at 0.9 or more "
                       "(shield); the match went first in 2 (of 0.8 or more; the first was of K 1, P 1), second in 1")
    for i, g in lists.items():                                                         # the very rows, in another order
        assert out[i].loc[g.index].equals(g)


def test_keep1_gives_the_first_place_back_to_the_gate(tmp_path):
    bare = {0: a_list([("b", 0.5), ("a", 0.4)]), 1: a_list([("a", 0.5), ("b", 0.4)]), 2: a_list([("z", 0.9)])}
    lists = {0: a_list([("a", 0.5), ("c", 0.3), ("b", 0.2)]),                     # the evidence put a first: b comes back
             1: a_list([("a", 0.5), ("b", 0.4)]),                                 # the same first
             2: a_list([("a", 0.5), ("b", 0.4)]),                                 # the gate's first is no longer listed
             3: a_list([("a", 0.5)])}                                             # no list without the evidence: its own first
    marked = after.mark_gate_first(lists, bare)
    assert [marked[i]["gate_first"].tolist() for i in range(4)] == [[False, False, True], [True, False], [False, False], [True]]
    assert after.mark_gate_first(lists, None)[0]["gate_first"].tolist() == [True, False, False]
    out, info = after.apply("keep1", marked, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["b", "a", "c"], 1: ["a", "b"], 2: ["a", "b"], 3: ["a"]}
    assert info["keep1"]["firsts_changed"] == 1 and info["keep1"]["not_in_the_list"] == 1
    assert after.lines(info)[0] == ("ZINFER after keep1: the gate's first structure back first in 1 of 4 lists (1 lists no longer hold it); "
                                    "no step that sorts or sinks moves a first place")
    # then no step that sorts moves the first place, and lib still may
    two = {0: a_list([("CCO", 0.1, "K", np.nan, "AAAAAAAAAAAAAA"), ("COC", 0.9, "K", 0.85)])}
    pd.DataFrame([("AAAAAAAAAAAAAA", "enveda-180", -1.0, False)],
                 columns=["inchikey14", "libs", "np_score", "in_coconut"]).to_parquet(tmp_path / "molecules.parquet")
    out, _ = after.apply("synth", two, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["COC", "CCO"]}                                     # synth sinks the synthetic first
    out, _ = after.apply("keep1,synth", two, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["CCO", "COC"]}                                     # keep1 holds it
    out, _ = after.apply("keep1,synth,lib", two, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["COC", "CCO"]}                                     # lib still moves it


# ---- libx: the public notebooks' library overlay ----------------------------------------------------------------------
def test_the_cosine_of_the_overlay():
    cos, k = after.cosine(PEAKS, HEIGHTS, PEAKS, HEIGHTS)
    assert cos == pytest.approx(1.0) and k == 8
    cos, k = after.cosine(PEAKS, HEIGHTS, [m + 0.01 for m in PEAKS], HEIGHTS)        # within 0.015 Da
    assert cos == pytest.approx(1.0) and k == 8
    cos, k = after.cosine(PEAKS, HEIGHTS, [m + 0.02 for m in PEAKS], HEIGHTS)        # beyond it
    assert cos == 0.0 and k == 0
    cos, k = after.cosine([100.0, 100.01], [1.0, 1.0], [100.005], [1.0])            # one to one: one reference peak, one match
    assert k == 1 and cos == pytest.approx(np.sqrt(0.5))
    assert after.cosine([], [], PEAKS, HEIGHTS) == (0.0, 0)


def _source(spectra: list, structures: list) -> dict:
    """spectra: (precursor, polarity, structure index, [m/z], [intensity]); structures: (smiles, mass)."""
    return {"off": np.cumsum([0] + [len(x[3]) for x in spectra]), "mz": np.concatenate([np.asarray(x[3], float) for x in spectra]),
            "it": np.concatenate([np.asarray(x[4], float) for x in spectra]), "prec": [x[0] for x in spectra],
            "pol": [x[1] for x in spectra], "mol": [x[2] for x in spectra],
            "smiles": np.array([x[0] for x in structures], dtype=object), "mass": np.array([x[1] for x in structures], float)}


def test_libx_puts_the_librarys_structure_first_or_second():
    H = 1.007276
    weak_mz, weak_it = OTHER[:6] + [61.5, 73.5], HEIGHTS[:6] + [0.5, 0.5]              # six of the eight peaks and two others
    store = Store([(0, 0, 239.07, PEAKS, HEIGHTS), (1, 0, 300.0, OTHER, HEIGHTS), (2, 0, 239.07, PEAKS, HEIGHTS),
                   (3, 0, 239.07, PEAKS, HEIGHTS), (4, 0, 239.07, PEAKS, HEIGHTS)])
    store.row_pol = np.ones(5, np.int8)
    store.row_mass = store.row_prec - H
    train = _source([(239.0701, 1, 0, PEAKS, HEIGHTS), (300.0, 1, 1, weak_mz, weak_it), (239.07, -1, 2, PEAKS, HEIGHTS)],
                    [("libA", 239.07 - H), ("libB", 300.0 - H), ("neg", 239.07 - H)])
    refs = after.Refs([train])
    keys = lambda smiles: f"key:{smiles}"                                            # noqa: E731
    lists = {0: a_list([("x", 0.5), ("y", 0.3), ("libA", 0.1)]),                     # in the list: moved first
             1: a_list([("x", 0.5), ("y", 0.3)]),                                    # a weaker match (cosine 0.8..): see below
             2: a_list([("x", 0.5), ("y", 0.3)]),                                    # not in the list: put first
             3: a_list([("libA", 0.5), ("y", 0.3)]),                                 # already first
             4: a_list([(f"c{j}", 0.01) for j in range(25)])}                        # a full list keeps 25
    out, info = after.libx(lists, store, refs, keys)
    assert order(out)[0] == ["libA", "x", "y"] and order(out)[2] == ["libA", "x", "y"] and order(out)[3] == ["libA", "y"]
    assert order(out)[4][0] == "libA" and len(out[4]) == 25 and order(out)[4][1:] == [f"c{j}" for j in range(24)]
    assert out[2]["set"].iloc[0] == "L" and out[2]["metric_key"].iloc[0] == "key:libA"
    assert info["moved_first"] == 1 and info["put_first"] == 2 and info["shielded"] == 1 and info["refs"] == 3   # 3: its first is the match
    weak = after.cosine(OTHER, HEIGHTS, weak_mz, weak_it)[0]
    assert after.LIBX_SECOND <= weak < after.LIBX_FROM and order(out)[1] == ["x", "libB", "y"] and info["put_second"] == 1
    # the reference of the other polarity is never read; a mass far from the query's is refused; a first place matched
    # at the shield's cosine is not moved
    far = _source([(239.0701, 1, 0, PEAKS, HEIGHTS)], [("libA", 239.07 - H + 0.01)])
    out, info = after.libx({0: a_list([("x", 0.5)])}, store, after.Refs([far]), keys)
    assert order(out)[0] == ["x"] and info["mass_rejected"] == 1
    two = _source([(239.0701, 1, 0, PEAKS, HEIGHTS), (239.0702, 1, 1, PEAKS, [h * 1.01 for h in HEIGHTS])],
                  [("libA", 239.07 - H), ("libC", 239.07 - H)])
    out, info = after.libx({0: a_list([("libC", 0.5), ("x", 0.3)])}, store, after.Refs([two]), keys)
    assert order(out)[0] == ["libC", "x"] and info["shielded"] + info["first_already"] == 1


def test_libx_runs_last_through_apply(tmp_path):
    H = 1.007276
    store = Store([(0, 0, 239.07, PEAKS, HEIGHTS)])
    store.row_pol = np.ones(1, np.int8)
    store.row_mass = store.row_prec - H
    refs = after.Refs([_source([(239.0701, 1, 0, PEAKS, HEIGHTS)], [("CCO", 239.07 - H)])])
    lists = {0: a_list([("x", 0.5), ("y", 0.3)])}
    lists[0]["metric_key"] = ["kx", "ky"]
    out, info = after.apply("libx", lists, store, tmp_path, ADDUCTS, N_TEST, refs=refs)
    assert out[0]["smiles"].tolist() == ["CCO", "x", "y"] and info["firsts_changed"] == 1 and info["lists_changed"] == 1
    assert any(line.startswith("ZINFER after libx: 1 reference spectra") for line in after.lines(info))


def test_xdocs_puts_a_far_more_documented_candidate_of_p_over_a_first_of_k(tmp_path):
    assert (after.XDOCS_T, after.XDOCS_POP, after.XDOCS_Z, after.XDOCS_P, after.XDOCS_LIB, after.XDOCS_OVER) == (0.0, 8.0, None, None, None, ("K",))
    lists = {0: a_list([("k1", 0.5, "K"), ("k2", 0.2, "K"), ("p1", 0.1, "P"), ("p2", 0.05, "P")]),       # P leads by 7, 8 of its own: moved
             1: a_list([("k1", 0.5, "K"), ("p1", 0.1, "P")]),                                           # P leads by 2, 3 of its own: stays
             2: a_list([("p1", 0.5, "P"), ("k1", 0.1, "K")]),                                           # the first is of P: stays
             3: a_list([("k1", 0.5, "K"), ("k2", 0.1, "K")]),                                           # no candidate of P
             4: a_list([("k1", 0.5, "K"), ("p1", 0.1, "P")]),                                           # P leads by 2, 9 of its own: moved
             5: a_list([("k1", 0.5, "K"), ("p1", 0.1, "P")])}                                           # as documented as the first: stays
    for g, docs in zip(lists.values(), ([1.0, 9.0, 8.0, 9.0], [1.0, 3.0], [0.0, 9.0], [0.0, 9.0], [7.0, 9.0], [9.0, 9.0])):
        g["docs"] = docs
    out, info = after.apply("xdocs", lists, None, tmp_path, ADDUCTS, N_TEST)
    assert order(out) == {0: ["p1", "k1", "k2", "p2"], 1: ["k1", "p1"], 2: ["p1", "k1"], 3: ["k1", "k2"], 4: ["p1", "k1"], 5: ["k1", "p1"]}
    d = info["xdocs"]
    assert (d["first_of_k"], d["with_p"], d["moved"], d["lead_median"]) == (5, 4, 2, 4.5) and info["firsts_changed"] == 2
    assert d["short"] == {"lead": 1, "pop": 1, "spectrum": 0, "library": 0}
    assert any(x.startswith("ZINFER after xdocs: 5 of 6 lists have a first of K, 4 of them a candidate of P") for x in after.lines(info))
    for g in lists.values():
        del g["docs"]
    with pytest.raises(ValueError, match="xdocs needs --docs"):
        after.apply("xdocs", lists, None, tmp_path, ADDUCTS, N_TEST)


def test_xdocs_asks_what_the_public_promotion_asks_when_told(tmp_path, monkeypatch):
    def made():
        lists = {0: a_list([("k1", 0.5, "K", 0.1), ("p1", 0.1, "P"), ("p2", 0.05, "P")]),      # documented, ahead in its set, unknown to the library
                 1: a_list([("k1", 0.5, "K", 0.1), ("p1", 0.1, "P")]),                         # documented, not ahead in its set
                 2: a_list([("k1", 0.5, "K", 0.95), ("p1", 0.1, "P")]),                        # the library recognises the first
                 3: a_list([("d1", 0.5, "D"), ("p1", 0.1, "P")]),                              # a first of D (no documentation of its own)
                 4: a_list([("k1", 0.5, "K", 0.2), ("k2", 0.3, "K", 0.92), ("p1", 0.1, "P")])}  # the library recognises the second
        docs = ([1.0, 9.0, 0.0], [1.0, 9.0], [1.0, 9.0], [np.nan, 9.0], [1.0, 0.0, 4.5])
        set_z = ([0.0, 3.0, -1.0], [0.0, 0.5], [0.0, 3.0], [0.0, 3.0], [0.0, 0.0, 3.0])
        set_p = ([0.5, 0.9, 0.1], [0.5, 0.3], [0.5, 0.9], [1.0, 0.9], [0.5, 0.5, 0.9])
        for g, d, z, q in zip(lists.values(), docs, set_z, set_p):
            g["docs"], g["set_z"], g["set_p"] = d, z, q
        return lists

    def moved(**kw):
        out, d = after.xdocs(made(), **{"t": 3.0, **kw})
        return sorted(i for i, g in out.items() if g["set"].iloc[0] == "P"), d

    assert moved()[0] == [0, 1, 2, 4]                                        # the step as it began: the lead alone (3)
    got, d = moved(z=2.0)
    assert got == [0, 2, 4] and d["short"] == {"lead": 0, "pop": 0, "spectrum": 1, "library": 0}
    assert moved(p=0.8)[0] == [0, 2, 4] and moved(z=2.0, p=0.95)[0] == []
    got, d = moved(pop=5.0)
    assert got == [0, 1, 2] and d["short"]["pop"] == 1
    got, d = moved(lib=0.9)                                                  # the strongest match of the list
    assert got == [0, 1] and d["short"]["library"] == 2
    assert moved(lib=0.9, lib_by="first")[0] == [0, 1, 4] and moved(lib=0.05)[0] == []
    assert moved(over=("K", "D"))[0] == [0, 1, 2, 4]                         # a first of D has no documentation: no lead to speak of
    got, d = moved(t=None, pop=5.0, z=2.0, lib=0.9, over=("K", "D"))         # the public rule's shape
    assert got == [0, 3] and d["first_of_k"] == 5 and d["with_p"] == 5 and d["lead_median"] == 8.0
    assert after.xdocs(made(), t=3.0, z=2.0)[0][0]["smiles"].tolist() == ["p1", "k1", "p2"]
    with pytest.raises(ValueError, match="asks nothing of PubChem's candidate"):
        after.xdocs(made(), t=None)
    with pytest.raises(ValueError, match="XDOCS_LIB_BY"):
        after.xdocs(made(), lib=0.9, lib_by="best")
    bare = made()
    for g in bare.values():
        del g["set_z"]
    with pytest.raises(ValueError, match="the lists carry no set_z"):
        after.xdocs(bare, t=3.0, z=2.0)
    assert sorted(i for i, g in after.xdocs(bare, t=3.0)[0].items() if g["set"].iloc[0] == "P") == [0, 1, 2, 4]   # not asked: not needed
    # the kernel reads the constants when the step runs, and the log says what was asked and what stopped a list
    for name, v in (("XDOCS_T", None), ("XDOCS_POP", 5.0), ("XDOCS_Z", 2.0), ("XDOCS_LIB", 0.9), ("XDOCS_OVER", ("K", "D"))):
        monkeypatch.setattr(after, name, v)
    out, info = after.apply("xdocs", made(), None, tmp_path, ADDUCTS, N_TEST)
    assert sorted(i for i, g in out.items() if g["set"].iloc[0] == "P") == [0, 3] and info["xdocs"]["moved"] == 2
    said = [x for x in after.lines(info) if x.startswith("ZINFER after xdocs:")]
    assert said == [("ZINFER after xdocs: 5 of 5 lists have a first of K or D, 5 of them a candidate of P; P's first its own documentation 5 or more, "
                     "its z-score in its set 2 or more, no library match of 0.9 or more (top) went first in 2 (its lead, median 8.0); "
                     "stopped by the pop 1, the spectrum 1, the library 1")]
    # the marks of a whole set, as casmi26.zero.infer writes them and casmi26.zero.xdlab measures them
    z, q = after.inside_marks(np.array([7, 7, 7, 7, 7, 3, 3, 9, 3]), np.array([4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, np.nan]))
    assert z[:5].tolist() == pytest.approx([2.0, -0.5, -0.5, -0.5, -0.5]) and z[5:8].tolist() == [0.0, 0.0, 0.0] and np.isnan(z[8])
    assert q[0] == pytest.approx(np.exp(4) / (np.exp(4) + 4)) and q[5:8].tolist() == pytest.approx([0.5, 0.5, 1.0]) and np.isnan(q[8])
    from casmi26.zero import xdlab

    a = xdlab.marks(pd.DataFrame({"sid": [0, 0, 0, 1, 1, 2], "sc": [1.5, -0.2, 0.3, 2.0, 2.0, np.nan]}))
    z2, q2 = after.inside_marks(a["sid"].to_numpy(), a["sc"].to_numpy())
    assert np.allclose(a["sc_z"], z2, equal_nan=True) and np.allclose(a["sc_p"], q2, equal_nan=True)


def test_promo_is_the_learned_promotion_through_apply(tmp_path):
    """The step promo: the promotion of casmi26.zero.promo, from the folder named or from the pack, of the pack's own
    Phase 1 only; one that breaks leaves the lists as they were."""
    from test_zero_promo import grown

    from casmi26.zero import gate as zgate

    def made():
        lists = {0: a_list([("k1", 0.5, "K"), ("k2", 0.2, "K"), ("p1", 0.1, "P"), ("p2", 0.05, "P")]),   # P's first far more documented: moved
                 1: a_list([("k1", 0.5, "K"), ("p1", 0.1, "P")]),                                       # a small lead: stays
                 2: a_list([("p1", 0.5, "P"), ("k1", 0.1, "K")]),                                       # the first is of P: stays
                 3: a_list([("k1", 0.5, "K"), ("k2", 0.1, "K")])}                                       # no candidate of P
        for g, docs in zip(lists.values(), ([1.0, 9.0, 9.5, 0.0], [8.0, 9.0], [9.0, 0.0], [0.0, 0.0])):
            g["docs"] = docs
        return lists

    grown(tmp_path / "m")
    out, info = after.apply("promo", made(), None, tmp_path, ADDUCTS, N_TEST, promo=tmp_path / "m")
    assert order(out) == {0: ["p1", "k1", "k2", "p2"], 1: ["k1", "p1"], 2: ["p1", "k1"], 3: ["k1", "k2"]}
    d = info["promo"]
    assert (d["lists"], d["with_p"], d["moved"], d["deeper"]) == (4, 2, 1, 0) and info["firsts_changed"] == 1 and info["lists_changed"] == 1
    assert [x for x in after.lines(info) if x.startswith("ZINFER after promo: 2 of 4 lists have a first of K and a candidate of P")]
    # after xdocs (which here moves the lists 0 and 1 itself: promo finds a first of P there) and before the others
    both, info2 = after.apply("promo,xdocs", made(), None, tmp_path, ADDUCTS, N_TEST, promo=tmp_path / "m")
    assert info2["steps"] == ["xdocs", "promo"] and order(both) == {**order(out), 1: ["p1", "k1"]}
    assert info2["xdocs"]["moved"] == 2 and (info2["promo"]["with_p"], info2["promo"]["moved"]) == (0, 0)
    # left out, the folder is the pack's; the pack's own Phase 1 only
    with pytest.raises(FileNotFoundError, match="no promotion in"):
        after.apply("promo", made(), None, tmp_path, ADDUCTS, N_TEST)
    pack = tmp_path / "pack"
    grown(pack)
    report = {"kaggle": {"K": 1}, "temperature": 1.0, "features": ["a"], "rounds": [3], "final_rounds": 3}
    (pack / "rank.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="is of another Phase 1 than the pack's"):
        after.apply("promo", made(), None, pack, ADDUCTS, N_TEST)
    info3 = json.loads((pack / "promo.json").read_text())
    (pack / "promo.json").write_text(json.dumps({**info3, "phase1": zgate.mark(report)}))
    assert order(after.apply("promo", made(), None, pack, ADDUCTS, N_TEST)[0]) == order(out)
    # a step that breaks leaves the lists as they were, and the log says so
    seen = []
    bare = made()
    for g in bare.values():
        del g["docs"]
    kept, info4 = after.apply("promo", bare, None, pack, ADDUCTS, N_TEST, on_error=lambda step, err: seen.append(step))
    assert order(kept) == order(bare) and seen == ["promo"] and info4["failed_steps"] == ["promo"]
    assert after.lines(info4)[0].startswith("ZINFER after promo: FAILED (ValueError: the promotion reads ['docs']")

