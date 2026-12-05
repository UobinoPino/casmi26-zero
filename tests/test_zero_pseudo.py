"""casmi26.zero.pseudo: files like the test drawn from the panel, and the steps after the gate played on them."""
import numpy as np
import pandas as pd

from casmi26.zero import after, bench, pseudo


def test_relatives_and_families():
    # six molecules: 0, 1, 2 are one family (most bits shared), 3 and 4 another, 5 alone
    bits = np.zeros((6, 64), np.uint8)
    bits[0, :20] = bits[1, :18] = bits[2, 2:20] = 1
    bits[3, 30:45] = bits[4, 30:44] = 1
    bits[5, 50:60] = 1
    fp = np.packbits(bits, axis=1)
    pool = np.arange(6)
    rel = pseudo.relatives_of(fp, pool, 0.5)
    assert set(rel[0]) == {1, 2} and set(rel[3]) == {4} and len(rel[5]) == 0
    assert 0 not in rel[0]                                              # a molecule is not its own relative
    rng = np.random.default_rng(0)
    # no relatives asked for: a plain draw without repeats
    got = pseudo.draw(rng, pool, rel, 4, 0.0)
    assert len(got) == 4 and len(set(got)) == 4
    # a file bigger than the pool is the pool
    assert sorted(pseudo.draw(rng, pool, rel, 50, 0.5)) == list(range(6))
    # with families, a file holds relatives far more often than a plain draw does
    def pairs(share):
        n = 0
        for seed in range(200):
            g = pseudo.draw(np.random.default_rng(seed), pool, rel, 3, share)
            assert len(g) == 3 and len(set(g)) == 3
            n += sum(1 for a in g for b in g if a < b and b in rel[int(a)])
        return n
    assert pairs(1.0) > 1.5 * pairs(0.0)


def test_the_worlds_take_their_shares():
    mols = np.arange(200)
    worlds = ["A", "B", "C", "D", "E"]
    can = {"A": np.r_[np.ones(60, bool), np.zeros(140, bool)], "C": np.r_[np.zeros(100, bool), np.ones(100, bool)]}
    got = pseudo.worlds_of(np.random.default_rng(1), mols, worlds, can)
    assert len(got) == 200 and all(w in worlds for w in got)
    share = {w: got.count(w) / 200 for w in worlds}
    for w in worlds:
        assert abs(share[w] - bench.QUOTA[w]) < 0.03, share           # the quota, molecule by molecule
    assert all(i < 60 for i, w in enumerate(got) if w == "A")           # a world only takes the molecules that can live in it
    assert all(i >= 100 for i, w in enumerate(got) if w == "C")
    # the worlds present share the whole file
    two = pseudo.worlds_of(np.random.default_rng(2), mols, ["B", "D"], {})
    assert abs(two.count("B") / 200 - 0.34 / 0.53) < 0.03


class _Data:
    """A cache with no spectra: the files have no network."""

    off = np.zeros(1, np.int64)
    mz = np.zeros(0, np.float32)
    it = np.zeros(0, np.float32)
    row_adduct = np.zeros(0, np.int64)
    row_prec = np.zeros(0, np.float64)


def _list(keys, probs):
    return pd.DataFrame({"smiles": ["C" * (n + 1) for n in range(len(keys))], "metric_key": keys, "key14": keys,
                         "final": np.log(np.array(probs, np.float64)), "lib_best": np.nan, "set": "K"})


def test_a_file_through_the_steps():
    # molecule 0 lists X before its answer Y; molecule 1 is all but sure of X, its own answer: uniq gives 0 its Y back
    lists = {(0, "B"): _list(["X", "Y"], [0.5, 0.4]), (1, "B"): _list(["X", "Z"], [0.9, 0.05])}
    answers = [frozenset({"Y"}), frozenset({"X"}), frozenset({"Q"})]
    mols, worlds = np.array([0, 1, 2]), ["B", "B", "D"]                 # molecule 2 has no list in its world: it scores 0
    got = pseudo.play(mols, worlds, lists, answers, {}, _Data(), 10)
    assert np.allclose(got["before"], [0.5, 1.0, 0.0])
    assert np.allclose(got["after"]["uniq"], [1.0, 1.0, 0.0])
    assert np.allclose(got["after"]["net"], got["before"])              # no spectra, no network: the lists stand
    assert np.allclose(got["after"]["net,uniq"], [1.0, 1.0, 0.0])
    assert got["info"]["uniq"]["structures_in_several_lists"] == 1 and got["info"]["net"]["edges"] == 0
    assert set(got["after"]) == {name for name, _, _ in pseudo.VARIANTS}
    # a variant's constants are put back, and so is the network's function
    assert after.SAME == 0.8 and after.NET_W == 0.3 and after.edges.__module__ == "casmi26.zero.after"
    # a weak uniqueness does not move it: 0.5 x (1 - 0.3 x 0.9) = 0.365 < 0.4 ... but 1 - 0.1 x 0.9 leaves X first
    weak = pseudo.play(mols, worlds, lists, answers, {}, _Data(), 10, (("uniq same 0.1", "uniq", {"SAME": 0.1}),))
    assert np.allclose(weak["after"]["uniq same 0.1"], [0.5, 1.0, 0.0]) and after.SAME == 0.8

    # the summary of several files: the gain is the mean of the files' own, by world too
    files = [{"share": 0.0, "worlds": worlds, **got}, {"share": 0.0, "worlds": worlds, **got}]
    s = pseudo.summary(files, ["B", "D"])
    assert s["draws"] == 2 and s["before"] == 0.5
    u = s["variants"]["uniq"]
    assert abs(u["gain"] - 0.5 / 3) < 1e-4 and u["se"] == 0.0 and u["draws_better"] == 2 and u["worlds"] == {"B": 0.25, "D": 0.0}
    report = {"params": {"size": 3, "roles": ["gold"], "pool": 3, "with_relatives": 0, "relative": 0.5, "draws": 2, "mass": 1.0, "docs": False,
                         "docs_w": 0.3}, "shares": {"0": s}}
    text = pseudo.lines(report)
    assert text[0].startswith("ZPSEUDO files of 3 molecules") and any("uniq" in x and "+0.1667" in x for x in text)


def test_a_file_with_a_network():
    # two molecules whose spectra are alike (eight fragments in common): an edge. Molecule 1 is all but sure of octanol;
    # molecule 0 lists a chlorobenzene before heptanol, its answer and octanol's relative: the network gives it back
    class Data:
        off = np.array([0, 8, 16], np.int64)
        mz = np.tile(np.arange(50.0, 130.0, 10.0), 2).astype(np.float32)
        it = np.ones(16, np.float32)
        row_adduct = np.zeros(2, np.int64)
        row_prec = np.array([300.0, 300.0])

    def listed(smiles, keys, probs):
        return pd.DataFrame({"smiles": smiles, "metric_key": keys, "key14": keys, "final": np.log(np.array(probs, np.float64)),
                             "lib_best": np.nan, "set": "K"})

    lists = {(0, "D"): listed(["Clc1ccccc1", "CCCCCCCO"], ["P", "Q"], [0.5, 0.45]), (1, "B"): listed(["CCCCCCCCO", "CCN"], ["R", "S"], [0.9, 0.05])}
    answers = [frozenset({"Q"}), frozenset({"R"})]
    spectra = {0: np.array([0]), 1: np.array([1])}
    got = pseudo.play(np.array([0, 1]), ["D", "B"], lists, answers, spectra, Data(), 10)
    assert got["info"]["net"]["edges"] == 1 and got["info"]["net"]["molecules_with_a_neighbour"] == 2
    assert np.allclose(got["before"], [0.5, 1.0])
    assert np.allclose(got["after"]["net"], [1.0, 1.0]) and np.allclose(got["after"]["net,uniq"], [1.0, 1.0])
    assert np.allclose(got["after"]["uniq"], [0.5, 1.0])                # no structure is in both lists
    # without the spectra there is no edge and the list stands
    bare = pseudo.play(np.array([0, 1]), ["D", "B"], lists, answers, {}, Data(), 10)
    assert bare["info"]["net"]["edges"] == 0 and np.allclose(bare["after"]["net"], [0.5, 1.0])
    s = pseudo.summary([{"share": 0.6, "worlds": ["D", "B"], **got}], ["B", "D"])
    assert s["network"] == {"edges": 1.0, "with_a_neighbour": 1.0, "neighbours_median": 1.0}
    assert s["variants"]["net"]["worlds"] == {"B": 0.0, "D": 0.5} and s["variants"]["net"]["se"] is None
