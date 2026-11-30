"""The judge X1: the richer codes (casmi26.zero.xrich) and a judge that reads them (casmi26.zero.judge with rich data).

What must hold: a rich code keeps the code of two bits in its first two bits, and every other word says what the best
explanation of the peak is (checked ion by ion, the slow way); the data of a rich judge hold the same candidates and the
same peaks as the data of two bits; the model sums the words as the bench will; a rich judge trained on the training
molecules ranks the answer of molecules it never saw; the judge of two bits is what it was.
"""
import json

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26 import fragtree
from casmi26.chem import PROTON
from casmi26.zero import frag, judge, xrich
from casmi26.zero.encdata import ADDUCTS
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN
from test_zero_judge import CFG, build_judged

RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
MORPHINE = "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5"
PEPTIDE = "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)CNC(=O)CNC(=O)C(N)Cc1ccc(O)cc1)C(=O)O"
POS, NEG, SODIUM = (ADDUCTS.index(a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+"))


def _slow(fr, mz: np.ndarray, adduct: int) -> list:
    """The best explanation of every peak, ion by ion: (depth, piece, shift, metal, ions within the tolerance, the
    other side of a single cut is another peak), or None."""
    offsets = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[adduct])
    whole = frag.mass_of(fr)
    out = []
    for p, m in enumerate(mz):
        hits = []
        for r in range(len(fr)):
            for si, s in enumerate(frag.SHIFTS):
                for oi, off in enumerate(offsets):
                    if abs(fr.mass[r] + s * fragtree.H + off - m) <= frag.TOL_DA:
                        hits.append((int(fr.depth[r]), round(float(fr.cost[r] + 0.5 * abs(s)) * 100), r, si * len(offsets) + oi, int(s), oi > 0))
        if not hits:
            out.append(None)
            continue
        depth, _, r, _, s, metal = min(hits)
        pair = False
        if depth == 1 and whole - fr.mass[r] >= fragtree.MIN_FRAGMENT_MASS:
            for q, other in enumerate(mz):
                if q != p and any(abs(whole - fr.mass[r] + t * fragtree.H + off - other) <= frag.TOL_DA for t in frag.SHIFTS for off in offsets):
                    pair = True
        out.append((depth, r, s, metal, len(hits), pair))
    return out


def test_a_rich_code_says_what_the_best_explanation_is():
    rng = np.random.default_rng(0)
    seen = {"pair": 0, "several": 0, "metal": 0, "explained": 0, "ring": 0, "two": 0}
    for smiles in (ASPIRIN, RUTIN, MORPHINE, PEPTIDE):
        fr = frag.pieces(smiles)
        a, b = xrich.cuts(fr)
        for adduct, proton in ((POS, PROTON), (NEG, -PROTON), (SODIUM, PROTON)):
            na = fragtree.MONOISOTOPIC["Na"] - fragtree.ELECTRON
            take = rng.choice(len(fr), min(len(fr), 40), replace=False)
            mz = np.concatenate([fr.mass[take] + proton + rng.integers(-3, 5, len(take)) * fragtree.H,
                                 fr.mass[take[:10]] + (na if adduct == SODIUM else proton), rng.uniform(40, 600, 25)])
            mz = mz[rng.permutation(len(mz))]                                    # the peaks of a spectrum come in any order
            rich = xrich.codes([fr, fragtree.EMPTY], mz, adduct)
            assert rich.dtype == np.uint16 and rich.shape == (2, len(mz)) and not rich[1].any()
            assert np.array_equal(xrich.plain(rich), frag.codes([fr, fragtree.EMPTY], mz, adduct))   # the first two bits: frag's code
            for p, want in enumerate(_slow(fr, mz, adduct)):
                got = xrich.describe(rich[0, p])
                if want is None:
                    assert rich[0, p] == 0 and got["shift"] is None and not got["pair"]
                    continue
                depth, r, s, metal, ions, pair = want
                assert got["depth"] == depth + 1 and got["shift"] == s and got["metal"] == metal and got["several"] == (ions > 1), (smiles, p, got, want)
                assert got["pair"] == pair, (smiles, p, got, want)
                assert (rich[0, p] >> 2) & 15 == a[r] and (rich[0, p] >> 6) & 15 == b[r]
                seen["explained"] += 1; seen["pair"] += pair; seen["several"] += ions > 1; seen["metal"] += metal
                seen["ring"] += b[r] >= xrich.RING_SINGLE; seen["two"] += depth == 2
    assert seen["explained"] > 300 and min(seen.values()) > 5, seen
    assert xrich.codes([], np.array([100.0]), POS).shape == (0, 1) and xrich.codes([frag.pieces(ASPIRIN)], np.zeros(0), POS).shape == (1, 0)
    # a spectrum after another: the query's codes, peak after peak
    fr = frag.pieces(ASPIRIN)
    spectra = [(fr.mass[:5] + PROTON, np.ones(5), POS, 181.05), (fr.mass[5:9] - PROTON, np.ones(4), NEG, 179.03)]
    q = xrich.query_codes([fr], spectra)
    assert q.shape == (1, 9) and np.array_equal(xrich.plain(q), frag.query_codes([fr], spectra)) and xrich.query_codes([fr], []).shape == (1, 0)


def test_the_cut_of_a_piece_is_the_class_of_its_bonds():
    classes = fragtree.BOND_CLASSES
    for smiles in (ASPIRIN, RUTIN, MORPHINE, PEPTIDE):
        fr = frag.pieces(smiles)
        a, b = xrich.cuts(fr)
        cnt = np.rint(fr.feat[:, len(fragtree.ATOM_PROPS) : len(fragtree.ATOM_PROPS) + len(classes)].astype(np.float32)).astype(int)
        for r in range(len(fr)):
            ring, plain = cnt[r, -1], [c for c in range(len(classes) - 1) for _ in range(cnt[r, c])]
            if fr.depth[r] == 0:
                assert (a[r], b[r]) == (0, 0)
            elif ring == 0:                                            # bonds outside every ring: one class a cleavage
                assert len(plain) == fr.depth[r] and a[r] == plain[0] + 1 and b[r] == (plain[1] + 1 if len(plain) > 1 else 0)
            else:                                                      # two bonds of one ring
                assert fr.depth[r] == 2 and b[r] == (xrich.RING_SINGLE if ring == 2 else xrich.RING_OTHER)
                assert a[r] == (plain[0] + 1 if plain else len(classes))
        assert a.max() <= len(classes) and b.max() <= xrich.RING_OTHER
    a, _ = xrich.cuts(frag.pieces(RUTIN))
    assert (a == classes.index("glycosidic") + 1).sum() >= 4            # the two sugars of rutin leave by their glycosidic bonds
    a, _ = xrich.cuts(frag.pieces(ASPIRIN))
    assert (a == classes.index("ester") + 1).any()
    assert [len(x) for x in xrich.cuts(fragtree.EMPTY)] == [0, 0]
    # the acetyl of aspirin and what is left of it: the two sides of one cut, both in the spectrum
    fr = frag.pieces(ASPIRIN)
    r0, r1 = fr.pairs[0]
    got = [xrich.describe(w) for w in xrich.codes([fr], np.array([fr.mass[r0] + PROTON, fr.mass[r1] + PROTON, 99.999]), POS)[0]]
    assert got[0]["pair"] and got[1]["pair"] and got[0]["depth"] == got[1]["depth"] == 2 and got[0]["shift"] == 0 and got[2]["depth"] == 0
    alone = xrich.describe(xrich.codes([fr], np.array([fr.mass[r0] + PROTON, 99.999]), POS)[0, 0])
    assert not alone["pair"] and alone["cut_a"] in classes


def test_the_sum_of_the_words():
    rng = np.random.default_rng(3)
    rich = rng.integers(0, 2**16, (7, 23)).astype(np.uint16)
    values = rng.normal(size=(23, xrich.N_VALUES)).astype(np.float32)
    want = np.zeros(7)
    for c in range(7):
        for p in range(23):
            at = 0
            for _, first, bits, size in xrich.GROUPS:
                want[c] += values[p, at + ((int(rich[c, p]) >> first) & ((1 << bits) - 1))]
                at += size
    assert xrich.N_VALUES == 50 and np.allclose(xrich.total(values, rich), want, atol=1e-4)
    assert np.allclose(judge.total(values, rich), want, atol=1e-4) and judge.total(values, rich[:, :0]).tolist() == [0.0] * 7
    # the judge of two bits: the same sum over four values
    codes = xrich.plain(rich)
    four = values[:, :4]
    assert np.allclose(judge.total(four, codes), four[np.arange(23)[None, :], codes].sum(1)) and np.allclose(judge.Scorer.score(codes, four), judge.total(four, codes))
    # with every group but the first worth nothing, a rich judge is the judge of two bits
    flat = np.zeros_like(values)
    flat[:, :4] = four
    assert np.allclose(xrich.total(flat, rich), judge.total(four, codes), atol=1e-5)
    assert all(w.shape == rich.shape for w in xrich.words(rich)) and max(int(w.max()) for w in xrich.words(rich)) < xrich.N_VALUES


_X1: dict = {}


def build_x1(tmp_path_factory) -> dict:
    """On the world of the judge's tests (its negatives): the data with rich codes, the two copies of a rich judge.
    Built once per run: the tests of the bench and of the judge X2 go on from it."""
    if not _X1:
        jd = build_judged(tmp_path_factory)
        w, tmp = jd["w"], tmp_path_factory.mktemp("x1")
        built = judge.build(w["cache"], w["folds"], jd["tmp"] / "mine", tmp / "xdata", procs=2, rich=True)
        fold = judge.train(w["cache"], tmp / "xdata", tmp / "x", "fold", minutes=0, steps=300, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9,
                           select=50, log_every=100)
        every = judge.train(w["cache"], tmp / "xdata", tmp / "x", "all", minutes=0, workers=0, cfg=CFG, device="cpu", log_every=100)
        _X1.update({"jd": jd, "w": w, "tmp": tmp, "built": built, "fold": fold, "all": every})
    return _X1


@pytest.fixture(scope="module")
def x1(tmp_path_factory):
    return build_x1(tmp_path_factory)


def test_the_rich_data_hold_the_same_candidates_and_peaks(x1, capsys):
    jd, w, tmp = x1["jd"], x1["w"], x1["tmp"]
    data = Data(w["cache"])
    rich, two = judge.XData(tmp / "xdata", data), judge.XData(jd["tmp"] / "xdata", data)
    assert rich.rich and not two.rich and rich.info["rich"] == 1 and jd["built"]["rich"] == 0
    assert len(rich) == len(two) > 100 and np.array_equal(rich.mol, two.mol) and np.array_equal(rich.n_cand, two.n_cand)
    assert rich.info["bytes"] == int(2 * (rich.n_cand * rich.n_peaks).sum()) and rich.info["bytes"] > 6 * two.info["bytes"]
    richer = 0
    for k in range(0, len(rich), 7):
        ra, rb = rich.block(k), two.block(k)
        for x, y in zip(ra[:4], rb[:4]):
            assert np.array_equal(x, y)
        assert ra[4].dtype == np.uint16 and np.array_equal(xrich.plain(ra[4]), rb[4])            # the same peaks, the same depth
        richer += int((ra[4] >> 2).any())
    assert richer > 10
    # two candidates with the same codes on every peak tie: rich codes leave fewer of them
    assert x1["built"]["same_codes"] <= jd["built"]["same_codes"] and x1["built"]["candidates"] == jd["built"]["candidates"]
    # one core gives the same file
    again = judge.build(w["cache"], w["folds"], jd["tmp"] / "mine", tmp / "xdata1", procs=1, rich=True, limit=40)
    a, b = (tmp / "xdata1" / "x_codes.bin").read_bytes(), (tmp / "xdata" / "x_codes.bin").read_bytes()
    assert again["molecules"] <= 40 and a == b[: len(a)] and "ZJUDGE data (rich codes)" in capsys.readouterr().out
    judge.cli(["data", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--neg", str(jd["tmp"] / "mine"), "--out", str(tmp / "xdata2"),
               "--limit", "20", "--rich"])
    assert json.loads((tmp / "xdata2" / "x_meta.json").read_text())["rich"] == 1


def test_the_model_sums_the_words_as_the_bench_will(x1):
    w, tmp = x1["w"], x1["tmp"]
    data = Data(w["cache"])
    xd = judge.XData(tmp / "xdata", data)
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    assert scorer.rich and scorer.n_values == xrich.N_VALUES and scorer.cfg.rich == 1 and scorer.note == {"copy": "fold", "step": 300, "rich": 1}
    cfg = scorer.cfg
    stream = judge.make_stream(xd, data, cfg, "all", 0)
    b = next(iter(stream))
    with torch.no_grad():
        s = judge.run_model(scorer.model, b).numpy()
        v = scorer.model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"]).numpy()
    assert v.shape[2] == xrich.N_VALUES and s.shape == (cfg.batch, cfg.group)
    codes = b["codes"].numpy()
    for i in range(0, cfg.batch, 5):
        assert np.allclose(judge.total(v[i], codes[i].astype(np.uint16)), s[i], atol=2e-4)
    # the values of a query, peak by peak, and a peak the tokens leave out is worth nothing
    rows = [data.query_rows(int(xd.mol[k]), cfg.max_spec) for k in range(6)]
    vals = scorer.values(data, [*rows, np.zeros(0, np.int64)])
    assert [len(x) for x in vals[:-1]] == [int((data.off[r + 1] - data.off[r]).sum()) for r in rows] and vals[-1].shape == (0, xrich.N_VALUES)
    assert all(x.shape[1] == xrich.N_VALUES for x in vals) and any(np.abs(x).sum() > 0 for x in vals)


def test_a_rich_judge_ranks_the_answer_of_molecules_it_never_saw(x1):
    jd, w, tmp, fold = x1["jd"], x1["w"], x1["tmp"], x1["fold"]
    data = Data(w["cache"])
    xd = judge.XData(tmp / "xdata", data)
    assert fold["cfg"]["rich"] == 1 and fold["steps"] == 300 and x1["all"]["steps"] == fold["best"]["step"] and fold["data"]["rich"] == 1
    assert set(data.mol_role[xd.mol[judge.usable(xd, data, "fold")]]) == {"train"}                 # the fold copy keeps its promise
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    panel = np.flatnonzero(np.isin(data.mol_role[xd.mol], ["gold", "silver", "bronze"]))
    dev = torch.device("cpu")
    got = judge.evaluate(scorer.model, xd, data, panel, scorer.cfg, dev, False)
    blank = judge.evaluate(judge.build_model(scorer.cfg), xd, data, panel, scorer.cfg, dev, False)   # says nothing: every candidate ties
    assert got["molecules"] == blank["molecules"] > 150 and got["first"] > blank["first"] + 0.3 and got["first"] > 0.8
    # the yardstick by intensity is the one of the judge of two bits, on the same molecules
    two = judge.XData(jd["tmp"] / "xdata", data)
    plain = judge.evaluate(judge.Scorer(jd["tmp"] / "x" / "judge_fold.pt").model, two, data, panel, CFG, dev, False)
    assert plain["molecules"] == got["molecules"] and plain["first_hand"] == pytest.approx(got["first_hand"]) and plain["mrr_hand"] == pytest.approx(got["mrr_hand"])
    assert got["first"] > plain["first"] - 0.05                       # more words do not cost the judge what it knew
    # the judge of two bits is what it was: its checkpoint says so and gives four values a peak
    old = judge.Scorer(jd["tmp"] / "x" / "judge_fold.pt")
    assert not old.rich and old.n_values == 4 and old.note == {"copy": "fold", "step": 300}
    # a copy cannot be trained on data of the other kind by mistake: the data decide
    res = judge.train(w["cache"], jd["tmp"] / "xdata", tmp / "plain", "fold", minutes=0, steps=5, workers=0, cfg=judge.Config(**{**fold["cfg"]}),
                      device="cpu", eval_minutes=1e9, select=10, log_every=100)
    assert res["cfg"]["rich"] == 0 and not judge.Scorer(tmp / "plain" / "judge_fold.pt").rich
