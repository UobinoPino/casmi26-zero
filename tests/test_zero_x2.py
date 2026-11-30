"""The judge X2 on the world of the judge's tests: what a simulator predicts on every peak (casmi26.zero.sim.peak_table),
the byte it becomes (casmi26.zero.xrich.share_bytes), the pass that writes it for every candidate of the judge's data
(casmi26.zero.xshare) and a judge that reads it next to the rich codes (casmi26.zero.judge with --shares).

What must hold: the shares of a predicted spectrum give back the simulator's cosine; a byte says the share's step and
how much falls on no peak; the bytes on disk are the ones the simulator's two copies predict for the candidates the
data hold, laid as the codes; a pass that is cut goes on and ends with the same file; the judge's fold copy reads only
what the simulator's fold copy predicted; a judge without the bytes is what it was.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import frag, judge, sim, xrich, xshare
from casmi26.zero.encoder import Data
from test_zero_judge import CFG
from test_zero_s2 import S2
from test_zero_x1 import build_x1

CPU = torch.device("cpu")


_X2: dict = {}


def build_x2(tmp_path_factory) -> dict:
    """On the rich data of the judge X1: a small simulator of the options S2 (both copies), the bytes its two copies
    write for every candidate, and the two copies of a judge that reads them. Built once for the whole run: the
    tests of the bench and of the cross-fit stand on the same world."""
    if _X2:
        return _X2
    x1 = build_x1(tmp_path_factory)
    jd, w, tmp = x1["jd"], x1["w"], tmp_path_factory.mktemp("x2")
    kw = dict(structs=tmp / "structs", minutes=0, workers=0, device="cpu", log_every=100, cfg=S2)
    sim.train(w["cache"], w["folds"], tmp / "sim-s2", "fold", steps=60, eval_minutes=1e9, select=30, rank_select=0, **kw)
    sim.train(w["cache"], w["folds"], tmp / "sim-s2", "all", **kw)
    args = (w["cache"], w["folds"], jd["tmp"] / "mine", x1["tmp"] / "xdata", tmp / "sim-s2")
    info = xshare.run(*args, tmp / "shares", workers=2, device="cpu")
    fold = judge.train(w["cache"], x1["tmp"] / "xdata", tmp / "x", "fold", minutes=0, steps=300, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9,
                       select=50, log_every=100, shares=tmp / "shares")
    every = judge.train(w["cache"], x1["tmp"] / "xdata", tmp / "x", "all", minutes=0, workers=0, cfg=CFG, device="cpu", log_every=100,
                        shares=tmp / "shares")
    _X2.update({"x1": x1, "jd": jd, "w": w, "tmp": tmp, "args": args, "xdata": x1["tmp"] / "xdata", "mine": jd["tmp"] / "mine", "info": info,
                "fold": fold, "all": every, "kw": kw})
    return _X2


@pytest.fixture(scope="module")
def x2(tmp_path_factory):
    return build_x2(tmp_path_factory)


def models_of(folder) -> list:
    return [sim.Scorer(folder / f"sim_{c}.pt", "cpu") for c in xshare.COPIES]


def kept_candidates(cand: dict, i: int) -> tuple:
    """The structures of molecule i the judge's data keep, and their kinds: its own, then its negatives that can be cut."""
    a, b = cand["neg_off"][i], cand["neg_off"][i + 1]
    smiles = [cand["truth"][i], *cand["neg_smiles"][a:b]]
    keep = np.array([len(frag.pieces(x)) > 0 for x in smiles], bool)
    return [x for x, k in zip(smiles, keep) if k], np.r_[0, cand["neg_kind"][a:b]].astype(np.uint8)[keep]


# ---- a byte ---------------------------------------------------------------------------------------------------
def test_a_byte_says_the_step_of_the_share_and_of_what_is_lost():
    e = xrich.SHARE_EDGES
    assert len(e) == 15 and len(xrich.LOST_EDGES) == 6 and (np.diff(e) > 0).all() and (np.diff(xrich.LOST_EDGES) > 0).all()
    assert xrich.S_VALUES == 24 and xrich.n_values() == xrich.N_VALUES == 50 and xrich.n_values(True) == 74
    assert xrich.groups() == xrich.GROUPS and [g[0] for g in xrich.groups(True)[-2:]] == ["share", "lost"]
    share = np.array([[0.0, 5e-5, e[0], 2e-4, 0.0099, 0.01, 0.0101, 0.3, 0.95, 1.0]])
    lost = np.array([[0.0, 0.1, 0.11, np.nan]])
    by = xrich.share_bytes(share, lost, [3, 3, 3, 1])
    assert by.dtype == np.uint8 and by.shape == (1, 10)
    # a step holds its upper edge: nothing and what is under 1e-4 are step 0, the highest step is above 0.9
    assert (by & 15).tolist() == [[0, 0, 0, 1, 1, 1, 2, 9, 15, 15]]
    # what is lost is said on every peak of its spectrum; 0: the simulator says nothing of that spectrum
    assert (by >> 4).tolist() == [[1, 1, 1, 1, 1, 1, 2, 2, 2, 0]]
    assert (xrich.share_bytes(np.zeros((2, 4)), np.array([[0.86, 1.0], [0.7, 0.71]]), [1, 3]) >> 4).tolist() == [[7, 7, 7, 7], [5, 6, 6, 6]]
    assert xrich.share_bytes(np.zeros((3, 0)), np.zeros((3, 0)), []).shape == (3, 0)
    assert int(xrich.share_bytes(np.ones((1, 1)), np.ones((1, 1)), [1]).max()) < 128                # seven bits: the eighth stays free
    # joined above the sixteen bits of a rich code, and read back
    rich = np.array([[0xFFFF, 0, 0x1234] + [7] * 7], np.uint16)
    code = xrich.join(rich, by)
    assert code.dtype == np.int64 and np.array_equal(code & 0xFFFF, rich) and np.array_equal(code >> 16, by)
    said = xrich.describe(int(code[0, 7]))
    assert said["share"] == 9 and said["lost"] == 2 and "share" not in xrich.describe(int(rich[0, 2]))
    with pytest.raises(ValueError, match="not the same candidates and peaks"):
        xrich.join(rich, by[:, :9])


def test_the_sum_of_the_words_with_a_simulators():
    rng = np.random.default_rng(5)
    code = xrich.join(rng.integers(0, 2**16, (6, 19)).astype(np.uint16), rng.integers(0, 128, (6, 19)).astype(np.uint8))
    values = rng.normal(size=(19, xrich.n_values(True))).astype(np.float32)
    want = np.zeros(6)
    for c in range(6):
        for p in range(19):
            at = 0
            for _, first, bits, size in xrich.groups(True):
                want[c] += values[p, at + ((int(code[c, p]) >> first) & ((1 << bits) - 1))]
                at += size
    assert np.allclose(xrich.total(values, code), want, atol=1e-4) and np.allclose(judge.total(values, code), want, atol=1e-4)
    assert np.allclose(judge.Scorer.score(code, values), want, atol=1e-4)
    # the first fifty values are the rich judge's: with the simulator's words worth nothing, it is the judge X1
    flat = values.copy()
    flat[:, xrich.N_VALUES :] = 0
    assert np.allclose(xrich.total(flat, code), xrich.total(values[:, : xrich.N_VALUES], (code & 0xFFFF).astype(np.uint16)), atol=1e-4)
    assert max(int(w.max()) for w in xrich.words(code, True)) < xrich.n_values(True) and len(xrich.words(code, True)) == len(xrich.GROUPS) + 2
    with pytest.raises(ValueError, match="values a peak"):
        xrich.total(values[:, :60], code)


# ---- what a model puts on every peak ----------------------------------------------------------------------------
def test_the_shares_of_a_predicted_spectrum_give_back_its_cosine(x2):
    w, tmp = x2["w"], x2["tmp"]
    data = Data(w["cache"])
    sc = models_of(tmp / "sim-s2")
    cfg, models = sc[0].cfg, [s.model for s in sc]
    truth = sim.truths(w["folds"])
    names = data.mols["mol"].to_numpy(dtype=object)
    worst, on_peak = 0.0, 0
    for m in (3, 11, 40, 77, 123):
        rows = data.query_rows(m, 8)
        spectra = frag.spectra_of(data, rows)
        spectra.append((spectra[0][0], spectra[0][1], spectra[0][2], 20.0))        # a precursor under every peak: nothing to ask about
        energy, inst = np.r_[data.row_energy[rows], -1.0], np.r_[data.row_inst[rows], 0]
        structs = [sim.struct_of(truth[names[k]], cfg) for k in (m, m + 1, m + 2, m + 5)] + [None]
        share, lost, cos = sim.peak_table(models, structs, spectra, energy, inst, CPU)
        ref, _ = sim.cos_table(models, structs, spectra, energy, inst, CPU)
        off = np.r_[0, np.cumsum([len(s[0]) for s in spectra])]
        assert share.shape == (2, 5, off[-1]) and lost.shape == cos.shape == (2, 5, len(spectra))
        assert np.allclose(cos[:, :, :-1], ref, equal_nan=True, atol=1e-6) and np.isnan(cos[:, :, -1]).all() and np.isnan(lost[:, :, -1]).all()
        assert (share[:, 4] == 0).all() and np.isnan(lost[:, 4]).all() and (share[:, :, off[-2] :] == 0).all()   # no structure, no spectrum asked
        assert (share >= 0).all() and np.nanmin(lost) >= 0 and np.nanmax(lost) <= 1
        for k, (mz, it, _, prec) in enumerate(spectra[:-1]):
            place = sim.peak_places(mz, it, prec)
            pmz, sq = sim.peaks_of(mz, it, prec)
            assert np.array_equal(np.asarray(mz)[place], pmz)                     # where the peaks the simulator is asked about stand
            again = (share[:, :4, off[k] + place] * (sq / np.linalg.norm(sq))).sum(-1)
            worst = max(worst, float(np.abs(again - cos[:, :4, k]).max()))        # the cosine is the sum of the shares times the measured spectrum
            assert np.allclose((share[:, :4, off[k] : off[k + 1]] ** 2).sum(-1) + lost[:, :4, k], 1.0, atol=1e-4)
            rest = np.setdiff1d(np.arange(off[k + 1] - off[k]), place)
            assert (share[:, :, off[k] + rest] == 0).all()
        on_peak += int((share[0, 0] > 0).sum())
        # the plan a loader's worker makes, run apart, is the same table
        plan = sim.peak_plan(structs, spectra, energy, inst, cfg)
        apart = sim.peak_run(models, plan, CPU)
        assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(apart, (share, lost, cos)))
        one = sim.peak_table(models[:1], structs, spectra, energy, inst, CPU, batch=2)   # smaller batches, one model
        assert np.allclose(one[0][0], share[0], atol=1e-5) and np.allclose(one[2][0], cos[0], equal_nan=True, atol=1e-5)
    assert worst < 1e-5 and on_peak > 20
    empty = sim.peak_table(models, [None, None], spectra, energy, inst, CPU)
    assert not empty[0].any() and np.isnan(empty[1]).all()
    with pytest.raises(ValueError, match="cut and match alike"):
        sim.peak_table([models[0], sim.build_model(sim.Config())], structs, spectra, energy, inst, CPU)


# ---- the pass over the judge's data -----------------------------------------------------------------------------
def test_the_bytes_written_are_what_the_simulators_two_copies_predict(x2):
    w, tmp, info = x2["w"], x2["tmp"], x2["info"]
    data = Data(w["cache"])
    xd = judge.XData(x2["xdata"], data)
    sc = models_of(tmp / "sim-s2")
    cand = judge.candidates(data, w["folds"], x2["mine"])
    off = sim._offsets(xd.n_cand * xd.n_peaks)
    files = {c: np.fromfile(tmp / "shares" / f"x_share_{c}.bin", np.uint8) for c in xshare.COPIES}
    assert all(len(f) == off[-1] == info["bytes"] for f in files.values()) and info["bytes"] * 2 == xd.info["bytes"]   # one byte next to two
    with_shares = {c: judge.XData(x2["xdata"], data, tmp / "shares", c) for c in xshare.COPIES}
    differ, seen, apart = 0, 0, 0
    for k in range(0, len(xd), 9):
        i = int(xd.mol[k])
        smiles, kinds = kept_candidates(cand, i)
        rows, row_peaks, kind, _, rich = xd.block(k)
        assert np.array_equal(kinds, kind) and kind[0] == 0 and len(smiles) == xd.n_cand[k]      # the candidates of the data, in their order
        share, lost, _ = sim.peak_table([s.model for s in sc], [sim.struct_of(x, sc[0].cfg) for x in smiles], frag.spectra_of(data, rows),
                                        data.row_energy[rows], data.row_inst[rows], CPU)
        for m, c in enumerate(xshare.COPIES):
            want = xrich.share_bytes(share[m], lost[m], row_peaks)
            got = files[c][off[k] : off[k + 1]].reshape(want.shape)
            differ += int((got != want).sum())                           # a worker's single thread may round a share over an edge
            seen += want.size
            joined = with_shares[c].block(k)[4]
            assert joined.dtype == np.int64 and np.array_equal(joined, xrich.join(rich, got)) and np.array_equal(joined & 0xFFFF, rich)
        apart += int((files["fold"][off[k] : off[k + 1]] != files["all"][off[k] : off[k + 1]]).sum())
    assert seen > 20000 and differ <= 0.001 * seen and apart > 0          # the two copies are two simulators
    # what the folder says of itself
    assert info["schema"] == xshare.SCHEMA and info["molecules"] == info["done"] == len(xd) and info["candidates"] == int(xd.n_cand.sum())
    assert info["broken"] == 0 and info["limit"] == 0 and info["data"] == {k: xd.info[k] for k in judge.SHARE_KEYS}
    s = info["sim"]
    assert s["name"] == "s2" and s["cut"] == sim.cut_of(S2) and s["fold"]["copy"] == "fold" and s["all"]["copy"] == "all" and s["fold"]["step"] == 60
    assert json.loads((tmp / "shares" / "x_share.json").read_text())["signature"] == info["signature"]
    assert not (tmp / "shares" / "x_share_part.json").exists() and not (tmp / "shares" / "x_share_done.npy").exists()
    # the leak, said: by what the simulator's fold copy knows of the molecule
    role, trained = data.mol_role[xd.mol], data.mol_trainable[xd.mol]
    a = info["answer"]["fold"]
    assert a["trained"]["molecules"] == int(trained.sum()) > 100 and a["margin"]["molecules"] == int(((role == "margin") & ~trained).sum()) > 0
    assert a["panel"]["molecules"] > 100 and sum(g["molecules"] for g in a.values()) <= len(xd)
    assert all(0 < g["cos"] < 1 and 0 <= g["first"] <= 1 for g in a.values()) and 0 < info["share"]["others"] < 1 and 0 < info["share"]["answer"] < 1
    stat = np.load(tmp / "shares" / "x_share_stat.npy")
    assert stat.shape == (len(xd), 2, xshare.STATS) and np.isfinite(stat[:, :, 0]).mean() > 0.95
    text = "\n".join(xshare.lines(info))
    assert text.count("ZXSHARE") == 6 and "the simulator s2 (fold copy at step 60" in text and "trained on | margin | panel" in text
    assert "timing" not in text and "warning" not in text


def test_a_pass_that_is_cut_goes_on_and_a_whole_one_is_kept(x2, monkeypatch, capsys):
    tmp = x2["tmp"]
    whole = {c: (tmp / "shares" / f"x_share_{c}.bin").read_bytes() for c in xshare.COPIES}
    out = tmp / "again"
    real, calls = xshare.finish, []

    def cut(models, p, dev, amp=False):
        if len(calls) == 25:
            raise KeyboardInterrupt
        calls.append(1)
        return real(models, p, dev, amp)

    # the loader's workers cut and the main process predicts, as on a GPU; the job is cut at the 26th molecule
    monkeypatch.setattr(xshare, "finish", cut)
    with pytest.raises(KeyboardInterrupt):
        xshare.run(*x2["args"], out, workers=2, device="cpu", in_main=True, every=0.0)
    assert not (out / "x_share.json").exists() and int(np.load(out / "x_share_done.npy").sum()) == 25
    assert json.loads((out / "x_share_part.json").read_text())["signature"] == x2["info"]["signature"]
    with pytest.raises(FileNotFoundError, match="not whole"):                    # a judge does not train on half a folder
        judge.XData(x2["xdata"], Data(x2["w"]["cache"]), out, "fold")
    monkeypatch.setattr(xshare, "finish", real)
    calls.clear()
    capsys.readouterr()
    info = xshare.run(*x2["args"], out, workers=0, device="cpu", in_main=True)
    said = capsys.readouterr().out
    assert "25 written by an earlier run" in said and f"{info['molecules'] - 25:,} to do" in said and info["done"] == info["molecules"]
    for c in xshare.COPIES:                                                       # the same file as the pass in one go
        got = (out / f"x_share_{c}.bin").read_bytes()
        assert len(got) == len(whole[c]) and sum(a != b for a, b in zip(got, whole[c])) <= 0.001 * len(got)
    assert info["answer"]["fold"]["trained"]["molecules"] == x2["info"]["answer"]["fold"]["trained"]["molecules"]
    # a whole folder of the same data and simulator is kept; another simulator's is written again
    before = (out / "x_share.json").stat().st_mtime_ns
    kept = xshare.run(*x2["args"], out, workers=0, device="cpu")
    said = capsys.readouterr().out
    assert kept["signature"] == info["signature"] and "kept" in said and said.count("ZXSHARE") == 6
    assert (out / "x_share.json").stat().st_mtime_ns == before
    # the first molecules only: a timing, which no judge trains on
    xshare.cli(["--cache", str(x2["args"][0]), "--folds", str(x2["args"][1]), "--neg", str(x2["args"][2]), "--data", str(x2["args"][3]),
                "--sim", str(x2["args"][4]), "--out", str(tmp / "few"), "--workers", "0", "--device", "cpu", "--limit", "12"])
    said = capsys.readouterr().out
    few = json.loads((tmp / "few" / "x_share.json").read_text())
    assert few["limit"] == few["done"] == 12 and "ZXSHARE timing:" in said and "the whole pass" in said and "the first 12 molecules only" in said
    with pytest.raises(ValueError, match="first 12 molecules only"):
        judge.XData(x2["xdata"], Data(x2["w"]["cache"]), tmp / "few", "fold")


def test_what_the_pass_refuses(x2, tmp_path):
    jd, tmp = x2["jd"], x2["tmp"]
    cache, folds, mine_dir, xdata, simdir = x2["args"]
    with pytest.raises(ValueError, match="rich codes"):                           # the data of the judge of two bits
        xshare.run(cache, folds, mine_dir, jd["tmp"] / "xdata", simdir, tmp_path / "a", device="cpu")
    one = tmp_path / "sim-one"
    one.mkdir()
    shutil.copy(simdir / "sim_fold.pt", one / "sim_fold.pt")
    with pytest.raises(FileNotFoundError, match="sim_all.pt"):
        xshare.run(cache, folds, mine_dir, xdata, one, tmp_path / "b", device="cpu")
    shutil.copy(simdir / "sim_fold.pt", one / "sim_all.pt")                       # the fold copy under the name of the all copy
    with pytest.raises(ValueError, match="must not read what it predicts"):
        xshare.run(cache, folds, mine_dir, xdata, one, tmp_path / "c", device="cpu")
    # other negatives than the data were built on: fewer of them, said before anything is cut
    neg = pd.read_parquet(mine_dir / "neg.parquet")
    less = tmp_path / "mine"
    less.mkdir()
    neg[neg["kind"] != 4].to_parquet(less / "neg.parquet", index=False)
    with pytest.raises(ValueError, match="other negatives than the data were built on"):
        xshare.run(cache, folds, less, xdata, simdir, tmp_path / "d", device="cpu")
    # the same number of other kinds: every molecule breaks, and the pass stops instead of writing nothing for hours
    neg.assign(kind=np.where(neg["kind"] == 4, 1, 4).astype(neg["kind"].dtype)).to_parquet(less / "neg.parquet", index=False)
    with pytest.raises(RuntimeError, match="molecules broke"):
        xshare.run(cache, folds, less, xdata, simdir, tmp_path / "e", workers=0, device="cpu")
    assert not (tmp_path / "e" / "x_share.json").exists()


# ---- a judge that reads the bytes ---------------------------------------------------------------------------------
def test_the_model_sums_the_simulators_words_as_the_bench_will(x2):
    w, tmp = x2["w"], x2["tmp"]
    data = Data(w["cache"])
    xd = judge.XData(x2["xdata"], data, tmp / "shares", "fold")
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    assert scorer.rich and scorer.cfg.shares == 1 and scorer.n_values == xrich.n_values(True) == 74
    sh = scorer.shares                                                            # the simulator it needs at its side
    assert (sh["name"], sh["copy"], sh["step"]) == ("s2", "fold", 60) and sh["cut"] == sim.cut_of(S2) and "20 ppm" in sh["options"]
    assert scorer.note == {"copy": "fold", "step": 300, "rich": 1, "shares": "s2", "shares_step": 60}
    every = judge.Scorer(tmp / "x" / "judge_all.pt")
    assert every.shares["copy"] == "all" and every.shares["name"] == "s2" and every.n_values == 74
    cfg = scorer.cfg
    b = next(iter(judge.make_stream(xd, data, cfg, "all", 0)))
    with torch.no_grad():
        s = judge.run_model(scorer.model, b).numpy()
        v = scorer.model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"]).numpy()
    codes = b["codes"].numpy()
    assert v.shape[2] == 74 and s.shape == (cfg.batch, cfg.group) and int((codes >> 16).max()) > 0
    moved = 0
    for i in range(0, cfg.batch, 5):
        assert np.allclose(judge.total(v[i], codes[i]), s[i], atol=2e-4)
        moved += int((np.abs(judge.total(v[i], codes[i]) - judge.total(v[i], codes[i] & 0xFFFF)) > 1e-4).sum())
    assert moved > 0                                                              # the simulator's words are worth something to it
    rows = [data.query_rows(int(xd.mol[k]), cfg.max_spec) for k in range(4)]
    vals = scorer.values(data, [*rows, np.zeros(0, np.int64)])
    assert all(x.shape[1] == 74 for x in vals) and vals[-1].shape == (0, 74)


def test_a_judge_of_the_bytes_ranks_the_answer_of_molecules_it_never_saw(x2):
    x1, w, tmp, fold = x2["x1"], x2["w"], x2["tmp"], x2["fold"]
    data = Data(w["cache"])
    xd = judge.XData(x2["xdata"], data, tmp / "shares", "fold")
    assert fold["cfg"]["rich"] == 1 and fold["cfg"]["shares"] == 1 and fold["shares"]["copy"] == "fold" and x2["all"]["shares"]["copy"] == "all"
    assert x2["all"]["steps"] == fold["best"]["step"] and set(data.mol_role[xd.mol[judge.usable(xd, data, "fold")]]) == {"train"}
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    panel = np.flatnonzero(np.isin(data.mol_role[xd.mol], ["gold", "silver", "bronze"]))
    got = judge.evaluate(scorer.model, xd, data, panel, scorer.cfg, CPU, False)
    blank = judge.evaluate(judge.build_model(scorer.cfg), xd, data, panel, scorer.cfg, CPU, False)
    assert got["molecules"] == blank["molecules"] > 150 and got["first"] > blank["first"] + 0.3
    # the judge X1 on the same molecules: the yardstick by hand is the same, and the bytes do not cost what the codes knew
    plain = judge.evaluate(judge.Scorer(x1["tmp"] / "x" / "judge_fold.pt").model, judge.XData(x2["xdata"], data), data, panel, CFG, CPU, False)
    assert plain["molecules"] == got["molecules"] and plain["first_hand"] == pytest.approx(got["first_hand"]) and got["first"] > plain["first"] - 0.05
    # the judge X1 is what it was: its checkpoint asks for no simulator
    old = judge.Scorer(x1["tmp"] / "x" / "judge_fold.pt")
    assert old.rich and old.shares is None and old.n_values == 50 and old.note == {"copy": "fold", "step": 300, "rich": 1}


def test_what_the_training_refuses_and_the_command_line(x2, tmp_path, capsys):
    jd, w, tmp = x2["jd"], x2["w"], x2["tmp"]
    data = Data(w["cache"])
    kw = dict(minutes=0, steps=3, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9, select=10, log_every=100)
    with pytest.raises(ValueError, match="go next to rich codes"):                # the data of the judge of two bits
        judge.train(w["cache"], jd["tmp"] / "xdata", tmp_path / "a", "fold", shares=tmp / "shares", **kw)
    with pytest.raises(FileNotFoundError, match="no x_share.json"):
        judge.train(w["cache"], x2["xdata"], tmp_path / "a", "fold", shares=tmp_path / "nothing", **kw)
    # bytes written for other data: said by what the two hold
    other = tmp_path / "other"
    shutil.copytree(tmp / "shares", other)
    said = json.loads((other / "x_share.json").read_text())
    said["data"]["candidates"] += 1
    (other / "x_share.json").write_text(json.dumps(said))
    with pytest.raises(ValueError, match="written for other data"):
        judge.XData(x2["xdata"], data, other, "fold")
    # the fold copy must read what the simulator's fold copy predicted
    said["data"]["candidates"] -= 1
    said["sim"]["fold"]["copy"] = "all"
    (other / "x_share.json").write_text(json.dumps(said))
    with pytest.raises(ValueError, match="the fold copy would read what the simulator's all copy predicted"):
        judge.XData(x2["xdata"], data, other, "fold")
    (other / "x_share_all.bin").write_bytes(b"\0" * 10)
    with pytest.raises(ValueError, match="holds 10 bytes"):
        judge.XData(x2["xdata"], data, other, "all")
    # the two copies of a judge read the same things: an all copy with the bytes next to a fold copy without is refused
    judge.train(w["cache"], x2["xdata"], tmp_path / "b", "fold", **kw)
    with pytest.raises(ValueError, match="the same data and --shares for both"):
        judge.train(w["cache"], x2["xdata"], tmp_path / "b", "all", shares=tmp / "shares", **{**kw, "steps": 0})
    # a checkpoint that reads the bytes and does not say whose
    state = torch.load(tmp / "x" / "judge_fold.pt", map_location="cpu", weights_only=False)
    state.pop("shares")
    torch.save(state, tmp_path / "nameless.pt")
    with pytest.raises(ValueError, match="does not say which simulator's"):
        judge.Scorer(tmp_path / "nameless.pt")
    capsys.readouterr()
    judge.cli(["train", "--cache", str(w["cache"]), "--data", str(x2["xdata"]), "--out", str(tmp_path / "c"), "--copy", "fold", "--minutes", "0",
               "--steps", "3", "--workers", "0", "--device", "cpu", "--shares", str(tmp / "shares"), "--d", "48", "--layers", "2", "--heads", "4",
               "--ff", "96", "--batch", "32", "--group", "8"])
    out = capsys.readouterr().out
    assert "rich codes: 74 values a peak; with what the simulator s2 predicts on every peak (fold copy, step 60)" in out
    assert judge.Scorer(tmp_path / "c" / "judge_fold.pt").shares["name"] == "s2"
