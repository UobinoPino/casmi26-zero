"""The judge X3: the formula of the piece that explains a peak (casmi26.zero.xform) and a judge whose body starts from
the encoder E (casmi26.zero.judge3), on X1's data.

What must hold: the piece xrich names for a peak is a piece of the candidate whose ion falls on the peak, and its
sixteen bits say what that piece is made of and what the cut took away; the bits sit next to X1's codes, laid as they
are, with the explanation the codes give; the body starts from E's weights, the fold copy from E's fold copy and the
all copy from its all copy; the model sums the words as a Scorer does; X3 trained on the training molecules ranks the
answer of molecules it never saw; X1's codes are what they were.
"""
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26 import fragtree
from casmi26.chem import PROTON
from casmi26.zero import frag, judge, judge3, xform, xrich
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN
from test_zero_x1 import MORPHINE, PEPTIDE, POS, RUTIN, NEG, build_x1

CFG3 = judge3.Config(batch=32, group=8, warmup=20, lr=2e-3, trunk_lr=0.5, max_tokens=96)
E = fragtree.EL_INDEX


def test_the_bits_say_what_the_piece_is_made_of():
    rng = np.random.default_rng(1)
    seen = {"o": 0, "n": 0, "loss_o": 0, "x": 0}
    for smiles in (ASPIRIN, RUTIN, MORPHINE, PEPTIDE, "OS(=O)(=O)Oc1ccc(Cl)cc1"):
        fr = frag.pieces(smiles)
        for adduct, proton in ((POS, PROTON), (NEG, -PROTON)):
            take = rng.choice(len(fr), min(len(fr), 40), replace=False)
            mz = np.concatenate([fr.mass[take] + proton, rng.uniform(40, 600, 20)])
            codes, rows = xrich.explain([fr, fragtree.EMPTY], mz, adduct)
            assert np.array_equal(codes, xrich.codes([fr, fragtree.EMPTY], mz, adduct)) and rows.dtype == np.int32
            assert np.array_equal(rows >= 0, codes > 0) and (rows[1] == -1).all()
            offsets = fragtree.ion_offsets(frag.polarity_of(adduct), None)
            fb = xform.form([fr, fragtree.EMPTY], rows)
            assert fb.dtype == np.uint16 and not fb[1].any()
            for p in np.flatnonzero(rows[0] >= 0):
                r = rows[0, p]
                assert np.abs(fr.mass[r] + frag.SHIFTS[:, None] * fragtree.H + offsets[None, :] - mz[p]).min() <= frag.TOL_DA + 1e-9   # its ion is on the peak
                c, whole = np.rint(fr.comp[r]).astype(int), np.rint(fr.whole).astype(int)
                got = xform.describe(fb[0, p])
                assert got["p_o"] == min(c[E["O"]], 7) and got["p_n"] == min(c[E["N"]], 3) and got["l_o"] == min(whole[E["O"]] - c[E["O"]], 7)
                assert got["p_x"] == ("S" if c[E["S"]] else "P" if c[E["P"]] else "other" if c[E["Cl"]] else None)
                dbe = c[E["C"]] - (c[E["H"]] + c[E["Cl"]]) / 2 + c[E["N"]] / 2 + 1
                assert got["p_dbe"] == int(np.clip(np.floor(dbe), 0, 7))
                seen["o"] += got["p_o"] > 0; seen["n"] += got["p_n"] > 0; seen["loss_o"] += got["l_o"] > 0; seen["x"] += got["p_x"] is not None
    assert min(seen.values()) > 3, seen
    # rutin's sugars: the aglycone leaves with ten oxygens fewer than the molecule, all in the loss
    fr = frag.pieces(RUTIN)
    whole = np.rint(fr.whole).astype(int)
    agly = [r for r in range(len(fr)) if np.rint(fr.comp[r])[E["O"]] == 7 and np.rint(fr.comp[r])[E["C"]] == 15]
    assert agly and xform.describe(xform.bits(fr.comp[agly[:1]], fr.whole)[0])["l_o"] == 7 and whole[E["O"]] == 16
    assert xform.bits(np.zeros((0, len(fragtree.ELEMENTS))), fr.whole).shape == (0,)
    # the sum of the words, by hand
    rich = rng.integers(0, 2**16, (5, 9)).astype(np.uint16)
    fbits = rng.integers(0, 2**16, (5, 9)).astype(np.uint16)
    values = rng.normal(size=(9, xform.N_VALUES3)).astype(np.float32)
    j = xform.join(rich, fbits)
    want = np.zeros(5)
    for c in range(5):
        for p in range(9):
            at = 0
            for _, first, nb, size in xform.GROUPS3:
                want[c] += values[p, at + ((int(j[c, p]) >> first) & ((1 << nb) - 1))]
                at += size
    assert xform.N_VALUES3 == xrich.N_VALUES + 38 and np.allclose(xform.total(values, j), want, atol=1e-4)
    assert (j & 0xFFFF == rich).all() and (j >> 16 == fbits).all()
    with pytest.raises(ValueError, match="not the same candidates"):
        xform.join(rich, fbits[:, :3])


_X3: dict = {}


def build_x3(tmp_path_factory) -> dict:
    if not _X3:
        x1 = build_x1(tmp_path_factory)
        w, jd = x1["w"], x1["jd"]
        tmp = tmp_path_factory.mktemp("x3")
        form = judge3.build_form(w["cache"], w["folds"], jd["tmp"] / "mine", x1["tmp"] / "xdata", tmp / "form", procs=2)
        enc = tmp / "enc"                                               # the encoder of the fragments' tests, both copies
        enc.mkdir()
        src = jd["ph"]["enc"]
        shutil.copy(src / "enc_fold.pt", enc / "enc_fold.pt")
        shutil.copy(src / "enc_fold.pt", enc / "enc_all.pt")
        fold = judge3.train(w["cache"], x1["tmp"] / "xdata", tmp / "form", tmp / "x3", "fold", minutes=0, steps=250, workers=0, cfg=CFG3, device="cpu",
                            eval_minutes=1e9, select=50, log_every=100, enc=enc)
        every = judge3.train(w["cache"], x1["tmp"] / "xdata", tmp / "form", tmp / "x3", "all", minutes=0, workers=0, cfg=CFG3, device="cpu",
                             log_every=100, enc=enc)
        _X3.update({"x1": x1, "w": w, "tmp": tmp, "form": form, "enc": enc, "fold": fold, "all": every})
    return _X3


@pytest.fixture(scope="module")
def x3(tmp_path_factory):
    return build_x3(tmp_path_factory)


def test_the_bits_sit_next_to_x1s_codes(x3, capsys):
    x1, w, tmp = x3["x1"], x3["w"], x3["tmp"]
    data = Data(w["cache"])
    rich = judge.XData(x1["tmp"] / "xdata", data)
    xd = judge3.XData3(x1["tmp"] / "xdata", data, tmp / "form")
    form = x3["form"]
    assert form["molecules"] == len(xd) == len(rich) and form["broken"] == 0 and form["other_codes"] == 0 and form["pairs"] == int((xd.n_cand * xd.n_peaks).sum())
    assert form["bytes"] == 2 * form["pairs"] and min(form["nonzero"].values()) >= 0 and form["nonzero"]["p_dbe"] > 0.05
    neg = judge.candidates(data, w["folds"], x3["x1"]["jd"]["tmp"] / "mine")
    for k in (0, 5, len(xd) // 2, len(xd) - 1):
        ra, rb = xd.block(k), rich.block(k)
        for a, b in zip(ra[:4], rb[:4]):
            assert np.array_equal(a, b)
        assert ra[4].dtype == np.int64 and np.array_equal(ra[4] & 0xFFFF, rb[4])
        i = int(xd.mol[k])
        smiles = [neg["truth"][i], *neg["neg_smiles"][neg["neg_off"][i] : neg["neg_off"][i + 1]]]
        frs = [f for f in (frag.pieces(s) for s in smiles) if len(f)]
        r, f = xform.spectrum_codes(frs, frag.spectra_of(data, ra[0]))
        assert np.array_equal(ra[4] >> 16, np.concatenate(f, 1)) and np.array_equal(rb[4], np.concatenate(r, 1))
    assert (xd.block(3)[4] >> 16).any()
    # without the formula: X1's codes alone, in the same integers
    bare = judge3.XData3(x1["tmp"] / "xdata", data, tmp / "form", no_form=True)
    assert np.array_equal(bare.block(3)[4], rich.block(3)[4].astype(np.int64))
    # one core and a limit: the same bits, and a folder of a rehearsal is refused unless asked for
    part = judge3.build_form(w["cache"], w["folds"], x3["x1"]["jd"]["tmp"] / "mine", x1["tmp"] / "xdata", tmp / "form_part", procs=1, limit=30)
    a, b = (tmp / "form_part" / "x_form.bin").read_bytes(), (tmp / "form" / "x_form.bin").read_bytes()
    assert part["limit"] == 30 and a == b[: len(a)] and "ZJUDGE3 form" in capsys.readouterr().out
    with pytest.raises(ValueError, match="rehearsal"):
        judge3.XData3(x1["tmp"] / "xdata", data, tmp / "form_part")
    p = judge3.XData3(x1["tmp"] / "xdata", data, tmp / "form_part", part=True)
    assert np.array_equal(p.block(4)[4], xd.block(4)[4]) and not (p.block(40)[4] >> 16).any()
    # bits written for other data are refused, and so is a folder that is not whole
    other = tmp / "form_other"
    shutil.copytree(tmp / "form", other)
    info = json.loads((other / "x_form.json").read_text())
    (other / "x_form.json").write_text(json.dumps({**info, "data": {**info["data"], "seed": 9}}))
    with pytest.raises(ValueError, match="other data"):
        judge3.XData3(x1["tmp"] / "xdata", data, other)
    (other / "x_form.json").unlink()
    with pytest.raises(FileNotFoundError, match="not whole"):
        judge3.XData3(x1["tmp"] / "xdata", data, other)
    with pytest.raises(ValueError, match="two bits"):
        judge3.build_form(w["cache"], w["folds"], x3["x1"]["jd"]["tmp"] / "mine", x3["x1"]["jd"]["tmp"] / "xdata", tmp / "form_two", limit=5)


def test_the_body_starts_from_the_encoder(x3):
    enc, fold, every = x3["enc"], x3["fold"], x3["all"]
    leaf, what = judge3.encoder_state(enc, "fold")
    assert fold["cfg"]["enc"] == leaf["cfg"] and "enc_fold.pt" in fold["cfg"]["init"] and "enc_all.pt" in every["cfg"]["init"]
    cfg = judge3.Config(**fold["cfg"])
    model = judge3.build_model(cfg)
    judge3.start_from(model, leaf)
    for name, p in model.body.state_dict().items():
        assert torch.equal(p, leaf["model"][name]), name
    assert not any(k.split(".")[0] in judge3.HEADS for k in model.body.state_dict())
    # an ensemble's checkpoint: the member asked for
    from casmi26.zero import ensemble

    other = {**leaf, "model": {k: v + 1 if v.is_floating_point() else v for k, v in leaf["model"].items()}}
    ens = x3["tmp"] / "ens"
    ens.mkdir(exist_ok=True)
    torch.save(ensemble.checkpoint([leaf, other], ["a", "b"]), ens / "enc_fold.pt")
    got, what = judge3.encoder_state(ens, "fold", 1)
    assert "member b" in what and torch.equal(got["model"]["cls"], other["model"]["cls"])
    with pytest.raises(ValueError, match="not a member 2"):
        judge3.encoder_state(ens, "fold", 2)
    with pytest.raises(FileNotFoundError, match="enc_all.pt"):
        judge3.encoder_state(ens, "all")
    # the all copy is trained as the fold copy was
    with pytest.raises(ValueError, match="the all copy is trained the same way"):
        judge3.train(x3["w"]["cache"], x3["x1"]["tmp"] / "xdata", x3["tmp"] / "form", x3["tmp"] / "x3", "all", steps=2, workers=0, cfg=CFG3, device="cpu")


def test_x3_sums_the_words_and_ranks_the_answer_of_molecules_it_never_saw(x3):
    w, tmp, fold, x1 = x3["w"], x3["tmp"], x3["fold"], x3["x1"]
    data = Data(w["cache"])
    xd = judge3.XData3(x1["tmp"] / "xdata", data, tmp / "form")
    assert fold["steps"] == 250 and x3["all"]["steps"] == fold["best"]["step"] and fold["form"]["molecules"] == len(xd)
    assert set(data.mol_role[xd.mol[judge.usable(xd, data, "fold")]]) == {"train"}
    scorer = judge3.Scorer(tmp / "x3" / "judge_fold.pt")
    assert scorer.n_values == xform.N_VALUES3 and scorer.note == {"copy": "fold", "step": fold["best"]["step"], "x3": 1}
    assert judge3.Scorer(tmp / "x3" / "judge_all.pt").note["copy"] == "all"
    cfg = scorer.cfg
    b = next(iter(judge.make_stream(xd, data, cfg, "all", 0)))
    with torch.no_grad():
        s = judge.run_model(scorer.model, b).numpy()
        v = scorer.model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"]).numpy()
    codes = b["codes"].numpy()
    for i in range(0, cfg.batch, 5):
        assert np.allclose(xform.total(v[i], codes[i]), s[i], atol=3e-4)
    # the values of a query as the bench asks it, and the score of its candidates from the codes and the bits
    k = 2
    rows, _, _, _, joined = xd.block(k)
    q = data.query_rows(int(xd.mol[k]), cfg.max_spec)
    vals = scorer.values(data, [q])[0]
    assert vals.shape == (int((data.off[q + 1] - data.off[q]).sum()), xform.N_VALUES3)
    panel = np.flatnonzero(np.isin(data.mol_role[xd.mol], ["gold", "silver", "bronze"]))
    dev = torch.device("cpu")
    got = judge3.evaluate(scorer.model, xd, data, panel, cfg, dev, False)
    blank = judge3.evaluate(judge3.build_model(cfg), xd, data, panel, cfg, dev, False)
    assert got["molecules"] == blank["molecules"] > 150 and got["first"] > blank["first"] + 0.3 and got["first"] > 0.75
    rich = judge.XData(x1["tmp"] / "xdata", data)
    plain = judge.evaluate(judge.Scorer(x1["tmp"] / "x" / "judge_fold.pt").model, rich, data, panel, judge.Config(**x1["fold"]["cfg"]), dev, False)
    assert plain["first_hand"] == pytest.approx(got["first_hand"]) and "ZJUDGE3 panel" in judge3.eval_line("panel", got)
    # from nothing, at X's size, and without the formula: the same code trains
    small = judge3.train(w["cache"], x1["tmp"] / "xdata", tmp / "form", tmp / "x3s", "fold", steps=30, workers=0,
                         cfg=judge3.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, batch=16, group=8, warmup=5), device="cpu", eval_minutes=1e9, select=20)
    assert small["cfg"]["enc"] is None and small["params"] < fold["params"] * 2
    bare = judge3.train(w["cache"], x1["tmp"] / "xdata", tmp / "form", tmp / "x3e", "fold", steps=20, workers=0, cfg=CFG3, device="cpu",
                        eval_minutes=1e9, select=20, enc=x3["enc"], no_form=True)
    assert bare["no_form"] and judge3.Scorer(tmp / "x3e" / "judge_fold.pt").note["no_form"] == 1
    lines = judge3.compare([("x1", x1["tmp"] / "x"), ("x3", tmp / "x3"), ("none", tmp / "nothing")])
    assert lines[0].startswith("ZJUDGE3 compare    x1") and "MRR" in lines[1] and "no judge_fold.json" in lines[2]
    # a checkpoint of another judge is refused
    with pytest.raises(ValueError, match="zero-judge-1"):
        judge3.Scorer(x1["tmp"] / "x" / "judge_fold.pt")
