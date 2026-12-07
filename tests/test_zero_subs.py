"""The targets of the substructure head: every peak of a training spectrum labelled with the piece that explains it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from casmi26 import fragtree
from casmi26.zero import frag, subs
from casmi26.zero.encdata import ADDUCTS
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN, frag_world

POS = ADDUCTS.index("[M+H]+")
PROTON = 1.00727645199


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("subs")
    w = frag_world(tmp, n=120, extra=40, bronze=20)
    w["out"] = tmp / "subs"
    w["info"] = subs.run(w["cache"], w["folds"], w["out"], procs=2)
    return w


def test_a_peak_gets_the_piece_that_explains_it():
    fr = frag.pieces(ASPIRIN)
    rng = np.random.default_rng(0)
    shift = rng.integers(-2, 4, len(fr))
    mz = np.concatenate([fr.mass + PROTON + shift * fragtree.H, [77.7777, 123.4567]])   # every piece, then two that fit none
    codes, picks, used = subs.label(fr, [(mz, np.ones(len(mz)), POS, float(fr.mass.max() + PROTON + 10))])
    code, pick = codes[0], picks[0]
    assert len(code) == len(pick) == len(mz)
    assert (code[: len(fr)] > 0).all() and (pick[: len(fr)] > 0).all()                 # a piece explains each of its own ions
    assert (code[len(fr) :] == 0).all() and (pick[len(fr) :] == 0).all()               # and nothing explains the other two
    seen = set(int(x) for x in np.unique(code[: len(fr)]))
    assert seen <= {1, 2, 3} and 1 in seen                                             # the whole molecule is one of the pieces
    table = subs.table_of(fr, used)
    assert len(table) == len(used) == len(set(pick[pick > 0]))
    assert table.dtype == np.int8 and table.shape[1] == len(fragtree.ELEMENTS)
    # the composition a peak points at weighs what the peak weighs, with the hydrogens the reading allows
    mass = table @ fragtree.EL_MASS
    offs = fragtree.ion_offsets(1, "[M+H]+")
    for j in np.flatnonzero(pick > 0):
        want = mass[pick[j] - 1] + frag.SHIFTS[:, None] * fragtree.H + offs[None, :]
        assert np.abs(want - mz[j]).min() <= frag.TOL_DA + 1e-9, j
    assert np.allclose(subs.table_of(fr, {}), np.zeros((0, len(fragtree.ELEMENTS))))   # a molecule with nothing explained


def test_a_molecule_the_fragmenter_cannot_cut_gives_empty_labels():
    fr = frag.pieces("not a structure")
    assert len(fr) == 0
    codes, picks, used = subs.label(fr, [(np.array([100.0, 200.0]), np.ones(2), POS, 300.0)])
    assert used == {} and (codes[0] == 0).all() and (picks[0] == 0).all() and len(codes[0]) == 2
    codes, picks, used = subs.label(frag.pieces(ASPIRIN), [(np.zeros(0), np.zeros(0), POS, 181.0)])
    assert used == {} and len(codes[0]) == 0 and len(picks[0]) == 0                    # a spectrum with no peak


def test_every_peak_of_the_cache_has_a_label(world):
    data = Data(world["cache"])
    code, pick, table = subs.read(world["out"], data)
    peaks = int(data.off[-1])
    assert len(code) == len(pick) == peaks and code.dtype == np.uint8 and pick.dtype == np.int32
    assert table.dtype == np.int8 and table.shape == (len(table), len(fragtree.ELEMENTS))
    assert np.array_equal(table[0], np.zeros(len(fragtree.ELEMENTS), np.int8))         # the row a peak with no piece points at
    assert (np.asarray(pick) < len(table)).all() and (np.asarray(pick) >= 0).all()
    assert ((np.asarray(code) > 0) == (np.asarray(pick) > 0)).all()                    # explained and pointing go together
    info = world["info"]
    assert info["peaks"] == peaks and info["rows"] == len(data.off) - 1
    assert info["explained_by_count"] > 0.5 and info["explained_by_intensity"] > 0.5   # these spectra are made of the pieces
    assert sum(info["by_count"].values()) == pytest.approx(1.0, abs=5e-4)              # every peak is one of the four
    assert info["by_intensity"]["one cleavage"] > info["by_count"]["one cleavage"]      # a strong peak is the easier to explain
    assert info["unreadable"] == 0 and info["pieces"] > info["labelled"]                # more than one piece per molecule
    assert any(line.startswith("ZSUBS") for line in subs.lines(info))
    assert json.loads((world["out"] / "subs.json").read_text())["elements"] == list(fragtree.ELEMENTS)


def test_the_label_is_the_reading_the_ranker_uses(world):
    """A peak is explained here exactly when casmi26.zero.frag says the true molecule explains it, and the piece it
    points at weighs what the peak weighs."""
    data = Data(world["cache"])
    code, pick, table = subs.read(world["out"], data)
    smiles = dict(zip(world["folds_table"]["mol"], world["folds_table"]["canon"])) if "folds_table" in world else None
    import pandas as pd

    if smiles is None:
        t = pd.read_parquet(world["folds"] / "molecules.parquet", columns=["mol", "canon"]).drop_duplicates("mol")
        smiles = dict(zip(t["mol"], t["canon"]))
    names = data.mols["mol"].to_numpy(dtype=object)
    mass = np.asarray(table, np.float64) @ fragtree.EL_MASS
    checked = 0
    for m in range(len(names)):
        rows = data.rows_of(m)
        if not len(rows):
            continue
        fr = frag.pieces(smiles.get(names[m]))
        for r in rows[:2]:
            a, b = int(data.off[r]), int(data.off[r + 1])
            mz = np.asarray(data.mz[a:b], np.float64)
            want = frag.codes([fr], mz, int(data.row_adduct[r]))[0]
            assert np.array_equal(np.asarray(code[a:b]), want), (m, r)
            p = np.asarray(pick[a:b])
            sign = frag.polarity_of(int(data.row_adduct[r]))
            offs = fragtree.ion_offsets(sign, ADDUCTS[int(data.row_adduct[r])])
            for j in np.flatnonzero(p > 0):
                ions = mass[p[j]] + frag.SHIFTS[:, None] * fragtree.H + offs[None, :]
                assert np.abs(ions - mz[j]).min() <= frag.TOL_DA + 1e-6, (m, r, j)
            checked += 1
        if checked > 60:
            break
    assert checked > 40


def test_a_folder_written_for_another_cache_is_refused(world, tmp_path):
    data = Data(world["cache"])
    subs.read(world["out"], data)                                                      # this one is right
    info = json.loads((world["out"] / "subs.json").read_text())
    bad = tmp_path / "bad"
    bad.mkdir()
    for name in ("sub_code.npy", "sub_frag.npy", "sub_comp.npy"):
        (bad / name).write_bytes((world["out"] / name).read_bytes())
    (bad / "subs.json").write_text(json.dumps({**info, "signature": {**info["signature"], "peaks": info["peaks"] + 1}}))
    with pytest.raises(ValueError, match="another cache"):
        subs.read(bad, data)
    (bad / "subs.json").write_text(json.dumps({**info, "elements": ["C", "H"]}))
    with pytest.raises(ValueError, match="elements"):
        subs.read(bad, data)
    (bad / "subs.json").unlink()
    with pytest.raises(FileNotFoundError, match="no substructure targets"):
        subs.read(bad, data)


def test_one_process_and_two_give_the_same_labels(world, tmp_path):
    one = tmp_path / "one"
    subs.run(world["cache"], world["folds"], one, procs=1, limit=40)
    data = Data(world["cache"])
    c1, p1, t1 = subs.read(one, data)
    c2, p2, t2 = subs.read(world["out"], data)
    seen = np.asarray(p1) > 0
    assert seen.any() and np.array_equal(np.asarray(c1)[seen], np.asarray(c2)[seen])
    m1 = (np.asarray(t1, np.float64) @ fragtree.EL_MASS)[np.asarray(p1)[seen]]
    m2 = (np.asarray(t2, np.float64) @ fragtree.EL_MASS)[np.asarray(p2)[seen]]
    assert np.allclose(m1, m2)                                                         # the same piece, whatever its row


# ---- the head that reads them ---------------------------------------------------------------------
HEAD = dict(d=32, layers=2, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3,
            k_known=12, k_bank=0, batch=8, warmup=5)


def test_a_training_query_carries_the_label_of_every_peak_it_kept(world):
    """The labels go through the same cuts as the peaks: the augmentation drops peaks and keeps the strongest, and a
    token's label must still be the label of the peak the token is."""
    from casmi26.zero import encoder as zenc

    data = zenc.Data(world["cache"])
    data.read_subs(world["out"])
    code, _, table = subs.read(world["out"], data)
    cfg = zenc.Config(**HEAD)
    rng = np.random.default_rng(3)
    seen, explained = 0, 0
    for r in range(0, len(data.off) - 1, 7):
        a, b = int(data.off[r]), int(data.off[r + 1])
        if b - a < 6:
            continue
        s = data.tokens(np.array([r]), cfg, rng)
        assert len(s["scode"]) == len(s["mz"]) and s["scomp"].shape == (len(s["mz"]), len(fragtree.ELEMENTS))
        peaks = np.asarray(data.mz[a:b], np.float64)
        for j, mz in enumerate(s["mz"]):
            k = int(np.argmin(np.abs(peaks - mz)))                                    # the augmentation moves a peak by ppm
            assert abs(peaks[k] - mz) < 1e-2
            assert s["scode"][j] == code[a + k], (r, j)
            assert np.array_equal(s["scomp"][j], table[int(np.asarray(data.sub_frag)[a + k])])
        explained += int((s["scode"] > 0).sum())
        seen += 1
        if seen > 25:
            break
    assert seen > 10 and explained > 20                                               # these spectra are made of the pieces
    # a query that is not a training sample carries none of them: the labels are the answer's own pieces
    assert "scode" not in data.tokens(data.query_rows(0, cfg.max_spec), cfg)


def test_a_batch_pads_the_labels_with_nothing_to_learn(world):
    from casmi26.zero import encoder as zenc

    data = zenc.Data(world["cache"])
    data.read_subs(world["out"])
    cfg = zenc.Config(**HEAD)
    rng = np.random.default_rng(1)
    rows = [r for r in range(len(data.off) - 1) if data.off[r + 1] - data.off[r] > 4][:4]
    samples = [data.tokens(np.array([r]), cfg, rng) for r in rows]
    b = zenc.collate(samples)
    width = b["mz"].shape[1]
    assert b["scode"].shape == (len(samples), width) and b["scomp"].shape == (len(samples), width, len(fragtree.ELEMENTS))
    for i, s in enumerate(samples):
        m = len(s["mz"])
        assert np.array_equal(b["scode"][i, :m], s["scode"]) and (b["scode"][i, m:] == zenc.SUBS_IGNORE).all()
        assert (b["scomp"][i, m:] == 0).all()
    assert ((b["scode"] == zenc.SUBS_IGNORE) == ~b["mask"]).all()                     # exactly the padding has no label


def test_the_head_says_one_code_and_one_composition_for_every_peak(world):
    torch = pytest.importorskip("torch")
    from casmi26.zero import encoder as zenc

    data = zenc.Data(world["cache"])
    data.read_subs(world["out"])
    cfg = zenc.Config(**HEAD, subs_weight=0.5)
    torch.manual_seed(0)
    model = zenc.build_model(cfg).eval()
    rng = np.random.default_rng(2)
    rows = [r for r in range(len(data.off) - 1) if data.off[r + 1] - data.off[r] > 4][:5]
    b = {k: torch.from_numpy(v) for k, v in zenc.collate([data.tokens(np.array([r]), cfg, rng) for r in rows]).items()}
    with torch.no_grad():
        z, e, el = zenc.run_model(model, b)                                           # the three the pipeline reads: unchanged
        out = zenc.run_model(model, b, peaks=True)
    assert len(out) == 4 and torch.allclose(out[0], z) and torch.allclose(out[1], e) and torch.allclose(out[2], el)
    said, comp = out[3]["peaks"]
    peaks = b["mz"].shape[1]
    assert said.shape == (len(rows), peaks, zenc.SUBS_CODES) and comp.shape == (len(rows), peaks, len(fragtree.ELEMENTS))
    assert torch.isfinite(said).all() and torch.isfinite(comp).all()
    plain = zenc.build_model(zenc.Config(**HEAD))                                     # no knob, no head, nothing in the checkpoint
    assert plain.subs is None and not any(k.startswith("subs.") for k in plain.state_dict())
    assert any(k.startswith("subs.") for k in model.state_dict())
    with pytest.raises(RuntimeError, match="without the substructure head"):
        zenc.run_model(plain, b, peaks=True)


def test_the_recipe_trains_with_the_head_and_the_checkpoint_says_so(world, capsys):
    torch = pytest.importorskip("torch")
    from casmi26.zero import encoder as zenc

    out = world["out"].parent / "enc-subs"
    cfg = zenc.Config(**HEAD, subs_weight=0.5)
    with pytest.raises(ValueError, match="--subs"):
        zenc.train(world["cache"], out, "fold", minutes=0, steps=4, workers=0, cfg=cfg, device="cpu")
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=12, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9,
                     select=20, log_every=6, subs=world["out"])
    assert res["steps"] == 12 and res["cfg"]["subs_weight"] == 0.5
    said = capsys.readouterr().out
    assert "substructure labels" in said and "of the peaks explained" in said
    assert " code " in said and " comp " in said                                      # the two parts are in the log of a step
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    model = zenc.build_model(zenc.Config(**state["cfg"]))                             # as the bench and Kaggle build it
    model.load_state_dict(state["model"])                                             # the head is in the checkpoint, and only there
    assert float(model.subs.weight.abs().sum()) > 0
    old = {k: v for k, v in state["cfg"].items() if k != "subs_weight"}
    assert zenc.Config(**old).subs_weight == 0.0 and zenc.build_model(zenc.Config(**old)).subs is None
