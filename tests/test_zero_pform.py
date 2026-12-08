"""The subformulas of the peaks (casmi26.zero.pform): the precursor's formula read from the spectra, every peak labelled
with the piece of it that explains it, the files the encoder reads (--pform) and a query file that labels itself."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import pform as zpf
from casmi26.zero.encdata import ELEMENT_SCALE
from test_zero_e2 import ENC, made  # noqa: F401  (made: the fixture of the simulated spectra)
from test_zero_frag import frag_world

LUTEOLIN = [15, 10, 0, 6, 0, 0, 0, 0, 0, 0]
LSD = [20, 25, 3, 1, 0, 0, 0, 0, 0, 0]
CHLORO = [9, 8, 1, 2, 0, 0, 0, 1, 0, 0]
HEAD = dict(d=32, layers=2, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3,
            k_known=12, k_bank=0, batch=8, warmup=5)


def fake(true, rng, n=25, noise=5, adduct="[M+H]+"):
    """A spectrum of pieces of the formula (valence allowed), each carried by a proton, and a few peaks of nothing."""
    true = np.array(true)
    mass = float(true @ zpf.MASS)
    peaks = []
    for _ in range(n):
        sub = np.array([rng.integers(0, t + 1) for t in true])
        cap = 2 * sub[0] + 2 + sub[2] + sub[4] - sub[6:].sum()
        sub[1] = rng.integers(max(0, cap - 2 * sub[0]), max(1, min(true[1], cap) + 1)) if cap > 0 else 0
        m = float(sub @ zpf.MASS)
        if m >= 50:
            peaks.append(m + zpf.PROTON + rng.normal(0, 0.001))
    peaks += list(rng.uniform(50, mass, noise))
    mz = np.array(peaks)
    sign = -1.0 if adduct.endswith("-") else 1.0
    mz = mz - zpf.PROTON + sign * zpf.PROTON
    return mass, [(mz, rng.uniform(0.05, 1, len(mz)), adduct)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pform")
    w = frag_world(tmp, n=120, extra=40, bronze=20)
    w["out"] = tmp / "pform"
    w["info"] = zpf.write(_data(w), w["out"] / "cache", procs=2)
    return w


def _data(w):
    from casmi26.zero.encoder import Data

    return Data(w["cache"])


def test_the_formulas_of_a_mass_hold_the_answer_and_pass_the_rules():
    for true in (LUTEOLIN, LSD, CHLORO):
        mass = float(np.array(true) @ zpf.MASS)
        f, err = zpf.formulas(mass)
        assert len(f) > 1 and zpf.rules(f).all()
        assert any((row == true).all() for row in f)
        assert (np.abs(err) <= max(zpf.FLOOR_DA / mass * 1e6, zpf.PPM) + 1e-9).all()
        assert (np.diff(np.abs(err)) >= -1e-12).all()                                # the nearest first
        assert np.allclose(f.astype(np.float64) @ zpf.MASS, mass * (1 - err * 1e-6), atol=1e-6)
    assert not len(zpf.formulas(float("nan"))[0]) and not len(zpf.formulas(10.0)[0])


def test_the_rules_refuse_what_no_molecule_is():
    good = np.array([LUTEOLIN, LSD, CHLORO])
    assert zpf.rules(good).all()
    bad = np.array([[15, 11, 0, 6, 0, 0, 0, 0, 0, 0],      # an odd count of electrons
                    [2, 30, 0, 0, 0, 0, 0, 0, 0, 0],       # more hydrogens than the carbons hold
                    [0, 4, 0, 2, 0, 0, 0, 0, 0, 0],        # no carbon
                    [2, 2, 0, 9, 0, 0, 0, 0, 0, 0]])       # oxygen over carbon
    assert not zpf.rules(bad).any()


def test_a_peak_gets_the_piece_of_the_formula_that_explains_it():
    f = np.array(LUTEOLIN)
    pieces = np.array([[8, 6, 0, 3, 0, 0, 0, 0, 0, 0], [7, 4, 0, 2, 0, 0, 0, 0, 0, 0], [15, 10, 0, 6, 0, 0, 0, 0, 0, 0]])
    mz = np.r_[pieces @ zpf.MASS + zpf.PROTON, 77.7777 + 0.3]                      # three pieces, then a mass of nothing
    hit, counts = zpf.explain(f, zpf.carriers(mz, "[M+H]+"))
    assert hit.tolist() == [True, True, True, False]
    assert (counts[:3] == pieces).all() and (counts[3] == 0).all()
    assert (counts <= f).all()                                                     # a piece is never more than the whole
    neg = np.r_[pieces @ zpf.MASS - zpf.PROTON]
    assert zpf.explain(f, zpf.carriers(neg, "[M-H]-"))[0].all()                    # the other polarity
    na = zpf.carriers(np.r_[pieces[2] @ zpf.MASS + zpf.NA_ION], "[M+Na]+")
    assert zpf.explain(f, na)[0].all()                                             # a sodium keeps the whole
    assert np.isnan(zpf.carriers(mz, "[M+H]+")[:, 1:]).all()                       # a proton adduct has no sodium to carry


def test_the_spectra_choose_the_formula():
    for true in (LUTEOLIN, LSD, CHLORO):
        right = 0
        for seed in range(3):
            mass, spectra = fake(true, np.random.default_rng(seed))
            f, said = zpf.choose(mass, spectra)
            right += f is not None and list(f) == true
            assert said["formulas"] > 1 and 0 < said["explained"] <= 1
        assert right >= 2, true
    mass, spectra = fake(LSD, np.random.default_rng(0), adduct="[M-H]-")
    assert list(zpf.choose(mass, spectra)[0]) == LSD                               # negative mode reads the same
    assert zpf.choose(float(np.array(LSD) @ zpf.MASS), [])[0] is not None           # no peaks: the nearest mass
    assert zpf.choose(5.0, [])[0] is None


def test_every_peak_of_the_cache_has_its_label(world):
    data = _data(world)
    pf_peak, pf_hit, pf_row = zpf.read(world["out"] / "cache", data)
    assert pf_peak.shape == (int(data.off[-1]), len(zpf.ELEMENTS)) and pf_hit.shape == (int(data.off[-1]),)
    assert pf_row.shape == (len(data.off) - 1, len(zpf.ELEMENTS))
    info = world["info"]
    assert info["molecules"] == len(data.mol_off) - 1 and info["with_a_formula"] >= 0.9 * info["molecules"]
    assert info["explained_by_intensity"] > 0.5                                    # these spectra are made of the pieces
    assert info["right"] > 0.6 and set(info["right_by_mass"]) and info["allowed"] > 0.9
    for m in range(0, len(data.mol_off) - 1, 9):                                   # one formula a molecule, every piece inside it
        rows = data.rows_of(m)
        whole = np.asarray(pf_row[rows])
        assert (whole == whole[0]).all()
        for r in rows:
            a, b = int(data.off[r]), int(data.off[r + 1])
            piece = np.asarray(pf_peak[a:b])
            assert (piece <= whole[0]).all() and (piece[np.asarray(pf_hit[a:b]) == 0] == 0).all()
    true = np.rint(np.asarray(data.mol_elem) * ELEMENT_SCALE).astype(np.int64)
    first = np.array([int(data.rows_of(m)[0]) for m in range(len(data.mol_off) - 1)])
    assert np.mean((np.asarray(pf_row)[first] == true).all(1)) == pytest.approx(info["right"], abs=1e-3)
    said = json.loads((world["out"] / "cache" / "pform.json").read_text())
    assert said["schema"] == zpf.SCHEMA and said["elements"] == zpf.ELEMENTS and said["limit"] == 0
    assert any(x.startswith("ZPFORM test") for x in zpf.lines(info, "test"))


def test_one_process_and_two_give_the_same_labels(world, tmp_path):
    data = _data(world)
    one = zpf.label(data, procs=1, limit=30)
    two = zpf.label(data, procs=2, limit=30)
    for a, b in zip(one[:3], two[:3]):
        assert np.array_equal(a, b)
    full = zpf.read(world["out"] / "cache", data)
    rows = np.concatenate([data.rows_of(m) for m in range(30)])                    # the first 30 molecules' are the full run's
    idx = np.concatenate([np.arange(data.off[r], data.off[r + 1]) for r in rows])
    assert np.array_equal(one[0][idx], np.asarray(full[0])[idx]) and np.array_equal(one[1][idx], np.asarray(full[1])[idx])
    assert np.array_equal(one[2][rows], np.asarray(full[2])[rows])
    rest = np.setdiff1d(np.arange(len(data.off) - 1), rows)
    assert not one[2][rest].any()                                                  # and the others are left without


def test_a_folder_for_other_spectra_or_a_rehearsal_is_refused(world, tmp_path):
    data = _data(world)
    with pytest.raises(FileNotFoundError, match="pform.json"):
        zpf.read(tmp_path, data)
    part = zpf.write(data, tmp_path / "part", limit=5)
    assert part["molecules"] == 5
    with pytest.raises(ValueError, match="rehearsal"):
        zpf.read(tmp_path / "part", data)
    bad = tmp_path / "bad"
    bad.mkdir()
    info = json.loads((world["out"] / "cache" / "pform.json").read_text())
    info["signature"]["peaks"] += 1
    for name in ("pf_peak.npy", "pf_hit.npy", "pf_row.npy"):
        (bad / name).write_bytes((world["out"] / "cache" / name).read_bytes())
    (bad / "pform.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="other spectra"):
        zpf.read(bad, data)


def test_a_query_carries_the_subformula_of_every_peak_it_kept(world):
    from casmi26.zero import encoder as zenc

    data = zenc.Data(world["cache"])
    cfg = zenc.Config(**HEAD, pform=1)
    with pytest.raises(RuntimeError, match="--pform"):
        data.tokens(data.query_rows(0, cfg.max_spec), cfg)                        # a cache without labels says how to make them
    data.read_pform(world["out"] / "cache")
    rng = np.random.default_rng(3)
    seen = 0
    for r in range(0, len(data.off) - 1, 5):
        a, b = int(data.off[r]), int(data.off[r + 1])
        if b - a < 6:
            continue
        s = data.tokens(np.array([r]), cfg, rng)
        n = len(s["mz"])
        assert s["pf"].shape == (n, 2 * len(zpf.ELEMENTS) + 1) and s["pfp"].shape == (len(zpf.ELEMENTS) + 1,)
        whole = np.asarray(data.pf_row[r], np.float32)
        assert np.allclose(s["pfp"][:-1], whole / ELEMENT_SCALE) and s["pfp"][-1] == float(whole.any())
        peaks = np.asarray(data.mz[a:b], np.float64)
        for j, mz in enumerate(s["mz"]):
            k = a + int(np.argmin(np.abs(peaks - mz)))                            # the augmentation moves a peak by ppm
            hit = float(data.pf_hit[k])
            assert s["pf"][j, -1] == hit
            assert np.allclose(s["pf"][j, :10], np.asarray(data.pf_peak[k], np.float32) / ELEMENT_SCALE)
            lost = np.clip(whole - np.asarray(data.pf_peak[k], np.float32), 0, None) * hit / ELEMENT_SCALE
            assert np.allclose(s["pf"][j, 10:20], lost)
        seen += 1
        if seen > 20:
            break
    assert seen > 10
    plain = data.tokens(data.query_rows(0, cfg.max_spec), zenc.Config(**HEAD))
    assert "pf" not in plain                                                       # a model without pform reads what it always read
    samples = [data.tokens(data.query_rows(m, cfg.max_spec), cfg) for m in range(4)]
    batch = zenc.collate(samples)
    width = batch["mz"].shape[1]
    assert batch["pf"].shape == (4, width, 21) and batch["pfp"].shape == (4, 11)
    for i, s in enumerate(samples):
        assert np.array_equal(batch["pf"][i, : len(s["mz"])], s["pf"]) and (batch["pf"][i, len(s["mz"]) :] == 0).all()


def test_the_recipe_trains_with_the_subformulas_and_the_checkpoint_says_so(world, capsys, tmp_path):
    torch = pytest.importorskip("torch")
    from casmi26.zero import encoder as zenc

    out = tmp_path / "enc-pf"
    cfg = zenc.Config(**HEAD)
    with pytest.raises(ValueError, match="--pform"):
        zenc.train(world["cache"], out, "fold", minutes=0, steps=4, workers=0, cfg=zenc.Config(**HEAD, pform=1), device="cpu")
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=12, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9,
                     select=20, log_every=6, pform=world["out"])
    assert res["steps"] == 12 and res["cfg"]["pform"] == 1
    said = capsys.readouterr().out
    assert "subformulas (" in said and "molecules with a formula" in said
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    model = zenc.build_model(zenc.Config(**state["cfg"]))                         # as the bench and Kaggle build it
    model.load_state_dict(state["model"])
    assert model.pf_peak is not None and float(model.pf_peak.weight.abs().sum()) > 0
    old = {k: v for k, v in state["cfg"].items() if k != "pform"}                 # a checkpoint from before: no pform, no layers
    plain = zenc.build_model(zenc.Config(**old))
    assert plain.pf_peak is None and not any(k.startswith("pf_") for k in plain.state_dict())
    data = zenc.Data(world["cache"])
    data.read_pform(world["out"] / "cache")
    b = {k: torch.from_numpy(v) for k, v in zenc.collate([data.tokens(data.query_rows(m, 3), zenc.Config(**state["cfg"]))
                                                           for m in range(3)]).items()}
    with torch.no_grad():
        z, e, _ = zenc.run_model(model.eval(), b)
        z2, e2, _ = zenc.run_model(plain.eval(), b)                               # a model without pform leaves them
        assert torch.isfinite(z).all() and torch.isfinite(z2).all()
        with pytest.raises(RuntimeError, match="has none"):
            zenc.run_model(model, {k: v for k, v in b.items() if k not in ("pf", "pfp")})


def test_a_query_file_labels_itself_as_the_cache_was_labelled(world, tmp_path):
    from casmi26.zero import encoder as zenc
    from casmi26.zero import infer
    from test_zero_infer import query_file

    data = zenc.Data(world["cache"])
    data.read_pform(world["out"] / "cache")
    file_row = pd.read_parquet(world["cache"] / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    mols = list(range(0, min(len(data.mol_off) - 1, 60), 3))
    rows, ids = [], []
    for m in mols:                                                                 # every spectrum of the molecule, as the cache has them
        r = data.rows_of(m)
        rows += file_row[r].tolist()
        ids += [str(data.mols["mol"].iloc[m])] * len(r)
    store = infer.Store(query_file(tmp_path / "test.parquet", world["data"] / "train.parquet", np.array(rows), ids))
    cfg = zenc.Config(**HEAD, pform=1)
    cache_row = {int(f): r for r, f in enumerate(file_row)}
    same = seen = 0
    for j in range(len(mols)):
        for sr in store.rows_of(j):
            a = store.tokens(np.array([sr]), cfg)                                 # the first asks for the labels
            b = data.tokens(np.array([cache_row[rows[int(store.file_row[sr])]]]), cfg)   # the query file's row is a training row
            assert np.array_equal(a["mz"], b["mz"])                                # the same spectrum, read the same way
            same += np.array_equal(a["pf"], b["pf"]) and np.array_equal(a["pfp"], b["pfp"])
            seen += 1
    assert store.pf_peak is not None and seen > 20 and same >= 0.9 * seen
    # an ensemble whose first member reads no subformulas and whose second does: one way of reading a query serves both
    torch = pytest.importorskip("torch")
    fresh = infer.Store(store.path)
    torch.manual_seed(0)
    members = [(zenc.build_model(zenc.Config(**HEAD)).eval(), zenc.Config(**HEAD)), (zenc.build_model(cfg).eval(), cfg)]
    queries = [fresh.query_rows(j, cfg.max_spec) for j in range(len(mols))]
    z, e, mass, todo = infer.encode_queries(fresh, queries, members, torch.device("cpu"), ([1.0, 1.0], [1.0, 1.0]))
    assert fresh.pf_always and fresh.pf_peak is not None and len(todo) == len(mols) and np.isfinite(e).all()
    assert e.shape[1] == 2 * HEAD["emb"]



def test_the_command_labels_the_cache_and_both_simulated_copies_and_the_encoder_trains_on_them(made, tmp_path, capsys):
    """python -m casmi26.zero.pform --sim: what cluster/zero_pform.sh runs; then the training of Modal (--sim and --pform)."""
    pytest.importorskip("torch")
    from casmi26.zero import encoder as zenc

    out = tmp_path / "pform"
    zpf.cli(["--cache", str(made["cache"]), "--out", str(out), "--sim", str(made["spec"]), "--procs", "2"])
    said = capsys.readouterr().out
    assert "ZPFORM cache:" in said and "ZPFORM simulated (fold):" in said and "ZPFORM simulated (all):" in said
    data = zenc.Data(made["cache"])
    for copy in ("fold", "all"):
        s = zenc.Simulated(made["spec"], data, copy)
        info = s.read_pform(out / f"sim-{copy}")
        assert info["molecules"] == int((np.diff(s.mol_off) > 0).sum()) and info["with_a_formula"] > 0.8 * info["molecules"]
        assert s.pf_peak.shape == (int(s.off[-1]), 10) and "right" in info
    cfg = zenc.Config(**ENC, sim_share=0.3)
    res = zenc.train(made["cache"], tmp_path / "enc", "fold", minutes=0, steps=10, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9,
                     select=20, log_every=5, sim=made["spec"], pform=out)
    assert res["cfg"]["pform"] == 1 and res["cfg"]["sim_share"] == 0.3
    assert "subformulas of the simulated spectra" in capsys.readouterr().out
