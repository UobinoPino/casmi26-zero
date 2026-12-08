"""--body dreams: the encoder's recipe on DreaMS's pretrained transformer, and the curves of a run.

What must hold: a query reaches DreaMS as DreaMS's own preprocessing makes a spectrum; at the first step the model is
DreaMS as pretrained (the layers of what DreaMS was never told start at zero); a checkpoint is a model by itself (its
cfg builds the network, its state fills it); --freeze keeps DreaMS as it was, --body-lr lets it learn; metrics.csv holds
a row at every log line and at every evaluation, with the training molecules' MRR next to the margin's; --patience and
--stop-file end a run as a run that ran its time ends.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.zero import dreams as zd
from casmi26.zero import encoder as zenc
from test_zero_dreams import _state
from test_zero_frag import frag_world

TINY = dict(batch=8, warmup=5, k_bank=0, max_tokens=48, k_known=12, fp_hidden=64, mol_hidden=64, emb=32)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dbody")
    sd, a = _state(d_four=40, d_peak=24, layers=2, heads=4, n_freq=30)
    torch.save({"state_dict": sd, "hyper_parameters": {"args": a}}, tmp / "ssl.ckpt")
    zd.convert(tmp / "ssl.ckpt", tmp)
    w = frag_world(tmp, n=120, extra=40, bronze=20)
    return {"tmp": tmp, "ssl": tmp / "dreams_ssl.pt", "cache": w["cache"]}


def _cfg(world, **kw):
    return zenc.Config(**TINY, body="dreams", dreams=zenc.dreams_skeleton(world["ssl"]), **kw)


def test_a_query_reaches_dreams_as_its_preprocessing_makes_a_spectrum(world):
    model = zenc.build_model(_cfg(world))
    rng = np.random.default_rng(3)
    for k in (5, 60, 90):
        mz = np.sort(rng.uniform(50, 800, k))
        it = rng.uniform(1, 100, k)
        prec = float(mz.max() + 18.0)
        want = zd.tokens(mz, it, prec)
        t = 100                                                  # the query padded, its peaks not in m/z order
        o = rng.permutation(k)
        row = lambda v, fill=0.0: torch.tensor(np.concatenate([np.asarray(v, np.float64)[o], np.full(t - k, fill)]))[None]  # noqa: E731
        mask = torch.zeros(1, t, dtype=torch.bool)
        mask[0, :k] = True
        got = model.spectrum(row(mz), row(prec - mz), row(it).float(), mask)
        assert got.shape == (1, zd.N_PEAKS + 1, 2)
        assert torch.allclose(got[0], torch.from_numpy(want), atol=1e-4), k


def test_at_the_first_step_the_model_is_dreams_and_a_checkpoint_is_a_model_by_itself(world):
    cfg = _cfg(world)
    model = zenc.build_model(cfg)
    zenc.load_dreams(model, world["ssl"])
    net = zd.DreamsNet.load(world["ssl"])
    b = {"mz": torch.tensor([[100.0, 150.0, 220.0, 0.0]]), "it": torch.tensor([[0.5, 1.0, 0.2, 0.0]]),
         "mask": torch.tensor([[True, True, True, False]])}
    b["nl"] = (300.0 - b["mz"]) * b["mask"]
    b.update(ad=torch.tensor([[2, 2, 2, 0]]), en=torch.tensor([[20.0, 20.0, 20.0, -1.0]]), ins=torch.tensor([[1, 1, 1, 0]]),
             mass=torch.tensor([280.0]), nspec=torch.tensor([1.0]))
    model.eval()
    with torch.no_grad():
        _, hidden = net(model.spectrum(b["mz"], b["nl"], b["it"], b["mask"]))
        z, e, el = zenc.run_model(model, b)
        assert torch.allclose(model.fingerprint(model.norm(hidden))[1], z, atol=1e-5)   # what DreaMS says, read by our heads
        again = zenc.build_model(zenc.Config(**asdict(cfg)))      # from the cfg a checkpoint carries, nothing else
        again.load_state_dict(model.state_dict())
        again.eval()
        assert torch.allclose(zenc.run_model(again, b)[0], z)
    assert sum(p.numel() for p in model.net.parameters()) == sum(p.numel() for p in net.parameters())
    with pytest.raises(ValueError, match="substructure"):
        zenc.build_model(_cfg(world, subs_weight=0.3))
    with pytest.raises(ValueError, match="needs DreaMS"):
        zenc.build_model(zenc.Config(**TINY, body="dreams"))


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_freeze_keeps_dreams_as_it_was_and_the_curves_are_written(world):
    out = world["tmp"] / "frozen"
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=6, workers=0, cfg=zenc.Config(**TINY, body="dreams", freeze=10),
                     device="cpu", eval_minutes=0, select=20, log_every=2, dreams=world["ssl"], train_eval=12)
    assert res["steps"] == 6 and res["stopped"] == "time" and res["cfg"]["body"] == "dreams"
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    ssl = torch.load(world["ssl"], map_location="cpu", weights_only=True)["state"]
    for k, v in ssl.items():
        if k != "fourier_enc.Fourier frequencies":
            assert torch.equal(state["model"]["net." + k], v.float()), k          # frozen: DreaMS as pretrained
    rows = _rows(out / "metrics.csv")
    train_rows = [r for r in rows if r["kind"] == "train"]
    evals = [r for r in rows if r["kind"] == "eval"]
    assert [int(r["step"]) for r in train_rows] == [2, 4, 6] and all(float(r["loss"]) > 0 for r in train_rows)
    assert len(evals) >= 6 and all(r["margin"] and r["train"] and r["best"] for r in evals)
    assert all(0 <= float(r["train"]) <= 1 for r in evals)
    assert (out / "panel_pred_fold.npz").exists()
    # learning, with its own rate: DreaMS moves
    out2 = world["tmp"] / "tuned"
    zenc.train(world["cache"], out2, "fold", minutes=0, steps=4, workers=0, cfg=zenc.Config(**TINY, body="dreams", body_lr=1.0, ema=0.0),
               device="cpu", eval_minutes=1e9, select=20, dreams=world["ssl"])
    tuned = torch.load(out2 / "enc_fold.pt", map_location="cpu", weights_only=False)["model"]
    moved = [k for k, v in ssl.items() if k != "fourier_enc.Fourier frequencies" and v.ndim > 1 and not torch.equal(tuned["net." + k], v.float())]
    assert moved


def test_patience_and_the_stop_file_end_a_run_as_its_time_does(world):
    out = world["tmp"] / "patient"
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=400, workers=0, cfg=zenc.Config(**TINY, body="dreams", lr=0.0),
                     device="cpu", eval_minutes=0, select=20, log_every=2, dreams=world["ssl"], patience=2)
    assert res["stopped"] == "patience" and res["steps"] < 400                  # lr 0: the score never gets better
    assert (out / "enc_fold.pt").exists() and (out / "panel_pred_fold.npz").exists()
    stop = world["tmp"] / "STOP"
    stop.write_text("")
    out2 = world["tmp"] / "asked"
    res = zenc.train(world["cache"], out2, "fold", minutes=0, steps=400, workers=0, cfg=zenc.Config(**TINY, body="dreams"),
                     device="cpu", eval_minutes=1e9, select=20, log_every=2, dreams=world["ssl"], stop_file=stop)
    assert res["stopped"] == "asked" and res["steps"] == 2
    assert json.loads((out2 / "enc_fold.json").read_text())["stopped"] == "asked"
    with pytest.raises(ValueError, match="--body dreams"):
        zenc.train(world["cache"], world["tmp"] / "x", "fold", minutes=0, steps=1, workers=0, cfg=zenc.Config(**TINY),
                   device="cpu", dreams=world["ssl"])


def test_a_dreams_run_cut_short_is_finished_from_its_checkpoint(world):
    out = world["tmp"] / "cutd"
    whole = zenc.train(world["cache"], out, "fold", minutes=0, steps=5, workers=0, cfg=zenc.Config(**TINY, body="dreams"),
                       device="cpu", eval_minutes=1e9, select=20, dreams=world["ssl"])
    (out / "enc_fold.json").unlink()
    (out / "panel_pred_fold.npz").unlink()
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=0, workers=0, cfg=zenc.Config(**TINY, body="dreams"),
                     device="cpu", select=20, dreams=world["ssl"], finish=True)
    assert res["stopped"] == "finished" and res["steps"] == res["best_step"] == whole["best_step"] == 5
    assert abs(res["best_score"] - whole["best_score"]) < 1e-6 and (out / "panel_pred_fold.npz").exists()
    with pytest.raises(ValueError, match="other options"):                       # the body's learning rate is an option of the run
        zenc.train(world["cache"], out, "fold", minutes=0, steps=0, workers=0, cfg=zenc.Config(**TINY, body="dreams", body_lr=0.5),
                   device="cpu", select=20, dreams=world["ssl"], finish=True)
    with pytest.raises(ValueError, match="no enc_fold.pt"):
        zenc.train(world["cache"], world["tmp"] / "none", "fold", minutes=0, steps=0, workers=0, cfg=zenc.Config(**TINY, body="dreams"),
                   device="cpu", select=20, dreams=world["ssl"], finish=True)
