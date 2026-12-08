"""cloud/modal_enc.py, the encoder on Modal, run here without Modal: a stand-in for the `modal` package takes its
decorators, and the functions run as they run in the container.

What must hold: the command it builds is one the encoder's own command line takes (the run trains, as many steps as the
base run made unless told otherwise, BUNDLE in the arguments is the bundle's folder); the four files of a fold copy land
in runs/enc-NAME next to the ZAB lines against the base run, with metrics.csv; a run that is whole is not trained over;
a missing bundle says what to do; "stop" in the dict ends a run early, with its best checkpoint. And cloud/watch.py
reads metrics.csv into the verdict and the page.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.zero import encoder as zenc
from test_zero_frag import frag_world

ROOT = Path(__file__).resolve().parent.parent
TINY = "--d 32 --layers 2 --heads 2 --ff 64 --batch 8 --warmup 5 --k-bank 0 --max-tokens 48 --k-known 12"


def stand_in() -> types.ModuleType:
    class Image:
        @staticmethod
        def debian_slim(**_):
            return Image()

        def uv_pip_install(self, *_, **__):
            return self

        def env(self, *_, **__):
            return self

        def add_local_dir(self, *_, **__):
            return self

    class Volume:
        commits = 0

        @staticmethod
        def from_name(*_, **__):
            return Volume()

        def commit(self):
            Volume.commits += 1

    class Dict:
        answer = None                                         # what get() says, whatever the key
        asked: list = []

        @staticmethod
        def from_name(*_, **__):
            return Dict()

        def get(self, key, default=None):
            Dict.asked.append(key)
            return Dict.answer

        def pop(self, key, default=None):
            return None

    class App:
        def __init__(self, *_, **__):
            pass

        def function(self, **_):
            return lambda f: f

        def local_entrypoint(self, **_):
            return lambda f: f

    mod = types.ModuleType("modal")
    mod.Image, mod.Volume, mod.App, mod.Dict = Image, Volume, App, Dict
    return mod


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("modal")
    w = frag_world(tmp, n=120, extra=40, bronze=20)
    vol = tmp / "vol"
    (vol / "bundle" / "base").mkdir(parents=True)
    shutil.copytree(w["cache"], vol / "bundle" / "cache")
    cfg = zenc.Config(d=32, layers=2, heads=2, ff=64, batch=8, warmup=5, k_bank=0, max_tokens=48, k_known=12)
    zenc.train(w["cache"], tmp / "base", "fold", minutes=0, steps=5, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=20)
    shutil.copy(tmp / "base" / "enc_fold.json", vol / "bundle" / "base" / "enc_fold.json")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "modal", stand_in())
        spec = importlib.util.spec_from_file_location("modal_enc_under_test", ROOT / "cloud" / "modal_enc.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    m.VOL, m.LOCAL, m.WORKERS = vol, tmp / "local", 0
    m._gpu = lambda: "no GPU here: the CPU"
    return {"m": m, "vol": vol, "tmp": tmp, "w": w}


def test_the_command_is_the_encoders_own(made):
    m = made["m"]
    cmd = m._command(Path("/x/out"), "--unfold 4 --subs BUNDLE/subs --subs-weight 0.3", 0.0, 1234, 8.0, 1500)
    assert cmd[1:4] == ["-m", "casmi26.zero.encoder", "train"]
    assert cmd[cmd.index("--cache") + 1] == str(m.LOCAL / "cache") and cmd[cmd.index("--steps") + 1] == "1234"
    assert cmd[cmd.index("--subs") + 1] == str(m.LOCAL / "subs") and cmd[-4:] == ["--subs", str(m.LOCAL / "subs"), "--subs-weight", "0.3"]
    assert m.GPU in m.PRICE_PER_HOUR                                   # the rehearsal can say what the run will cost


def test_a_run_trains_as_long_as_the_base_and_lands_on_the_volume(made, capsys):
    m, vol = made["m"], made["vol"]
    got = m.train("unf2", f"{TINY} --unfold 2", eval_minutes=1e9, select=20)
    base = json.loads((vol / "bundle" / "base" / "enc_fold.json").read_text())
    assert got["steps"] == base["steps"] == 5                          # equal work: the base run's steps
    run = vol / "runs" / "enc-unf2"
    for f in ("enc_fold.pt", "enc_fold.json", "panel_pred_fold.npz", "panel_ranks_fold.csv", "fold.log", "zab.txt", "modal.json", "metrics.csv"):
        assert (run / f).exists() and (run / f).stat().st_size > 0, f
    res = json.loads((run / "enc_fold.json").read_text())
    assert res["cfg"]["unfold"] == 2 and res["cfg"]["d"] == 32
    said = capsys.readouterr().out
    assert "as many steps as the base run: 5" in said and "ZAB unf2       against the base run" in said
    assert (run / "zab.txt").read_text().count("ZAB base") == 1
    # brought home, the checkpoint is the cluster's kind: the encoder builds it from its own cfg
    state = torch.load(run / "enc_fold.pt", map_location="cpu", weights_only=False)
    model = zenc.build_model(zenc.Config(**state["cfg"]))
    model.load_state_dict(state["model"])
    with pytest.raises(SystemExit, match="already whole"):
        m.train("unf2", TINY)
    with pytest.raises(SystemExit, match="not a run name"):
        m.train("base", TINY)


def test_the_run_is_spawned_so_the_laptop_may_go(made, capsys, monkeypatch):
    m, calls = made["m"], []

    class Fn:                                                          # Modal's function, as the laptop holds it
        def spawn(self, *a):
            calls.append(("spawn", a))
            return types.SimpleNamespace(object_id="fc-1")

        def remote(self, *a):
            calls.append(("remote", a))
            return {"name": a[0]}

    monkeypatch.setattr(m, "train", Fn())
    m.main("e2ssub", "--sim-share 0.25", steps=82267)
    assert calls == [("spawn", ("e2ssub", "--sim-share 0.25", 0.0, 82267, 8.0, 1500, False))]
    assert "MODAL spawned: e2ssub" in capsys.readouterr().out
    m.main("e2ssub", wait=True)
    assert calls[-1][0] == "remote"
    monkeypatch.setattr(m, "finish_run", Fn())
    m.main("dreams1", "--body dreams", finish=True)
    assert calls[-1] == ("spawn", ("dreams1", "--body dreams", 1500))


def test_without_a_bundle_it_says_how_to_put_one(made, tmp_path):
    m = made["m"]
    was_vol, was_local = m.VOL, m.LOCAL
    m.VOL, m.LOCAL = tmp_path / "empty", tmp_path / "local"
    try:
        with pytest.raises(SystemExit, match="modal volume put"):
            m.train("x1", TINY)
    finally:
        m.VOL, m.LOCAL = was_vol, was_local
    lines = m.table(None, {"steps": 3, "panel": {}}, "x1")
    assert any("ZAB base       no result" in x for x in lines)


def test_stop_in_the_dict_ends_the_run_with_its_best_checkpoint(made, capsys):
    m = made["m"]
    m.POLL = 0.05
    m.modal.Dict.answer = "stop"
    try:
        got = m.train("halt", f"{TINY} --log-every 3", steps=100000, eval_minutes=1e9, select=20)
    finally:
        m.modal.Dict.answer = None
    run = made["vol"] / "runs" / "enc-halt"
    res = json.loads((run / "enc_fold.json").read_text())
    assert res["stopped"] == "asked" and got["steps"] < 100000 and "halt" in m.modal.Dict.asked
    assert (run / "panel_pred_fold.npz").exists() and (run / "zab.txt").exists()
    assert "stopped from the laptop" in capsys.readouterr().out


def test_a_run_cut_short_is_finished_from_its_best_checkpoint(made, capsys):
    m, vol = made["m"], made["vol"]
    m.train("cut", f"{TINY} --train-eval 10", steps=8, eval_minutes=1e9, select=20)
    run = vol / "runs" / "enc-cut"
    whole = json.loads((run / "enc_fold.json").read_text())
    pred = dict(np.load(run / "panel_pred_fold.npz", allow_pickle=False))
    for f in ("enc_fold.json", "panel_pred_fold.npz", "panel_ranks_fold.csv", "zab.txt"):   # what a cancelled container leaves
        (run / f).unlink()
    rows = (run / "metrics.csv").read_text().count("\n")
    with pytest.raises(SystemExit, match="scoring"):                   # other options: refused, the checkpoint untouched
        m.finish_run("cut", f"{TINY} --d 48")
    assert not (run / "enc_fold.json").exists()
    got = m.finish_run("cut", f"{TINY} --train-eval 10", select=20)
    res = json.loads((run / "enc_fold.json").read_text())
    assert res["stopped"] == "finished" and res["steps"] == res["best_step"] == whole["best_step"] == got["best_step"]
    assert abs(res["best_score"] - whole["best_score"]) < 1e-6
    again = np.load(run / "panel_pred_fold.npz", allow_pickle=False)
    assert np.array_equal(again["mol"], pred["mol"]) and np.allclose(again["z"].astype(np.float32), pred["z"].astype(np.float32), atol=1e-2)
    assert (run / "metrics.csv").read_text().count("\n") == rows + 1 and (run / "zab.txt").exists()
    assert "finished from its checkpoint of step 8" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already whole"):
        m.finish_run("cut", TINY)
    with pytest.raises(SystemExit, match="no checkpoint"):
        m.finish_run("never", TINY)


def test_a_preempted_run_started_again_is_finished_not_trained_over(made, capsys):
    """Modal starts the function again from its first line when it preempts the container: the checkpoint the cut
    attempt left is scored, not wiped by a training from step 0."""
    m, vol = made["m"], made["vol"]
    m.train("pre", f"{TINY} --train-eval 10", steps=8, eval_minutes=1e9, select=20)
    run = vol / "runs" / "enc-pre"
    whole = json.loads((run / "enc_fold.json").read_text())
    for f in ("enc_fold.json", "panel_pred_fold.npz", "panel_ranks_fold.csv", "zab.txt"):   # what the preempted attempt leaves
        (run / f).unlink()
    step = torch.load(run / "enc_fold.pt", map_location="cpu", weights_only=False)["step"]
    capsys.readouterr()
    got = m.train("pre", f"{TINY} --train-eval 10", steps=8, eval_minutes=1e9, select=20)   # the same call, made again by Modal
    said = capsys.readouterr().out
    assert "an attempt that was cut short" in said and "finished from its checkpoint of step" in said
    assert got["best_step"] == whole["best_step"] == step                                   # the checkpoint the attempt left
    assert json.loads((run / "enc_fold.json").read_text())["stopped"] == "finished" and (run / "zab.txt").exists()
    (run / "enc_fold.json").unlink()
    again = m.train("pre", f"{TINY} --train-eval 10", steps=8, eval_minutes=1e9, select=20, again=True)   # --again: from step 0
    assert again["steps"] == 8 and "an attempt that was cut short" not in capsys.readouterr().out


def test_the_all_copy_trains_the_fold_runs_options_up_to_its_chosen_step(made, capsys, monkeypatch):
    m, vol = made["m"], made["vol"]
    m.train("full", f"{TINY} --unfold 2 --train-eval 10", steps=12, eval_minutes=0.0, select=20)
    run = vol / "runs" / "enc-full"
    fold = json.loads((run / "enc_fold.json").read_text())
    before = {f: (run / f).read_bytes() for f in ("enc_fold.pt", "enc_fold.json", "metrics.csv")}
    plan = m.all_plan(run)
    assert plan == {"args": f"{TINY} --unfold 2 --train-eval 10", "steps": 12, "minutes": 0.0, "until": fold["best_step"]}
    got = m.train_all("full")
    assert got["step"] == got["until"] == fold["best_step"]
    state = torch.load(run / "enc_all.pt", map_location="cpu", weights_only=False)
    assert state["copy"] == "all" and state["step"] == fold["best_step"] and state["cfg"] == torch.load(
        run / "enc_fold.pt", map_location="cpu", weights_only=False)["cfg"]          # what cluster/zero_ens.sh checks
    assert json.loads((run / "enc_all.json").read_text())["copy"] == "all" and (run / "all.log").exists()
    assert not (run / "all").exists() and before == {f: (run / f).read_bytes() for f in before}   # the fold copy untouched
    assert "the all copy at step" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="all copy already"):
        m.train_all("full")
    # another volume: no modal.json, no enc_fold.json; the options said on the command line
    with pytest.raises(SystemExit, match="modal.json"):
        m.all_plan(vol / "runs" / "enc-none")
    with pytest.raises(SystemExit, match="--until"):
        m.all_plan(vol / "runs" / "enc-none", TINY, steps=10)
    assert m.all_plan(vol / "runs" / "enc-none", TINY, steps=10, until=4)["until"] == 4
    with pytest.raises(SystemExit, match="past"):
        m.all_plan(run, until=50)
    calls = []

    class Fn:
        def spawn(self, *a):
            calls.append(a)
            return types.SimpleNamespace(object_id="fc-2")

    monkeypatch.setattr(m, "train_all", Fn())
    m.main("e2bsub", copy="all")
    assert calls == [("e2bsub", "", 0, 0.0, 0, False)] and "trains its all copy" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="fold or all"):
        m.main("e2bsub", copy="every")
    with pytest.raises(SystemExit, match="not with --copy all"):
        m.main("e2bsub", copy="all", finish=True)


def _watch():
    spec = importlib.util.spec_from_file_location("watch_under_test", ROOT / "cloud" / "watch.py")
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


def test_the_watcher_says_learning_flat_or_overfitting(made, tmp_path):
    w = _watch()
    head = "kind,step,minutes,lr,loss,fp,emb,bit,elem,unf,margin,margin_fp,margin_emb,margin_known,train,best\n"
    rows = ["train,200,1,0.0003,5.1,2,2,0.5,0.1,,,,,,,", "train,400,2,0.0003,4.2,2,2,0.5,0.1,,,,,,,"]
    margin = [0.40, 0.45, 0.47, 0.46, 0.45, 0.44]
    train_ = [0.45, 0.52, 0.58, 0.63, 0.69, 0.74]
    ev = [f"eval,{(i + 1) * 1000},{i + 1},,,,,,,,{mv},,,,{tv},{max(margin[: i + 1])}" for i, (mv, tv) in enumerate(zip(margin, train_))]
    t, e = w.parse(head + "\n".join(rows + ev[:3]) + "\n")
    assert len(t) == 2 and len(e) == 3 and w.verdict(e)[0] == "learning"
    t, e = w.parse(head + "\n".join(rows + ev) + "\n")
    state, said = w.verdict(e)
    assert state == "overfitting" and "step 3,000" in said
    flat = [f"eval,{(i + 1) * 1000},{i + 1},,,,,,,,{0.40 if i == 0 else 0.39},,,,0.45,0.40" for i in range(5)]
    assert w.verdict(w.parse(head + "\n".join(flat) + "\n")[1])[0] == "flat"
    html = w.page("x", t, e, "12:00:00")
    assert html.count("<svg") == 2 and "Overfitting." in html and "watch.py x --stop" in html
    # a run's own file: the one the Modal test wrote
    f = made["vol"] / "runs" / "enc-unf2" / "metrics.csv"
    if not f.exists():                                         # this test alone
        made["m"].train("unf2", f"{TINY} --unfold 2", eval_minutes=1e9, select=20)
    assert w.main(["unf2", "--file", str(f), "--page", str(tmp_path / "p.html")]) == 0
    assert (tmp_path / "p.html").read_text().startswith("<!doctype html>")
