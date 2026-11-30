"""The cross-fit of the judge X2: a simulator trained without one half of the molecules (casmi26.zero.sim with
`without`), and the bytes of every molecule written by the half that never saw it (casmi26.zero.xshare with `halves`).

What must hold: a half never trains on a molecule of its half, and its checkpoint says so; the two halves share out the
molecules a copy trains on; in the fold file a molecule the judge trains on is read by its half's fold copy, a molecule
of the panel or of the margin by the simulator itself, as the bench will; in the all file every molecule is read by its
half's all copy; the judge trained on such bytes stands next to the simulator itself, never next to a half.
"""
import json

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
from test_zero_x2 import build_x2, kept_candidates, models_of

CPU = torch.device("cpu")
NAMES = ["s2_h0", "s2_h1"]


@pytest.fixture(scope="module")
def cf(tmp_path_factory):
    """On the world of the judge X2: the two halves of its simulator (both copies of each), the bytes of the cross-fit
    and the two copies of a judge that reads them."""
    x2 = build_x2(tmp_path_factory)
    w, tmp = x2["w"], x2["tmp"]
    res = {}
    for h, name in enumerate(NAMES):
        res[h] = {"fold": sim.train(w["cache"], w["folds"], tmp / f"sim-{name}", "fold", steps=60, eval_minutes=1e9, select=30, rank_select=0,
                                    without=h, **x2["kw"]),
                  "all": sim.train(w["cache"], w["folds"], tmp / f"sim-{name}", "all", without=h, **x2["kw"])}
    dirs = [tmp / f"sim-{name}" for name in NAMES]
    info = xshare.run(*x2["args"], tmp / "shares-cf", workers=2, device="cpu", halves=dirs)
    kw = dict(minutes=0, workers=0, cfg=CFG, device="cpu", log_every=100, shares=tmp / "shares-cf")
    fold = judge.train(w["cache"], x2["xdata"], tmp / "xc", "fold", steps=300, eval_minutes=1e9, select=50, **kw)
    every = judge.train(w["cache"], x2["xdata"], tmp / "xc", "all", **kw)
    return {"x2": x2, "w": w, "tmp": tmp, "res": res, "dirs": dirs, "info": info, "fold": fold, "all": every}


def test_a_half_never_trains_on_its_molecules(cf):
    w, tmp, x2 = cf["w"], cf["tmp"], cf["x2"]
    data = Data(w["cache"])
    ids = data.mols["mol"]
    half = sim.half_of(ids)
    # from the id alone: the same whatever the order, and about as many on each side
    assert half.dtype == np.int8 and set(half.tolist()) == {0, 1} and 0.35 < half.mean() < 0.65
    again = sim.half_of(ids.iloc[::-1])
    assert np.array_equal(again[::-1], half) and np.array_equal(sim.half_of(list(ids[:5])), half[:5])
    st = sim.Structs(tmp / "structs", data, S2)
    for copy in xshare.COPIES:
        whole = sim.usable(st, data, copy)
        parts = [sim.usable(st, data, copy, h) for h in (0, 1)]
        assert np.array_equal(np.sort(np.concatenate(parts)), whole) and all(len(p) for p in parts)     # the halves share out what a copy trains on
        for h in (0, 1):
            assert (half[parts[h]] != h).all()                                                          # none of its own half
            assert cf["res"][h][copy]["trained_on"] == len(parts[h]) and cf["res"][h][copy]["without"] == h
            state = torch.load(cf["dirs"][h] / f"sim_{copy}.pt", map_location="cpu", weights_only=False)
            assert state["without"] == h and state["copy"] == copy
            sc = sim.Scorer(cf["dirs"][h] / f"sim_{copy}.pt")
            assert sc.without == h and f"trained without half {h} of the molecules" in sc.note["options"]
    assert not (set(data.mol_role[sim.usable(st, data, "fold", 0)]) - {"train"})                        # a fold copy still never sees the panel
    plain = sim.Scorer(tmp / "sim-s2" / "sim_fold.pt")
    assert plain.without is None and "without half" not in plain.note.get("options", "")
    assert "without" not in torch.load(tmp / "sim-s2" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert json.loads((cf["dirs"][1] / "sim_fold.json").read_text())["without"] == 1
    # a second phase keeps what its start never saw; a half is 0 or 1
    kw = dict(structs=tmp / "structs", minutes=0, steps=2, workers=0, device="cpu", only_inst="timstof", over={"lr": 1e-4})
    with pytest.raises(ValueError, match="trained without half 0 and this phase would train without half 1"):
        sim.train(w["cache"], w["folds"], tmp / "bad", "fold", init=cf["dirs"][0] / "sim_fold.pt", without=1, **kw)
    with pytest.raises(ValueError, match="trained on every molecule and this phase would train without half 0"):
        sim.train(w["cache"], w["folds"], tmp / "bad", "fold", init=tmp / "sim-s2" / "sim_fold.pt", without=0, **kw)
    with pytest.raises(ValueError, match="trained without half 1 and this phase would train on every molecule"):
        sim.train(w["cache"], w["folds"], tmp / "bad", "fold", init=cf["dirs"][1] / "sim_fold.pt", **kw)
    with pytest.raises(ValueError, match="half 0 or half 1"):
        sim.train(w["cache"], w["folds"], tmp / "bad", "fold", without=2, **x2["kw"])
    with pytest.raises(SystemExit):
        sim.cli(["train", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp / "bad"), "--without-half", "2"])
    assert not (tmp / "bad" / "sim_fold.pt").exists()


def test_every_molecule_is_read_by_the_half_that_never_saw_it(cf):
    w, tmp, x2, info = cf["w"], cf["tmp"], cf["x2"], cf["info"]
    data = Data(w["cache"])
    xd = judge.XData(x2["xdata"], data)
    own = models_of(tmp / "sim-s2")
    hs = [models_of(d) for d in cf["dirs"]]
    cand = judge.candidates(data, w["folds"], x2["mine"])
    off = sim._offsets(xd.n_cand * xd.n_peaks)
    files = {c: np.fromfile(tmp / "shares-cf" / f"x_share_{c}.bin", np.uint8) for c in xshare.COPIES}
    plain = {c: np.fromfile(tmp / "shares" / f"x_share_{c}.bin", np.uint8) for c in xshare.COPIES}
    assert all(len(files[c]) == len(plain[c]) == off[-1] for c in xshare.COPIES)
    half, trained = sim.half_of(data.mols["mol"])[xd.mol], data.mol_trainable[xd.mol]
    seen = {(h, t): 0 for h in (0, 1) for t in (False, True)}
    differ, size, apart, same, kept = 0, 0, 0, 0, 0
    for k in range(0, len(xd), 7):
        i, h, t = int(xd.mol[k]), int(half[k]), bool(trained[k])
        smiles, _ = kept_candidates(cand, i)
        rows, row_peaks, *_ = xd.block(k)
        by = [own[0] if not t else hs[h][0], hs[h][1]]               # the fold file, the all file
        share, lost, _ = sim.peak_table([s.model for s in by], [sim.struct_of(x, own[0].cfg) for x in smiles], frag.spectra_of(data, rows),
                                        data.row_energy[rows], data.row_inst[rows], CPU)
        for m, c in enumerate(xshare.COPIES):
            want = xrich.share_bytes(share[m], lost[m], row_peaks).ravel()
            got = files[c][off[k] : off[k + 1]]
            differ += int((got != want).sum())
            size += want.size
        a, b = files["fold"][off[k] : off[k + 1]], plain["fold"][off[k] : off[k + 1]]
        if t:
            apart += int((a != b).sum())                             # a half is another simulator than the one that saw the molecule
        else:
            same += int((a != b).sum()); kept += a.size             # the panel and the margin: the simulator's own fold copy, as without halves
        seen[(h, t)] += 1
    assert all(n >= 5 for n in seen.values()), seen
    assert size > 20000 and differ <= 0.001 * size and apart > 0 and same <= 0.001 * kept
    # what the folder says of itself
    hv = info["halves"]
    assert hv["names"] == NAMES and hv["salt"] == sim.HALF_SALT and sum(hv["molecules"]) == len(xd) and min(hv["molecules"]) > 50
    assert hv["molecules"] == [int((half == h).sum()) for h in (0, 1)] and hv["steps"] == [[60, 60], [60, 60]]
    assert hv["weights"] == [[sim.fingerprint(s.model) for s in pair] for pair in hs] and len({w_ for pair in hv["weights"] for w_ in pair}) == 4
    for m, c in enumerate(xshare.COPIES):                             # the simulator the judge will stand next to: itself, not a half
        assert info["sim"][c]["weights"] == sim.fingerprint(own[m].model) == x2["info"]["sim"][c]["weights"] and info["sim"][c]["halves"] == NAMES
    assert info["sim"]["name"] == "s2" and info["signature"] != x2["info"]["signature"] and "halves" not in x2["info"]["signature"]
    assert "halves" not in x2["info"] and "halves" not in x2["info"]["sim"]["fold"]
    a = info["answer"]["fold"]
    assert a["trained"]["molecules"] == x2["info"]["answer"]["fold"]["trained"]["molecules"] and all(0 < g["cos"] < 1 for g in a.values())
    assert a["margin"]["cos"] == pytest.approx(x2["info"]["answer"]["fold"]["margin"]["cos"], abs=2e-3)       # read as without halves
    text = "\n".join(xshare.lines(info))
    assert text.count("ZXSHARE") == 7 and "ZXSHARE cross-fit: every molecule is read by the half of the simulator that never saw it (s2_h0 for the" in text
    assert "each read by the half that never saw it" in text and "(every molecule read by the half that never saw it)" in text
    assert "its simulator trained on" not in text and "it trained on all three" not in text
    plain_text = "\n".join(xshare.lines(x2["info"]))
    assert "cross-fit" not in plain_text and "its simulator trained on" in plain_text


def test_what_the_cross_fit_refuses_and_keeps(cf, capsys):
    tmp, x2, dirs = cf["tmp"], cf["x2"], cf["dirs"]
    cache, folds, mine_dir, xdata, simdir = x2["args"]
    run = lambda sim_dir, halves, out="no": xshare.run(cache, folds, mine_dir, xdata, sim_dir, tmp / out, workers=0, device="cpu", halves=halves)  # noqa: E731
    with pytest.raises(ValueError, match="was trained without half 1: the molecules of half 0 are read by a simulator that never saw them"):
        run(simdir, dirs[::-1])
    with pytest.raises(ValueError, match="was trained on every molecule: the molecules of half 0"):
        run(simdir, [simdir, dirs[1]])
    with pytest.raises(ValueError, match="a cross-fit has two halves"):
        run(simdir, [dirs[0]])
    with pytest.raises(ValueError, match="a half of a cross-fit"):                # a half is never the simulator the judge stands next to
        run(dirs[0], None)
    with pytest.raises(ValueError, match="a half of a cross-fit"):
        run(dirs[0], dirs)
    with pytest.raises(FileNotFoundError, match="a half of the cross-fit has two copies"):
        run(simdir, [dirs[0], tmp / "nowhere"])
    assert not (tmp / "no" / "x_share.json").exists()
    # a whole folder of the same data, simulator and halves is kept
    before = (tmp / "shares-cf" / "x_share.json").stat().st_mtime_ns
    capsys.readouterr()
    xshare.cli(["--cache", str(cache), "--folds", str(folds), "--neg", str(mine_dir), "--data", str(xdata), "--sim", str(simdir),
                "--out", str(tmp / "shares-cf"), "--workers", "0", "--device", "cpu", "--halves", str(dirs[0]), str(dirs[1])])
    said = capsys.readouterr().out
    assert "kept" in said and said.count("ZXSHARE") == 7 and (tmp / "shares-cf" / "x_share.json").stat().st_mtime_ns == before
    # the first molecules only, in this process as on a GPU
    few = xshare.run(cache, folds, mine_dir, xdata, simdir, tmp / "few-cf", workers=0, device="cpu", limit=9, in_main=True, halves=dirs)
    off = sim._offsets(judge.XData(xdata, Data(cache)).n_cand * judge.XData(xdata, Data(cache)).n_peaks)
    got, want = (np.fromfile(tmp / d / "x_share_all.bin", np.uint8)[: off[9]] for d in ("few-cf", "shares-cf"))
    assert few["done"] == 9 and (got != want).sum() <= 0.001 * len(want) and got.any()


def test_a_judge_of_the_cross_fit_stands_next_to_the_simulator_itself(cf, capsys):
    w, tmp, x2 = cf["w"], cf["tmp"], cf["x2"]
    capsys.readouterr()
    judge.train(w["cache"], x2["xdata"], tmp / "xc-said", "fold", minutes=0, steps=2, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9, select=10,
                shares=tmp / "shares-cf")
    said = capsys.readouterr().out
    assert "a cross-fit: the bytes it learns from were written by the halves s2_h0 and s2_h1, each molecule by the one that never saw it" in said
    judge.train(w["cache"], x2["xdata"], tmp / "x-said", "fold", minutes=0, steps=2, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9, select=10,
                shares=tmp / "shares")
    said = capsys.readouterr().out
    assert "with what the simulator s2 predicts on every peak (fold copy, step 60)" in said and "cross-fit" not in said
    ph = x2["jd"]["ph"]
    own = models_of(tmp / "sim-s2")
    for m, c in enumerate(xshare.COPIES):
        sh = torch.load(tmp / "xc" / f"judge_{c}.pt", map_location="cpu", weights_only=False)["shares"]
        assert sh["name"] == "s2" and sh["copy"] == c and sh["weights"] == sim.fingerprint(own[m].model) and sh["halves"] == NAMES
        scorer = judge.Scorer(tmp / "xc" / f"judge_{c}.pt")
        assert scorer.shares["weights"] == sh["weights"] and scorer.n_values == 74 and scorer.note["shares"] == "s2"
    assert cf["fold"]["shares"]["halves"] == NAMES and 0 <= cf["fold"]["best"]["score"] <= 1
    # on the bench its column comes with the simulator's fold copy, as the judge without halves; a half is not taken for it
    args = (w["cache"], w["folds"], ph["tmp"] / "bench")
    ck = {"x2": tmp / "x" / "judge_fold.pt", "x2c": tmp / "xc" / "judge_fold.pt", "s2": tmp / "sim-s2" / "sim_fold.pt"}
    info = frag.run(*args, tmp / "rank-cf", procs=2, limit=40, judges=(f"x2={ck['x2']}", f"x2c={ck['x2c']}"), judge_sims=(f"s2={ck['s2']}",))
    got = pd.read_parquet(tmp / "rank-cf" / "frag_rows.parquet")
    assert {"x_x2", "x_x2c"} <= set(got.columns) and got["x_x2c"].notna().mean() > 0.95 and not np.allclose(got["x_x2"].fillna(0), got["x_x2c"].fillna(0))
    assert info["judges"]["x2c"]["shares"] == "s2" and "ZFRAG judge x2c (fold copy, step 300, rich codes, with the simulator s2)" in "\n".join(frag.lines(info))
    with pytest.raises(ValueError, match="is not among the simulators given"):
        frag.run(*args, tmp / "bad-cf", procs=1, limit=5, judges=(f"x2c={ck['x2c']}",), judge_sims=(f"s2_h0={cf['dirs'][0] / 'sim_fold.pt'}",))
