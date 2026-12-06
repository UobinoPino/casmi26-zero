"""The simulator specialised on the query's neighbours (casmi26.zero.sadapt), on the world of the simulator's tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import fp, sadapt, sim
from casmi26.zero.encoder import Data
from test_zero_sim import simulated  # noqa: F401  (the fixture: the world, the structures cut and the simulator's copies)


def test_the_likeness_is_the_tanimoto_of_the_fingerprints():
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "c1ccccc1", "CCO", "OC(=O)c1ccccc1O"]
    packed, ok = fp.packed_many(smiles)
    assert ok.all()
    got = sadapt.tanimoto(packed[:2], packed, sadapt.popcount(packed))
    bits = np.unpackbits(packed, axis=1).astype(bool)
    for i in range(2):
        inter = (bits[i] & bits).sum(1)
        want = inter / (bits[i].sum() + bits.sum(1) - inter)
        assert np.allclose(got[i], want, atol=1e-6)
    assert got[0, 0] == pytest.approx(1.0) and got[0, 3] < 0.2


def test_the_neighbours_have_the_adduct_and_come_by_likeness_the_instrument_first():
    like = np.array([0.9, 0.8, 0.7, 0.6, 0.5, -1.0])
    ad = np.array([True, False, True, True, True, True])
    inst = np.array([False, True, False, True, True, True])
    assert sadapt.choose(like, ad, inst, 3, False).tolist() == [0, 2, 3]
    assert sadapt.choose(like, ad, inst, 3, True).tolist() == [3, 4, 0]                # the instrument first, then by likeness
    assert sadapt.choose(like, ad, inst, 10, True).tolist() == [3, 4, 0, 2]             # never one without the adduct, nor one at -1
    assert len(sadapt.choose(like, np.zeros(6, bool), inst, 3, True)) == 0


def test_s_read_once_scores_as_the_judge_does_and_its_last_layers_come_back(simulated):  # noqa: F811
    w, tmp, jd = simulated["w"], simulated["tmp"], simulated["jd"]
    data = Data(w["cache"])
    ckpt = tmp / "s" / "sim_fold.pt"
    sadapt._init(str(ckpt), 1)
    model, params = sadapt._S["model"], sadapt._S["params"]
    st = sim.Structs(tmp / "s" / "structs", data, model.cfg)
    mols = sadapt.judged_mols(data, st, 50, 30, 0)
    assert len(mols) > 5 and set(data.mol_role[mols]) == {"margin"}
    sets = sadapt.query_sets(data, w["folds"], jd["tmp"] / "mine", mols, model.cfg, procs=2)
    same = sim.rank_sets(data, w["folds"], jd["tmp"] / "mine", mols, procs=1, cfg=model.cfg)
    assert len(sets) == len(same) > 5 and all(len(a["structs"]) == len(b["structs"]) == len(a["smiles"]) for a, b in zip(sets, same))
    s = sets[0]
    specs = sadapt.specs_of(s["spectra"], s["energy"], s["inst"])
    read = sadapt.read_candidates(model, s["structs"], specs)
    got = sadapt.score_read(model, read, len(s["structs"]), len(specs))
    want = sim.score_structs(model, s["structs"], s["spectra"], s["energy"], s["inst"], torch.device("cpu"))
    assert np.allclose(got, want, atol=1e-5, equal_nan=True)
    # only the layers after the transformer move, and they come back as they were
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names and all(n.split(".")[0] in sadapt.HEAD for n in names) and any(n.startswith("head.") for n in names)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    pool = np.flatnonzero(data.mol_trainable & st.has())[:24]
    rows = [sim.rows_for(data, int(m))[:2] for m in pool]
    train = sadapt.read_supports(model, [st.get(int(m)) for m in pool], rows, np.full(len(pool), 1 / len(pool)), data)
    c0 = sadapt.mean_cos(model, train)
    start = sadapt.adapt(model, params, train, 15, 3e-3)
    moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.split(".")[0] in sadapt.HEAD for k in moved)
    assert sadapt.mean_cos(model, train) > c0                                        # the steps fit the neighbours
    sadapt.restore(params, start)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    sadapt._S.clear()


def test_the_measure_is_the_judge_of_the_training_and_says_what_the_neighbours_give(simulated, tmp_path):  # noqa: F811
    w, tmp, jd = simulated["w"], simulated["tmp"], simulated["jd"]
    ckpt = tmp / "s" / "sim_fold.pt"
    args = dict(select=50, rank_select=30, seed=0, by=("top", "truth"), top=3, k=12, steps=(3,), lrs=(1e-3, 1e-2), tau=0.1)
    one = sadapt.run(w["cache"], w["folds"], jd["tmp"] / "mine", ckpt, tmp / "s" / "structs", tmp_path / "one", procs=1, **args)
    two = sadapt.run(w["cache"], w["folds"], jd["tmp"] / "mine", ckpt, tmp / "s" / "structs", tmp_path / "two", procs=2, **args)
    assert one["queries"] == two["queries"] > 5 and one["base"] == two["base"]
    for key, r in one["settings"].items():                                             # the same on one core and on two
        assert r["mrr"] == pytest.approx(two["settings"][key]["mrr"], abs=1e-6) and r["kept"] == two["settings"][key]["kept"]
    assert set(one["settings"]) == {sadapt.name_of(b, 3, lr) for b in ("top", "truth") for lr in (1e-3, 1e-2)}
    # S as it is: the judge the fold copy's training reports, on the same molecules
    data = Data(w["cache"])
    model = sim.Scorer(ckpt).model
    st = sim.Structs(tmp / "s" / "structs", data, model.cfg)
    sets = sim.rank_sets(data, w["folds"], jd["tmp"] / "mine", sadapt.judged_mols(data, st, 50, 30, 0), cfg=model.cfg)
    r = sim.evaluate_rank(model, sets, torch.device("cpu"), False)
    assert one["base"]["mrr"] == pytest.approx(r["mrr"], abs=1e-6) and one["base"]["first"] == pytest.approx(r["first"], abs=1e-6)
    for key, s in one["settings"].items():
        assert 0 <= s["kept"] <= 1 and 0 <= s["mrr_unchecked"] <= 1 and s["better"] + s["worse"] <= one["queries"] and 0 <= s["mrr"] <= 1
        assert s["kept"] == 0 or s["held_after"] is not None
    assert 0 < one["truth|near"]["mean"] < sadapt.SAME and one["top|near"]["neighbours"] >= sadapt.MIN_NEIGHBOURS
    saved = json.loads((tmp_path / "one" / "sadapt.json").read_text())
    q = pd.read_parquet(tmp_path / "one" / "sadapt_queries.parquet")
    assert saved["queries"] == one["queries"] and len(q) >= one["queries"] and "base" in q.columns
    text = "\n".join(sadapt.lines(one))
    assert text.count("ZSADAPT neighbours of the") == 4 and "time on one core" in text
    # the all copy is refused: it has seen the margin
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    torch.save({**state, "copy": "all"}, tmp_path / "all.pt")
    with pytest.raises(ValueError, match="has seen the margin"):
        sadapt.run(w["cache"], w["folds"], jd["tmp"] / "mine", tmp_path / "all.pt", tmp / "s" / "structs", tmp_path / "x", **args)
    with pytest.raises(ValueError, match="first candidates"):
        sadapt.run(w["cache"], w["folds"], jd["tmp"] / "mine", ckpt, tmp / "s" / "structs", tmp_path / "x", **{**args, "by": ("near",)})
