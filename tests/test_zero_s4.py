"""The simulator read with the entropy similarity (casmi26.zero.sim --entropy 1, the recipe sim:s4).

What must hold: the similarity is 1 minus the Jensen-Shannon divergence of the predicted shares and the measured
spectrum, in units of ln 2, as a sum over the peaks and the ions that fall on none; a share on no peak costs the same
however thinly it is spread, where the cosine hardly sees it; its slope stays a number where a share is 0; a simulator
of the option trains, scores and goes through a second phase with it, cuts as the simulator of the cosine does, and a
checkpoint written before the option is read with the cosine.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import frag, sim
from test_zero_frag import ASPIRIN
from test_zero_sim import CFG, MORPHINE, PEPTIDE, RUTIN, _pairs, simulated  # noqa: F401  (the world, and the simulator of before)

E4 = replace(CFG, entropy=1)


def by_hand(p, q) -> float:
    """1 - (2 H(mean) - H(p) - H(q)) / ln 4 of two distributions over the same places."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    h = lambda x: float(-(x[x > 0] * np.log(x[x > 0])).sum())  # noqa: E731
    return 1.0 - (2 * h((p + q) / 2) - h(p) - h(q)) / math.log(4.0)


def test_the_entropy_similarity_counts_every_share():
    # one spectrum of two peaks (the third place is padding) and five ions: on the first peak, two on the second, one
    # on no peak (3), one the spectrum cannot show (4); the last column is nothing
    pk = torch.tensor([[3.0, 1.0, 0.0]])
    slot = torch.tensor([[0, 1, 1, 3, 4, 4]])

    def both(shares) -> tuple:
        ps = torch.tensor([[*shares, 0.0]])
        return float(sim.similarity(ps, slot, pk, True)), float(sim.similarity(ps, slot, pk))

    assert both([0.75, 0.10, 0.15, 0.0, 0.0]) == pytest.approx((1.0, 1.0), abs=1e-6)       # the measured spectrum, as shares
    assert both([0.0, 0.0, 0.0, 1.0, 0.0]) == pytest.approx((0.0, 0.0), abs=1e-6)          # everything where no peak is
    assert both([0.0, 0.0, 0.0, 0.0, 0.0]) == pytest.approx((0.0, 0.0), abs=1e-6)          # nothing predicted
    ent, cos = both([0.5, 0.1, 0.1, 0.3, 0.0])
    assert ent == pytest.approx(by_hand([0.5, 0.2, 0.3], [0.75, 0.25, 0.0]), abs=1e-6) and 0 < ent < cos < 1
    assert float(sim.similarity(torch.tensor([[0.5, 0.1, 0.1, 0.3, 0.0, 0.0]]), slot, pk)) == pytest.approx(cos)   # the cosine is as it was
    # 0.3 on no peak: on one ion, or spread over thirty. The cosine forgives the second, the entropy similarity does not
    wide = torch.tensor([[0, 1, *([3] * 30), 4]])
    one = torch.tensor([[0.5, 0.2, 0.3, *([0.0] * 29), 0.0]])
    thin = torch.tensor([[0.5, 0.2, *([0.01] * 30), 0.0]])
    e1, e30 = (float(sim.similarity(x, wide, pk, True)) for x in (one, thin))
    c1, c30 = (float(sim.similarity(x, wide, pk)) for x in (one, thin))
    assert e1 == pytest.approx(e30, abs=1e-6) == pytest.approx(by_hand([0.5, 0.2, 0.3], [0.75, 0.25, 0.0]), abs=1e-6)
    assert c30 > c1 + 0.1 and c30 > 0.98
    # between 0 and 1 and as the definition says, whatever the shares; a spectrum with no peak says nothing
    rng = np.random.default_rng(0)
    for _ in range(20):
        sh = rng.dirichlet(np.ones(5))
        sh[4] = 0.0                                                   # what cannot be shown has no share
        sh /= sh.sum()
        peaks = rng.uniform(0.1, 1.0, 2)
        got = float(sim.similarity(torch.tensor([[*sh, 0.0]], dtype=torch.float32), slot, torch.tensor([[*peaks, 0.0]], dtype=torch.float32), True))
        assert got == pytest.approx(by_hand([sh[0], sh[1] + sh[2], sh[3]], [*(peaks / peaks.sum()), 0.0]), abs=1e-5) and 0 <= got <= 1
    two = sim.similarity(torch.tensor([[0.75, 0.1, 0.15, 0.0, 0.0, 0.0]] * 2), slot.repeat(2, 1), torch.tensor([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), True)
    assert two.tolist() == pytest.approx([1.0, 0.0], abs=1e-6)
    # the slope is a number where a share is 0 on a peak that was measured, and it says to put a share there
    ps = torch.tensor([[0.0, 0.2, 0.2, 0.6, 0.0, 0.0]], requires_grad=True)
    (1 - sim.similarity(ps, slot, pk, True)).sum().backward()
    g = ps.grad[0]
    assert torch.isfinite(g).all() and g[0] < g[1] < g[3] and g[1] == g[2]


def test_a_simulator_reads_with_the_similarity_of_its_configuration():
    rng = np.random.default_rng(0)
    smiles = [ASPIRIN, RUTIN, MORPHINE, PEPTIDE]
    exs, pairs = _pairs(smiles, rng)
    sb, um = sim.collate_structs(exs)
    b = sim.to_torch({**sb, **sim.collate_pairs(exs, pairs, um)})
    torch.manual_seed(0)
    plain, model = sim.build_model(CFG).eval(), sim.build_model(E4).eval()
    model.load_state_dict(plain.state_dict())                        # the same network, read in two ways
    pm = b["pk"].shape[1]
    with torch.no_grad():
        ps = model.shares(model.pieces(b), b)
        ent = sim.similarity(ps, b["sp_slot"], b["pk"], True)
        assert torch.allclose(model(b), ent) and torch.allclose(sim.run_model(model, b), ent, atol=1e-6)
        assert torch.allclose(plain(b), sim.similarity(ps, b["sp_slot"], b["pk"])) and not torch.allclose(plain(b), ent, atol=1e-3)
    assert float(ent.min()) >= 0 and float(ent.max()) <= 1
    # against the definition: the peaks, and every ion that falls on none as a place of its own
    q = torch.zeros(len(ps), pm + 2).scatter_add_(1, b["sp_slot"], ps)
    for k in range(len(pairs)):
        off = ps[k][b["sp_slot"][k] == pm].numpy()
        t = (b["pk"][k] / b["pk"][k].sum()).numpy()
        assert float(ent[k]) == pytest.approx(by_hand(np.r_[q[k, :pm].numpy(), off], np.r_[t, np.zeros(len(off))]), abs=2e-5)
    # the option changes how a spectrum is read, not how a structure is cut: the two share their structures
    assert sim.cut_of(E4) == sim.cut_of(CFG) and sim.cut_text(CFG) == "" and "the entropy similarity in the place of the cosine" in sim.cut_text(E4)
    assert sim.sim_name(E4) == "entropy similarity" and sim.sim_name(CFG) == "cosine"
    with pytest.raises(ValueError, match="entropy is 0"):
        replace(CFG, entropy=2)
    # at work: the score of a candidate is the mean of its own similarity; side by side, each model keeps its own
    frs = [frag.pieces(s, True) for s in smiles]
    structs = [sim.struct(f) for f in frs]
    spectra = [(p[1], p[2] ** 2, p[3], p[4]) for p in pairs[:3]]
    energy, inst = np.array([p[5] for p in pairs[:3]], np.float32), np.array([p[6] for p in pairs[:3]])
    dev = torch.device("cpu")
    got = sim.score_structs(model, structs, spectra, energy, inst, dev)
    assert got[0] == pytest.approx(float(ent[:3].mean()), abs=1e-5)
    table, _ = sim.cos_table([plain, model], structs, spectra, energy, inst, dev)
    assert np.allclose(table[1].mean(1), got, atol=1e-5) and np.allclose(table[0].mean(1), sim.score_structs(plain, structs, spectra, energy, inst, dev), atol=1e-5)
    # learning by heart: on one batch the similarity goes up, and no step gives a loss that is not a number
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = float(model(b).mean())
    for _ in range(60):
        loss = 1 - model(b).mean()
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(model(b).mean()) > first + 0.15


def test_it_trains_scores_and_goes_through_a_phase(simulated, tmp_path, capsys):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    kw = dict(structs=tmp / "s" / "structs", minutes=0, workers=0, device="cpu", log_every=100)
    before = (tmp / "s" / "structs" / "sim_structs.json").read_text()
    out = tmp_path / "s4"
    capsys.readouterr()
    fold = sim.train(w["cache"], w["folds"], out, "fold", neg=jd["tmp"] / "mine", steps=150, eval_minutes=1e9, select=50, rank_select=30, cfg=E4, **kw)
    every = sim.train(w["cache"], w["folds"], out, "all", cfg=E4, **kw)
    text = capsys.readouterr().out
    state = torch.load(out / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert state["cfg"]["entropy"] == 1 and state["cut"] == sim.cut_of(CFG) and every["steps"] == fold["best"]["step"] > 0
    assert (tmp / "s" / "structs" / "sim_structs.json").read_text() == before            # the structures of the simulator of before: none cut again
    best = fold["best"]["eval"]
    assert best["entropy"] == 1 and 0.2 < best["cos"] <= 1 and fold["best"]["rank"]["molecules"] > 0
    assert "entropy similarity" in text and "ZSIM margin entropy similarity over time (the checkpoint is chosen on it)" in text
    assert "ZSIM the margin, the step kept:" in text and "spectra | entropy similarity 0." in text and "| cosine 0." not in text
    # it learned to tell the answer: on the margin's sets the answer comes first for most of the molecules
    assert fold["best"]["rank"]["mrr"] > 0.7
    sc = sim.Scorer(out / "sim_fold.pt")
    assert sc.cfg.entropy == 1 and "the entropy similarity in the place of the cosine" in sc.note["options"]
    assert sc.cut == sim.Scorer(tmp / "s" / "sim_fold.pt").cut                             # on the bench they share their structures
    # a second phase keeps the similarity of the simulator it starts from, and cannot ask for the other
    ph = dict(structs=tmp / "s" / "structs", neg=jd["tmp"] / "mine", minutes=0, workers=0, device="cpu", log_every=100, contrast=1.0, c_neg=2, c_drop=0.04)
    third = sim.train(w["cache"], w["folds"], tmp_path / "s4c", "fold", steps=12, eval_minutes=1e9, select=50, rank_select=30, init=out / "sim_fold.pt",
                      over={"lr": 3e-4, "warmup": 5}, **ph)
    kept = torch.load(tmp_path / "s4c" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert kept["cfg"]["entropy"] == 1 and kept["phase"]["drop"] == 0.04 and third["before"]["eval"]["entropy"] == 1
    assert abs(third["before"]["eval"]["cos"] - best["cos"]) < 1e-5 and third["best"]["eval"]["cos"] >= best["cos"] - 0.04
    assert "a step whose entropy similarity is more than 0.04 under the start's" in capsys.readouterr().out
    with pytest.raises(ValueError, match="keeps its network and its cut.*entropy 1"):
        sim.train(w["cache"], w["folds"], tmp_path / "no", "fold", steps=1, select=5, rank_select=3, init=out / "sim_fold.pt", over={"entropy": 0}, **ph)
    with pytest.raises(ValueError, match="keeps its network and its cut.*entropy 0"):
        sim.train(w["cache"], w["folds"], tmp_path / "no", "fold", steps=1, select=5, rank_select=3, init=tmp / "s" / "sim_fold.pt",
                  over={"entropy": 1}, **ph)
    # the command line takes it, for a run and for the structures of a recipe
    sim.cli(["train", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp_path / "t"), "--structs", str(tmp / "s" / "structs"),
             "--limit", "30", "--steps", "3", "--workers", "0", "--device", "cpu", "--select", "5", "--dg", "16", "--gnn-layers", "1", "--d", "16",
             "--layers", "1", "--heads", "2", "--ff", "32", "--head", "16", "--batch", "4", "--entropy", "1"])
    assert torch.load(tmp_path / "t" / "sim_fold.pt", map_location="cpu", weights_only=False)["cfg"]["entropy"] == 1
    sim.cli(["structures", "--folds", str(w["folds"]), "--out", str(tmp / "s" / "structs"), "--entropy", "1", "--batch", "64"])
    assert "kept" in capsys.readouterr().out
    # a checkpoint written before the option has no word of it: it is read with the cosine
    old = {k: v for k, v in torch.load(tmp / "s" / "sim_fold.pt", map_location="cpu", weights_only=False)["cfg"].items() if k != "entropy"}
    assert sim.Config(**old).entropy == 0 and sim.sim_name(sim.Config(**old)) == "cosine"
