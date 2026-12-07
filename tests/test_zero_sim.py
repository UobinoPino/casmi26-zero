"""The simulator S (casmi26.zero.sim), on real molecules and on the world of the fragments' tests.

What must hold: the fragmenter gives the atoms of every piece without changing a piece; the ions the simulator
predicts are the ions the fragments' evidence looks for; its similarity is the cosine of the matched spectra, the same
for a structure alone or in a batch; the fold copy never meets the panel nor its margin, and what it learns on the
training molecules fits the spectra of molecules it never saw; its score reaches the rankers the same way on the bench
and on a query file.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26 import fragtree
from casmi26.chem import PROTON
from casmi26.zero import frag, sim
from casmi26.zero.encdata import ADDUCTS
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN
from test_zero_judge import build_judged

RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
MORPHINE = "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5"
PEPTIDE = "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)CNC(=O)CNC(=O)C(N)Cc1ccc(O)cc1)C(=O)O"
POS, NEG, SODIUM = (ADDUCTS.index(a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+"))
CFG = sim.Config(dg=32, gnn_layers=2, d=48, layers=1, heads=2, ff=96, head=48, dc=16, batch=24, k_spec=3, warmup=20, lr=2e-3, ema=0.98)
STEPS = 250


# ---- the atoms of every piece -------------------------------------------------------------------------------
def test_the_fragmenter_keeps_the_atoms_of_every_piece():
    for smiles in (ASPIRIN, RUTIN, MORPHINE, PEPTIDE):
        for depth in (2, 3):
            plain = fragtree.fragments(smiles, depth)
            fr = fragtree.fragments(smiles, depth, 20000, True)
            for name in ("comp", "mass", "depth", "cost", "pairs", "whole", "feat"):               # nothing else changes
                assert np.array_equal(getattr(plain, name), getattr(fr, name)), (smiles, name)
            assert plain.atoms is None and plain.graph is None and fr.n_heavy == plain.n_heavy
            g, n = fr.graph, fr.n_heavy
            assert fr.atoms.shape == (len(fr), n) and fr.atoms.dtype == bool and fr.atoms.any(1).all()
            assert g["atom"].shape == (n, len(fragtree.GRAPH_ATOM)) and g["bond_feat"].shape == (len(g["bond"]), len(fragtree.GRAPH_BOND))
            assert all(g["atom"][:, j].max() < size for j, size in enumerate(sim.ATOM_SIZES)) and g["atom"].min() >= 0
            assert all(g["bond_feat"][:, j].max() < size for j, size in enumerate(sim.BOND_SIZES)) and g["bond_feat"].min() >= 0
            comp = np.zeros((n, len(fragtree.ELEMENTS)))
            comp[np.arange(n), g["atom"][:, 0]] = 1
            comp[:, fragtree.EL_INDEX["H"]] += g["hydrogens"]
            assert np.array_equal(fr.atoms.astype(np.float64) @ comp, fr.comp)                      # a piece is its atoms
            cut = fr.atoms[:, g["bond"][:, 0]] != fr.atoms[:, g["bond"][:, 1]]
            assert np.array_equal(cut.sum(1), fr.depth)                                             # its depth, the bonds around it
            assert fr.atoms[fr.depth == 0].all()
    assert frag.pieces(ASPIRIN, atoms=True).atoms is not None and frag.pieces(ASPIRIN).atoms is None
    assert np.array_equal(frag.pieces(ASPIRIN, True).mass, frag.pieces(ASPIRIN).mass)
    for bad in ("not a structure", None, "[Xe]"):
        assert not len(frag.pieces(bad, True)) and sim.struct_of(bad) is None


def test_a_structure_gives_the_ions_the_fragments_look_for():
    fr = frag.pieces(RUTIN, True)
    st = sim.struct(fr)
    assert len(st.mask) == min(len(fr), sim.F_MAX) and st.mask.shape[1] == fr.n_heavy == len(st.atom) == len(st.hyd)
    ex = sim.expand(st)
    order = np.lexsort((fr.cost, fr.depth))[: sim.F_MAX]                                            # the shallowest first
    assert np.allclose(ex["mass"], fr.mass[order]) and np.array_equal(ex["depth"], np.minimum(fr.depth[order], 3))
    assert ex["depth"][0] == 0 and (np.diff(ex["depth"]) >= 0).all()
    valid = ex["entry"] >= 0
    ions = fr.mass[order][:, None] + sim.SHIFTS[None, :] * fragtree.H
    hyd = np.rint(fr.comp[order][:, fragtree.EL_INDEX["H"]]).astype(int)
    assert np.array_equal(valid, hyd[:, None] + sim.SHIFTS[None, :] >= 0) and valid[0].all()        # no piece gives the hydrogens it lacks
    assert np.allclose(ex["sp_mass"][ex["entry"][valid]], ions[valid])                              # every (piece, shift) is a species
    assert len(ex["sp_mass"]) < valid.sum() and len(np.unique(np.round(ex["sp_mass"], 5))) == len(ex["sp_mass"])   # shared, and each once
    assert set(np.unique(ex["entry"][valid])) == set(range(len(ex["sp_mass"])))
    # where the atoms and the cut bonds go
    assert len(ex["in_f"]) == int(st.mask.sum()) and len(ex["cut_f"]) == int(ex["depth"].sum())
    assert st.mask[ex["cut_f"], ex["cut_in"]].all() and not st.mask[ex["cut_f"], ex["cut_out"]].any()
    assert ex["edge"].shape == (2, 2 * len(st.bond)) and ex["num"].shape == (len(st.mask), sim.NE + 2) and ex["num"][0, -2:].tolist() == [1.0, 1.0]
    # a molecule with no hydrogen to lose: those two entries do not exist
    assert (sim.expand(sim.struct_of("O=C=O"))["entry"][0] >= 0).tolist() == [s >= 0 for s in sim.SHIFTS]
    assert (sim.expand(sim.struct_of("C=O"))["entry"][0] >= 0).all()
    # one spectrum: the peaks the ions reach are the peaks the fragments' codes call explained
    rng = np.random.default_rng(0)
    prec = frag.mass_of(fr) + PROTON
    take = rng.choice(len(ex["sp_mass"]), 25, replace=False)
    mz = np.sort(np.r_[ex["sp_mass"][take] + PROTON, rng.uniform(60, 500, 10), prec])
    it = rng.uniform(0.05, 1.0, len(mz))
    pmz, sq = sim.peaks_of(mz, it, prec)
    assert len(pmz) == int((mz < prec - frag.BELOW).sum()) and (np.diff(pmz) >= 0).all() and np.allclose(sq, np.sqrt(it[mz < prec - frag.BELOW]))
    s = sim.slots(ex, pmz, POS, prec)
    u = len(ex["sp_mass"])
    assert s.shape == (sim.N_TYPE * u,) and (s[u:] == sim.IGNORED).all()                            # no sodium to keep
    reached = np.zeros(len(pmz), bool)
    reached[s[s >= 0]] = True
    codes = frag.codes([fragtree.fragments(RUTIN, frag.DEPTH)], pmz, POS)[0]
    capped = len(fr) > sim.F_MAX
    assert (reached <= (codes > 0)).all() and (capped or np.array_equal(reached, codes > 0)) and reached.sum() >= 20
    above = ex["sp_mass"] + PROTON >= prec - frag.BELOW
    assert (s[:u][above] == sim.IGNORED).all() and above.any() and (s[:u][~above] != sim.IGNORED).all()
    # the sodium adduct: both ion types; the negative mode: the deprotonated pieces
    na = sim.slots(ex, pmz, SODIUM, prec + 21.98)
    assert (na[u:] != sim.IGNORED).any() and np.array_equal(na[:u][~above], s[:u][~above])
    neg = sim.slots(ex, np.sort(ex["sp_mass"][take] - PROTON), NEG, prec)
    assert (neg[:u][take] >= 0).all() and (sim.slots(ex, np.sort(ex["sp_mass"][take] - PROTON), POS, prec)[:u][take] >= 0).sum() < 5
    # nearest peak within the tolerance, or none
    assert sim.match(np.array([100.0, 100.004, 100.02, 99.0]), np.array([100.001, 100.0045, 150.0])).tolist() == [0, 1, sim.UNMATCHED, sim.UNMATCHED]
    assert sim.match(np.array([100.0]), np.zeros(0)).tolist() == [sim.UNMATCHED]
    assert len(sim.peaks_of(np.array([prec - 1.0, prec]), np.array([0.3, 1.0]), prec)[0]) == 0     # the precursor says nothing


def _pairs(smiles: list, rng) -> tuple:
    exs, pairs = [], []
    for j, s in enumerate(smiles):
        ex = sim.expand(sim.struct_of(s))
        exs.append(ex)
        whole = float(ex["mass"][0])
        for adduct in (POS, NEG, SODIUM):
            off = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[adduct])
            prec = whole + off[-1]
            take = rng.choice(len(ex["sp_mass"]), min(10, len(ex["sp_mass"])), replace=False)
            mz = np.r_[ex["sp_mass"][take] + off[0], rng.uniform(40, prec, 4)]
            pmz, sq = sim.peaks_of(mz, rng.uniform(0.05, 1.0, len(mz)), prec)
            pairs.append((j, pmz, sq, adduct, prec, float(rng.choice([-1.0, 10.0, 35.0])), int(rng.integers(0, 4))))
    return exs, pairs


def test_the_similarity_is_the_cosine_of_the_matched_spectra():
    rng = np.random.default_rng(0)
    smiles = [ASPIRIN, RUTIN, MORPHINE, PEPTIDE, "CCO"]
    exs, pairs = _pairs(smiles, rng)
    sb, um = sim.collate_structs(exs)
    pb = sim.collate_pairs(exs, pairs, um)
    b = sim.to_torch({**sb, **pb})
    assert um == max(len(e["sp_mass"]) for e in exs) and b["sp_slot"].shape == (len(pairs), sim.N_TYPE * um + 1)
    assert b["ent"].shape == (len(smiles), b["f_valid"].shape[1] * sim.N_TYPE * sim.N_SHIFT) and int(b["ent"].max()) == sim.N_TYPE * um
    torch.manual_seed(0)
    model = sim.build_model(CFG).eval()
    with torch.no_grad():
        h = model.pieces(b)
        ps = model.shares(h, b)
        cos = sim.similarity(ps, b["sp_slot"], b["pk"]).numpy()
        assert np.allclose(model(b).numpy(), cos) and np.allclose(sim.run_model(model, b).numpy(), cos, atol=1e-6)
    assert h.shape == (len(smiles), b["f_valid"].shape[1], CFG.d) and ps.shape == b["sp_slot"].shape
    assert np.isfinite(cos).all() and (cos >= 0).all() and (cos <= pb["reach"] + 1e-4).all() and (pb["reach"] <= 1 + 1e-6).all()
    shown = b["sp_slot"] != b["pk"].shape[1] + 1
    assert np.allclose((ps * shown).sum(1).numpy(), 1.0, atol=1e-4) and float((ps * ~shown).abs().sum()) == 0.0     # shares of what can be seen
    # against the definition, ion by ion: the shares of the same species add up, each falls on its nearest peak or on none
    for k, (j, pmz, sq, adduct, prec, _, _) in enumerate(pairs):
        ex, u = exs[j], len(exs[j]["sp_mass"])
        share = ps[k].numpy()
        spec, unmatched = np.zeros(len(pmz)), 0.0
        for t, off in enumerate(fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[adduct])):
            for sp in range(u):
                m = ex["sp_mass"][sp] + off
                if m >= prec - frag.BELOW:
                    assert share[t * um + sp] == 0.0
                    continue
                d = np.abs(pmz - m)
                if len(pmz) and d.min() <= frag.TOL_DA:
                    spec[int(np.argmin(d))] += share[t * um + sp]
                else:
                    unmatched += share[t * um + sp] ** 2
        want = (spec * sq).sum() / (np.sqrt((spec**2).sum() + unmatched) * np.sqrt((sq**2).sum()))
        assert abs(want - cos[k]) < 2e-4, (k, want, cos[k])
    # a structure alone or among others: the same cosine (the padding says nothing)
    for k in (0, 4, 7, 13):
        j = pairs[k][0]
        sb1, um1 = sim.collate_structs([exs[j]])
        with torch.no_grad():
            alone = model(sim.to_torch({**sb1, **sim.collate_pairs([exs[j]], [(0, *pairs[k][1:])], um1)}))
        assert abs(float(alone[0]) - cos[k]) < 1e-5
    # the judge's call: one number per candidate, the mean over the spectra; nothing for what cannot be read
    frs = [frag.pieces(s, True) for s in [*smiles, "not a structure"]]
    spectra = [(p[1], p[2] ** 2, p[3], p[4]) for p in pairs[:3]]
    energy, inst = np.array([p[5] for p in pairs[:3]], np.float32), np.array([p[6] for p in pairs[:3]])
    got = sim.score_structs(model, [sim.struct(f) for f in frs], spectra, energy, inst, torch.device("cpu"), batch=2)
    assert got.dtype == np.float32 and got.shape == (6,) and np.isnan(got[5]) and abs(got[0] - cos[:3].mean()) < 1e-5
    one = sim.score_structs(model, [sim.struct(frs[1])], spectra, energy, inst, torch.device("cpu"))
    assert abs(one[0] - got[1]) < 1e-5                                                             # whatever the batch
    assert np.isnan(sim.score_structs(model, [sim.struct(frs[0])], [], energy[:0], inst[:0], torch.device("cpu"))).all()
    assert np.isnan(sim.score_structs(model, [sim.struct(frs[0])], [(np.array([500.0]), np.array([1.0]), POS, 181.05)], [20.0], [0], torch.device("cpu"))).all()
    # learning by heart: on one batch the cosine goes up
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = float(model(b).mean())
    for _ in range(60):
        loss = 1 - model(b).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(model(b).mean()) > first + 0.15


# ---- the two copies -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """On the world of the judge's tests: the structures cut, the simulator's fold copy and its all copy."""
    jd = build_judged(tmp_path_factory)
    w, tmp = jd["w"], tmp_path_factory.mktemp("sim")
    fold = sim.train(w["cache"], w["folds"], tmp / "s", "fold", neg=jd["tmp"] / "mine", minutes=0, steps=STEPS, workers=0, cfg=CFG, device="cpu",
                     eval_minutes=1e9, select=50, rank_select=30, log_every=100)
    every = sim.train(w["cache"], w["folds"], tmp / "s", "all", minutes=0, workers=0, cfg=CFG, device="cpu", log_every=100)
    return {"jd": jd, "ph": jd["ph"], "w": w, "tmp": tmp, "fold": fold, "all": every}


def test_the_structures_are_cut_once(simulated, capsys):
    w, tmp = simulated["w"], simulated["tmp"]
    data = Data(w["cache"])
    st = sim.Structs(tmp / "s" / "structs", data)
    info = json.loads((tmp / "s" / "structs" / "sim_structs.json").read_text())
    truth = sim.truths(w["folds"])
    assert info["molecules"] == int(st.has().sum()) == len(data.mols) and info["broken"] == 0 and info["signature"]["schema"] == sim.SCHEMA
    assert simulated["fold"]["structs"] == info and info["signature"]["cut"]["depth"] == frag.DEPTH
    names = data.mols["mol"].to_numpy(dtype=object)
    for i in (0, 11, len(names) // 2, len(names) - 1):
        got, want = st.get(i), sim.struct_of(truth[names[i]])
        for name in ("atom", "hyd", "bond", "bond_feat", "mask"):
            assert np.array_equal(getattr(got, name), getattr(want, name)), name
        assert st.pieces[st.at[i]] == len(want.mask)
    # the structure is the one the training file writes for the molecule
    mols = pd.read_parquet(w["folds"] / "molecules.parquet")
    assert set(truth.index) == set(mols["mol"]) and truth.isin(set(mols["smiles"])).all()
    # written once: a second call keeps the folder; two cores cut what one cuts
    capsys.readouterr()
    again = sim.structures(w["folds"], tmp / "s" / "structs", procs=2)
    assert again == info and "kept" in capsys.readouterr().out
    two = sim.structures(w["folds"], tmp / "s2", procs=2, limit=80)
    one = sim.structures(w["folds"], tmp / "s1", procs=1, limit=80)
    assert two["molecules"] == one["molecules"] == 80 and two["signature"]["limit"] == 80
    a, b = np.load(tmp / "s2" / "sim_structs.npz"), np.load(tmp / "s1" / "sim_structs.npz")
    assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
    few = sim.Structs(tmp / "s1", data)
    assert int(few.has().sum()) == 80 and few.get(int(np.flatnonzero(~few.has())[0])) is None
    # a folder written by another version of the cut is not read
    bad = tmp / "s_bad"
    shutil.copytree(tmp / "s1", bad)
    note = json.loads((bad / "sim_structs.json").read_text())
    (bad / "sim_structs.json").write_text(json.dumps({**note, "signature": {**note["signature"], "schema": "zero-sim-0"}}))
    with pytest.raises(ValueError, match="zero-sim-0"):
        sim.Structs(bad, data)
    assert sim.structures(w["folds"], bad, procs=1, limit=80)["signature"]["schema"] == sim.SCHEMA      # and is cut again


def test_the_fold_copy_never_meets_the_panel_nor_its_margin(simulated, monkeypatch):
    w, tmp, fold, every = simulated["w"], simulated["tmp"], simulated["fold"], simulated["all"]
    data = Data(w["cache"])
    st = sim.Structs(tmp / "s" / "structs", data)
    pool_f, pool_a = sim.usable(st, data, "fold"), sim.usable(st, data, "all")
    assert set(data.mol_role[pool_f]) == {"train"} and len(pool_f) < len(pool_a) == len(data.mols)
    assert {"gold", "silver", "margin"} <= set(data.mol_role[pool_a]) and fold["trained_on"] == len(pool_f) and every["trained_on"] == len(pool_a)
    assert fold["steps"] == STEPS and fold["best"]["step"] == STEPS and every["steps"] == STEPS      # the all copy: as long as the fold's
    assert (tmp / "s" / "sim_fold.pt").exists() and (tmp / "s" / "sim_all.pt").exists()
    # a batch: molecules of the pool, each with at most k_spec of its spectra
    b = next(iter(sim.make_stream(st, data, CFG, "fold", 0)))
    n_mol = b["f_valid"].shape[0]
    assert n_mol == CFG.batch and len(b["p_mol"]) <= CFG.batch * CFG.k_spec and int(np.bincount(b["p_mol"].numpy()).max()) <= CFG.k_spec
    assert b["atom"].shape[1] == len(fragtree.GRAPH_ATOM) and int(b["a_mol"].max()) == n_mol - 1 and float(b["reach"].max()) <= 1 + 1e-6
    # were the split to call a panel molecule trainable, the fold copy would refuse to train
    wrong = data.mol_trainable.copy()
    wrong[np.flatnonzero(data.mol_role == "gold")[0]] = True
    real = sim.Data

    class Leaky(real):
        def __init__(self, cache):
            super().__init__(cache)
            self.mol_trainable = wrong

    monkeypatch.setattr(sim, "Data", Leaky)
    with pytest.raises(RuntimeError, match="the fold copy would see"):
        sim.train(w["cache"], w["folds"], tmp / "leak", "fold", structs=tmp / "s" / "structs", minutes=0, steps=2, workers=0, cfg=CFG, device="cpu")


def test_the_simulator_fits_the_spectra_of_molecules_it_never_saw(simulated):
    w, tmp, jd, fold = simulated["w"], simulated["tmp"], simulated["jd"], simulated["fold"]
    data = Data(w["cache"])
    st = sim.Structs(tmp / "s" / "structs", data)
    scorer = sim.Scorer(tmp / "s" / "sim_fold.pt")
    assert scorer.note == {"copy": "fold", "step": STEPS} and sim.Scorer(tmp / "s" / "sim_all.pt").note["copy"] == "all"
    panel = np.flatnonzero(np.isin(data.mol_role, ["gold", "silver", "bronze"]) & st.has())
    assert len(panel) > 150
    dev = torch.device("cpu")
    batches = sim.margin_batches(st, data, panel, CFG)
    torch.manual_seed(5)
    blank = sim.build_model(CFG)
    got, zero = sim.evaluate(scorer.model, batches, dev, False), sim.evaluate(blank, batches, dev, False)
    assert got["pairs"] == zero["pairs"] > 300 and got["reach"] == zero["reach"] > 0.8
    assert got["cos"] > zero["cos"] + 0.15 and got["cos"] < got["reach"]                              # learnt on others, it fits these
    # the margin chose the step; the checks also say what the copy is worth as a judge
    best = fold["best"]
    assert best["eval"]["pairs"] > 0 and best["score"] == best["eval"]["cos"] and fold["curve"][-1]["step"] == STEPS
    assert best["rank"]["molecules"] > 0 and "as a judge" in sim.eval_text(best["eval"], best["rank"])
    # as a judge on the panel: the answer before its hard negatives more often than chance
    sets = sim.rank_sets(data, w["folds"], jd["tmp"] / "mine", panel[:150], procs=2)
    one = sim.rank_sets(data, w["folds"], jd["tmp"] / "mine", panel[:20], procs=1)
    assert len(sets) > 60 and len(one) == sum(1 for _ in one) and np.allclose(one[0]["hand"], sets[0]["hand"], equal_nan=True)
    r, r0 = sim.evaluate_rank(scorer.model, sets, dev, False), sim.evaluate_rank(blank, sets, dev, False)
    chance = float(np.mean([1 / len(s["structs"]) for s in sets]))
    assert r["molecules"] == len(sets) and r["first"] > chance + 0.2 and r["mrr"] > r0["mrr"] - 0.02 and r["first_hand"] == r0["first_hand"]
    assert all(0.0 <= d["sim"] <= 1.0 for d in r["beats"].values()) and set(r["beats"]) <= set(sim_kinds())
    # a checkpoint taught another cut is refused
    state = torch.load(tmp / "s" / "sim_fold.pt", map_location="cpu", weights_only=False)
    torch.save({**state, "cut": {**state["cut"], "depth": 3}}, tmp / "s" / "other.pt")
    with pytest.raises(ValueError, match="trained on structures cut"):
        sim.Scorer(tmp / "s" / "other.pt")
    torch.save({**state, "schema": "zero-sim-0"}, tmp / "s" / "older.pt")
    with pytest.raises(ValueError, match="zero-sim-0"):
        sim.Scorer(tmp / "s" / "older.pt")


def sim_kinds() -> list:
    from casmi26.zero import mine

    return list(mine.KINDS.values())


def test_the_all_copy_can_train_next_to_the_fold_copy(simulated, capsys):
    """With two GPUs the copies train side by side: the all copy keeps checkpoints, the nearest to the fold's choice is taken."""
    w, tmp = simulated["w"], simulated["tmp"]
    side = tmp / "side"
    side.mkdir()
    (side / "sim_all_step9000.pt").write_bytes(b"old")                   # an earlier run's checkpoint must not be chosen
    res = sim.train(w["cache"], w["folds"], side, "all", structs=tmp / "s" / "structs", minutes=0, steps=40, workers=0, cfg=CFG, device="cpu",
                    log_every=100, keep_every=1e-4)
    kept = sorted(int(p.stem.rsplit("step", 1)[1]) for p in side.glob("sim_all_step*.pt"))
    assert res["steps"] == 40 and kept[-1] == 40 and len(kept) > 5 and 9000 not in kept and (side / "sim_all.pt").exists()
    (side / "sim_fold.json").write_text(json.dumps({"best": {"step": kept[3] + 1}}))
    capsys.readouterr()
    got = sim.pick(side / "sim_fold.json", side, side / "picked" / "sim_all.pt")
    out = capsys.readouterr().out
    assert got["step"] in (kept[3], kept[4]) and abs(got["step"] - (kept[3] + 1)) == min(abs(k - kept[3] - 1) for k in kept) and "ZSIM copy all" in out
    assert sim.Scorer(side / "picked" / "sim_all.pt").note == {"copy": "all", "step": got["step"]}
    (side / "sim_fold.json").write_text(json.dumps({"best": {"step": 4000}}))
    assert sim.pick(side / "sim_fold.json", side, side / "picked" / "sim_all.pt")["step"] == 40 and "ZSIM warning" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        sim.pick(side / "sim_fold.json", tmp / "s1", side / "none.pt")
    # with sim_fold.json next to it and no checkpoints asked, the all copy takes the fold copy's steps
    assert simulated["all"]["steps"] == simulated["fold"]["best"]["step"]


def test_a_batch_that_gives_no_number_is_left_out(simulated, monkeypatch, capsys):
    """Hours into a training, one batch whose loss is not a number must not end the run nor spoil the weights."""
    w, tmp = simulated["w"], simulated["tmp"]
    real, calls = sim.run_model, {"n": 0}

    def sometimes(model, b, amp=False):
        calls["n"] += 1
        cos = real(model, b, amp)
        return cos * float("nan") if model.training and calls["n"] in (3, 4, 9) else cos

    monkeypatch.setattr(sim, "run_model", sometimes)
    res = sim.train(w["cache"], w["folds"], tmp / "nan", "all", structs=tmp / "s" / "structs", minutes=0, steps=12, workers=0, cfg=CFG, device="cpu",
                    log_every=100)
    assert res["steps"] == 12 and res["skipped"] == 3 and calls["n"] == 15 and "3 batches" in capsys.readouterr().out
    state = torch.load(tmp / "nan" / "sim_all.pt", map_location="cpu", weights_only=False)
    assert all(bool(torch.isfinite(v).all()) for v in state["model"].values())
    assert simulated["fold"]["skipped"] == 0
    # when nothing gives a number any more, the run stops and says so
    monkeypatch.setattr(sim, "run_model", lambda model, b, amp=False: real(model, b, amp) * float("nan"))
    with pytest.raises(RuntimeError, match="not a number for 21 batches in a row"):
        sim.train(w["cache"], w["folds"], tmp / "nan2", "all", structs=tmp / "s" / "structs", minutes=0, steps=30, workers=0, cfg=CFG, device="cpu")


# ---- from the bench to a query file ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def chain(simulated):
    """Phase 1 again with the judge's score and the simulator's, the pack with both checkpoints."""
    from casmi26.zero import rank, table

    ph, jd, w, tmp = simulated["ph"], simulated["jd"], simulated["w"], simulated["tmp"]
    out = tmp / "rank"
    info = frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", out, procs=2, judge=jd["tmp"] / "x" / "judge_fold.pt", sim=tmp / "s" / "sim_fold.pt")
    t = table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], out, frag=out)
    res = rank.run(out, w["folds"], ph["tmp"] / "bench", out, procs=2, rounds=30)
    pack = tmp / "pack"
    shutil.copytree(ph["pack"], pack)
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(out / name, pack / name)
    shutil.copy(jd["tmp"] / "x" / "judge_fold.pt", pack / "judge_all.pt")   # the copies the bench used, so that the two can be compared
    shutil.copy(tmp / "s" / "sim_fold.pt", pack / "sim_all.pt")
    return {"frag": info, "table": t, "rank": res, "pack": pack, "out": out}


def test_the_bench_gets_the_simulators_score(simulated, chain):
    from casmi26.zero import table

    ph, jd, w, tmp, t, res = simulated["ph"], simulated["jd"], simulated["w"], simulated["tmp"], chain["table"], chain["rank"]
    rows = pd.read_parquet(chain["out"] / "frag_rows.parquet")
    plain = pd.read_parquet(ph["tmp"] / "rank" / "frag_rows.parquet")
    assert list(rows.columns)[-2:] == ["x", "s"]
    pd.testing.assert_frame_equal(rows.drop(columns=["x", "s"]), plain)       # the simulator adds a column and changes nothing
    assert rows["s"].dtype == np.float32 and rows["s"].notna().mean() > 0.95 and rows["s"].dropna().between(0, 1 + 1e-5).all()
    assert (rows["s"].isna() == rows["frag_pars"].isna()).mean() > 0.99
    assert chain["frag"]["sim"]["copy"] == "fold" and chain["frag"]["sim"]["step"] == STEPS and chain["frag"]["sim"]["with_value"] > 0.95
    assert any(line.startswith("ZFRAG simulator") for line in frag.lines(chain["frag"])) and any(line.startswith("ZFRAG judge") for line in frag.lines(chain["frag"]))
    # the score is the module's own, molecule by molecule
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    scorer = sim.Scorer(tmp / "s" / "sim_fold.pt")
    for m in rows["mol"].drop_duplicates().iloc[[0, 5, 17]].tolist():
        g = rows[rows["mol"] == m]
        q = data.query_rows(index[m], frag.MAX_SPEC)
        got = scorer.score([frag.pieces(s, True) for s in g["smiles"]], frag.spectra_of(data, q), data.row_energy[q], data.row_inst[q])
        assert np.allclose(got, g["s"].to_numpy(), atol=1e-5, equal_nan=True)
    # the same on one core, and without the judge
    frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "rank1", procs=1, sim=tmp / "s" / "sim_fold.pt")
    alone = pd.read_parquet(tmp / "rank1" / "frag_rows.parquet")
    assert "x" not in alone.columns
    pd.testing.assert_frame_equal(alone, rows.drop(columns="x"), check_exact=False, atol=1e-5)
    # the spectra of this world are made of the molecules' pieces: the answer's predicted spectrum fits better than the others'
    a = chain["frag"]["sim"]["answer"]
    assert a["molecules"] > 20 and a["answer_percentile"] < 0.4

    # ---- the table and the rankers
    assert set(table.SIM) <= set(t.columns) and table.features("K", t.columns) == table.FEATURES["K"] + table.FRAG + table.FEAS + table.JUDGE + table.SIM
    assert table.features("P", t.columns, without=("sim",)) == table.FEATURES["P"] + table.FRAG + table.FEAS + table.JUDGE
    assert table.features("P", t.columns, without=("judge", "sim")) == table.FEATURES["P"] + table.FRAG + table.FEAS
    assert table.features("K", ph["table"].columns) == table.FEATURES["K"] + table.FRAG + table.FEAS                 # a table without either
    assert dict(zip(table.SIM, table.monotone(table.SIM))) == {"s": 1, "s_z": 1}
    per = t.dropna(subset=["s"]).groupby(["mol", "smiles"])["s"].nunique()
    assert per.max() == 1 and t["s"].notna().mean() > 0.95
    g = t[t["gid"] == t["gid"].iloc[0]]
    if g["s"].notna().sum() > 1 and g["s"].std(ddof=0) > 1e-6:
        assert np.allclose(g["s_z"], (g["s"] - g["s"].mean()) / g["s"].std(ddof=0), atol=1e-4)
    j = t.attrs["info"]["sim"]
    assert j["with_value"] > 0.95 and set(j["sets"]) == {"s", "frag_pars", "logit"}
    assert all(d["first"] > d["chance"] + 0.1 for d in j["sets"]["s"].values())
    assert j["sets"]["frag_pars"] == t.attrs["info"]["frag"]["sets"] and "judge" in t.attrs["info"]
    assert any(line.startswith("ZTABLE simulator") for line in table.lines(t.attrs["info"]))
    assert res["optional"] == ["frag", "feas", "judge", "sim"] and res["features"]["K"] == table.features("K", t.columns)
    assert {"ranker K and P", "ranker without frag", "ranker without judge", "ranker without sim"} <= set(res["variants"])


def test_a_query_file_gets_the_simulators_score(simulated, chain):
    from casmi26.zero import infer

    ph, tmp, pack = simulated["ph"], simulated["tmp"], chain["pack"]
    out = tmp / "main" / "submission.csv"
    info = infer.run(ph["test"], pack, out, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["sim"]["copy"] == "fold" and info["sim"]["with_value"] > 0.95
    assert info["judge"]["with_value"] > 0.95
    assert any("the simulator" in line and "the judge" in line for line in infer.lines(info) if line.startswith("ZINFER fragments"))
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = chain["table"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100
    assert np.allclose(both["s"], both["s_q"], atol=1e-4, equal_nan=True) and np.allclose(both["s_z"], both["s_z_q"], atol=2e-3, equal_nan=True)
    assert np.allclose(both["x"], both["x_q"], atol=1e-3, equal_nan=True) and np.allclose(both["frag_pars"], both["frag_pars_q"], atol=1e-6, equal_nan=True)
    assert set(json.loads((pack / "rank.json").read_text())["features"]["K"]) <= set(got.columns)
    assert pd.read_csv(out)["molecule_id"].tolist() == ph["asked"]
    # one core gives the same list
    again = infer.run(ph["test"], pack, tmp / "one" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
    assert again["sim"] == info["sim"] and pd.read_csv(tmp / "one" / "submission.csv").equals(pd.read_csv(out))

    # ---- a pack whose rankers read the simulator and that lacks its checkpoint: the run stops, or says what it does instead
    bare = tmp / "pack_bare"
    shutil.copytree(pack, bare)
    (bare / "sim_all.pt").unlink()
    with pytest.raises(FileNotFoundError):
        infer.run(ph["test"], bare, tmp / "bare" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, device="cpu")
    soft = infer.run(ph["test"], bare, tmp / "bare" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="stage", device="cpu")
    assert soft["fallbacks"] == ["the simulator"] and soft["molecules"] == len(ph["asked"])
    lost = pd.read_parquet(tmp / "bare" / "zinfer_candidates.parquet")
    assert lost["s"].isna().all() and lost["s_z"].isna().all() and lost["frag_pars"].notna().mean() > 0.95 and lost["x"].notna().mean() > 0.95
    assert any("NO simulator" in line for line in infer.lines(soft))

    # ---- the packs of before do not ask for it
    old = infer.run(ph["test"], ph["pack"], tmp / "old" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
    assert "sim" not in old and "s" not in pd.read_parquet(tmp / "old" / "zinfer_candidates.parquet").columns and "fragments" in old


# ---- several simulators on the same candidates ----------------------------------------------------------
def test_several_simulators_are_compared_on_the_same_candidates(simulated, chain):
    """The bench reads simulators by name, the pieces cut once; the table makes s of the ones it is told to read and
    holds what they say beyond their mean; the rankers say what those columns are worth."""
    from casmi26.zero import rank, table

    ph, jd, w, tmp = simulated["ph"], simulated["jd"], simulated["w"], simulated["tmp"]
    out, lanes = tmp / "rank_sims", ph["tmp"] / "bench"
    sims = (f"fold={tmp / 's' / 'sim_fold.pt'}", f"every={tmp / 's' / 'sim_all.pt'}")
    info = frag.run(w["cache"], w["folds"], lanes, out, procs=2, judge=jd["tmp"] / "x" / "judge_fold.pt", sims=sims)
    rows, one = pd.read_parquet(out / "frag_rows.parquet"), pd.read_parquet(chain["out"] / "frag_rows.parquet")
    names = [f"sim_{n}{s}" for n in ("fold", "every") for s in sim.STATS]
    assert list(rows.columns)[-8:] == names and "s" not in rows.columns and all(rows[c].dtype == np.float32 for c in names)
    pd.testing.assert_frame_equal(rows.drop(columns=names), one.drop(columns="s"))               # nothing else changes
    assert np.allclose(rows["sim_fold"], one["s"], atol=1e-5, equal_nan=True)                    # a simulator's mean is the s of its own job
    v = rows.dropna(subset=["sim_fold"])
    assert len(v) > 0.95 * len(rows) and (v["sim_fold_max"] >= v["sim_fold"] - 1e-6).all() and (v["sim_fold_min"] <= v["sim_fold"] + 1e-6).all()
    assert (v["sim_fold_w"] <= v["sim_fold_max"] + 1e-6).all() and (v["sim_fold_w"] >= v["sim_fold_min"] - 1e-6).all()
    assert (v["sim_fold_max"] > v["sim_fold_min"] + 1e-4).mean() > 0.3                            # queries of several spectra
    assert not np.allclose(v["sim_fold"], v["sim_every"], atol=1e-4)                             # two models, two opinions
    assert set(info["sims"]) == {"fold", "every"} and info["sims"]["fold"]["copy"] == "fold" and info["sims"]["every"]["copy"] == "all"
    assert abs(info["sims"]["fold"]["answer"]["answer_percentile"] - chain["frag"]["sim"]["answer"]["answer_percentile"]) < 2e-3
    said = frag.lines(info)
    assert sum(x.startswith("ZFRAG simulator fold ") for x in said) == 1 and sum(x.startswith("ZFRAG simulators together") for x in said) == 1
    # the module's own numbers, molecule by molecule, and one core gives what two give
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    scorers = [sim.Scorer(tmp / "s" / "sim_fold.pt"), sim.Scorer(tmp / "s" / "sim_all.pt")]
    for m in rows["mol"].drop_duplicates().iloc[[1, 9]].tolist():
        g = rows[rows["mol"] == m]
        q = data.query_rows(index[m], frag.MAX_SPEC)
        frs = [frag.pieces(s, True) for s in g["smiles"]]
        cos, weight = sim.cos_table([sc.model for sc in scorers], [sim.struct(f) for f in frs], frag.spectra_of(data, q), data.row_energy[q],
                                    data.row_inst[q], torch.device("cpu"), batch=3)
        assert cos.shape[:2] == (2, len(g)) and len(weight) == cos.shape[2] <= len(q) and (weight > 0).all()
        st = sim.spectrum_stats(cos, weight)
        assert np.allclose(st[0, :, 0], scorers[0].score(frs, frag.spectra_of(data, q), data.row_energy[q], data.row_inst[q]), atol=1e-5, equal_nan=True)
        assert np.allclose(np.concatenate(list(st), 1), g[names].to_numpy(), atol=1e-5, equal_nan=True)
        if cos.shape[2]:
            assert np.allclose(st[1, :, 3], (cos[1] * weight / weight.sum()).sum(1), atol=1e-6, equal_nan=True)
    assert np.isnan(sim.spectrum_stats(np.zeros((2, 3, 0), np.float32), np.zeros(0))).all()
    frag.run(w["cache"], w["folds"], lanes, tmp / "rank_sims1", procs=1, limit=12, sims=sims[:1])
    few = pd.read_parquet(tmp / "rank_sims1" / "frag_rows.parquet")
    same = rows[rows["mol"].isin(set(few["mol"]))].reset_index(drop=True)
    assert few["mol"].nunique() == 12 and "x" not in few.columns and np.allclose(few["sim_fold_w"], same["sim_fold_w"], atol=1e-5, equal_nan=True)
    with pytest.raises(ValueError, match="named twice"):
        frag.sim_names(["a=x.pt", "a=y.pt"])
    with pytest.raises(ValueError, match="NAME=CHECKPOINT"):
        frag.sim_names(["a-b=x.pt"])

    # the table: one simulator by name gives the table of its own job, and the columns that come with it
    t0 = chain["table"]
    t1 = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], out / "fold", frag=out, sims=["fold"])
    pd.testing.assert_frame_equal(t1[list(t0.columns)], t0, check_exact=False, atol=2e-4)
    assert [c for c in t1.columns if c not in t0.columns] == ["s_max", "s_min", "s_w", "s_gap", "s_lr"] and t1.attrs["info"]["sim"]["simulators"] == ["fold"]
    feats = table.features("K", t1.columns)
    assert feats[-5:] == table.SIM2 and "s_dis" not in feats and table.features("K", t1.columns, without=("sim2",)) == table.features("K", t0.columns)
    best = t1.groupby("gid")["s"].transform("max")
    assert np.allclose(t1["s_gap"], t1["s"] - best, atol=1e-6, equal_nan=True) and (t1["s_gap"].dropna() <= 1e-7).all()
    lead = t1[(t1["s"] == best) & t1["s"].notna()]
    assert (lead.groupby("gid")["s_lr"].min() == 0).all() and (t1["s_lr"].dropna() >= 0).all() and (t1["s_lr"].isna() == t1["s"].isna()).all()
    assert any("ZTABLE simulator (fold):" in x for x in table.lines(t1.attrs["info"]))
    # two simulators: s is the mean of their cosines, s_dis how far apart they are
    t2 = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], out / "both", frag=out, sims=["fold", "every"])
    fr = rows.drop_duplicates(["mol", "smiles"]).set_index(["mol", "smiles"])
    got = fr.loc[pd.MultiIndex.from_frame(t2[["mol", "smiles"]]), ["sim_fold", "sim_every"]].to_numpy(np.float64)
    assert np.allclose(t2["s"], got.mean(1), atol=1e-6, equal_nan=True) and np.allclose(t2["s_dis"], np.abs(got[:, 0] - got[:, 1]) / 2, atol=1e-6, equal_nan=True)
    feats = table.features("P", t2.columns)
    mono = dict(zip(feats, table.monotone(feats)))
    assert mono["s_max"] == mono["s_min"] == mono["s_w"] == mono["s_gap"] == 1 and mono["s_lr"] == -1 and mono["s_dis"] == 0
    assert any("ZTABLE simulator (fold + every):" in x for x in table.lines(t2.attrs["info"]))
    with pytest.raises(ValueError, match="no simulator other"):
        table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], frag=out, sims=["other"])
    with pytest.raises(ValueError, match="needs --frag"):
        table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], sims=["fold"])
    # the rankers read the new groups, and leave each out once
    res = rank.run(out / "both", w["folds"], lanes, out / "both", procs=2, rounds=30)
    assert {"ranker K and P", "ranker without sim", "ranker without sim2", "ranker without sdis"} <= set(res["variants"])
    # a table of the job that ran one simulator alone holds none of this
    assert not set(table.SIM2 + table.SDIS) & set(t0.columns)
