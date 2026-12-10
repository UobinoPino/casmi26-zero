"""The options of the simulator S2 (casmi26.zero.sim: --f-max, --h-lo and --h-hi, --losses, --depth3, --ppm, --late).

What must hold: with none of them a run is the simulator of before (the same cut, the same folder of structures, the
same network); each option gives exactly the ions it says, checked ion by ion against a slow count; a third cleavage
only adds pieces, and only to small structures; a checkpoint carries its options, so the bench and a query file cut
and match as it was trained, next to a simulator of before in the same job.

A second phase (the plan's S3: --init, --contrast, --only-inst) starts from a trained simulator and keeps its network
and its cut. What must hold: the fold copy is shown no blocked negative and only the kinds asked; a contrastive batch
shows every spectrum all the structures of its molecule, and the loss is the answer among them; the step kept is the
one that judges best on the margin, never one whose cosine fell more than the allowance under the start's, and the
start itself when no step does better (the all copy is then the simulator the phase began from).
"""
import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26 import fragtree
from casmi26.zero import frag, sim
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN
from test_zero_sim import CFG, MORPHINE, PEPTIDE, POS, RUTIN, chain, simulated  # noqa: F401  (the world, and the simulator of before)

S2 = replace(CFG, f_max=300, h_hi=4, losses=3, depth3=40, ppm=20.0, late=1)
H = fragtree.EL_INDEX["H"]


# ---- as it stands, nothing changes --------------------------------------------------------------------------
def test_with_no_option_it_is_the_simulator_of_before(tmp_path):
    base = sim.Config()
    assert sim.cut_of(base) == sim.CUT and sim.cut_text(base) == "" and sim.variants_of(base) == sim.N_SHIFT
    assert np.array_equal(sim.shifts_of(base), sim.SHIFTS) and sim.file_cut(base) == sim.CUT
    folder = tmp_path / "structs"
    assert sim.cut_dir(folder, base) == folder
    # the hydrogens, the losses, the tolerance and the last layer are applied to the same file of structures
    assert sim.cut_dir(folder, sim.Config(losses=4, ppm=10.0, h_lo=-4, h_hi=5, late=1)) == folder
    more, third = sim.cut_dir(folder, sim.Config(f_max=384)), sim.cut_dir(folder, sim.Config(depth3=64))
    assert len({folder, more, third}) == 3 and more.parent == third.parent == folder.parent and more.name.startswith("structs-")
    assert sim.cut_dir(folder, sim.Config(f_max=384, losses=2)) == more
    cut = sim.cut_of(sim.Config(f_max=384, losses=4, depth3=128, ppm=10.0, h_lo=-3))
    assert cut == {**sim.CUT, "f_max": 384, "shifts": [-3, -2, -1, 0, 1, 2, 3], "losses": 4, "depth3": 128, "ppm": 10.0}
    text = sim.cut_text(sim.Config(f_max=384, losses=2, depth3=128, ppm=10.0, late=1, h_lo=-3))
    for words in ("384 pieces", "hydrogens -3 to +3", "losses H2O, NH3", "a third cleavage under 128 pieces", "10 ppm", "last layer"):
        assert words in text
    for bad in ({"h_lo": 1}, {"h_hi": -1}, {"losses": len(sim.LOSSES) + 1}, {"f_max": 0}, {"ppm": -1.0}):
        with pytest.raises(ValueError, match="cannot be cut"):
            sim.Config(**bad)
    # the losses are what their names say
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi26.zero import smeasure

    written = {"H2O": "O", "NH3": "N", "CO": "[C-]#[O+]", "CO2": "O=C=O", "CH2O": "C=O", "CH4O": "CO", "C2H2O": "C=C=O", "CH2O2": "OC=O"}
    assert [name for name, _ in sim.LOSSES] == list(smeasure.LOSSES)                   # the losses the measures looked at, in their order
    for (name, atoms), row in zip(sim.LOSSES, sim.LOSS_COMP):
        assert {fragtree.ELEMENTS[j]: int(n) for j, n in enumerate(row) if n} == atoms
        assert abs(row @ fragtree.EL_MASS - Descriptors.ExactMolWt(Chem.MolFromSmiles(written[name]))) < 1e-4, name
        assert abs(row @ fragtree.EL_MASS - smeasure.LOSSES[name]) < 1e-4, name
    # the network: the same as before with no option; one more output for every ion a piece can give; the conditions next to the piece
    small = replace(CFG, dc=16)
    keys = lambda cfg: {k: tuple(v.shape) for k, v in sim.build_model(cfg).state_dict().items()}  # noqa: E731
    k0 = keys(small)
    assert k0["head.2.weight"] == (sim.N_TYPE * sim.N_SHIFT, small.head) and k0["head.0.weight"] == (small.head, small.d)
    k1 = keys(replace(small, losses=3, h_hi=4))
    assert k1["head.2.weight"] == (sim.N_TYPE * 4 * 7, small.head) and {k: v for k, v in k1.items() if not k.startswith("head.2")} == \
        {k: v for k, v in k0.items() if not k.startswith("head.2")}
    k2 = keys(replace(small, late=1))
    assert k2["head.0.weight"] == (small.head, small.d + small.dc) and set(k2) == set(k0)
    assert keys(replace(small, f_max=384, depth3=64, ppm=10.0)) == k0


# ---- the ions of a piece ------------------------------------------------------------------------------------
def slow_ions(st: sim.Struct, cfg: sim.Config) -> tuple:
    """([pieces, 1 + losses, shifts] can the piece give this ion, its neutral mass, its species): counted one at a time."""
    n = len(st.atom)
    comp = np.zeros((n, sim.NE))
    comp[np.arange(n), st.atom[:, 0]] = 1
    comp[:, H] += st.hyd
    shifts = list(range(cfg.h_lo, cfg.h_hi + 1))
    can = np.zeros((len(st.mask), 1 + cfg.losses, len(shifts)), bool)
    mass = np.zeros(can.shape)
    species = np.empty(can.shape, dtype=object)
    for i, row in enumerate(st.mask):
        piece = comp[row].sum(0)
        for v in range(1 + cfg.losses):
            left = piece - (sim.LOSS_COMP[v - 1] if v else 0)
            if v and ((left < 0).any() or left @ fragtree.EL_MASS < fragtree.MIN_FRAGMENT_MASS):
                continue
            for k, s in enumerate(shifts):
                if left[H] + s < 0:
                    continue
                can[i, v, k] = True
                mass[i, v, k] = left @ fragtree.EL_MASS + s * fragtree.H
                heavy = tuple(int(round(x)) for j, x in enumerate(left) if j != H)
                species[i, v, k] = (heavy, int(round(left[H])) + s)
    return can, mass, species


def test_a_piece_gives_the_ions_its_options_say():
    for smiles in (RUTIN, PEPTIDE, MORPHINE, ASPIRIN):
        for cfg in (sim.Config(losses=8), sim.Config(h_lo=-4, h_hi=5), sim.Config(losses=3, h_lo=-3, h_hi=4, f_max=120), sim.Config()):
            st = sim.struct_of(smiles, cfg)
            ex = sim.expand(st, cfg)
            can, mass, species = slow_ions(st, cfg)
            entry = ex["entry"].reshape(can.shape)
            assert ex["entry"].shape == (len(st.mask), sim.variants_of(cfg)) and len(st.mask) <= cfg.f_max
            assert np.array_equal(entry >= 0, can), (smiles, cfg.losses)
            assert np.allclose(ex["sp_mass"][entry[can]], mass[can], atol=1e-9)
            # one species, one predicted peak: the same heavy atoms and hydrogens, whatever piece and loss they come from
            seen: dict = {}
            for e, key in zip(entry[can], species[can]):
                assert seen.setdefault(key, int(e)) == int(e)
            assert len(set(seen.values())) == len(seen) == len(ex["sp_mass"]) and set(seen.values()) == set(range(len(seen)))
            # the pieces themselves are read as before
            base = sim.expand(st)
            for name in ("depth", "num", "in_f", "in_a", "cut_f", "cut_in", "cut_out", "mass"):
                assert np.array_equal(ex[name], base[name]), name
            ions0 = set(np.round(base["sp_mass"], 6))
            if cfg.h_lo <= -2 and cfg.h_hi >= 3:
                assert ions0 <= set(np.round(ex["sp_mass"], 6))                # the ions of before are still there
            if cfg.losses or (cfg.h_lo, cfg.h_hi) != (-2, 3):
                assert len(ex["sp_mass"]) > len(base["sp_mass"])
    # a piece cannot lose what it does not hold: no water from a piece without oxygen, no ammonia without nitrogen
    cfg = sim.Config(losses=8)
    st = sim.struct_of(PEPTIDE, cfg)
    ex = sim.expand(st, cfg)
    entry = ex["entry"].reshape(len(st.mask), 9, sim.N_SHIFT)
    comp = np.zeros((len(st.atom), sim.NE))
    comp[np.arange(len(st.atom)), st.atom[:, 0]] = 1
    piece = st.mask.astype(float) @ comp
    no_o, no_n = piece[:, fragtree.EL_INDEX["O"]] == 0, piece[:, fragtree.EL_INDEX["N"]] == 0
    assert no_o.any() and no_n.any() and (~no_o).any()
    assert (entry[no_o][:, [1, 3, 4, 5, 6, 7, 8]] == -1).all() and (entry[no_n][:, 2] == -1).all() and (entry[~no_o & (ex["mass"] > 80), 1] >= 0).any()
    # a batch of structures of different sizes: every entry points at its own structure's ion, or at none
    exs = [sim.expand(sim.struct_of(s, cfg), cfg) for s in (ASPIRIN, PEPTIDE)]
    sb, um = sim.collate_structs(exs)
    fm = sb["f_valid"].shape[1]
    ent = sb["ent"].reshape(2, fm, sim.N_TYPE, sim.variants_of(cfg))
    for i, e in enumerate(exs):
        f = len(e["depth"])
        for t in range(sim.N_TYPE):
            assert np.array_equal(ent[i, :f, t], np.where(e["entry"] >= 0, t * um + e["entry"], sim.N_TYPE * um))
        assert (ent[i, f:] == sim.N_TYPE * um).all()


# ---- a third cleavage for small structures ------------------------------------------------------------------
def test_small_structures_are_cut_a_third_time():
    def rows(mask):
        return {r.tobytes() for r in mask}

    for smiles in (ASPIRIN, MORPHINE, PEPTIDE):
        two = frag.pieces(smiles, True)
        cfg = sim.Config(depth3=len(two) + 1, f_max=100_000)
        st2, st3 = sim.struct_of(smiles), sim.struct_of(smiles, cfg)
        three = sim.pieces_for(smiles, cfg)
        assert len(three) >= len(two) and three.depth.max() <= 3
        assert rows(sim.struct(two, cfg).mask) <= rows(st3.mask)                       # the third cleavage only adds
        shallow = three.depth <= 2
        assert int(shallow.sum()) == len(two) and np.allclose(np.sort(three.mass[shallow]), np.sort(two.mass))
        ex = sim.expand(st3, cfg)
        assert (np.diff(ex["depth"]) >= 0).all() and np.array_equal(ex["depth"][: len(two)], sim.expand(sim.struct(two, cfg))["depth"])
        if len(three) > len(two):
            assert ex["depth"].max() == 3 and len(st3.mask) > len(st2.mask) == min(len(two), sim.F_MAX)
        # a structure with as many pieces as the option asks, or more, is left as it is
        same = sim.pieces_for(smiles, sim.Config(depth3=len(two)))
        assert same is two and sim.pieces_for(smiles, sim.Config()) is two and sim.pieces_for(smiles, None, two) is two
    assert len(sim.pieces_for(ASPIRIN, sim.Config(depth3=10_000))) > len(frag.pieces(ASPIRIN, True))    # aspirin has pieces of three cleavages
    # the cap keeps the shallowest: no piece of three cleavages takes the place of one of two
    two = frag.pieces(PEPTIDE, True)
    cfg = sim.Config(depth3=len(two) + 1, f_max=len(two) - 5)
    capped = sim.struct_of(PEPTIDE, cfg)
    assert len(capped.mask) == len(two) - 5 and sim.expand(capped, cfg)["depth"].max() <= 2 and rows(capped.mask) <= rows(sim.struct(two, sim.Config(f_max=10_000)).mask)
    for bad in ("not a structure", None, "[Xe]"):
        assert sim.struct_of(bad, sim.Config(depth3=50)) is None and not len(sim.pieces_for(bad, sim.Config(depth3=50)))


# ---- the tolerance that follows the mass --------------------------------------------------------------------
def test_light_peaks_are_matched_more_tightly():
    peaks = np.array([100.0030, 300.0029, 800.0045, 1200.0045])
    ions = np.array([100.0, 300.0, 800.0, 1200.0])
    none = sim.UNMATCHED
    assert np.array_equal(sim.match(ions, peaks), [0, 1, 2, 3])                        # 0.005 Da everywhere
    assert np.array_equal(sim.match(ions, peaks, 10.0), [none, 1, 2, 3])              # 10 ppm: 0.001 at 100, 0.003 at 300, 0.005 from 500 up
    assert np.array_equal(sim.match(ions, peaks, 5.0), [none, none, none, 3])         # 5 ppm: 0.004 at 800, 0.005 from 1000 up
    assert np.array_equal(sim.match(ions + 0.0009, peaks + 0.0009 - np.array([0.0021, 0, 0, 0]), 10.0), [0, 1, 2, 3])
    assert np.array_equal(sim.match(np.array([800.0]), np.array([800.0055]), 10.0), [sim.UNMATCHED])     # never more than 0.005
    # through a batch: fewer ions fall on a peak, never more, and the cosine a perfect simulator would reach says so
    rng = np.random.default_rng(3)
    st = sim.struct_of(RUTIN)
    ex = sim.expand(st)
    whole = float(ex["mass"].max())
    ions = np.sort(rng.choice(ex["sp_mass"], 40, replace=False)) + sim.fragtree.ion_offsets(1, "[M+H]+")[0]
    mz = np.sort(ions + rng.uniform(-0.0045, 0.0045, len(ions)))
    pmz, sq = sim.peaks_of(mz, np.ones(len(mz)), whole + 1.00728)
    reach = {}
    for ppm in (0.0, 10.0, 3.0):
        cfg = sim.Config(ppm=ppm)
        s = sim.slots(ex, pmz, POS, whole + 1.00728, cfg)
        reach[ppm] = sim.collate_pairs([ex], [(0, pmz, sq, POS, whole + 1.00728, 30.0, 0)], len(ex["sp_mass"]), cfg)["reach"][0]
        hit = s >= 0
        assert (np.abs(pmz[s[hit]] - (np.r_[ex["sp_mass"], ex["sp_mass"]][hit] + 1.007276)) <= (min(0.005, 2000 * ppm * 1e-6) if ppm else 0.005) + 1e-6).all()
    assert reach[0.0] > reach[10.0] > reach[3.0] > 0


# ---- the conditions in the last layer -----------------------------------------------------------------------
def test_the_last_layer_reads_the_conditions():
    exs = [sim.expand(sim.struct_of(s)) for s in (ASPIRIN, MORPHINE)]
    sb, um = sim.collate_structs(exs)
    rng = np.random.default_rng(0)
    pairs = []
    for j, e in enumerate(exs):
        mz = np.sort(rng.choice(e["sp_mass"], 12, replace=False)) + 1.007276
        sq = np.sqrt(rng.uniform(0.1, 1, len(mz))).astype(np.float32)
        for energy, inst in ((10.0, 0), (60.0, 0), (10.0, 1)):                         # one spectrum, asked under three conditions
            pairs.append((j, mz, sq, POS, 500.0, energy, inst))
    b = sim.to_torch({**sb, **sim.collate_pairs(exs, pairs, um)})
    small = replace(CFG, dropout=0.0)
    cos = {}
    for late in (0, 1):
        torch.manual_seed(0)
        model = sim.build_model(replace(small, late=late)).eval()
        with torch.no_grad():
            cos[late] = sim.run_model(model, b).numpy().reshape(2, 3)
    # a network that has learnt nothing: before, the conditions change nothing yet (their weights start at zero); read by the last layer, they do
    assert np.allclose(cos[0][:, 0], cos[0][:, 1], atol=1e-6) and np.allclose(cos[0][:, 0], cos[0][:, 2], atol=1e-6)
    assert np.abs(cos[1][:, 0] - cos[1][:, 1]).max() > 1e-5 and np.abs(cos[1][:, 0] - cos[1][:, 2]).max() > 1e-5


# ---- a simulator of the options, trained and at work ----------------------------------------------------------
@pytest.fixture(scope="module")
def second(simulated):  # noqa: F811
    """The simulator S2 on the world of the tests, next to the one of before: its structures in a folder of their own."""
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    before = (tmp / "s" / "structs" / "sim_structs.json").read_text()
    kw = dict(structs=tmp / "s" / "structs", minutes=0, workers=0, cfg=S2, device="cpu", log_every=100)
    fold = sim.train(w["cache"], w["folds"], tmp / "s2", "fold", neg=jd["tmp"] / "mine", steps=150, eval_minutes=1e9, select=50, rank_select=30, **kw)
    every = sim.train(w["cache"], w["folds"], tmp / "s2", "all", **kw)
    return {"fold": fold, "all": every, "before": before, "out": tmp / "s2"}


def test_a_simulator_of_the_options_trains_next_to_the_one_of_before(simulated, second, capsys):  # noqa: F811
    w, tmp = simulated["w"], simulated["tmp"]
    data = Data(w["cache"])
    base_dir = tmp / "s" / "structs"
    own = sim.cut_dir(base_dir, S2)
    assert own != base_dir and own.parent == base_dir.parent and (own / "sim_structs.npz").exists()
    assert (base_dir / "sim_structs.json").read_text() == second["before"]             # the structures of before are not touched
    note = json.loads((own / "sim_structs.json").read_text())
    assert note["signature"]["cut"] == sim.file_cut(S2) == {**sim.CUT, "f_max": 300, "depth3": 40} and second["fold"]["structs"] == note
    st, st0 = sim.Structs(base_dir, data, S2), sim.Structs(base_dir, data)
    assert np.array_equal(st.has(), st0.has()) and (st.pieces >= st0.pieces).all() and (st.pieces > st0.pieces).any() and st.pieces.max() <= 300
    truth = sim.truths(w["folds"])
    names = data.mols["mol"].to_numpy(dtype=object)
    for i in (0, 7, len(names) - 1):
        got, want = st.get(i), sim.struct_of(truth[names[i]], S2)
        assert all(np.array_equal(getattr(got, k), getattr(want, k)) for k in ("atom", "hyd", "bond", "bond_feat", "mask"))
    with pytest.raises(ValueError, match="cut as"):
        sim.Structs(own, data)                                                         # a folder is read with the cut it was written with
    # the same file serves another choice of hydrogens, losses and tolerance
    capsys.readouterr()
    assert sim.structures(w["folds"], base_dir, procs=1, cfg=replace(S2, losses=8, h_lo=-4, ppm=0.0, late=0)) == note and "kept" in capsys.readouterr().out
    # more ions can only reach more of a spectrum (the tolerance apart)
    mols = np.flatnonzero(st.has() & (np.diff(data.mol_off) > 0))[:40]
    wide = replace(S2, ppm=0.0)
    reach = [np.concatenate([sim.make_batch([s.get(int(m))], [data.query_rows(int(m), 3)], data, cfg)["reach"] for m in mols])
             for s, cfg in ((st0, CFG), (st, wide), (st, S2))]                           # molecule by molecule, the same spectra
    assert (reach[1] >= reach[0] - 1e-6).all() and reach[1].mean() > reach[0].mean() and (reach[2] <= reach[1] + 1e-6).all()
    # the two copies, and what the checkpoint says of itself
    fold, every = second["fold"], second["all"]
    assert fold["cfg"]["losses"] == 3 and fold["best"]["eval"]["pairs"] > 0 and fold["best"]["rank"]["molecules"] > 0 and every["steps"] == fold["best"]["step"]
    state = torch.load(second["out"] / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert state["cut"] == sim.cut_of(S2) and state["cfg"]["late"] == 1 and state["model"]["head.2.weight"].shape[0] == sim.N_TYPE * sim.variants_of(S2)
    sc, sc0 = sim.Scorer(second["out"] / "sim_fold.pt"), sim.Scorer(tmp / "s" / "sim_fold.pt")
    assert sc.cfg == S2 and sc.cut != sc0.cut and "options" not in sc0.note and sc0.cfg.f_max == sim.F_MAX
    for words in ("300 pieces", "hydrogens -2 to +4", "losses H2O, NH3, CO", "a third cleavage under 40 pieces", "20 ppm", "last layer"):
        assert words in sc.note["options"]
    old = torch.load(tmp / "s" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert old["cut"] == sim.CUT
    # a checkpoint whose note of the cut is not its configuration's is not read
    bad = tmp / "bad_cut.pt"
    torch.save({**state, "cut": sim.CUT}, bad)
    with pytest.raises(ValueError, match="cut"):
        sim.Scorer(bad)
    # scoring: the candidates are cut as the checkpoint was trained, so their structures are asked for
    smiles = [truth[names[i]] for i in (0, 7, 20)] + ["not a structure"]
    frs = [frag.pieces(s, True) for s in smiles]
    q = data.query_rows(0, frag.MAX_SPEC)
    spectra = frag.spectra_of(data, q)
    with pytest.raises(ValueError, match="smiles="):
        sc.score(frs, spectra, data.row_energy[q], data.row_inst[q])
    got = sc.score(frs, spectra, data.row_energy[q], data.row_inst[q], smiles=smiles)
    want = sim.score_structs(sc.model, [sim.struct_of(s, S2) for s in smiles], spectra, data.row_energy[q], data.row_inst[q], torch.device("cpu"))
    assert np.allclose(got, want, atol=1e-6, equal_nan=True) and np.isnan(got[-1]) and np.isfinite(got[:-1]).all()
    assert np.allclose(sc0.score(frs, spectra, data.row_energy[q], data.row_inst[q], smiles=smiles),
                       sc0.score(frs, spectra, data.row_energy[q], data.row_inst[q]), atol=0, equal_nan=True)
    # two scorers cut differently in one call: each as alone; models cut differently are not expanded together
    cos, weight = sim.cos_scorers([sc0, sc, sc0], frs, smiles, spectra, data.row_energy[q], data.row_inst[q])
    assert cos.shape[:2] == (3, 4) and np.array_equal(cos[0], cos[2], equal_nan=True)
    assert np.allclose(sim.spectrum_stats(cos, weight)[1, :, 0], got, atol=1e-6, equal_nan=True)
    assert np.allclose(sim.spectrum_stats(cos, weight)[0, :, 0], sc0.score(frs, spectra, data.row_energy[q], data.row_inst[q]), atol=1e-6, equal_nan=True)
    with pytest.raises(ValueError, match="alike"):
        sim.cos_table([sc0.model, sc.model], sc0.structs(frs), spectra, data.row_energy[q], data.row_inst[q], torch.device("cpu"))


def test_the_command_line_takes_the_options(simulated, tmp_path, capsys):  # noqa: F811
    w = simulated["w"]
    # `structures` is given a whole recipe: it reads how the recipe cuts and leaves the rest
    sim.cli(["structures", "--folds", str(w["folds"]), "--out", str(tmp_path / "structs"), "--limit", "30", "--f-max", "300", "--depth3", "40",
             "--losses", "3", "--ppm", "20", "--late", "1", "--dg", "32", "--seed", "1"])
    own = sim.cut_dir(tmp_path / "structs", S2)
    assert json.loads((own / "sim_structs.json").read_text())["molecules"] == 30 and not (tmp_path / "structs").exists()
    assert "a third cleavage under 40 pieces" in capsys.readouterr().out
    sim.cli(["structures", "--folds", str(w["folds"]), "--out", str(tmp_path / "structs"), "--limit", "30", "--losses", "2", "--d", "64"])
    assert (tmp_path / "structs" / "sim_structs.json").exists()                          # losses alone: the structures of before
    with pytest.raises(SystemExit):
        sim.cli(["train", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp_path / "t"), "--bogus", "1"])
    sim.cli(["train", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp_path / "t"), "--structs", str(tmp_path / "structs"),
             "--limit", "30", "--steps", "3", "--workers", "0", "--device", "cpu", "--select", "5", "--dg", "16", "--gnn-layers", "1", "--d", "16",
             "--layers", "1", "--heads", "2", "--ff", "32", "--head", "16", "--batch", "4", "--f-max", "300", "--depth3", "40", "--losses", "2",
             "--h-lo", "-3", "--ppm", "15", "--late", "1"])
    state = torch.load(tmp_path / "t" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert state["cut"] == {**sim.CUT, "f_max": 300, "depth3": 40, "losses": 2, "ppm": 15.0, "shifts": [-3, -2, -1, 0, 1, 2, 3]} and state["cfg"]["late"] == 1


def test_the_bench_and_a_query_file_read_a_simulator_of_the_options(simulated, chain, second):  # noqa: F811
    from casmi26.zero import infer, table

    ph, jd, w, tmp = simulated["ph"], simulated["jd"], simulated["w"], simulated["tmp"]
    lanes, out = ph["tmp"] / "bench", tmp / "rank_s2"
    sims = (f"base={tmp / 's' / 'sim_fold.pt'}", f"s2={second['out'] / 'sim_fold.pt'}")
    info = frag.run(w["cache"], w["folds"], lanes, out, procs=2, judge=jd["tmp"] / "x" / "judge_fold.pt", sims=sims)
    rows, one = pd.read_parquet(out / "frag_rows.parquet"), pd.read_parquet(chain["out"] / "frag_rows.parquet")
    names = [f"sim_{n}{s}" for n in ("base", "s2") for s in sim.STATS]
    pd.testing.assert_frame_equal(rows.drop(columns=names), one.drop(columns="s"))               # nothing else of the job changes
    assert np.allclose(rows["sim_base"], one["s"], atol=1e-5, equal_nan=True)                    # the simulator of before, as in its own job
    alone = frag.run(w["cache"], w["folds"], lanes, tmp / "rank_s2_alone", procs=1, judge=jd["tmp"] / "x" / "judge_fold.pt", sim=second["out"] / "sim_fold.pt")
    solo = pd.read_parquet(tmp / "rank_s2_alone" / "frag_rows.parquet")
    assert np.allclose(rows["sim_s2"], solo["s"], atol=1e-5, equal_nan=True) and rows["sim_s2"].notna().mean() > 0.95
    assert not np.allclose(rows["sim_s2"].fillna(0), rows["sim_base"].fillna(0), atol=1e-3)
    assert "options" in info["sims"]["s2"] and "options" not in info["sims"]["base"] and "options" in alone["sim"]
    said = frag.lines(info)
    assert any(x.startswith("ZFRAG simulator s2 (fold copy, step") and "; 300 pieces, " in x and "): " in x for x in said)
    assert any(x.startswith("ZFRAG simulator base (fold copy, step") and "pieces" not in x.split("):")[0] for x in said)
    assert any(x.startswith("ZFRAG simulator (fold copy, step") and "losses H2O, NH3, CO" in x for x in frag.lines(alone))
    # the module's own numbers for one molecule
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    sc = sim.Scorer(second["out"] / "sim_fold.pt")
    m = rows["mol"].drop_duplicates().iloc[3]
    g = rows[rows["mol"] == m]
    q = data.query_rows(index[m], frag.MAX_SPEC)
    want = sim.score_structs(sc.model, [sim.struct_of(s, S2) for s in g["smiles"]], frag.spectra_of(data, q), data.row_energy[q], data.row_inst[q], torch.device("cpu"))
    assert np.allclose(g["sim_s2"].to_numpy(), want, atol=1e-5, equal_nan=True)
    # the table of the two together and of the new one alone
    t2 = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], out / "s2", frag=out, sims=["s2"])
    assert t2.attrs["info"]["sim"]["simulators"] == ["s2"] and np.isfinite(t2["s"]).mean() > 0.9
    both = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], out / "both", frag=out, sims=["base", "s2"])
    assert "s_dis" in both.columns and both["s_dis"].notna().mean() > 0.9

    # ---- a query file: the pack's simulator is the one of the options, the copy the bench used
    pack = tmp / "pack_s2"
    shutil.copytree(chain["pack"], pack)
    shutil.copy(second["out"] / "sim_fold.pt", pack / "sim_all.pt")
    sub = tmp / "main_s2" / "submission.csv"
    res = infer.run(ph["test"], pack, sub, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert res["fallbacks"] == [] and res["failed"] == [] and res["sim"]["with_value"] > 0.95 and "300 pieces" in res["sim"]["options"]
    got = pd.read_parquet(sub.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], tmp / "rank_s2_alone", frag=tmp / "rank_s2_alone")
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
    merged = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (merged["_merge"] == "both").all() and len(merged) == len(ref) == len(got) > 100
    assert np.allclose(merged["s"], merged["s_q"], atol=1e-4, equal_nan=True) and np.allclose(merged["x"], merged["x_q"], atol=1e-3, equal_nan=True)
    one_core = infer.run(ph["test"], pack, tmp / "one_s2" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
    assert one_core["sim"] == res["sim"] and (tmp / "one_s2" / "submission.csv").read_text() == sub.read_text()


# ---- the choice that wins goes into a pack ----------------------------------------------------------------------
def test_a_pack_gives_the_columns_of_a_table_of_several_simulators(simulated, chain, second):  # noqa: F811
    """A table made with --sims holds the mean of its simulators and what comes free with them: a pack of that table
    holds a checkpoint per simulator, and a query file gets the columns the bench gave."""
    from casmi26.zero import infer, rank, table

    ph, jd, w, tmp = simulated["ph"], simulated["jd"], simulated["w"], simulated["tmp"]
    lanes, out = ph["tmp"] / "bench", tmp / "rank_pick"
    ckpt = {"base": tmp / "s" / "sim_fold.pt", "s2": second["out"] / "sim_fold.pt"}          # the copies the bench reads, so that the two can be compared
    frag.run(w["cache"], w["folds"], lanes, out, procs=2, judge=jd["tmp"] / "x" / "judge_fold.pt", sims=tuple(f"{n}={p}" for n, p in ckpt.items()))
    packs = {}
    for choice, names in (("both", ["base", "s2"]), ("s2", ["s2"])):                           # two that cut differently; the new one alone
        ref = table.build(w["folds"], lanes, ph["tmp"] / "rank", w["cache"], out / choice, frag=out, sims=names)
        rank.run(out / choice, w["folds"], lanes, out / choice, procs=2, rounds=30)
        pack = packs[choice] = tmp / f"pack_pick_{choice}"
        shutil.copytree(chain["pack"], pack)
        for name in ("rank_K.txt", "rank_P.txt", "rank.json", "table.json"):
            shutil.copy(out / choice / name, pack / name)
        for k, n in enumerate(names):
            shutil.copy(ckpt[n], pack / ("sim_all.pt" if k == 0 else f"sim_all_{k + 1}.pt"))
        assert [p.name for p in infer.pack_sims(pack)] == ["sim_all.pt", "sim_all_2.pt"][: len(names)]
        sub = tmp / f"main_pick_{choice}" / "submission.csv"
        res = infer.run(ph["test"], pack, sub, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
        assert res["fallbacks"] == [] and res["failed"] == [] and res["sim"]["simulators"] == names and res["sim"]["with_value"] > 0.95
        assert len(res["sim"]["steps"]) == len(names) and "300 pieces" in res["sim"]["options"][-1]
        got = pd.read_parquet(sub.with_name("zinfer_candidates.parquet"))
        got["mol"] = got["molecule_id"]
        r = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
        merged = r.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
        assert (merged["_merge"] == "both").all() and len(merged) == len(r) == len(got) > 100
        made = ["s", "s_max", "s_min", "s_w", "s_gap", *(["s_dis"] if len(names) > 1 else [])]
        for c in made:
            assert np.allclose(merged[c], merged[f"{c}_q"], atol=1e-4, equal_nan=True), c
        assert np.allclose(merged["s_z"], merged["s_z_q"], atol=2e-3, equal_nan=True) and merged["s_max"].notna().mean() > 0.9
        assert np.isclose(merged["s_lr"], merged["s_lr_q"], atol=1e-6, equal_nan=True).mean() > 0.98    # a place may turn on the last digit of s
        assert ("s_dis" in got.columns) == (len(names) > 1) and set(table.SIM2) <= set(got.columns)
        feats = json.loads((pack / "rank.json").read_text())["features"]["K"]
        assert set(table.SIM2) <= set(feats) <= set(got.columns) and ("s_dis" in feats) == (len(names) > 1)
        line = next(x for x in infer.lines(res) if x.startswith("ZINFER fragments"))
        assert ("the simulators base + s2 (fold copies, steps " if len(names) > 1 else "the simulator s2 (fold copy, step ") in line and "the judge" in line
        one = infer.run(ph["test"], pack, tmp / f"one_pick_{choice}" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
        assert one["sim"] == res["sim"] and (tmp / f"one_pick_{choice}" / "submission.csv").read_text() == sub.read_text()
    # the mean of two is not the one alone: the pack of both really reads both
    a = pd.read_parquet(tmp / "main_pick_both" / "zinfer_candidates.parquet")
    b = pd.read_parquet(tmp / "main_pick_s2" / "zinfer_candidates.parquet")
    assert len(a) == len(b) and not np.allclose(a["s"].fillna(0), b["s"].fillna(0), atol=1e-3)

    # ---- a pack that lacks one of its table's simulators: the run stops, or says what it does instead
    bare = tmp / "pack_pick_bare"
    shutil.copytree(packs["both"], bare)
    (bare / "sim_all_2.pt").unlink()
    with pytest.raises(ValueError, match="made of 2 simulators"):
        infer.run(ph["test"], bare, tmp / "bare_pick" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, device="cpu")
    (bare / "table.json").unlink()                              # nothing names them: the rankers still read two
    with pytest.raises(ValueError, match="how far apart two simulators"):
        infer.run(ph["test"], bare, tmp / "bare_pick" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, device="cpu")
    soft = infer.run(ph["test"], bare, tmp / "bare_pick" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="stage", device="cpu")
    assert soft["fallbacks"] == ["the simulator"] and soft["molecules"] == len(ph["asked"])
    lost = pd.read_parquet(tmp / "bare_pick" / "zinfer_candidates.parquet")
    assert lost[["s", "s_z", "s_dis", *table.SIM2]].isna().all().all() and lost["frag_pars"].notna().mean() > 0.95 and lost["x"].notna().mean() > 0.95
    assert any("NO simulator" in line for line in infer.lines(soft))
    assert infer.sim_width(None) == 0 and infer.sim_names(None) == [] and infer.sim_width(object()) == 1 and infer.sim_names([1, 2])[-1] == "s_dis"


# ---- a second phase: the plan's S3 ------------------------------------------------------------------------------
def test_a_phase_reads_the_negatives_of_the_kinds_asked(simulated, tmp_path):  # noqa: F811
    from casmi26.zero import mine

    jd, w = simulated["jd"], simulated["w"]
    data = Data(w["cache"])
    names = data.mols["mol"].to_numpy(dtype=object)
    code = {name: c for c, name in mine.KINDS.items()}
    t = pd.read_parquet(jd["tmp"] / "mine" / "neg.parquet")
    # a near negative that is another drawing of a panel structure: the fold copy must never be shown it
    near = np.flatnonzero((t["kind"] == code["near"]).to_numpy() & ~t["blocked"].to_numpy(bool) & t["mol"].isin(set(names)).to_numpy())
    t.loc[t.index[near[::5]], "blocked"] = True
    t = pd.concat([t, t.iloc[[0]].assign(mol="a molecule the cache does not have", kind=code["iso"], blocked=False)], ignore_index=True)
    (tmp_path / "mine").mkdir()
    t.to_parquet(tmp_path / "mine" / "neg.parquet", index=False)
    seen = {}
    for copy in ("fold", "all"):
        for kinds in (("near", "iso"), ("iso",), tuple(mine.KINDS.values())):
            n = sim.Negs(tmp_path / "mine", data, kinds, copy)
            want = t[t["kind"].isin([code[k] for k in kinds]) & t["mol"].isin(set(names))]
            want = want[~want["blocked"].to_numpy(bool)] if copy == "fold" else want
            by = want.groupby("mol", sort=False)["smiles"].apply(list).to_dict()             # in the file's order
            assert int(n.count.sum()) == len(want) > 0 and len(n.count) == len(names)
            for i in range(len(names)):
                assert [n.get(i, j) for j in range(int(n.count[i]))] == by.get(names[i], [])
            seen[copy, kinds] = n
    fold, every = seen["fold", ("near", "iso")], seen["all", ("near", "iso")]
    hidden = int((t["blocked"].to_numpy(bool) & t["kind"].isin([code["near"], code["iso"]]).to_numpy() & t["mol"].isin(set(names)).to_numpy()).sum())
    assert (every.count >= fold.count).all() and int(every.count.sum() - fold.count.sum()) == hidden >= len(near[::5]) > 0
    with pytest.raises(ValueError, match="kinds of hard negatives"):
        sim.Negs(tmp_path / "mine", data, ("near", "hard"))
    with pytest.raises(ValueError, match="kinds of hard negatives"):
        sim.Negs(tmp_path / "mine", data, ())
    assert sim.wrong_struct("not a structure", CFG) is None and sim.wrong_struct(ASPIRIN, CFG) is not None


def test_a_contrastive_batch_shows_every_spectrum_all_the_structures_of_its_molecule(simulated):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    data = Data(w["cache"])
    st = sim.Structs(tmp / "s" / "structs", data, CFG)
    negs = sim.Negs(jd["tmp"] / "mine", data, ("near", "iso"), "all")
    mols = []
    for m in np.flatnonzero((negs.count >= 2) & st.has()):                                    # four molecules with two spectra that have peaks
        r = sim.rows_for(data, int(m))[:2]
        if len(r) == 2 and all(sim.pair_of(data, 0, int(x)) is not None for x in r):
            mols.append(int(m))
        if len(mols) == 4:
            break
    groups, rows, sizes = [], [], []
    for a, m in enumerate(mols):
        r = sim.rows_for(data, m)[:2]
        wrong = [sim.wrong_struct(negs.get(m, j), CFG) for j in range(1 + a % 2)]            # one negative or two
        assert all(s is not None for s in wrong)
        groups.append(([st.get(m), *wrong], r))
        rows.append(r)
        sizes.append(1 + len(wrong))
    b = sim.contrast_batch(groups, data, CFG)
    alone = sim.make_batch([st.get(m) for m in mols], rows, data, CFG)
    spectra = len(alone["p_mol"])
    assert spectra == sum(len(r) for r in rows) == 8
    grp, pos = b["grp"], b["pos"]
    assert grp.dtype == np.int64 and pos.dtype == bool and len(grp) == len(pos) == len(b["p_mol"]) == sum(2 * s for s in sizes)
    assert int(pos.sum()) == spectra == int(grp.max()) + 1 and np.array_equal(grp[pos], np.arange(spectra))
    first = np.cumsum([0, *sizes[:-1]])                                                       # where each molecule's own structure stands
    at = 0
    for a, s in enumerate(sizes):
        for _ in range(2):                                                                    # its two spectra, each with all its structures
            assert np.array_equal(b["p_mol"][at : at + s], first[a] + np.arange(s)) and np.array_equal(pos[at : at + s], np.arange(s) == 0)
            assert len(set(grp[at : at + s])) == 1
            for k in ("p_adduct", "p_energy", "p_inst"):
                assert len(set(b[k][at : at + s].tolist())) == 1
            at += s
    assert sim.contrast_batch([([st.get(mols[0])], np.zeros(0, np.int64))], data, CFG) is None
    # the answers' pairs are the ones a batch of the regression gives: the same peaks, the same reach, the same cosine
    assert np.allclose(b["reach"][pos], alone["reach"]) and np.array_equal(b["p_adduct"][pos], alone["p_adduct"])
    model = sim.Scorer(tmp / "s" / "sim_fold.pt").model
    with torch.no_grad():
        cos = sim.run_model(model, sim.to_torch(b)).numpy()
        cos0 = sim.run_model(model, sim.to_torch(alone)).numpy()
    assert np.allclose(cos[pos], cos0, atol=1e-5) and max(np.ptp(cos[grp == g]) for g in range(spectra)) > 1e-4
    # a negative's pair is its own structure against that spectrum
    q = rows[1]
    one = sim.make_batch([groups[1][0][1]], [q], data, CFG)
    with torch.no_grad():
        want = sim.run_model(model, sim.to_torch(one)).numpy()
    sel = (b["p_mol"] == first[1] + 1)
    assert np.allclose(cos[sel], want, atol=1e-5)


def test_the_contrastive_loss_is_the_answer_among_the_structures_of_its_spectrum():
    rng = np.random.default_rng(3)
    sizes = [4, 1, 3, 2, 1, 4]
    grp = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.concatenate([np.arange(s) == 0 for s in sizes])
    cos = rng.uniform(0.05, 0.95, len(grp))
    cos[np.flatnonzero(grp == 3)] = [0.4, 0.4]                                               # a tie: the answer is not behind
    for tau in (0.1, 0.5):
        ce, ahead = [], []
        for g, s in enumerate(sizes):
            if s == 1:
                continue                                                                      # the answer alone: nothing to tell apart
            c = cos[grp == g]
            ce.append(-np.log(np.exp(c[0] / tau) / np.exp(c / tau).sum()))
            ahead.append(c[0] >= c.max())
        x = torch.tensor(cos, dtype=torch.float32, requires_grad=True)
        loss, first = sim.contrast_loss(x, torch.tensor(grp), torch.tensor(pos), tau)
        assert abs(float(loss) - np.mean(ce)) < 1e-5 and abs(first - np.mean(ahead)) < 1e-9
        loss.backward()
        g = x.grad.numpy()
        many = np.repeat(np.array(sizes) > 1, sizes)
        assert (g[pos & many] < 0).all() and (g[~pos] > 0).all() and (g[~many] == 0).all()   # the answer up, its negatives down
    x = torch.tensor([0.3, 0.6, 0.2], requires_grad=True)
    loss, first = sim.contrast_loss(x, torch.tensor([0, 1, 2]), torch.tensor([True, True, True]), 0.1)
    assert float(loss) == 0.0 and first == 0.0 and loss.requires_grad                         # a step of answers alone still has a loss to add
    # shuffled pairs give the same number: nothing leans on their order
    order = rng.permutation(len(grp))
    a = sim.contrast_loss(torch.tensor(cos), torch.tensor(grp), torch.tensor(pos), 0.1)
    b = sim.contrast_loss(torch.tensor(cos[order]), torch.tensor(grp[order]), torch.tensor(pos[order]), 0.1)
    assert abs(float(a[0]) - float(b[0])) < 1e-9 and a[1] == b[1]


def test_a_phase_can_read_one_instrument_and_its_negatives(simulated):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    data = Data(w["cache"])
    st = sim.Structs(tmp / "s" / "structs", data, CFG)
    tims = sim.INSTRUMENTS.index("timstof")
    for inst in range(len(sim.INSTRUMENTS)):
        slow = np.array([len(sim.rows_for(data, m, inst)) > 0 for m in range(len(data.mols))])
        assert np.array_equal(sim.with_inst(data, inst), slow)
        for m in (0, 5, 40):
            r, every = sim.rows_for(data, m, inst), sim.rows_for(data, m)
            assert (data.row_inst[r] == inst).all() and np.array_equal(r, every[data.row_inst[every] == inst])
    has = sim.with_inst(data, tims)
    assert 0 < has.sum() < len(has)
    plain = sim.make_stream(st, data, CFG, "fold", 0)
    one = sim.make_stream(st, data, CFG, "fold", 0, inst=tims)
    assert set(one.pool) == set(plain.pool[has[plain.pool]]) and 0 < len(one.pool) < len(plain.pool)
    it = iter(one)
    for _ in range(3):
        b = next(it)
        assert (b["p_inst"] == tims).all() and "pos" not in b and len(b["p_mol"]) > 0
    # the batches of a contrastive phase: molecules that have negatives, each with its own structure and up to k_neg of them
    negs = sim.Negs(jd["tmp"] / "mine", data, ("near", "iso"), "fold")
    con = sim.make_stream(st, data, CFG, "fold", 0, negs=negs, k_neg=2, c_batch=5)
    assert set(con.pool) == set(plain.pool[negs.count[plain.pool] > 0]) and len(con.pool) > 0
    it = iter(con)
    for _ in range(3):
        b = next(it)
        grp, pos = b["grp"].numpy(), b["pos"].numpy()
        size = np.bincount(grp)
        assert int(pos.sum()) == len(size) and size.min() >= 1 and size.max() <= 3 and (size > 1).any()
        assert int(b["p_mol"].max()) + 1 <= 5 * 3 and len(size) <= 5 * CFG.k_spec
    both = sim.make_stream(st, data, CFG, "fold", 0, inst=tims, negs=negs, k_neg=1, c_batch=4)
    assert set(both.pool) == set(one.pool) & set(con.pool) and (next(iter(both))["p_inst"] == tims).all()


@pytest.fixture(scope="module")
def third(simulated, second):  # noqa: F811
    """The contrastive phase on the S2 of the tests: its fold copy from S2's fold copy, its all copy from S2's all copy."""
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    kw = dict(structs=tmp / "s" / "structs", neg=jd["tmp"] / "mine", minutes=0, workers=0, device="cpu", log_every=100, over={"lr": 3e-4, "warmup": 5},
              contrast=1.0, c_neg=2)
    fold = sim.train(w["cache"], w["folds"], tmp / "s3", "fold", steps=30, eval_minutes=1e9, select=50, rank_select=30, init=second["out"] / "sim_fold.pt", **kw)
    every = sim.train(w["cache"], w["folds"], tmp / "s3", "all", init=second["out"] / "sim_all.pt", **kw)
    return {"fold": fold, "all": every, "out": tmp / "s3", "kw": kw}


def test_a_phase_on_the_isomers_alone(simulated, second, tmp_path):  # noqa: F811
    """--c-same: the negatives with the answer's formula alone, each structure once, and the judge the step is kept on
    reads those alone; --c-reg weighs the regression."""
    from casmi26.zero import mine

    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    data = Data(w["cache"])
    names = data.mols["mol"].to_numpy(dtype=object)
    code = {name: c for c, name in mine.KINDS.items()}
    kinds = ("near", "soft", "iso")
    t = pd.read_parquet(jd["tmp"] / "mine" / "neg.parquet")
    t.loc[t.index[::3], "same"] = False                                 # the world of the tests has isomers alone: some of another formula
    t = pd.concat([t, t[t["same"].astype(bool)].iloc[:4]], ignore_index=True)   # and a structure twice (near and iso)
    (tmp_path / "mine").mkdir()
    t.to_parquet(tmp_path / "mine" / "neg.parquet", index=False)
    for copy in ("fold", "all"):
        n = sim.Negs(tmp_path / "mine", data, kinds, copy, same=True)
        want = t[t["kind"].isin([code[k] for k in kinds]) & t["mol"].isin(set(names)) & t["same"].astype(bool)]
        want = (want[~want["blocked"].to_numpy(bool)] if copy == "fold" else want).drop_duplicates(["mol", "key14"])
        by = want.groupby("mol", sort=False)["smiles"].apply(list).to_dict()
        assert n.same and int(n.count.sum()) == len(want) > 0
        for i in range(len(names)):
            assert [n.get(i, j) for j in range(int(n.count[i]))] == by.get(names[i], [])
        assert int(n.count.sum()) < int(sim.Negs(tmp_path / "mine", data, kinds, copy).count.sum())     # the other formulas are out
    mols = np.flatnonzero(np.isin(names, want["mol"].unique()))[:8]
    iso_sets = sim.rank_sets(data, w["folds"], tmp_path / "mine", mols, procs=1, cfg=S2, same=True)
    all_sets = sim.rank_sets(data, w["folds"], tmp_path / "mine", mols, procs=1, cfg=S2)
    assert 0 < len(iso_sets) <= len(all_sets) and sum(len(x["structs"]) for x in iso_sets) < sum(len(x["structs"]) for x in all_sets)
    ok = t[~t["blocked"].to_numpy(bool) & t["same"].astype(bool)].drop_duplicates(["mol", "key14"]).groupby("mol").size()
    assert max(len(x["structs"]) - 1 for x in iso_sets) <= int(ok.max())                      # its own structure and its isomers, each once
    kw = dict(structs=tmp / "s" / "structs", neg=tmp_path / "mine", minutes=0, workers=0, device="cpu", log_every=100, over={"lr": 3e-4, "warmup": 5},
              contrast=2.0, c_neg=2, c_kinds=kinds, c_drop=1.0, c_same=True, c_reg=0.5)
    fold = sim.train(w["cache"], w["folds"], tmp / "s3iso", "fold", steps=20, eval_minutes=1e9, select=50, rank_select=30,
                     init=second["out"] / "sim_fold.pt", **kw)
    ph = fold["phase"]
    assert ph["same"] is True and ph["reg"] == 0.5 and ph["contrast"] == 2.0 and ph["kinds"] == list(kinds)
    assert "isomers alone" in sim.phase_text(ph) and "regression 0.5" in sim.phase_text(ph)
    assert fold["best"]["score"] == fold["best"]["rank"]["mrr"] >= json.loads((tmp / "s3iso" / "sim_fold.json").read_text())["before"]["rank"]["mrr"]
    assert sim.Scorer(tmp / "s3iso" / "sim_fold.pt").note["options"].count("isomers alone") == 1
    with pytest.raises(ValueError, match="isomers alone"):
        sim.train(w["cache"], w["folds"], tmp / "s3bad", "fold", steps=1, init=second["out"] / "sim_fold.pt", **{**kw, "contrast": 0.0})
    with pytest.raises(ValueError, match="regression weighs 0 or more"):
        sim.train(w["cache"], w["folds"], tmp / "s3bad", "fold", steps=1, init=second["out"] / "sim_fold.pt", **{**kw, "c_reg": -1.0})


def test_a_contrastive_phase_starts_from_a_simulator_and_keeps_its_cut(simulated, second, third):  # noqa: F811
    w, tmp = simulated["w"], simulated["tmp"]
    fold, every, out = third["fold"], third["all"], third["out"]
    parent = torch.load(second["out"] / "sim_fold.pt", map_location="cpu", weights_only=False)
    state = torch.load(out / "sim_fold.pt", map_location="cpu", weights_only=False)
    # the network and the cut are the parent's; the learning rate is the phase's
    assert state["cut"] == parent["cut"] == sim.cut_of(S2) and state["copy"] == "fold"
    assert {k: v for k, v in state["cfg"].items() if k not in ("lr", "warmup")} == {k: v for k, v in parent["cfg"].items() if k not in ("lr", "warmup")}
    assert state["cfg"]["lr"] == 3e-4 and fold["cfg"]["warmup"] == 5
    ph = state["phase"]
    assert ph == fold["phase"] and ph["init_step"] == parent["step"] and ph["init_copy"] == "fold" and ph["contrast"] == 1.0 and ph["c_neg"] == 2
    assert ph["kinds"] == ["near", "iso"] and ph["only_inst"] is None and ph["drop"] == 0.01 and "before" not in ph
    assert json.loads((own := sim.cut_dir(tmp / "s" / "structs", S2) / "sim_structs.json").read_text()) == fold["structs"] and own.exists()
    # the phase is measured where it begins: the first point of the curve is the parent, as its own run measured it
    curve = fold["curve"]
    saved = json.loads((out / "sim_fold.json").read_text())
    assert curve[0]["step"] == 0 and curve[-1]["step"] == fold["steps"] == 30 and saved["before"]["eval"]["pairs"] == fold["best"]["eval"]["pairs"] > 0
    was = second["fold"]["best"]
    assert abs(saved["before"]["eval"]["cos"] - was["eval"]["cos"]) < 1e-5 and abs(saved["before"]["rank"]["mrr"] - was["rank"]["mrr"]) < 1e-6
    assert abs(curve[0]["score"] - was["eval"]["cos"]) < 1e-5 and all("mrr" in p for p in curve)
    # the step kept judges at least as well as the start, and its cosine is not more than 0.01 under the start's
    best = fold["best"]
    assert best["score"] == best["rank"]["mrr"] >= saved["before"]["rank"]["mrr"] and best["eval"]["cos"] >= saved["before"]["eval"]["cos"] - 0.01
    assert state["step"] == best["step"] and all(not p.get("fell") or p["score"] < curve[0]["score"] - 0.01 for p in curve)
    sc = sim.Scorer(out / "sim_fold.pt")
    assert sc.cfg == replace(S2, lr=3e-4, warmup=5) and sc.cut == sim.Scorer(second["out"] / "sim_fold.pt").cut      # they share their structures on the bench
    assert "300 pieces" in sc.note["options"] and "a contrastive phase (2 near and iso negatives a molecule, weight 1)" in sc.note["options"]
    # the all copy: as many steps as the fold copy kept, from the parent's all copy; the parent itself when the fold copy kept its start
    assert every["steps"] == best["step"] and every["phase"]["init_copy"] == "all"
    if best["step"] == 0:
        assert (out / "sim_all.pt").read_bytes() == (second["out"] / "sim_all.pt").read_bytes() and "no step of which was kept" in sc.note["options"]
    else:
        whole = torch.load(out / "sim_all.pt", map_location="cpu", weights_only=False)
        assert whole["copy"] == "all" and whole["step"] == best["step"] and whole["phase"]["init_copy"] == "all" and whole["cut"] == parent["cut"]
        assert f"from step {parent['step']}" in sc.note["options"]


def fake_checks(monkeypatch, cos: list, mrr: list) -> list:
    """The checks of a run answer with the numbers given, one a call, the last one from then on."""
    calls = []
    monkeypatch.setattr(sim, "evaluate", lambda model, batches, dev, amp: {"pairs": 7, "cos": cos[min(len(calls), len(cos) - 1)], "reach": 0.9})

    def rank(model, sets, dev, amp):
        calls.append(len(calls))
        return {"molecules": 5, "mrr": mrr[min(len(calls) - 1, len(mrr) - 1)], "first": 0.5, "mrr_hand": 0.4, "first_hand": 0.3, "beats": {}}

    monkeypatch.setattr(sim, "evaluate_rank", rank)
    return calls


def test_a_phase_keeps_the_step_that_judges_best_unless_its_cosine_fell(simulated, second, third, monkeypatch, capsys):  # noqa: F811
    w, tmp = simulated["w"], simulated["tmp"]
    kw = {**third["kw"], "steps": 4, "eval_minutes": 0.0, "select": 20, "rank_select": 10}
    go = lambda out, copy="fold", **more: sim.train(w["cache"], w["folds"], out, copy, **{**kw, "init": second["out"] / f"sim_{copy}.pt", **more})  # noqa: E731
    # the checks: the start, the steps 1 to 4, the end. Step 2 judges best, but its cosine is 0.02 under the start's
    calls = fake_checks(monkeypatch, [0.50, 0.495, 0.48, 0.52, 0.50, 0.50], [0.60, 0.62, 0.70, 0.61, 0.62, 0.62])
    capsys.readouterr()
    res = go(tmp / "s3_pick")
    said = capsys.readouterr().out
    assert len(calls) == 6 and [p["step"] for p in res["curve"]] == [0, 1, 2, 3, 4, 4]
    assert res["best"]["step"] == 1 and res["best"]["score"] == 0.62 and [bool(p.get("fell")) for p in res["curve"]] == [False, False, True, False, False, False]
    state = torch.load(tmp / "s3_pick" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 1 and state["phase"]["init_step"] == second["fold"]["best"]["step"]
    assert "this step cannot be kept" in said and "kept step 1 of 4" in said and "0.480 [0.700]!" in said and "NO step did better" not in said
    assert "ZSIM the margin, before the phase: 7 spectra | cosine 0.5000" in said and "MRR as a judge the checkpoint is chosen on" in said
    monkeypatch.undo()
    whole = go(tmp / "s3_pick", "all", steps=0)                                               # as many steps as the fold copy kept
    assert whole["steps"] == 1 and torch.load(tmp / "s3_pick" / "sim_all.pt", map_location="cpu", weights_only=False)["step"] == 1
    # one step moved the weights, and not far: the phase's running mean starts whole
    old = torch.load(second["out"] / "sim_fold.pt", map_location="cpu", weights_only=False)["model"]
    moved = max(float((state["model"][k].float() - old[k].float()).abs().max()) for k in old)
    assert 0 < moved < 1e-3
    # no step judges better than the start (a tie is not better): the start is kept, and the all copy is the one it would have started from
    calls = fake_checks(monkeypatch, [0.50], [0.60, 0.60, 0.59, 0.60])
    capsys.readouterr()
    res = go(tmp / "s3_stay")
    said = capsys.readouterr().out
    assert res["best"]["step"] == 0 and "NO step did better than the start" in said and "kept step 0 of 4" in said
    state = torch.load(tmp / "s3_stay" / "sim_fold.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 0 and all(torch.equal(state["model"][k], old[k]) for k in old)
    monkeypatch.undo()
    capsys.readouterr()
    whole = go(tmp / "s3_stay", "all", steps=0)
    assert whole["steps"] == 0 and "the fold copy kept the start of the phase" in capsys.readouterr().out
    assert (tmp / "s3_stay" / "sim_all.pt").read_bytes() == (second["out"] / "sim_all.pt").read_bytes()
    note = sim.Scorer(tmp / "s3_stay" / "sim_fold.pt").note
    assert note["step"] == 0 and "no step of which was kept: the simulator it began from, at its step" in note["options"]
    # every step's cosine fell: none can be kept, whatever it judges
    fake_checks(monkeypatch, [0.50, 0.40], [0.60, 0.90])
    assert go(tmp / "s3_fell")["best"]["step"] == 0
    # with a wider allowance the same steps can be kept
    fake_checks(monkeypatch, [0.50, 0.40], [0.60, 0.90])
    assert go(tmp / "s3_wide", c_drop=0.2)["best"]["step"] == 1


def test_a_phase_on_one_instrument_is_chosen_on_the_margins_cosine(simulated, second, monkeypatch, capsys):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    kw = dict(structs=tmp / "s" / "structs", neg=jd["tmp"] / "mine", minutes=0, workers=0, device="cpu", log_every=100, over={"lr": 3e-4, "warmup": 5},
              only_inst="timstof", steps=3, eval_minutes=0.0, select=20, rank_select=10)
    seen = []
    real = sim.run_model

    def spy(model, b, amp=False):
        if model.training:
            seen.append((b["p_inst"].unique().tolist(), "pos" in b))
        return real(model, b, amp)

    monkeypatch.setattr(sim, "run_model", spy)
    fake_checks(monkeypatch, [0.50, 0.51, 0.53, 0.52], [0.60, 0.90, 0.10, 0.20])              # the judge's number does not choose here
    capsys.readouterr()
    res = sim.train(w["cache"], w["folds"], tmp / "s3t", "fold", init=second["out"] / "sim_fold.pt", **kw)
    said = capsys.readouterr().out
    assert seen and all(inst == [sim.INSTRUMENTS.index("timstof")] and not con for inst, con in seen)
    assert res["best"]["step"] == 2 and res["best"]["score"] == 0.53 and not any(p.get("fell") for p in res["curve"])
    assert res["phase"]["only_inst"] == "timstof" and res["phase"]["contrast"] == 0.0
    assert "ZSIM phase a phase on the timstof spectra alone, from step" in said and "ZSIM margin cosine over time (the checkpoint is chosen on it)" in said
    monkeypatch.undo()
    assert "after a phase on the timstof spectra alone, from step" in sim.Scorer(tmp / "s3t" / "sim_fold.pt").note["options"]
    whole = sim.train(w["cache"], w["folds"], tmp / "s3t", "all", init=second["out"] / "sim_all.pt", **{**kw, "steps": 0, "neg": None})
    assert whole["steps"] == 2 and whole["trained_on"] > res["trained_on"]
    # a phase on a phase: the second says what came before it
    again = sim.train(w["cache"], w["folds"], tmp / "s3tt", "fold", init=tmp / "s3t" / "sim_fold.pt", **{**kw, "steps": 1, "only_inst": "orbitrap"})
    assert again["phase"]["before"]["only_inst"] == "timstof" and again["phase"]["init_step"] == 2


def test_what_a_phase_refuses(simulated, second):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    fold, whole, neg = second["out"] / "sim_fold.pt", second["out"] / "sim_all.pt", jd["tmp"] / "mine"
    go = lambda copy="fold", **kw: sim.train(w["cache"], w["folds"], tmp / "s3_no", copy, structs=tmp / "s" / "structs", minutes=0, steps=1, workers=0,  # noqa: E731
                                             device="cpu", select=5, rank_select=3, **kw)
    with pytest.raises(ValueError, match="keeps its network and its cut"):
        go(init=fold, over={"d": 64})                                                         # another network
    with pytest.raises(ValueError, match="keeps its network and its cut.*f_max 300"):
        go(init=fold, over={"f_max": 256, "lr": 1e-4})                                        # another cut
    with pytest.raises(ValueError, match="takes the checkpoint's configuration"):
        go(init=fold, cfg=S2)
    with pytest.raises(ValueError, match="needs the hard negatives"):
        go(init=fold, contrast=1.0)
    with pytest.raises(ValueError, match="needs the hard negatives"):
        go(init=fold, contrast=1.0, neg=tmp / "nowhere")
    with pytest.raises(ValueError, match="start from a checkpoint"):
        go(cfg=S2, contrast=1.0, neg=neg)
    with pytest.raises(ValueError, match="start from a checkpoint"):
        go(cfg=S2, only_inst="timstof")
    with pytest.raises(ValueError, match="the instruments are"):
        go(init=fold, only_inst="tims")
    with pytest.raises(ValueError, match="has seen the panel"):
        go(init=whole, contrast=1.0, neg=neg)                                                 # a fold copy from an all copy
    with pytest.raises(ValueError, match="kinds of hard negatives"):
        go(init=fold, contrast=1.0, neg=neg, c_kinds=("near", "decoy"))
    with pytest.raises(ValueError, match="1 negative or more"):
        go(init=fold, contrast=1.0, neg=neg, c_neg=0)
    assert not (tmp / "s3_no" / "sim_fold.pt").exists()
    # the checkpoint's own options, given again, are no change: a recipe may repeat them
    res = go(init=fold, over={"f_max": 300, "late": 1, "d": S2.d, "lr": 1e-4}, contrast=0.5, neg=neg)
    assert res["cfg"]["lr"] == 1e-4 and res["phase"]["contrast"] == 0.5 and res["steps"] == 1


def test_the_command_line_runs_a_phase(simulated, second, tmp_path, capsys):  # noqa: F811
    jd, w, tmp = simulated["jd"], simulated["w"], simulated["tmp"]
    # `structures` cuts as the checkpoint was trained, whatever else the phase's recipe says
    capsys.readouterr()
    sim.cli(["structures", "--folds", str(w["folds"]), "--out", str(tmp / "s" / "structs"), "--init", str(second["out"] / "sim_fold.pt"),
             "--contrast", "1", "--c-neg", "2", "--lr", "1e-4"])
    assert "kept" in capsys.readouterr().out                                                  # S2's structures were there: nothing is cut again
    common = ["train", "--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp_path / "t"), "--structs", str(tmp / "s" / "structs"),
              "--neg", str(jd["tmp"] / "mine"), "--steps", "2", "--minutes", "0", "--workers", "0", "--device", "cpu", "--select", "10",
              "--rank-select", "5", "--eval-minutes", "1000000", "--lr", "1e-4", "--warmup", "3"]
    sim.cli([*common, "--init", str(second["out"] / "sim_fold.pt"), "--contrast", "0.5", "--c-neg", "2", "--c-kinds", "iso,near", "--c-tau", "0.2",
             "--c-batch", "4", "--c-drop", "0.05"])
    state = torch.load(tmp_path / "t" / "sim_fold.pt", map_location="cpu", weights_only=False)
    ph = state["phase"]
    assert state["cfg"]["lr"] == 1e-4 and state["cfg"]["warmup"] == 3 and state["cfg"]["f_max"] == 300 and state["cut"] == sim.cut_of(S2)
    assert (ph["contrast"], ph["c_neg"], ph["kinds"], ph["tau"], ph["drop"]) == (0.5, 2, ["iso", "near"], 0.2, 0.05)
    out = capsys.readouterr().out
    assert "ZSIM phase a contrastive phase (2 iso and near negatives a molecule, weight 0.5), from step" in out
    sim.cli([*common, "--copy", "all", "--init", str(second["out"] / "sim_all.pt"), "--contrast", "0.5", "--c-neg", "2"])
    assert (tmp_path / "t" / "sim_all.pt").exists()
    sim.cli([*[x if x != str(tmp_path / "t") else str(tmp_path / "tt") for x in common], "--init", str(second["out"] / "sim_fold.pt"), "--only-inst", "timstof"])
    assert torch.load(tmp_path / "tt" / "sim_fold.pt", map_location="cpu", weights_only=False)["phase"]["only_inst"] == "timstof"
    with pytest.raises(SystemExit):
        sim.cli([*common, "--init", str(second["out"] / "sim_fold.pt"), "--only-inst", "tims"])
    with pytest.raises(ValueError, match="keeps its network and its cut"):
        sim.cli([*common, "--init", str(second["out"] / "sim_fold.pt"), "--contrast", "1", "--depth3", "0"])


def test_the_bench_reads_a_simulator_of_a_phase_next_to_its_parent(simulated, second, third):  # noqa: F811
    jd, w, tmp, ph = simulated["jd"], simulated["w"], simulated["tmp"], simulated["ph"]
    sims = (f"s2={second['out'] / 'sim_fold.pt'}", f"s3={third['out'] / 'sim_fold.pt'}")
    info = frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "rank_s3", procs=2, judge=jd["tmp"] / "x" / "judge_fold.pt", sims=sims)
    rows = pd.read_parquet(tmp / "rank_s3" / "frag_rows.parquet")
    assert rows["sim_s3"].notna().mean() > 0.95 and rows["sim_s2"].notna().mean() > 0.95
    # the module's own numbers for one molecule: the phase's checkpoint, cut as its parent was
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    sc = sim.Scorer(third["out"] / "sim_fold.pt")
    m = rows["mol"].drop_duplicates().iloc[2]
    g = rows[rows["mol"] == m]
    q = data.query_rows(index[m], frag.MAX_SPEC)
    want = sim.score_structs(sc.model, [sim.struct_of(s, S2) for s in g["smiles"]], frag.spectra_of(data, q), data.row_energy[q], data.row_inst[q], torch.device("cpu"))
    assert np.allclose(g["sim_s3"].to_numpy(), want, atol=1e-5, equal_nan=True)
    said = [x for x in frag.lines(info) if x.startswith("ZFRAG simulator s3 (fold copy, step")]
    assert len(said) == 1 and "300 pieces" in said[0] and "contrastive phase (2 near and iso negatives a molecule, weight 1)" in said[0]
    if third["fold"]["best"]["step"] == 0:                                                    # the phase kept its start: the parent's own numbers
        assert np.allclose(rows["sim_s3"], rows["sim_s2"], atol=1e-6, equal_nan=True)
    else:
        assert not np.allclose(rows["sim_s3"].fillna(0), rows["sim_s2"].fillna(0), atol=1e-4)
