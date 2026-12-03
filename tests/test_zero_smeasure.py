"""The measures the next simulator is built on (casmi26.zero.smeasure).

What must hold: `today` is what the fragments' evidence explains today, peak by peak; each way of reaching further is
credited only with the peaks today's pieces miss, and with the peaks it alone was made for; the tolerance that follows
the mass never explains more than today's; the cap keeps the pieces the simulator keeps; the measure of a small world
says that the answer explains more than its decoys, the same on one core and on two.
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")

from casmi26 import fragtree
from casmi26.chem import PROTON
from casmi26.zero import frag, mine, sim, smeasure
from casmi26.zero.encdata import ADDUCTS
from casmi26.zero.encoder import Data
from test_zero_frag import ASPIRIN, frag_world

RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
PEPTIDE = "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)CNC(=O)CNC(=O)C(N)Cc1ccc(O)cc1)C(=O)O"
POS, NEG = (ADDUCTS.index(a) for a in ("[M+H]+", "[M-H]-"))
TODAY, HYDROGENS, LOSS, THIRD = range(4)


def _free(mz: float, ions: np.ndarray) -> bool:
    return bool(np.abs(ions - mz).min() > 0.02)


def test_today_is_what_the_fragments_evidence_explains():
    rng = np.random.default_rng(0)
    for smiles in (ASPIRIN, RUTIN, PEPTIDE):
        two, three = frag.pieces(smiles), fragtree.fragments(smiles, frag.DEPTH + 1)
        assert np.allclose(np.sort(two.mass), np.sort(three.mass[three.depth <= frag.DEPTH]))      # a third cleavage changes no piece of two
        for adduct, proton in ((POS, PROTON), (NEG, -PROTON)):
            mz = np.concatenate([two.mass[rng.choice(len(two), 30)] + proton + rng.integers(-3, 5, 30) * fragtree.H, rng.uniform(40, 600, 60)])
            d = smeasure.reach(three, mz, adduct)
            assert d.shape == (len(smeasure.STEPS), len(mz))
            assert ((d[TODAY] <= frag.TOL_DA) == (frag.codes([two], mz, adduct)[0] > 0)).all()
    assert np.isinf(smeasure.reach(fragtree.EMPTY, np.array([100.0]), POS)).all()
    assert smeasure.reach(frag.pieces(ASPIRIN), np.zeros(0), POS).shape == (4, 0)
    assert np.isinf(smeasure.nearest(np.zeros(0), np.array([1.0, 2.0]))).all()


def test_each_way_of_reaching_further_gets_the_peaks_it_was_made_for():
    fr = fragtree.fragments(RUTIN, frag.DEPTH + 1)
    two, three = fr.mass[fr.depth <= frag.DEPTH], fr.mass[fr.depth == frag.DEPTH + 1]
    assert len(three) > 10
    today = smeasure.ions_of(two, frag.SHIFTS, np.array([PROTON]))
    # a piece that lost water, a piece with five hydrogens more, a piece of three cleavages: none of them an ion of today's
    water = next(m for m in two - smeasure.LOSSES["H2O"] + PROTON if m > 60 and _free(m, today))
    five = next(m for m in two + 5 * fragtree.H + PROTON if _free(m, today))
    cut3 = next(m for m in three + PROTON if _free(m, today))
    plain = two[len(two) // 2] + PROTON
    d = smeasure.reach(fr, np.array([plain, water, five, cut3, 61.2345]), POS)
    hit = d <= frag.TOL_DA
    assert hit[TODAY].tolist() == [True, False, False, False, False]
    assert hit[LOSS, 1] and hit[HYDROGENS, 2] and hit[THIRD, 3] and not hit[:, 4].any()
    # one spectrum of those five peaks, a fifth of the intensity each
    got = smeasure.one_spectrum(fr, [plain, water, five, cut3, 61.2345], [1, 1, 1, 1, 1], POS, 700.0)
    assert got["today"] == pytest.approx(0.2) and got["all"] == pytest.approx(0.8)
    assert min(got["hydrogens"], got["loss"], got["third"]) >= 0.2 - 1e-9
    assert got["all"] <= got["today"] + got["hydrogens"] + got["loss"] + got["third"] + 1e-9
    assert got["bin_w"].sum() == pytest.approx(1.0) and got["bin_hit"].sum() == pytest.approx(got["today"])
    # the peaks from 1.5 Da under the precursor up say nothing, as for the fragments' evidence
    assert smeasure.one_spectrum(fr, [plain, 699.0, 705.0], [1, 5, 5], POS, 700.0)["today"] == pytest.approx(1.0)
    assert smeasure.one_spectrum(fr, [699.5], [1.0], POS, 700.0) is None and smeasure.one_spectrum(fr, [], [], POS, 700.0) is None


def test_what_is_left_is_shared_out_in_order_and_each_peak_once():
    fr = fragtree.fragments(RUTIN, frag.DEPTH + 1)
    two = fr.mass[fr.depth <= frag.DEPTH]
    lost = (two[:, None] - np.array(list(smeasure.LOSSES.values()))[None, :]).ravel()
    reached = np.concatenate([smeasure.ions_of(m, np.arange(-4, 6), np.array([PROTON])) for m in (two, lost, fr.mass)])   # today's kind, and wider

    def free(m: float) -> bool:
        return m > 60 and _free(m, reached) and _free(m - smeasure.ISO1, reached)

    def clear(m: float) -> bool:                                     # no ion of today's kind within reach of the tolerance
        return bool(np.abs(reached - m).min() > frag.TOL_DA + 0.001)

    plain = next(m for m in two[len(two) // 2 :] + PROTON if all(clear(m + up) for up in smeasure.ISO2))
    carbons = smeasure.ISO2[-1]                                      # two 13C
    waters = next(m for m in two - 2 * smeasure.LOSSES["H2O"] + PROTON if free(m))
    ethene = next(m for m in two - smeasure.MORE["C2H4"] + PROTON if free(m) and abs(m - waters) > 3)
    sub = smeasure.subformulae(fr.whole)
    assert sub is not None and np.all(np.diff(sub) >= 0) and sub[0] >= fragtree.MIN_FRAGMENT_MASS
    taken = np.concatenate([reached, smeasure.ions_of(two, frag.SHIFTS, np.array([PROTON])) - np.array(list(smeasure.TWO.values()))[:, None].max(),
                            *(smeasure.ions_of(two, frag.SHIFTS, np.array([PROTON])) - m for m in (*smeasure.TWO.values(), *smeasure.MORE.values()))])
    other = next(m for m in sub[::-1] + PROTON if m < 500 and _free(m, taken) and _free(m, plain + np.array([smeasure.ISO1, *smeasure.ISO2])))
    mz = [plain, plain + carbons, waters, ethene, other, 61.2345]
    got = smeasure.one_spectrum(fr, mz, [1, 1, 1, 1, 1, 1], POS, 700.0)
    sixth = pytest.approx(1 / 6)
    assert got["have"] == sixth and got["left_iso"] == sixth and got["left_two"] == sixth and got["left_more"] == sixth
    assert got["left_formula"] == sixth and got["left_none"] == sixth and got["left_wide"] == 0 and got["left_big"] == 0
    assert got["have"] + sum(got[f"left_{k}"] for k in smeasure.LEFT) == pytest.approx(1.0)
    assert got["two:H2O+H2O"] == sixth and sum(got[f"two:{k}"] for k in smeasure.TWO) == sixth
    assert got["more:C2H4"] == sixth and sum(got[f"more:{k}"] for k in smeasure.MORE) == sixth
    # an isotope peak counts only next to a peak that is explained; the +2 peaks of sulfur, chlorine and bromine count too
    alone = smeasure.one_spectrum(fr, [61.2345, 61.2345 + smeasure.ISO1], [1, 1], POS, 700.0)
    assert alone["have"] == 0 and alone["left_iso"] == 0
    # a 13C peak is 4.5 mDa from the ion with one hydrogen more: today's tolerance takes it for that ion, and nothing is left
    one = smeasure.one_spectrum(fr, [plain, plain + smeasure.ISO1], [1, 1], POS, 700.0)
    assert fragtree.H - smeasure.ISO1 < frag.TOL_DA and one["have"] == pytest.approx(1.0) and one["left_iso"] == 0
    for up in smeasure.ISO2:
        assert smeasure.one_spectrum(fr, [plain, plain + up], [3, 1], POS, 700.0)["left_iso"] == pytest.approx(0.25)
    # a spectrum the pieces explain whole leaves nothing; the memo of a structure changes no number
    whole = smeasure.one_spectrum(fr, [plain], [1.0], POS, 700.0)
    assert whole["have"] == pytest.approx(1.0) and all(whole[f"left_{k}"] == 0 for k in smeasure.LEFT)
    memo: dict = {}
    again = [smeasure.one_spectrum(fr, mz, [1, 1, 1, 1, 1, 1], POS, 700.0, memo) for _ in range(2)]
    assert len(memo) == 1 and all(again[k][key] == pytest.approx(got[key]) for k in range(2) for key in got if not key.startswith("bin_"))


def test_the_subformulae_of_a_structure():
    fr = fragtree.fragments(ASPIRIN, frag.DEPTH + 1)                 # C9H8O4
    sub = smeasure.subformulae(fr.whole)
    c, h, o = (fragtree.EL_MASS[fragtree.EL_INDEX[e]] for e in "CHO")
    for nc, nh, no, inside in ((7, 6, 3, True), (9, 8, 4, True), (2, 2, 1, True), (1, 8, 0, False), (9, 9, 4, False), (10, 8, 4, False),
                               (1, 0, 0, False)):
        m = nc * c + nh * h + no * o                                 # CH8: more hydrogens than a carbon holds; C alone: under 28 Da
        assert bool(np.abs(sub - m).min() < 1e-6) == inside, (nc, nh, no)
    assert smeasure.subformulae(np.array([60, 100, 12, 20, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0])) is None      # too many to enumerate
    # a structure too large to ask leaves its rest as `big`, and says nothing of subformulae
    big = fragtree.fragments(RUTIN, frag.DEPTH + 1)
    old, smeasure.FORMULA_MAX = smeasure.FORMULA_MAX, 10
    try:
        got = smeasure.one_spectrum(big, [61.2345], [1.0], POS, 700.0)
    finally:
        smeasure.FORMULA_MAX = old
    assert got["left_big"] == pytest.approx(1.0) and got["left_none"] == 0 and got["left_formula"] == 0


def test_the_tolerance_that_follows_the_mass_is_tighter_on_light_peaks_only():
    assert smeasure.tolerance(np.array([100.0, 300.0, 500.0, 900.0])) == pytest.approx([0.001, 0.003, 0.005, 0.005])
    fr = fragtree.fragments(ASPIRIN, frag.DEPTH + 1)
    light = float(np.min(fr.mass[fr.mass > 40])) + PROTON
    assert light < 150
    # 3 mDa off a light ion: matched within 0.005 Da, not within 10 ppm
    got = smeasure.one_spectrum(fr, [light + 0.003, light + 0.0002], [1.0, 1.0], POS, 181.05)
    assert got["today"] == pytest.approx(1.0) and got["ppm"] == pytest.approx(0.5) and got["ppm_all"] <= got["all"]
    assert got["bin_tight"].sum() == pytest.approx(got["ppm"])


def test_the_cap_keeps_the_pieces_the_simulator_keeps(monkeypatch):
    fr = frag.pieces(RUTIN)
    assert len(fr) > 64
    monkeypatch.setattr(smeasure, "CAPS", (8, 64))
    rng = np.random.default_rng(1)
    spectra = [(fr.mass[rng.choice(len(fr), 40, replace=False)] + PROTON, rng.uniform(0.1, 1, 40), POS, 700.0) for _ in range(3)]
    got = smeasure.capped(RUTIN, spectra)
    assert got["pieces"] == len(fr) and got["caps"][0] == pytest.approx(1.0)                  # every peak is a piece: all of them explain all
    assert got["caps"][8] < got["caps"][64] < 1.0
    # the first 64, as casmi26.zero.sim cuts a structure: the shallowest, then the cheapest
    monkeypatch.setattr(sim, "F_MAX", 64)
    fa = frag.pieces(RUTIN, atoms=True)
    first = np.lexsort((fr.cost, fr.depth))[:64]
    assert np.allclose(fa.mass, fr.mass) and np.array_equal(sim.struct(fa).mask, fa.atoms[first])
    mass = np.sort(fr.mass[first])
    want = np.mean([float((it * (smeasure.nearest(smeasure.ions_of(mass, frag.SHIFTS, np.array([PROTON])), mz) <= frag.TOL_DA)).sum() / it.sum())
                    for mz, it, _, _ in spectra])
    assert got["caps"][64] == pytest.approx(want)
    assert smeasure.capped("not a smiles", spectra) == {"pieces": 0, "caps": {}}


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smeasure")
    w = frag_world(tmp, n=260, extra=300, bronze=40)
    mine.run(w["folds"], w["pubchem"], tmp / "mine", coconut=w["coconut"], procs=2, near=2, soft=1, iso=2, known=1)
    info = smeasure.run(w["cache"], w["folds"], tmp / "out", neg=tmp / "mine", procs=1)
    return {"w": w, "tmp": tmp, "info": info}


def test_the_measure_of_a_small_world(measured, capsys):
    w, tmp, info = measured["w"], measured["tmp"], measured["info"]
    assert json.loads((tmp / "out" / "smeasure.json").read_text()) == json.loads(json.dumps(info))
    data = Data(w["cache"])
    panel = [m for m, r in zip(data.mols["mol"], data.mol_role) if r in smeasure.ROLES]
    assert info["molecules_asked"] == len(panel) > 20 and info["broken"] == 0 and info["molecules"] <= len(panel)
    every = info["roles"]["every"]
    assert every["molecules"] == info["molecules"] == sum(info["roles"][r]["molecules"] for r in smeasure.ROLES if r in info["roles"])
    a = every["who"]["answer"]
    # the spectra of this world are made of the molecule's pieces: the answer explains most of them, a decoy less
    assert a["today"] > 0.8 and a["all"] >= a["today"] >= a["ppm"] and a["ppm_all"] <= a["all"]
    assert a["have"] + sum(a[f"left_{k}"] for k in smeasure.LEFT) == pytest.approx(1.0, abs=2e-3) and a["today"] <= a["have"] <= a["all"] + 1e-9
    assert set(a["more_by"]) <= set(smeasure.MORE) and set(a["two_by"]) <= set(smeasure.TWO)
    decoy = every["who"].get("iso") or every["who"]["near"]
    assert decoy["today"] < a["today"] - 0.05 and decoy["spectra"] > 0
    assert sum(a["bins"]["share"]) == pytest.approx(1.0, abs=1e-3) and len(a["bins"]["explained"]) == len(smeasure.BINS) - 1
    # the same by the spectrum's adduct and by its instrument: every spectrum in one group of each
    for kind in ("adduct ", "instrument "):
        mine_ = {k: d for k, d in a["groups"].items() if k.startswith(kind)}
        assert len(mine_) >= 2 and sum(d["spectra"] for d in mine_.values()) == a["spectra"]
        assert sum(d["spectra"] * d["today"] for d in mine_.values()) / a["spectra"] == pytest.approx(a["today"], abs=1e-3)
        assert all(d["all"] >= d["today"] for d in mine_.values())
    assert set(decoy["groups"]) <= set(a["groups"])
    # one molecule, by hand: its spectra as the bench reads them, today's pieces
    truth = sim.truths(w["folds"])
    mol = panel[0]
    i = list(data.mols["mol"]).index(mol)
    spectra = frag.spectra_of(data, data.query_rows(i, frag.MAX_SPEC))
    fr = frag.pieces(truth[mol])
    one = smeasure._one  # noqa: SLF001
    smeasure._start(str(w["cache"]))  # noqa: SLF001
    got = one((mol, "gold", truth[mol], {}))
    smeasure._STATE.clear()  # noqa: SLF001
    want = []
    for mz, it, adduct, prec in spectra:
        keep = mz < prec - frag.BELOW
        if keep.any() and it[keep].sum() > 0:
            want.append(float((it[keep] * (frag.codes([fr], mz[keep], adduct)[0] > 0)).sum() / it[keep].sum()))
    assert got["who"]["answer"]["n"] == len(want) and got["who"]["answer"]["today"] == pytest.approx(sum(want))
    assert got["cap"]["pieces"] == len(fr) and got["cap"]["caps"][0] == pytest.approx(np.mean(want))
    # the cap: this world's molecules are small, nothing is cut
    cap = info["cap"]["every"]
    assert cap["structures"] == info["molecules"] and cap["explained_all"] == pytest.approx(a["today"], abs=0.02)
    assert cap["over"]["256"] == 0 and cap["kept_256_where_cut"] is None and cap["explained_256"] == cap["explained_all"]
    # two cores give the same numbers; without the negatives, the answer's alone; --limit takes a part of the panel
    two = smeasure.run(w["cache"], w["folds"], tmp / "out2", neg=tmp / "mine", procs=2)
    assert two["roles"] == info["roles"] and two["cap"] == info["cap"]
    alone = smeasure.run(w["cache"], w["folds"], tmp / "out3", procs=1, limit=10)
    assert alone["molecules_asked"] == 10 and set(alone["roles"]["every"]["who"]) == {"answer", "moved"}
    out = capsys.readouterr().out
    assert out.count("ZSM ") > 20 and "answer minus isomer" in out and "pieces of the answer's structure" in out
    assert "ZSM what is left: the intensity no piece of today's kind explains" in out and "ZSM   explained by today's kind of pieces" in out
    assert "+ an isotope peak of an explained peak" in out and "left with no explanation" in out and "ZSM chance: the answer against" in out
    # chance: the answer's own spectra moved by half a CH2 are explained far less than they are where they stand
    moved = every["who"]["moved"]
    assert moved["spectra"] == a["spectra"] and moved["today"] < a["today"] - 0.3 and "groups" in moved
    assert moved["have"] + sum(moved[f"left_{k}"] for k in smeasure.LEFT) == pytest.approx(1.0, abs=2e-3)
    assert "ZSM today: 2 cleavages, -2..+3 hydrogens, 0.005 Da" in out
    assert "by the spectrum's adduct and instrument, every" in out and "ZSM   adduct [M+H]+" in out and "ZSM   instrument timstof" in out
    smeasure.cli(["--cache", str(w["cache"]), "--folds", str(w["folds"]), "--out", str(tmp / "out4"), "--neg", str(tmp / "mine"), "--limit", "5"])
    assert (tmp / "out4" / "smeasure.json").exists()


def test_the_lines_say_so_when_there_is_nothing(tmp_path):
    assert smeasure.lines(smeasure.summarise([])) == ["ZSM no panel molecule with spectra and a structure that can be cut"]
    assert pd.isna(smeasure.capped(ASPIRIN, [(np.array([500.0]), np.array([1.0]), POS, 181.05)])["caps"][0])   # no peak under the precursor
