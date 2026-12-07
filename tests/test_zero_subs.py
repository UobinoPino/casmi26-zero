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
