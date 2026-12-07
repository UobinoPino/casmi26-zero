"""The fragment evidence: on a real molecule and one of its isomers, then on a synthetic world whose spectra are made
of the molecules' own pieces.

What must hold: a peak's code is the fewest cleavages that explain it; the structure a spectrum comes from explains it
better than an isomer does; the precursor decides nothing; a structure that cannot be read has no value; the bench's
job gives one row per structure as written, the same on one core as on two; and the columns reach the rankers the same
way on the bench and on a query file, where they are worth what the page says.
"""
import json
import multiprocessing
import os
import time
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi26 import fragtree
from casmi26.chem import ADDUCT_DELTA, PROTON
from casmi26.zero import bench, encdata, frag, lanes
from casmi26.zero import fp as zfp
from casmi26.zero.encoder import Data
import test_zero_encoder
from test_zero_encoder import world
from test_zero_rank import FEW

ASPIRIN, ISOMER = "CC(=O)Oc1ccccc1C(=O)O", "COC(=O)c1ccccc1C(=O)O"      # the isomer: methyl hydrogen phthalate
POS, NEG, SODIUM = (encdata.ADDUCTS.index(a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+"))


def frag_spectrum(rng, smiles: str, precursor: float):
    """A spectrum made of the molecule's own pieces: of those one cleavage releases 3 in 4 are there, of those two
    cleavages release 1 in 4, each with up to one hydrogen moved; three peaks of noise and the precursor."""
    fr = frag.pieces(smiles)
    delta = precursor - frag.mass_of(fr)
    names = list(ADDUCT_DELTA)
    sign = -1 if names[int(np.argmin([abs(delta - ADDUCT_DELTA[a]) for a in names]))].endswith("-") else 1
    take = np.flatnonzero(((fr.depth == 1) & (rng.random(len(fr)) < 0.75)) | ((fr.depth == 2) & (rng.random(len(fr)) < 0.25)))
    ions = fr.mass[take] + sign * PROTON + rng.choice([-1, 0, 0, 0, 1], len(take)) * fragtree.H + rng.normal(0, 3e-4, len(take))
    it = np.where(fr.depth[take] == 1, rng.lognormal(0, 0.4, len(take)), rng.lognormal(-1.2, 0.4, len(take)))
    low = ions < precursor - 2.0
    mz = np.concatenate([ions[low], rng.uniform(30, max(precursor - 5, 40), 3), [precursor]])
    it = np.concatenate([it[low], rng.uniform(0.02, 0.1, 3), [1.0]])
    order = np.argsort(mz)
    return mz[order].tolist(), (it[order] / it.max()).tolist()


def frag_world(tmp, n: int = 300, extra: int = 100, bronze: int = 40, seed: int = 0) -> dict:
    """The synthetic world of the encoder's tests with spectra made of the molecules' pieces, few building blocks (so
    that a mass window holds isomers) and the encoder's cache."""
    with pytest.MonkeyPatch.context() as patch:
        for name, parts in FEW.items():
            patch.setattr(test_zero_encoder, name, parts)
        patch.setattr(test_zero_encoder, "spectrum", frag_spectrum)
        w = world(tmp, n=n, extra=extra, bronze=bronze, seed=seed)
    w["cache"] = tmp / "cache"
    encdata.build(w["data"], w["folds"], w["cache"], coconut=w["coconut"])
    return w


def test_a_code_is_the_fewest_cleavages_that_explain_the_peak():
    fr = frag.pieces(ASPIRIN)
    assert len(fr) > 20 and set(np.unique(fr.depth)) == {0, 1, 2}                    # the whole molecule, one cleavage, two
    assert abs(frag.mass_of(fr) - 180.04226) < 1e-4
    rng = np.random.default_rng(0)
    mz = np.concatenate([fr.mass + PROTON + rng.integers(-2, 4, len(fr)) * fragtree.H, [77.7777, 123.4567]])
    got = frag.codes([fr], mz, POS)[0]
    ions = fr.mass[:, None] + PROTON + frag.SHIFTS[None, :] * fragtree.H           # every ion of every piece
    for j, m in enumerate(mz):
        near = np.abs(ions - m).min(1) <= frag.TOL_DA
        assert got[j] == (fr.depth[near].min() + 1 if near.any() else 0)
    assert (got[:-2] > 0).all() and (got[-2:] == 0).all()
    assert got[np.flatnonzero(fr.depth == 0)[0]] == 1
    # negative mode: the same pieces, deprotonated; a peak of the other polarity is not explained by chance
    one = fr.mass[fr.depth == 1][:4]
    assert (frag.codes([fr], one - PROTON, NEG)[0] == 2).all()
    # a sodium adduct keeps the sodium on a piece, or loses it
    na = fragtree.MONOISOTOPIC["Na"] - fragtree.ELECTRON
    assert (frag.codes([fr], np.r_[one + na, one + PROTON], SODIUM)[0] == 2).all()
    assert (frag.codes([fr], one + na, POS)[0] == 0).sum() >= 3
    # what cannot be read explains nothing; no peaks, no codes
    assert not frag.codes([frag.pieces("not a structure"), frag.pieces(None), frag.pieces("[Xe]")], mz, POS).any()
    assert frag.codes([fr], np.zeros(0), POS).shape == (1, 0) and frag.codes([], mz, POS).shape == (0, len(mz))


def test_the_structure_of_a_spectrum_explains_it_better_than_its_isomer():
    a, b = frag.pieces(ASPIRIN), frag.pieces(ISOMER)
    assert abs(frag.mass_of(a) - frag.mass_of(b)) < 1e-9
    prec = frag.mass_of(a) + PROTON
    d1 = np.sort(a.mass[a.depth == 1])
    spec = (np.r_[d1 + PROTON, prec], np.r_[np.linspace(1.0, 0.2, len(d1)), 1.0], POS, prec)
    cols = frag.columns([a, b, frag.pieces("not a structure")], [spec])
    assert cols.shape == (3, len(frag.COLUMNS)) and cols.dtype == np.float32
    pars, one, top, cut = cols.T
    assert pars[0] == one[0] == top[0] == 1.0 and cut[0] == 1.0                       # every peak by one cleavage
    assert pars[1] < 1.0 and one[1] < pars[1] and cut[1] > 1.0                        # the isomer: fewer, and deeper
    assert np.isnan(cols[2]).all()
    # the precursor is every candidate's: a spectrum that is only the precursor says nothing
    only = (np.array([prec - 1.0, prec]), np.array([0.3, 1.0]), POS, prec)
    assert np.isnan(frag.columns([a, b], [only])).all()
    # the mean over the spectra that say something
    both = frag.columns([a, b], [spec, only, spec])
    assert np.allclose(both, cols[:2])
    # the codes of the judge: every peak of every spectrum, in order
    q = frag.query_codes([a, b], [spec, only])
    assert q.shape == (2, len(d1) + 1 + 2) and (q[0, : len(d1)] == 2).all() and q[0, len(d1)] == 1 and q[1, len(d1)] == 1
    assert frag.query_codes([a], []).shape == (1, 0)
    # computed once per spectrum, they give the same columns (a peak's code does not depend on the peaks next to it)
    got = frag.spectrum_codes([a, b], [spec, only, spec])
    assert [g.shape for g in got] == [(2, len(d1) + 1), (2, 2), (2, len(d1) + 1)] and (frag.query_codes([a, b], [], got)[:, : q.shape[1]] == q).all()
    assert np.array_equal(frag.columns([a, b], [spec, only, spec], got), both)
    # the judge's score: the sum over the peaks of the value of the code; nothing for what cannot be read
    values = np.random.default_rng(0).normal(size=(q.shape[1], frag.N_CODES)).astype(np.float32)
    frs = [a, b, frag.pieces("not a structure")]
    x = frag.judged(frs, frag.spectrum_codes(frs, [spec, only]), values)
    assert x.dtype == np.float32 and np.isnan(x[2]) and np.allclose(x[:2], [sum(values[j, q[i, j]] for j in range(q.shape[1])) for i in range(2)], atol=1e-5)
    assert np.isnan(frag.judged(frs, frag.spectrum_codes(frs, [spec, only]), None)).all() and np.isnan(frag.judged(frs, [], values)).all()
    with pytest.raises(ValueError, match="peaks"):
        frag.judged(frs, frag.spectrum_codes(frs, [spec]), values)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("frag")
    w = frag_world(tmp)
    panel = bench.load_panel(w["folds"])
    rng = np.random.default_rng(0)
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 0.12 + rng.normal(0, 1.0, (len(panel), zfp.NBITS))
    pred = tmp / "panel_pred_fold.npz"
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str), z=z.astype(np.float16),
             e=np.zeros((len(panel), 8), np.float16), mass=panel.frame["mass"].to_numpy())
    lanes.run(w["folds"], pred, tmp / "bench", coconut=w["coconut"], pubchem=w["pubchem"], worlds=("B", "C", "D"))
    return {"w": w, "tmp": tmp, "panel": panel}


def test_the_bench_gets_one_row_per_structure_as_written(chain, monkeypatch):
    w, tmp, panel = chain["w"], chain["tmp"], chain["panel"]
    info = frag.run(w["cache"], w["folds"], tmp / "bench", tmp / "frag2", procs=2)
    t = pd.read_parquet(tmp / "frag2" / "frag_rows.parquet")
    rows = pd.read_parquet(tmp / "bench" / "lane_rows.parquet")
    rows = rows[rows["mol"].isin(panel.index())]
    want = rows.drop_duplicates(["mol", "smiles"])
    assert len(t) == len(want) == info["candidates"] and not t.duplicated(["mol", "smiles"]).any()
    assert set(zip(t["mol"], t["smiles"])) == set(zip(want["mol"], want["smiles"]))
    assert info["molecules"] == rows["mol"].nunique() and info["no_value"] == int(t["frag_pars"].isna().sum())
    ok = t.dropna(subset=["frag_pars"])
    assert len(ok) > 0.9 * len(t)
    assert ok[["frag_pars", "frag_one", "frag_top"]].to_numpy().min() >= 0 and ok[["frag_pars", "frag_one", "frag_top"]].to_numpy().max() <= 1 + 1e-6
    assert ok["frag_cut"].between(1, 3).all() and (ok["frag_one"] <= ok["frag_pars"] + 1e-6).all()
    # the mass of the structure as written: inside the lanes' window around the query's
    data = Data(w["cache"])
    qmass = dict(zip(pd.read_csv(tmp / "bench" / "reach.csv")["mol"], pd.read_csv(tmp / "bench" / "reach.csv")["query_mass"]))
    ppm = (ok["cand_mass"] / ok["mol"].map(qmass) - 1).abs() * 1e6
    assert ppm.max() < lanes.PPM + 1.0 and len(data.mols)
    # the spectra are made of the molecules' own pieces: the answer explains more than the structures next to it
    a = info["answer"]
    assert a["molecules"] > 20 and a["answer_pars"] > a["others_pars"] + 0.1 and a["answer_percentile"] < 0.35
    assert any("ZFRAG" in line and "the answer" in line for line in frag.lines(info))
    # one core gives the same table
    frag.run(w["cache"], w["folds"], tmp / "bench", tmp / "frag1", procs=1)
    pd.testing.assert_frame_equal(t, pd.read_parquet(tmp / "frag1" / "frag_rows.parquet"))
    # the values are the module's own, molecule by molecule
    mol = ok["mol"].iloc[0]
    g = t[t["mol"] == mol]
    spectra = frag.spectra_of(data, data.query_rows({m: i for i, m in enumerate(data.mols["mol"])}[mol], frag.MAX_SPEC))
    again = frag.columns([frag.pieces(s) for s in g["smiles"]], spectra)
    assert np.allclose(again, g[list(frag.COLUMNS)].to_numpy(), equal_nan=True)
    # a molecule that breaks loses its own values and is counted; when many break, the job fails instead of going on
    real, calls = frag.columns, {"n": 0}

    def broken(frs, spectra, got=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise ZeroDivisionError("no pieces today")
        return real(frs, spectra, got)

    monkeypatch.setattr(frag, "columns", broken)
    hurt = frag.run(w["cache"], w["folds"], tmp / "bench", tmp / "frag3", procs=1)
    lost = pd.read_parquet(tmp / "frag3" / "frag_rows.parquet")
    bad = lost["mol"] == sorted(set(t["mol"]))[2]
    assert hurt["broken"] == 1 and "no pieces today" in hurt["broken_first"][0] and lost.loc[bad, list(frag.COLUMNS)].isna().all().all()
    assert lost.loc[bad, "cand_mass"].isna().all() and any(line.startswith("ZFRAG warning") for line in frag.lines(hurt))
    pd.testing.assert_frame_equal(lost[~bad].reset_index(drop=True), t[~bad.to_numpy()].reset_index(drop=True))
    monkeypatch.setattr(frag, "columns", lambda *a, **k: 1 / 0)
    with pytest.raises(RuntimeError, match="molecules broke"):
        frag.run(w["cache"], w["folds"], tmp / "bench", tmp / "frag4", procs=1)


# ---- from the bench to a query file ---------------------------------------------------------------------
_PHASE: dict = {}


def build_phase(tmp_path_factory) -> dict:
    """A world of fragment spectra, a small encoder, the lanes, Phase 1 with the fragments' columns, the pack, a query
    file. Built once per run: the judge's tests (test_zero_judge) go on from it."""
    if not _PHASE:
        _PHASE.update(_build_phase(tmp_path_factory))
    return _PHASE


@pytest.fixture(scope="module")
def phase(tmp_path_factory):
    return build_phase(tmp_path_factory)


def _build_phase(tmp_path_factory) -> dict:
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")
    from casmi26.zero import encoder, libev, rank, table
    from test_zero_infer import query_file

    tmp = tmp_path_factory.mktemp("fragphase")
    w = frag_world(tmp, n=700, extra=200, bronze=90)
    cache = w["cache"]
    cfg = encoder.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=64, k_known=12,
                         k_bank=6, batch=16, warmup=5)
    enc = tmp / "enc"
    encoder.train(cache, enc, "fold", minutes=0, steps=60, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=30)
    lanes.run(w["folds"], enc / "panel_pred_fold.npz", tmp / "bench", coconut=w["coconut"], pubchem=w["pubchem"], ckpt=enc / "enc_fold.pt",
              worlds=("B", "C", "D"), device="cpu")
    libev.run(cache, w["folds"], tmp / "bench", tmp / "rank", procs=2)
    frag.run(cache, w["folds"], tmp / "bench", tmp / "rank", procs=2)
    t = table.build(w["folds"], tmp / "bench", tmp / "rank", cache, tmp / "rank", frag=tmp / "rank")
    res = rank.run(tmp / "rank", w["folds"], tmp / "bench", tmp / "rank", procs=2, rounds=30)
    pack = tmp / "pack"
    pack.mkdir()
    shutil.copy(enc / "enc_fold.pt", pack / "enc_all.pt")
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(tmp / "rank" / name, pack / name)
    shutil.copy(tmp / "bench" / "bench.json", pack / "bench.json")
    shutil.copy(w["folds"] / "molecules.parquet", pack / "molecules.parquet")
    shutil.copy(w["coconut"], pack / "coconut.parquet")
    shutil.copytree(cache, pack / "lib")
    data = Data(cache)
    panel = bench.load_panel(w["folds"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    file_row = pd.read_parquet(cache / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    enveda = np.isin(np.array(data.meta["libs"], dtype=object), libev.ENVEDA_LIBS)
    asked, rows, ids = [], [], []
    for m, role in zip(panel.frame["mol"], panel.frame["role"]):
        q = data.query_rows(index[m], cfg.max_spec)
        if role in ("gold", "silver") and len(q) and enveda[data.row_lib[q]].all() and len(asked) < 60:
            asked.append(m)
            rows += file_row[q].tolist()
            ids += [m] * len(q)
    test = query_file(tmp / "test.parquet", w["data"] / "train.parquet", np.array(rows), ids)
    return {"w": w, "tmp": tmp, "pack": pack, "table": t, "rank": res, "asked": asked, "test": test, "enc": enc}


def test_the_rankers_read_the_fragments_and_say_what_they_are_worth(phase):
    from casmi26.zero import table

    t, res = phase["table"], phase["rank"]
    assert set(table.FRAG) <= set(t.columns) and {"mass_ppm", "cand_mass", "frag_top"} <= set(t.columns)
    assert set(table.FEAS) <= set(t.columns)
    assert table.features("K", t.columns) == table.FEATURES["K"] + table.FRAG + table.FEAS \
        and table.features("P", t.columns) == table.FEATURES["P"] + table.FRAG + table.FEAS
    assert table.features("K", t.columns, without=("frag", "feas")) == table.FEATURES["K"] == table.features("K", ["fp", "frag_pars"])
    assert table.features("K", t.columns, without=("feas",)) == table.FEATURES["K"] + table.FRAG
    assert len(table.features("K", t.columns)) <= 40                                  # the ceiling for a ranker's columns: the plan's 30 and the 6 of feas
    mono = dict(zip(table.features("P", t.columns), table.monotone(table.features("P", t.columns))))
    assert mono["frag_pars"] == mono["frag_one"] == mono["frag_z"] == 1 and mono["frag_cut"] == -1
    assert mono["frag_top"] == mono["frag_one_z"] == mono["frag_top_z"] == mono["frag_gap"] == 1
    assert mono["frag_cut_z"] == mono["frag_lr"] == -1
    assert "mass_ppm" not in table.features("K", t.columns)                           # in the table, not a ranker's column
    # one structure, one value, in every world; frag_z is the spread inside the set
    per = t.dropna(subset=["frag_pars"]).groupby(["mol", "smiles"])["frag_pars"].nunique()
    assert per.max() == 1 and t["frag_pars"].notna().mean() > 0.95
    g = t[t["gid"] == t["gid"].iloc[0]]
    if g["frag_pars"].notna().sum() > 1 and g["frag_pars"].std(ddof=0) > 1e-6:
        want = (g["frag_pars"] - g["frag_pars"].mean()) / g["frag_pars"].std(ddof=0)
        assert np.allclose(g["frag_z"], want, atol=1e-4)
    # the candidate-relative columns: the one that explains the most has frag_gap 0 and frag_lr 0, and the spreads of
    # the other three measurements are the spreads of their own column, not of frag_pars
    best = g["frag_pars"].max()
    if g["frag_pars"].notna().sum() > 1:
        lead = g["frag_pars"] == best
        assert np.allclose(g.loc[lead, "frag_gap"], 0.0, atol=1e-6) and (g.loc[lead, "frag_lr"] == 0.0).all()
        assert (g["frag_gap"].dropna() <= 1e-6).all() and (g["frag_lr"].dropna() >= 0.0).all()
    for raw, rel in (("frag_one", "frag_one_z"), ("frag_top", "frag_top_z"), ("frag_cut", "frag_cut_z")):
        if g[raw].notna().sum() > 1 and g[raw].std(ddof=0) > 1e-6:
            want = (g[raw] - g[raw].mean()) / g[raw].std(ddof=0)
            assert np.allclose(g[rel], want, atol=1e-4), rel
    assert (t["mass_ppm"].abs().dropna() < lanes.PPM + 1).all()
    info = t.attrs["info"]["frag"]
    assert info["with_value"] > 0.95 and all(d["first"] > d["chance"] for d in info["sets"].values())
    assert all(d["first"] > d["chance"] for d in info["sets_gap"].values())           # the relative form is at least as telling
    assert any(line.startswith("ZTABLE fragments") for line in table.lines(t.attrs["info"]))
    assert any("frag_gap" in line for line in table.lines(t.attrs["info"]))
    # the rankers: the columns are read, and the page says what they are worth
    assert res["features"]["K"] == table.features("K", t.columns) and res["optional"] == ["frag", "feas"]
    assert {"ranker K and P", "ranker without frag", "ranker without feas"} <= set(res["variants"])
    assert sum(res["gain"]["P"].get(c, 0.0) for c in (*table.FRAG, *table.FEAS)) > 0.1   # spectra made of pieces: the pieces decide
    full, bare = res["variants"]["ranker K and P"], res["variants"]["ranker without the pieces"]
    assert full["worlds"]["C"]["silver"]["mrr"] > bare["worlds"]["C"]["silver"]["mrr"] + 0.03


def test_a_query_file_gets_the_fragments_of_the_bench(phase, monkeypatch):
    from casmi26.zero import infer, table

    out = phase["tmp"] / "main" / "submission.csv"
    info = infer.run(phase["test"], phase["pack"], out, pubchem=phase["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["K_by"] == "ranker" and info["fragments"]["with_value"] > 0.95
    assert any(line.startswith("ZINFER fragments") for line in infer.lines(info))
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = phase["table"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(phase["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100
    assert (both["smiles"] == both["smiles_q"]).all()
    for c in ("frag_pars", "frag_one", "frag_top", "frag_cut"):
        assert np.allclose(both[c], both[f"{c}_q"], atol=1e-6, equal_nan=True), c
    assert np.allclose(both["cand_mass"], both["cand_mass_q"], atol=1e-9, equal_nan=True)
    assert np.allclose(both["frag_z"], both["frag_z_q"], atol=1e-4, equal_nan=True)
    assert np.allclose(both["mass_ppm"], both["mass_ppm_q"], atol=0.02, equal_nan=True)
    assert set(json.loads((phase["pack"] / "rank.json").read_text())["features"]["K"]) <= set(got.columns)

    # ---- a molecule whose pieces break loses the pieces only; told to stop at the first error, the run stops
    real = infer.zfrag.columns
    calls = {"n": 0}

    def broken(frs, spectra, got=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("no pieces today")
        return real(frs, spectra, got)

    monkeypatch.setattr(infer.zfrag, "columns", broken)
    again = infer.run(phase["test"], phase["pack"], phase["tmp"] / "one" / "submission.csv", pubchem=phase["w"]["pubchem"], procs=1, device="cpu")
    assert [f["step"] for f in again["failed"]] == ["fragments"] and again["fallbacks"] == [] and again["molecules"] == len(phase["asked"])
    lost = pd.read_parquet(phase["tmp"] / "one" / "zinfer_candidates.parquet")
    bad = lost[lost["molecule_id"] == again["failed"][0]["molecule"]]
    assert len(bad) and bad["frag_pars"].isna().all() and lost.loc[lost["molecule_id"] != again["failed"][0]["molecule"], "frag_pars"].notna().mean() > 0.95
    assert pd.read_csv(phase["tmp"] / "one" / "submission.csv")["molecule_id"].tolist() == phase["asked"]
    calls["n"] = 0
    with pytest.raises(RuntimeError, match="no pieces today"):
        infer.run(phase["test"], phase["pack"], phase["tmp"] / "two" / "submission.csv", pubchem=phase["w"]["pubchem"], procs=1, errors="raise",
                  device="cpu")

    # ---- a pack whose rankers do not read the pieces does not compute them
    old = phase["tmp"] / "pack_old"
    shutil.copytree(phase["pack"], old)
    r = json.loads((old / "rank.json").read_text())
    r["features"] = {k: [c for c in v if c not in table.FRAG + table.FEAS] for k, v in r["features"].items()}
    (old / "rank.json").write_text(json.dumps(r))
    monkeypatch.setattr(infer.zfrag, "columns", real)
    plain = infer.run(phase["test"], old, phase["tmp"] / "old" / "submission.csv", pubchem=phase["w"]["pubchem"], procs=1, errors="stage", device="cpu")
    assert "fragments" not in plain and "frag_pars" not in pd.read_parquet(phase["tmp"] / "old" / "zinfer_candidates.parquet").columns
    assert plain["fallbacks"] == ["the K ranker", "the P ranker"]          # those rankers were trained with the pieces: said, not hidden


def test_a_run_short_of_time_leaves_out_the_pieces_it_did_not_reach(phase):
    from casmi26.zero import infer

    tmp, kw = phase["tmp"], dict(pubchem=phase["w"]["pubchem"], errors="raise", device="cpu")
    for procs in (1, 2):                                                    # all the time it needs: nothing changes, on one core or two
        free = infer.run(phase["test"], phase["pack"], tmp / f"free{procs}" / "submission.csv", procs=procs, **kw)
        timed = infer.run(phase["test"], phase["pack"], tmp / f"timed{procs}" / "submission.csv", procs=procs, hours=4.0, **kw)
        assert free["time"]["hours"] is None and timed["time"]["hours"] == 4.0 and free["time"]["short"] == timed["time"]["short"] == {}
        pd.testing.assert_frame_equal(pd.read_parquet(tmp / f"timed{procs}" / "zinfer_candidates.parquet"),
                                      pd.read_parquet(tmp / f"free{procs}" / "zinfer_candidates.parquet"))
        assert (tmp / f"timed{procs}" / "submission.csv").read_bytes() == (tmp / f"free{procs}" / "submission.csv").read_bytes()
        assert list(timed["time"]["steps"]) == ["queries", "known", "pubchem", "library", "pieces", "rankers", "keys", "files"]
    ref = pd.read_parquet(tmp / "free1" / "zinfer_candidates.parquet")
    n = ref["molecule_id"].nunique()

    none = infer.run(phase["test"], phase["pack"], tmp / "t_none" / "submission.csv", procs=2, hours=1e-9, **kw)     # no time: no pieces
    assert none["time"]["short"] == {"the pieces of K and P": {"left": n, "of": n}} and none["fragments"]["with_value"] == 0.0
    cut = pd.read_parquet(tmp / "t_none" / "zinfer_candidates.parquet")
    assert len(cut) == len(ref) and cut["frag_pars"].isna().all() and cut["cand_mass"].isna().all() and none["failed"] == []
    assert pd.read_csv(tmp / "t_none" / "submission.csv")["molecule_id"].tolist() == phase["asked"]                   # every list is written all the same
    assert any(x.startswith("ZINFER TIME SHORT") and f"the pieces of K and P: {n} of {n} queries not reached" in x for x in infer.lines(none))

    ticks = {"n": 0.0}

    def tick() -> float:                                                    # a clock that moves one second every time it is read
        ticks["n"] += 1.0
        return ticks["n"]

    with pytest.MonkeyPatch.context() as patch:                             # room for three molecules (the clock is read once before each)
        patch.setattr(infer, "time", type("clock", (), {"time": staticmethod(tick)}))
        patch.setattr(infer.Clock, "room", lambda self: 3.5)
        some = infer.run(phase["test"], phase["pack"], tmp / "t_some" / "submission.csv", procs=1, hours=4.0, **kw)
    assert some["time"]["short"] == {"the pieces of K and P": {"left": n - 3, "of": n}}
    part = pd.read_parquet(tmp / "t_some" / "zinfer_candidates.parquet")
    reached = part.groupby("molecule_id")["cand_mass"].apply(lambda x: x.notna().any())
    assert int(reached.sum()) == 3 and len(part) == len(ref)
    by = ["molecule_id", "set", "key14"]
    a = part[part["molecule_id"].isin(reached[reached].index)].sort_values(by).reset_index(drop=True)
    b = ref[ref["molecule_id"].isin(reached[reached].index)].sort_values(by).reset_index(drop=True)
    for c in ("frag_pars", "frag_one", "frag_cut", "frag_z", "cand_mass", "mass_ppm"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c    # the molecules reached: as with all the time
    assert part.loc[~part["molecule_id"].isin(reached[reached].index), "frag_pars"].isna().all()


_REAL: dict = {}


def _dies_on_one(job):
    """casmi26.zero.infer._frag_one in a worker the system kills on one molecule (as it kills one that asks for too much
    memory): every time, or only the first `times` times (a file counts them, the workers share nothing else)."""
    if job[0] == _REAL["victim"] and multiprocessing.current_process().name != "MainProcess":
        count = _REAL.get("count")
        if count is None:
            os._exit(1)
        with open(count, "a") as f:
            f.write("x")
        if os.path.getsize(count) <= _REAL["times"]:
            os._exit(1)
    return _REAL["frag_one"](job)


def test_a_worker_that_dies_does_not_hold_a_run_that_has_a_time_limit(phase, monkeypatch, capsys):
    from casmi26.zero import infer

    tmp, kw = phase["tmp"], dict(pubchem=phase["w"]["pubchem"], errors="raise", device="cpu")
    ref = pd.read_parquet(tmp / "main" / "zinfer_candidates.parquet") if (tmp / "main" / "zinfer_candidates.parquet").exists() else None
    if ref is None:
        infer.run(phase["test"], phase["pack"], tmp / "main" / "submission.csv", procs=2, **kw)
        ref = pd.read_parquet(tmp / "main" / "zinfer_candidates.parquet")
    n = ref["molecule_id"].nunique()
    _REAL.update(frag_one=infer._frag_one, victim=2, count=None)
    monkeypatch.setattr(infer, "_frag_one", _dies_on_one)
    monkeypatch.setattr(infer, "STALL", 60.0)
    began = time.time()
    info = infer.run(phase["test"], phase["pack"], tmp / "dead" / "submission.csv", procs=2, hours=4.0, **kw)       # it ends, and says so
    assert info["time"]["short"] == {"the pieces of K and P": {"left": 1, "of": n}} and info["failed"] == [] and info["fallbacks"] == []
    said = capsys.readouterr().out
    assert said.count("1 worker died, 1 molecules had no answer and are asked again (the queries at the places 2)") == infer.AGAIN
    assert "the pieces STALLED: 1 worker died, 1 molecules are left out" in said and "no answer for" not in said
    assert time.time() - began < 55                                                                               # a death is seen, not waited out
    got = pd.read_parquet(tmp / "dead" / "zinfer_candidates.parquet")
    lost = got["mol"] == 2
    assert lost.any() and got.loc[lost, "cand_mass"].isna().all() and len(got) == len(ref)
    by = ["molecule_id", "set", "key14"]
    a, b = got[~lost].sort_values(by).reset_index(drop=True), ref[ref["mol"] != 2].sort_values(by).reset_index(drop=True)
    for c in ("frag_pars", "frag_one", "frag_cut", "frag_z", "cand_mass"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c                                # the others: as ever
    assert pd.read_csv(tmp / "dead" / "submission.csv")["molecule_id"].tolist() == phase["asked"]
    assert any(x.startswith("ZINFER TIME SHORT") for x in infer.lines(info))
    # a worker that dies once (the memory of a moment): its molecule is asked again and the run is whole
    _REAL.update(count=str(tmp / "deaths.txt"), times=1)
    info = infer.run(phase["test"], phase["pack"], tmp / "once" / "submission.csv", procs=2, hours=4.0, **kw)
    said = capsys.readouterr().out
    assert said.count("are asked again") == 1 and "STALLED" not in said and os.path.getsize(tmp / "deaths.txt") == 2
    assert info["time"]["short"] == {} and info["failed"] == [] and info["fallbacks"] == []
    assert not any("TIME SHORT" in x for x in infer.lines(info))
    once = pd.read_parquet(tmp / "once" / "zinfer_candidates.parquet")
    a, b = once.sort_values(by).reset_index(drop=True), ref.sort_values(by).reset_index(drop=True)
    for c in ("frag_pars", "frag_one", "frag_cut", "frag_z", "cand_mass", "final"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c                                # every molecule: as ever
    assert (tmp / "once" / "submission.csv").read_text() == (tmp / "main" / "submission.csv").read_text()
