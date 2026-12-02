"""The encoder's recipe E3 on the world of the judge's tests: the wider set of simulated spectra (casmi26.zero.simspec
--mass, --extra, --minutes), the structures of PubChem chosen for it (casmi26.zero.simextra) and the encoder that
trains on them (--sim-extra).

What must hold: nothing of a test file is read, only the three numbers its description gives; the natural products
simulated before are all still there, and the range goes on to the ends given; a structure outside the known ones is
an answer of its own and never a decoy, has the fingerprint of no known structure, and is hidden from the fold copy
when the split's margin says so; what is not reached in the time given is said and never drawn; the checkpoint says
nothing of the option, so whatever reads an encoder reads this one; without the options everything is what it was.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.zero import encoder, simextra, simspec
from casmi26.zero import fp as zfp
from test_zero_e2 import ENC, SIMULATED, made  # noqa: F401 - `made` is the fixture of the E2 tests: the world and its simulators

MASS = (50.0, 180.0, 420.0)        # a described test for this world: wider on both sides than its platform's molecules


@pytest.fixture(scope="module")
def wide(made, tmp_path_factory):  # noqa: F811
    """A table as the generators' (this world's PubChem with a source and a made-up NP-likeness, wrong about three
    training molecules), the structures chosen from it, and the wider set of spectra."""
    tmp = tmp_path_factory.mktemp("e3")
    pc = pd.read_parquet(made["w"]["pubchem"])
    mols = pd.read_parquet(made["folds"] / "molecules.parquet")
    co = pd.read_parquet(made["coconut"])
    src = np.where(pc["key14"].isin(mols["inchikey14"]), 0, np.where(pc["key14"].isin(co["key14"]), 1, 2)).astype(np.int8)
    rng = np.random.default_rng(5)
    table = pd.DataFrame({"smiles": pc["smiles"], "mass": pc["mass"].astype(np.float64), "src": src,
                          "np": np.where(rng.random(len(pc)) < 0.7, 0.8, -0.6).astype(np.float32), "ntok": np.int16(10), "held": False})
    wrong = table[table["src"] == 0].head(3).assign(src=np.int8(2), np=np.float32(1.0))      # known structures listed as PubChem's own
    table = pd.concat([table, wrong], ignore_index=True)
    (tmp / "gen").mkdir()
    table.to_parquet(tmp / "gen" / "mols.parquet", index=False)
    chosen = simextra.build(tmp / "gen" / "mols.parquet", tmp / "extra.parquet", MASS, limit=10_000)
    info = simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp / "spec", coconut=made["coconut"], limit=0, procs=2, device="cpu",
                       mass=MASS, extra=tmp / "extra.parquet")
    return {"tmp": tmp, "table": table, "gen": tmp / "gen" / "mols.parquet", "extra": tmp / "extra.parquet", "chosen": chosen,
            "spec": tmp / "spec", "info": info, "wrong": set(wrong["smiles"])}


def mols_of(folder, copy: str) -> pd.DataFrame:
    return pd.read_parquet(folder / copy / "mols.parquet")


# ---- what is known of the test, and the structures chosen ------------------------------------------------------
def test_the_prior_keeps_the_three_numbers_of_the_description():
    p = simextra.mass_prior(*simextra.TEST_MASS)
    assert simextra.TEST_MASS == (157.0, 348.0, 1159.0) and len(p) == simextra.TEST_MOLECULES == 400 and (np.diff(p) > 0).all()
    assert p[0] == pytest.approx(157.0) and p[-1] == pytest.approx(1159.0) and np.median(p) == pytest.approx(348.0, abs=0.5)
    assert 0.2 < (p > 429).mean() < 0.4 and 0.05 < (p < 247).mean() < 0.15       # what the simulated set of E2 left out
    q = simextra.mass_prior(100.0, 200.0, 400.0, n=11)
    assert q[5] == pytest.approx(200.0) and np.allclose(q[:5] * q[:5:-1], 200.0 ** 2)   # the same width on both sides: symmetric in the log
    for bad in ((348.0, 157.0, 1159.0), (0.0, 10.0, 20.0), (10.0, 20.0, 20.0)):
        with pytest.raises(ValueError, match="mass prior"):
            simextra.mass_prior(*bad)
    with pytest.raises(ValueError, match="mass prior"):
        simextra.mass_prior(1.0, 2.0, 3.0, n=2)


def test_the_weights_give_a_pool_the_masses_asked():
    w = simextra.mass_weights(np.array([100.0, 101.0, 102.0, 200.0]), np.full(10, 100.0), 100.0, 225.0)
    assert np.allclose(w, [0.28, 0.28, 0.28, 0.04])                 # five bins of 25 Da: 0.8 + 0.2 / 5 for the one asked, shared by its three
    even = simextra.mass_weights(np.array([100.0, 101.0, 102.0, 200.0]), np.zeros(0), 100.0, 225.0)
    assert np.allclose(even, [1 / 15, 1 / 15, 1 / 15, 1 / 5])         # nothing asked: every bin the same
    assert len(simextra.mass_weights(np.zeros(0), np.full(3, 100.0), 100.0, 225.0)) == 0
    out = simextra.mass_weights(np.array([50.0, 900.0]), np.full(4, 110.0), 100.0, 225.0)
    assert out[0] > out[1] > 0                                      # outside the range: counted in the bin at its end


def test_the_structures_chosen_are_pubchems_own_that_look_like_natural_products(wide, tmp_path, capsys):
    t, table, info = pd.read_parquet(wide["extra"]), wide["table"], wide["chosen"]
    fit = table[(table["src"] == 2) & (table["np"] > 0) & table["mass"].between(MASS[0], MASS[2])].drop_duplicates("smiles")
    assert list(t.columns) == ["smiles", "key14", "mass", "np", "rank"] and t["key14"].isna().all() and (t["rank"] == 1).all()
    assert len(t) == len(fit) == info["chosen"] == info["np_like"] > 60 and set(t["smiles"]) == set(fit["smiles"])   # fewer than the limit: all
    assert (np.diff(t["mass"]) >= 0).all() and t["smiles"].is_unique
    assert info["pubchem"] == int(((table["src"] == 2) & table["mass"].between(MASS[0], MASS[2])).sum()) > len(t)
    assert info["mass"] == list(MASS) and info["schema"] == simextra.SCHEMA and 0 <= info["prior_above"] <= 1
    out = tmp_path / "x.parquet"
    first = simextra.build(wide["gen"], out, MASS, limit=40, seed=1)
    zl = [line for line in capsys.readouterr().out.splitlines() if line.startswith("ZSIMEXTRA")]
    assert zl == simextra.lines(first) and len(zl) == 3 and "40 structures" in zl[2] and "from 50 to 420 Da, the median at 180" in zl[0]
    got = pd.read_parquet(out)
    assert len(got) == 40 and set(got["smiles"]) < set(fit["smiles"])
    stamp = out.stat().st_mtime_ns
    again = simextra.build(wide["gen"], out, MASS, limit=40, seed=1)
    assert "kept" in capsys.readouterr().out and again == first and out.stat().st_mtime_ns == stamp
    other = simextra.build(wide["gen"], out, MASS, limit=40, seed=2)
    assert other["signature"] != first["signature"] and set(pd.read_parquet(out)["smiles"]) != set(got["smiles"])
    # the masses follow what is asked: a test described low draws lighter structures than one described high
    lo_q, hi_q = np.percentile(fit["mass"], [15, 85])
    light = [pd.read_parquet(out)["mass"].median() for s in range(6) if simextra.build(wide["gen"], out, (MASS[0], lo_q, MASS[2]), limit=30, seed=s)]
    heavy = [pd.read_parquet(out)["mass"].median() for s in range(6) if simextra.build(wide["gen"], out, (MASS[0], hi_q, MASS[2]), limit=30, seed=s)]
    assert np.mean(light) < fit["mass"].median() < np.mean(heavy)
    narrow = simextra.build(wide["gen"], out, (150.0, 160.0, 170.0), limit=0)        # the range is the one given
    assert pd.read_parquet(out)["mass"].between(150.0, 170.0).all() and narrow["chosen"] == int(fit["mass"].between(150.0, 170.0).sum()) > 0
    strict = simextra.build(wide["gen"], out, MASS, limit=0, np_min=0.9)
    assert strict["chosen"] == 3 and set(pd.read_parquet(out)["smiles"]) == wide["wrong"]      # only the three with NP-likeness 1
    with pytest.raises(RuntimeError, match="no structure of PubChem"):
        simextra.build(wide["gen"], out, MASS, np_min=5.0)
    with pytest.raises(FileNotFoundError, match="no table of the generators"):
        simextra.build(tmp_path / "none.parquet", out, MASS)
    table.drop(columns="np").to_parquet(tmp_path / "bad.parquet", index=False)
    with pytest.raises(KeyError, match="not the generators' table"):
        simextra.build(tmp_path / "bad.parquet", out, MASS)
    capsys.readouterr()
    simextra.cli(["--table", str(wide["gen"]), "--out", str(tmp_path / "c.parquet"), "--mass", "50", "180", "420", "--limit", "25", "--seed", "3"])
    assert capsys.readouterr().out.count("ZSIMEXTRA") == 3 and len(pd.read_parquet(tmp_path / "c.parquet")) == 25


# ---- the wider set of spectra ----------------------------------------------------------------------------------
def test_the_wider_set_holds_the_set_of_before_and_goes_on_to_the_ends_given(wide, made, capsys):  # noqa: F811
    info, plain = wide["info"], made["info"]
    assert "wider" not in plain and "wider" not in plain["signature"] and "w" not in mols_of(made["spec"], "fold")   # the set of before: as it was
    w = info["wider"]
    assert info["signature"]["wider"]["mass"] == list(MASS) and w["mass"] == list(MASS) and w["platform_window"] == plain["mass_window"]
    plo, phi = plain["mass_window"]
    assert info["mass_window"] == w["mass_window"] == [min(plo, MASS[0]), max(phi, MASS[2])] and MASS[0] < plo < phi < MASS[2]
    co = simspec.coconut_rows(made["cache"], made["folds"], made["coconut"])
    mf, ma = mols_of(wide["spec"], "fold"), mols_of(wide["spec"], "all")
    same = [c for c in mf.columns if c not in ("n_rows", "w")]
    assert mf[same].equals(ma[same]) and list(mf.columns)[-2:] == ["w", "n_rows"]
    own = (mf["known_row"] >= 0).to_numpy()
    n_co = int(own.sum())
    assert own[:n_co].all() and not own[n_co:].any() and n_co == len(co) == info["structures"] + info["uncut"]   # every COCONUT structure of the range
    assert set(mols_of(made["spec"], "fold")["known_row"]) < set(mf["known_row"][own])                      # with the ones simulated before
    band = mf["mass"].between(plo, phi).to_numpy()
    assert w["coconut_outside_platform"] == int((own & ~band).sum()) > 0
    assert w["coconut_outside_with_spectra"] == int((own & ~band & (mf["n_rows"] > 0).to_numpy()).sum()) > 0
    assert w["left_out"] == 0 and w["heavy"] == simspec.HEAVY and 0 < w["prior_outside_platform"] < 1
    zl = simspec.lines(info)
    assert len(zl) == 9 and all(x.startswith("ZSIMSPEC wider: ") for x in zl[6:]) and "every structure was reached" in zl[8]
    assert "masses from 50 to 420 Da" in zl[6] and "with the median at 180" in zl[6] and str(wide["extra"]) in zl[7]
    # the extra structures: answers of their own, after COCONUT's rows
    ex = mf[~own].reset_index(drop=True)
    table = pd.read_parquet(wide["extra"])
    assert w["extra"] == len(ex) > 40 and (ex["known_row"] == -1).all() and (np.diff(ex["mass"]) >= 0).all() and set(ex["smiles"]) <= set(table["smiles"])
    assert not set(ex["smiles"]) & wide["wrong"] and len(table) - len(ex) >= 3      # a known structure's fingerprint: not an extra one
    known_fp = np.load(made["cache"] / "known_fp.npy")
    taken = {r.tobytes() for r in known_fp}
    for copy in simspec.COPIES:
        x_fp = np.load(wide["spec"] / copy / "extra_fp.npy")
        assert x_fp.shape == (len(ex), zfp.NBYTES) and all(np.array_equal(f, zfp.packed(s)) for f, s in zip(x_fp, ex["smiles"]))
        assert not any(f.tobytes() in taken for f in x_fp) and len({f.tobytes() for f in x_fp}) == len(x_fp)
        m = mols_of(wide["spec"], copy)
        has = (m["n_rows"] > 0).to_numpy()
        assert w["extra_with_spectra"] <= int((has & ~own).sum()) + 2 and (has & ~own).mean() > 0.2
        wt = m["w"].to_numpy(np.float64)
        centres = simextra.mass_prior(*MASS)
        assert (wt[~has] == 0).all() and (wt[has] > 0).all()                      # among the ones with spectra, each pool by itself
        for part in (own & has, ~own & has):
            want = simextra.mass_weights(m["mass"].to_numpy()[part], centres, *info["mass_window"])
            assert np.allclose(wt[part], want / want.mean(), rtol=1e-5) and wt[part].mean() == pytest.approx(1.0, rel=1e-5)
        r = pd.read_parquet(wide["spec"] / copy / "rows.parquet")
        assert (np.bincount(r["mol"], minlength=len(m)) == m["n_rows"]).all() and np.allclose(r["mass"], m["mass"].to_numpy()[r["mol"]])
    assert not (wide["spec"] / "fold" / "extra_fp.npy").samefile(wide["spec"] / "all" / "extra_fp.npy")
    assert not (made["spec"] / "fold" / "extra_fp.npy").exists()


def test_the_splits_margin_hides_an_extra_structure_from_the_fold_copy(wide, made, tmp_path):  # noqa: F811
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    panel = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in pd.read_csv(made["folds"] / "panel.csv")["canon"]]

    def near(smiles, margin):
        return np.array([max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), panel)) >= margin for s in smiles])

    lo, hi = wide["info"]["mass_window"]
    ex, fps = simspec.extra_rows(wide["extra"], made["cache"], made["folds"], made["coconut"], lo, hi, procs=2)
    mf = mols_of(wide["spec"], "fold")
    written = mf[mf["known_row"] < 0].reset_index(drop=True)
    assert ex["smiles"].tolist() == written["smiles"].tolist() and (ex["blocked"].to_numpy() == written["blocked"].to_numpy()).all()
    assert (ex["blocked"].to_numpy() == near(ex["smiles"], 0.8)).all() and wide["info"]["wider"]["extra_blocked"] == int(ex["blocked"].sum())
    loose = tmp_path / "folds"
    shutil.copytree(made["folds"], loose)
    man = json.loads((loose / "manifest.json").read_text())
    man["params"]["margin"] = 0.35                                  # a wider margin: this world's own hides too few to see the rule
    (loose / "manifest.json").write_text(json.dumps(man))
    wider, _ = simspec.extra_rows(wide["extra"], made["cache"], loose, made["coconut"], lo, hi)
    b = wider["blocked"].to_numpy()
    assert wider["smiles"].tolist() == ex["smiles"].tolist() and (b == near(wider["smiles"], 0.35)).all() and b.any() and not b.all()
    few, few_fp = simspec.extra_rows(wide["extra"], made["cache"], made["folds"], made["coconut"], lo, hi, limit=10, seed=3)
    assert 0 < len(few) == len(few_fp) <= 10 and set(few["smiles"]) < set(ex["smiles"])
    part, _ = simspec.extra_rows(wide["extra"], made["cache"], made["folds"], made["coconut"], 150.0, 170.0)
    assert len(part) and part["mass"].between(150.0, 170.0).all()
    with pytest.raises(FileNotFoundError, match="no table of extra structures"):
        simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp_path / "o", coconut=made["coconut"], device="cpu", extra=tmp_path / "none.parquet")


def test_what_is_not_reached_in_the_time_given_is_said_and_never_drawn(wide, made, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "cut"
    info = simspec.run(made["cache"], made["folds"], made["tmp"] / "s", out, coconut=made["coconut"], limit=0, device="cpu", mass=MASS,
                       extra=wide["extra"], minutes=1e-9)
    text = capsys.readouterr().out
    m = mols_of(out, "fold")
    assert info["wider"]["left_out"] == len(m) == len(mols_of(wide["spec"], "fold")) and info["spectra"] == {"fold": 0, "all": 0}
    assert info["structures"] == info["uncut"] == 0 and (m["n_rows"] == 0).all() and "minutes have passed" in text
    assert "structures were not reached in the 1e-09 minutes given" in simspec.lines(info)[8] and info["signature"] != wide["info"]["signature"]
    with pytest.raises(ValueError, match="holds no simulated spectrum"):
        encoder.Simulated(out, encoder.Data(made["cache"]), "fold")
    assert simspec.HEAVY == 700.0


def test_the_wider_set_survives_a_table_or_a_batch_that_breaks(wide, made, tmp_path, capsys, monkeypatch):  # noqa: F811
    kw = dict(coconut=made["coconut"], limit=0, device="cpu", mass=MASS)
    pd.read_parquet(wide["extra"]).drop(columns="mass").to_parquet(tmp_path / "bad.parquet", index=False)
    info = simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp_path / "a", extra=tmp_path / "bad.parquet", **kw)
    text = capsys.readouterr().out
    assert "ZSIMSPEC warning: the structures of" in text and "the set is written without them" in text and "THE TABLE COULD NOT BE READ (KeyError" in text
    assert info["wider"]["extra"] == 0 and "no column mass" in info["wider"]["extra_error"] and not (tmp_path / "a" / "fold" / "extra_fp.npy").exists()
    m = mols_of(tmp_path / "a", "fold")
    assert (m["known_row"] >= 0).all() and len(m) == info["structures"] == wide["info"]["structures"] and (m["n_rows"] > 0).mean() > 0.9
    real, calls = simspec.predict, []

    def once(*a, **k):                     # the first batch breaks
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("out of memory, say")
        return real(*a, **k)

    monkeypatch.setattr(simspec, "predict", once)
    info = simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp_path / "b", extra=wide["extra"], **kw)
    text = capsys.readouterr().out
    assert info["wider"]["broke"] == 48 and "could not be simulated (RuntimeError: out of memory, say)" in text
    assert "48 structures were in a batch that could not be simulated" in simspec.lines(info)[8]
    m = mols_of(tmp_path / "b", "fold")
    assert int((m["n_rows"] == 0).sum()) >= 48 and (m["w"].to_numpy()[(m["n_rows"] == 0).to_numpy()] == 0).all()
    with pytest.raises(RuntimeError, match="out of memory"):       # the set of before: as it was, a batch that breaks stops it
        calls.clear()
        simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp_path / "c", coconut=made["coconut"], limit=60, device="cpu")


# ---- the encoder -----------------------------------------------------------------------------------------------
def marked(wide) -> str:
    """The wider set with every third extra structure hidden by the split and no weight for every other natural product."""
    d = wide["tmp"] / "spec_marked"
    if not d.exists():
        shutil.copytree(wide["spec"], d)
        for copy in simspec.COPIES:
            m = pd.read_parquet(d / copy / "mols.parquet")
            extra = (m["known_row"] < 0).to_numpy()
            m["blocked"] = m["blocked"].to_numpy() | (extra & (np.arange(len(m)) % 3 == 0))
            m["w"] = np.where(~extra & (np.arange(len(m)) % 2 == 0), 0.0, m["w"]).astype(np.float32)
            m.to_parquet(d / copy / "mols.parquet", index=False)
    return d


def test_an_extra_structure_is_an_answer_of_its_own_and_never_a_decoy(wide, made):  # noqa: F811
    data = encoder.Data(made["cache"])
    n_known = len(data.known_mass)
    cfg = encoder.Config(**ENC, sim_share=0.3)
    folder = marked(wide)
    for copy in simspec.COPIES:
        s = encoder.Simulated(folder, data, copy)
        n_x = int(s.mol_extra.sum())
        assert n_x == wide["info"]["wider"]["extra"] and (s.mol_known[s.mol_extra] == n_known + np.arange(n_x)).all()
        assert (s.extra_fp == np.load(folder / copy / "extra_fp.npy")).all() and (s.mol_known[~s.mol_extra] < n_known).all()
        has = np.diff(s.mol_off) > 0
        free = has & ~s.mol_blocked if copy == "fold" else has
        off = encoder.make_stream(data, cfg, copy, seed=1, sim=s)                 # without the option no extra structure is drawn
        assert off.ext_pool is None and (off.sim_pool == np.flatnonzero(free & ~s.mol_extra)).all()
        assert all((b["pos"] < n_known).all() for _, b in zip(range(8), iter(off)))
        stream = encoder.make_stream(data, cfg, copy, seed=1, sim=s, sim_extra=0.2)
        assert (stream.ext_pool == np.flatnonzero(free & s.mol_extra)).all() and (stream.sim_pool == off.sim_pool).all()
        assert s.mol_blocked[stream.ext_pool].any() == (copy == "all") and len(stream.ext_pool) > 15
        assert stream.p_ext == pytest.approx(min(0.2, 0.3 * len(stream.ext_pool) / len(stream.sim_pool)))   # never more often than a natural product
        batches = [b for _, b in zip(range(48), iter(stream))]
        pos = torch.cat([b["pos"] for b in batches]).numpy()
        neg = torch.cat([b["neg"] for b in batches]).numpy()
        extra = pos >= n_known
        natural = ~extra & (data.known_mol[np.minimum(pos, n_known - 1)] == -1)
        assert abs(extra.mean() - stream.p_ext) < 0.04 and abs(natural.mean() - 0.3) < 0.07
        assert (neg < n_known).all()                                               # never a decoy
        whole = torch.cat([((b["ins"] == SIMULATED) | ~b["mask"]).all(1) for b in batches]).numpy()
        assert (whole == (extra | natural)).all()                                  # a simulated query, said as one
        drawn = set((pos[extra] - n_known).tolist())
        allowed = set((s.mol_known[stream.ext_pool] - n_known).tolist())
        assert drawn <= allowed and len(drawn) > 10
        weight = dict(zip(s.mol_known[stream.sim_pool].tolist(), s.mol_w[stream.sim_pool].tolist()))
        seen = set(pos[natural].tolist())
        assert seen <= set(weight) and all(weight[k] > 0 for k in seen) and min(weight.values()) == 0     # no weight: never drawn
        elem = torch.cat([b["elem"] for b in batches]).numpy()[extra]
        assert (elem.sum(1) > 0).all()
    lacking = encoder.make_stream(data, cfg, "fold", seed=1, sim=encoder.Simulated(made["spec"], data, "fold"), sim_extra=0.2)
    assert lacking.ext_missing and lacking.ext_pool is None and lacking.p_ext == 0     # a set written without them: the same
    # they are in the folder and this copy may draw none (the simulation's time ran out before them, or the split hides
    # them all): the stream is the one without the option, and says so
    none = wide["tmp"] / "spec_none"
    shutil.copytree(folder, none)
    m = pd.read_parquet(none / "fold" / "mols.parquet")
    m["blocked"] = m["blocked"].to_numpy() | (m["known_row"] < 0).to_numpy()
    m.to_parquet(none / "fold" / "mols.parquet", index=False)
    s = encoder.Simulated(none, data, "fold")
    without = encoder.make_stream(data, cfg, "fold", seed=1, sim=s, sim_extra=0.2)
    assert without.ext_missing and without.ext_pool is None and without.p_ext == 0 and not encoder.make_stream(data, cfg, "fold", seed=1, sim=s).ext_missing
    assert all((b["pos"] < n_known).all() for _, b in zip(range(8), iter(without)))
    assert not encoder.make_stream(data, cfg, "all", seed=1, sim=encoder.Simulated(none, data, "all"), sim_extra=0.2).ext_missing
    with pytest.raises(ValueError, match="on top of sim_share"):
        encoder.make_stream(data, encoder.Config(**ENC), "fold", seed=1, sim=encoder.Simulated(folder, data, "fold"), sim_extra=0.2)
    shutil.copytree(folder, wide["tmp"] / "spec_broken")
    (wide["tmp"] / "spec_broken" / "fold" / "extra_fp.npy").unlink()
    with pytest.raises(FileNotFoundError, match="has no extra_fp.npy"):
        encoder.Simulated(wide["tmp"] / "spec_broken", data, "fold")
    np.save(wide["tmp"] / "spec_broken" / "fold" / "extra_fp.npy", np.zeros((3, zfp.NBYTES), np.uint8))
    with pytest.raises(ValueError, match="fingerprints for them"):
        encoder.Simulated(wide["tmp"] / "spec_broken", data, "fold")


def test_the_encoder_trains_on_the_wider_set_and_its_checkpoint_says_nothing_of_it(wide, made, tmp_path, capsys):  # noqa: F811
    out = wide["tmp"] / "enc_e3"
    cfg = encoder.Config(**ENC, sim_share=0.3)
    kw = dict(minutes=0, workers=0, cfg=cfg, device="cpu", log_every=20, sim=wide["spec"], sim_extra=0.2)
    fold = encoder.train(made["cache"], out, "fold", steps=40, eval_minutes=1e9, select=20, **kw)
    text = capsys.readouterr().out
    line = next(x for x in text.splitlines() if "simulated spectra, outside the known structures:" in x)
    assert "20% asked" in line and "never decoys" in line and "drawn by the weight its mass has in the test the competition describes" in text
    every = encoder.train(made["cache"], out, "all", steps=40, eval_minutes=1e9, select=20, **kw)
    assert "simulated spectra, outside the known structures:" in capsys.readouterr().out
    encoder.pick(out)
    assert fold["best_step"] in (20, 40) and every["steps"] == 40 and fold["sim_extra"]["asked"] == 0.2 and fold["sim_extra"]["structures"] > 15
    assert 0 < fold["sim_extra"]["share"] <= 0.2 and json.loads((out / "enc_fold.json").read_text())["sim_extra"] == fold["sim_extra"]
    data = encoder.Data(made["cache"])
    plain = torch.load(made["tmp"] / "enc_e2" / "enc_fold.pt", map_location="cpu", weights_only=False) if (made["tmp"] / "enc_e2").exists() else None
    for name in ("enc_fold.pt", "enc_all.pt"):
        state = torch.load(out / name, map_location="cpu", weights_only=False)
        assert "sim_extra" not in state["cfg"] and state["cfg"]["sim_share"] == 0.3     # the keys of a checkpoint of before
        assert plain is None or state["cfg"].keys() == plain["cfg"].keys()
        model = encoder.build_model(encoder.Config(**state["cfg"]))                    # as the bench and Kaggle build it
        model.load_state_dict(state["model"])
        z, e, _ = encoder.embed(model.eval(), data, np.arange(6), encoder.Config(**state["cfg"]), torch.device("cpu"), amp=False)
        assert z.shape[0] == 6 and np.isfinite(z).all()
    few = dict(minutes=0, steps=4, workers=0, device="cpu")
    with pytest.raises(ValueError, match="on top of sim_share"):
        encoder.train(made["cache"], tmp_path / "a", "fold", cfg=encoder.Config(**ENC), sim=wide["spec"], sim_extra=0.2, **few)
    with pytest.raises(ValueError, match="on top of sim_share"):
        encoder.train(made["cache"], tmp_path / "a", "fold", cfg=encoder.Config(**ENC, sim_share=0.5), sim=wide["spec"], sim_extra=0.5, **few)
    capsys.readouterr()
    encoder.train(made["cache"], tmp_path / "a", "fold", cfg=cfg, sim=made["spec"], sim_extra=0.2, eval_minutes=1e9, select=20, **few)
    assert "ZENC warning: --sim-extra 0.2 is asked and no simulated structure outside the known ones" in capsys.readouterr().out
    res = encoder.train(made["cache"], tmp_path / "n", "fold", cfg=cfg, sim=wide["tmp"] / "spec_none", sim_extra=0.2, eval_minutes=1e9, select=20, **few)
    text = capsys.readouterr().out
    assert "ZENC warning: --sim-extra 0.2 is asked and no simulated structure outside the known ones has spectra the fold copy may draw" in text
    assert "sim_extra" not in res and "simulated spectra, outside the known structures" not in text and res["steps"] == 4


def test_the_command_lines(wide, made, tmp_path, capsys):  # noqa: F811
    spec = tmp_path / "spec"
    simspec.cli(["--cache", str(made["cache"]), "--folds", str(made["folds"]), "--sim", str(made["tmp"] / "s"), "--out", str(spec),
                 "--coconut", str(made["coconut"]), "--limit", "0", "--procs", "1", "--device", "cpu", "--mass", "50", "180", "420",
                 "--extra", str(wide["extra"]), "--limit-extra", "30", "--minutes", "30"])
    meta = json.loads((spec / "meta.json").read_text())
    assert capsys.readouterr().out.count("ZSIMSPEC") == 9 and 0 < meta["wider"]["extra"] <= 30 and meta["wider"]["minutes"] == 30
    assert meta["signature"]["wider"] == {"extra": meta["signature"]["wider"]["extra"], "limit_extra": 30, "mass": [50.0, 180.0, 420.0], "minutes": 30.0}
    simspec.cli(["--cache", str(made["cache"]), "--folds", str(made["folds"]), "--sim", str(made["tmp"] / "s"), "--out", str(spec),
                 "--coconut", str(made["coconut"]), "--limit", "0", "--procs", "1", "--device", "cpu", "--mass", "50", "180", "420",
                 "--extra", str(wide["extra"]), "--limit-extra", "30", "--minutes", "30"])
    assert "simulator and options: kept" in capsys.readouterr().out                    # the same job again: nothing is simulated twice
    small = ["--d", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--batch", "16", "--warmup", "2", "--k-known", "12", "--k-bank", "6",
             "--max-tokens", "64"]
    for copy in simspec.COPIES:
        encoder.cli(["train", "--cache", str(made["cache"]), "--out", str(tmp_path / "b"), "--copy", copy, "--minutes", "0", "--steps", "6",
                     "--workers", "0", "--eval-minutes", "1e9", "--select", "20", "--sim-share", "0.4", "--sim", str(spec), "--sim-extra", "0.1", *small])
        text = capsys.readouterr().out
        assert f"written by the {copy} copy of the simulator s" in text and "outside the known structures" in text and "10% asked" in text
    state = torch.load(tmp_path / "b" / "enc_fold.pt", map_location="cpu", weights_only=False)
    assert state["cfg"]["sim_share"] == 0.4 and "sim_extra" not in state["cfg"] and state["model"]["inst.weight"].shape[0] == SIMULATED + 1
