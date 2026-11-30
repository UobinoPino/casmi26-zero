"""The encoder's recipe E2 on the world of the judge's tests: the spectra the simulator predicts for COCONUT's natural
products with no measured spectrum (casmi26.zero.simspec), and the encoder that trains on them (--sim-share, --sim).

What must hold: a simulated spectrum is the simulator's own prediction, cleaned as the cache cleans a measured one and
asked as the test's platform asks; the structures are the cache's own COCONUT rows, so the answer of a simulated query
is a row of the known structures; the encoder's fold copy reads only what the simulator's fold copy wrote and never
draws a structure the split hides; a simulated spectrum carries an instrument value no measured one has, never hidden;
without the option the stream and the model are what they were.
"""
import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.chem import ADDUCT_DELTA
from casmi26.zero import encoder, frag, sim, simspec
from casmi26.zero import fp as zfp
from casmi26.zero.encdata import ADDUCTS, CLEAN, ELEMENTS, INSTRUMENTS
from test_zero_judge import build_judged
from test_zero_s2 import S2
from test_zero_sim import CFG as S1

ENC = dict(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=64, k_known=12, k_bank=6, batch=16,
           warmup=5)
SIMULATED = len(INSTRUMENTS)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """On the world of the judge's tests: two small simulators (the one of before and one of the options S2), both
    copies of each, and the spectra the first writes for the natural products of COCONUT."""
    jd = build_judged(tmp_path_factory)
    w, tmp = jd["w"], tmp_path_factory.mktemp("e2")
    kw = dict(structs=tmp / "structs", minutes=0, workers=0, device="cpu", log_every=100)
    for name, cfg in (("s", S1), ("s2", S2)):
        sim.train(w["cache"], w["folds"], tmp / name, "fold", steps=60, eval_minutes=1e9, select=30, rank_select=0, cfg=cfg, **kw)
        sim.train(w["cache"], w["folds"], tmp / name, "all", cfg=cfg, **kw)
    info = simspec.run(w["cache"], w["folds"], tmp / "s", tmp / "spec", coconut=w["coconut"], limit=120, procs=2, device="cpu")
    return {"w": w, "tmp": tmp, "cache": w["cache"], "folds": w["folds"], "coconut": w["coconut"], "spec": tmp / "spec", "info": info}


def read(folder) -> tuple:
    off, mz, it = (np.load(folder / f"spec_{k}.npy") for k in ("off", "mz", "it"))
    return pd.read_parquet(folder / "rows.parquet"), pd.read_parquet(folder / "mols.parquet"), off, mz, it


# ---- one spectrum ---------------------------------------------------------------------------------------------
def test_a_predicted_spectrum_is_cleaned_as_a_measured_one():
    mz = np.array([300.0, 100.0, 150.0, 200.0, 250.0, 100.004])
    share = np.array([0.5, 0.3, 1.0, 0.0, 0.05, 0.1])
    pmz, pit = simspec.spectrum(mz, share)
    # 100.0 and 100.004 are one peak: the shares add, the place is their weighted mean; 200 is not shown; 250 is noise
    assert np.allclose(pmz, [(0.3 * 100.0 + 0.1 * 100.004) / 0.4, 150.0, 300.0]) and np.allclose(pit, [0.16, 1.0, 0.25])
    assert pit.dtype == np.float32 and (np.diff(pmz) > 0).all()
    two = simspec.spectrum(mz, share, keep=2)                    # the two highest, by m/z
    assert np.allclose(two[0], [150.0, 300.0]) and np.allclose(two[1], [1.0, 0.25])
    assert np.allclose(simspec.spectrum(mz, share, keep=99)[0], pmz)
    assert 0.05 * 0.05 < CLEAN["noise"] < 0.08 * 0.08            # a share of 5% of the highest is under the noise, one of 8% above
    assert len(simspec.spectrum(np.array([50.0, 60.0]), np.array([1.0, 0.08]))[0]) == 2
    many = simspec.spectrum(100.0 + np.arange(200.0), np.linspace(1.0, 0.5, 200))
    assert len(many[0]) == CLEAN["max_peaks"] and np.allclose(many[0], 100.0 + np.arange(CLEAN["max_peaks"]))
    assert len(simspec.spectrum(100.0 + np.arange(200.0), np.linspace(1.0, 0.5, 200), keep=1000)[0]) == CLEAN["max_peaks"]
    for nothing in (simspec.spectrum(np.zeros(0), np.zeros(0)), simspec.spectrum(mz, np.zeros(6))):
        assert len(nothing[0]) == len(nothing[1]) == 0
    chain = simspec.spectrum(np.array([100.0, 100.004, 100.008, 100.02]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert np.allclose(chain[0], [100.004, 100.02]) and np.allclose(chain[1], [1.0, 1 / 9])      # neighbours closer than 0.005: one peak


@pytest.mark.parametrize("name", ["s", "s2"])
def test_the_spectrum_written_is_the_one_the_simulator_predicts(made, name):
    """The simulator's own score of a structure against the spectrum written for it is about 1: nothing was lost on
    the way but the noise. And the two copies are asked the same ions."""
    scorers = [sim.Scorer(made["tmp"] / name / f"sim_{c}.pt", "cpu") for c in simspec.COPIES]
    cfg = scorers[0].cfg
    co = simspec.coconut_rows(made["cache"], made["folds"], made["coconut"])
    co = co.iloc[np.linspace(0, len(co) - 1, 12).round().astype(int)]
    structs = [sim.wrong_struct(s, cfg) for s in co["smiles"]]
    assert all(s is not None for s in structs)
    pos, neg, sodium = (ADDUCTS.index(a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+"))
    conds = [(np.array([pos, neg, sodium]), np.array([20.0, 40.0, -1.0], np.float32), m) for m in co["mass"]]
    got = simspec.predict([sc.model for sc in scorers], structs, conds, torch.device("cpu"))
    assert len(got) == 12 and all(len(per) == 3 for per in got)
    own, other, seen = [], [], 0
    for j, per in enumerate(got):
        ex = sim.expand(structs[j], cfg)
        for (mz, p), a, e in zip(per, *conds[j][:2]):
            assert p.shape == (2, len(mz)) == (2, sim.N_TYPE * len(ex["sp_mass"])) and (p >= 0).all()
            prec = float(co["mass"].iat[j]) + ADDUCT_DELTA[ADDUCTS[int(a)]]
            shown = p[0] > 0
            assert np.isfinite(mz[shown]).all() and (mz[shown] < prec - frag.BELOW + 1e-6).all()    # nothing at the precursor
            assert ((p[0] > 0) == (p[1] > 0)).all()                    # the copies differ in the shares, not in the ions
            pmz, pit = simspec.spectrum(mz, p[0])
            if not len(pmz):
                continue
            seen += 1
            spectra = [(pmz, pit, int(a), prec)]
            both = sim.score_structs(scorers[0].model, [structs[j], structs[(j + 5) % 12]], spectra, [float(e)], [simspec.TIMSTOF], torch.device("cpu"))
            own.append(float(both[0])); other.append(float(both[1]))
    assert seen >= 24 and min(own) > 0.93 and np.mean(own) > 0.97   # what is lost: the peaks under the noise
    assert np.mean(other) < np.mean(own) - 0.2                         # another structure does not give that spectrum


# ---- which structures, asked how ------------------------------------------------------------------------------
def test_the_structures_are_the_caches_own_coconut_rows(made, tmp_path):
    data = encoder.Data(made["cache"])
    known = pd.read_parquet(made["cache"] / "known.parquet")
    co = simspec.coconut_rows(made["cache"], made["folds"], made["coconut"], procs=2)
    rows = np.flatnonzero(known["src"].to_numpy() == 1)
    assert len(co) == len(rows) > 100 and (co["known_row"].to_numpy() == rows).all()
    assert (data.known_mol[rows] == -1).all()                           # no molecule of the training file: nothing measured
    assert np.allclose(data.known_mass[rows], co["mass"]) and (co["blocked"].to_numpy() == data.known_blocked[rows]).all()
    known_fp = np.load(made["cache"] / "known_fp.npy")
    assert all(np.array_equal(known_fp[r], zfp.packed(s)) for r, s in zip(rows, co["smiles"]))
    mols = pd.read_parquet(made["folds"] / "molecules.parquet")
    assert not set(co["key14"]) & set(mols["inchikey14"])
    table = pd.read_parquet(made["coconut"])
    other = tmp_path / "other.parquet"
    table[table["key14"] != co["key14"].iat[3]].to_parquet(other, index=False)      # one structure fewer: another table
    with pytest.raises(ValueError, match="not the COCONUT table"):
        simspec.coconut_rows(made["cache"], made["folds"], other)
    moved = table.copy()
    at = np.flatnonzero(moved["key14"].to_numpy() == co["key14"].iat[3])[0]
    moved.loc[moved.index[at], "smiles"] = co["smiles"].iat[4]                      # as many, one with another structure
    moved.to_parquet(other, index=False)
    with pytest.raises(ValueError, match="not the COCONUT table"):
        simspec.coconut_rows(made["cache"], made["folds"], other)


def test_a_query_is_borrowed_from_the_training_molecules_of_the_tests_platform(made):
    data = encoder.Data(made["cache"])
    tmpl, mass = simspec.templates(data)
    assert len(tmpl) == len(mass) > 30
    for adducts, energies, peaks in tmpl:
        assert 1 <= len(adducts) == len(energies) == len(peaks) <= frag.MAX_SPEC
        assert (adducts < encoder.N_TEST_ADDUCTS).all() and (peaks >= 1).all()
    lent = np.flatnonzero((np.diff(data.mol_off) > 0) & (data.mol_role == "train"))
    lent = [m for m in lent if (data.row_inst[data.query_rows(int(m), frag.MAX_SPEC)] == simspec.TIMSTOF).all()
            and (data.row_adduct[data.query_rows(int(m), frag.MAX_SPEC)] < encoder.N_TEST_ADDUCTS).all()]
    assert np.allclose(mass, data.mol_mass[lent])
    q = data.query_rows(int(lent[0]), frag.MAX_SPEC)
    assert (tmpl[0][0] == data.row_adduct[q]).all() and np.allclose(tmpl[0][1], data.row_energy[q]) and (tmpl[0][2] == np.diff(data.off)[q]).all()
    assert all(len(t[0]) == 1 for t in simspec.templates(data, 1)[0])
    assert (data.mol_role != "train").sum() > 50                       # the panel and its margin lend nothing
    data.mol_role = np.where(data.mol_role == "train", "panel", data.mol_role)
    assert simspec.templates(data) == ([], pytest.approx(np.zeros(0)))


def test_the_two_copies_write_the_same_structures_asked_the_same_way(made):
    info, data = made["info"], encoder.Data(made["cache"])
    assert info["instrument"] == SIMULATED == simspec.SIMULATED and info["schema"] == simspec.SCHEMA
    assert info["structures"] + info["uncut"] == 120 and info["uncut"] == 0 and info["limit"] == 120
    assert info["sim"]["name"] == "s" and info["sim"]["fold"]["copy"] == "fold" and info["sim"]["all"]["copy"] == "all"
    assert info["sim"]["all"]["step"] == info["sim"]["fold"]["step"] > 0
    assert 0.5 < info["agree"] <= 1.0 and 0 <= info["short"] <= 1
    rf, mf, off_f, mz_f, it_f = read(made["spec"] / "fold")
    ra, ma, off_a, mz_a, it_a = read(made["spec"] / "all")
    assert mf.drop(columns="n_rows").equals(ma.drop(columns="n_rows")) and len(mf) == 120       # the same structures
    assert info["spectra"] == {"fold": len(rf), "all": len(ra)} and info["peaks"] == {"fold": len(mz_f), "all": len(mz_a)}
    key = ["mol", "adduct", "energy", "precursor"]
    both = rf[key].merge(ra[key].drop_duplicates(), on=key, how="inner")
    assert len(both) > 0.9 * max(len(rf), len(ra))                     # asked the same way (but a spectrum with no peak is not written)
    tmpl, t_mass = simspec.templates(data)
    lo, hi = info["mass_window"]
    assert (lo, hi) == pytest.approx(tuple(np.percentile(t_mass, [0.5, 99.5])))
    known_fp = np.load(made["cache"] / "known_fp.npy")
    from rdkit import Chem

    for r, m, off, mz, it in ((rf, mf, off_f, mz_f, it_f), (ra, ma, off_a, mz_a, it_a)):
        assert ((m["mass"] >= lo) & (m["mass"] <= hi)).all()
        assert (data.known_mol[m["known_row"]] == -1).all() and np.allclose(data.known_mass[m["known_row"]], m["mass"])
        assert (m["blocked"].to_numpy() == data.known_blocked[m["known_row"]]).all() and m["known_row"].is_unique
        assert all(np.array_equal(known_fp[k], zfp.packed(s)) for k, s in zip(m["known_row"][:20], m["smiles"][:20]))
        for s, counts in zip(m["smiles"][:20], m[[f"n_{e}" for e in ELEMENTS]].to_numpy()[:20]):
            atoms = [a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(s)).GetAtoms()]
            assert [atoms.count(e) for e in ELEMENTS] == counts.tolist()
        assert (m["n_rows"].to_numpy() == np.bincount(r["mol"], minlength=len(m))).all() and (m["n_rows"] > 0).mean() > 0.9
        assert len(off) == len(r) + 1 and off[-1] == len(mz) == len(it) and (np.diff(off) == r["n_peaks"]).all()
        assert (r["n_peaks"] >= 1).all() and (r["n_peaks"] <= CLEAN["max_peaks"]).all() and it.dtype == np.float16
        assert (r["adduct"] < encoder.N_TEST_ADDUCTS).all() and np.allclose(r["mass"], m["mass"].to_numpy()[r["mol"]])
        assert np.allclose(r["precursor"], r["mass"] + np.array([ADDUCT_DELTA[ADDUCTS[a]] for a in r["adduct"]]))
        shapes = {(tuple(a), tuple(np.round(e, 3))) for a, e, _ in tmpl}                # every structure's rows are (part of) one borrowed query
        assert all(any(set(zip(g["adduct"], np.round(g["energy"], 3))) <= set(zip(a, e)) for a, e in shapes) for _, g in list(r.groupby("mol"))[:30])
        for k in range(len(r)):
            a, b = off[k], off[k + 1]
            assert (np.diff(mz[a:b]) >= CLEAN["min_diff_da"] - 1e-9).all() and mz[b - 1] < r["precursor"][k] - frag.BELOW + 1e-6
            assert float(it[a:b].max()) == 1.0 and float(it[a:b].min()) >= CLEAN["noise"] * 0.99
    borrowed_peaks = np.concatenate([p for _, _, p in tmpl])
    assert rf["n_peaks"].max() <= borrowed_peaks.max()                 # never more peaks than the borrowed spectrum was left with


def test_the_spectra_are_kept_until_something_they_were_made_from_changes(made, tmp_path, capsys):
    kw = dict(limit=15, procs=1, device="cpu")
    out = tmp_path / "spec"
    first = simspec.run(made["cache"], made["folds"], made["tmp"] / "s2", out, coconut=made["coconut"], **kw)
    text = capsys.readouterr().out
    zl = [line for line in text.splitlines() if line.startswith("ZSIMSPEC")]
    assert zl == simspec.lines(first) and len(zl) == 6
    assert "15 natural products of COCONUT without a measured spectrum" in zl[0] and "0 structures could not be cut" in zl[0]
    assert "the simulator s2: fold copy at step" in zl[1] and "third" in zl[1]            # what sets this simulator apart is said
    assert "[M+H]+" in zl[2] and "cosine" in zl[4] and str(out) in zl[5]
    assert first["structures"] == 15 and first["sim"]["name"] == "s2"
    stamp = (out / "fold" / "spec_mz.npy").stat().st_mtime_ns
    again = simspec.run(made["cache"], made["folds"], made["tmp"] / "s2", out, **kw)       # the table's place: read from the cache
    assert "simulator and options: kept" in capsys.readouterr().out and again == json.loads((out / "meta.json").read_text())
    assert again["signature"] == first["signature"] and (out / "fold" / "spec_mz.npy").stat().st_mtime_ns == stamp
    other = simspec.run(made["cache"], made["folds"], made["tmp"] / "s2", out, seed=1, **kw)
    assert "simulator and options: kept" not in capsys.readouterr().out and other["signature"] != first["signature"]
    drawn = pd.read_parquet(out / "fold" / "mols.parquet")["known_row"]
    assert len(drawn) == 15 and set(drawn) != set(pd.read_parquet(made["spec"] / "fold" / "mols.parquet")["known_row"][:15])
    more = simspec.run(made["cache"], made["folds"], made["tmp"] / "s2", out, seed=1, limit=10_000, procs=2, device="cpu")
    co = simspec.coconut_rows(made["cache"], made["folds"], made["coconut"])
    lo, hi = more["mass_window"]
    assert more["structures"] + more["uncut"] == int(((co["mass"] >= lo) & (co["mass"] <= hi)).sum()) < len(co)   # all of the window
    assert [simspec.sim_name(d) for d in ("/r/zero/sim", "/r/zero/sim-s2", "/r/zero/sim-s2_s1", "/t/s")] == ["base", "s2", "s2_s1", "s"]


def test_what_the_simulation_refuses(made, tmp_path):
    kw = dict(coconut=made["coconut"], limit=10, device="cpu")
    one = tmp_path / "one"
    one.mkdir()
    shutil.copyfile(made["tmp"] / "s" / "sim_fold.pt", one / "sim_fold.pt")
    with pytest.raises(FileNotFoundError, match="both copies"):
        simspec.run(made["cache"], made["folds"], one, tmp_path / "o1", **kw)
    shutil.copyfile(made["tmp"] / "s" / "sim_fold.pt", one / "sim_all.pt")                 # the fold copy under the all copy's name
    with pytest.raises(ValueError, match="is the simulator's fold copy"):
        simspec.run(made["cache"], made["folds"], one, tmp_path / "o1", **kw)
    shutil.copyfile(made["tmp"] / "s2" / "sim_all.pt", one / "sim_all.pt")                 # two simulators that cut differently
    with pytest.raises(ValueError, match="cut their structures differently"):
        simspec.run(made["cache"], made["folds"], one, tmp_path / "o1", **kw)
    assert not (tmp_path / "o1" / "meta.json").exists()
    with pytest.raises(FileNotFoundError, match="--coconut"):
        simspec.run(made["cache"], made["folds"], made["tmp"] / "s", tmp_path / "o1", coconut=tmp_path / "nowhere.parquet", limit=10, device="cpu")


# ---- the encoder reads them -----------------------------------------------------------------------------------
def test_the_encoder_reads_a_copy_and_refuses_what_is_not_its_own(made, tmp_path):
    data = encoder.Data(made["cache"])
    for copy in simspec.COPIES:
        s = encoder.Simulated(made["spec"], data, copy)
        r, m, off, mz, it = read(made["spec"] / copy)
        assert (s.row_inst == SIMULATED).all() and s.row_known.all() and (s.row_lib == 0).all()
        assert (s.mol_known == m["known_row"]).all() and (s.mol_blocked == m["blocked"]).all() and len(s.mol_off) == len(m) + 1
        for j in (0, 7, len(m) - 1):
            rows = s.rows_of(j)
            assert (s.row_mol[rows] == j).all() and len(rows) == m["n_rows"][j]
        j = int(np.flatnonzero(m["n_rows"] > 0)[0])
        cfg = encoder.Config(**ENC, hide_inst=1.0)
        tok = s.tokens(s.rows_of(j), cfg)
        assert (tok["ins"] == SIMULATED).all() and tok["nspec"] == m["n_rows"][j] and len(tok["mz"]) <= cfg.max_tokens
        assert abs(tok["mass"] - m["mass"][j]) < 1e-6 and np.allclose(s.mol_elem[j] * encoder.ELEMENT_SCALE, m[[f"n_{e}" for e in ELEMENTS]].to_numpy()[j])
        k = int(s.rows_of(j)[0])
        assert np.allclose(tok["mz"][: off[k + 1] - off[k]], mz[off[k] : off[k + 1]]) and np.allclose(tok["nl"][0], r["precursor"][k] - mz[off[k]])
    with pytest.raises(FileNotFoundError, match="simspec"):
        encoder.Simulated(tmp_path / "nothing", data, "fold")

    def changed(name: str, change) -> None:
        d = tmp_path / name
        shutil.copytree(made["spec"], d)
        info = json.loads((d / "meta.json").read_text())
        change(info, d)
        (d / "meta.json").write_text(json.dumps(info))

    changed("split", lambda info, d: info["signature"]["cache"].__setitem__(0, "another split"))
    with pytest.raises(ValueError, match="another cache or another split"):
        encoder.Simulated(tmp_path / "split", data, "fold")
    changed("copy", lambda info, d: info["sim"]["fold"].__setitem__("copy", "all"))       # the all copy's spectra under the fold copy's name
    with pytest.raises(ValueError, match="simulator's all copy wrote"):
        encoder.Simulated(tmp_path / "copy", data, "fold")
    assert len(encoder.Simulated(tmp_path / "copy", data, "all").mol_known) == 120

    def other_rows(info, d):
        m = pd.read_parquet(d / "fold" / "mols.parquet")
        m["known_row"] = m["known_row"].to_numpy()[::-1].copy()
        m.to_parquet(d / "fold" / "mols.parquet", index=False)

    changed("rows", other_rows)
    with pytest.raises(ValueError, match="does not fit the known structures"):
        encoder.Simulated(tmp_path / "rows", data, "fold")


def hidden_some(made) -> str:
    """The spectra with a third of their structures marked as hidden by the split: this world's COCONUT hides too few."""
    d = made["tmp"] / "spec_hidden"
    if not d.exists():
        shutil.copytree(made["spec"], d)
        for copy in simspec.COPIES:
            m = pd.read_parquet(d / copy / "mols.parquet")
            m["blocked"] = np.arange(len(m)) % 3 == 0
            m.to_parquet(d / copy / "mols.parquet", index=False)
    return d


def test_the_stream_draws_simulated_queries_and_the_fold_copy_keeps_its_promise(made):
    data = encoder.Data(made["cache"])
    plain = encoder.Config(**ENC)
    cfg = replace(plain, sim_share=0.3, hide_inst=0.5)
    assert plain.sim_share == 0.0
    with pytest.raises(ValueError, match="sim_share needs"):
        encoder.make_stream(data, cfg, "fold", seed=0)
    folder = hidden_some(made)
    for copy in simspec.COPIES:
        s = encoder.Simulated(folder, data, copy)
        base = next(iter(encoder.make_stream(data, plain, copy, seed=3)))
        same = next(iter(encoder.make_stream(data, plain, copy, seed=3, sim=s)))       # the option off: the stream is what it was
        assert base.keys() == same.keys() and all((base[k] == same[k]).all() for k in base) and (base["ins"] < SIMULATED).all()
        stream = encoder.make_stream(data, cfg, copy, seed=1, sim=s)
        has = np.diff(s.mol_off) > 0
        assert (stream.sim_pool == np.flatnonzero(has & ~s.mol_blocked if copy == "fold" else has)).all()
        assert s.mol_blocked[stream.sim_pool].any() == (copy == "all") and len(stream.sim_pool) > 50
        batches = [b for _, b in zip(range(32), iter(stream))]
        pos = torch.cat([b["pos"] for b in batches]).numpy()
        simulated = data.known_mol[pos] == -1                       # the answer is a structure with no measured spectrum
        marked = torch.cat([((b["ins"] == SIMULATED) | ~b["mask"]).all(1) for b in batches]).numpy()
        some = torch.cat([((b["ins"] == SIMULATED) & b["mask"]).any(1) for b in batches]).numpy()
        hidden = torch.cat([((b["ins"] == -1) & b["mask"]).any(1) for b in batches]).numpy()
        assert (marked == simulated).all() and (some == simulated).all()             # the whole query carries the value, and only it
        assert abs(simulated.mean() - 0.3) < 0.07
        assert not hidden[simulated].any() and 0.3 < hidden[~simulated].mean() < 0.7   # what says `simulated` is never hidden
        drawn = set(pos[simulated].tolist())
        assert drawn <= set(s.mol_known[stream.sim_pool].tolist()) and len(drawn) > 40
        neg = torch.cat([b["neg"] for b in batches]).numpy()
        assert not (neg == pos[:, None]).any()                                          # the answer is not among its own decoys
        if copy == "fold":
            assert not data.known_blocked[np.unique(neg[neg >= 0])].any()
        elem = torch.cat([b["elem"] for b in batches]).numpy()[simulated]
        assert (elem.sum(1) > 0).all()


def test_the_encoder_trains_both_copies_on_measured_and_simulated_spectra(made, capsys):
    out = made["tmp"] / "enc_e2"
    cfg = encoder.Config(**ENC, sim_share=0.3)
    kw = dict(minutes=0, workers=0, cfg=cfg, device="cpu", log_every=20, sim=made["spec"])
    fold = encoder.train(made["cache"], out, "fold", steps=40, eval_minutes=1e9, select=20, **kw)
    text = capsys.readouterr().out
    line = next(x for x in text.splitlines() if "simulated spectra:" in x)
    assert "written by the fold copy of the simulator s at its step" in line and "30% of the training queries" in line
    every = encoder.train(made["cache"], out, "all", steps=40, eval_minutes=1e9, select=20, **kw)
    assert "written by the all copy of the simulator s" in capsys.readouterr().out
    encoder.pick(out)
    assert fold["best_step"] in (20, 40) and every["steps"] == 40
    data = encoder.Data(made["cache"])
    for name in ("enc_fold.pt", "enc_all.pt"):
        state = torch.load(out / name, map_location="cpu", weights_only=False)
        assert state["cfg"]["sim_share"] == 0.3 and state["model"]["inst.weight"].shape == (SIMULATED + 1, ENC["d"])
        model = encoder.build_model(encoder.Config(**state["cfg"]))                 # as the bench and Kaggle build it
        model.load_state_dict(state["model"])
        z, e, _ = encoder.embed(model.eval(), data, np.arange(6), encoder.Config(**state["cfg"]), torch.device("cpu"), amp=False)
        assert z.shape[0] == 6 and np.isfinite(z).all()                             # measured queries: their own instrument values
    old = {k: v for k, v in state["cfg"].items() if k != "sim_share"}                # a model saved before the option
    assert encoder.Config(**old).sim_share == 0 and encoder.build_model(encoder.Config(**old)).inst.num_embeddings == len(INSTRUMENTS)
    assert json.loads((out / "enc_fold.json").read_text())["cfg"]["sim_share"] == 0.3


def test_what_the_training_refuses_and_the_command_line(made, tmp_path, capsys):
    kw = dict(minutes=0, steps=4, workers=0, device="cpu")
    with pytest.raises(ValueError, match="needs the simulated spectra"):
        encoder.train(made["cache"], tmp_path / "a", "fold", cfg=encoder.Config(**ENC, sim_share=0.3), **kw)
    with pytest.raises(ValueError, match="a chance below 1"):
        encoder.train(made["cache"], tmp_path / "a", "fold", cfg=encoder.Config(**ENC, sim_share=1.0), sim=made["spec"], **kw)
    plain = encoder.train(made["cache"], tmp_path / "a", "fold", cfg=encoder.Config(**ENC), sim=made["spec"], eval_minutes=1e9, select=20, **kw)
    assert "simulated spectra" not in capsys.readouterr().out and plain["cfg"]["sim_share"] == 0.0      # --sim alone asks for nothing
    assert torch.load(tmp_path / "a" / "enc_fold.pt", map_location="cpu", weights_only=False)["model"]["inst.weight"].shape[0] == len(INSTRUMENTS)

    spec = tmp_path / "spec"
    simspec.cli(["--cache", str(made["cache"]), "--folds", str(made["folds"]), "--sim", str(made["tmp"] / "s"), "--out", str(spec),
                 "--coconut", str(made["coconut"]), "--limit", "40", "--procs", "1", "--device", "cpu", "--seed", "2"])
    assert capsys.readouterr().out.count("ZSIMSPEC") == 6 and json.loads((spec / "meta.json").read_text())["seed"] == 2
    small = ["--d", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--batch", "16", "--warmup", "2", "--k-known", "12", "--k-bank", "6",
             "--max-tokens", "64"]
    for copy in simspec.COPIES:
        encoder.cli(["train", "--cache", str(made["cache"]), "--out", str(tmp_path / "b"), "--copy", copy, "--minutes", "0", "--steps", "6",
                     "--workers", "0", "--eval-minutes", "1e9", "--select", "20", "--sim-share", "0.5", "--sim", str(spec), *small])
        assert f"written by the {copy} copy of the simulator s" in capsys.readouterr().out
    state = torch.load(tmp_path / "b" / "enc_fold.pt", map_location="cpu", weights_only=False)
    assert state["cfg"]["sim_share"] == 0.5 and state["model"]["inst.weight"].shape[0] == SIMULATED + 1
