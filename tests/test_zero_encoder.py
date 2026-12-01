"""The encoder E on a small synthetic world: the fingerprint, the cache, the two copies, what the fold copy may see.

The world's spectra are written from the structure (one peak per fingerprint bit), so a model that reads them can find
an unseen molecule among its isomers: `world` is also what a longer learning run uses to prove the whole chain.
"""
import json
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi26.chem import ADDUCT_DELTA, formula_mass
from casmi26.zero import encdata, folds
from casmi26.zero import fp as zfp

STARTS = ["c1ccccc1", "Cc1ccccc1", "Oc1ccc(cc1)", "COc1ccc(cc1)", "CC", "CCC", "CC(C)", "OC(=O)C", "NC", "Clc1ccc(cc1)",
          "c1ccncc1", "C1CCCCC1", "OCC", "Fc1ccc(cc1)", "CC(=O)", "c1ccc2ccccc2c1", "CSC", "NC(=O)C", "O=C(O)c1ccc(cc1)"]
MIDDLES = ["", "C", "CC", "O", "C(=O)N", "C(=O)O", "NC(=O)", "S", "CO", "c1ccc(cc1)", "C(C)", "C(O)", "N(C)", "OC", "C=C",
           "C(=O)", "NC", "c1cc(O)c(cc1)", "CCC", "C(N)"]
ENDS = ["c1ccccc1", "c1ccc(O)cc1", "c1ccncc1", "C(=O)O", "CO", "N", "c1ccc2ccccc2c1", "C1CCCCC1", "c1ccc(Cl)cc1", "C(F)(F)F",
        "c1ccco1", "c1cccs1", "C#N", "N(C)C", "c1ccc(OC)cc1", "C(C)C", "C(N)=O", "c1ccc(F)cc1", "C1CCNCC1", "CCl", "C(C)(C)C",
        "c1ccc(C)cc1", "C1CCOC1", "c1cc(O)cc(O)c1", "S(C)(=O)=O"]


def molecules(n: int, seed: int = 0) -> pd.DataFrame:
    """n distinct small molecules (many isomers among them): smiles, inchikey14, formula, mass."""
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(seed)
    seen, rows = set(), []
    while len(rows) < n:
        s = (STARTS[rng.integers(len(STARTS))] + MIDDLES[rng.integers(len(MIDDLES))] + MIDDLES[rng.integers(len(MIDDLES))]
             + ENDS[rng.integers(len(ENDS))])
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        key = Chem.MolToInchiKey(mol)[:14]
        if key in seen:
            continue
        seen.add(key)
        formula = CalcMolFormula(mol)
        rows.append({"smiles": Chem.MolToSmiles(mol), "inchikey14": key, "formula": formula, "mass": formula_mass(formula)})
    return pd.DataFrame(rows)


def spectrum(rng, smiles: str, precursor: float):
    """One peak per fingerprint bit of the molecule (each present 4 times in 5), between 30 and 90 Da, and some noise."""
    bits = np.flatnonzero(zfp.unpack(zfp.packed(smiles)))
    bits = bits[rng.random(len(bits)) < 0.8]
    place = np.array([zlib.crc32(f"peak{b}".encode()) % zfp.NBITS for b in bits])   # a fixed place per bit
    mz = np.concatenate([30 + place * (60 / zfp.NBITS) + rng.normal(0, 3e-4, len(bits)), rng.uniform(30, 90, 3), [precursor]])
    it = np.concatenate([rng.lognormal(0, 0.5, len(bits)), rng.uniform(0.02, 0.1, 3), [1.0]])
    order = np.argsort(mz)
    return mz[order].tolist(), (it[order] / it.max()).tolist()


def world(tmp, n: int = 400, extra: int = 150, seed: int = 0, bronze: int = 40) -> dict:
    """train.parquet, COCONUT, PubChem and split Z for n molecules; returns the paths."""
    rng = np.random.default_rng(seed)
    mols = molecules(n + 2 * extra, seed)
    train, coco_only, pub_only = mols.iloc[:n], mols.iloc[n : n + extra], mols.iloc[n + extra :]
    kind = rng.choice(["gold", "enveda", "public", "both"], n, p=[0.05, 0.5, 0.35, 0.1])
    rows = []
    for (_, m), k in zip(train.iterrows(), kind):
        libs = {"gold": ["enveda-np-examples", "gnps"], "enveda": ["enveda-180"], "public": ["gnps", "mona"][: rng.integers(1, 3)],
                "both": ["enveda-180", "mona"]}[k]
        for lib in libs:
            for adduct in rng.choice(["[M+H]+", "[M+H]+", "[M+Na]+", "[M-H]-", "[M-H2O+H]+", "[2M+H]+", "weird"], int(rng.integers(2, 6))):
                ion = {"[2M+H]+": 2 * m["mass"] + ADDUCT_DELTA["[M+H]+"], "weird": m["mass"] + ADDUCT_DELTA["[M+K]+"]}  # one we read, one we cannot
                precursor = ion.get(str(adduct), m["mass"] + ADDUCT_DELTA.get(str(adduct), 0.0)) * (1 + rng.normal(0, 1e-6))
                mz, it = spectrum(rng, m["smiles"], precursor)
                rows.append({"ms2_mzs": mz, "ms2_normalized_intensities": it, "precursor_mz": precursor, "adduct": str(adduct),
                             "ionization_mode": "negative" if str(adduct).endswith("-") else "positive",
                             "instrument_type": "timsTOF" if lib.startswith("enveda") else str(rng.choice(["Orbitrap", "ESI-QTOF", None])),
                             "collision_energy_ev": [float(rng.choice([10.0, 20.0, 40.0]))] if rng.random() < 0.8 else None,
                             "smiles": m["smiles"], "normalized_smiles": m["smiles"], "inchikey14": m["inchikey14"],
                             "molecular_formula": m["formula"], "ingest_lib": lib})
    rows = [rows[i] for i in rng.permutation(len(rows))]
    data = tmp / "data"
    data.mkdir(parents=True)
    types = {"ms2_mzs": pa.list_(pa.float32()), "ms2_normalized_intensities": pa.list_(pa.float32()),
             "collision_energy_ev": pa.list_(pa.float32()), "precursor_mz": pa.float64()}
    pq.write_table(pa.table({c: pa.array([r[c] for r in rows], type=types.get(c)) for c in rows[0]}), data / "train.parquet",
                   row_group_size=256)
    listed = pd.concat([train[np.isin(kind, ["public", "gold"]) & (rng.random(n) < 0.7)], coco_only])
    coconut = tmp / "coconut.parquet"
    pd.DataFrame({"smiles": listed["smiles"], "key14": listed["inchikey14"], "formula": listed["formula"], "mass": listed["mass"]}
                 ).sort_values("mass").to_parquet(coconut, index=False)
    pubchem = tmp / "pubchem_smiles.parquet"
    pc = mols.sort_values("mass").reset_index(drop=True)
    pq.write_table(pa.table({"smiles": pc["smiles"], "key14": pc["inchikey14"], "mass": pc["mass"].astype(np.float32),
                             "cid": np.arange(len(pc))}), pubchem, row_group_size=64)
    split = tmp / "folds"
    folds.build(data, split, coconut, bronze=bronze, margin=0.8, sealed_gold=3, sealed_silver=0.2, sealed_bronze=0.15)
    return {"data": data, "coconut": coconut, "pubchem": pubchem, "folds": split, "pub_only": pub_only}


def test_fingerprint_is_packed_and_unpacked_the_same_way():
    torch = pytest.importorskip("torch")
    smiles = ["CCO", "c1ccccc1O", "not a smiles", None, "CC(=O)Oc1ccccc1C(=O)O"]
    packed, ok = zfp.packed_many(smiles)
    assert packed.shape == (5, zfp.NBYTES) and ok.tolist() == [True, True, False, False, True] and not packed[2].any()
    many, ok2 = zfp.packed_many(smiles * 30, procs=2, chunk=40)
    assert (many == np.tile(packed, (30, 1))).all() and ok2.tolist() == ok.tolist() * 30
    bits = zfp.unpack(packed)
    assert bits.shape == (5, zfp.NBITS) and (zfp.unpack(torch.from_numpy(packed)).numpy() == bits).all()
    from rdkit.Chem import rdFingerprintGenerator

    ref = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=zfp.NBITS).GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[4]))
    assert (bits[4] == ref).all() and 10 < bits[4].sum() < 60
    a, b = zfp.packed("C[C@H](N)C(=O)O"), zfp.packed("C[C@@H](N)C(=O)O")                 # stereo does not reach the fingerprint
    assert (a == b).all() and zfp.packed("") is None


def test_cache_holds_what_the_encoder_reads(tmp_path):
    w = world(tmp_path, n=300, extra=80)
    info = encdata.build(w["data"], w["folds"], tmp_path / "cache", coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    c = tmp_path / "cache"
    rows, mols, known = pd.read_parquet(c / "rows.parquet"), pd.read_parquet(c / "mols.parquet"), pd.read_parquet(c / "known.parquet")
    off, mz, it = np.load(c / "spec_off.npy"), np.load(c / "spec_mz.npy"), np.load(c / "spec_it.npy")
    assert json.loads((c / "meta.json").read_text())["schema"] == encdata.SCHEMA and info["spectra"] == len(rows) == len(off) - 1
    assert len(mz) == len(it) == off[-1] and it.dtype == np.float16 and float(it.max()) == 1.0 and float(it.min()) >= 0.005
    assert (np.maximum.reduceat(it.astype(np.float32), off[:-1]) == 1.0).all()             # relative to each spectrum's base peak
    assert (mz[off[:-1]] >= 30).all() and (np.repeat(rows["precursor"].to_numpy(), np.diff(off)) - mz >= 1.6 - 1e-3).all()
    assert len(mols) == 300 and mols["has_fp"].all() and (mols["n_rows"] > 0).all() and info["molecules_with_spectra"] == 300
    assert np.all(np.diff(known["mass"]) >= 0) and (known["mol"] >= 0).sum() == 300
    fps = np.load(c / "known_fp.npy")
    own = mols["known_row"].to_numpy()
    assert (known["mol"].to_numpy()[own] == np.arange(300)).all()
    assert (fps[own] == zfp.packed_many(mols["parent"].tolist())[0]).all()
    assert np.allclose(known["mass"].to_numpy()[own], mols["mass"], atol=1e-6)
    blocked = known["blocked"].to_numpy()
    assert (blocked[own] == (mols["role"] != "train").to_numpy()).all() and blocked[own].any() and not blocked[own].all()
    assert info["coconut_extra"] == 80 == int((known["src"] == 1).sum())
    bank_mass = np.load(c / "bank_mass.npy")
    assert len(bank_mass) == 160 == info["bank"] and np.all(np.diff(bank_mass) >= 0)       # PubChem minus the training file
    assert set(rows["adduct"]) <= set(range(len(encdata.ADDUCTS))) and (rows["adduct"] == len(encdata.ADDUCTS) - 2).any()   # [2M+H]+
    assert set(rows["inst"]) <= {0, 1, 2, 3} and (rows["inst"] == 0).any() and (rows["inst"] == 3).any()
    known_adduct = rows["adduct_known"].to_numpy()
    true_mass = mols["mass"].to_numpy()[rows["mol"].to_numpy()]
    assert (np.abs(rows["mass"].to_numpy() - true_mass)[known_adduct] < 1e-5 * true_mass[known_adduct]).all()
    assert not known_adduct.all() and (np.abs(rows["mass"].to_numpy() - true_mass)[~known_adduct] > 30).all()   # read as [M+H]+
    assert rows["energy"].isna().any() and rows["energy"].notna().any()
    assert mols.loc[mols["formula"] == "C8H10O", "n_C"].eq(8).all() and encdata.element_counts("C6H5Cl2NO")[[0, 1, 7]].tolist() == [6, 5, 2]


def test_encoder_trains_two_copies_and_the_fold_copy_never_sees_the_panel(tmp_path):
    torch = pytest.importorskip("torch")
    from casmi26.zero import encoder

    w = world(tmp_path, n=300, extra=80)
    cache = tmp_path / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    cfg = encoder.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3,
                         k_known=12, k_bank=6, batch=16, warmup=5)
    data = encoder.Data(cache)

    stream = encoder.make_stream(data, cfg, "fold", seed=0)
    assert set(data.mol_role[stream.pool]) == {"train"} and not data.known_blocked[stream.allowed].any()
    batch = next(iter(stream))
    assert batch["mz"].shape == batch["mask"].shape and batch["mz"].shape[0] == 16 and batch["mz"].shape[1] <= 47
    assert batch["neg"].shape == (16, 12) and batch["negb"].shape == (16, 6) and batch["elem"].shape == (16, len(encdata.ELEMENTS))
    for key in ("pos", "neg"):                                                             # answers and decoys: trainable only
        used = batch[key][batch[key] >= 0].numpy()
        assert not data.known_blocked[used].any()
    assert (batch["neg"] != batch["pos"][:, None]).all()
    assert (batch["nl"][batch["mask"]] > 1.5).all()                                        # every peak sits under its precursor
    both = encoder.make_stream(data, cfg, "all", seed=0)
    assert len(both.pool) == 300 > len(stream.pool) and len(both.allowed) == len(data.known_mass)

    q = data.query_rows(int(np.flatnonzero(data.mol_role == "gold")[0]), 3)                # gold is asked with Enveda's spectra
    assert len(q) <= 3 and {data.meta["libs"][i] for i in data.row_lib[q]} == {"enveda-np-examples"}
    assert (data.row_adduct[q] < encoder.N_TEST_ADDUCTS).all()

    out = tmp_path / "out"
    res = encoder.train(cache, out, "fold", minutes=0, steps=30, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=10)
    assert res["steps"] == 30 and res["best_step"] == 30 and (out / "enc_fold.pt").exists()
    panel = res["panel"]
    assert set(panel) <= {"gold", "silver", "bronze", "every"} and panel["every"]["n"] > 10
    assert 0 <= panel["every"]["both_all"]["mrr25"] <= 1 and panel["every"]["in_window"] > 0.9
    pred = np.load(out / "panel_pred_fold.npz")
    ranks = pd.read_csv(out / "panel_ranks_fold.csv")
    assert pred["z"].shape == (len(ranks), zfp.NBITS) and pred["e"].shape == (len(ranks), 16) and np.isfinite(pred["z"]).all()
    assert (ranks["fold"] >= 0).all() and set(ranks["role"]) <= {"gold", "silver", "bronze"}  # the sealed part is not looked at
    assert (ranks["fp_known"] <= ranks["fp_all"]).all()                                    # more candidates never help

    res2 = encoder.train(cache, out, "all", minutes=0, steps=30, workers=2, cfg=cfg, device="cpu", eval_minutes=1e9, log_every=10)
    assert res2["steps"] == 30 and "panel" not in res2 and (out / "enc_all_step0000030.pt").exists()
    assert encoder.pick(out).name == "enc_all_step0000030.pt" and (out / "enc_all.pt").exists()
    state = torch.load(out / "enc_all.pt", map_location="cpu", weights_only=False)
    model = encoder.build_model(encoder.Config(**state["cfg"]))
    model.load_state_dict(state["model"])
    assert state["copy"] == "all" and state["meta"]["adducts"] == encdata.ADDUCTS and state["meta"]["clean"] == encdata.CLEAN
    z, e, mass = encoder.embed(model, data, np.arange(5), cfg, torch.device("cpu"), amp=False)
    assert z.shape == (5, zfp.NBITS) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
    assert np.allclose(mass, data.mol_mass[:5], rtol=2e-5)


def test_decoys_come_from_the_mass_window():
    from casmi26.zero import encoder

    rng = np.random.default_rng(0)
    mass = np.sort(np.concatenate([np.full(50, 300.0), rng.uniform(100, 600, 500)]))
    lo, hi = encoder.window(mass, 300.0, 10.0)
    assert hi - lo == 50
    d = encoder.draw_decoys(mass, 300.0, 20, 10.0, rng)
    assert len(set(d)) == 20 and ((d >= lo) & (d < hi)).all()                              # enough isomers: only isomers
    d = encoder.draw_decoys(mass, 300.0, 80, 10.0, rng)
    assert len(set(d)) == 80 and set(range(lo, hi)) <= set(d) and d.max() - d.min() == 79  # too few: the nearest in mass
    d = encoder.draw_decoys(mass[:30], 300.0, 40, 10.0, rng)
    assert (d[:30] == np.arange(30)).all() and (d[30:] == -1).all()                        # a table smaller than asked
    assert (encoder.draw_decoys(np.zeros(0), 300.0, 5, 10.0, rng) == -1).all()


def test_a_part_of_a_cross_fit_leaves_its_molecules_out_and_writes_what_it_says_of_them(tmp_path):
    pytest.importorskip("torch")
    from casmi26.zero import encoder, gen

    assert encoder.hold_key("c1ccccc1CCO", "a") == encoder.hold_key("c1ccncc1CN", "b") == "C1CCCCC1"       # one skeleton, one key
    assert encoder.hold_key("CCO", "a") == encoder.hold_key(None, "a") == encoder.hold_key("not a molecule", "a") == "name:a"   # no ring: its name
    got = encoder.hold_parts(["x"] * 5 + ["y"] * 3 + ["z", "w", "v"], 2)
    assert len(set(got[:5])) == 1 and len(set(got[5:8])) == 1 and got[0] != got[5] and sorted(np.bincount(got)) == [5, 6]
    assert (got == encoder.hold_parts(["x"] * 5 + ["y"] * 3 + ["z", "w", "v"], 2)).all()
    w = world(tmp_path, n=300, extra=80)
    cache = tmp_path / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    cfg = encoder.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3,
                         k_known=12, k_bank=6, batch=16, warmup=5)
    data = encoder.Data(cache)
    parts = data.read_parts(w["folds"], 2)
    ok = data.mol_trainable & (data.mol_known >= 0) & (np.diff(data.mol_off) > 0)
    assert set(parts[ok]) == {0, 1} and (parts[~ok] == -1).all() and abs(int((parts == 0).sum()) - int((parts == 1).sum())) <= 1
    whole = encoder.make_stream(data, cfg, "fold", seed=0)
    pools = []
    for k in (0, 1):
        st = encoder.make_stream(data, cfg, "fold", seed=0, held=parts == k)
        owner = data.known_mol[st.allowed]
        assert not (parts[st.pool] == k).any() and not (parts[owner[owner >= 0]] == k).any()       # neither answers nor decoys
        assert len(st.allowed) == len(whole.allowed) - int((parts == k).sum())
        pools.append(set(st.pool.tolist()))
    assert pools[0] | pools[1] == set(whole.pool.tolist()) and not (pools[0] & pools[1])            # every molecule is held once
    with pytest.raises(ValueError, match="fold copy"):
        encoder.train(cache, tmp_path / "no", "all", minutes=0, steps=2, workers=0, cfg=cfg, device="cpu", hold="0/2", folds=w["folds"])
    with pytest.raises(ValueError, match="PART/PARTS"):
        encoder.train(cache, tmp_path / "no", "fold", minutes=0, steps=2, workers=0, cfg=cfg, device="cpu", hold="2/2", folds=w["folds"])
    out = tmp_path / "h1"
    res = encoder.train(cache, out, "fold", minutes=0, steps=20, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=10,
                        folds=w["folds"], hold="1/2", hold_draws=3)
    held = np.flatnonzero(parts == 1)
    h = np.load(out / "held_cond.npz")
    assert h["mol"].tolist() == data.mols["mol"].to_numpy(dtype=object)[held].astype(str).tolist()
    assert h["bits"].shape == (len(held), 3, gen.MAX_BITS) and h["buckets"].shape == h["bits"].shape and h["mass"].shape == (len(held), 3)
    assert int(h["part"]) == 1 and int(h["parts"]) == 2 and int(h["step"]) == res["best_step"]
    assert h["bits"].max() < zfp.NBITS and h["bits"].min() >= -1 and np.allclose(h["mass"][:, 0], data.mol_mass[held], rtol=2e-5)
    filled = (h["bits"] >= 0).sum(2)
    assert (filled[:, 0] > 0).any() and ((h["bits"] >= 0) == (np.arange(gen.MAX_BITS) < filled[..., None])).all()   # the places are filled from the first
    assert res["held"]["n"] == len(held) and res["held"]["draws"] == 3 and 0 <= res["held"]["share"] <= 1 and res["panel_places"]["n"] > 10
    assert any(x.startswith("ZENC held, part 1 of 2") and "the panel (" in x for x in encoder.report(res))
    assert (out / "panel_pred_fold.npz").exists()
