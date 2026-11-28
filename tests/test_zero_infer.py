"""The new pipeline on a query file, against the bench: on Kaggle the rankers must read what they read out of fold.

Panel molecules are asked again through a query file made of the very spectra that play their query on the bench, with
the same encoder. Every step must then give what the bench's files hold: the tokens, the encoder's outputs, the two
sets of candidates, the columns of the evidence table. The one difference is wanted: on a real query the library hides
nothing, so a molecule the training file measured finds its own spectra. The list with lane 4 is the main list with
the derivatives the bench gave the same molecule, as a third set.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")
torch = pytest.importorskip("torch")

from casmi26.metric import metric_key
from casmi26.zero import bench, encdata, encoder, infer, lane4, lanes, libev, rank, table
import test_zero_encoder
from test_zero_encoder import world
from test_zero_rank import FEW

QUERY_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev"]


def query_file(path, train, file_rows: np.ndarray, molecule: list, extra: list | None = None):
    """A test.parquet made of training rows (in the order given), each under a molecule id."""
    t = pq.read_table(train, columns=QUERY_COLUMNS).take(pa.array(file_rows))
    cols = {c: t.column(c).combine_chunks() for c in QUERY_COLUMNS}
    ids = list(molecule)
    if extra:                                                               # hand-made rows after the real ones
        for c in QUERY_COLUMNS:
            cols[c] = pa.concat_arrays([cols[c], pa.array([r[c] for r in extra], type=cols[c].type)])
        ids += [r["molecule_id"] for r in extra]
    cols["molecule_id"] = pa.array(ids)
    cols["spectrum_id"] = pa.array([f"s{j}" for j in range(len(ids))])
    pq.write_table(pa.table(cols), path, row_group_size=40)
    return path


@pytest.fixture(scope="module")
def kaggle(tmp_path_factory):
    """The world, a small encoder, the bench with it, Phase 1, the pack for Kaggle and a query file of panel molecules."""
    tmp = tmp_path_factory.mktemp("infer")
    with pytest.MonkeyPatch.context() as patch:
        for name, parts in FEW.items():
            patch.setattr(test_zero_encoder, name, parts)
        w = world(tmp, n=700, extra=200, bronze=90)
    cache = tmp / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    cfg = encoder.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=64, k_known=12,
                         k_bank=6, batch=16, warmup=5)
    enc = tmp / "enc"
    encoder.train(cache, enc, "fold", minutes=0, steps=60, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=30)
    lanes.run(w["folds"], enc / "panel_pred_fold.npz", tmp / "bench", coconut=w["coconut"], pubchem=w["pubchem"], ckpt=enc / "enc_fold.pt",
              worlds=("B", "C", "D"), device="cpu")
    libev.run(cache, w["folds"], tmp / "bench", tmp / "rank", procs=2)
    t = table.build(w["folds"], tmp / "bench", tmp / "rank", cache, tmp / "rank")
    rank.run(tmp / "rank", w["folds"], tmp / "bench", tmp / "rank", procs=2, rounds=30)

    pack = tmp / "pack"                                                     # what cluster/zero_pack.sh puts together
    pack.mkdir()
    shutil.copy(enc / "enc_fold.pt", pack / "enc_all.pt")                   # the bench's own encoder: the outputs must be the bench's
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(tmp / "rank" / name, pack / name)
    shutil.copy(tmp / "bench" / "bench.json", pack / "bench.json")
    shutil.copy(w["folds"] / "molecules.parquet", pack / "molecules.parquet")
    shutil.copy(w["coconut"], pack / "coconut.parquet")
    shutil.copytree(cache, pack / "lib")

    data = encoder.Data(cache)
    panel = bench.load_panel(w["folds"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    file_row = pd.read_parquet(cache / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    enveda = np.isin(np.array(data.meta["libs"], dtype=object), libev.ENVEDA_LIBS)
    asked, rows, ids = [], [], []
    for m, role in zip(panel.frame["mol"], panel.frame["role"]):            # the molecules Enveda's platform asks: the test's case
        q = data.query_rows(index[m], cfg.max_spec)
        if role in ("gold", "silver") and len(q) and enveda[data.row_lib[q]].all() and len(asked) < 70:
            asked.append(m)
            rows += file_row[q].tolist()
            ids += [m] * len(q)
    test = query_file(tmp / "test.parquet", w["data"] / "train.parquet", np.array(rows), ids)
    return {"w": w, "tmp": tmp, "cache": cache, "pack": pack, "cfg": cfg, "data": data, "panel": panel, "index": index, "asked": asked,
            "test": test, "table": t, "enc": enc}


def test_a_query_file_is_read_as_the_cache_is(kaggle):
    data, cfg = kaggle["data"], kaggle["cfg"]
    store = infer.Store(kaggle["test"])
    assert store.molecules == kaggle["asked"] and len(store.file_row) == store.n_file and store.it.dtype == np.float16
    for j, m in enumerate(store.molecules):
        q = data.query_rows(kaggle["index"][m], cfg.max_spec)
        mine = store.query_rows(j, cfg.max_spec)
        assert len(mine) == len(q) <= cfg.max_spec
        a, b = store.tokens(mine, cfg), data.tokens(q, cfg)
        assert a["nspec"] == b["nspec"] and a["mass"] == b["mass"]
        for key in ("mz", "nl", "it", "ad", "en", "ins"):
            assert np.array_equal(a[key], b[key]), key                       # the encoder is given the very same numbers
        assert (store.row_pol[mine] == pd.read_parquet(kaggle["cache"] / "rows.parquet", columns=["pol"])["pol"].to_numpy()[q]).all()
    assert set(store.adducts) <= {"[M+H]+", "[M+Na]+", "[M-H]-", "[M-H2O+H]+", "[2M+H]+", "weird"}
    assert (store.row_inst == 0).all() and 0 < store.energy_known < 1

    model, cfg2, dev, note = infer.load_encoder(kaggle["pack"] / "enc_all.pt", "cpu")
    assert cfg2 == cfg and note["copy"] == "fold"
    z, e, mass = infer.encode(model, cfg2, dev, [store.tokens(store.query_rows(j, cfg.max_spec), cfg) for j in range(len(store.molecules))])
    pred = np.load(kaggle["enc"] / "panel_pred_fold.npz")
    at = {m: i for i, m in enumerate(pred["mol"].astype(str))}
    take = [at[m] for m in store.molecules]
    assert np.abs(z - pred["z"][take].astype(np.float32)).max() < 0.02 and np.abs(e - pred["e"][take].astype(np.float32)).max() < 0.002
    assert np.array_equal(mass, pred["mass"][take])
    state = torch.load(kaggle["pack"] / "enc_all.pt", map_location="cpu", weights_only=False)
    state["meta"]["clean"] = {**state["meta"]["clean"], "max_peaks": 32}
    torch.save(state, kaggle["tmp"] / "other.pt")
    with pytest.raises(ValueError, match="clean"):                           # a model taught another cleaning is refused
        infer.load_encoder(kaggle["tmp"] / "other.pt", "cpu")


def test_the_rankers_read_on_a_query_what_they_read_on_the_bench(kaggle):
    out = kaggle["tmp"] / "main" / "submission.csv"
    info = infer.run(kaggle["test"], kaggle["pack"], out, pubchem=kaggle["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["molecules"] == len(kaggle["asked"]) == info["with_query"] and info["K_by"] == "ranker"
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = kaggle["table"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(kaggle["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100         # the same two sets, candidate by candidate
    assert set(both["set"]) == {"K", "P"} and (both["smiles"] == both["smiles_q"]).all()
    exact = ["g_n", "n_known", "n_pub", "q_nspec", "q_peaks", "q_tims", "q_mass"]
    for c in exact:
        assert np.array_equal(both[c].to_numpy(), both[f"{c}_q"].to_numpy()), c
    for c in ("fp", "emb", "logit", "fp_z", "emb_z", "fp_gap", "emb_gap", "logit_gap"):         # half precision of z and e: near, not equal
        assert np.allclose(both[c], both[f"{c}_q"], atol=0.03, rtol=0.01), c
    for c in ("fp_lr", "emb_lr", "logit_lr"):
        assert (np.abs(both[c] - both[f"{c}_q"]) < 1e-6).mean() > 0.97, c                       # a rank moves only between near ties
    st = pd.read_parquet(kaggle["pack"] / "molecules.parquet", columns=["inchikey14", "mol"])
    own = both["key14"].map(dict(zip(st["inchikey14"], st["mol"]))) == both["mol"]
    k = (both["set"] == "K").to_numpy()
    for c in infer.LIB:                                                                         # the others' reference spectra: the same
        assert np.allclose(both.loc[~own, c], both.loc[~own, f"{c}_q"], atol=1e-6, equal_nan=True), c
    assert both.loc[own, "lib_best"].isna().all() and both.loc[own & k, "lib_best_q"].notna().mean() > 0.5   # its own: only on a real query
    assert both.loc[~k, [f"{c}_q" for c in infer.LIB]].isna().all().all()
    assert set(table.FEATURES["K"]) | set(table.FEATURES["P"]) <= set(got.columns)

    # ---- the list: one structure per metric key, the gate's order, and the answer where the library holds it
    sub = pd.read_csv(out)
    assert list(sub.columns) == ["molecule_id", "smiles"] and sub["molecule_id"].tolist() == kaggle["asked"]
    at = kaggle["panel"].index()
    rr, n_full = [], 0
    for m, text in zip(sub["molecule_id"], sub["smiles"]):
        keys = [metric_key(s) for s in text.split(";")]
        assert len(keys) <= 25 and None not in keys and len(set(keys)) == len(keys)
        n_full += len(keys) == 25
        hit = [j for j, key in enumerate(keys) if key in kaggle["panel"].answers[at[m]]]
        rr.append(1.0 / (hit[0] + 1) if hit else 0.0)
        mine = got[got["molecule_id"] == m]
        assert mine["final"].is_monotonic_decreasing and (mine["r"].to_numpy() == np.arange(1, len(mine) + 1)).all()
        assert text.split(";")[0] == mine["smiles"].iloc[0]
    assert np.mean(rr) > 0.6, np.mean(rr)                    # its own spectra are in the library: most answers come first
    prob = got.groupby(["molecule_id", "set"])["prob"].sum().unstack()
    pri = json.loads((kaggle["pack"] / "rank.json").read_text())["kaggle"]["priors"]
    assert np.allclose(prob["K"].dropna(), pri["K"], atol=1e-6) and np.allclose(prob["P"].dropna(), pri["P"], atol=1e-6)
    assert all(line.startswith("ZINFER") for line in infer.lines(info))
    saved = json.loads(out.with_name("zinfer.json").read_text())
    assert saved["library"]["molecules_with_a_measured_candidate"] > 0.5 * len(sub) and saved["list_length"]["empty"] == 0
    assert saved["first_from"].get("K", 0) > saved["first_from"].get("P", 0)

    # ---- what the file says of itself: what the list expects to score, and its masses (two lines, no list changed)
    ex, ms = info["expects"], info["masses"]
    assert 0 < ex["second"] < ex["first"] <= ex["mrr"] <= ex["in_the_list"] <= pri["K"] + pri["P"] + 1e-6
    firsts = got[got["r"] == 1]
    assert ex["first"] >= firsts["prob"].sum() / len(sub) - 1e-4           # a structure's chance: its drawings' together
    assert set(ex["first_by_set"]) <= {"K", "P"} and sum(v["lists"] for v in ex["first_by_set"].values()) == len(sub)
    assert ex["first_by_set"]["K"]["lists"] == saved["first_from"]["K"] and 0 < ex["first_by_set"]["K"]["right"] <= pri["K"] + 1e-6
    assert "error" not in ms and ms["molecules"] == len(sub) == ms["first"]["n"] and abs(ms["first"]["p50"]) < 5 and "candidates" not in ms
    assert 0 < ms["strong"]["n"] <= ms["first"]["n"] and ms["strong"]["p05"] <= ms["strong"]["p50"] <= ms["strong"]["p95"]
    one = firsts.iloc[0]                                                     # the first structure's mass against the query's, by hand
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi26.zero.keys import parent_mol

    ppm = (Descriptors.ExactMolWt(parent_mol(Chem.MolFromSmiles(one["smiles"]))) / float(one["q_mass"]) - 1) * 1e6
    assert abs(ppm) < 10.5 and ms["first"]["p05"] - 1e-3 <= ms["first"]["p50"] <= ms["first"]["p95"] + 1e-3
    said = infer.lines(info)
    assert sum(x.startswith("ZINFER masses, ppm:") for x in said) == 1 and sum(x.startswith("ZINFER expects, list main,") for x in said) == 1
    assert saved["expects"] == ex and saved["masses"] == ms


def test_the_two_calibration_lists_and_the_fallbacks(kaggle):
    tmp, pack = kaggle["tmp"], kaggle["pack"]
    known = infer.run(kaggle["test"], pack, tmp / "known" / "submission.csv", which="known", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(tmp / "known" / "zinfer_candidates.parquet")
    assert set(got["set"]) == {"K"} and known["pubchem_window"]["read"] == 0 and known["first_from"] == {"K": len(kaggle["asked"])}
    lib = infer.run(kaggle["test"], pack, tmp / "library" / "submission.csv", which="library", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(tmp / "library" / "zinfer_candidates.parquet")
    assert got["lib_best"].notna().all() and (got["final"] == got["lib_best"]).all()            # only what has a reference, by similarity
    pri = json.loads((pack / "rank.json").read_text())["kaggle"]["priors"]
    for other in (known, lib):                                               # what each expects to score: the gate's chances of what it lists
        assert "error" not in other["masses"] and any(x.startswith(f"ZINFER expects, list {other['list']},") for x in infer.lines(other))
        assert set(other["expects"]["first_by_set"]) == {"K"} and 0 < other["expects"]["mrr"] <= other["expects"]["in_the_list"] <= pri["K"] + 1e-6
    assert lib["expects"]["in_the_list"] <= known["expects"]["in_the_list"] + 1e-6           # the library's list holds fewer of them
    assert lib["masses"]["first"]["n"] == lib["masses"]["strong"]["n"] + int((got[got["r"] == 1]["lib_best"] < infer.STRONG).sum())
    assert lib["list_length"]["empty"] == len(kaggle["asked"]) - got["molecule_id"].nunique()
    sub = pd.read_csv(tmp / "library" / "submission.csv")
    assert (sub.loc[~sub["molecule_id"].isin(got["molecule_id"]), "smiles"] == "C").all()

    # ---- a pack without its K ranker, and a file with a molecule nothing can be read of
    broken = tmp / "broken"
    broken.mkdir()
    for p in pack.iterdir():
        if p.name != "rank_K.txt":
            (broken / p.name).symlink_to(p)
    row = {"ms2_mzs": [500.0, 600.0], "ms2_normalized_intensities": [1.0, 0.5], "precursor_mz": 200.0, "adduct": "[M+H]+",
           "ionization_mode": "positive", "instrument_type": "timsTOF", "collision_energy_ev": [20.0], "molecule_id": "nothing_to_read"}
    first = pq.read_table(kaggle["test"], columns=["molecule_id"]).column(0).to_pylist()
    src = pd.read_parquet(kaggle["cache"] / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    data, rows, ids = kaggle["data"], [], []
    for m in kaggle["asked"][:6]:
        q = data.query_rows(kaggle["index"][m], kaggle["cfg"].max_spec)
        rows += src[q].tolist()
        ids += [m] * len(q)
    assert ids == first[: len(ids)]
    test = query_file(tmp / "test_odd.parquet", kaggle["w"]["data"] / "train.parquet", np.array(rows), ids, extra=[row])
    for errors in ("raise", "molecule"):                                     # a step that breaks as a whole stops the run on Kaggle too
        with pytest.raises(Exception, match="rank_K.txt"):
            infer.run(test, broken, tmp / errors / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, errors=errors, device="cpu")
    info = infer.run(test, broken, tmp / "odd" / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, errors="stage", device="cpu")
    assert info["fallbacks"] == ["the K ranker"] and info["K_by"] == "encoder" and info["P_by"] in ("ranker", "encoder")
    sub = pd.read_csv(tmp / "odd" / "submission.csv")
    assert sub["molecule_id"].tolist() == kaggle["asked"][:6] + ["nothing_to_read"] and sub["smiles"].iloc[-1] == "C"
    assert info["with_query"] == 6 and info["list_length"]["empty"] == 1 and (sub["smiles"].iloc[:6] != "C").all()
    assert info["masses"]["first"]["n"] == 6 and info["masses"]["molecules"] == 7 and sum(v["lists"] for v in info["expects"]["first_by_set"].values()) == 6

    def broken_look(*args, **kwargs):
        raise RuntimeError("no masses today")

    with pytest.MonkeyPatch.context() as patch:                             # a look at the lists that breaks stops nothing: they are written
        patch.setattr(infer, "mass_facts", broken_look)
        limited = infer.run(test, pack, tmp / "limit" / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, limit=3, errors="raise",
                            device="cpu")
    assert limited["molecules"] == 3 and len(pd.read_csv(tmp / "limit" / "submission.csv")) == 3
    assert limited["masses"] == {"error": "RuntimeError: no masses today"} and limited["expects"]["first"] > 0
    assert any(x.startswith("ZINFER masses: not looked at (RuntimeError: no masses today)") for x in infer.lines(limited))


def test_a_molecule_that_breaks_a_step_costs_that_molecule_only(kaggle, monkeypatch):
    tmp, calls = kaggle["tmp"], {"n": 0}
    pick = libev.Library.pick

    def flaky(self, rows, q):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("a reference nobody can read")
        return pick(self, rows, q)

    monkeypatch.setattr(libev.Library, "pick", flaky)
    info = infer.run(kaggle["test"], kaggle["pack"], tmp / "flaky" / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, device="cpu")
    assert len(info["failed"]) == 1 and info["failed"][0]["step"] == "library" and "nobody can read" in info["failed"][0]["error"]
    sub = pd.read_csv(tmp / "flaky" / "submission.csv")
    assert len(sub) == len(kaggle["asked"]) and (sub["smiles"] != "C").all()                    # it still has its list, by the other columns
    got = pd.read_parquet(tmp / "flaky" / "zinfer_candidates.parquet")
    assert got.loc[got["molecule_id"] == info["failed"][0]["molecule"], "lib_best"].isna().all()
    calls["n"] = 0
    with pytest.raises(RuntimeError, match="nobody can read"):
        infer.run(kaggle["test"], kaggle["pack"], tmp / "flaky2" / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, errors="raise",
                  device="cpu")


def test_the_list_with_the_derivatives_is_the_main_list_plus_lane_4(kaggle):
    w, tmp, pack, enc, asked = kaggle["w"], kaggle["tmp"], kaggle["pack"], kaggle["enc"], kaggle["asked"]
    pubchem = w["pubchem"]
    with pytest.raises(KeyError, match="no set D"):                          # a pack made without lane 4 has no such list
        infer.run(kaggle["test"], pack, tmp / "none" / "submission.csv", pubchem=pubchem, which="derived", procs=1, errors="raise", device="cpu")

    # ---- the bench with lane 4 on the molecules asked, Phase 1 again, the pack
    lane4.run(w["folds"], enc / "panel_pred_fold.npz", tmp / "lane4", coconut=w["coconut"], ckpt=enc / "enc_fold.pt", worlds=("B", "C", "D"),
              choices=("mix",), procs=2, only=asked)
    t = table.build(w["folds"], tmp / "bench", tmp / "rank", kaggle["cache"], tmp / "rank4", lane4=tmp / "lane4")
    res = rank.run(tmp / "rank4", w["folds"], tmp / "bench", tmp / "rank4", procs=2, rounds=30)
    assert t.attrs["info"]["lane4"]["molecules"] == len(asked) and t.attrs["info"]["lane4"]["order"] == "logit"
    pack4 = tmp / "pack4"
    pack4.mkdir()
    for p in pack.iterdir():
        if not p.name.startswith("rank"):
            (pack4 / p.name).symlink_to(p)
    for name in ("rank.json", "rank_K.txt", "rank_P.txt", "rank_D.txt"):
        if (tmp / "rank4" / name).exists():
            shutil.copy(tmp / "rank4" / name, pack4 / name)

    out = tmp / "derived" / "submission.csv"
    info = infer.run(kaggle["test"], pack4, out, pubchem=pubchem, which="derived", procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["D_by"] == res["kaggle"]["D"]["by"] and info["list"] == "derived"
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = t[(t["world"] == "B") & t["mol"].isin(asked)]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    kp = (both["set"] != "D").to_numpy()
    assert (both.loc[kp, "_merge"] == "both").all() and kp.sum() > 100                          # K and P: the bench's, candidate by candidate
    dd = both[~kp]
    found = (dd["_merge"] == "both").to_numpy()
    assert len(dd) > 500 and found.mean() > 0.9, (len(dd), found.mean())                        # the bench's derivatives, up to near ties of parents
    same = dd[found]
    assert (same["smiles"] == same["smiles_q"]).all() and (same["lane_q"] == 4).all()
    assert np.array_equal(same["d_steps"].to_numpy(), same["d_steps_q"].to_numpy())
    for c in ("d_votes", "d_prank", "d_like", "g_n"):
        assert (np.abs(same[c] - same[f"{c}_q"]) < 1e-6).mean() > 0.9, c
    for c in ("fp", "emb", "logit", "d_pscore", "d_gain"):                                      # half precision of z and e: near, not equal
        assert (np.abs(same[c] - same[f"{c}_q"]) < 0.05 + 0.01 * np.abs(same[c])).mean() > 0.9, c
    assert got.loc[got["set"] != "D", table.DER].isna().all().all() and got.loc[got["set"] == "D", infer.LIB].isna().all().all()
    assert set(table.FEATURES["D"]) <= set(got.columns)

    # ---- the list: the three sets through one gate; the other two are the main list's
    pri = json.loads((pack4 / "rank.json").read_text())["kaggle"]["priors"]
    prob = got.groupby(["molecule_id", "set"])["prob"].sum().unstack()
    assert pri["D"] > 0 and all(np.allclose(prob[kind].dropna(), pri[kind], atol=1e-6) for kind in ("K", "P", "D"))
    assert got.groupby("molecule_id")["final"].apply(lambda x: x.is_monotonic_decreasing).all()
    sub = pd.read_csv(out)
    assert sub["molecule_id"].tolist() == asked
    for text in sub["smiles"]:
        keys = [metric_key(x) for x in text.split(";")]
        assert len(keys) <= 25 and None not in keys and len(set(keys)) == len(keys)
    main = infer.run(kaggle["test"], pack4, tmp / "main4" / "submission.csv", pubchem=pubchem, procs=2, errors="raise", device="cpu")
    alone = pd.read_parquet(tmp / "main4" / "zinfer_candidates.parquet")
    assert "lane4" not in main and "D_by" not in main and set(alone["set"]) == {"K", "P"} and "d_steps" not in alone
    by = ["molecule_id", "set", "key14"]
    a, b = alone.set_index(by)["prob"].sort_index(), got[got["set"] != "D"].set_index(by)["prob"].sort_index()
    assert a.index.equals(b.index) and np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-6)        # lane 4 changes no other candidate's chance
    l4 = info["lane4"]
    assert l4["queries"] == len(asked) and 0 < l4["with_derivatives"] <= len(asked) and l4["choice"] == "mix" and l4["order"] == "logit"
    assert l4["in_the_set"] == int((got["set"] == "D").sum()) and l4["prior"] == pytest.approx(pri["D"])
    firsts = got[got["r"] == 1]
    assert l4["first_places"] <= int((firsts["set"] == "D").sum()) and l4["lists_with_a_derivative"] <= len(asked)
    assert any(line.startswith("ZINFER lane 4:") for line in infer.lines(info)) and any(", D by its " in line for line in infer.lines(info))
    ex = info["expects"]                                                     # the three sets in what the list expects
    assert set(ex["first_by_set"]) <= {"K", "P", "D"} and ex["first"] <= ex["mrr"] <= ex["in_the_list"] <= pri["K"] + pri["P"] + pri["D"] + 1e-6
    assert ex["mrr"] >= main["expects"]["mrr"] - 0.005 and "error" not in info["masses"]   # by its own lights a third set cannot cost
    assert set(main["expects"]["first_by_set"]) <= {"K", "P"}
    assert not any("lane 4" in line or "D by its" in line for line in infer.lines(main))

    # ---- the set by its ranker, whatever the bench chose here: rank_D.txt reads the columns the bench's table holds
    note = json.loads((pack4 / "rank.json").read_text())
    feats = note["features"]["D"]
    for name, files in (("pack4r", ("rank_D.txt",)), ("pack4n", ())):
        (tmp / name).mkdir()
        for p in pack4.iterdir():
            if p.name not in ("rank.json", "rank_D.txt"):
                (tmp / name / p.name).symlink_to(p.resolve())
        for f in files:
            shutil.copy(tmp / "rank4" / f, tmp / name / f)
        note["kaggle"]["D"] = {"by": "ranker", "temperature": 1.3}
        (tmp / name / "rank.json").write_text(json.dumps(note))
    ranked = infer.run(kaggle["test"], tmp / "pack4r", tmp / "ranked" / "submission.csv", pubchem=pubchem, which="derived", procs=1, limit=12,
                       errors="raise", device="cpu")
    assert ranked["D_by"] == "ranker" and ranked["D_temperature"] == 1.3 and ranked["molecules"] == 12
    cand = pd.read_parquet(tmp / "ranked" / "zinfer_candidates.parquet")
    mine = cand[cand["set"] == "D"]
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(tmp / "pack4r" / "rank_D.txt"))
    assert model.feature_name() == feats and len(mine) > 100 and np.allclose(mine["score"], model.predict(mine[feats].to_numpy(np.float32)), atol=1e-6)
    first = got[got["molecule_id"].isin(set(cand["molecule_id"])) & (got["set"] != "D")].set_index(by)["prob"].sort_index()
    assert np.allclose(cand[cand["set"] != "D"].set_index(by)["prob"].sort_index().to_numpy(), first.to_numpy(), rtol=1e-6)
    with pytest.raises(Exception, match="rank_D.txt"):                       # a pack that lost the ranker its rank.json names
        infer.run(kaggle["test"], tmp / "pack4n", tmp / "lost" / "submission.csv", pubchem=pubchem, which="derived", procs=1, limit=12, device="cpu")

    # ---- a lane that breaks: as a whole it stops the run or, by stages, leaves the main list; one molecule costs that molecule
    stage = infer.run(kaggle["test"], pack, tmp / "stage" / "submission.csv", pubchem=pubchem, which="derived", procs=1, errors="stage",
                      device="cpu")
    assert stage["fallbacks"] == ["lane 4 (the table of the parents)"] and "D_by" not in stage
    assert any("NO derivatives" in line for line in infer.lines(stage))
    assert set(pd.read_parquet(tmp / "stage" / "zinfer_candidates.parquet")["set"]) == {"K", "P"}
    real, calls = lane4.parents_of, {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("a parent nobody can read")
        return real(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lane4, "parents_of", flaky)
        odd = infer.run(kaggle["test"], pack4, tmp / "odd4" / "submission.csv", pubchem=pubchem, which="derived", procs=1, device="cpu")
    assert len(odd["failed"]) == 1 and odd["failed"][0]["step"] == "derivatives" and "nobody can read" in odd["failed"][0]["error"]
    lost = pd.read_parquet(tmp / "odd4" / "zinfer_candidates.parquet")
    assert set(lost.loc[lost["molecule_id"] == odd["failed"][0]["molecule"], "set"]) <= {"K", "P"} and (lost["set"] == "D").any()


    # ---- the time a run may take: the main list is whole before any derivative is asked for, and lane 4 has what time is left
    said = infer.lines(info)
    assert info["time"]["hours"] is None and info["time"]["short"] == {} and any(x.startswith("ZINFER time:") and "no limit given" in x for x in said)
    assert list(info["time"]["steps"]) == ["queries", "known", "pubchem", "library", "pieces", "lane4", "pieces_d", "rankers", "keys", "files"]
    assert infer.on_cores(info["time"], 1) >= sum(info["time"]["steps"].values()) >= infer.on_cores(info["time"], 64) - 1e-9
    timed = infer.run(kaggle["test"], pack4, tmp / "t_all" / "submission.csv", pubchem=pubchem, which="derived", procs=2, errors="raise",
                      device="cpu", hours=5.0)                              # all the time it needs: nothing changes
    assert timed["time"]["hours"] == 5.0 and timed["time"]["short"] == {} and timed["lane4"]["left"] == 0
    pd.testing.assert_frame_equal(pd.read_parquet(tmp / "t_all" / "zinfer_candidates.parquet"), pd.read_parquet(out.with_name("zinfer_candidates.parquet")))
    assert (tmp / "t_all" / "submission.csv").read_bytes() == out.read_bytes()
    assert any(x.startswith("ZINFER time:") and "every step had its time" in x for x in infer.lines(timed))
    assert not any("TIME SHORT" in x for x in infer.lines(timed) + said)
    none = infer.run(kaggle["test"], pack4, tmp / "t_none" / "submission.csv", pubchem=pubchem, which="derived", procs=2, errors="raise",
                     device="cpu", hours=1e-9)                              # none: the list is the main list, and the log says what is missing
    assert none["lane4"]["asked"] == 0 and none["time"]["short"] == {"lane 4": {"left": len(asked), "of": len(asked)}} and none["D_by"]
    cut = pd.read_parquet(tmp / "t_none" / "zinfer_candidates.parquet")
    assert set(cut["set"]) == {"K", "P"} and cut[table.DER].isna().all().all() and none["failed"] == [] and none["fallbacks"] == []
    assert (tmp / "t_none" / "submission.csv").read_bytes() == (tmp / "main4" / "submission.csv").read_bytes()
    assert any(x.startswith("ZINFER TIME SHORT") and f"lane 4: {len(asked)} of {len(asked)} queries not reached" in x for x in infer.lines(none))
    ticks = {"n": 0.0}

    def tick() -> float:                                                    # a clock that moves one second every time it is read
        ticks["n"] += 1.0
        return ticks["n"]

    with pytest.MonkeyPatch.context() as patch:                             # room for three queries (three readings each)
        patch.setattr(lane4, "time", type("clock", (), {"time": staticmethod(tick)}))
        patch.setattr(infer.Clock, "room", lambda self: 10.0)
        some = infer.run(kaggle["test"], pack4, tmp / "t_some" / "submission.csv", pubchem=pubchem, which="derived", procs=1, errors="raise",
                         device="cpu", hours=5.0)
    assert some["lane4"]["asked"] == 3 and some["lane4"]["left"] == len(asked) - 3 and some["lane4"]["queries"] == len(asked)
    assert some["time"]["short"] == {"lane 4": {"left": len(asked) - 3, "of": len(asked)}}
    part = pd.read_parquet(tmp / "t_some" / "zinfer_candidates.parquet")
    with_d = set(part.loc[part["set"] == "D", "molecule_id"])
    assert 1 <= len(with_d) <= 3
    whole = got.drop(columns="mol")
    for frame in (part, whole):
        frame.sort_values(["molecule_id", "set", "key14"], inplace=True)
    same = whole[(whole["set"] != "D") | whole["molecule_id"].isin(with_d)]
    assert len(part) == len(same) and (part[["molecule_id", "set", "key14"]].to_numpy() == same[["molecule_id", "set", "key14"]].to_numpy()).all()
    assert np.allclose(part["prob"].to_numpy(), same["prob"].to_numpy(), rtol=1e-6)      # the queries it asked: as with all the time; the others: main
    lines_some = infer.lines(some)
    assert any(x.startswith("ZINFER lane 4:") and f"{len(asked) - 3} more were not asked" in x for x in lines_some)
    assert any(x.startswith("ZINFER TIME SHORT") for x in lines_some)
