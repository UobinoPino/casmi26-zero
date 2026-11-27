"""The new pipeline on a query file, against the bench: on Kaggle the rankers must read what they read out of fold.

Panel molecules are asked again through a query file made of the very spectra that play their query on the bench, with
the same encoder. Every step must then give what the bench's files hold: the tokens, the encoder's outputs, the two
sets of candidates, the columns of the evidence table. The one difference is wanted: on a real query the library hides
nothing, so a molecule the training file measured finds its own spectra.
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
from casmi26.zero import bench, encdata, encoder, infer, lanes, libev, rank, table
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


def test_the_two_calibration_lists_and_the_fallbacks(kaggle):
    tmp, pack = kaggle["tmp"], kaggle["pack"]
    known = infer.run(kaggle["test"], pack, tmp / "known" / "submission.csv", which="known", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(tmp / "known" / "zinfer_candidates.parquet")
    assert set(got["set"]) == {"K"} and known["pubchem_window"]["read"] == 0 and known["first_from"] == {"K": len(kaggle["asked"])}
    lib = infer.run(kaggle["test"], pack, tmp / "library" / "submission.csv", which="library", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(tmp / "library" / "zinfer_candidates.parquet")
    assert got["lib_best"].notna().all() and (got["final"] == got["lib_best"]).all()            # only what has a reference, by similarity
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
    limited = infer.run(test, pack, tmp / "limit" / "submission.csv", pubchem=kaggle["w"]["pubchem"], procs=1, limit=3, errors="raise",
                        device="cpu")
    assert limited["molecules"] == 3 and len(pd.read_csv(tmp / "limit" / "submission.csv")) == 3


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
