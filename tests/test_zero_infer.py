"""The new pipeline on a query file, against the bench: on Kaggle the rankers must read what they read out of fold.

Panel molecules are asked again through a query file made of the very spectra that play their query on the bench, with
the same encoder. Every step must then give what the bench's files hold: the tokens, the encoder's outputs, the two
sets of candidates, the columns of the evidence table. The one difference is wanted: on a real query the library hides
nothing, so a molecule the training file measured finds its own spectra. The list with lane 4 is the main list with
the derivatives the bench gave the same molecule, as a third set. A pack that holds a chain of the gate's lab changes no
list that was there: main and derived only say what the chain reads; chain and chain4 are the same candidates with the
same chances inside their sets, and the sets' chances as the chain says them, query by query.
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
from casmi26.zero import bench, encdata, encoder, gate, infer, lane4, lanes, libev, rank, table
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


def _linked(pack, to, without=()):
    """A pack made of another's files (links), some left out."""
    to.mkdir()
    for p in pack.iterdir():
        if p.name not in without:
            (to / p.name).symlink_to(p.resolve())
    return to


def test_the_lists_that_follow_the_gates_chain(kaggle):
    w, tmp, pack, asked = kaggle["w"], kaggle["tmp"], kaggle["pack"], kaggle["asked"]
    test, pubchem = kaggle["test"], kaggle["w"]["pubchem"]
    few = dict(pubchem=pubchem, procs=1, limit=6, device="cpu")
    for errors in ("raise", "molecule"):                                     # a pack without a chain has no such list: said at once
        with pytest.raises(FileNotFoundError, match="gate.json: the pack holds no chain"):
            infer.run(test, pack, tmp / "c_none" / "submission.csv", which="chain", errors=errors, **few)
    assert not (tmp / "c_none").exists() or not list((tmp / "c_none").iterdir())
    small = infer.run(test, pack, tmp / "c_small" / "submission.csv", errors="raise", **few)
    stage = infer.run(test, pack, tmp / "c_stage" / "submission.csv", which="chain", errors="stage", **few)
    assert stage["fallbacks"] == ["the gate's chain"] and "gate" not in stage and "gate" not in small     # by stages: the main list
    assert (tmp / "c_stage" / "submission.csv").read_bytes() == (tmp / "c_small" / "submission.csv").read_bytes()
    plain = infer.run(test, pack, tmp / "c_plain" / "submission.csv", pubchem=pubchem, procs=2, errors="raise", device="cpu")
    assert not any(x.startswith("ZINFER gate") for x in infer.lines(plain))

    # ---- the lab on the bench's Phase 1, and one of its chains in a copy of the pack
    res = gate.run(tmp / "rank", w["folds"], tmp / "bench", tmp / "gate", procs=2, rounds=30)
    assert res["lists"]["main"]["check"]["same"]
    pack_c, pack_r = _linked(pack, tmp / "pack_c"), _linked(pack, tmp / "pack_r")
    use = gate.pack(tmp / "gate", pack_c, "columns", 0.5)
    gate.pack(tmp / "gate", pack_r, "rankers", 1.0)
    note = json.loads((pack / "rank.json").read_text())
    pri = note["kaggle"]["priors"]

    # ---- main with the chain in its pack: the list it was, and what the chain reads of the file
    main = infer.run(test, pack_c, tmp / "c_main" / "submission.csv", pubchem=pubchem, procs=2, errors="raise", device="cpu")
    assert (tmp / "c_main" / "submission.csv").read_bytes() == (tmp / "c_plain" / "submission.csv").read_bytes()
    a = pd.read_parquet(tmp / "c_main" / "zinfer_candidates.parquet")
    pd.testing.assert_frame_equal(a, pd.read_parquet(tmp / "c_plain" / "zinfer_candidates.parquet"))
    assert main["expects"] == plain["expects"] and main["first_from"] == plain["first_from"] and "belief" not in a.columns
    g = main["gate"]
    assert g["follows"] is False and g["chain"] == "main" and g["by"] == "columns" and g["strength"] == 0.5 and g["queries"] == len(asked)
    assert g["learnt"] == {k: i["by"] for k, i in use["lists"]["main"]["sets"].items()} and g["learnt"]["K"] == "model"
    assert g["constants"] == {k: round(pri[k], 4) for k in ("K", "P")} and g["bench"] == use["lists"]["main"]["bench"]
    whole = g["as_a_whole"]
    assert whole["K"] + whole["P"] + whole["nowhere"] == pytest.approx(1.0, abs=2e-4)
    # the file is made of molecules the training file measured: the chain sees more of them among the known structures than the constants say
    assert g["one_by_one"]["K"] > pri["K"] and whole["K"] > pri["K"], g
    said = [x for x in infer.lines(main) if x.startswith("ZINFER gate")]              # what it read, then what the list does with it
    assert len(said) == 2 and all(len(x) <= 400 for x in said), said               # (the ship script shows 400 characters of a line)
    assert said[0].startswith("ZINFER gate reads, by the columns, where the answers of this file's molecules are: among the known structures for ")
    assert "read as a whole" in said[0] and " | in PubChem's set for " in said[0] and "the constants say " in said[0]
    assert said[1].startswith("ZINFER gate: the list main keeps the constants; at strength 0.5 the first structure would be another for ")
    assert "on the bench the chain was worth " in said[1] and json.loads((tmp / "c_main" / "zinfer.json").read_text())["gate"] == g

    # ---- chain: the same candidates, the same chances inside a set, the set's chance as the chain says it
    by = ["molecule_id", "set", "key14"]
    out = tmp / "c_chain" / "submission.csv"
    info = infer.run(test, pack_c, out, pubchem=pubchem, which="chain", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    assert info["list"] == "chain" and info["fallbacks"] == [] and info["failed"] == [] and info["K_by"] == main["K_by"] and info["P_by"] == main["P_by"]
    assert {k: v for k, v in info["gate"].items() if k != "follows"} == {k: v for k, v in g.items() if k != "follows"} and info["gate"]["follows"] is True
    both = got.merge(a, on=by, suffixes=("", "_main"))
    assert len(both) == len(got) == len(a) and np.allclose(both["score"], both["score_main"])
    sums = both.groupby(["molecule_id", "set"])[["prob", "belief", "prob_main"]].sum()
    const = sums.index.get_level_values("set").map(pri).to_numpy(np.float64)
    assert np.allclose(sums["prob_main"], const, atol=1e-6)
    assert np.allclose(sums["prob"], np.sqrt(const * sums["belief"]), rtol=1e-6)               # half strength: the geometric mean
    inside, inside_main = both["prob"] / both.groupby(["molecule_id", "set"])["prob"].transform("sum"), both["prob_main"] / both.groupby(
        ["molecule_id", "set"])["prob_main"].transform("sum")
    assert np.allclose(inside, inside_main, rtol=1e-6, atol=1e-12)
    said_k = sums["belief"].unstack()                                                          # the chain's own word, query by query
    assert said_k["K"].nunique() > len(asked) // 2 and (said_k.fillna(0.0).sum(axis=1) <= 1 + 1e-6).all()
    assert float(said_k["K"].fillna(0.0).sum() / len(asked)) == pytest.approx(g["one_by_one"]["K"], abs=2e-4)
    assert float(said_k["P"].fillna(0.0).sum() / len(asked)) == pytest.approx(g["one_by_one"]["P"], abs=2e-4)
    assert got.groupby("molecule_id")["final"].apply(lambda x: x.is_monotonic_decreasing).all() and (got["final"] == np.log(got["prob"])).all()
    first_main, first = a[a["r"] == 1].set_index("molecule_id")["key14"], got[got["r"] == 1].set_index("molecule_id")["key14"]
    f = info["gate"]["firsts"]
    assert f["of"] == len(asked) and f["other"] == int((first_main != first.reindex(first_main.index)).sum())
    assert f["other"] == sum(v for k, v in f.items() if ">" in k) and all(k in ("K>P", "P>K", "K>K", "P>P") for k in f if ">" in k)
    ex = info["expects"]                                                     # counted with the chain's own word, not with its mean with the constants
    assert 0 < ex["first"] <= ex["mrr"] <= ex["in_the_list"] <= 1 + 1e-6 and info["first_probability"]["median"] == pytest.approx(
        float(got[got["r"] == 1]["belief"].median()))
    sub = pd.read_csv(out)
    assert sub["molecule_id"].tolist() == asked and (sub["smiles"] != "C").all()
    lines = infer.lines(info)
    assert sum(x.startswith("ZINFER gate:") and "the list chain follows it at strength 0.5: its first structure is another than the constants' for "
               in x for x in lines) == 1
    assert any(x.startswith("ZINFER list chain: K by its ") and "its probability under the chain: median" in x for x in lines)
    assert any(x.startswith("ZINFER expects, list chain,") for x in lines) and any("its probability under the board's shares" in x for x in infer.lines(main))

    # ---- the chain by the rankers at full strength: the list's chances are the chain's own
    full = infer.run(test, pack_r, tmp / "c_full" / "submission.csv", pubchem=pubchem, which="chain", procs=2, errors="raise", device="cpu")
    got_r = pd.read_parquet(tmp / "c_full" / "zinfer_candidates.parquet")
    assert full["gate"]["by"] == "rankers" and full["gate"]["strength"] == 1.0 and np.allclose(got_r["prob"], got_r["belief"])
    assert got_r.set_index(by).index.sort_values().equals(a.set_index(by).index.sort_values())
    assert (got_r.groupby("molecule_id")["prob"].sum() <= 1 + 1e-6).all() and full["gate"]["one_by_one"] != g["one_by_one"]

    # ---- a chain that cannot be read: the list that follows it stops (by stages: the main list); main says so and is written
    lost = _linked(pack_c, tmp / "pack_lost", without=("gate_main_columns_K.txt",))
    for errors in ("raise", "molecule"):
        with pytest.raises(Exception, match="gate_main_columns_K.txt"):
            infer.run(test, lost, tmp / "c_lost" / "submission.csv", which="chain", errors=errors, **few)
    stage = infer.run(test, lost, tmp / "c_lost_stage" / "submission.csv", which="chain", errors="stage", **few)
    assert stage["fallbacks"] == ["the gate's chain"] and "gate_main_columns_K.txt" in stage["gate"]["error"]
    kept = infer.run(test, lost, tmp / "c_lost_main" / "submission.csv", errors="raise", **few)
    assert kept["fallbacks"] == [] and "gate_main_columns_K.txt" in kept["gate"]["error"]
    for name in ("c_lost_stage", "c_lost_main"):
        assert (tmp / name / "submission.csv").read_bytes() == (tmp / "c_small" / "submission.csv").read_bytes()
        assert "belief" not in pd.read_parquet(tmp / name / "zinfer_candidates.parquet").columns
    assert any(x.startswith("ZINFER gate: the pack's chain was not read (") and "the list main keeps the constants" in x for x in infer.lines(kept))
    known = infer.run(test, pack_c, tmp / "c_known" / "submission.csv", which="known", errors="raise", **few)
    assert "gate" not in known                                               # a list that goes through no gate has nothing to say of it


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

    # ---- the three sets through the gate that reads them: the lab on this Phase 1, its chain in a copy of the pack
    lab = gate.run(tmp / "rank4", w["folds"], tmp / "bench", tmp / "gate4", procs=2, rounds=20)
    assert set(lab["lists"]) == {"main", "derived"}
    pack4g = _linked(pack4, tmp / "pack4g")
    use = gate.pack(tmp / "gate4", pack4g, "columns", 1.0)
    assert set(use["lists"]) == {"main", "derived"} and use["lists"]["derived"]["kinds"] == ["K", "P", "D"]
    assert any(n.startswith("D_") for n in use["lists"]["derived"]["features"]) and not any(n.startswith("D_") for n in use["lists"]["main"]["features"])
    same = infer.run(kaggle["test"], pack4g, tmp / "derived_g" / "submission.csv", pubchem=pubchem, which="derived", procs=2, errors="raise", device="cpu")
    assert (tmp / "derived_g" / "submission.csv").read_bytes() == out.read_bytes()             # derived is the list it was
    assert same["gate"]["chain"] == "derived" and same["gate"]["follows"] is False and set(same["gate"]["one_by_one"]) == {"K", "P", "D"}
    c4 = infer.run(kaggle["test"], pack4g, tmp / "chain4" / "submission.csv", pubchem=pubchem, which="chain4", procs=2, errors="raise", device="cpu")
    g4 = pd.read_parquet(tmp / "chain4" / "zinfer_candidates.parquet")
    assert c4["list"] == "chain4" and c4["gate"]["chain"] == "derived" and c4["gate"]["follows"] is True and c4["D_by"] == info["D_by"]
    assert c4["fallbacks"] == [] and c4["failed"] == [] and c4["lane4"]["in_the_set"] == l4["in_the_set"]
    key = ["molecule_id", "set", "key14"]
    assert g4.set_index(key).index.sort_values().equals(got.set_index(key).index.sort_values())  # the candidates of derived, all three sets
    held = g4.groupby(["molecule_id", "set"])["prob"].sum().unstack().fillna(0.0)
    assert np.allclose(g4["prob"], g4["belief"]) and (held["K"] + held["P"] + held["D"] / rank.DISCOUNT <= 1 + 1e-6).all()
    assert held["K"].nunique() > len(asked) // 2 and float(held["D"].sum() / len(asked)) == pytest.approx(c4["gate"]["one_by_one"]["D"], abs=2e-4)
    said4 = infer.lines(c4)
    assert any(x.startswith("ZINFER list chain4: ") and ", D by its " in x for x in said4) and any(x.startswith("ZINFER lane 4:") for x in said4)
    assert sum(x.startswith("ZINFER gate: the list chain4 follows it at strength 1") for x in said4) == 1
    assert sum(x.startswith("ZINFER gate reads, by the ") and " | among the derivatives for " in x and len(x) <= 400 for x in said4) == 1
    two = infer.run(kaggle["test"], pack4g, tmp / "chain_g" / "submission.csv", pubchem=pubchem, which="chain", procs=2, limit=12, errors="raise",
                    device="cpu")                                           # the list chain of the same pack: the chain of the two sets
    assert two["gate"]["chain"] == "main" and "lane4" not in two and set(pd.read_parquet(tmp / "chain_g" / "zinfer_candidates.parquet")["set"]) == {"K", "P"}
    stage4 = infer.run(kaggle["test"], pack, tmp / "stage4" / "submission.csv", pubchem=pubchem, which="chain4", procs=1, limit=12, errors="stage",
                       device="cpu")                                        # neither a chain nor lane 4 in the pack: by stages, the main list
    assert stage4["fallbacks"] == ["the gate's chain", "lane 4 (the table of the parents)"] and "gate" not in stage4
    assert any("NO derivatives" in line for line in infer.lines(stage4))


def test_lane_4_chooses_its_parents_with_the_spectra_when_the_bench_did(kaggle):
    """A Phase 1 whose lane 4 chose the parents with the spectra (mix3): the kernel finds the queries' neighbours by
    spectrum once, before lane 4, and its parents read them; when that search breaks, lane 4 chooses as mix does."""
    from casmi26.zero import specnb

    tmp, pubchem = kaggle["tmp"], kaggle["w"]["pubchem"]
    if not (tmp / "pack4" / "rank_D.txt").exists():
        pytest.skip("the pack with lane 4 is made by test_the_list_with_the_derivatives_is_the_main_list_plus_lane_4")
    pack4s = _linked(tmp / "pack4", tmp / "pack4s", without=("rank.json",))
    note = json.loads((tmp / "pack4" / "rank.json").read_text())
    assert note["kaggle"]["lane4"]["choice"] == "mix"
    note["kaggle"]["lane4"]["choice"] = "mix3"
    (pack4s / "rank.json").write_text(json.dumps(note))
    few = dict(pubchem=pubchem, which="derived", procs=2, limit=12, device="cpu")
    real_nb, real_parents = specnb.of_queries, lane4.parents_of
    seen = {"nb": 0, "with": 0, "named": 0, "calls": 0}

    def counted(*args, **kwargs):
        seen["nb"] += 1
        return real_nb(*args, **kwargs)

    def watched(P, s, *args, **kwargs):
        seen["calls"] += 1
        seen["with"] += "spec" in s
        seen["named"] += bool("spec" in s and (s["spec"] > 0).any())
        return real_parents(P, s, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(specnb, "of_queries", counted)
        patch.setattr(lane4, "parents_of", watched)
        info = infer.run(kaggle["test"], pack4s, tmp / "mix3" / "submission.csv", errors="raise", **{**few, "procs": 1})
    assert seen["nb"] == 1 and seen["calls"] == seen["with"] == info["lane4"]["asked"] > 0 and seen["named"] > 0
    assert info["lane4"]["choice"] == "mix3" and 0 < info["lane4"]["by_spectrum"] <= info["lane4"]["asked"]
    assert info["neighbours"]["queries"] > 0 and "neighbours" in info["time"]["steps"] and info["fallbacks"] == []
    assert any(x.startswith("ZINFER lane 4:") for x in infer.lines(info))
    two = infer.run(kaggle["test"], pack4s, tmp / "mix3b" / "submission.csv", errors="raise", **few)      # on two cores: the same list
    assert (tmp / "mix3b" / "submission.csv").read_bytes() == (tmp / "mix3" / "submission.csv").read_bytes() and two["lane4"]["by_spectrum"] == info["lane4"]["by_spectrum"]
    # the search breaks: by stages lane 4 takes its parents as mix does, which is the list of the pack whose bench chose mix
    plain = infer.run(kaggle["test"], tmp / "pack4", tmp / "mix" / "submission.csv", errors="raise", **few)
    assert "by_spectrum" not in plain["lane4"] and "neighbours" not in plain

    def broken(*args, **kwargs):
        raise RuntimeError("no reference spectrum can be read")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(specnb, "of_queries", broken)
        odd = infer.run(kaggle["test"], pack4s, tmp / "mix3x" / "submission.csv", errors="stage", **few)
        with pytest.raises(RuntimeError, match="no reference spectrum"):
            infer.run(kaggle["test"], pack4s, tmp / "mix3y" / "submission.csv", errors="raise", **few)
    assert odd["fallbacks"] == ["the neighbours by spectrum (lane 4's parents)"] and odd["lane4"]["by_spectrum"] is None
    assert "error" in odd["neighbours"] and odd["lane4"]["asked"] == plain["lane4"]["asked"]
    assert (tmp / "mix3x" / "submission.csv").read_bytes() == (tmp / "mix" / "submission.csv").read_bytes()


def test_the_list_with_the_public_column(kaggle):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi26.chem import ADDUCT_DELTA
    from casmi26.zero import pub, pubcol
    from test_zero_encoder import spectrum
    from test_zero_pubcol import ENERGIES, write_store

    w, tmp, pack, asked = kaggle["w"], kaggle["tmp"], kaggle["pack"], kaggle["asked"]
    test, pubchem = kaggle["test"], kaggle["w"]["pubchem"]
    few = dict(pubchem=pubchem, procs=1, limit=6, device="cpu")
    for errors in ("raise", "molecule"):                                     # a pack without the column has no such list: said at once
        with pytest.raises(FileNotFoundError, match="pub_col.json: the pack holds no public column"):
            infer.run(test, pack, tmp / "p_none" / "submission.csv", which="pub", errors=errors, **few)
    assert not (tmp / "p_none").exists() or not list((tmp / "p_none").iterdir())
    small = infer.run(test, pack, tmp / "p_small" / "submission.csv", errors="raise", **few)
    stage = infer.run(test, pack, tmp / "p_stage" / "submission.csv", which="pub", errors="stage", **few)
    assert stage["fallbacks"] == ["the public column"] and "pub" not in stage and "pub" not in small          # by stages: the main list
    assert (tmp / "p_stage" / "submission.csv").read_bytes() == (tmp / "p_small" / "submission.csv").read_bytes()
    plain = infer.run(test, pack, tmp / "p_plain" / "submission.csv", pubchem=pubchem, procs=2, errors="raise", device="cpu")
    assert not any(x.startswith("ZINFER public column") for x in infer.lines(plain))

    # ---- a simulator that knows how this world makes its spectra, the column measured on the bench's Phase 1, and both in a copy of the pack
    pub.list_structs(w["folds"], w["coconut"], tmp / "pub")
    st = pub.read_structs(tmp / "pub" / "structs.tsv")
    rng = np.random.default_rng(1)
    st = st[rng.random(len(st)) < 0.9].reset_index(drop=True)
    spectra = [[spectrum(rng, smi, ExactMolWt(Chem.MolFromSmiles(smi)) + ADDUCT_DELTA["[M+H]+"]) for _ in ENERGIES] for smi in st["smiles"]]
    store = write_store(tmp / "pub" / "store", st["key"].to_numpy(dtype=object), spectra)
    res = pubcol.run(tmp / "rank", kaggle["cache"], store, w["folds"], tmp / "bench", tmp / "pubcol", procs=2)
    th = res["theta"]
    assert th["w"] + th["w_z"] > 0.1
    pack_p = _linked(pack, tmp / "pack_p")
    use = pubcol.pack(tmp / "pubcol", pack_p, store)

    # ---- main with the column in its pack: the list it was, and what the column would move
    by = ["molecule_id", "set", "key14"]
    main = infer.run(test, pack_p, tmp / "p_main" / "submission.csv", pubchem=pubchem, procs=2, errors="raise", device="cpu")
    assert (tmp / "p_main" / "submission.csv").read_bytes() == (tmp / "p_plain" / "submission.csv").read_bytes()
    a = pd.read_parquet(tmp / "p_main" / "zinfer_candidates.parquet")
    pd.testing.assert_frame_equal(a.drop(columns="g"), pd.read_parquet(tmp / "p_plain" / "zinfer_candidates.parquet"))
    m = main["pub"]
    assert m["follows"] is False and m["theta"] == th and m["molecules"] == len(asked) and m["store"] == "stand-in" and m["fitted_on"] == res["fitted_on"]
    assert 0 < m["with_value"] < 1 and 0 < m["without_an_mh_spectrum"] < len(asked) and m["firsts"]["of"] == len(asked)
    assert m["bench"] == use["bench"]["column"] and main["expects"] == plain["expects"] and main["K_temperature"] == plain["K_temperature"]
    said = [x for x in infer.lines(main) if x.startswith("ZINFER public column")]
    assert len(said) == 1 and len(said[0]) <= 400 and "the list main does not read it; with it the first structure would be another for " in said[0]
    assert "on the bench it was worth " in said[0] and json.loads((tmp / "p_main" / "zinfer.json").read_text())["pub"] == m

    # ---- the column on a query is the bench's: the same spectra, the same predicted spectrum, the same value
    rows = pd.read_parquet(tmp / "pubcol" / "pub_rows.parquet")
    mine = a[a["set"] == "K"].assign(key=lanes._keys(a.loc[a["set"] == "K", "key14"].to_numpy(dtype=object),
                                                    a.loc[a["set"] == "K", "smiles"].to_numpy(dtype=object)))
    both = mine.merge(rows.rename(columns={"mol": "molecule_id", "g": "g_bench"}), on=["molecule_id", "key"])
    assert len(both) > len(mine) // 2 and np.allclose(both["g"], both["g_bench"], atol=1e-6, equal_nan=True) and both["g"].notna().any()
    assert a.loc[a["set"] != "K", "g"].isna().all()

    # ---- pub: the same candidates; a known candidate's score is a x its ranker's + the column's two terms, PubChem's are untouched
    out = tmp / "p_pub" / "submission.csv"
    info = infer.run(test, pack_p, out, pubchem=pubchem, which="pub", procs=2, errors="raise", device="cpu")
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    assert info["list"] == "pub" and info["fallbacks"] == [] and info["failed"] == [] and info["K_by"] == "ranker" and info["P_by"] == main["P_by"]
    assert {k: v for k, v in info["pub"].items() if k != "follows"} == {k: v for k, v in m.items() if k != "follows"} and info["pub"]["follows"] is True
    assert info["K_temperature"] == pytest.approx(1 / th["a"], abs=1e-4)
    j = got.merge(a, on=by, suffixes=("", "_main"))
    assert len(j) == len(got) == len(a)
    k = j[j["set"] == "K"].sort_values(["molecule_id", "key14"]).reset_index(drop=True)
    starts, sizes = table.groups(pd.factorize(k["molecule_id"])[0])
    want = pubcol.combine((th["a"], th["w"], th["w_z"]), k["score_main"].to_numpy(np.float64), *pubcol.terms(k["g"].to_numpy(np.float64), starts, sizes))
    assert np.allclose(k["score"], want, atol=1e-6) and not np.allclose(k["score"], k["score_main"])
    p = j[j["set"] == "P"]
    assert np.allclose(p["score"], p["score_main"]) and np.allclose(p["prob"], p["prob_main"])
    pri = json.loads((pack / "rank.json").read_text())["kaggle"]["priors"]
    sums = j.groupby(["molecule_id", "set"])["prob"].sum()
    assert np.allclose(sums, sums.index.get_level_values("set").map(pri).to_numpy(np.float64), atol=1e-6)       # the gate's constants, as in main
    first_main, first = a[a["r"] == 1].set_index("molecule_id")["key14"], got[got["r"] == 1].set_index("molecule_id")["key14"]
    f = info["pub"]["firsts"]
    assert f["other"] == int((first_main != first.reindex(first_main.index)).sum()) and f["of"] == len(asked)
    # the file is made of panel molecules: where the column moved the first place, it moved it to the answer more often than away from it
    ans = {m_: set(kaggle["panel"].answers[kaggle["panel"].index()[m_]]) for m_ in asked}
    hit = lambda rows_: sum(metric_key(s) in ans[i] for i, s in zip(rows_["molecule_id"], rows_["smiles"]))   # noqa: E731
    assert hit(got[got["r"] == 1]) >= hit(a[a["r"] == 1])
    sub = pd.read_csv(out)
    assert sub["molecule_id"].tolist() == asked and (sub["smiles"] != "C").all()
    lines = infer.lines(info)
    assert sum(x.startswith("ZINFER public column:") and "the list pub follows it: its first structure is another than main's for " in x for x in lines) == 1
    assert any(x.startswith("ZINFER list pub: K by its ranker, P by its ") for x in lines) and any(x.startswith("ZINFER expects, list pub,") for x in lines)

    # ---- numbers that let the column alone decide: the known candidates stand in the order of their similarity, and first places move
    loud = _linked(pack_p, tmp / "pack_loud", without=("pub_col.json",))
    (loud / "pub_col.json").write_text(json.dumps({**use, "theta": {"a": 0.001, "w": 500.0, "w_z": 0.0}}))
    big = infer.run(test, loud, tmp / "p_loud" / "submission.csv", pubchem=pubchem, which="pub", procs=2, errors="raise", device="cpu")
    lg = pd.read_parquet(tmp / "p_loud" / "zinfer_candidates.parquet")
    lk = lg[(lg["set"] == "K") & lg["g"].notna()]
    top = lk.loc[lk.groupby("molecule_id")["score"].idxmax()]
    assert len(top) > 20 and np.allclose(top["g"].to_numpy(), lk.groupby("molecule_id")["g"].max().reindex(top["molecule_id"]).to_numpy())
    assert big["pub"]["firsts"]["other"] > 0 and big["pub"]["theta"]["w"] == 500.0

    # ---- a column of another Phase 1, or a store that is not the column's: pub stops before any lane runs; main says so and is written
    other = _linked(pack_p, tmp / "pack_other", without=("rank.json",))
    note = json.loads((pack / "rank.json").read_text())
    (other / "rank.json").write_text(json.dumps({**note, "final_rounds": {**note["final_rounds"], "K": note["final_rounds"]["K"] + 1}}))
    lost = _linked(pack_p, tmp / "pack_lost_pub", without=("pub.json",))
    (lost / "pub.json").write_text(json.dumps({**json.loads((pack_p / "pub.json").read_text()), "tag": "another"}))
    for bad, text in ((other, "is not of the Phase 1 of this pack"), (lost, "is not the one the column was measured with")):
        for errors in ("raise", "molecule"):
            with pytest.raises(ValueError, match=text):
                infer.run(test, bad, tmp / f"p_{bad.name}" / "submission.csv", which="pub", errors=errors, **few)
        assert not (tmp / f"p_{bad.name}").exists() or not list((tmp / f"p_{bad.name}").iterdir())
    kept = infer.run(test, lost, tmp / "p_lost_main" / "submission.csv", errors="raise", **few)
    staged = infer.run(test, lost, tmp / "p_lost_stage" / "submission.csv", which="pub", errors="stage", **few)
    assert kept["fallbacks"] == [] and staged["fallbacks"] == ["the public column"] and "is not the one" in kept["pub"]["error"]
    for name in ("p_lost_main", "p_lost_stage"):
        assert (tmp / name / "submission.csv").read_bytes() == (tmp / "p_small" / "submission.csv").read_bytes()
        assert "g" not in pd.read_parquet(tmp / name / "zinfer_candidates.parquet").columns
    assert any(x.startswith("ZINFER public column: not read (") and "the list main is what it is without it" in x for x in infer.lines(kept))
    known = infer.run(test, pack_p, tmp / "p_known" / "submission.csv", which="known", errors="raise", **few)
    assert "pub" not in known                                                # a list that goes through no gate has nothing to say of it

    # ---- chainpub, in a pack that holds a chain too: the chain says what the sets are worth exactly as in chain (it reads
    # the sets as the lab did, never the column's scores), the column says who stands where among the known candidates as in pub
    if not (tmp / "gate" / "gate.json").exists():
        gate.run(tmp / "rank", w["folds"], tmp / "bench", tmp / "gate", procs=2, rounds=30)
    for errors in ("raise", "molecule"):                                     # a pack with the column and no chain: said at once
        with pytest.raises(FileNotFoundError, match="gate.json: the pack holds no chain"):
            infer.run(test, pack_p, tmp / "cp_none" / "submission.csv", which="chainpub", errors=errors, **few)
    same = lambda d: {k_: v for k_, v in d.items() if k_ not in ("firsts", "follows")}   # noqa: E731
    for how in ("columns", "rankers"):
        pack_cp = _linked(pack_p, tmp / f"pack_cp_{how}")
        gate.pack(tmp / "gate", pack_cp, how, 1.0)
        ch = infer.run(test, pack_cp, tmp / f"cp_{how}_chain" / "submission.csv", pubchem=pubchem, which="chain", procs=2, errors="raise", device="cpu")
        cp = infer.run(test, pack_cp, tmp / f"cp_{how}" / "submission.csv", pubchem=pubchem, which="chainpub", procs=2, errors="raise", device="cpu")
        assert cp["list"] == "chainpub" and cp["fallbacks"] == [] and cp["failed"] == [] and cp["gate"]["by"] == how
        assert cp["gate"]["follows"] is True and cp["pub"]["follows"] is True and ch["gate"]["follows"] is True and ch["pub"]["follows"] is False
        assert same(cp["gate"]) == same(ch["gate"]) and cp["pub"] == info["pub"]             # what the chain read, what the column found
        c1 = pd.read_parquet(tmp / f"cp_{how}" / "zinfer_candidates.parquet")
        c0 = pd.read_parquet(tmp / f"cp_{how}_chain" / "zinfer_candidates.parquet")
        j2 = c1.merge(c0, on=by, suffixes=("", "_chain")).merge(got[[*by, "score", "prob"]].rename(columns={"score": "score_pub", "prob": "prob_pub"}), on=by)
        assert len(j2) == len(c1) == len(c0) == len(got) and np.allclose(j2["score"], j2["score_pub"], atol=1e-6)
        assert not np.allclose(j2.loc[j2["set"] == "K", "score"], j2.loc[j2["set"] == "K", "score_chain"])
        s2 = j2.groupby(["molecule_id", "set"])[["prob", "prob_chain", "belief", "belief_chain"]].sum()
        assert np.allclose(s2["prob"], s2["prob_chain"], rtol=1e-6) and np.allclose(s2["belief"], s2["belief_chain"], rtol=1e-6)   # a set's chance: the chain's
        inside = lambda col: j2[col] / j2.groupby(["molecule_id", "set"])[col].transform("sum")   # noqa: E731
        assert np.allclose(inside("prob"), inside("prob_pub"), rtol=1e-6, atol=1e-12)                                              # inside a set: pub's
        assert not np.allclose(inside("prob"), inside("prob_chain"), rtol=1e-3, atol=1e-9)
        sub = pd.read_csv(tmp / f"cp_{how}" / "submission.csv")
        assert sub["molecule_id"].tolist() == asked and (sub["smiles"] != "C").all()
        said2 = infer.lines(cp)
        assert sum(x.startswith("ZINFER public column:") and "the list chainpub follows it: with the constants, its first structure is another than main's for "
                   in x for x in said2) == 1
        assert sum(x.startswith("ZINFER gate:") and "the list chainpub follows it at strength 1: its first structure is another than the constants' for "
                   in x for x in said2) == 1
        assert any(x.startswith("ZINFER list chainpub: K by its ranker, P by its ") and "its probability under the chain: median" in x for x in said2)
        assert all(len(x) <= 400 for x in said2 if x.startswith(("ZINFER public column", "ZINFER gate")))
    no_col = _linked(tmp / "pack_cp_columns", tmp / "pack_cp_nocol", without=("pub_col.json",))      # a chain and no column
    for errors in ("raise", "molecule"):
        with pytest.raises(FileNotFoundError, match="pub_col.json: the pack holds no public column"):
            infer.run(test, no_col, tmp / "cp_nocol" / "submission.csv", which="chainpub", errors=errors, **few)
    staged = infer.run(test, no_col, tmp / "cp_nocol_stage" / "submission.csv", which="chainpub", errors="stage", **few)
    infer.run(test, no_col, tmp / "cp_nocol_chain" / "submission.csv", which="chain", errors="raise", **few)
    assert staged["fallbacks"] == ["the public column"] and staged["gate"]["follows"] is True                # by stages: the list chain
    assert (tmp / "cp_nocol_stage" / "submission.csv").read_bytes() == (tmp / "cp_nocol_chain" / "submission.csv").read_bytes()
    with pytest.raises(ValueError, match="--list is one of"):
        infer.run(test, pack_p, tmp / "cp_bad" / "submission.csv", which="pubchain", errors="raise", **few)


def test_the_steps_after_the_gate(kaggle, monkeypatch):
    """--after orders the gate's lists again (casmi26.zero.after): the same structures in every list, the gate's own list
    kept next to it, and a step that breaks leaves the gate's list."""
    from casmi26.zero import after as zafter

    tmp, pack, test = kaggle["tmp"], kaggle["pack"], kaggle["test"]
    how = dict(pubchem=kaggle["w"]["pubchem"], procs=2, device="cpu")
    with pytest.raises(ValueError, match="--after names steps among keep1, net, adducts, uniq, synth"):   # said before anything is read or written
        infer.run(test, pack, tmp / "a_bad" / "submission.csv", after="net,sink", errors="raise", **how)
    with pytest.raises(ValueError, match="--after is for a list that goes through the gate"):
        infer.run(test, pack, tmp / "a_bad" / "submission.csv", which="known", after="net", errors="raise", **how)
    with pytest.raises(ValueError, match="--net-w is the weight of the step net: --after does not name it"):
        infer.run(test, pack, tmp / "a_bad" / "submission.csv", after="uniq", net_w=0.6, errors="raise", **how)
    with pytest.raises(ValueError, match="--net-w is the weight of the step net, above 0"):
        infer.run(test, pack, tmp / "a_bad" / "submission.csv", after="net", net_w=-0.6, errors="raise", **how)
    assert not (tmp / "a_bad").exists()
    plain = infer.run(test, pack, tmp / "a_plain" / "submission.csv", errors="raise", **how)
    assert "after" not in plain and not (tmp / "a_plain" / infer.BEFORE).exists()
    assert not any(x.startswith("ZINFER after") for x in infer.lines(plain))

    info = infer.run(test, pack, tmp / "a_all" / "submission.csv", after="synth,uniq,net,adducts", errors="raise", **how)
    assert info["fallbacks"] == [] and info["failed"] == [] and info["after"]["steps"] == ["net", "adducts", "uniq", "synth"]
    assert (tmp / "a_all" / infer.BEFORE).read_bytes() == (tmp / "a_plain" / "submission.csv").read_bytes()      # the gate's list, kept
    a, b = pd.read_csv(tmp / "a_plain" / "submission.csv"), pd.read_csv(tmp / "a_all" / "submission.csv")
    assert a["molecule_id"].tolist() == b["molecule_id"].tolist() == kaggle["asked"]
    assert all(sorted(x.split(";")) == sorted(y.split(";")) for x, y in zip(a["smiles"], b["smiles"]))           # only the order changes
    moved = int((a["smiles"] != b["smiles"]).sum())
    assert moved == info["after"]["lists_changed"] > 0 and info["after"]["lists"] == len(kaggle["asked"])
    firsts = sum(x.split(";")[0] != y.split(";")[0] for x, y in zip(a["smiles"], b["smiles"]))
    assert firsts == info["after"]["firsts_changed"]
    # the file is made of molecules the training file measured, each asked once: no structure is first in two lists
    assert info["after"]["uniq"]["first_in_several_lists"] == 0
    pd.testing.assert_frame_equal(pd.read_parquet(tmp / "a_all" / "zinfer_candidates.parquet"),                  # what the gate said stays on file
                                  pd.read_parquet(tmp / "a_plain" / "zinfer_candidates.parquet"))
    assert info["expects"] == plain["expects"] and info["first_from"] == plain["first_from"]
    said = [x for x in infer.lines(info) if x.startswith("ZINFER after")]
    assert [x.split(":")[0] for x in said] == ["ZINFER after net", "ZINFER after adducts", "ZINFER after uniq", "ZINFER after synth",
                                               "ZINFER after (net, adducts, uniq, synth)"]
    assert json.loads((tmp / "a_all" / "zinfer.json").read_text())["after"]["steps"] == info["after"]["steps"]
    assert "after the gate" in [x for x in infer.lines(info) if x.startswith("ZINFER time")][0]
    again = infer.run(test, pack, tmp / "a_again" / "submission.csv", after="net,adducts,uniq,synth", errors="raise",
                      **{**how, "procs": 1})
    assert (tmp / "a_again" / "submission.csv").read_bytes() == (tmp / "a_all" / "submission.csv").read_bytes()   # the same list on one core
    assert again["after"]["lists_changed"] == moved
    # the network at a weight of its own: said in the log; the step alone at the module's weight is the step without one
    net0 = infer.run(test, pack, tmp / "a_net0" / "submission.csv", after="net", errors="raise", **how)
    net3 = infer.run(test, pack, tmp / "a_net3" / "submission.csv", after="net", net_w=zafter.NET_W, errors="raise", **how)
    net9 = infer.run(test, pack, tmp / "a_net9" / "submission.csv", after="net", net_w=3.0, errors="raise", **how)
    assert net0["after"]["net"]["weight"] == net3["after"]["net"]["weight"] == zafter.NET_W and net9["after"]["net"]["weight"] == 3.0
    assert (tmp / "a_net3" / "submission.csv").read_bytes() == (tmp / "a_net0" / "submission.csv").read_bytes()
    assert net9["after"]["lists_changed"] >= net0["after"]["lists_changed"]
    assert "; weight 3: " in [x for x in infer.lines(net9) if x.startswith("ZINFER after net")][0]

    # a step that breaks: the lists are as they were before it, and the log says FALLBACK (the ship refuses such a kernel)
    def breaks(state, *args, **kwargs):
        raise RuntimeError("no network today")

    monkeypatch.setattr(zafter, "net", breaks)
    with pytest.raises(RuntimeError, match="no network today"):
        infer.run(test, pack, tmp / "a_raise" / "submission.csv", after="net", errors="raise", **how)
    soft = infer.run(test, pack, tmp / "a_soft" / "submission.csv", after="net", **how)
    assert soft["fallbacks"] == ["after net"] and soft["after"]["failed_steps"] == ["net"] and soft["after"]["lists_changed"] == 0
    assert (tmp / "a_soft" / "submission.csv").read_bytes() == (tmp / "a_plain" / "submission.csv").read_bytes()
    assert [x for x in infer.lines(soft) if x.startswith("ZINFER after")][0] == (
        "ZINFER after net: FAILED (RuntimeError: no network today): the lists are as they were before it")
    monkeypatch.setattr(zafter, "apply", breaks)                                 # the whole of it breaking: the gate's lists
    soft = infer.run(test, pack, tmp / "a_soft2" / "submission.csv", after="net,uniq", **how)
    assert soft["fallbacks"] == ["after the gate"] and soft["after"] == {"steps": [], "error": "RuntimeError: no network today"}
    assert (tmp / "a_soft2" / "submission.csv").read_bytes() == (tmp / "a_plain" / "submission.csv").read_bytes()


def test_the_evidence_before_the_cut(kaggle, monkeypatch):
    """--mass and --docs weigh every candidate's chance before the lists are cut (casmi26.zero.evid): the list without them
    is kept next to the submission, a molecule's chances keep their sum, and one that breaks leaves the chances as they were."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid

    tmp, pack, test = kaggle["tmp"], kaggle["pack"], kaggle["test"]
    how = dict(pubchem=kaggle["w"]["pubchem"], procs=2, device="cpu")
    pc = pd.read_parquet(kaggle["w"]["pubchem"], columns=["key14", "mass"]).drop_duplicates("key14").sort_values("mass", kind="stable")
    rng = np.random.default_rng(5)
    table_d = tmp / "docs.parquet"                                          # every other structure of PubChem is documented
    half = pc.iloc[::2]
    pq.write_table(pa.table({"key14": half["key14"].to_numpy(dtype=object), "mass": half["mass"].to_numpy(np.float64),
                             "sids": rng.integers(2, 60, len(half)).astype(np.int32), "pmids": rng.integers(0, 40, len(half)).astype(np.int32)},
                            schema=zdocs.SCHEMA), table_d, row_group_size=64)
    for bad, text in ((dict(mass=-1.0), "--mass is the weight of the mass evidence"), (dict(docs_weight="0.3"), "--docs-weight needs the table"),
                      (dict(mass=1.0, which="known"), "--mass, --docs, --np and --isdb are for a list that goes through the gate"),
                      (dict(np_weight="1", which="known"), "--mass, --docs, --np and --isdb are for a list that goes through the gate"),
                      (dict(np_weight="X:1"), "--np names the sets K, P, D"),
                      (dict(docs=table_d, docs_weight="D:1"), "--docs-weight names the sets K, P")):
        with pytest.raises(ValueError, match=text):                         # said before anything is read or written
            infer.run(test, pack, tmp / "e_bad" / "submission.csv", errors="raise", **how, **bad)
    with pytest.raises(FileNotFoundError, match="no table of the documentation there"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=tmp / "nowhere.parquet", docs_weight="0.3", errors="raise", **how)
    assert not (tmp / "e_bad").exists()

    plain = infer.run(test, pack, tmp / "e_plain" / "submission.csv", errors="raise", **how)
    assert "mass" not in plain and "docs" not in plain and not (tmp / "e_plain" / infer.BEFORE).exists()
    # this world's candidates are isomers of their query (one mass each): the candidates are given errors of their own
    import zlib

    monkeypatch.setattr(evid, "ppm_of", lambda t: np.array([zlib.crc32(str(x).encode()) % 2001 / 100.0 - 10.0 for x in t["smiles"]]))
    info = infer.run(test, pack, tmp / "e_both" / "submission.csv", mass=1.0, docs=table_d, docs_weight="K:0.5,P:1", errors="raise", **how)
    assert info["fallbacks"] == [] and info["failed"] == []
    assert (tmp / "e_both" / infer.BEFORE).read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()     # the list without them, kept
    a, b = pd.read_csv(tmp / "e_plain" / "submission.csv"), pd.read_csv(tmp / "e_both" / "submission.csv")
    assert a["molecule_id"].tolist() == b["molecule_id"].tolist() == kaggle["asked"]
    m, d = info["mass"], info["docs"]
    assert m["weight"] == 1.0 and m["from"] == "the file" and m["molecules"] >= evid.MIN and m["known"] == 1.0
    assert m["firsts"]["of"] == len(kaggle["asked"]) and evid.SIGMA_RANGE[0] <= m["sigma"] <= evid.SIGMA_RANGE[1]
    assert d["weights"] == {"K": 0.5, "P": 1.0} and d["rows"] > 0 and set(d["sets"]) == {"K", "P"} and 0 < d["sets"]["P"]["documented"] < 1
    c0, c1 = pd.read_parquet(tmp / "e_plain" / "zinfer_candidates.parquet"), pd.read_parquet(tmp / "e_both" / "zinfer_candidates.parquet")
    assert len(c0) == len(c1)
    assert c1.groupby("mol")["prob"].sum().to_numpy() == pytest.approx(c0.groupby("mol")["prob"].sum().to_numpy())   # a molecule's chances keep their sum
    assert c1.groupby(["mol", "set"])["prob"].sum().to_numpy() != pytest.approx(c0.groupby(["mol", "set"])["prob"].sum().to_numpy())
    assert c1["final"].to_numpy() == pytest.approx(np.log(np.maximum(c1["prob"].to_numpy(), 1e-300)))
    assert (c1.groupby("mol")["final"].apply(lambda v: v.is_monotonic_decreasing)).all()
    said = infer.lines(info)
    assert [x.split(",")[0] for x in said if x.startswith(("ZINFER docs:", "ZINFER mass:"))] == ["ZINFER docs: K weight 0.5", "ZINFER mass: weight 1"]
    assert "mass and documentation" in [x for x in said if x.startswith("ZINFER time")][0]
    got = json.loads((tmp / "e_both" / "zinfer.json").read_text())
    assert got["mass"]["mu"] == m["mu"] and got["docs"]["weights"] == {"K": 0.5, "P": 1.0}

    # the documentation alone moves chances inside the sets only: every set keeps its own
    only = infer.run(test, pack, tmp / "e_docs" / "submission.csv", docs=table_d, docs_weight="2", errors="raise", **how)
    c2 = pd.read_parquet(tmp / "e_docs" / "zinfer_candidates.parquet")
    assert c2.loc[~c2["set"].isin(["K", "P"]), "docs"].isna().all() and (c2.loc[c2["set"] == "P", "docs"] > 0).any()   # for the stack: K and P only, as the bench
    assert c2.groupby(["mol", "set"])["prob"].sum().to_numpy() == pytest.approx(c0.groupby(["mol", "set"])["prob"].sum().to_numpy())
    assert "mass" not in only and only["docs"]["firsts"]["other"] > 0
    c = pd.read_csv(tmp / "e_docs" / "submission.csv")
    assert 0 < sum(x.split(";")[0] != y.split(";")[0] for x, y in zip(a["smiles"], c["smiles"])) <= only["docs"]["firsts"]["other"]
    # a documented candidate gains on one that is not, inside its set, by the weight times its pop
    j = c0.merge(c2, on=["mol", "set", "smiles"], suffixes=("0", "2"))
    pop = zdocs.of(zdocs.read(table_d, np.unique(c0["q_mass"].dropna()), evid.DOCS_PPM), j["key140"].to_numpy(dtype=object))
    j = j.assign(pop=pop, gain=np.log(j["prob2"] / j["prob0"]))
    one = j[(j["set"] == "P")].groupby("mol").filter(lambda g: g["pop"].nunique() > 1).groupby("mol")
    assert len(one) > 0
    for _, g in one:
        g = g.sort_values("pop")
        assert g["gain"].iloc[-1] - g["gain"].iloc[0] == pytest.approx(2.0 * (g["pop"].iloc[-1] - g["pop"].iloc[0]), abs=1e-6)

    # xdocs: P's first over a first of K, across the sets, when more documented by more than XDOCS_T (0, and here
    # nothing asked of its own documentation: the fixture's candidates have little)
    from casmi26.zero import after as zafter

    with pytest.raises(ValueError, match="the step xdocs of --after compares the documentation across the sets"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", after="xdocs", errors="raise", **how)
    monkeypatch.setattr(zafter, "XDOCS_T", 0.0)
    monkeypatch.setattr(zafter, "XDOCS_POP", None)
    xd = infer.run(test, pack, tmp / "e_xdocs" / "submission.csv", docs=table_d, docs_weight="2", after="xdocs", errors="raise", **how)
    d = xd["after"]["xdocs"]
    assert xd["fallbacks"] == [] and d["moved"] > 0 and d["with_p"] >= d["moved"] and d["first_of_k"] >= d["with_p"]
    assert (tmp / "e_xdocs" / infer.BEFORE).exists()
    cx = pd.read_csv(tmp / "e_xdocs" / "submission.csv")
    moved = [(x, y) for x, y in zip(c["smiles"], cx["smiles"]) if x.split(";")[0] != y.split(";")[0]]
    assert len(moved) == d["moved"] and all(sorted(x.split(";")) == sorted(y.split(";")) for x, y in moved)   # the same structures, the first other
    p_smiles = set(c2.loc[c2["set"] == "P", "smiles"])
    assert all(y.split(";")[0] in p_smiles for _, y in moved)
    assert any(x.startswith("ZINFER after xdocs:") for x in infer.lines(xd))
    # the step's condition on the ranker's own word inside the set P (the lists carry set_z and set_p): out of reach
    # nothing moves and the log says what stopped the lists; within everyone's reach the lists are the lead's own
    monkeypatch.setattr(zafter, "XDOCS_Z", 1e9)
    xz = infer.run(test, pack, tmp / "e_xdz" / "submission.csv", docs=table_d, docs_weight="2", after="xdocs", errors="raise", **how)
    assert xz["fallbacks"] == [] and xz["after"]["xdocs"]["moved"] == 0 and xz["after"]["xdocs"]["short"]["spectrum"] == d["moved"]
    assert pd.read_csv(tmp / "e_xdz" / "submission.csv")["smiles"].tolist() == c["smiles"].tolist()
    monkeypatch.setattr(zafter, "XDOCS_Z", -1e9)
    monkeypatch.setattr(zafter, "XDOCS_P", 0.0)
    xa = infer.run(test, pack, tmp / "e_xda" / "submission.csv", docs=table_d, docs_weight="2", after="xdocs", errors="raise", **how)
    assert xa["fallbacks"] == [] and xa["after"]["xdocs"]["moved"] == d["moved"]
    assert pd.read_csv(tmp / "e_xda" / "submission.csv")["smiles"].tolist() == cx["smiles"].tolist()
    monkeypatch.setattr(zafter, "XDOCS_Z", None)
    monkeypatch.setattr(zafter, "XDOCS_P", None)

    # promo: the same promotion, learned (casmi26.zero.promo). Its files are in the pack or in the folder --promo names;
    # what it reads is asked for before any lane, and the lists carry the documentation count by count for it
    from test_zero_promo import grown

    from casmi26.zero import promo as zpromo

    with pytest.raises(FileNotFoundError, match="no promotion in"):           # the pack holds none
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", after="promo", errors="raise", **how)
    from casmi26.zero import gate as zgate

    grown(tmp / "promo_docs", tau=0.05)                                       # of another Phase 1: refused before any lane too
    with pytest.raises(ValueError, match="is of another Phase 1 than the pack's"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", after="promo", promo=tmp / "promo_docs",
                  errors="raise", **how)
    mark = zgate.mark(json.loads((pack / "rank.json").read_text()))
    grown(tmp / "promo_docs", tau=0.05, phase1=mark)
    with pytest.raises(ValueError, match="--promo names the folder of the step promo"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", promo=tmp / "promo_docs", errors="raise", **how)
    with pytest.raises(ValueError, match="the step promo of --after compares the documentation across the sets"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", after="promo", promo=tmp / "promo_docs", errors="raise", **how)
    grown(tmp / "promo_all", which="all", phase1=mark)                        # fitted on the table with the names and the patents
    with pytest.raises(ValueError, match="reads the NP-likeness of K's and P's candidates"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", after="promo", promo=tmp / "promo_all",
                  errors="raise", **how)
    with pytest.raises(ValueError, match="the documentation's table docs.parquet has no \\['syns', 'pats'\\]"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", np_weight="1", after="promo",
                  promo=tmp / "promo_all", errors="raise", **how)
    with pytest.raises(ValueError, match="fitted on lists with the NP-likeness at 1 in every set: it needs --np-weight 1, not none"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", after="promo", promo=tmp / "promo_docs",
                  errors="raise", **how)                                  # the bench's lists weigh the NP-likeness in: so must the kernel's
    grown(tmp / "promo_np2", tau=0.05, phase1=mark, np_w=2.0)
    with pytest.raises(ValueError, match="at 2 in every set: it needs --np-weight 2"):
        infer.run(test, pack, tmp / "e_bad" / "submission.csv", docs=table_d, docs_weight="2", np_weight="P:2,K:2", after="promo",
                  promo=tmp / "promo_np2", errors="raise", **how)
    assert not (tmp / "e_bad").exists()
    pr = infer.run(test, pack, tmp / "e_promo" / "submission.csv", docs=table_d, docs_weight="2", np_weight="1", after="promo",
                   promo=tmp / "promo_docs", errors="raise", **how)
    d = pr["after"]["promo"]
    assert pr["fallbacks"] == [] and d["with_p"] > 0 and d["moved"] > 0 and d["cands"] == 1
    cp = pd.read_csv(tmp / "e_promo" / "submission.csv")
    infer.run(test, pack, tmp / "e_dn" / "submission.csv", docs=table_d, docs_weight="2", np_weight="1", errors="raise", **how)
    cn = pd.read_csv(tmp / "e_dn" / "submission.csv")                       # the same list without the step
    moved = [(x, y) for x, y in zip(cn["smiles"], cp["smiles"]) if x.split(";")[0] != y.split(";")[0]]
    assert len(moved) == d["moved"] and all(sorted(x.split(";")) == sorted(y.split(";")) for x, y in moved)   # the same structures, the first other
    assert all(y.split(";")[0] in p_smiles for _, y in moved)
    assert any(x.startswith("ZINFER after promo:") for x in infer.lines(pr))
    cand = pd.read_parquet(tmp / "e_promo" / "zinfer_candidates.parquet")
    assert {"d_sids", "d_pmids", "set_z", "set_p"} <= set(cand.columns) and "d_sids" not in c2.columns
    kp = cand["set"].isin(["K", "P"]).to_numpy()
    assert cand.loc[~kp, "d_sids"].isna().all() and cand.loc[kp, "docs"].to_numpy() == pytest.approx((cand.loc[kp, "d_sids"] + cand.loc[kp, "d_pmids"]).to_numpy())
    # the whole set of columns, with the counts the table has: the ranker's word, the library, the NP-likeness, the list
    grown(tmp / "promo_two", tau=0.05, cands=3, which="all", counts=("d_sids", "d_pmids"), phase1=mark)
    assert zpromo.reads(zpromo.load(tmp / "promo_two")[1]["features"]) == ["docs", "d_sids", "d_pmids", "set_z", "set_p", "lib_best", "np"]
    pa2 = infer.run(test, pack, tmp / "e_promo2" / "submission.csv", docs=table_d, docs_weight="2", np_weight="1", after="promo",
                    promo=tmp / "promo_two", errors="raise", **how)
    pa3 = infer.run(test, pack, tmp / "e_promo3" / "submission.csv", docs=table_d, docs_weight="2", np_weight="2", after="promo",
                    promo=tmp / "promo_np2", errors="raise", **how)
    assert pa3["fallbacks"] == [] and pa3["np"]["weights"]["K"] == pa3["np"]["weights"]["P"] == 2.0
    assert pa2["fallbacks"] == [] and pa2["after"]["promo"]["cands"] == 3 and pa2["after"]["promo"]["with_p"] > 0

    # how much a candidate looks like a natural product, inside the sets: every set keeps its own chance, and a candidate
    # gains on another of its set by the weight times the difference of their NP-likeness (cut at the ends)
    from casmi26.zero import nplike

    nat = infer.run(test, pack, tmp / "e_np" / "submission.csv", np_weight="P:2,K:0.5", errors="raise", **how)
    assert nat["fallbacks"] == [] and "mass" not in nat and "docs" not in nat
    assert (tmp / "e_np" / infer.BEFORE).read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()
    n = nat["np"]
    assert n["weights"] == {"K": 0.5, "P": 2.0} and set(n["sets"]) == {"K", "P"} and n["structures"] > 0 and n["firsts"]["of"] == len(kaggle["asked"])
    assert n["sets"]["P"]["scored"] > 0.9 and 0 <= n["sets"]["P"]["natural"] <= 1 and n["firsts"]["other"] > 0
    c3 = pd.read_parquet(tmp / "e_np" / "zinfer_candidates.parquet")
    assert c3.loc[c3["set"].isin(["K", "P"]), "np"].notna().mean() > 0.9 and c3.loc[~c3["set"].isin(["K", "P"]), "np"].isna().all() and "docs" not in c3
    assert c3.groupby(["mol", "set"])["prob"].sum().to_numpy() == pytest.approx(c0.groupby(["mol", "set"])["prob"].sum().to_numpy())
    j = c0.merge(c3, on=["mol", "set", "smiles"], suffixes=("0", "3"))
    j = j.assign(gain=np.log(j["prob3"] / j["prob0"]))
    seen = 0
    for (_, kind), g in j[j["set"].isin(["K", "P", "D"])].groupby(["mol", "set"]):
        score = np.clip(nplike.scores(g["smiles"].to_numpy(dtype=object)), -nplike.CLIP, nplike.CLIP)
        if kind == "D":
            assert g["gain"].to_numpy() == pytest.approx(0.0, abs=1e-9)        # a set that was not named is not touched
        elif np.isfinite(score).all() and len(g) == int(((c0["mol"] == g["mol"].iloc[0]) & (c0["set"] == kind)).sum()):
            w = {"K": 0.5, "P": 2.0}[kind]
            assert (g["gain"] - g["gain"].iloc[0]).to_numpy() == pytest.approx(w * (score - score[0]), abs=1e-6)
            seen += 1
    assert seen > 0
    assert [x.split(",")[0] for x in infer.lines(nat) if x.startswith("ZINFER np:")] == ["ZINFER np: K weight 0.5"]
    assert json.loads((tmp / "e_np" / "zinfer.json").read_text())["np"]["weights"] == {"K": 0.5, "P": 2.0}
    # with the documentation: the two add up inside a set
    both = infer.run(test, pack, tmp / "e_np_docs" / "submission.csv", docs=table_d, docs_weight="2", np_weight="P:2,K:0.5", errors="raise", **how)
    c4 = pd.read_parquet(tmp / "e_np_docs" / "zinfer_candidates.parquet")
    j = c0.merge(c2, on=["mol", "set", "smiles"], suffixes=("0", "2")).merge(c3[["mol", "set", "smiles", "prob"]].rename(columns={"prob": "prob3"}),
                                                                             on=["mol", "set", "smiles"]).merge(
        c4[["mol", "set", "smiles", "prob"]].rename(columns={"prob": "prob4"}), on=["mol", "set", "smiles"])
    for _, g in j.groupby(["mol", "set"]):
        gain = lambda col: (np.log(g[col] / g["prob0"]) - np.log(g[col].iloc[0] / g["prob0"].iloc[0])).to_numpy()   # noqa: E731
        assert gain("prob4") == pytest.approx(gain("prob2") + gain("prob3"), abs=1e-6)
    assert both["fallbacks"] == [] and set(both) >= {"docs", "np"}
    said = [x.split(":")[0] for x in infer.lines(both) if x.startswith(("ZINFER docs:", "ZINFER np:"))]
    assert said == ["ZINFER docs", "ZINFER np"]
    # the scorer breaking: the chances are as the documentation left them, and the log says FALLBACK
    def no_scorer(*args, **kwargs):
        raise ImportError("no NP_Score here")

    monkeypatch.setattr(nplike, "scores", no_scorer)
    with pytest.raises(ImportError, match="no NP_Score here"):
        infer.run(test, pack, tmp / "e_np_raise" / "submission.csv", np_weight="1", errors="raise", **how)
    soft = infer.run(test, pack, tmp / "e_np_soft" / "submission.csv", docs=table_d, docs_weight="2", np_weight="1", **how)
    assert soft["fallbacks"] == ["the NP-likeness"] and soft["np"] == {"error": "ImportError: no NP_Score here"}
    assert (tmp / "e_np_soft" / "submission.csv").read_bytes() == (tmp / "e_docs" / "submission.csv").read_bytes()
    assert [x for x in infer.lines(soft) if x.startswith("ZINFER np:")] == ["ZINFER np: FAILED (ImportError: no NP_Score here): the lists are without it"]
    monkeypatch.setattr(nplike, "scores", lambda smiles, procs=1: np.full(len(smiles), np.nan))     # a scorer that reads nothing is one that broke
    soft = infer.run(test, pack, tmp / "e_np_soft2" / "submission.csv", np_weight="1", **how)
    assert soft["fallbacks"] == ["the NP-likeness"] and "no candidate has an NP-likeness" in soft["np"]["error"]
    assert (tmp / "e_np_soft2" / "submission.csv").read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()
    monkeypatch.undo()
    monkeypatch.setattr(evid, "ppm_of", lambda t: np.array([zlib.crc32(str(x).encode()) % 2001 / 100.0 - 10.0 for x in t["smiles"]]))

    # the mass, with an instrument far from the candidates' own centre, moves first places; with a step after the gate,
    # the list kept next to the submission is still the one without any of it
    monkeypatch.setattr(evid, "fit", lambda t: {"mu": 6.0, "sigma": 0.8, "from": "the constants", "molecules": 0, "firm": evid.FIRM, "min": evid.MIN})
    assert plain["library"]["strong_match"] >= evid.MIN                         # (the file above did say its own numbers)
    off = infer.run(test, pack, tmp / "e_off" / "submission.csv", mass=1.0, after="uniq", errors="raise", **how)
    assert off["mass"]["firsts"]["other"] > 0 and off["after"]["steps"] == ["uniq"]
    assert (tmp / "e_off" / infer.BEFORE).read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()
    assert (tmp / "e_off" / "submission.csv").read_bytes() != (tmp / "e_plain" / "submission.csv").read_bytes()
    monkeypatch.undo()

    # one that breaks as a whole: the chances are as they were, and the log says FALLBACK (the ship refuses such a kernel)
    def breaks(*args, **kwargs):
        raise RuntimeError("the table is torn")

    monkeypatch.setattr(zdocs, "read", breaks)
    with pytest.raises(RuntimeError, match="the table is torn"):
        infer.run(test, pack, tmp / "e_raise" / "submission.csv", docs=table_d, docs_weight="1", errors="raise", **how)
    soft = infer.run(test, pack, tmp / "e_soft" / "submission.csv", docs=table_d, docs_weight="1", **how)
    assert soft["fallbacks"] == ["the documentation"] and soft["docs"] == {"error": "RuntimeError: the table is torn"}
    assert (tmp / "e_soft" / "submission.csv").read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()
    assert [x for x in infer.lines(soft) if x.startswith("ZINFER docs:")] == ["ZINFER docs: FAILED (RuntimeError: the table is torn): the lists are without it"]
    monkeypatch.setattr(evid, "evidence", breaks)
    soft = infer.run(test, pack, tmp / "e_soft2" / "submission.csv", mass=1.0, **how)
    assert soft["fallbacks"] == ["the mass evidence"] and soft["mass"] == {"error": "RuntimeError: the table is torn"}
    assert (tmp / "e_soft2" / "submission.csv").read_bytes() == (tmp / "e_plain" / "submission.csv").read_bytes()



def test_the_public_libraries(kaggle):
    """--extlib (casmi26.zero.extlib): the structures of the public libraries join the known ones, and a K candidate the
    training file never measured takes its library columns from their spectra; what the training file measured keeps the
    evidence the rankers were taught with, and the training file's own structures never enter the bank."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi26.zero import extlib

    tmp, pack, test = kaggle["tmp"], kaggle["pack"], kaggle["test"]
    how = dict(pubchem=kaggle["w"]["pubchem"], procs=2, device="cpu")
    with pytest.raises(FileNotFoundError, match="no ext_meta.json there"):
        infer.run(test, pack, tmp / "x_bad" / "submission.csv", extlib=tmp / "nowhere", errors="raise", **how)
    assert not (tmp / "x_bad").exists()
    plain = infer.run(test, pack, tmp / "x_plain" / "submission.csv", errors="raise", **how)
    assert "extlib" not in plain
    c0 = pd.read_parquet(tmp / "x_plain" / "zinfer_candidates.parquet")
    store = infer.Store(test)
    # the bank: the first PubChem candidate of some queries, measured as their query (each peak moved, intensities changed)
    rng = np.random.default_rng(3)
    chosen, records = {}, []
    for i, g in c0[c0["set"] == "P"].groupby("mol"):
        if len(chosen) >= 12:
            break
        smi, key = g["smiles"].iloc[0], g["key14"].iloc[0]
        r = store.query_rows(int(i), 8)
        if not len(r) or key in chosen.values():
            continue
        r = int(r[0])
        mz = np.asarray(store.mz[store.off[r]:store.off[r + 1]], np.float64) + rng.normal(0, 0.002, int(store.off[r + 1] - store.off[r]))
        it = np.asarray(store.it[store.off[r]:store.off[r + 1]], np.float64) * rng.uniform(0.7, 1.3, len(mz))
        neg = store.row_pol[r] < 0
        mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
        records.append({"SMILES": smi, "PEPMASS": mass + (-1.007276 if neg else 1.007276), "ADDUCT": "[M-H]-" if neg else "[M+H]+",
                        "IONMODE": "negative" if neg else "positive", "peaks": list(zip(mz, it))})
        chosen[int(i)] = key
    answer = kaggle["w"]["folds"] / "molecules.parquet"                    # a training structure: never in the bank
    st = pd.read_parquet(answer, columns=["smiles", "mass"]).dropna().iloc[0]
    records.append({"SMILES": st["smiles"], "PEPMASS": st["mass"] + 1.007276, "ADDUCT": "[M+H]+", "IONMODE": "positive",
                    "peaks": [(50.0, 1.0), (60.0, 0.5)]})
    raw = tmp / "x_raw"
    raw.mkdir()
    text = []
    for rec in records:
        text += ["BEGIN IONS"] + [f"{k}={v}" for k, v in rec.items() if k != "peaks"] + [f"{a:.5f} {b:.4f}" for a, b in rec["peaks"]] + ["END IONS"]
    (raw / "z21105617__test_ms2.mgf").write_text("\n".join(text) + "\n")
    bank = tmp / "x_bank"
    made = extlib.build(raw, kaggle["w"]["folds"], bank)
    assert made["molecules"] == len(chosen) and made["structures_in_training"] == 1

    info = infer.run(test, pack, tmp / "x_ext" / "submission.csv", extlib=bank, errors="raise", **how)
    assert info["fallbacks"] == [] and info["failed"] == []
    x = info["extlib"]
    assert x["molecules"] == len(chosen) and x["k_in_bank"] >= len(chosen) // 2 and 0 < x["k_with_evidence"] <= x["k_in_bank"]
    c1 = pd.read_parquet(tmp / "x_ext" / "zinfer_candidates.parquet")
    assert c1["molecule_id"].unique().tolist() == c0["molecule_id"].unique().tolist()
    moved = 0
    for i, key in chosen.items():
        mine = c1[(c1["mol"] == i) & (c1["key14"] == key)]
        assert len(mine) == 1                                               # in one set only
        if mine["set"].iloc[0] == "K":                                      # the known structures hold it now, with its spectra
            moved += 1
            assert mine["lib_best"].iloc[0] > 0.5 and np.isfinite(mine["lib_mean"].iloc[0])
    assert moved >= len(chosen) // 2
    # a candidate the training file measured keeps the evidence it had
    both = c0[(c0["set"] == "K") & c0["lib_best"].notna()].merge(c1[c1["set"] == "K"], on=["mol", "key14"], suffixes=("0", "1"))
    assert len(both) > 0 and np.allclose(both["lib_best0"], both["lib_best1"]) and np.allclose(both["lib_mean0"], both["lib_mean1"])
    said = json.loads((tmp / "x_ext" / "zinfer.json").read_text())
    assert said["extlib"]["k_with_evidence"] == x["k_with_evidence"]
    # libx after the gate: the bank's spectra, measured as their query, put their structure first (or shield the list)
    lx = infer.run(test, pack, tmp / "x_lx" / "submission.csv", extlib=bank, after="libx", errors="raise", **how)
    assert lx["fallbacks"] == [] and lx["after"]["steps"] == ["libx"]
    d = lx["after"]["libx"]
    assert d["refs"] > 0 and d["with_a_match"] >= len(chosen) // 2
    assert d["hits"] + d["shielded"] >= len(chosen) // 2
    sub = pd.read_csv(tmp / "x_lx" / "submission.csv")
    assert sub["molecule_id"].tolist() == kaggle["asked"]
    assert all(len(x.split(";")) <= 25 for x in sub["smiles"])
    assert any(x.startswith("ZINFER after libx") for x in infer.lines(lx))


def test_isdb_lotus(kaggle):
    """--isdb (casmi26.zero.isdb): a known candidate whose predicted spectrum looks like the query's climbs its list, inside
    the set K only; the list without it is written next to the submission, and asked wrongly the run stops before a lane."""
    from test_zero_isdb import _mgf

    from casmi26.zero import isdb as zisdb

    tmp, pack, test = kaggle["tmp"], kaggle["pack"], kaggle["test"]
    how = dict(pubchem=kaggle["w"]["pubchem"], procs=2, device="cpu")
    with pytest.raises(ValueError, match="--isdb-weight needs the bank"):
        infer.run(test, pack, tmp / "i_bad" / "submission.csv", isdb_weight=2.0, errors="raise", **how)
    with pytest.raises(ValueError, match="--mass, --docs, --np and --isdb are for a list"):
        infer.run(test, pack, tmp / "i_bad" / "submission.csv", which="known", isdb=tmp / "nowhere", isdb_weight=2.0, errors="raise", **how)
    with pytest.raises(FileNotFoundError, match="no isdb_meta.parquet there"):
        infer.run(test, pack, tmp / "i_bad" / "submission.csv", isdb=tmp / "nowhere", isdb_weight=2.0, errors="raise", **how)
    with pytest.raises(FileNotFoundError, match="the step fr325 needs the public files of FR 3-25"):
        infer.run(test, pack, tmp / "i_bad" / "submission.csv", after="fr325", fr=tmp / "nowhere", errors="raise", **how)
    assert not (tmp / "i_bad").exists()
    infer.run(test, pack, tmp / "i_plain" / "submission.csv", errors="raise", **how)
    c0 = pd.read_parquet(tmp / "i_plain" / "zinfer_candidates.parquet")
    store = infer.Store(test)
    records, chosen = [], {}
    for i, g in c0[c0["set"] == "K"].groupby("mol"):
        if len(g) < 3 or g["key14"].iloc[-1] in chosen.values():
            continue
        r = store.query_rows(int(i), 8)
        if not len(r):
            continue
        r = int(r[0])
        mz = np.asarray(store.mz[store.off[r]:store.off[r + 1]], np.float64)
        it = np.asarray(store.it[store.off[r]:store.off[r + 1]], np.float64)
        if len(mz) < 4:
            continue
        p = 1 if store.row_pol[r] >= 0 else -1
        key = g["key14"].iloc[-1]                                          # the list's last known candidate
        records.append({"mode": "positive" if p > 0 else "negative", "charge": "1+" if p > 0 else "1-", "smiles": g["smiles"].iloc[-1],
                        "key": key, "prec": float(store.row_prec[r]), "peaks": list(zip(mz, it * 100))})
        chosen[int(i)] = key
    assert len(chosen) >= 3
    raw = tmp / "i_raw"
    raw.mkdir()
    _mgf(raw / zisdb.FILES[0], [x for x in records if x["mode"] == "positive"])
    _mgf(raw / zisdb.FILES[1], [x for x in records if x["mode"] == "negative"])
    zisdb.build(raw, tmp / "i_bank")
    info = infer.run(test, pack, tmp / "i_isdb" / "submission.csv", isdb=tmp / "i_bank", isdb_weight=8.0, errors="raise", **how)
    assert info["fallbacks"] == [] and info["failed"] == []
    d = info["isdb"]
    assert d["weight"] == 8.0 and d["in_lotus"] >= len(chosen) and d["with_a_spectrum"] >= len(chosen) and d["median"] > 0.9
    assert d["firsts"]["other"] > 0
    assert (tmp / "i_isdb" / infer.BEFORE).read_bytes() == (tmp / "i_plain" / "submission.csv").read_bytes()   # the list without it
    c1 = pd.read_parquet(tmp / "i_isdb" / "zinfer_candidates.parquet")
    up = 0
    for i, key in chosen.items():
        g = c1[(c1["mol"] == i) & (c1["set"] == "K")]
        up += int(g.loc[g["prob"].idxmax(), "key14"] == key)
    assert up >= len(chosen) // 2                                           # the matched candidate is the set's first now
    assert any(x.startswith("ZINFER isdb: weight 8 inside K") for x in infer.lines(info))


def test_the_step_stack_from_the_fit_to_the_file(kaggle, capsys):
    """The stack fitted on the pack's own Phase 1 with the ranker's word (casmi26.zero.stack, the set chance) orders the
    file's lists: the run writes that word for the step, the same structures stay in every list."""
    from casmi26.zero import stack as zstack

    tmp, pack, test = kaggle["tmp"], kaggle["pack"], kaggle["test"]
    how = dict(pubchem=kaggle["w"]["pubchem"], procs=2, device="cpu")
    made = tmp / "stack_fit"
    res = zstack.fit(tmp / "rank", kaggle["w"]["folds"], tmp / "bench", made, procs=2, rounds=20, which="chance")
    assert res["chosen"]["set"] == "chance" and (made / "stack.txt").exists()
    with pytest.raises(FileNotFoundError, match="no stack in"):               # the pack holds none: said before any lane
        infer.run(test, pack, tmp / "s_none" / "submission.csv", after="stack", errors="raise", **how)
    with pytest.raises(ValueError, match="--stack names the folder of the step stack"):
        infer.run(test, pack, tmp / "s_none" / "submission.csv", stack=made, errors="raise", **how)
    assert not (tmp / "s_none").exists()
    plain = infer.run(test, pack, tmp / "s_plain" / "submission.csv", errors="raise", **how)
    capsys.readouterr()
    info = infer.run(test, pack, tmp / "s_all" / "submission.csv", after="stack", stack=made, errors="raise", **how)
    told = info["after"]["stack"]
    assert info["fallbacks"] == [] and info["failed"] == [] and info["after"]["failed_steps"] == [] and "error" not in told
    assert told["set"] == "chance" and told["lists"] == plain["molecules"] and 0 < told["scored"] <= told["lists"]
    assert any(x.startswith("ZINFER after stack: the first") for x in infer.lines(info))
    assert (tmp / "s_all" / infer.BEFORE).read_bytes() == (tmp / "s_plain" / "submission.csv").read_bytes()      # the gate's list, kept
    a, b = pd.read_csv(tmp / "s_plain" / "submission.csv"), pd.read_csv(tmp / "s_all" / "submission.csv")
    assert a["molecule_id"].tolist() == b["molecule_id"].tolist() == kaggle["asked"]
    assert all(sorted(x.split(";")) == sorted(y.split(";")) for x, y in zip(a["smiles"], b["smiles"]))           # only the order changes
    assert int((a["smiles"] != b["smiles"]).sum()) == told["changed"] == info["after"]["lists_changed"]
    assert sum(x.split(";")[0] != y.split(";")[0] for x, y in zip(a["smiles"], b["smiles"])) == told["firsts_changed"]
    cand = pd.read_parquet(tmp / "s_all" / "zinfer_candidates.parquet")       # the ranker's word, as the run wrote it for the step
    assert all(c in cand.columns for c in zstack.OWN) and np.isfinite(cand[list(zstack.OWN)].to_numpy(np.float64)).all()
    assert cand.groupby(["mol", "set"])["set_place"].min().eq(1).all() and not cand.duplicated(["mol", "set", "set_place"]).any()
    by_place = cand.sort_values(["mol", "set", "set_place"], kind="stable")
    assert (by_place.groupby(["mol", "set"])["sc"].diff().dropna() <= 1e-9).all()
    assert not any(c in pd.read_parquet(tmp / "s_plain" / "zinfer_candidates.parquet").columns for c in zstack.OWN)   # a run without the step is as it was
