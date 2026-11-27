"""Learned ranker: features, training with out-of-fold check, and use in the submission."""

import numpy as np
import pandas as pd
import pytest

from casmi26 import ranker as ranker_module
from casmi26.analog import AnalogParams, HybridSearch
from casmi26.data import TEST, TRAIN, load_queries
from casmi26.fpmodel import random_model
from casmi26.library import main as library_main
from casmi26.library import make_queries
from casmi26.ranker import Ranker, collapse, features, group_rr
from casmi26.submission import validate as validate_submission
from casmi26.synthetic import truth
from casmi26.validate import main as validate_main


def test_compiled_trees_match_lightgbm():
    lgb = pytest.importorskip("lightgbm")
    from casmi26.ranker import Trees

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    X[:, 2] = np.where(rng.random(600) < 0.3, 0.0, X[:, 2])
    y = (np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 1]) > 0.8).astype(float)
    data = lgb.Dataset(X, y, group=[30] * 20)
    params = {"objective": "lambdarank", "verbose": -1, "num_leaves": 7, "min_data_in_leaf": 5}
    boosters = [lgb.train({**params, "seed": s}, data, num_boost_round=20) for s in range(2)]
    expected = np.mean([b.predict(X) for b in boosters], axis=0)
    trees = Trees.from_json(Trees.from_boosters(boosters).to_json())
    np.testing.assert_allclose(trees.predict(X), expected, rtol=1e-9, atol=1e-9)


def test_features_and_collapse(synthetic_data):
    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20))
    meta, spectra, raw = load_queries(synthetic_data / TEST)
    query = make_queries(meta, spectra, raw=raw)[0]
    search.prepare([query.mass])
    ev = search.evidence(query, modes=["max", "hybrid"], n_max=800, fragments=True)
    X, names = features(ev, search.analog)
    assert X.shape == (len(ev.table), len(names)) and len(set(names)) == len(names)
    assert {"library", "lib_best", "an_hybrid_800_1", "fp", "linear_z", "g_log_n0"} <= set(names)
    assert np.isnan(X[:, names.index("fp")]).all()  # no fingerprint model: missing, not zero
    t = ev.table
    answer = np.zeros(len(t), bool)
    answer[-1] = True
    g = collapse(X, t, answer, np.arange(len(t), dtype=float))
    key = t["key14"].where(t["key14"].notna(), t["smiles"])
    assert len(g["y"]) == key.nunique() and g["y"].sum() == 1
    assert group_rr(-g["linear"], g) > 0 or g["tier"][g["y"] == 1][0] > 0


def test_train_write_and_submit(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    model = tmp_path / "fp_model.npz"
    random_model().save(model)
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    args += ["--fp-model", str(model), "--ranker-rounds", "20"]
    record = validate_main([*args, "--train-ranker", "--write-ranker", "--tag", "rk"])
    report = record["ranker"]
    assert {"C1", "C2", "expected_lb_change"} <= set(report)
    assert 0 <= report["C2"]["ranker"] <= 1 and report["C2"]["n"] > 0
    loaded = Ranker.load()
    assert loaded is not None and loaded.uses_fp and loaded.n_models == 5

    used = validate_main([*args, "--use-ranker", "--classes", "C1,C2", "--tag", "use"])
    assert used["summary"]["C1"]["n"] > 0
    out = library_main(
        [
            "--data",
            str(synthetic_data),
            "--out",
            str(tmp_path / "sub.csv"),
            "--fp-model",
            str(model),
        ]
    )
    validate_submission(pd.read_csv(out), list(truth()))

    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20))
    assert "needs the fingerprint model" in search.use_ranker(loaded)  # no model: hand-weighted
    assert search.ranker is None


def test_ranker_trains_on_hard_class2(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    args += ["--classes", "C1,C2,C2h", "--train-ranker", "--ranker-rounds", "10", "--tag", "h"]
    report = validate_main(args)["ranker"]
    assert {"C1", "C2", "C2h"} <= set(report)


def test_v2_features_multi_member_and_two_stage(synthetic_data, tmp_path):
    from casmi26.fpmodel import load_models
    from casmi26.ranker import Trees, feature_group, stage1_top

    random_model(seed=1, ce=True, dm_bins=501).save(tmp_path / "a.npz")
    random_model(seed=2).save(tmp_path / "b.npz")
    model = load_models([tmp_path / "a.npz", tmp_path / "b.npz"])
    search = HybridSearch(synthetic_data / TRAIN, analog=AnalogParams(n_analogs=20), fp_model=model)
    meta, spectra, raw = load_queries(synthetic_data / TEST)
    queries = make_queries(meta, spectra, raw=raw)
    search.prepare([q.mass for q in queries])
    search.precompute_fp(queries)
    assert search.fp_logits[queries[0].molecule_id].shape[0] == 2  # per-model logits kept
    ev = search.evidence(queries[0], modes=["max", "hybrid"], n_max=800, fragments=True)
    X, names = features(ev, search.analog)
    for name in ("fp_m0", "fp_m1", "fp_softtan", "rrf", "tan_top_fp", "f_count", "p_heavy"):
        assert name in names and np.isfinite(X[:, names.index(name)]).any(), name
    assert np.isnan(X[:, names.index("fp_m2")]).all()
    assert (
        feature_group("fp_softtan_z") == "fp_views"
        and feature_group("an_max_800_1") == "analog_max"
    )
    assert feature_group("p_heavy") == "structure" and feature_group("f_count") == "formula"

    rng = np.random.default_rng(0)
    arrays = {"feature": np.array([0, 0, 0]), "threshold": np.array([0.0, 0, 0]),
              "left": np.array([1, 0, 0]), "right": np.array([2, 0, 0]),
              "default_left": np.array([1, 0, 0]), "missing": np.array([0, 0, 0]),
              "leaf": np.array([0, 1, 1]), "value": np.array([0.0, -1.0, 1.0])}  # fmt: skip
    trees = Trees(arrays, np.array([0]), 1, 1)
    member = {"trees": trees, "features": [names[0]], "weight": 1.0}
    ranker = Ranker([member, {**member, "weight": 2.0}], {})
    scores = ranker.predict(X, names)
    assert scores.shape == (len(X),)
    t = ev.table
    group = {"tier": t["tier"].to_numpy(), "err": np.abs(t["err_ppm"].to_numpy()),
             "nspec": t["n_spectra"].to_numpy(), "linear": rng.random(len(t))}  # fmt: skip
    two_stage = Ranker([member], {}, stage2_k=3).predict(X, names, group)
    top = stage1_top(group, 3)
    assert (two_stage[top] > 1e5).all() and np.allclose(two_stage[~top], group["linear"][~top])


def test_lab_end_to_end(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from casmi26 import lab, paths

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    random_model().save(tmp_path / "m.npz")
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    args += ["--fp-model", str(tmp_path / "m.npz"), "--classes", "C1,C2,C2h", "--tag", "lab"]
    validate_main([*args, "--hard-tanimoto", "0.3", "--save-features", str(tmp_path / "f.pkl")])
    groups, _, meta = lab.load_features(tmp_path / "f.pkl")
    assert {g["cls"] for g in groups} == {"C1", "C2", "C2h"} and meta["uses_fp"]
    out = tmp_path / "ranker.json"
    report = lab.main(["--features", str(tmp_path / "f.pkl"), "--budget", "2", "--folds", "2",
                       "--write", "--out", str(out)])  # fmt: skip
    assert report["choice"]["objective"] >= 0 and out.exists()
    assert report["information"] and "hand_weighted" in report and "ablation" in report
    loaded = Ranker.load(out)
    assert loaded.uses_fp and loaded.members
    assert list((tmp_path / "experiments" / "lab").glob("*.json"))


def test_old_ranker_files_still_load(tmp_path):
    import json

    from casmi26.ranker import Trees

    arrays = {"feature": [0, 0, 0], "threshold": [0.5, 0, 0], "left": [1, 0, 0],
              "right": [2, 0, 0], "default_left": [1, 0, 0], "missing": [0, 0, 0],
              "leaf": [0, 1, 1], "value": [0.0, -1.0, 1.0]}  # fmt: skip
    old = {"features": ["a"], "meta": {"uses_fp": False},
           "trees": {"arrays": arrays, "roots": [0], "n_models": 1, "depth": 1}}  # fmt: skip
    (tmp_path / "old.json").write_text(json.dumps(old))
    ranker = Ranker.load(tmp_path / "old.json")
    assert ranker.predict(np.array([[0.2], [0.9]], np.float32)).tolist() == [-1.0, 1.0]
    ranker.save(tmp_path / "new.json")
    assert json.loads((tmp_path / "new.json").read_text())["members"][0]["trees"]["encoding"]
    again = Ranker.load(tmp_path / "new.json")
    assert again.predict(np.array([[0.2], [0.9]], np.float32)).tolist() == [-1.0, 1.0]
    assert isinstance(again.members[0]["trees"], Trees)


def test_evidence_set_drops_provenance_and_backfills_old_files():
    from casmi26.ranker import backfill, evidence_features

    names = ["library", "an_max_800_1", "an_hybrid_800_1", "fp", "frag", "fp_softtan", "is_train",
             "log_spectra", "linear", "linear_z", "fp_z", "p_rings", "rrf", "g_lib_max"]  # fmt: skip
    ev = evidence_features(names)
    assert {"library", "fp", "fp_z", "g_lib_max"} <= set(ev)
    assert not {"is_train", "log_spectra", "linear", "linear_z", "p_rings", "rrf"} & set(ev)
    rng = np.random.default_rng(0)
    groups = [{"X": rng.random((7, len(names))).astype(np.float32)} for _ in range(3)]
    out = backfill(groups, names)
    assert out[-6:] == ["rrf_ev", "rrf_ev_nolib", "n_top5_ev", "rrf_nf", "rrf_nf_nolib", "n_top5_nf"]
    assert all(g["X"].shape == (7, len(out)) for g in groups)
    assert backfill(groups, out) == out  # already there: unchanged


def test_database_scope_keeps_hand_weighted_slots(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from casmi26 import lab, paths
    from casmi26.ranker import slot_scores

    # slot_scores: train rows keep their hand-weighted positions; database rows are reordered
    g = {"tier": np.zeros(5, int), "err": np.zeros(5), "nspec": np.zeros(5),
         "linear": np.array([5.0, 4.0, 3.0, 2.0, 1.0])}  # fmt: skip
    is_train = np.array([True, False, True, False, False])
    s = slot_scores(g, is_train, np.array([0.0, 1.0, 0.0, 3.0, 2.0]))
    assert list(np.argsort(-s)) == [0, 3, 2, 4, 1]

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    model = tmp_path / "m.npz"
    random_model().save(model)
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
                             "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1", "CC(=O)OCc1ccccc1"],
                  "formula": ["C9H10O2", "C6H12O6", "C9H10O2", "C9H10O2", "C9H10O2"]}).to_csv(
        tmp_path / "db.csv", index=False)  # fmt: skip
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid",
            "--fp-model", str(model), "--classes", "C1,C2,C2h", "--hard-tanimoto", "0.3",
            "--database", str(tmp_path / "db.csv")]  # fmt: skip
    base = validate_main([*args, "--save-features", str(tmp_path / "f.pkl"), "--tag", "base"])
    report = lab.main(["--features", str(tmp_path / "f.pkl"), "--scope", "database",
                       "--sets", "evidence", "--folds", "2", "--write",
                       "--out", str(tmp_path / "ranker.json")])  # fmt: skip
    assert report["scope"] == "database" and report["search"]
    loaded = Ranker.load()
    assert loaded.scope == "database" and loaded.uses_fp
    used = validate_main([*args, "--use-ranker", "--tag", "db"])
    assert used["summary"]["C1"]["mrr"] == pytest.approx(base["summary"]["C1"]["mrr"])
    out = library_main(["--data", str(synthetic_data), "--out", str(tmp_path / "s.csv"),
                        "--fp-model", str(model), "--database", str(tmp_path / "db.csv")])  # fmt: skip
    validate_submission(pd.read_csv(out), list(truth()))


def test_nofp_features_drop_every_fingerprint_channel():
    from casmi26.ranker import nofp_features

    names = ["library", "lib_best", "an_max_800_1", "an_max_800_1_z", "frag", "frag_rank", "fp",
             "fp_z", "fp_rank", "fp_blk_ecfp4", "fp_blk_ecfp4_z", "fp_softtan", "fp_support",
             "tan_top_an_max_800_1", "tan_max_other", "f_fp_gap", "f_same_top_fp", "g_fp_gap12",
             "g_lib_max", "rrf_ev", "n_top5_ev", "rrf_nf", "n_top5_nf", "linear", "is_train",
             "p_rings"]  # fmt: skip
    assert nofp_features(names) == ["library", "lib_best", "an_max_800_1", "an_max_800_1_z",
                                    "frag", "frag_rank", "g_lib_max", "rrf_nf", "n_top5_nf"]  # fmt: skip


def test_mix_ranker_blends_a_second_member(synthetic_data, tmp_path, monkeypatch):
    """Phase 2: a database-scope ranker without fingerprint features, trained on another
    library's simulations (no fingerprint model), blended with the shipped one."""
    pytest.importorskip("lightgbm")
    from casmi26 import lab, paths

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    model = tmp_path / "m.npz"
    random_model().save(model)
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
                             "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1", "CC(=O)OCc1ccccc1"],
                  "formula": ["C9H10O2", "C6H12O6", "C9H10O2", "C9H10O2", "C9H10O2"]}).to_csv(
        tmp_path / "db.csv", index=False)  # fmt: skip
    common = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid",
              "--hard-tanimoto", "0.3", "--database", str(tmp_path / "db.csv")]  # fmt: skip
    validate_main([*common, "--fp-model", str(model), "--classes", "C1,C2,C2h",
                   "--save-features", str(tmp_path / "v.pkl")])  # fmt: skip
    record = validate_main([*common, "--lib", "public-lib-a", "--classes", "C2,C2h",
                            "--exclude-lib", "enveda-np-examples",
                            "--save-features", str(tmp_path / "mix.pkl")])  # fmt: skip
    mix, names, meta = lab.load_features(tmp_path / "mix.pkl")
    assert {g["cls"] for g in mix} == {"C2", "C2h"} and not meta["uses_fp"]
    assert "rrf_nf" in names and record["exclude_lib"] == ["enveda-np-examples"]
    lab.main(["--features", str(tmp_path / "v.pkl"), "--scope", "database", "--sets", "evidence",
              "--folds", "2", "--write", "--out", str(tmp_path / "ranker.json")])  # fmt: skip
    out = tmp_path / "ranker_mix.json"
    report = lab.main(["--features", str(tmp_path / "v.pkl"), "--scope", "mix", "--mix",
                       str(tmp_path / "mix.pkl"), "--folds", "2", "--write", "--out", str(out)])  # fmt: skip
    assert report["scope"] == "mix" and {r["source"] for r in report["search"]} == {
        "np", "mix", "mix+np"}
    mixed = Ranker.load(out)
    assert mixed.scope == "database" and mixed.uses_fp and len(mixed.members) == 2
    assert not any(f.startswith("fp") for f in mixed.members[1]["features"])
    assert sum(m["weight"] for m in mixed.members) == pytest.approx(1.0)
    sub = library_main(["--data", str(synthetic_data), "--out", str(tmp_path / "s.csv"),
                        "--fp-model", str(model), "--database", str(tmp_path / "db.csv"),
                        "--ranker", str(out)])  # fmt: skip
    validate_submission(pd.read_csv(sub), list(truth()))
    with pytest.raises(FileNotFoundError):
        library_main(["--data", str(synthetic_data), "--out", str(tmp_path / "t.csv"),
                      "--fp-model", str(model), "--database", str(tmp_path / "db.csv"),
                      "--ranker", str(tmp_path / "missing.json")])  # fmt: skip


def test_gold_filters(synthetic_data):
    from casmi26.library import LibrarySearch
    from casmi26.validate import gold_set

    search = LibrarySearch(synthetic_data / "train.parquet")
    every, _ = gold_set(search, "public-lib-a")
    kept, _ = gold_set(search, "public-lib-a", exclude_libs=("enveda-180",))
    enveda = set(search.meta.loc[search.meta["ingest_lib"] == "enveda-180", "inchikey14"])
    assert 0 < len(kept) < len(every)
    assert not {search.structures.key14[g.struct] for g in kept} & enveda
    np_like, _ = gold_set(search, "public-lib-a", np_like=True)
    assert len(np_like) <= len(every)
