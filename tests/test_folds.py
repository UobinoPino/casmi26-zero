"""The evaluation pool, its folds, the fold encoders and out-of-fold validation (casmi26.folds)."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi26 import folds
from casmi26.data import TRAIN
from casmi26.folds import fold_of, pool_hash, pool_structures, silver_keys, silver_structures


def _silver(synthetic_data, tmp_path, monkeypatch, n=2):
    """Point silver_keys.txt at n enveda-180 structures that have no np-examples spectra."""
    meta = pd.read_parquet(synthetic_data / TRAIN, columns=["ingest_lib", "inchikey14"])
    gold = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"])
    keys = sorted(set(meta.loc[meta["ingest_lib"] == "enveda-180", "inchikey14"]) - gold)[:n]
    assert len(keys) == n
    path = tmp_path / "silver_keys.txt"
    path.write_text("# test silver set\n" + "\n".join(keys) + "\n")
    monkeypatch.setattr(folds, "SILVER_KEYS", path)
    return set(keys), gold


def test_fold_of_is_stable_and_balanced():
    keys = [f"KEY{i:011d}" for i in range(4000)]
    a = np.array([fold_of(k) for k in keys])
    assert (a == np.array([fold_of(k) for k in keys])).all()  # no per-process hash seed
    assert set(a) == {0, 1, 2, 3} and np.bincount(a).min() > 900
    assert fold_of("ABRXQEUQPOLTHQ") == fold_of("ABRXQEUQPOLTHQ", 4) and fold_of("A", 2) in (0, 1)
    assert pool_hash(["b", "a"]) == pool_hash(["a", "b"]) != pool_hash(["a"])


def test_pool_is_gold_plus_silver(synthetic_data, tmp_path, monkeypatch):
    from casmi26.library import LibrarySearch

    monkeypatch.setattr(folds, "SILVER_KEYS", tmp_path / "absent.txt")
    assert silver_keys() == set()
    search = LibrarySearch(synthetic_data / TRAIN)
    s, lib = search.structures, search.meta["ingest_lib"].astype(object).to_numpy()
    assert len(silver_structures(s)) == 0
    gold_only = set(pool_structures(s, lib).tolist())
    silver, gold = _silver(synthetic_data, tmp_path, monkeypatch)
    assert silver_keys() == silver
    pool = set(pool_structures(s, lib).tolist())
    assert {str(s.key14[i]) for i in gold_only} == gold
    assert {str(s.key14[i]) for i in pool} == gold | silver
    assert {str(s.key14[i]) for i in silver_structures(s)} == silver


def test_dataset_holds_out_one_fold(synthetic_data, tmp_path, monkeypatch):
    from casmi26.analog import fingerprint
    from casmi26.fptrain import build_dataset
    from casmi26.library import LibrarySearch

    silver, gold = _silver(synthetic_data, tmp_path, monkeypatch)
    pool_keys = gold | silver
    k = fold_of(min(silver), 2)
    path = build_dataset(synthetic_data / TRAIN, tmp_path / "ds.npz", per_struct=3, workers=1,
                         fold=k, folds=2)  # fmt: skip
    z = np.load(path)
    config = json.loads(str(z["config"]))
    assert config["fold"] == k and config["folds"] == 2 and config["silver"] == 2
    assert config["eval_pool"] == len(pool_keys) and config["holdout_lib"] is None
    assert config["pool_hash"] == pool_hash(pool_keys)
    s = LibrarySearch(synthetic_data / TRAIN).structures
    fp_of = {str(s.key14[i]): fingerprint(s.smiles[i]).tobytes() for i in range(len(s))}
    trained = {row.tobytes() for row in z["pool_fp"]}
    held = {key for key in pool_keys if fold_of(key, 2) == k}
    kept = pool_keys - held
    assert held and not {fp_of[key] for key in held} & trained  # fold k: never seen
    assert kept and {fp_of[key] for key in kept} <= trained  # the other fold: trained on


def test_fragment_models_never_see_the_silver_set(synthetic_data, tmp_path, monkeypatch):
    from casmi26.cleavage import build_dataset as cleavage_dataset
    from casmi26.fragmodel import training_rows

    def quiet(_m):
        return None

    rows, _, s = training_rows(synthetic_data / TRAIN, 10_000, 0, ("enveda-np-examples",), None,
                               log=quiet, panel_holdout=False)  # fmt: skip
    silver, _ = _silver(synthetic_data, tmp_path, monkeypatch)
    before = {str(k) for k in s.key14[s.row_struct[rows]]}
    assert silver <= before  # they were training rows until listed as silver
    rows, _, s = training_rows(synthetic_data / TRAIN, 10_000, 0, ("enveda-np-examples",), None,
                               log=quiet, panel_holdout=False)  # fmt: skip
    assert not silver & {str(k) for k in s.key14[s.row_struct[rows]]}
    _, _, struct = cleavage_dataset(synthetic_data / TRAIN, n_spectra=10_000, log=quiet)
    from casmi26.structures import Structures

    keys = Structures.from_meta(pd.read_parquet(synthetic_data / TRAIN)).key14
    assert len(struct) and not silver & {str(keys[i]) for i in np.unique(struct)}


def _ensemble(folds_of, k=2, pool="abc"):
    models = [SimpleNamespace(config={"fold": f, "folds": k, "pool_hash": pool}) for f in folds_of]
    return SimpleNamespace(models=models)


class _Structures(SimpleNamespace):
    def __len__(self):
        return len(self.key14)


def test_restrict_to_folds_keeps_each_molecules_own_encoder(tmp_path, monkeypatch):
    from casmi26.validate import restrict_to_folds

    monkeypatch.setattr(folds, "SILVER_KEYS", tmp_path / "absent.txt")
    keys = np.array(["AAAA", "BBBB", "CCCC", "DDDD"], dtype=object)
    assert {fold_of(k, 2) for k in keys} == {0, 1}
    structures = _Structures(key14=keys, row_struct=np.array([0, 1, 2, 3]))
    meta = pd.DataFrame({"ingest_lib": ["enveda-np-examples"] * 4})
    logits = {f"m{i}": np.arange(4, dtype=float)[:, None] * np.ones((4, 3)) for i in range(4)}
    search = SimpleNamespace(fp_model=_ensemble([0, 1, 0, 1], pool=pool_hash(keys)),
                             structures=structures, meta=meta, fp_logits=dict(logits))  # fmt: skip
    golds = [SimpleNamespace(struct=i) for i in range(4)]
    queries = [SimpleNamespace(molecule_id=f"m{i}") for i in range(4)]
    logs = []
    restrict_to_folds(search, golds, queries, log=logs.append)
    for i, key in enumerate(keys):
        own = [0, 2] if fold_of(key, 2) == 0 else [1, 3]
        np.testing.assert_array_equal(search.fp_logits[f"m{i}"][:, 0], own)
    assert not any("WARNING" in m for m in logs)

    search.fp_logits = dict(logits)
    search.fp_model = _ensemble([0, 0], pool="other")
    with pytest.raises(SystemExit, match="no encoder for folds"):
        restrict_to_folds(search, golds, queries, log=logs.append)
    assert any("WARNING" in m for m in logs)
    search.fp_model = SimpleNamespace(models=[SimpleNamespace(config={"holdout_lib": "x"})])
    with pytest.raises(SystemExit, match="fold encoders"):
        restrict_to_folds(search, golds, queries, log=logs.append)


def test_validate_oof_end_to_end(synthetic_data, tmp_path, monkeypatch):
    from casmi26.fpmodel import random_model
    from casmi26.validate import compare
    from casmi26.validate import main as validate_main

    _silver(synthetic_data, tmp_path, monkeypatch)
    paths = []
    for f in range(2):
        m = random_model(seed=f)
        m.config.update(fold=f, folds=2)
        paths += ["--fp-model", str(tmp_path / f"fp_model_fold{f}.npz")]
        m.save(tmp_path / f"fp_model_fold{f}.npz")
    common = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid",
              "--database", "oracle", "--classes", "C1,C2", "--workers", "1"]  # fmt: skip
    record = validate_main([*common, *paths, "--oof", "--tag", "oof"])
    assert record["oof"] is True and record["summary"]["C2"]["n"] > 0
    assert "fp_mrr" in record["summary"]["C2"]
    results = pd.read_csv(record["csv"])
    assert "rank_fp" in results and results["rank_fp"].notna().any()
    silver = validate_main([*common, *paths, "--oof", "--lib", "enveda-180", "--gold-keys",
                            str(folds.SILVER_KEYS), "--tag", "silver"])  # fmt: skip
    assert silver["summary"]["C2"]["n"] == 2
    plain = validate_main([*common, "--fp-model", str(tmp_path / "fp_model_fold0.npz"),
                           "--tag", "plain"])  # fmt: skip
    table = compare([plain["csv"], record["csv"]])
    assert set(table["class"]) == {"C1", "C2"}


def test_fold_encoder_records_its_fold(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from casmi26.fpmodel import FingerprintModel, describe
    from casmi26.fptrain import main as train_main

    _silver(synthetic_data, tmp_path, monkeypatch)
    out = tmp_path / "fp_model_fold1.npz"
    train_main(["--data", str(synthetic_data), "--work", str(tmp_path), "--out", str(out),
                "--fold", "1", "--folds", "2", "--no-ce", "--dm-bins", "0", "--aux-weight", "0",
                "--steps", "10", "--batch", "8", "--d", "32", "--layers", "1", "--heads", "4",
                "--hidden", "32", "--negatives", "3", "--val-every", "5", "--workers", "1"])  # fmt: skip
    model = FingerprintModel.load(out)
    assert model.config["fold"] == 1 and model.config["folds"] == 2
    assert not model.use_ce and not model.dm_bins  # the v1 recipe
    assert "fold 1/2 of the evaluation pool" in describe(model)
    assert list(tmp_path.glob("fp_dataset_*_fold1of2_s2_*.npz"))
