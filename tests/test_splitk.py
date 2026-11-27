"""splitK: one fold per metric identity, a sealed holdout, and the committed split read back."""

import json

import pandas as pd

from casmi26 import splitk
from casmi26.metric import metric_key


def test_folds_follow_the_metric_identity_and_the_holdout_is_sealed(synthetic_data, tmp_path):
    s = splitk.structures(synthetic_data / "train.parquet")
    s["metric_key"] = splitk.metric_keys(s["smiles"].tolist(), procs=1)
    silver = set(s["inchikey14"].iloc[:4])
    a = splitk.assign(s, silver, folds=5, holdout_gold=1, holdout_silver=0.5)
    # structures the metric cannot tell apart (the synthetic keto/enol pair) share role and fold
    assert a.groupby("metric_key")[["fold", "role"]].nunique().max().max() == 1
    assert set(a.loc[a["libs"].str.contains(splitk.GOLD_LIB), "role"]) == {"gold"}
    pool = a[a["role"] != "train"].drop_duplicates("metric_key")
    held = pool[pool["fold"] == -1]
    assert (held["role"] == "gold").sum() == 1 and (held["role"] == "silver").sum() == round(0.5 * (pool["role"] == "silver").sum())
    assert (a.loc[a["role"] == "train", "fold"] >= 0).all()  # only pool structures are held out
    rest = a[a["fold"] >= 0]
    assert all(f == splitk.fold_of(k, 5) for k, f in zip(rest["metric_key"], rest["fold"]))
    # the same inputs give the same split
    assert a.equals(splitk.assign(s, silver, folds=5, holdout_gold=1, holdout_silver=0.5))


def test_build_writes_the_committed_files_and_split_reads_them(synthetic_data, tmp_path):
    keys = tmp_path / "silver.txt"
    t = pd.read_parquet(synthetic_data / "train.parquet", columns=["inchikey14", "ingest_lib"])
    keys.write_text("# test\n" + "\n".join(sorted(set(t.loc[t["ingest_lib"] == "enveda-180", "inchikey14"]))[:3]) + "\n")
    out = tmp_path / "splits"
    m = splitk.build(synthetic_data, out, keys, folds=5, holdout_gold=1, holdout_silver=0.34)
    assert (out / "splitk_eval.csv").exists() and (out / "splitk_assignment.parquet").exists()
    assert json.loads((out / "splitk_manifest.json").read_text())["eval_sha256"] == m["eval_sha256"]
    sp = splitk.Split(out)
    full = pd.read_parquet(out / "splitk_assignment.parquet")
    for k, f, role in zip(full["metric_key"], full["fold"], full["role"]):
        assert sp.fold(k) == f and sp.role(k) == role
        assert sp.trainable(k, None) == (f != -1)
        assert all(sp.trainable(k, j) == (f not in (-1, j)) for j in range(5))
    held = full.loc[full["fold"] == -1, "metric_key"].iloc[0]
    assert not any(sp.trainable(held, j) for j in [None, *range(5)])


def test_metric_key_ignores_stereo_like_the_official_metric():
    assert metric_key("C[C@H](O)C(=O)O") == metric_key("C[C@@H](O)C(=O)O") == metric_key("CC(O)C(=O)O")
