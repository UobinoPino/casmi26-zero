"""placement: each evaluation molecule's sources and the class it would have on the hidden test."""

import pickle

import numpy as np
import pandas as pd
import pytest

from casmi26 import placement, splitk


def test_place_finds_each_source_and_derives_the_class(synthetic_data, tmp_path):
    sp = tmp_path / "splits"
    silver = tmp_path / "silver.txt"
    t = pd.read_parquet(synthetic_data / "train.parquet", columns=["inchikey14", "ingest_lib", "normalized_smiles"])
    silver.write_text("\n".join(sorted(set(t.loc[t.ingest_lib == "enveda-180", "inchikey14"]))[:3]) + "\n")
    splitk.build(synthetic_data, sp, silver, folds=5, holdout_gold=0, holdout_silver=0.0)
    ev = pd.read_csv(sp / "splitk_eval.csv").drop_duplicates("metric_key")
    smi = dict(zip(t.inchikey14, t.normalized_smiles))
    first, second = ev.iloc[0], ev.iloc[1]
    m = tmp_path / "master"
    for d in ("p/coco", "p/bio", "a/pool", "d/pop"):
        (m / "datasets" / d).mkdir(parents=True)
    (m / "datasets/p/coco/coco_meta.pkl").write_bytes(pickle.dumps({"keys": ["X"], "smiles": [smi[first.inchikey14]]}))
    (m / "datasets/p/bio/bio_meta.pkl").write_bytes(pickle.dumps({"keys": [], "smiles": []}))
    pd.DataFrame({"smiles": [smi[second.inchikey14], "CCO"], "src": ["train", "coconut"]}).to_parquet(m / "datasets/a/pool/pool_meta.parquet")
    np.save(m / "datasets/d/pop/pc_ik14.npy", np.array([second.inchikey14.encode(), b"AAAAAAAAAAAAAA"], dtype="S14"))
    out = tmp_path / "placement.csv"
    r = placement.place(m, sp, sp / "splitk_assignment.parquet", None, out, log=lambda s: None).set_index("metric_key")
    assert r.loc[first.metric_key, "coco"] and not r.loc[second.metric_key, "coco"]
    assert r.loc[second.metric_key, "v2pool"] and r.loc[second.metric_key, "pubchem"]
    assert not r["bio"].any()
    cls = np.where(r.other_libs != "", 1, np.where(r.pubchem | r.coco, 2, 3))
    assert (r.hidden_class == cls).all() and out.with_suffix(".json").exists()


def test_unpickler_refuses_code():
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    with pytest.raises(pickle.UnpicklingError):
        placement._SafeUnpickler(__import__("io").BytesIO(pickle.dumps(Evil()))).load()
