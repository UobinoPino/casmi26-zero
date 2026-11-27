"""pool_gap: counts Engine 2-only structures; refuses unsafe pickles."""

import pickle

import numpy as np
import pandas as pd
import pytest

from casmi26 import pool_gap


class Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_counts_and_eval_shares(tmp_path):
    pd.DataFrame({"key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], "smiles": ["C", "CC"], "mass": [1.0, 2.0]}) \
        .to_parquet(tmp_path / "pool_meta.parquet")
    with open(tmp_path / "coco_meta.pkl", "wb") as f:
        pickle.dump({"keys": np.array(["AAAAAAAAAAAAAA-X", "CCCCCCCCCCCCCC-Y"], dtype=object), "smiles": ["C", "CCC"]}, f)
    with open(tmp_path / "bio_meta.pkl", "wb") as f:
        pickle.dump({"keys": ["DDDDDDDDDDDDDD", "CCCCCCCCCCCCCC"], "smiles": ["CO", "CCC"]}, f)
    pd.DataFrame({"inchikey14": ["AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC", "ZZZZZZZZZZZZZZ"], "role": "gold"}) \
        .to_csv(tmp_path / "ev.csv", index=False)
    r = pool_gap.gap(tmp_path / "pool_meta.parquet", {"coco": tmp_path / "coco_meta.pkl", "bio": tmp_path / "bio_meta.pkl"},
                     tmp_path / "ev.csv", tmp_path / "out", log=lambda m: None)
    assert r["coco"] == {"structures": 2, "not_in_engine1": 1} and r["union_not_in_engine1"] == 2
    assert set(pd.read_parquet(tmp_path / "out" / "e2_only.parquet")["k14"]) == {"CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"}
    t = r["eval"].loc["gold"]
    assert all(np.isclose(t[c], 1 / 3, atol=1e-3) for c in ("in_e1", "e2_only", "neither"))


def test_unsafe_pickle_is_refused(tmp_path):
    p = tmp_path / "x.pkl"
    p.write_bytes(pickle.dumps({"keys": [Evil()]}))
    with pytest.raises(pickle.UnpicklingError):
        pool_gap.safe_load(p)
