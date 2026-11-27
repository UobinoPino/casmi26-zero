import json

import numpy as np
import pandas as pd

from casmi26 import isomer_gate as ig


def test_ranks_ties_count_against_the_truth():
    truth = {"a": "T", "b": "T", "c": "T"}
    sc = {"a": {"T": 0.9, "x": 0.5, "y": 0.9}, "b": {"T": 0.2, "x": 0.1}, "c": {"T": None, "x": 0.3}}
    r = ig.ranks(sc, truth)
    assert r["a"] == 2 and r["b"] == 1 and np.isnan(r["c"])


def test_score_groups(tmp_path):
    (tmp_path / "truth.json").write_text(json.dumps({"a": "T", "b": "T", "c": "T"}))
    pd.DataFrame({"molecule_id": ["a", "b", "c"], "max_sim": [0.9, 0.3, 0.6], "scaffold_seen": [True, False, True],
                  "n_cands": [3, 2, 2]}).to_csv(tmp_path / "novelty.csv", index=False)
    for n, s in {"m1": {"a": {"T": 1, "x": 0}, "b": {"T": 0, "x": 1}, "c": {"T": 1, "x": 0}},
                 "m2": {"a": {"T": 0, "x": 1}, "b": {"T": 1, "x": 0}, "c": {"T": 1, "x": 0}}}.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(s))
    t = ig.score(tmp_path, {"m1": tmp_path / "m1.json", "m2": tmp_path / "m2.json"})
    assert t.loc["all", "molecules"] == 3 and t.loc["near (>=0.7)", "MRR m1"] == 1.0 and t.loc["near (>=0.7)", "MRR m2"] == 0.5
    assert t.loc["far (<0.5)", "MRR m1"] == 0.5 and t.loc["scaffold new", "MRR m2"] == 1.0
