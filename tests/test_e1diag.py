"""e1diag: the answer's window, popularity rank and training status, per molecule of a run."""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi26 import e1diag
from casmi26.metric import metric_key


def test_window_popularity_and_training_status(tmp_path):
    smi = ["CCCCO", "CCOCC", "CC(C)CO", "CCC(C)O", "c1ccccc1O"]          # four C4H10O isomers, one phenol
    ds = tmp_path / "master" / "datasets" / "o" / "pool"
    ds.mkdir(parents=True)
    pm = pd.DataFrame({"smiles": smi, "mass": [ExactMolWt(Chem.MolFromSmiles(s)) for s in smi],
                       "train_sid": [5, -1, -1, 7, 9]}).sort_values("mass").reset_index(drop=True)
    pm.to_parquet(ds / "pool_meta.parquet")
    pop = np.where(pm.smiles == "CCCCO", 3.0, 1.0)                     # the answer is the most popular isomer
    np.save(ds / "pool_lsid.npy", pop)
    np.save(ds / "pool_lpmid.npy", np.zeros(len(pm)))
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["OCCCC", "Oc1ccccc1"], "metric_key": [metric_key("CCCCO"), metric_key("c1ccccc1O")],
                  "role": ["gold", "silver"], "fold": [0, 0]}).to_csv(run / "truth.csv", index=False)
    pd.DataFrame({"list": ["stage_base_tail"] * 2, "molecule_id": ["m1", "m2"], "rank": [1, 3]}).to_csv(run / "scores.csv", index=False)
    d = e1diag.diagnose(tmp_path / "master", [run]).set_index("molecule_id")
    assert d.loc["m1", "window"] == 4 and d.loc["m1", "pop_rank"] == 1
    assert d.loc["m1", "answer_is_train"] and d.loc["m1", "train_in_window"] == 2 and d.loc["m1", "train_rank"] == 2
    assert d.loc["m2", "window"] == 1 and d.loc["m2", "train_rank"] == 1
    r = e1diag.report(d.reset_index())
    assert r.loc["gold", "e1_top1_and_pop_top1"] == 1.0 and r.loc["silver", "window_1"] == 1.0


def test_features_finds_the_feature_that_alone_ranks_the_answer_first(tmp_path):
    d = tmp_path / "dump"
    d.mkdir()
    smi = ["CCCCO", "CCOCC", "CC(C)CO"]
    for i in range(4):
        X = np.array([[9.0, 0.1 * i], [1.0, 0.5], [2.0, 0.2]], np.float32)       # f_leak: the answer (row 0) always largest
        np.savez_compressed(d / f"m{i}.npz", X=X, names=np.array(["f_leak", "f_noise"]), smiles=np.array(smi),
                            score=np.array([3.0, 1.0, 0.0], np.float32))
    pd.DataFrame({"molecule_id": [f"m{i}" for i in range(4)], "metric_key": [metric_key("CCCCO")] * 4}).to_csv(tmp_path / "truth.csv", index=False)
    t = e1diag.features([d], [tmp_path / "truth.csv"]).set_index("feature")
    assert t.attrs["molecules"] == 4 and t.attrs["ranker_top1"] == 1.0
    assert t.loc["f_leak", "top1_high"] == 1.0 and t.loc["f_noise", "top1_best"] < 1.0

