"""Connectivity evidence: the bond-cleavage model and the fragment features for isomers."""

import numpy as np
import pandas as pd
import pytest

from casmi26.cleavage import FEATURES, SIDE_FEATURES, CleavageModel, cut_sides, label_sides, scores
from casmi26.fragments import explained_weighted, fragment_masses


def test_cut_sides_cover_the_molecule():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    smiles = "COc1cc(C=O)ccc1O"
    masses, X = cut_sides(smiles)
    assert X.shape == (len(masses), len(SIDE_FEATURES)) and len(masses) > 10
    total = ExactMolWt(Chem.MolFromSmiles(smiles))
    acyclic = X[:, SIDE_FEATURES.index("is_ring")] == 0
    pairs = masses[acyclic].reshape(-1, 2)  # both sides of each acyclic cut, in order
    np.testing.assert_allclose(pairs.sum(axis=1), total, atol=1e-3)
    ring = ~acyclic
    assert ring.any() and (X[ring, SIDE_FEATURES.index("ring_size")] == 6).all()
    assert cut_sides("not a smiles")[0].shape == (0,)


def test_labels_and_weighted_explanation():
    masses = np.array([100.0, 200.0])
    mz = np.array([101.00728, 150.0])  # 100 + proton
    assert label_sides(masses, mz, 1, 0.01).tolist() == [1, 0]
    frag = fragment_masses("COc1cc(C=O)ccc1O")
    peaks = np.sort(frag[frag > 50][:3] + 1.00728)
    assert explained_weighted(frag, peaks, np.ones(3), 1) == pytest.approx(1.0)
    assert explained_weighted(frag, peaks + 5.0, np.ones(3), 1, shifts=(0,)) == 0.0


def test_train_score_and_connectivity_ranker(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from casmi26 import cleavage, lab, paths
    from casmi26 import ranker as ranker_module
    from casmi26.fpmodel import random_model
    from casmi26.library import main as library_main
    from casmi26.ranker import Ranker
    from casmi26.submission import validate as validate_submission
    from casmi26.synthetic import truth
    from casmi26.validate import main as validate_main

    X, y, g = cleavage.build_dataset(synthetic_data / "train.parquet", n_spectra=200,
                                     log=lambda m: None)  # fmt: skip
    assert X.shape[1] == len(FEATURES) and 0 < y.mean() < 1 and len(set(g)) > 5
    model = cleavage.train(X, y, g, rounds=10, log=lambda m: None)
    path = tmp_path / "cleavage.json"
    model.save(path)
    loaded = CleavageModel.load(path)
    p = loaded.proba(X[:50])
    assert ((p > 0) & (p < 1)).all()
    out = scores(loaded, ["COc1cc(C=O)ccc1O", "COc1ccc(O)c(C=O)c1", "xx"],
                 [(np.array([80.0, 123.04, 137.02]), np.array([1.0, 2.0, 3.0]))], [1],
                 ["[M+H]+"], mass=152.047)  # fmt: skip
    assert np.isfinite(out["cx_ll"][:2]).all() and np.isnan(out["cx_ll"][2])
    assert ((0 <= out["cx_recall"][:2]) & (out["cx_recall"][:2] <= 1)).all()

    # features, lab comparison with / without connectivity, and a ranker that needs the model
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(cleavage, "MODEL_FILE", path)
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    random_model().save(tmp_path / "m.npz")
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1",
                             "CC(=O)OCc1ccccc1"]}).to_csv(tmp_path / "db.csv", index=False)  # fmt: skip
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "db.csv"),
              "--fp-model", str(tmp_path / "m.npz")]  # fmt: skip
    validate_main([*common, "--out-dir", str(tmp_path), "--method", "hybrid", "--classes",
                   "C1,C2,C2h", "--hard-tanimoto", "0.3", "--cleavage", str(path),
                   "--save-features", str(tmp_path / "f.pkl")])  # fmt: skip
    groups, names, _ = lab.load_features(tmp_path / "f.pkl")
    assert {"cx_ll", "cx_recall", "cx_expl", "frag_mw", "frag_h0", "cx_ll_z"} <= set(names)
    col = names.index("cx_ll")
    assert any(np.isfinite(g["X"][:, col]).any() for g in groups)
    report = lab.main(["--features", str(tmp_path / "f.pkl"), "--scope", "database", "--sets",
                       "evidence,evidence_nocx", "--folds", "2", "--write", "--out",
                       str(tmp_path / "ranker_c2.json")])  # fmt: skip
    assert {r["spec"]["set"] for r in report["search"]} == {"evidence", "evidence_nocx"}
    out = tmp_path / "ranker_c2.json"
    lab.main(["--features", str(tmp_path / "f.pkl"), "--scope", "database", "--sets", "evidence",
              "--folds", "2", "--write", "--out", str(out)])  # fmt: skip
    ranker = Ranker.load(out)
    assert ranker.scope == "database" and any(f.startswith("cx_") for f in ranker.names)
    sub = library_main([*common, "--out", str(tmp_path / "s.csv"), "--ranker", str(out)])
    validate_submission(pd.read_csv(sub), list(truth()))
    monkeypatch.setattr(cleavage, "MODEL_FILE", tmp_path / "missing.json")
    with pytest.raises(RuntimeError, match="missing"):  # no silent fallback without the model
        library_main([*common, "--out", str(tmp_path / "t.csv"), "--ranker", str(out)])
