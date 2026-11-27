"""Learned fragmentation (casmi26.fragmodel) and the isomer re-ranker (casmi26.isorank), end to end
on the synthetic data: train both, validate with them, lab, a ranker that needs them, a submission."""

import numpy as np
import pandas as pd
import pytest

from casmi26.fragtree import FL_NAMES, FX_NAMES, fragments, query_scores


def test_observed_labels_and_matrix():
    from casmi26.chem import PROTON
    from casmi26.fragmodel import MODEL_FEATURES, model_matrix, observed

    fr = fragments("CCOC(=O)c1ccccc1")
    benzoyl = 105.0340  # C7H5O+
    y = observed(fr, np.array([benzoyl, 500.0]), +1, "[M+H]+")
    assert y.sum() >= 1 and len(y) == len(fr)
    assert not observed(fr, np.array([500.0 + PROTON]), +1).any()
    X = model_matrix(fr, 1, "[M+H]+", 20.0)
    assert X.shape == (len(fr), len(MODEL_FEATURES)) and np.isfinite(X[:, :-1]).all()


def test_train_fragmodel_isorank_and_use_them(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from casmi26 import fragmodel, isorank, lab, paths
    from casmi26 import ranker as ranker_module
    from casmi26.data import TRAIN, load_peaks
    from casmi26.fpmodel import random_model
    from casmi26.library import main as library_main
    from casmi26.ranker import Ranker
    from casmi26.spectra import clean
    from casmi26.submission import validate as validate_submission
    from casmi26.synthetic import truth
    from casmi26.validate import main as validate_main

    quiet = lambda m: None
    train = synthetic_data / TRAIN
    X, y, w, g = fragmodel.build_dataset(train, n_spectra=300, part=None, log=quiet)
    assert X.shape[1] == len(fragmodel.MODEL_FEATURES) and 0 < y.mean() < 1 and (w > 0).all()
    model = fragmodel.train(X, y, w, g, rounds=10, log=quiet)
    fl_path = tmp_path / "fragmodel.json"
    model.save(fl_path)
    model = fragmodel.FragModel.load(fl_path)
    p = model.fragment_proba(fragments("CCOC(=O)c1ccccc1"), 1, "[M+H]+")
    assert ((p > 0) & (p < 1)).all()
    sc = query_scores(["CCOC(=O)c1ccccc1", "COC(=O)Cc1ccccc1"], [(np.array([105.034, 91.054]),
                      np.array([1.0, 0.5]))], [1], ["[M+H]+"], [151.075], model=model)  # fmt: skip
    assert set(sc) == set(FX_NAMES) | set(FL_NAMES) and np.isfinite(sc["fl_cos"]).all()

    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1",
                             "CC(=O)OCc1ccccc1", "CCc1ccc(C(=O)O)cc1", "COc1ccc(CC=O)cc1"]}).to_csv(
        tmp_path / "db.csv", index=False)  # fmt: skip
    groups = isorank.isomer_groups(train, [tmp_path / "db.csv"], 300, 10, 0, part=1, ppm=10,
                                   log=quiet)  # fmt: skip
    assert groups and all(g["label"].sum() == 1 for g in groups)
    rows = np.array([g["row"] for g in groups], np.int64)
    from casmi26.data import TRAIN_META, load_meta

    meta = load_meta(train, TRAIN_META)
    spectra = clean(load_peaks(train, rows), meta["precursor_mz"].to_numpy()[rows], tol_da=0.01,
                    noise=0.005, max_peaks=128, centroid="merge")  # fmt: skip
    for i, grp in enumerate(groups):
        grp["k"] = i
    feats = isorank.featurise(groups, spectra, model, workers=1, log=quiet)
    assert feats[0][0].shape == (len(groups[0]["smiles"]), len(isorank.ISO_FEATURES))
    iso, report = isorank.train(feats, groups, rounds=10, log=quiet)
    assert 0 <= report["model"] <= 1
    iso_path = tmp_path / "isorank.json"
    iso.save(iso_path)
    iso = isorank.IsoRanker.load(iso_path)
    assert "iso_score" in iso.scores(sc, ["CCOC(=O)c1ccccc1", "COC(=O)Cc1ccccc1"])

    # validation features with both, the lab, and a ranker that needs both models
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(fragmodel, "MODEL_FILE", fl_path)
    monkeypatch.setattr(isorank, "MODEL_FILE", iso_path)
    monkeypatch.setattr(ranker_module, "RANKER_FILE", tmp_path / "ranker.json")
    random_model().save(tmp_path / "m.npz")
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "db.csv"),
              "--fp-model", str(tmp_path / "m.npz")]  # fmt: skip
    validate_main([*common, "--out-dir", str(tmp_path), "--method", "hybrid", "--classes",
                   "C1,C2,C2h", "--hard-tanimoto", "0.3", "--fragmodel", str(fl_path),
                   "--isorank", str(iso_path), "--save-features", str(tmp_path / "f.pkl")])  # fmt: skip
    fgroups, names, _ = lab.load_features(tmp_path / "f.pkl")
    assert {"fx_disc", "fl_expl", "iso_score", "iso_score_z"} <= set(names)
    col = names.index("iso_score")
    assert any(np.isfinite(g["X"][:, col]).any() for g in fgroups)
    out = tmp_path / "ranker_iso.json"
    lab.main(["--features", str(tmp_path / "f.pkl"), "--scope", "database", "--sets", "evidence",
              "--folds", "2", "--splits", "1", "--bag", "1", "--write", "--out", str(out)])  # fmt: skip
    ranker = Ranker.load(out)
    assert any(f.startswith("iso_") for f in ranker.names)
    sub = library_main([*common, "--out", str(tmp_path / "s.csv"), "--ranker", str(out)])
    validate_submission(pd.read_csv(sub), list(truth()))
    monkeypatch.setattr(isorank, "MODEL_FILE", tmp_path / "missing.json")
    with pytest.raises(RuntimeError, match="missing"):  # no silent fallback without the model
        library_main([*common, "--out", str(tmp_path / "t.csv"), "--ranker", str(out)])
