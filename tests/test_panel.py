"""Held-out isomer panels (casmi26.panel) on the synthetic data."""

import numpy as np
import pandas as pd
import pytest


def test_panel_end_to_end(synthetic_data, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    from casmi26 import fragmodel, isorank, panel, paths
    from casmi26.data import TRAIN

    quiet = lambda m: None
    monkeypatch.setattr(fragmodel, "is_panel", lambda key: sum(map(ord, str(key))) % 3 == 0)
    train = synthetic_data / TRAIN
    X, y, w, g = fragmodel.build_dataset(train, n_spectra=300, part=None, log=quiet)
    model = fragmodel.train(X, y, w, g, rounds=5, log=quiet)
    model.meta["panel_holdout"] = True
    model.save(tmp_path / "fl.json")
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1",
                             "CC(=O)OCc1ccccc1", "CCc1ccc(C(=O)O)cc1", "COc1ccc(CC=O)cc1"]}).to_csv(
        tmp_path / "db.csv", index=False)  # fmt: skip
    groups = isorank.isomer_groups(train, [tmp_path / "db.csv"], 300, 10, 0, part=None, ppm=10,
                                   log=quiet)  # fmt: skip
    rows, names, _meta, s = panel.panel_rows(train, 50, 1, 0, log=quiet)
    held = {s.key14[s.row_struct[r]] for r in rows}
    assert held and not held & {s.key14[g_["struct"]] for g_ in groups}  # never trained on
    assert "enveda" in set(names)
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    table = panel.main(["--data", str(synthetic_data), "--database", str(tmp_path / "db.csv"),
                        "--fragmodel", str(tmp_path / "fl.json"), "--isorank",
                        str(_iso(tmp_path, groups, train, model)), "--cap", "10", "--min", "1",
                        "--workers", "1", "--hard", "0.5"])  # fmt: skip
    assert {"metfrag", "fx_pars", "fl_cos"} <= set(table["scorer"])
    assert any(sc.startswith("iso_score@") for sc in table["scorer"])
    assert ((table["mrr"] >= 0) & (table["mrr"] <= 1)).all()
    base = table[table["scorer"] == "metfrag"]
    assert np.allclose(base["d_vs_base"], 0.0)


def _iso(tmp_path, groups, train, model):
    from casmi26 import isorank
    from casmi26.data import TRAIN_META, load_meta, load_peaks
    from casmi26.spectra import clean

    rows = np.array([g["row"] for g in groups], np.int64)
    meta = load_meta(train, TRAIN_META)
    spectra = clean(load_peaks(train, rows), meta["precursor_mz"].to_numpy()[rows], tol_da=0.01,
                    noise=0.005, max_peaks=128, centroid="merge")  # fmt: skip
    for i, g in enumerate(groups):
        g["k"] = i
    feats = isorank.featurise(groups, spectra, model, workers=1, log=lambda m: None)
    iso, _ = isorank.train(feats, groups, rounds=5, log=lambda m: None)
    iso.meta["panel_holdout"] = True
    path = tmp_path / "iso.json"
    iso.save(path)
    return path
