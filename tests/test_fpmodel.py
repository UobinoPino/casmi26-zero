"""Spectrum -> fingerprint model: preprocessing, numpy inference, the hybrid channel, training."""

import numpy as np
import pandas as pd
import pytest

from casmi26.analog import AnalogParams, HybridSearch, fp_term, score
from casmi26.data import TEST, TRAIN, load_queries
from casmi26.fpmodel import FingerprintModel, merge, prep, random_model
from casmi26.library import main as library_main
from casmi26.library import make_queries
from casmi26.spectra import Spectra
from casmi26.submission import validate as validate_submission
from casmi26.synthetic import truth
from casmi26.validate import main as validate_main


def test_prep_filters_ranks_and_normalises():
    raw = Spectra.from_lists(
        [[50.0, 120.0, 99.0, 250.0, 180.0, 60.0], [10.0], []],
        [[0.5, 4.0, 1.0, 9.0, 0.0001, 2.0], [3.0], []],
    )
    out = prep(raw, np.array([200.0, 100.0, 300.0]), max_peaks=3)
    mz, it = out.peaks(0)
    assert mz.tolist() == [60.0, 99.0, 120.0]  # 250 is above the precursor; strongest three kept
    np.testing.assert_allclose(it, np.sqrt([2.0, 1.0, 4.0]) / 2.0, rtol=1e-6)
    assert out.lengths().tolist() == [3, 1, 0]


def test_merge_collapses_near_duplicates():
    mz, it = merge([[100.0, 150.0], [100.003, 200.0]], [[0.5, 1.0], [0.9, 0.2]])
    assert mz.tolist() == pytest.approx([100.003, 150.0, 200.0])
    assert it.tolist() == pytest.approx([0.9, 1.0, 0.2])


def test_forward_ignores_padding_and_batching(tmp_path):
    model = random_model()
    model.save(tmp_path / "m.npz")
    model = FingerprintModel.load(tmp_path / "m.npz")
    rng = np.random.default_rng(0)
    views = [
        (np.sort(rng.uniform(50, 300, n)).astype(np.float32), rng.random(n).astype(np.float32),
         320.0, i % 3, 0, 1.0 if i % 2 else -1.0)
        for i, n in enumerate([3, 11, 7])
    ]  # fmt: skip
    together = model.logits(views)
    alone = np.vstack([model.logits([v]) for v in views])
    assert together.shape == (3, 64)
    np.testing.assert_allclose(together, alone, atol=1e-4)
    assert model.adduct_index("[M+H]+") == 0 and model.adduct_index("[M+X]+") == 2


def _queries(data):
    meta, spectra, raw = load_queries(data / TEST)
    return make_queries(meta, spectra, raw=raw)


def test_hybrid_uses_the_model(synthetic_data):
    model = random_model()
    params = AnalogParams(n_analogs=20, fp_weight=0.5)
    search = HybridSearch(synthetic_data / TRAIN, analog=params, fp_model=model)
    queries = _queries(synthetic_data)
    search.prepare([q.mass for q in queries])
    search.precompute_fp(queries)
    assert set(search.fp_logits) == {q.molecule_id for q in queries}
    ev = search.evidence(queries[0])
    assert ev.fp is not None and len(ev.fp) == len(ev.table) and np.isfinite(ev.fp).all()
    with_fp = score(ev, params)
    without = score(ev, AnalogParams(n_analogs=20, fp_weight=0.0))
    np.testing.assert_allclose(with_fp - without, 0.5 * fp_term(ev.fp, "z"))
    assert abs(fp_term(ev.fp, "z").mean()) < 1e-6
    assert fp_term(ev.fp, "scaled").max() == 0.0


def test_submission_and_sweep_with_model(synthetic_data, tmp_path):
    path = tmp_path / "fp_model.npz"
    random_model().save(path)
    out = library_main(
        ["--data", str(synthetic_data), "--out", str(tmp_path / "sub.csv"), "--fp-model", str(path)]
    )
    validate_submission(pd.read_csv(out), list(truth()))
    args = ["--data", str(synthetic_data), "--out-dir", str(tmp_path), "--method", "hybrid"]
    record = validate_main([*args, "--fp-model", str(path), "--sweep", "--tag", "fp"])
    sweep = record["sweep"]
    assert "fp_weight" in sweep["tuned"]["params"] and "at_grid_edge" in sweep
    assert sweep["tuned"]["objective"] >= sweep["default"]["objective"]
    assert record["summary"]["C3"]["mrr"] == 0.0


def test_dataset_holds_out_validation_structures(synthetic_data, tmp_path):
    from casmi26.fptrain import build_dataset
    from casmi26.library import LibrarySearch

    path = build_dataset(synthetic_data / TRAIN, tmp_path / "ds.npz", per_struct=3, workers=1)
    z = np.load(path)
    n = len(z["off"]) - 1
    assert n == len(z["prec"]) == len(z["pool_idx"]) == len(z["is_val"]) > 10
    assert (np.diff(z["pool_mass"]) >= 0).all() and (z["pool_idx"] < len(z["pool_mass"])).all()
    assert np.diff(z["off"]).max() <= 128
    s = LibrarySearch(synthetic_data / TRAIN).structures
    meta = pd.read_parquet(synthetic_data / TRAIN, columns=["ingest_lib", "inchikey14"])
    held = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "inchikey14"])
    from casmi26.analog import fingerprint

    held_fps = {fingerprint(s.smiles[i]).tobytes() for i in range(len(s)) if s.key14[i] in held}
    pool = {row.tobytes() for row in z["pool_fp"]}
    assert held and not (held_fps & pool)  # no held-out structure in training or among decoys


def test_training_matches_numpy_inference(synthetic_data, tmp_path):
    torch = pytest.importorskip("torch")
    from casmi26.fptrain import main as train_main
    from casmi26.fptrain import make_model

    out = tmp_path / "fp.npz"
    report = train_main(
        ["--data", str(synthetic_data), "--work", str(tmp_path), "--out", str(out),
         "--steps", "30", "--batch", "8", "--d", "32", "--layers", "1", "--heads", "4",
         "--hidden", "32", "--negatives", "3", "--val-every", "10", "--workers", "1"]
    )  # fmt: skip
    assert out.exists() and report["best"]["mrr"] > 0
    model = FingerprintModel.load(out)
    queries = _queries(synthetic_data)
    logits = model.predict_queries(queries)
    assert len(logits) == len(queries)

    assert model.use_ce and model.dm_bins  # v2 by default
    n_aux = model.w["aux.weight"].shape[0] if "aux.weight" in model.w else 0
    net = make_model(model.nbits, len(model.adducts), 32, 1, 4, 32, 0.0, model.use_ce,
                     model.dm_bins, n_aux).eval()  # fmt: skip
    net.load_state_dict({k: torch.from_numpy(v) for k, v in model.w.items()})
    q = queries[0]
    singles, _ = model.molecule_views(q.raw, q.precursor, q.adduct, q.polarity, "timsTOF", q.ce)
    mz, it, *rest = singles[0]
    assert np.isfinite(rest[4])  # the collision energy reached the view
    args = [
        torch.tensor(mz)[None],
        torch.tensor(it)[None],
        torch.zeros(1, len(mz), dtype=torch.bool),
    ]
    args += [torch.tensor([rest[0]], dtype=torch.float32), torch.tensor([rest[1]]),
             torch.tensor([rest[2]]), torch.tensor([rest[3]], dtype=torch.float32),
             torch.tensor([rest[4]], dtype=torch.float32)]  # fmt: skip
    with torch.no_grad():
        expected = net(*args).numpy()[0]
    np.testing.assert_allclose(model.logits([singles[0]])[0], expected, atol=1e-4)


def test_ensemble_averages_models_fed_their_own_views(synthetic_data, tmp_path):
    from casmi26.fpmodel import FingerprintEnsemble, load_models

    mixed = random_model(seed=1)
    single = random_model(seed=2)
    single.config["merge_p"] = 0.0
    mixed.save(tmp_path / "fp_model.npz")
    single.save(tmp_path / "fp_model_single.npz")
    ensemble = load_models([tmp_path / "fp_model.npz", tmp_path / "fp_model_single.npz"])
    assert isinstance(ensemble, FingerprintEnsemble) and ensemble.models[1].merge_p == 0.0
    queries = _queries(synthetic_data)
    a = ensemble.models[0].predict_queries(queries)
    b = ensemble.models[1].predict_queries(queries)
    both = ensemble.predict_queries(queries)
    q = next(q for q in queries if len(q.polarity) >= 2)  # has a merged view
    np.testing.assert_allclose(both[q.molecule_id], (a[q.molecule_id] + b[q.molecule_id]) / 2)
    loaded = ensemble.models[1]  # weights as saved (float16)
    singles, _ = loaded.molecule_views(q.raw, q.precursor, q.adduct, q.polarity, "timsTOF")
    np.testing.assert_allclose(b[q.molecule_id], loaded.logits(singles).mean(0), atol=1e-5)

    out = library_main(
        ["--data", str(synthetic_data), "--out", str(tmp_path / "sub.csv"),
         "--fp-model", str(tmp_path / "fp_model.npz"),
         "--fp-model", str(tmp_path / "fp_model_single.npz")]
    )  # fmt: skip
    validate_submission(pd.read_csv(out), list(truth()))


def test_v2_inputs_change_the_prediction(synthetic_data):
    model = random_model(ce=True, dm_bins=5001)
    model.w["dm.weight"][:] = np.random.default_rng(0).normal(0, 1, model.w["dm.weight"].shape)
    q = _queries(synthetic_data)[0]
    assert q.ce is not None and np.isfinite(q.ce).all()
    singles, _ = model.molecule_views(q.raw, q.precursor, q.adduct, q.polarity, "timsTOF", q.ce)
    view = singles[0]
    other_energy = (*view[:6], view[6] + 30.0)
    assert not np.allclose(model.logits([view]), model.logits([other_energy]))
    without_bias = random_model(ce=True, dm_bins=5001)
    without_bias.w = {**model.w, "dm.weight": np.zeros_like(model.w["dm.weight"])}
    assert not np.allclose(model.logits([view]), without_bias.logits([view]))
    old = random_model()  # a v1 model ignores the energy
    assert np.allclose(old.logits([view]), old.logits([other_energy]))


def test_dataset_holds_out_listed_keys(synthetic_data, tmp_path):
    import json

    from casmi26.analog import fingerprint
    from casmi26.fptrain import build_dataset
    from casmi26.library import LibrarySearch

    meta = pd.read_parquet(synthetic_data / TRAIN, columns=["ingest_lib", "inchikey14"])
    listed = set(
        sorted(set(meta.loc[meta["ingest_lib"] != "enveda-np-examples", "inchikey14"]))[:2]
    )
    path = build_dataset(synthetic_data / TRAIN, tmp_path / "ds.npz", per_struct=3, workers=1,
                         holdout_keys=listed)  # fmt: skip
    z = np.load(path)
    assert json.loads(str(z["config"]))["holdout_keys"] == 2
    s = LibrarySearch(synthetic_data / TRAIN).structures
    held = {fingerprint(s.smiles[i]).tobytes() for i in range(len(s)) if s.key14[i] in listed}
    assert held and not held & {row.tobytes() for row in z["pool_fp"]}


def test_ranker_order_keeps_fp_m0_merged_and_fp_m1_single():
    from pathlib import Path

    from casmi26.fpmodel import ranker_order

    root = Path("/kaggle/input/notebooks/robertomanea")
    v1 = root / "casmi26-train-fp/fp_model.npz"
    single = root / "casmi26-train-fp-single/fp_model_single.npz"
    f0, f1 = (root / f"casmi26-train-fp-fold{k}/fp_model_fold{k}.npz" for k in (0, 1))
    assert ranker_order([single, f1, v1, f0]) == [v1, single, f0, f1]  # sorted: v1, f0, f1, single
    assert ranker_order([f0, single]) == [f0, single]
    assert ranker_order([single, f1, f0]) == [f0, single, f1]
    assert ranker_order([v1]) == [v1] and ranker_order([]) == []
