"""Class 3: the decoder (casmi26.fpgen), the forward model (casmi26.fwdmodel), and the ranker,
gate and policy (casmi26.c3), end to end on the synthetic data."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from casmi26.c3 import CAND_FEATURES, QUERY_FEATURES, _shift, replay
from casmi26.fpgen import FpGenerator, Vocab, canonical, decompose, parse_formula, query_formulas


def _tiny_corpus(path, smiles, copies=30):
    from casmi26.analog import fingerprint

    canon = [canonical(s) for s in smiles]
    smi = [c[0] for c in canon] * copies
    forms = [c[1] for c in canon] * copies
    fps = np.stack([fingerprint(s) for s in smi]).astype(np.uint8)
    vocab = Vocab.build(smi, min_count=1)
    np.savez(path, smiles=np.array(smi, dtype=object), formulas=np.array(forms, dtype=object),
             fps=fps, vocab=np.array(vocab.tokens, dtype=object),
             excluded=np.array([], dtype=object))  # fmt: skip
    return path


def _quiet(_m):
    pass


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    """A tiny decoder trained for a few seconds (None without torch)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return None
    from casmi26.fpgen import train

    tmp = tmp_path_factory.mktemp("fpgen")
    corpus = _tiny_corpus(tmp / "corpus.npz", ["CCO", "Oc1ccccc1", "CC(=O)O", "CCN",
                                               "CCOC(=O)c1ccccc1", "Cc1ccc(C(C)C)cc1O"])  # fmt: skip
    train(corpus, tmp / "fpgen.npz", steps=100, batch=16, lr=3e-3, hidden=32, layers=1, emb=16,
          device="cpu", val_every=100, log=_quiet)  # fmt: skip
    return tmp / "fpgen.npz"


def test_decoder_keeps_the_exact_formula(decoder):
    if decoder is None:
        pytest.skip("torch not installed (the decoder trains on Kaggle)")
    from casmi26.analog import fingerprint

    g = FpGenerator.load(decoder)
    assert g is not None and g.config["hidden"] == 32 and "val_loss" in g.config
    fp = np.unpackbits(fingerprint("CCO")).astype(float)
    out = g.generate(fp, "C2H6O", 8, 8, 20)
    assert out and {s for s, _ in out} <= {"CCO", "COC"}  # the only two C2H6O structures
    for smi in ("CC(=O)O", "CCN"):
        c = canonical(smi)
        got = g.generate(np.unpackbits(fingerprint(smi)).astype(float), c[1], 8, 8, 20)
        assert all(canonical(s)[1] == c[1] for s, _ in got)
        assert all(np.isfinite(ll) for _, ll in got)
    assert FpGenerator.load(decoder.with_name("missing.npz")) is None


def test_formulas_for_the_decoder():
    assert parse_formula("C6H12O6") == {"C": 6, "H": 12, "O": 6}
    glucose = 180.0634
    assert "C6H12O6" in decompose(glucose, ppm=5, top=5)
    table = pd.DataFrame({"smiles": ["OCC1OC(O)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(O)C=O", "CCCCCCCCCC"],
                          "tier": [0, 0, 1]})  # fmt: skip
    got = query_formulas(table, np.array([2.0, 1.0, 5.0]), glucose, top=2)
    assert got[0] == "C6H12O6" and len(got) <= 2


def test_forward_model_scores(synthetic_data, tmp_path):
    pytest.importorskip("lightgbm")
    from casmi26.fragtree import fragments
    from casmi26.fwdmodel import (
        FW_NAMES,
        FwdModel,
        build_dataset,
        observed_intensity,
        scores,
        train,
    )

    fr = fragments("CCOC(=O)c1ccccc1")
    benzoyl = 105.0335  # C7H5O+
    y = observed_intensity(fr, np.array([benzoyl, 77.0386]), np.array([100.0, 25.0]), 1, "[M+H]+")
    assert (
        y.max() == pytest.approx(1.0)
        and (y > 0).sum() >= 1
        and set(np.unique(y)) <= {0.0, 0.5, 1.0}
    )

    X, target, groups = build_dataset(synthetic_data / "train.parquet", n_spectra=500, part=None,
                                      log=_quiet)  # fmt: skip
    assert len(X) == len(target) == len(groups) and ((target > 0) & (target <= 1)).all()
    model = train(X, target, groups, rounds=10, log=_quiet)
    model.save(tmp_path / "fwd.json")
    again = FwdModel.load(tmp_path / "fwd.json")
    assert np.allclose(again.intensity(X[:5]), model.intensity(X[:5]))
    peaks = [(np.array([benzoyl, 77.0386, 123.0441]), np.array([100.0, 30.0, 10.0]))]
    sc = scores(again, None, ["CCOC(=O)c1ccccc1", "CCCCCCCCC", None], peaks, [1], ["[M+H]+"],
                [151.0754], [30.0])  # fmt: skip
    assert set(sc) == set(FW_NAMES)
    assert 0 < sc["fw_cos"][0] <= 1 and sc["fw_cos"][0] > sc["fw_cos"][1] and sc["fw_cos"][2] == 0


def test_prior_shift_and_policy_replay():
    assert _shift(0.0, 0.5, 0.5) == pytest.approx(0.5)
    assert _shift(0.0, 0.5, 0.2) == pytest.approx(0.2)
    frame = pd.DataFrame({"rank": [1.0, np.nan, 3.0, np.nan], "dn_rank_c3": [np.nan, 1.0, np.nan, 2.0],
                          "dn_n_c3": [5, 5, np.nan, 5]})  # fmt: skip
    closed = replay(frame, np.zeros(4), 0.5, [2])
    assert np.allclose(closed, [1.0, 0.0, 1 / 3, 0.0])
    opened = replay(frame, np.ones(4), 0.5, [2])  # the first pick takes slot 2
    assert np.allclose(opened, [1.0, 0.5, 1 / 3, 0.0])  # row 3: nothing generated, stays closed
    two = replay(frame, np.ones(4), 0.5, [1, 3])
    assert np.allclose(two, [0.5, 1.0, 1 / 3, 1 / 3])


def test_class3_end_to_end(synthetic_data, tmp_path, monkeypatch, decoder):
    """validate --denovo --fpgen --fwdmodel --save-c3 (C1, C2, C3, C3h) -> casmi26-c3 fit ->
    a submission that inserts the c3 order's picks where the gate opens."""
    pytest.importorskip("lightgbm")
    from casmi26 import paths
    from casmi26.c3 import main as c3_main
    from casmi26.fpmodel import random_model
    from casmi26.fuse import insert
    from casmi26.fwdmodel import build_dataset, train
    from casmi26.library import main as library_main
    from casmi26.submission import validate as validate_submission
    from casmi26.synthetic import truth
    from casmi26.validate import main as validate_main

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    db = ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1", "Cc1ccc(C(C)C)cc1O",
          "CCOC(=O)c1ccccc1O", "Oc1ccc(C=O)cc1O", "COc1cc(C=O)ccc1O"]  # fmt: skip
    pd.DataFrame({"smiles": db}).to_csv(tmp_path / "coconut.csv", index=False)
    random_model().save(tmp_path / "m.npz")
    X, y, g = build_dataset(synthetic_data / "train.parquet", n_spectra=500, part=None, log=_quiet)
    train(X, y, g, rounds=10, log=_quiet).save(tmp_path / "fwd.json")
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "coconut.csv"),
              "--fp-model", str(tmp_path / "m.npz")]  # fmt: skip
    c3_models = ["--fwdmodel", str(tmp_path / "fwd.json")]  # without torch: analog edits only
    c3_models += ["--fpgen", str(decoder)] if decoder is not None else []

    record = validate_main([*common, "--out-dir", str(tmp_path), "--method", "hybrid", "--denovo",
                            "--classes", "C1,C2,C3,C3h", *c3_models, "--save-c3",
                            str(tmp_path / "c3.pkl"), "--tag", "c3", "--workers", "1"])  # fmt: skip
    results = pd.read_csv(record["csv"])
    assert set(results["class"]) == {"C1", "C2", "C3", "C3h"}
    need = {"dn_rank_c3", "dn_n_c3", "dn_c3_reach", "dn_c3_formula_tried",
            *(f"dn_q_{k}" for k in QUERY_FEATURES)}  # fmt: skip
    assert need <= set(results)
    c3 = results[results["class"].isin(["C3", "C3h"])]
    assert (c3["rr"] == 0).all() and c3["dn_c3_reach"].any()
    assert not c3["answer_in_database"].astype(bool).any()
    with open(tmp_path / "c3.pkl", "rb") as fh:
        groups = pickle.load(fh)
    assert groups and {"X", "y", "smiles", "edit", "molecule", "cls"} <= set(groups[0])
    assert all(gr["X"].shape[1] == len(CAND_FEATURES) for gr in groups)
    assert {gr["cls"] for gr in groups} <= {"C1", "C2", "C3", "C3h"}

    report = c3_main(["fit", "--run", record["csv"], "--features", str(tmp_path / "c3.pkl"),
                      "--out-dir", str(tmp_path)])  # fmt: skip
    assert report["honest"] == "C3h" and (tmp_path / "c3gate.json").exists()
    assert report["discount"] == 3 and "undiscounted" in report["best"]
    assert report["cost_scale"] == 2 and json.loads((tmp_path / "c3gate.json").read_text())
    assert report["policies"] and "p3" in report["best"]
    trusting = c3_main(["fit", "--run", record["csv"], "--features", str(tmp_path / "c3.pkl"),
                        "--c3-discount", "1", "--cost-scale", "1", "--no-write"])  # fmt: skip
    assert all(p["change"] == pytest.approx(p["undiscounted"]) for p in trusting["policies"])

    # submission: gate always open (P3 >= 0), the c3 order's best at slot 2
    base = pd.read_csv(library_main([*common, "--out", str(tmp_path / "base.csv")]))
    sets = ["--set", "denovo_p3=0", "--set", "denovo_slots=2", "--set", "denovo_order=c3"]
    gate = ["--c3gate", str(tmp_path / "c3gate.json")]
    if (tmp_path / "c3rank.json").exists():
        gate += ["--c3rank", str(tmp_path / "c3rank.json")]
    sub = pd.read_csv(library_main([*common, "--out", str(tmp_path / "c3.csv"), "--denovo",
                                    *c3_models, *gate, *sets]))  # fmt: skip
    validate_submission(sub, list(truth()))
    assert (sub["smiles"] != base["smiles"]).any()
    # the picks route (for fusion) rebuilds the same list
    plain = library_main([*common, "--out", str(tmp_path / "plain.csv"), "--denovo", *c3_models,
                          *gate, *sets, "--picks", str(tmp_path / "picks.csv")])  # fmt: skip
    pd.testing.assert_frame_equal(pd.read_csv(plain), base)
    rebuilt, changed = insert(base, pd.read_csv(tmp_path / "picks.csv"))
    assert changed > 0
    pd.testing.assert_frame_equal(rebuilt, sub)
    # a gate that never opens leaves our list alone
    shut = library_main([*common, "--out", str(tmp_path / "shut.csv"), "--denovo", *c3_models,
                         *gate, "--set", "denovo_p3=1.01", "--set", "denovo_order=c3"])  # fmt: skip
    pd.testing.assert_frame_equal(pd.read_csv(shut), base)


def test_class3_failure_keeps_the_list(synthetic_data, tmp_path, monkeypatch):
    """A class-3 error costs that molecule its picks, never its class-1/2 list."""
    from casmi26 import paths
    from casmi26.analog import HybridSearch
    from casmi26.fpmodel import random_model
    from casmi26.library import main as library_main

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "Cc1ccc(C(C)C)cc1O"]}).to_csv(
        tmp_path / "coconut.csv", index=False
    )
    random_model().save(tmp_path / "m.npz")
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "coconut.csv"),
              "--fp-model", str(tmp_path / "m.npz"), "--workers", "1"]  # fmt: skip
    base = pd.read_csv(library_main([*common, "--out", str(tmp_path / "base.csv")]))

    def boom(*_a, **_k):
        raise RuntimeError("class-3 failure")

    monkeypatch.setattr(HybridSearch, "denovo_pass", boom)
    out = library_main([*common, "--out", str(tmp_path / "dn.csv"), "--denovo"])
    pd.testing.assert_frame_equal(pd.read_csv(out), base)
    with pytest.raises(RuntimeError):
        library_main([*common, "--out", str(tmp_path / "strict.csv"), "--denovo", "--strict"])
