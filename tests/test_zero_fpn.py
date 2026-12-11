"""FPNet and the public second engine on split Z (casmi26.zero.fpn, casmi26.zero.engine2).

What must hold: FPNet's fold copy never trains on a molecule the fold copy of our encoder may not train on, and checks
its checkpoints on the panel's gold and silver only; a candidate's score is f . z; the group fpn is read by every
ranker and e2 by the ranker of K alone; the second engine's 31 columns are the notebook's, a candidate is no analog of
itself and the molecule's own spectra are a neighbour in world A only; the column e2 of a fold comes from trees that
never saw that fold's answers; and the rankers print what the list scores without each group and without both.
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")

from test_zero_rank import chain  # noqa: F401  (the fixture: Phase 1 on the synthetic world)

from casmi26 import fpnet2
from casmi26.zero import bench, engine2, fpn, rank, table
from casmi26.zero import fp as zfp


def test_the_split_in_fpnets_form_holds_out_what_the_fold_copy_may_not_read(tmp_path):
    folds = tmp_path / "folds"
    folds.mkdir()
    m = pd.DataFrame({
        "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "FFFFFFFFFFFFFF", "GGGGGGGGGGGGGG"],
        "metric_key": ["k1", "k2", "k3", "k4", "k5", None, "k3"],
        "mol": ["m1", "m2", "m3", "m4", "m5", "m6", "m7"],
        "role": ["train", "gold", "silver", "bronze", "margin", "train", "train"],
        "fold": [-2, 0, 3, 1, -2, -2, -2],
        "trainable": [True, False, False, False, False, True, True]})
    m.to_parquet(folds / "molecules.parquet", index=False)
    pd.DataFrame({"mol": ["m2", "m3", "m4", "m8"], "role": ["gold", "silver", "bronze", "gold"], "fold": [0, 3, 1, -1]}).to_csv(
        folds / "panel.csv", index=False)
    info = fpn.splits(folds, tmp_path / "spl")
    a = pd.read_parquet(tmp_path / "spl" / "splitk_assignment.parquet")
    ev = pd.read_csv(tmp_path / "spl" / "splitk_eval.csv")
    assert dict(zip(a["inchikey14"], a["fold"])) == {"AAAAAAAAAAAAAA": 0, "BBBBBBBBBBBBBB": -1, "CCCCCCCCCCCCCC": -1, "DDDDDDDDDDDDDD": -1,
                                                     "EEEEEEEEEEEEEE": -1, "FFFFFFFFFFFFFF": 0, "GGGGGGGGGGGGGG": 0}
    assert a.loc[a["inchikey14"] == "FFFFFFFFFFFFFF", "metric_key"].item() == "FFFFFFFFFFFFFF"          # no metric key: its own
    assert set(ev["role"]) == {"gold", "silver"} and (ev["fold"] == 0).all() and set(ev["inchikey14"]) == {"BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"}
    held, _ = fpnet2.splitk_held(tmp_path / "spl", tmp_path / "spl" / "splitk_assignment.parquet", -1, 0)
    # every structure that is not `train`, and the one that shares a metric key with one of them (G with C)
    assert held == {"BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "GGGGGGGGGGGGGG"}
    assert info["trainable"] == 3 and info["trainable_held_for_a_shared_key"] == 1 and info["validation"] == {"gold": 1, "silver": 1}


def test_a_candidates_score_is_f_dot_z():
    rng = np.random.default_rng(0)
    f = rng.random((4, 20)) < 0.4
    fps = np.packbits(f, axis=1)
    z = rng.normal(size=20).astype(np.float32)
    cand = pd.DataFrame({"mol": ["a", "a", "a", "b", "a"], "smiles": ["s0", "s1", "sX", "s2", "s0"]})
    got = fpn.score_rows(cand, {"a": z}, fps, {"s0": 0, "s1": 1, "s2": 2})
    assert len(got) == 4                                                                             # one row per (mol, smiles)
    by = dict(zip(got["smiles"], got["fpn"]))
    assert by["s0"] == pytest.approx(float(f[0] @ z), abs=1e-5) and by["s1"] == pytest.approx(float(f[1] @ z), abs=1e-5)
    assert np.isnan(by["sX"]) and np.isnan(by["s2"])                                                  # no fingerprint; no logits for b
    assert dict(zip(got["smiles"], got["fpn_bits"]))["s1"] == int(f[1].sum())
    t = pd.DataFrame({"gid": [0, 0, 0, 1, 1], "fpn": [1.0, 3.0, np.nan, 2.0, 2.0]})
    c = fpn.columns(t["gid"].to_numpy(), t["fpn"].to_numpy())
    assert np.allclose(c["fpn_gap"][:2], [-2, 0]) and np.allclose(np.exp(c["fpn_lr"][:2]), [2, 1]) and np.isnan(c["fpn_lr"][2])


def test_the_31_columns_are_the_notebooks():
    lib = np.array([0.0, 0.8, 0.3])
    tan = np.array([[0.2, 0.9], [0.5, 0.1], [0.0, 0.4]])
    sim = np.array([0.9, 0.5])
    raw = np.array([1.0, 4.0, 2.0])
    bits = np.array([4, 16, 1])
    frag = np.array([0.5, 0.2, np.nan])
    X = engine2.window(lib, tan, sim, raw, bits, frag)
    assert X.shape == (3, 31) and len(engine2.NAMES) == 31
    c = dict(zip(engine2.NAMES, X.T))
    ap = (tan * sim[None, :] ** 3).max(1)
    assert np.allclose(c["ana"], ap) and np.allclose(c["ana_max"], ap.max()) and np.allclose(c["tan_top"], tan[:, 0])
    assert np.allclose(c["lib_rank"], [1.0, 0.0, 0.5]) and np.allclose(c["lib_has"], [0, 1, 1]) and np.allclose(c["log_n"], np.log(3))
    nrm = raw / np.sqrt(bits)
    assert np.allclose(c["mn_rank"], engine2.rank_norm(nrm)) and np.allclose(c["m_first"], [0, 1, 0]) and np.allclose(c["m_gap"], raw - 4)
    assert np.allclose(c["agree"], 1.0) and np.allclose(c["x_lib"], lib * (1 - engine2.rank_norm(raw)))     # FPNet's best is the library's
    assert np.allclose(c["fr"], [0.5, 0.2, 0.0])
    none = engine2.window(lib, np.zeros((3, 0)), np.zeros(0), None, bits, None)
    assert np.allclose(none[:, engine2.NAMES.index("m_z"):], 0) and np.allclose(none[:, engine2.NAMES.index("ana")], 0)


@pytest.fixture(scope="module")
def scored(chain):  # noqa: F811
    """FPNet stood in for by a noisy reading of the answer's fingerprint; neighbours by spectrum drawn at random, with
    the molecule's own spectra among them; the table with the group fpn and the column e2."""
    tmp, folds = chain["tmp"], chain["w"]["folds"]
    t, panel = chain["table"], chain["panel"]
    rng = np.random.default_rng(1)
    mols = pd.read_parquet(folds / "molecules.parquet", columns=["mol", "smiles", "parent"])
    lib_smiles = [b if isinstance(b, str) and b else a for a, b in zip(mols["smiles"], mols["parent"])]
    uniq = pd.unique(pd.Series([*t["smiles"].dropna().astype(str), *lib_smiles]))
    fps, ok = zfp.packed_many(list(uniq))
    out = tmp / "fpn"
    out.mkdir(exist_ok=True)
    np.save(out / "fpn_fps.npy", fps)
    pd.DataFrame({"smiles": uniq, "ok": ok}).to_parquet(out / "fpn_fps.parquet", index=False)
    row_of = {s: i for i, s in enumerate(uniq) if ok[i]}
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 0.15 + rng.normal(0, 1.0, (len(panel), zfp.NBITS))
    logits = dict(zip(panel.frame["mol"], z.astype(np.float32)))
    fpn.score_rows(t, logits, fps, row_of).to_parquet(out / "fpn_rows.parquet", index=False)
    nb = []
    every = mols["mol"].to_numpy(dtype=object)
    for m in panel.frame["mol"]:
        for x in rng.choice(every, 12, replace=False):
            if x != m:
                nb.append({"mol": m, "nb": x, "own": False, "sim": float(0.9 * rng.random())})
        nb.append({"mol": m, "nb": m, "own": True, "sim": 0.95})
    (tmp / "specnb").mkdir(exist_ok=True)
    pd.DataFrame(nb).to_parquet(tmp / "specnb" / "specnb_rows.parquet", index=False)
    T = tmp / "fpnrank"
    fpn.add(tmp / "rank", out / "fpn_rows.parquet", T)
    res = engine2.run(T, out / "fpn_rows.parquet", out, tmp / "specnb", folds, T, procs=2, check=True)
    return {"T": T, "out": out, "res": res, "fps": fps, "row_of": row_of}


def test_fpnet_is_a_group_of_every_set_and_the_second_engine_a_column_of_k(chain, scored):  # noqa: F811
    t = pd.read_parquet(scored["T"] / "table.parquet")
    assert len(t) == len(chain["table"]) and (t["gid"].to_numpy() == chain["table"]["gid"].to_numpy()).all()
    assert t["fpn"].notna().mean() > 0.95 and set(t.loc[t["fpn"].notna(), "set"]) == {"K", "P"}
    assert t.loc[t["set"] == "K", "e2"].notna().all() and t.loc[t["set"] != "K", "e2"].isna().all()
    assert "fpn" in table.features("P", t.columns) and "e2" not in table.features("P", t.columns)
    assert {"fpn", "fpn_lr", "e2"} <= set(table.features("K", t.columns)) and "e2" not in table.features("D", t.columns)
    assert table.monotone(["fpn", "fpn_lr", "e2"]) == [1, -1, 1]
    res = scored["res"]
    assert len(res["rounds"]) == len(set(chain["panel"].frame["fold"]) - {-1}) and (scored["T"] / "e2_K.txt").exists()
    assert all(line.startswith("ZE2") for line in engine2.lines(res))
    a = res["alone"]
    assert a["e2"]["K A every" if "K A every" in a["e2"] else min(a["e2"])]["mrr"] > 0
    rows = pd.read_parquet(scored["T"] / "e2_rows.parquet")
    assert list(rows.columns[4:]) == engine2.NAMES and len(rows) == int((t["set"] == "K").sum())


def test_a_candidate_is_no_analog_of_itself_and_its_own_spectra_count_in_world_a_only(chain, scored):  # noqa: F811
    t = pd.read_parquet(scored["T"] / "table.parquet")
    rows = pd.read_parquet(scored["T"] / "e2_rows.parquet")
    k = t[t["set"] == "K"].reset_index(drop=True)
    ans = k["y"].to_numpy(bool)
    a, b = ans & (k["world"] == "A").to_numpy(), ans & (k["world"] == "B").to_numpy()
    assert a.any() and b.any()
    # the answer meets its own spectra as a neighbour (sim 0.95) in world A, but is no analog of itself: Tanimoto 0
    assert np.allclose(rows.loc[a, "top_sim"], 0.95) and np.allclose(rows.loc[a, "tan_top"], 0.0)
    assert (rows.loc[b, "top_sim"] <= 0.9).all() and (rows["tan_best"] <= 1.0 + 1e-6).all()


def test_the_second_engines_column_of_a_fold_never_saw_that_folds_answers(chain, scored):  # noqa: F811
    t = pd.read_parquet(scored["T"] / "table.parquet")
    k = rank.Sets(t, "K")
    X = pd.read_parquet(scored["T"] / "e2_rows.parquet")[engine2.NAMES].to_numpy(np.float32)
    base, _, _ = engine2.cross_fit(X, k, procs=2)
    f0 = k.rows(k.fold == 0)
    k.y = k.y.copy()
    rng = np.random.default_rng(3)
    for s in np.flatnonzero(k.fold == 0):                    # fold 0's answers moved to another candidate of their set
        lo, n = k.starts[s], k.sizes[s]
        k.y[lo:lo + n] = 0.0
        k.y[lo + rng.integers(n)] = 1.0
    moved, _, _ = engine2.cross_fit(X, k, procs=2)
    assert np.allclose(base[f0], moved[f0]) and not np.allclose(base[~f0], moved[~f0])
    # nested two levels: the column the ranker of outer fold 0 reads never comes from trees that saw fold 0's answers
    k0 = rank.Sets(t, "K")
    a = engine2.nested(X, k0, base, 30, procs=2)[0]
    b = engine2.nested(X, k, moved, 30, procs=2)[0]
    assert np.allclose(a, b) and not np.allclose(engine2.nested(X, k0, base, 30, procs=2)[1][~f0], engine2.nested(X, k, moved, 30, procs=2)[1][~f0])
    assert np.allclose(a[f0], base[f0])


def test_the_rankers_say_what_fpnet_and_the_second_engine_are_worth(chain, scored):  # noqa: F811
    T = scored["T"]
    res = rank.run(T, chain["w"]["folds"], chain["tmp"] / "bench", T, procs=2, rounds=30)
    v = res["variants"]
    assert {"ranker without fpn", "ranker without e2", "ranker without FPNet", "ranker, e2 as e2alt_noana", "ranker, e2 as e2alt_nofpn",
            "ranker, e2 nested"} <= set(v)
    assert {"fpn", "e2"} <= set(res["optional"]) and "e2" in res["features"]["K"] and "e2" not in res["features"]["P"]
    assert all(n == 0 for d in res["leaks"].values() for n in d.values())
    saved = json.loads((T / "rank.json").read_text())
    assert "fpn" in saved["features"]["P"]
    assert not (chain["tmp"] / "rank" / "e2_K.txt").exists()                # the run's own folder is left as it was
    assert bench.QUOTA  # the gate's shares are the bench's


def test_the_query_reads_the_library_that_plays_it():
    from types import SimpleNamespace

    D = SimpleNamespace(sid=np.array([1, 1, 2, 2, 3, 4]), lib=np.array([9, 0, 9, 9, 0, 5]), mode=np.array([1, -1, -1, 1, -1, 1]))
    panel = pd.DataFrame({"mol": ["a", "b", "c", "d"], "role": ["gold", "silver", "bronze", "bronze"],
                          "query_lib": ["enveda-np-examples", "unknown-lib", "other", "mona"]})
    sid_of = {"a": [1, 2], "b": [1, 3], "c": [4], "d": [9]}
    q, info = fpn.queries(D, panel, sid_of, {"enveda-np-examples": 9, "enveda-180": 0, "mona": 5})
    assert q[0] == [[0, 3], [2]]                                   # the gold query: library 9 only, one group per polarity
    assert q[1] == [[1, 4]]                                        # an unknown name: silver reads enveda-180, as FPNet's bench
    assert q[2] == [[5]] and q[3] == []                            # bronze with no known library: any; no spectra: no query
    assert list(info["lib"]) == ["enveda-np-examples", "enveda-180", "any", "mona"] and list(info["spectra"]) == [3, 2, 1, 0]


def test_the_kernel_makes_the_column_of_our_fingerprints_as_the_bench_trained_it(chain, scored, tmp_path):  # noqa: F811
    """Without FPNet (the form the Kaggle kernel can make): the bench's trees on our fingerprints, and the kernel's
    column of a query equal to the final trees on the bench's columns of the same window (world A: the library may hold
    the answer, as on Kaggle, where no neighbour is known to be the molecule's own)."""
    import lightgbm as lgb

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    T = tmp_path / "ours"
    res = engine2.run(tmp / "rank", None, None, tmp / "specnb", folds, T, procs=2)
    t = pd.read_parquet(T / "table.parquet")
    assert res["fpn_share"] == 0 and t.loc[t["set"] == "K", "e2"].notna().all() and "fpn" not in t.columns
    rows = pd.read_parquet(T / "e2_rows.parquet")
    for c in ("m_z", "m_rank", "m_gap", "x_lib", "agree", "corr"):
        assert np.allclose(rows[c], 0.0)                                       # no FPNet: its columns are 0
    assert rows["ana"].abs().sum() > 0                                         # the analogs by our fingerprint are there
    k = rank.Sets(t.drop(columns="e2"), "K").t.reset_index(drop=True)
    a = (k["world"] == "A").to_numpy()
    assert a.any()
    nb = pd.read_parquet(tmp / "specnb" / "specnb_rows.parquet").assign(own=False)
    q = k.loc[a, [c for c in ("mol", "gid", "key14", "smiles", "lib_best", "frag_pars") if c in k.columns]].reset_index(drop=True)
    got = engine2.kernel_column(q, nb, *table.library_structures(folds / "molecules.parquet"), T / "e2_K.txt", procs=2)
    want = lgb.Booster(model_file=str(T / "e2_K.txt")).predict(rows.loc[a, engine2.NAMES].to_numpy(np.float32), raw_score=True)
    assert got.shape == (int(a.sum()),) and np.allclose(got, want, atol=1e-4)
    with pytest.raises(ValueError):                                            # a model of other columns is refused
        bad = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(np.random.default_rng(0).random((60, 5)), label=np.arange(60) % 2), 2)
        bad.save_model(str(tmp_path / "bad.txt"))
        engine2.kernel_column(q, nb, *table.library_structures(folds / "molecules.parquet"), tmp_path / "bad.txt")
