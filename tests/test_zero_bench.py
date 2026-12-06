"""The bench and the two database lanes: the worlds hide what they must, the metric key catches what the cheap hiding
misses, the score is the metric's, and a perfect encoder scores 1 exactly where the answer may be found."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem

from casmi26.metric import metric_key
from casmi26.zero import bench, lanes
from casmi26.zero import fp as zfp
from test_zero_encoder import world

CHOLESTEROL = "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C"
STEREO = "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C"   # the same molecule, drawn with stereo
HOMOLOG = "CC(C)CCCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C"                                 # Tanimoto 0.96: a relative
CAMPESTEROL = "CC(C)C(C)CCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C"                           # Tanimoto 0.78: not one
KETO, ENOL = "CC(=O)Cc1ccccc1", "CC(O)=Cc1ccccc1"                                            # one metric key, two InChIKeys


def key14(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def panel_of(smiles: list[str]) -> bench.Panel:
    frame = pd.DataFrame({"mol": [f"m{i}" for i in range(len(smiles))], "role": ["gold", "silver", "bronze"][: len(smiles)] if len(smiles) <= 3
                          else ["gold"] * len(smiles), "fold": 0, "group": [f"g{i}" for i in range(len(smiles))], "mass": 100.0,
                          "formula": "", "query_lib": "enveda-180", "smiles": smiles, "readable": True})
    return bench.Panel(frame, [frozenset({metric_key(s)}) for s in smiles], [frozenset({key14(s)}) for s in smiles],
                       zfp.packed_many(smiles)[0])


def test_fingerprint_score_is_the_dot_product():
    fps, ok = zfp.packed_many([CHOLESTEROL, HOMOLOG, KETO, ENOL, "CCO"])
    z = np.random.default_rng(0).normal(0, 3, zfp.NBITS).astype(np.float32)
    assert ok.all() and np.allclose(lanes.fp_scores(fps, z), zfp.unpack(fps).astype(np.float32) @ z, atol=1e-3)
    assert lanes.fp_scores(fps[:0], z).shape == (0,)


def test_tower_is_the_encoders_molecule_tower(tmp_path):
    torch = pytest.importorskip("torch")
    from casmi26.zero.encoder import Config, build_model

    cfg = Config(d=32, layers=1, heads=2, ff=64, fp_hidden=64, mol_hidden=48, emb=16)
    torch.manual_seed(0)
    model = build_model(cfg)
    with torch.no_grad():
        model.log_scale_fp.fill_(0.5)
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": 7}, tmp_path / "enc_fold.pt")
    tower = lanes.Tower(tmp_path / "enc_fold.pt", "cpu")
    fps = zfp.packed_many([CHOLESTEROL, HOMOLOG, KETO, ENOL, "CCO", "c1ccccc1"])[0]
    with torch.no_grad():
        ref = model.eval().mol_embed(zfp.unpack(torch.from_numpy(fps))).numpy()
    got = tower(fps, block=4)                                             # in blocks, as on a PubChem window
    assert got.shape == (6, 16) and np.allclose(got, ref, atol=1e-5) and np.allclose(np.linalg.norm(got, axis=1), 1, atol=1e-5)
    assert tower.step == 7 and tower.scale_fp == pytest.approx(np.exp(0.5), rel=1e-5) and tower.scale_emb == pytest.approx(1 / 0.07, rel=1e-4)
    z, e = np.zeros(zfp.NBITS, np.float32), ref[0]
    s = lanes.window_scores(fps, got, z, e, tower)
    assert set(s) == {"fp", "emb", "logit", "both"} and int(np.argmax(s["logit"])) == 0 and s["emb"][0] == pytest.approx(1, abs=1e-5)


def test_worlds_hide_the_answer_then_its_relatives():
    panel = panel_of([CHOLESTEROL])
    base = [CHOLESTEROL, STEREO, HOMOLOG, CAMPESTEROL, KETO]
    fps = zfp.packed_many(base)[0]
    keys = np.array([key14(s) for s in base], dtype=object)
    assert bench.tanimoto(fps, panel.fp[0]).round(2).tolist() == [1.0, 1.0, 0.96, 0.78, pytest.approx(0.0, abs=0.1)]
    answer, relatives, nothing = [True, True, False, False, False], [True, True, True, False, False], [False] * 5
    # source 2 = the known structures, 3 = PubChem
    for world_, source, want in [("A", 2, nothing), ("B", 2, nothing), ("B", 3, nothing), ("C", 2, answer), ("C", 3, nothing),
                                 ("D", 2, answer), ("D", 3, answer), ("E", 2, relatives), ("E", 3, relatives)]:
        assert panel.hidden(0, world_, source, fps, key14=keys).tolist() == want, (world_, source)
    # the fingerprint alone hides the stereoisomer; the file key alone hides a tautomer InChI calls the same molecule
    assert panel.hidden(0, "D", 3, fps).tolist() == answer
    pyridone = panel_of(["Oc1ccccn1"])
    other = zfp.packed_many(["O=c1cccc[nH]1"])[0]
    assert not (other == pyridone.fp[0]).all() and panel_hides(pyridone, other, key14("O=c1cccc[nH]1"))
    # a molecule id (the wide key) hides a salt of the answer among the known structures
    salt = zfp.packed_many([CHOLESTEROL + ".Cl"])[0]
    assert not panel.hidden(0, "C", 2, salt, key14=np.array(["X"], dtype=object)).any()
    assert panel.hidden(0, "C", 2, salt, key14=np.array(["X"], dtype=object), mol=np.array(["m0"], dtype=object)).all()


def panel_hides(panel: bench.Panel, fps: np.ndarray, key: str) -> bool:
    return bool(panel.hidden(0, "D", 3, fps, key14=np.array([key], dtype=object)).all())


def test_metric_key_catches_what_the_cheap_hiding_misses():
    panel = panel_of([KETO])
    assert key14(KETO) != key14(ENOL) and metric_key(KETO) == metric_key(ENOL)
    enol = zfp.packed_many([ENOL])[0]
    assert not panel.hidden(0, "D", 3, enol, key14=np.array([key14(ENOL)], dtype=object)).any()      # the cheap hiding lets it through
    rows = pd.DataFrame({"mol": "m0", "world": ["B", "C", "C", "D", "D", "D"], "lane": [2, 2, 3, 2, 3, 3],
                         "smiles": [ENOL, ENOL, ENOL, ENOL, ENOL, "CCO"], "score": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5]})
    rows["metric_key"] = bench.KeyCache().get(rows["smiles"])
    kept, slipped = bench.enforce(rows, panel)
    assert slipped == {"C2": 1, "D2": 1, "D3": 1} and len(kept) == 3
    assert kept[["world", "lane", "smiles"]].to_numpy().tolist() == [["B", 2, ENOL], ["C", 3, ENOL], ["D", 3, "CCO"]]
    lists = bench.merge(kept)
    assert bench.leaks(lists, panel) == {"B": 0, "C": 0, "D": 0}
    assert bench.leaks(bench.merge(rows), panel) == {"B": 0, "C": 0, "D": 1}                          # without enforce: seen, counted
    r = bench.score(lists, panel, ("B", "C", "D"))
    assert [r["worlds"][w]["gold"]["mrr"] for w in "BCD"] == [1.0, 1.0, 0.0]


def test_a_line_says_which_lanes_proposed_it():
    # a structure three lanes proposed is one line, at its best score, and says the three, lowest first
    rows = pd.DataFrame({"mol": ["m0"] * 6 + ["m1"] * 2, "world": ["B"] * 4 + ["C"] * 2 + ["B"] * 2, "lane": np.array([4, 2, 3, 3, 3, 3, 5, 5], np.int8),
                         "metric_key": ["X", "X", "X", "Y", "X", None, "X", "X"], "smiles": "C", "score": [0.1, 0.9, 0.5, 0.7, 0.3, 9.0, 0.2, 0.4]})
    lists = bench.merge(rows)
    got = {(m, w, k): (lanes, rank, score) for m, w, k, lanes, rank, score in lists[["mol", "world", "metric_key", "lanes", "rank", "score"]].itertuples(index=False)}
    assert got == {("m0", "B", "X"): ("234", 1, 0.9), ("m0", "B", "Y"): ("3", 2, 0.7), ("m0", "C", "X"): ("3", 1, 0.3), ("m1", "B", "X"): ("5", 1, 0.4)}
    assert "lane" not in lists.columns
    # the same lines as the plain way, one group at a time, on many rows and whatever the lanes' type
    rng = np.random.default_rng(0)
    n = 4000
    many = pd.DataFrame({"mol": rng.integers(0, 40, n).astype(str), "world": np.array(list("BCD"), dtype=object)[rng.integers(0, 3, n)],
                         "lane": rng.integers(1, 6, n), "metric_key": rng.integers(0, 30, n).astype(str), "smiles": "C",
                         "score": np.round(rng.normal(size=n), 1)})
    plain = many.sort_values(["mol", "world", "score"], ascending=[True, True, False], kind="stable")
    want = plain.groupby(["mol", "world", "metric_key"], sort=False)["lane"].agg(lambda x: "".join(str(v) for v in sorted(set(x))))
    for kind in (np.int64, np.int8, float):
        lists = bench.merge(many.astype({"lane": kind}))
        want_k = want if kind is not float else plain.astype({"lane": float}).groupby(["mol", "world", "metric_key"], sort=False)["lane"].agg(
            lambda x: "".join(str(v) for v in sorted(set(x))))
        assert lists["lanes"].tolist() == want_k.tolist() and len(lists) == len(want_k)
        assert lists[["mol", "world", "metric_key"]].to_numpy().tolist() == [list(k) for k in want_k.index]
        assert (lists.groupby(["mol", "world"], sort=False)["rank"].max() == lists.groupby(["mol", "world"], sort=False).size()).all()
    assert len(bench.merge(many.iloc[:0])) == 0


def test_score_is_mrr_at_25_on_the_metric_key(tmp_path):
    panel = panel_of([KETO, CHOLESTEROL, "CCO"])
    fill = [f"{'C' * n}O" for n in range(3, 40)]                                                     # 37 other structures
    rows = pd.concat([
        pd.DataFrame({"mol": "m0", "world": "B", "lane": 3, "smiles": ["CCCO", ENOL, KETO], "score": [3.0, 2.0, 1.0]}),          # second
        pd.DataFrame({"mol": "m1", "world": "B", "lane": 2, "smiles": [*fill[:25], STEREO], "score": np.arange(26, 0, -1.0)}),     # 26th
        pd.DataFrame({"mol": "m2", "world": "B", "lane": 2, "smiles": ["not a smiles", "CCO"], "score": [2.0, 1.0]}),              # first
    ], ignore_index=True)
    cache = bench.KeyCache(tmp_path / "keys.parquet")
    rows["metric_key"] = cache.get(rows["smiles"])
    cache.save()
    again = bench.KeyCache(tmp_path / "keys.parquet")
    assert again.get(rows["smiles"]).tolist() == rows["metric_key"].tolist() and again.new == 0 and rows["metric_key"].isna().sum() == 1
    lists = bench.merge(rows)
    m0 = lists[lists["mol"] == "m0"]
    assert m0["rank"].tolist() == [1, 2] and m0["smiles"].tolist() == ["CCCO", ENOL]                 # the two drawings are one line
    r = bench.score(lists, panel, ("B",))
    assert [r["worlds"]["B"][role]["mrr"] for role in ("gold", "silver", "bronze")] == [0.5, 0.0, 1.0]
    assert r["worlds"]["B"]["every"] == {"n": 3, "mrr": 0.5, "top1": 0.3333, "found": 0.6667} and r["bench_every"] == 0.5
    assert bench.score(lists, panel, ("B",), top=30)["worlds"]["B"]["silver"]["mrr"] == round(1 / 26, 4)
    only = bench.score(lists, panel, ("B",), eligible={"B": np.array([True, False, True])})          # who can live in the world
    assert only["worlds"]["B"]["every"]["n"] == 2 and only["worlds"]["B"]["every"]["mrr"] == 0.75 and "silver" not in only["worlds"]["B"]
    assert all(line.startswith("ZBENCH") for line in bench.lines(r, "test"))


def test_a_perfect_encoder_scores_one_where_the_answer_may_be_found(tmp_path):
    w = world(tmp_path, n=300, extra=80)
    panel = bench.load_panel(w["folds"])
    assert len(panel) > 60 and panel.frame["readable"].all() and set(panel.frame["role"]) == {"gold", "silver", "bronze"}
    for i, (smiles, lib) in enumerate(zip(panel.frame["smiles"], panel.frame["query_lib"])):
        assert panel.answers[i] == {metric_key(smiles)} and key14(smiles) in panel.file_keys[i]
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 4.0                                                     # the encoder reads the structure off
    pred = tmp_path / "panel_pred_fold.npz"
    skip = 2                                                                                         # two molecules it could not query
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str)[skip:], z=z[skip:].astype(np.float16),
             e=np.zeros((len(panel) - skip, 8), np.float16), mass=panel.frame["mass"].to_numpy()[skip:])
    out = tmp_path / "bench"
    r = lanes.run(w["folds"], pred, out, coconut=w["coconut"], pubchem=w["pubchem"], worlds=("B", "C", "D", "E"), procs=2, chunk=7)
    n = len(panel)
    assert r["order"] == "fp" and r["scores"] == ["fp"] and r["panel"] == {"molecules": n, "predicted": n - skip, "query_mass_off": 0}
    assert r["leaks"] == {"B": 0, "C": 0, "D": 0, "E": 0}
    share = (n - skip) / n
    for name, by_world in (("k", {"B": share, "C": 0, "D": 0, "E": 0}), ("e", {"B": share, "C": share, "D": 0, "E": 0}),
                           ("kf", {"B": share, "D": 0, "E": 0})):
        for world_, want in by_world.items():
            got = r["lists"][name]["worlds"][world_]["every"]
            assert got["n"] == n and got["mrr"] == pytest.approx(want, abs=0.011) and got["top1"] == pytest.approx(want, abs=0.011), (name, world_)
    behind = r["lists"]["kf"]["worlds"]["C"]["every"]                                               # the answer waits behind the known ones
    assert 0.2 < behind["mrr"] < r["lists"]["e"]["worlds"]["C"]["every"]["mrr"] and behind["found"] == pytest.approx(share, abs=0.011)
    floor = r["lists"]["e"]["board_floor"]["every"]
    assert floor == pytest.approx((bench.QUOTA["A"] + bench.QUOTA["B"] + bench.QUOTA["C"]) * share, abs=0.01)
    assert r["lists"]["k"]["board_floor"]["every"] == pytest.approx((bench.QUOTA["A"] + bench.QUOTA["B"]) * share, abs=0.01)

    reach = pd.read_csv(out / "reach.csv")
    assert len(reach) == n and reach["predicted"].sum() == n - skip and reach["in_pubchem"].all()
    seen = reach[reach["predicted"]]
    assert seen["has2"].all() and seen["has3"].all() and (seen["rank_fp2"] == 1).all() and (seen["rank_fp3"] == 1).all()
    assert (seen["n3"] >= seen["n2"]).mean() > 0.9 and r["reach"]["every"]["lane3"]["fp"]["top1"] == pytest.approx(share, abs=0.011)

    rows = pd.read_parquet(out / "lane_rows.parquet")
    at = panel.index()
    own = np.array([k in panel.file_keys[at[m]] for m, k in zip(rows["mol"], rows["key14"])])
    where = rows[own].groupby(["world", "lane"]).size().to_dict()
    assert set(where) == {("B", 2), ("B", 3), ("C", 3)} and where[("B", 2)] == where[("B", 3)] == where[("C", 3)] == n - skip
    assert rows.groupby(["mol", "world", "lane"])["key14"].apply(lambda k: k.is_unique).all()       # one structure per key
    close = np.array([float(bench.tanimoto(zfp.packed(s)[None], panel.fp[at[m]])[0]) for m, s in zip(rows["mol"], rows["smiles"])])
    assert close[(rows["world"] == "E").to_numpy()].max() < bench.RELATIVE and close[(rows["world"] == "D").to_numpy()].max() < 1
    assert 0 < (rows["world"] == "E").sum() <= (rows["world"] == "D").sum()                         # E is D without the relatives
    lists = pd.read_parquet(out / "lists_e.parquet")
    assert {"mol", "world", "smiles", "metric_key", "lanes", "rank", "score", "s_fp"} <= set(lists.columns)
    first = lists[(lists["world"] == "B") & (lists["rank"] == 1)]
    assert (first["lanes"] == "23").mean() > 0.95                                                    # both lanes proposed the answer
    assert all(line.startswith("ZBENCH") for line in lanes.report_lines(r))


def test_without_pubchem_only_the_known_structures_answer(tmp_path):
    w = world(tmp_path, n=200, extra=40, bronze=20)
    panel = bench.load_panel(w["folds"])
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 4.0
    pred = tmp_path / "pred.npz"
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str), z=z.astype(np.float16), e=np.zeros((len(panel), 8), np.float16),
             mass=panel.frame["mass"].to_numpy() * (1 + 3e-6))                                       # a query 3 ppm off still finds it
    r = lanes.run(w["folds"], pred, tmp_path / "bench", coconut=None, pubchem=tmp_path / "missing.parquet", ckpt=tmp_path / "missing.pt")
    assert r["lists"]["e"]["worlds"]["B"]["every"]["mrr"] == pytest.approx(1.0, abs=0.011)
    assert "every" not in r["lists"]["e"]["worlds"]["C"] and r["lists"]["e"]["worlds"]["D"]["every"]["mrr"] == 0
    assert r["reach"]["every"]["in_pubchem"] == 0 and r["reach"]["every"]["lane3"]["holds"] == 0 and r["leaks"] == {"B": 0, "C": 0, "D": 0}
