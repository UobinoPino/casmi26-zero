"""casmi26.zero.isocol: a simulator read only inside a list's block of one formula, measured on the bench's lists.

What must hold: the blocks are the candidates of the first places that share their formula with another of their list;
a simulator's cosine there is the module's own, molecule by molecule, and is kept when nothing changed; the base `list`
is the list as it is (no change), and W 0 leaves every base as it is; a source orders only the isomers of the first.
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import frag, isocol, sim
from casmi26.zero.encoder import Data
from test_zero_sim import chain, simulated  # noqa: F401  (the world, the simulator and Phase 1 with its column s)


def test_the_blocks_are_the_formulas_shared_in_the_first_places():
    f = pd.DataFrame({"li": [0, 0, 0, 0, 1, 1, 1], "formula": ["A", "B", "A", None, "C", "C", "D"]})
    assert isocol.blocks(f).tolist() == [True, False, True, False, True, True, False]
    assert isocol.blocks(f, depth=2).tolist() == [False, False, False, False, True, True, False]   # past the depth nothing counts


def test_the_answer_moves_only_inside_the_block_of_the_first():
    f = pd.DataFrame({"li": [0] * 5 + [1] * 3, "formula": ["A", "B", "A", "A", "C", "A", "A", "B"],
                      "hit": [False, False, False, True, False, False, False, True]})
    place = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    assert isocol.answer_places(f, 3, place).tolist() == [3, 2, -1]
    v = np.array([0.1, 0.9, 0.2, 0.8, 0.9, 0.5, 0.4, 0.1])
    assert isocol.answer_places(f, 3, place, v, 0.0, 0).tolist() == [3, 2, -1]           # W 0: nothing moves
    assert isocol.answer_places(f, 3, place, v, 10.0, 0).tolist() == [0, 2, -1]          # the answer takes the first's place, B stays
    assert isocol.answer_places(f, 3, place, v, 10.0, 1).tolist() == [2, 2, -1]          # keep 1: the first stays, the answer passes its other isomer
    bc = isocol.block_count(f, place, {"v": v, "none": np.full(8, np.nan)}, keep=0)
    assert bc["lists"] == 1 and bc["base_first"] == 0.0 and bc["best"] == {"v": 1.0, "none": 0.0} and bc["known"] == {"v": 1, "none": 0}
    assert bc["wrong"] == 1 and bc["best_wrong"] == {"v": 1.0, "none": 0.0}


def test_seen_reads_the_structures_of_the_folds_asked_and_marks_the_lists(tmp_path):
    from casmi26.metric import metric_key

    t = pd.DataFrame({"identifier": ["a", "b", "c"], "smiles": ["CCO", "c1ccccc1O", "CCN"],
                      "inchikey": ["XXXXXXXXXXXXXX", "YYYYYYYYYYYYYY", "ZZZZZZZZZZZZZZ"], "fold": ["train", "val", "test"]})
    t.to_csv(tmp_path / "msg.tsv", sep="\t", index=False)
    k = isocol.seen_keys(tmp_path / "msg.tsv")
    assert k["rows"] == 2 and k["folds"] == ["train", "val"] and k["metric"] == {metric_key("CCO"), metric_key("c1ccccc1O")}
    assert k["key14"] == {"XXXXXXXXXXXXXX", "YYYYYYYYYYYYYY"}
    every = isocol.seen_keys(tmp_path / "msg.tsv", folds=())
    assert every["rows"] == 3 and metric_key("CCN") in every["metric"]
    f = pd.DataFrame({"li": [0, 0, 1, 1, 2, 3], "hit": [False, True, True, False, False, True],
                      "metric_key": [metric_key("CCN"), metric_key("CCO"), metric_key("CCN"), None, metric_key("CCO"), "Q"],
                      "key14": ["n", "o", "n", None, "o", "YYYYYYYYYYYYYY"]})
    assert isocol.seen_lists(f, 5, k).tolist() == [True, False, False, True, False]   # by the answer, its metric key or its InChIKey block
    with pytest.raises(SystemExit, match="neither"):
        pd.DataFrame({"x": [1]}).to_csv(tmp_path / "bad.csv", index=False)
        isocol.seen_keys(tmp_path / "bad.csv")


def test_the_measure_on_the_bench(simulated, chain, tmp_path, capsys):  # noqa: F811
    ph, w, tmp = simulated["ph"], simulated["w"], simulated["tmp"]
    lanes = ph["tmp"] / "bench"
    (tmp_path / "stack.json").write_text(json.dumps({"set": "ranker", "bonus": 0.5, "skip_strong": True, "features": []}))
    sims = {"iso": tmp / "s" / "sim_fold.pt"}
    capsys.readouterr()
    res = isocol.run(chain["out"], w["folds"], lanes, w["cache"], tmp_path / "o", sims, stack_json=tmp_path / "stack.json", procs=2,
                     chain=("rankers", 1.0), weights=(0.0, 5.0), rounds=20)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZISOCOL")]
    assert res["stack"] == {"set": "ranker", "bonus": 0.5, "skip_strong": True} and 0 < res["in_blocks"] < 1
    assert res["sources"][0] == "iso" and "s" in res["sources"]
    for r in isocol.READ:
        assert res["bases"]["list"][r]["change"] == 0.0                                    # the base `list` is the list as it is
    for b in ("list", "stack"):
        for n in res["sources"]:
            for keep in isocol.KEEPS:
                c = res["grid"][f"{b} | {n} | keep {keep} | W 0"]
                assert c["moved_up"] == c["moved_down"] == 0 and all(c[r]["vs_base"] == 0.0 for r in isocol.READ)
                assert all(abs(c[r]["change"] - res["bases"][b][r]["change"]) < 1e-9 for r in isocol.READ)
    assert len(res["grid"]) == 2 * (len(res["sources"]) + len(res["sources"]) * (len(res["sources"]) - 1) // 2) * len(isocol.KEEPS) * 2
    assert sum(x.startswith("ZISOCOL best of") for x in said) == 2 * len(res["grid"]) // (2 * len(isocol.KEEPS) * 2)
    # the cosine is the module's own, molecule by molecule
    rows = pd.read_parquet(tmp_path / "o" / "iso_rows.parquet")
    assert list(rows.columns) == ["mol", "key14", "iso"] and len(rows) and np.isfinite(rows["iso"]).mean() > 0.9
    assert not rows.duplicated(["mol", "key14"]).any()
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    sc = sim.Scorer(sims["iso"])
    t = pd.read_parquet(chain["out"] / "table.parquet", columns=["mol", "key14", "smiles"]).drop_duplicates(["mol", "key14"])
    m = rows["mol"].value_counts().index[0]
    g = rows[rows["mol"] == m].merge(t, on=["mol", "key14"], how="left")
    q = data.query_rows(index[m], frag.MAX_SPEC)
    want = sc.score([frag.pieces(s, atoms=True) for s in g["smiles"]], frag.spectra_of(data, q), data.row_energy[q], data.row_inst[q], smiles=g["smiles"].tolist())
    assert np.allclose(g["iso"].to_numpy(), want, atol=1e-5, equal_nan=True)
    # the same simulator under the table's column: the same order (the table's s is the fold copy too)
    for keep in isocol.KEEPS:
        a, b = res["grid"][f"list | iso | keep {keep} | W 5"], res["grid"][f"list | s | keep {keep} | W 5"]
        assert all(abs(a[r]["change"] - b[r]["change"]) < 1e-9 for r in isocol.READ)
    # kept when nothing changed
    again = isocol.run(chain["out"], w["folds"], lanes, w["cache"], tmp_path / "o", sims, stack_json=tmp_path / "stack.json", procs=1,
                       chain=("rankers", 1.0), weights=(5.0,), keeps=(1,), rounds=20)
    assert "kept from" in capsys.readouterr().out and again["grid"]["stack | iso | keep 1 | W 5"] == res["grid"]["stack | iso | keep 1 | W 5"]
    # seen: every change split in what the seen and the unseen lists add, the two adding up to the whole
    t = pd.read_parquet(chain["out"] / "table.parquet", columns=["smiles"]).drop_duplicates()
    sm = sorted(t["smiles"])
    pd.DataFrame({"smiles": sm, "fold": ["train" if i % 2 else "test" for i in range(len(sm))]}).to_csv(tmp_path / "msg.tsv", sep="\t", index=False)
    sp = isocol.run(chain["out"], w["folds"], lanes, w["cache"], tmp_path / "o", sims, stack_json=tmp_path / "stack.json", procs=1,
                    chain=("rankers", 1.0), weights=(5.0,), rounds=20, seen=tmp_path / "msg.tsv")
    said = capsys.readouterr().out
    assert "seen:" in said and "|| seen gold" in said and "(seen lists)" in said
    assert any(v["seen"] for v in sp["seen"]["lists"].values()) and all(v["seen"] <= v["answer_listed"] for v in sp["seen"]["lists"].values())
    for key, c in sp["grid"].items():
        for r in isocol.READ:
            assert abs(c[r]["seen"] + c[r]["unseen"] - c[r]["change"]) < 2e-4, key
            assert abs(c[r]["vs_base_seen"] + c[r]["vs_base_unseen"] - c[r]["vs_base"]) < 2e-4, key
    for b in ("list", "stack"):
        for keep in isocol.KEEPS:
            whole, a1, a2 = (sp["blocks"][f"{b}, keep {keep}{p}"]["lists"] for p in ("", " (seen lists)", " (unseen lists)"))
            assert a1 + a2 == whole
    with pytest.raises(SystemExit, match="set docs"):
        isocol.run(chain["out"], w["folds"], lanes, w["cache"], tmp_path / "o2", sims, procs=1, chain=("rankers", 1.0), weights=(5.0,), rounds=20)
