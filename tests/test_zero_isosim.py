"""The isomers of a list put in order again by a simulator's similarity (casmi26.zero.isosim): only the candidates past
the first two that share the first one's formula move, inside the places they held; on Phase 1 of the synthetic world a
similarity that knows the answers lifts the lists."""
import json

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import isosim


def test_the_order_moves_only_the_isomers_past_the_first_two():
    f = np.array(["C6", "C6", "C5", "C6", "C6", None, "C6"], dtype=object)
    v = np.array([0.0, 0.0, 9.0, 0.1, 0.2, 9.0, 0.9])
    o = isosim.order(f, v, 3.0)
    assert list(o[:3]) == [0, 1, 2] and o[5] == 5                     # the first two, the other formula and the unread one stay
    assert o[3] == 6 and sorted(o[[3, 4, 6]]) == [3, 4, 6]             # the isomer with the best value climbs inside the block
    assert list(isosim.order(f, v, 0.0)) == list(range(7))             # no weight: nothing moves
    assert list(isosim.order(f, np.full(7, np.nan), 3.0)) == list(range(7))
    every = isosim.order(f, v, 3.0, iso=False)
    assert every[2] in (2, 5) and every[0] == 0 and every[1] == 1
    assert list(isosim.order(np.array([None, "C6", "C6", "C6"], dtype=object), np.array([0, 0, 0, 1.0]), 5.0)) == [0, 1, 2, 3]


def test_reorder_keeps_the_lists_apart():
    rows = pd.DataFrame({"mol": ["a"] * 4 + ["b"] * 3, "world": ["A"] * 7, "final": [4, 3, 2, 1, 3, 2, 1.0],
                         "formula": ["X", "X", "X", "X", "Y", "Y", "Y"], "value": [0, 0, 0, 1.0, 0, 0, 0]})
    out, moved = isosim.reorder(rows, 5.0)
    two = rows.assign(other=[0, 0, 0, -1.0, 0, 0, 0])
    assert isosim.reorder(two, 5.0, cols=("value", "other"))[1]["changed"] == 0     # the two simulators disagree: the mean is 0
    assert moved == {"lists": 2, "changed": 1, "third_changed": 1}
    assert list(out["value"][:4]) == [0, 0, 1.0, 0] and list(out["mol"]) == list(rows["mol"])
    assert (out.groupby("mol")["final"].apply(lambda x: x.is_monotonic_decreasing)).all()


pytest.importorskip("rdkit")


def test_the_step_iso_on_the_lists_for_kaggle(tmp_path):
    from casmi26.zero import after, infer

    f = pd.DataFrame({"smiles": ["CCCO", "CC(C)O", "CCCC", "CCOC"], "g_glacier": [np.nan, 0.1, 0.9, 0.8], "s": [np.nan, 0.5, np.nan, 0.2]})
    lists = {0: f, 1: f.head(2), 2: f.assign(g_glacier=np.nan)}
    out, n = isosim.rerank(lists, ["g_glacier"])
    assert list(out[0]["smiles"]) == ["CCCO", "CCOC", "CCCC", "CC(C)O"]          # the other formula keeps its place
    assert out[1] is lists[1] and out[2] is lists[2]                               # too short, no value
    assert n == {"lists": 3, "with_value": 1, "changed": 1, "second_changed": 1, "weight": 5.0, "keep": 1, "columns": ["g_glacier"]}
    both, n2 = isosim.rerank(lists, ["g_glacier", "s"])                           # GLACIER and S3 disagree: the mean is 0
    assert list(both[0]["smiles"]) == list(f["smiles"]) and n2["changed"] == 0
    with pytest.raises(KeyError, match="g_iceberg"):
        isosim.rerank(lists, ["g_iceberg"])
    assert isosim.sources("s+glacier") == ("glacier", "s") and isosim.sources("") == ("glacier",)
    assert [isosim.column_of(x) for x in isosim.SOURCES] == ["g_glacier", "g_iceberg", "s"]
    with pytest.raises(ValueError, match="the step iso reads"):
        isosim.sources("glacier+cfm")
    assert after.parse("fr325,iso,libx") == ("libx", "iso", "fr325")
    info = {"steps": ["iso"], "iso": {**n, "sources": ["glacier"]}, "lists": 3, "lists_changed": 1, "firsts_changed": 0}
    assert after.lines(info)[0] == ("ZINFER after iso: glacier (W 5, the isomers of the first from the place 2 on): 1 of 3 lists have a "
                                    "value, 1 changed, the place 2 in 1")
    (tmp_path / "pub.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="the step iso reads iceberg"):     # before any file is read
        infer.run("test.parquet", "pack", "out.csv", after="libx,iso", iso="glacier+iceberg", sims={"glacier": tmp_path})
    with pytest.raises(ValueError, match="--iso and --iso-w are for the step iso"):
        infer.run("test.parquet", "pack", "out.csv", after="libx", iso="glacier")


pytest.importorskip("lightgbm")
from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_lab_on_phase_1(chain, capsys):  # noqa: F811
    from casmi26.zero import rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    t = pd.read_parquet(made / "table.parquet")
    rng = np.random.default_rng(3)
    pairs = t[["mol", "key14", "y"]].drop_duplicates(["mol", "key14"])
    g = np.where(pairs["y"].to_numpy(bool), 0.9, rng.uniform(0.0, 0.5, len(pairs)))     # a simulator that knows the answers
    pd.DataFrame({"mol": pairs["mol"], "key14": pairs["key14"], "g": g}).to_parquet(tmp / "iso_rows.parquet", index=False)
    capsys.readouterr()
    res = isosim.lab(made, folds, tmp / "bench", tmp / "isosim", {"g": (tmp / "iso_rows.parquet", "g"), "y": (None, "y")}, procs=2)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZISOSIM")]
    v = res["variants"]
    ship = [k for k in v if k.startswith("shipped evidence")][0]
    assert {"g: isomers 3-25, W 3", "g: isomers 2-25, W 3 (keep 1)", "y: isomers 3-25, W 5", "g+y: isomers 2-25, W 8 (keep 1)"} <= set(v)
    assert v["g: isomers 2-25, W 5 (keep 1)"]["board"]["every"] >= v[ship]["board"]["every"]
    assert v["g: isomers 3-25, W 3"]["board"]["every"] >= v[ship]["board"]["every"] - 1e-9
    assert any(x.startswith("ZISOSIM y, silver, places 3-25") for x in said)
    assert said[-1].startswith("ZISOSIM done") and json.loads((tmp / "isosim" / "isosim_lab.json").read_text())["variants"].keys() == v.keys()
    with pytest.raises(SystemExit, match="no column"):
        isosim.lab(made, folds, tmp / "bench", tmp / "isosim2", {"x": (None, "nothing")}, procs=1)
    assert isosim.parse_sims(["glacier=/a/b.parquet:g", "s=table:s"]) == {"glacier": ("/a/b.parquet", "g"), "s": (None, "s")}
    with pytest.raises(SystemExit):
        isosim.parse_sims(["glacier"])
    # the structures ICEBERG must predict: the K isomers of the lists, then the visible test's lists
    first = pd.read_parquet(made / "table.parquet").drop_duplicates("key14").head(3)
    sub = tmp / "rehearsal.csv"
    pd.DataFrame({"molecule_id": ["m1"], "smiles": [";".join(["CCO", "c1ccccc1O", "not a smiles"])]}).to_csv(sub, index=False)
    info = isosim.structs(made, tmp / "ice", procs=1, lists=[sub])
    st = pd.read_csv(tmp / "ice" / "structs.tsv", sep="\t")
    assert list(st.columns) == ["sid", "key", "smiles"] and st["key"].is_unique and info["of_the_test_lists"] >= 1
    assert info["structures"] == len(st) and "LFQSCWFLJHTTHZ" in set(st["key"])          # ethanol, from the test's list
    assert len(first)
