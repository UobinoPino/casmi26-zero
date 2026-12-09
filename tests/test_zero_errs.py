"""casmi26.zero.errs: where the lists go wrong, read from Phase 1's files."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import errs


def test_buckets_and_places():
    assert [errs.NAMES[i] for i in errs.bucket([1, 2, 3, 5, 6, 25, 26, 100, 101, 9999])] == ["1", "2", "3-5", "3-5", "6-10", "11-25", "26-50", "51-100", "101-250", "251+"]
    assert errs.bucket([0])[0] == len(errs.NAMES)
    group = np.array([0, 0, 0, 2, 2, 1])
    score = np.array([0.1, 0.9, np.nan, 5.0, 7.0, 1.0])
    order, pos, start = errs.ordered(group, score)
    assert order.tolist() == [1, 0, 2, 5, 4, 3] and pos.tolist() == [0, 1, 2, 0, 0, 1] and start.tolist() == [0, 3, 4]
    at, row = errs.first_flag(group[order], pos, np.array([False, True, True, False, False, True])[order], 4)
    assert at.tolist() == [0, 0, -1, -1] and row.tolist() == [0, 3, -1, -1]
    assert errs.rr([0, 1, 2, 25, 26]).tolist() == [0.0, 1.0, 0.5, 0.04, 0.0]
    kinds = errs.kind_of_first([True, False, True, False], [0.9, 0.6, 0.1, np.nan])
    assert kinds.tolist() == ["isomer, twin", "other formula, relative", "isomer, other molecule", "other formula, unread"]


def test_the_re_ranking_is_the_notebooks_own():
    """The vectorised block re-ranking against casmi26.zero.isosim.order, list by list."""
    from casmi26.zero import isosim

    rng = np.random.default_rng(0)
    n, depth = 60, 25
    size = rng.integers(1, depth + 1, n)
    ok = np.arange(depth)[None, :] < size[:, None]
    fc = np.where(ok, rng.integers(0, 3, (n, depth)), -1)
    fc[rng.random(n) < 0.1, 0] = -1                                       # a first candidate without a formula
    vals = {c: np.where(rng.random((n, depth)) < 0.8, rng.normal(size=(n, depth)), np.nan) for c in ("u", "v")}
    hit = np.where(rng.random(n) < 0.8, rng.integers(0, depth, n), -1)
    hit = np.where(hit < size, hit, -1)
    arr = {"ok": ok, "same": ok & (fc == fc[:, :1]) & (fc[:, :1] >= 0), "hit": hit, "vals": vals, "depth": depth}
    for cols in (["u"], ["u", "v"]):
        for keep, iso in ((1, True), (2, True), (1, False), (2, False)):
            for w in (1.0, 5.0):
                got = errs.reranked(arr, cols, w, keep, iso)
                for i in range(n):
                    f = [None if x < 0 else int(x) for x in fc[i, : size[i]]]
                    v = np.column_stack([vals[c][i, : size[i]] for c in cols])
                    o = isosim.order(f, v, w, keep, iso)
                    want = int(np.flatnonzero(o == hit[i])[0]) if hit[i] >= 0 else -1
                    assert got[i] == want, (cols, keep, iso, w, i)


pytest.importorskip("lightgbm")
from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_report_on_phase_1(chain, capsys, monkeypatch):  # noqa: F811
    from casmi26.zero import rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    t = pd.read_parquet(made / "table.parquet")
    rng = np.random.default_rng(3)
    pairs = t[["mol", "key14", "y"]].drop_duplicates(["mol", "key14"])
    g = np.where(pairs["y"].to_numpy(bool), 0.9, rng.uniform(0.0, 0.5, len(pairs)))     # a simulator that knows the answers
    pd.DataFrame({"mol": pairs["mol"], "key14": pairs["key14"], "g": g}).to_parquet(tmp / "errs_rows.parquet", index=False)
    capsys.readouterr()
    res = errs.run(made, folds, tmp / "bench", tmp / "errs", procs=2, sims={"know": (tmp / "errs_rows.parquet", "g")})
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZERRS")]
    heads = [x.split("== ")[1].split(":")[0] for x in said if x.startswith("ZERRS ==")]
    assert heads == ["check", "reach", "depth", "loss", "oracle", "evidence", "blocker", "rankers", "votes", "rerank", "formula", "agree", "library", "sure",
                     "slices", "unique", "wasted", "stack"]
    for role in errs.READ:
        c = res["check"][role]
        assert abs(c["judge"] - c["by_key"]) < 2e-4, c                              # this module's lists are the judge's
        assert c["by_rows"] <= c["by_key"] + 1e-9 and c["by_key"] - c["by_rows"] < 0.05
        missing = res["quota_covered"][role] - c["by_rows"]
        assert abs(sum(v["board"] for v in res["loss"][role].values()) - missing) < 2e-3   # every lost point has one reason
        assert res["oracle"]["every answer a set holds, first"][role] >= res["oracle"]["a perfect re-ranker of the first 25"][role] - 1e-9
        assert res["oracle"]["a perfect re-ranker of the first 25"][role] >= res["oracle"]["a perfect re-ranker of the first 5"][role] - 1e-9
    L = pd.read_parquet(tmp / "errs" / "errs_lists.parquet")
    S = pd.read_parquet(tmp / "errs" / "errs_sets.parquet")
    assert len(L) == res["lists"] and {"place", "cause", "first_kind", "sure", "lead", "above_isomer", "place_ranker"} <= set(L.columns)
    assert (L.loc[L["place"] == 0, "cause"] == "no set holds the answer").all() and (L.loc[L["place"] == 1, "cause"] == "first").all()
    assert ((L["above_other_set"] + L["above_isomer"] + L["above_formula"])[L["place"] > 0] == L["place"][L["place"] > 0] - 1).all()
    assert (S["place_isomer"] <= S["place"]).all() and (S["place_isomer"] <= S["isomers"]).all() and (S["place_formula"] <= S["formulas"]).all()
    assert (S["place"] <= S["size"]).all() and (S["place"] >= 1).all()
    # the column that knows the answers: it votes for the answer whenever the ranker is wrong, and gains as a re-ranker
    some = [v for k, v in res["votes"].items() if v.get("v_know")]
    assert some and all(v["v_know"]["isomer"] in (1.0,) or v["v_know"]["isomer_n"] == 0 or np.isnan(v["v_know"]["isomer"]) for v in some)
    best = max((x["gold"] + x["silver"]) for x in res["rerank"]["columns"]["v_know"].values())
    assert best > 0 and "v_know" in res["agree"] and res["agree"]["v_know"]["challenger_right"] > res["agree"]["v_know"]["first_right"]
    assert said[-1].startswith("ZERRS done") and (tmp / "errs" / "errs.txt").read_text().splitlines() == said
    assert json.loads((tmp / "errs" / "errs.json").read_text())["lists"] == res["lists"]
    assert res["failed"] == [] and not any("FAILED" in x for x in said)
    assert res["gate"]["by"] == "constants" and res["gate"]["left_empty"] == {}
    for depth in ("5", "10", "25"):                                                 # the stack reads the column that knows the answers, and gains
        c = res["stack"][f"every column | {depth}"]
        assert c["lists"] > 0 and c["columns"] and c["every place"]["first_gained"] >= 0
        for cell in (c["every place"], c["first kept"], *c["bonus"].values()):
            assert all(abs(cell["gains"][r] + cell["costs"][r] - cell[r]) < 2e-4 and cell["costs"][r] <= 0 <= cell["gains"][r] for r in errs.READ)
    full = res["stack"]["every column | 10"]
    assert full["every place"]["gold"] + full["every place"]["silver"] > 0 and any(n.startswith("v_know") for n, _ in full["columns"][:6])
    assert full["first kept"]["first_gained"] == 0 and full["first kept"]["first_lost"] == 0
    assert full["bonus"]["4"]["first_lost"] <= full["every place"]["first_lost"]     # a surer stack takes the first place from fewer answers
    blind = res["stack"]["no documentation, no --sim column (what the kernel has) | 25"]
    assert not any(n.startswith(("v_know", "docs")) for n, _ in blind["columns"])
    assert blind["every place"]["gold"] + blind["every place"]["silver"] < full["every place"]["gold"] + full["every place"]["silver"]
    assert len(res["stack"]) == 7
    # a file that knows only the answers of the sets it was not asked for says nothing there
    only = pd.read_parquet(tmp / "errs_rows.parquet")
    k_keys = set(zip(t.loc[t["set"] == "K", "mol"], t.loc[t["set"] == "K", "key14"]))
    answers = set(zip(pairs.loc[pairs["y"].to_numpy(bool), "mol"], pairs.loc[pairs["y"].to_numpy(bool), "key14"]))
    only = only[[(a, b) in k_keys or (a, b) in answers for a, b in zip(only["mol"], only["key14"])]]
    only.to_parquet(tmp / "errs_k_rows.parquet", index=False)
    capsys.readouterr()
    from casmi26.zero import isosim

    monkeypatch.setattr(isosim, "FLOOR", 0.5)             # the panel's sets are a few candidates: one answer is a third of a set
    gated = errs.run(made, folds, tmp / "bench", tmp / "errs3", procs=2, sims={"know": (str(tmp / "errs_k_rows.parquet"), "g")}, chain=("rankers", 1.0))
    text = capsys.readouterr().out
    assert gated["failed"] == [] and gated["gate"]["by"] == "rankers" and gated["gate"]["strength"] == 1.0
    assert "P" in gated["gate"]["left_empty"]["know"] and "K" not in gated["gate"]["left_empty"]["know"]
    assert "left empty" in text and gated["found"]["know"]["P"] == 0.0 and gated["found"]["know"]["K"] == 1.0
    for role in errs.READ:
        c = gated["check"][role]
        assert abs(c["judge"] - c["by_key"]) < 2e-4, c
    # a section that breaks says so and the others go on
    monkeypatch.setattr(errs, "kind_of_first", lambda *a, **k: (_ for _ in ()).throw(ValueError("broken on purpose")))
    again = errs.run(made, folds, tmp / "bench", tmp / "errs2", procs=2, sims={"know": (str(tmp / "errs_rows.parquet"), "g")})
    lines = (tmp / "errs2" / "errs.txt").read_text().splitlines()
    assert again["failed"] and "wasted" in again and lines[-1].startswith("ZERRS done")
    assert sum("FAILED the section" in x and "broken on purpose" in x for x in lines) == len(again["failed"])
