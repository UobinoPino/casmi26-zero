"""The promotion of PubChem's first candidate, condition by condition (casmi26.zero.xdlab)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import bench, errs, xdlab


def lists():
    """Three lists. 0 (gold, C): a wrong first of K, the answer first of P, far more documented and alone ahead in its
    set. 1 (silver, B): the answer first, of K; P's first more documented, one of a flat set. 2 (gold, A): the answer
    first, of K, matched by the library; P's first more documented. 3 (gold, C): a first of D, the answer in P."""
    rows = []

    def add(lid, kind, final, y=False, docs=0.0, lib=np.nan, sc=0.0, sid=0):
        rows.append({"lid": lid, "set": kind, "final": final, "y": y, "docs": docs, "lib_best": lib, "sc": sc, "sid": sid})

    add(0, "K", 5.0, docs=1.0, lib=0.2, sid=0); add(0, "K", 2.0, docs=0.0, lib=0.1, sid=0)
    add(0, "P", 4.0, y=True, docs=6.0, sc=4.0, sid=1)
    for i in range(4):
        add(0, "P", 1.0 - i, docs=0.5, sc=0.0, sid=1)
    add(1, "K", 5.0, y=True, docs=2.0, lib=0.3, sid=2); add(1, "P", 4.0, docs=6.0, sc=1.0, sid=3); add(1, "P", 3.0, docs=0.0, sc=1.0, sid=3)
    add(2, "K", 5.0, y=True, docs=1.0, lib=0.95, sid=4); add(2, "P", 4.0, docs=7.0, sc=3.0, sid=5); add(2, "P", 3.0, docs=0.0, sc=0.0, sid=5)
    add(3, "D", 5.0, docs=np.nan, sid=6); add(3, "K", 4.5, docs=0.0, lib=0.1, sid=7); add(3, "P", 4.0, y=True, docs=5.5, sc=2.0, sid=8)
    add(3, "P", 1.0, docs=0.0, sc=0.0, sid=8)
    a = pd.DataFrame(rows)
    L = pd.DataFrame({"role": ["gold", "silver", "gold", "gold"], "world": ["C", "B", "A", "C"], "place": [2, 1, 1, 3],
                      "first_row": [0, 7, 10, 13]})
    return L, xdlab.marks(a)


def test_marks_are_the_z_score_and_the_chance_inside_the_whole_set():
    _, a = lists()
    p0 = a[a["sid"] == 1]
    assert p0["sc_z"].iloc[0] == pytest.approx(2.0) and p0["sc_z"].iloc[1:].tolist() == pytest.approx([-0.5] * 4)
    assert p0["sc_p"].sum() == pytest.approx(1.0) and p0["sc_p"].iloc[0] == pytest.approx(np.exp(4) / (np.exp(4) + 4))
    flat = a[a["sid"] == 3]
    assert flat["sc_z"].tolist() == [0.0, 0.0] and flat["sc_p"].tolist() == pytest.approx([0.5, 0.5])
    assert a.loc[a["sid"] == 6, "sc_z"].tolist() == [0.0]                    # a set of one candidate


def test_every_promotion_is_replayed_and_every_condition_cuts_what_it_says():
    L, a = lists()
    E = xdlab.events(L, a)
    assert E["lid"].tolist() == [0, 1, 2, 3] and E["first_set"].tolist() == ["K", "K", "K", "D"]
    assert E["cand_place"].tolist() == [2, 2, 2, 3] and E["new_place"].tolist() == [1, 2, 2, 1]
    assert E["lead"].iloc[:3].tolist() == [5.0, 4.0, 6.0] and np.isnan(E["lead"].iloc[3])
    assert E["lib_top"].tolist() == [0.2, 0.3, 0.95, 0.1] and E["lib_first"].tolist() == [0.2, 0.3, 0.95, 0.0]
    board = errs.Board(L, ["A", "B", "C"])
    lab = xdlab.Lab(E, board, len(L))
    q = bench.QUOTA
    base = lab.cell(lab.take(), worlds=True)                                 # over K, T 3: the lists 0, 1 and 2 move
    assert (base["moved_gold"], base["was_gold"], base["now_gold"]) == (2, 1, 1) and (base["moved_silver"], base["was_silver"], base["now_silver"]) == (1, 1, 0)
    assert base["gold"] == pytest.approx(q["C"] * 0.5 / 2 - q["A"] * 0.5) and base["silver"] == pytest.approx(-q["B"] * 0.5)
    assert base["worlds_gold"] == {"A": -0.5, "C": 0.25} and base["worlds_silver"] == {"B": -0.5}
    for lib in (("first", 0.9), ("top", 0.9)):                               # the library's guard leaves the list it recognises
        c = lab.cell(lab.take(lib=lib))
        assert c["moved_gold"] == 1 and c["gold"] == pytest.approx(q["C"] * 0.5 / 2) and c["moved_silver"] == 1
    c = lab.cell(lab.take(spec=("z", 1.5)))                                  # the spectrum's word: only the candidate ahead in its set
    assert (c["moved_gold"], c["moved_silver"]) == (1, 0) and c["gold"] == pytest.approx(q["C"] * 0.5 / 2) and c["silver"] == 0.0
    assert lab.cell(lab.take(spec=("p", 0.8)))["moved_gold"] == 2 and lab.cell(lab.take(spec=("p", 0.8)))["moved_silver"] == 0
    assert lab.cell(lab.take(pop=8.0))["moved_gold"] == 0 and lab.cell(lab.take(t=5.0))["moved_gold"] == 1
    c = lab.cell(lab.take(over="K+D", t=None, pop=5.0, spec=("z", 0.5), lib=("top", 0.9)), worlds=True)   # the public rule's shape
    assert (c["moved_gold"], c["now_gold"], c["moved_silver"]) == (2, 2, 0)
    assert c["gold"] == pytest.approx(q["C"] * (0.5 + 2 / 3) / 2) and c["worlds_gold"] == {"C": round((0.5 + 2 / 3) / 2, 4)}
    G = lab.grid()
    assert len(G) == 2 * (len(xdlab.TS) * len(xdlab.POPS) * (1 + len(xdlab.ZS) + len(xdlab.PS)) - 1) * (1 + 2 * len(xdlab.LIBS))
    row = G[G["name"] == xdlab.name_of("K", 3.0, None, None, None)].iloc[0]
    assert row["gold"] == pytest.approx(base["gold"]) and row["moved_silver"] == 1
    best = G.sort_values("gold", ascending=False).iloc[0]
    assert best["gold"] == pytest.approx(q["C"] * (0.5 + 2 / 3) / 2) and best["over"] == "K+D"
    s = xdlab.strong(L, a)
    at = {r["lib"]: r for r in s}
    assert at[0.9]["gold"]["lists"] == 1 and at[0.9]["gold"]["first_right"] == 1.0 and at[0.9]["gold"]["world_a"] == 1.0
    assert at[0.9]["gold"]["world_a_caught"] == 1.0 and at[0.9]["gold"]["first_right_under"] == 0.0 and at[0.9]["silver"]["lists"] == 0
    assert at[0.3]["silver"]["lists"] == 1 and at[0.3]["gold"]["lists"] == 1


from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_lab_on_phase_1_agrees_with_the_step_errs_replays(chain, capsys):  # noqa: F811
    from casmi26.zero import rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    t = pd.read_parquet(made / "table.parquet")
    rng = np.random.default_rng(5)
    d = t[["key14", "q_mass"]].drop_duplicates("key14").sort_values("q_mass")
    known = d["key14"].isin(t.loc[(t["set"] == "P").to_numpy() & (t["y"].to_numpy() > 0), "key14"]).to_numpy()   # P's answers are the documented ones
    docs = pd.DataFrame({"key14": d["key14"].to_numpy(), "mass": d["q_mass"].to_numpy(np.float64),
                         "sids": np.where(known, 400, rng.integers(1, 4, len(d))).astype(np.int32),
                         "pmids": np.where(known, 60, 0).astype(np.int32)})
    docs.to_parquet(tmp / "xdlab_docs.parquet", index=False)
    capsys.readouterr()
    res = xdlab.run(made, folds, tmp / "bench", tmp / "xdlab", tmp / "xdlab_docs.parquet", procs=2)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZXDLAB")]
    heads = [x.split("== ")[1].split(":")[0] for x in said if x.startswith("ZXDLAB ==")]
    assert heads == ["base", "strong", "sweeps", "theirs", "best"] and said[-1].startswith("ZXDLAB done")
    assert (tmp / "xdlab" / "xdlab.txt").read_text().splitlines() == said
    assert json.loads((tmp / "xdlab" / "xdlab.json").read_text())["events"] == res["events"]
    G = pd.read_parquet(tmp / "xdlab" / "xdlab_cells.parquet")
    assert len(G) == res["best"]["cells"] and G["gold"].notna().all()
    # the base cell is the step as casmi26.zero.errs replays it: the same lists move, the same board
    a, _, kinds, _, _, _, _ = errs.candidates(made, tmp / "xdlab_docs.parquet", 2, None, None, None, folds, tmp / "bench")
    judge = rank.Judge(folds, tmp / "bench", a, 2)
    L, a, _ = errs.lists_of(a, judge, kinds, 2)
    board = errs.Board(L, judge.worlds)
    before = {r: board(errs.rr(L["place"].to_numpy()), r) for r in errs.READ}
    a2, told = errs.xdocs(L, a, xdlab.T_BASE)
    L2, _, _ = errs.lists_of(a2, judge, kinds, 2)
    for r in errs.READ:
        assert res["base"][f"moved_{r}"] == told["moved"][r] and res["base"][f"was_{r}"] == told["first_was_right"][r]
        assert res["base"][f"now_{r}"] == told["now_right"][r]
        assert res["base"][r] == pytest.approx(board(errs.rr(L2["place"].to_numpy()), r) - before[r], abs=1e-9)
    assert sum(told["moved"].values()) > 0                                   # the fixture does move lists
