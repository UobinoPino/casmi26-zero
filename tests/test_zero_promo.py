"""The promotion of a candidate of PubChem over a first of the known structures, learned (casmi26.zero.promo)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_zero_xdlab import lists

from casmi26.zero import errs, promo, xdlab


def with_more(L, a):
    """The lists of the xdlab tests with what the promotion reads besides: folds, formulas, the counts apart."""
    a = a.copy()
    a["d_sids"], a["d_pmids"] = a["docs"] * 0.75, a["docs"] * 0.25
    a["d_syns"], a["d_pats"] = np.where(a["docs"].notna(), 1.0, np.nan), np.where(a["set"] == "P", 2.0, 0.0)
    a["np"] = np.linspace(0.0, 1.0, len(a))
    a["formula"] = np.where(a["lid"] == 1, "C2H6O", [f"C{i}" for i in range(len(a))])
    a["smiles"] = np.where(a["lid"] == 1, "CCO", ["C" * (i + 1) for i in range(len(a))])
    return L.assign(fold=[0, 1, 2, 0]), a


def test_the_columns_of_a_set_and_what_they_are_made_of():
    assert promo.names("docs") == ["lead", "c_docs", "f_docs"]
    counts = promo.names("counts", ("d_sids", "d_pmids"))
    assert counts == ["lead", "c_docs", "f_docs", "c_d_sids", "f_d_sids", "l_d_sids", "c_d_pmids", "f_d_pmids", "l_d_pmids"]
    full = promo.names("all")
    assert full[:15] == promo.names("counts") and "l_d_pats" in full and full[15:21] == list(promo.LIST) and full[-2:] == ["c_np", "f_np"]
    assert promo.reads(full) == ["docs", "d_sids", "d_pmids", "d_syns", "d_pats", "set_z", "set_p", "lib_best", "np"]
    assert promo.reads(promo.names("docs")) == ["docs"]
    with pytest.raises(ValueError, match="the sets of columns are"):
        promo.names("every")
    P = pd.DataFrame({"c_docs": [5.0, 1.0], "f_docs": [2.0, 4.0], "c_d_sids": [3.0, 1.0], "f_d_sids": [1.0, 1.0], "gap": [0.5, 2.0]})
    assert promo.design(P, ["lead", "l_d_sids", "gap", "c_docs"]).tolist() == [[3.0, 2.0, 0.5, 5.0], [-3.0, 0.0, 2.0, 1.0]]


def test_the_events_are_the_labs_for_the_first_candidate_and_go_deeper_when_asked():
    L, a = with_more(*lists())
    one = promo.events(L, a)
    was = xdlab.events(L, a)
    for c in was.columns:
        assert one[c].tolist() == was[c].tolist() or (c == "lead" and np.allclose(one[c], was[c], equal_nan=True)), c
    assert one["k"].tolist() == [0, 0, 0, 0] and one["n_p"].tolist() == [5, 2, 2, 2] and one["fold"].tolist() == [0, 1, 2, 0]
    three = promo.events(L, a, cands=3)
    assert three["lid"].tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3] and three["k"].tolist() == [0, 1, 2, 0, 1, 0, 1, 0, 1]
    assert three["cand_place"].tolist() == [2, 4, 5, 2, 3, 2, 3, 3, 4]
    # a candidate that is not the answer: the answer under it stays, the answer above it or at its place moves one down
    assert three["new_place"].tolist() == [1, 3, 3, 2, 2, 2, 2, 1, 4] and three["now_right"].tolist() == [True] + [False] * 6 + [True, False]
    assert promo.events(L, a, depth=2)["lid"].tolist() == [0, 1, 2]              # the list 3's first candidate of P is third


def test_the_bench_and_the_kernel_make_the_same_pairs():
    L, a = with_more(*lists())
    E = promo.events(L, a, cands=3)
    E = E[E["first_set"].isin(promo.OVER)].reset_index(drop=True)
    P = promo.pairs(a, E)
    assert P["same_formula"].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0] and P["gap"].iloc[0] == 1.0 and P["c_k"].tolist() == [0, 1, 2, 0, 1, 0, 1]
    made = {int(i): g.sort_values("final", ascending=False, kind="stable").rename(columns={"sc_z": "set_z", "sc_p": "set_p"}).reset_index(drop=True)
            for i, g in a.groupby("lid")}
    Q, li, at = promo.pairs_of(made, cands=3)
    assert li.tolist() == [0, 0, 0, 1, 1, 2, 2] and at.tolist() == [1, 3, 4, 1, 2, 1, 2]     # the list 3's first is of D: no pair
    assert list(Q.columns) == list(P[Q.columns].columns) and set(P.columns) == set(Q.columns)
    np.testing.assert_allclose(Q.to_numpy(np.float64), P[Q.columns].to_numpy(np.float64), equal_nan=True)
    assert len(promo.pairs_of(made, over=("K", "D"))[0]) == 4 and len(promo.pairs_of({}, cands=3)[0]) == 0
    assert promo.pairs_of(made, depth=1)[1].tolist() == []


def test_the_small_tools():
    lid = np.array([0, 0, 0, 1, 1, 2])
    assert promo.best_of(np.array([0.2, 0.9, 0.9, np.nan, 0.1, np.nan]), lid).tolist() == [False, True, False, False, True, False]
    assert promo.pick([("a", 0.02, -0.001), ("b", 0.01, 0.0), ("c", 0.005, 0.01)]) == "b"      # the most gold with the silver kept
    assert promo.pick([("a", 0.02, -0.001)]) is None and promo.pick([("a", -0.01, 0.0), ("b", 0.0, 0.0)]) is None
    assert promo.pick([("a", 0.02, -0.001)], floor=-0.01) == "a"
    role = np.array(["gold", "bronze", "gold", "silver", "silver", "silver", "silver"], dtype=object)
    assert promo.weights(role, np.ones(7, bool)).tolist() == [1, 1, 1, 1, 1, 1, 1]            # never less than one each
    assert promo.weights(role[:4], np.ones(4, bool)).tolist() == [1, 1, 1, 3]                 # the silver weigh as the others together
    assert promo.weights(role, role == "silver").tolist() == [1] * 7
    y = np.array([True, False, True, False])
    assert promo.auc(y, np.array([0.9, 0.1, 0.8, 0.2])) == 1.0 and promo.auc(y, np.array([0.1, 0.9, 0.2, np.nan])) == 0.0
    assert promo.auc(np.array([True, True]), np.array([0.1, 0.2])) is None


class FakeLab:
    """Pairs worth what `gold` and `silver` say (one pair a list)."""

    def __init__(self, gold, silver):
        self.dw = {"gold": np.asarray(gold, np.float64), "silver": np.asarray(silver, np.float64)}
        self.d = self.dw["gold"]


def test_a_choice_made_blind_cannot_see_the_fold_it_is_read_on():
    fold = np.repeat([0, 1, 2], 4)
    # the setting "x" pays in the folds 0 and 1 and costs in 2; "y" pays a little everywhere; "z" pays the most and loses the silver
    x = np.tile([True, True, False, False], 3)
    y = np.tile([False, False, True, False], 3)
    z = np.tile([False, False, False, True], 3)
    gold = np.array([.02, .02, .005, .05] * 2 + [-.03, -.03, .005, .05])
    silver = np.array([0, 0, 0, -.01] * 3, np.float64)
    lab = FakeLab(gold, silver)
    opts = [("x", x), ("y", y), ("z", z)]
    take, said = promo.blind(lab, fold, [0, 1, 2], lambda k: [(key, t, t) for key, t in opts])
    assert said == {0: "y", 1: "y", 2: "x"}                 # without the fold 2 "x" looks best, and it is read where it costs
    assert take.tolist() == (y & (fold < 2) | x & (fold == 2)).tolist() and gold[take].sum() == pytest.approx(.005 * 2 - .06)
    key, took = promo.open_best(lab, opts)
    assert key == "x" and gold[took].sum() == pytest.approx(.02)             # chosen on every fold: the flattering number
    assert promo.open_best(lab, opts, floor=-1.0)[0] == "z"
    # a procedure with one setting for judging and another for reading (the fit inside the fit): the second is applied
    take, said = promo.blind(lab, fold, [0, 1, 2], lambda k: [("x", x, y)])
    assert said == {0: None, 1: None, 2: "x"} and take.tolist() == (y & (fold == 2)).tolist()
    none, said = promo.blind(lab, fold, [0, 1, 2], lambda k: [("z", z, z)])
    assert not none.any() and set(said.values()) == {None}                   # no promotion is a setting too


def grown(tmp_path, tau=0.5, cands=1, which="docs", counts=promo.COUNTS, phase1="abc", np_w=None):
    """A model that promotes the far more documented candidate, written as the measure writes it."""
    rng = np.random.default_rng(0)
    n = 600
    P = pd.DataFrame({f"{s}_{c}": rng.normal(0, 1, n) for c in promo.BASE for s in ("c", "f")})
    P["c_docs"], P["f_docs"] = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
    for c in promo.LIST:
        P[c] = rng.uniform(0, 3, n)
    y = (P["c_docs"] - P["f_docs"] > 3) & (P["c_docs"] > 6)
    cols = promo.names(which, counts)
    model = promo.grow(promo.design(P, cols), y.to_numpy(), np.ones(n), cols)
    tmp_path.mkdir(parents=True, exist_ok=True)
    model.save_model(str(tmp_path / "promo.txt"))
    (tmp_path / "promo.json").write_text(json.dumps({"features": cols, "set": which, "counts": list(counts), "tau": tau, "cands": cands, "over": ["K"],
                                                     "depth": 25, "phase1": phase1, **({} if np_w is None else {"np_w": np_w})}))
    return model


def a_list(rows):
    return pd.DataFrame(rows, columns=["smiles", "set", "final", "docs"])


def test_the_kernels_step_puts_first_what_the_model_takes(tmp_path):
    model = grown(tmp_path / "m", cands=2)
    assert promo.grow(np.zeros((3, 1), np.float32), np.array([True, True, True]), np.ones(3), ["lead"]) is None
    made = {7: a_list([("k1", "K", 0.0, 1.0), ("k2", "K", -1.0, 9.0), ("p1", "P", -2.0, 9.5), ("p2", "P", -3.0, 0.0)]),   # P's first: far more documented
            8: a_list([("k1", "K", 0.0, 8.0), ("p1", "P", -1.0, 9.0)]),                                                 # a small lead
            9: a_list([("p1", "P", 0.0, 9.0), ("k1", "K", -1.0, 0.0)]),                                                 # the first is of P
            10: a_list([("k1", "K", 0.0, 0.5), ("p1", "P", -1.0, 1.0), ("p2", "P", -2.0, 9.9)]),                         # P's second is the documented one
            11: a_list([("d1", "D", 0.0, np.nan), ("p1", "P", -1.0, 9.9)]),                                              # a first of D
            12: a_list([("k1", "K", 0.0, 0.0), ("k2", "K", -1.0, 0.0)])}                                                 # no candidate of P
    out, d = promo.apply(made, tmp_path / "m", mark="abc")
    assert [g["smiles"].tolist() for g in out.values()] == [["p1", "k1", "k2", "p2"], ["k1", "p1"], ["p1", "k1"], ["p2", "k1", "p1"], ["d1", "p1"],
                                                            ["k1", "k2"]]
    assert (d["lists"], d["with_p"], d["moved"], d["deeper"], d["cands"]) == (6, 3, 2, 1, 2) and d["chance_median"] > 0.5
    assert promo.lines(d).startswith("ZINFER after promo: 3 of 6 lists have a first of K and a candidate of P among the first places; the model")
    grown(tmp_path / "one")                                                   # P's first only: the list 10 stays
    out, d = promo.apply(made, tmp_path / "one")
    assert out[10]["smiles"].tolist() == ["k1", "p1", "p2"] and (d["moved"], d["deeper"]) == (1, 0)
    grown(tmp_path / "never", tau=1.5)
    out, d = promo.apply(made, tmp_path / "never")
    assert d["moved"] == 0 and d["chance_median"] is None and all(out[i] is made[i] for i in made) and "they went first" in promo.lines(d)
    assert model.predict(promo.design(promo.pairs_of(made)[0], promo.names("docs"))).shape == (3,)
    # what the step refuses
    with pytest.raises(ValueError, match="is of another Phase 1 than the pack's"):
        promo.apply(made, tmp_path / "m", mark="other")
    with pytest.raises(FileNotFoundError, match="no promotion in"):
        promo.apply(made, tmp_path / "nothing")
    grown(tmp_path / "all", which="all")
    with pytest.raises(ValueError, match="the promotion reads .*d_sids.* and the file's lists do not have them"):
        promo.apply(made, tmp_path / "all")
    info = json.loads((tmp_path / "m" / "promo.json").read_text())
    (tmp_path / "m" / "promo.json").write_text(json.dumps({**info, "features": ["lead"]}))
    with pytest.raises(ValueError, match="reads other columns than this code makes"):
        promo.apply(made, tmp_path / "m")


from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_measure_on_phase_1(chain, capsys):  # noqa: F811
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
                         "sids": np.where(known, 400, rng.integers(1, 4, len(d))).astype(np.int32), "pmids": np.where(known, 60, 0).astype(np.int32),
                         "syns": np.where(known, 30, rng.integers(0, 3, len(d))).astype(np.int32), "pats": rng.integers(0, 5, len(d)).astype(np.int32)})
    docs.to_parquet(tmp / "promo_docs.parquet", index=False)
    capsys.readouterr()
    res = promo.run(made, folds, tmp / "bench", tmp / "promo", tmp / "promo_docs.parquet", procs=2, rounds=20)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZPROMO")]
    assert (tmp / "promo" / "promo_lines.txt").read_text().splitlines() == said and said[-1].startswith("ZPROMO done")
    assert res["counts"] == ["d_sids", "d_pmids", "d_syns", "d_pats"] and set(res["cands"]) == {"1", "3"}
    heads = [x for x in said if x.startswith("ZPROMO == ")]
    assert [h.split(":")[0] for h in heads] == ["ZPROMO == P's first 1", "ZPROMO == P's first 3", "ZPROMO == the choice"]
    one = res["cands"]["1"]
    assert {"hand_blind", "hand_open", "hand_kernel", "blind", "open", "control_blind", "control_open", "fame"} <= set(one)
    assert set(one["open"]) == set(promo.SETS) and set(one["fame"]) == set(promo.FAME) and "fame" not in res["cands"]["3"]
    assert res["cands"]["3"]["pairs"] >= one["pairs"] == one["lists"]
    # the hand rule chosen on every fold is the lab's own best cell of the same grid: the same pairs, the same board
    a, _, kinds, _, _, _, _ = errs.candidates(made, tmp / "promo_docs.parquet", 2, None, None, None, folds, tmp / "bench")
    a = xdlab.marks(a)
    judge = rank.Judge(folds, tmp / "bench", a, 2)
    L, a, _ = errs.lists_of(a, judge, kinds, 2)
    E = xdlab.events(L, a)
    lab = xdlab.Lab(E, errs.Board(L, judge.worlds), len(L))
    cells = [lab.cell(lab.take("K", t, v)) for t in xdlab.TS for v in xdlab.POPS if not (t is None and v is None)]
    ok = [c for c in cells if c["silver"] >= promo.FLOOR]
    assert one["hand_open"]["cell"]["gold"] == pytest.approx(max(max(c["gold"] for c in ok), 0.0), abs=1e-9)
    assert one["hand_kernel"]["gold"] == pytest.approx(lab.cell(lab.take("K", 0.0, 8.0))["gold"], abs=1e-9)
    # blind never reads better than what choosing on every fold gives for the same rule
    assert one["hand_blind"]["cell"]["gold"] <= one["hand_open"]["cell"]["gold"] + 1e-9
    measure = json.loads((tmp / "promo" / "promo_measure.json").read_text())
    assert measure["worth"] == res["worth"] and measure["written"] == res["written"]
    if res["written"]:
        info = json.loads((tmp / "promo" / "promo.json").read_text())
        assert info["features"] == promo.names(info["set"], info["counts"]) and info["cands"] == res["chosen_cands"] and info["tau"] in promo.TAUS
        lists_k = {int(i): g.sort_values("final", ascending=False, kind="stable").rename(columns={"sc_z": "set_z", "sc_p": "set_p"}).head(25)
                   for i, g in a.assign(d_sids=0.0, d_pmids=0.0, d_syns=0.0, d_pats=0.0).groupby("lid")}
        _, told = promo.apply(lists_k, tmp / "promo", mark=info["phase1"])
        assert told["lists"] == len(lists_k) and told["with_p"] > 0
    else:
        assert not (tmp / "promo" / "promo.json").exists() and any("nothing was written" in x for x in said)


def test_the_weight_of_the_np_likeness_and_its_choice(chain, capsys):  # noqa: F811
    """reweigh gives the bench's own lists at the shipped weight and the lists without the NP-likeness at 0; the sweep
    measures every weight with its promotion and writes the model of the weight it chose, with that weight."""
    from casmi26.zero import rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    t = pd.read_parquet(made / "table.parquet")
    d = t[["key14", "q_mass"]].drop_duplicates("key14").sort_values("q_mass")
    docs_f = tmp / "promo_docs_np.parquet"
    pd.DataFrame({"key14": d["key14"].to_numpy(), "mass": d["q_mass"].to_numpy(np.float64), "sids": np.full(len(d), 3, np.int32),
                  "pmids": np.arange(len(d), dtype=np.int32) % 7}).to_parquet(docs_f, index=False)
    a, _, _, _, _, _, _ = errs.candidates(made, docs_f, 2, None, None, None, folds, tmp / "bench")
    same = promo.reweigh(a, promo.shipped_np())
    for c in ("final", "f_nomass", "f_nodocs", "e_np"):
        assert same[c].to_numpy() == pytest.approx(a[c].to_numpy(), abs=1e-9)
    assert promo.reweigh(a, 0.0)["final"].to_numpy() == pytest.approx(a["f_nonp"].to_numpy(), abs=1e-9)
    two = promo.reweigh(a, 2.0)
    assert two["e_np"].to_numpy() == pytest.approx(2.0 * a["e_np"].to_numpy())
    chance = two.assign(p=np.exp(two["f_nomass"])).groupby("sid")["p"].sum()                    # the set's chance is kept
    base = a.assign(p=np.exp(a["f_ranker"])).groupby("sid")["p"].sum()
    assert chance.to_numpy() == pytest.approx(base.to_numpy(), rel=1e-6)

    # the choice of a weight: blind on the other folds, ref when none gains, the silver kept
    g = {1.0: {"gold": {0: 0.0, 1: 0.0, 2: 0.0}, "silver": {0: 0.0, 1: 0.0, 2: 0.0}},
         2.0: {"gold": {0: 0.01, 1: 0.01, 2: -0.05}, "silver": {0: 0.0, 1: 0.0, 2: 0.0}},
         3.0: {"gold": {0: 0.02, 1: 0.02, 2: 0.02}, "silver": {0: -0.01, 1: 0.0, 2: 0.0}}}
    by_fold, every = promo.pick_weight(g, 1.0, [0, 1, 2])
    assert by_fold == {0: 3.0, 1: 1.0, 2: 2.0} and every == 1.0                  # 3 loses silver where the fold 0 is read on

    capsys.readouterr()
    res = promo.sweep(made, folds, tmp / "bench", tmp / "promo_np", docs_f, [2.0, 0.5], procs=2, rounds=20)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZPROMO")]
    assert (tmp / "promo_np" / "promo_lines.txt").read_text().splitlines() == said and said[-1].startswith("ZPROMO done")
    assert res["weights"] == [0.5, 1.0, 2.0] and res["ref"] == 1.0 and set(res["per"]) == {"0.5", "1.0", "2.0"}
    assert [x.split(":")[0] for x in said if x.startswith("ZPROMO np ")][:3] == ["ZPROMO np 0.5", "ZPROMO np 1", "ZPROMO np 2"]
    assert any(x.startswith("ZPROMO the NP-likeness alone:") for x in said) and any(x.startswith("ZPROMO np first, then the promotion") for x in said)
    assert res["joint_open"] in res["weights"] and set(res["joint_by_fold"].values()) <= set(res["weights"])
    one = res["per"]["1.0"]["board"]
    measure = json.loads((tmp / "promo" / "promo_measure.json").read_text()) if (tmp / "promo" / "promo_measure.json").exists() else None
    if measure is not None and measure["counts"] == res["counts"]:
        assert one["gold"] == pytest.approx(measure["board"]["gold"], abs=1e-9)
    if res["written"]:
        info = json.loads((tmp / "promo_np" / "promo.json").read_text())
        assert info["np_w"] == res["np_w"] == (res["joint_open"] if res["np_moves"] else 1.0) and info["cands"] == 3
    with pytest.raises(SystemExit, match="are above 0"):
        promo.sweep(made, folds, tmp / "bench", tmp / "promo_np0", docs_f, [0.0], procs=2, rounds=20)


def test_the_np_likeness_alone(chain):  # noqa: F811
    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    docs_f = tmp / "promo_docs_np.parquet"
    if not docs_f.exists() or not (made / "rank.json").exists():
        pytest.skip("made by test_the_weight_of_the_np_likeness_and_its_choice")
    res = promo.sweep(made, folds, tmp / "bench", tmp / "promo_np_only", docs_f, [0.5, 2.0], procs=2, rounds=20, only_np=True)
    assert res["weights"] == [0.5, 1.0, 2.0] and not res["written"] and res["alone_open"] in res["weights"]
    assert (tmp / "promo_np_only" / "promo_np_lines.txt").exists() and not (tmp / "promo_np_only" / "promo.txt").exists()
