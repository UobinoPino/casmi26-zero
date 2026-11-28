"""The gate that reads the sets, on made-up queries and on Phase 1 of the synthetic world.

What must hold: a set is summarised by its first candidate and nothing of another set; a chain that has something to
read learns it, never against its own evidence, and one that has nothing gives back the share of its sets that hold the
answer; the probabilities of the sets of a query never add to more than one; the constant gate scores here what Phase 1
wrote, the chain on noise what the constant gate scores, and no gate beats the one that knows the set; no file of
Phase 1 changes.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")

from casmi26.zero import bench, gate, rank
from test_zero_rank import chain  # noqa: F401  (the world, the lanes and the table of Phase 1)


def test_a_set_is_summarised_by_its_first_candidate():
    starts, sizes = np.array([0, 3, 4]), np.array([3, 1, 2])
    score = np.array([1.0, 3.0, 2.0, 5.0, 0.0, 0.0])
    cols = {"fp": np.array([0.1, 0.2, 0.9, 0.5, np.nan, np.nan]), "x": np.array([np.nan, 0.4, 0.3, 0.7, 0.2, 0.6])}
    s = gate.summary(score, starts, sizes, 2.0, cols)
    assert set(s) == {"top", "lead", "ptop", "lsize", "first_fp", "best_fp", "first_x", "best_x"}
    assert s["top"].tolist() == [1.5, 2.5, 0.0] and s["lead"][0] == 0.5 and np.isnan(s["lead"][1]) and s["lead"][2] == 0
    e = np.exp(np.array([0.5, 1.5, 1.0]) - 1.5)
    assert s["ptop"].tolist() == pytest.approx([e[1] / e.sum(), 1.0, 0.5]) and s["lsize"].tolist() == pytest.approx(np.log([3, 1, 2]).tolist())
    assert s["first_fp"][:2].tolist() == [0.2, 0.5] and np.isnan(s["first_fp"][2])             # of the candidate listed first
    assert s["best_fp"][:2].tolist() == [0.9, 0.5] and np.isnan(s["best_fp"][2])               # of any candidate; none has one: NaN
    assert s["first_x"].tolist() == [0.4, 0.7, 0.2] and s["best_x"].tolist() == [0.4, 0.7, 0.6]  # a tie goes to the first row
    empty = gate.summary(np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64), 1.0, cols)
    assert set(empty) == set(s) and all(len(v) == 0 for v in empty.values())
    names = ["K_top", "K_lsize", "K_first_x", "K_best_lib_best", "P_top", "D_best_d_votes", "q_mass"]
    assert gate.monotone(names, "K") == [1, 0, 1, 1, 0, 0, 0] and gate.monotone(names, "P") == [0, 0, 0, 0, 1, 0, 0]
    assert gate.monotone(names, "D") == [0] * 7                                                # how a derivative was made: no direction


def test_weights_follow_the_board():
    q = pd.DataFrame({"world": list("AABBBCCDD"), "role": ["gold", "silver", "gold", "gold", "bronze", "gold", "gold", "silver", "silver"],
                      "lives": [True] * 6 + [False] + [True] * 2})
    w = gate.weights(q, ["A", "B", "C", "D"])
    by = pd.Series(w).groupby(q["world"]).sum()
    assert w[6] == 0 and w[w > 0].mean() == pytest.approx(1.0) and w[0] / w[1] == pytest.approx(3.0) and w[2] / w[4] == pytest.approx(6.0)
    total = bench.QUOTA["A"] + bench.QUOTA["B"] + bench.QUOTA["C"] + bench.QUOTA["D"] + bench.QUOTA["E"]
    assert (by / by.sum()).to_dict() == pytest.approx({"A": bench.QUOTA["A"] / total, "B": bench.QUOTA["B"] / total, "C": bench.QUOTA["C"] / total,
                                                       "D": (bench.QUOTA["D"] + bench.QUOTA["E"]) / total})   # E's share goes to D
    w = gate.weights(pd.DataFrame({"world": list("DDEE"), "role": ["gold"] * 4, "lives": [True] * 4}), ["D", "E"])
    assert w.tolist() == pytest.approx([1.0] * 4)                                             # both on the bench: each its own


def queries(n=3000, seed=0):
    """Made-up queries: K's first column tells whether K holds the answer, P's tells it for P, D's columns say nothing."""
    rng = np.random.default_rng(seed)
    world = rng.choice(np.array(["B", "C", "D"], dtype=object), size=n, p=[0.4, 0.2, 0.4])
    q = pd.DataFrame({"mol": [f"m{i}" for i in range(n)], "world": world, "role": "gold", "fold": rng.integers(0, 5, n)})
    q["set_K"], q["set_P"], q["set_D"] = rng.random(n) < 0.95, rng.random(n) < 0.9, rng.random(n) < 0.5
    q["has_K"], q["has_P"] = q["set_K"] & (world == "B"), q["set_P"] & (world == "C")
    q["has_D"] = q["set_D"] & (world == "D") & (rng.random(n) < 0.3)
    q["weight"] = 1.0
    tell = lambda has, there: np.where(there, np.where(has, 1.0, -1.0) + rng.normal(0, 1.0, n), np.nan)   # noqa: E731
    x = np.column_stack([tell(q["has_K"], q["set_K"]), tell(q["has_P"], q["set_P"]), np.where(q["set_D"], rng.normal(size=n), np.nan),
                         rng.normal(size=n)]).astype(np.float32)
    return q, x, ["K_top", "P_top", "D_top", "q_mass"]


def test_the_chain_learns_what_there_is_and_no_more():
    q, x, names = queries()
    kinds = ("K", "P", "D")
    p, info, models = gate.chain(q, x, names, kinds, procs=1, final=True)
    assert info["K"]["by"] == info["P"]["by"] == "model" and info["K"]["auc"] > 0.85 and info["P"]["auc"] > 0.8
    assert info["K"]["loss"] < info["K"]["loss_constant"] - 0.1 and set(models) == {"K", "P"} and info["K"]["final_rounds"] > 5
    assert info["D"]["by"] == "share" and abs(info["D"]["auc"] - 0.5) < 0.08 and "gain" not in info["D"]   # nothing to read: the share stands for it
    there = q["set_D"].to_numpy()
    assert (p["D"][~there] == 0).all() and (p["K"][~q["set_K"].to_numpy()] == 0).all()        # no set, no chance
    free = ~q["has_K"].to_numpy() & ~q["has_P"].to_numpy() & there
    for f in range(5):                                                                         # the share of the other folds' sets
        rows, others = there & (q["fold"] == f).to_numpy(), free & (q["fold"] != f).to_numpy()
        assert np.allclose(p["D"][rows], q["has_D"].to_numpy()[others].mean())
    assert info["K"]["queries"] == int(q["set_K"].sum()) and info["P"]["queries"] == int((q["set_P"] & ~q["has_K"]).sum())
    assert info["D"]["queries"] == int(free.sum()) and info["D"]["hold_the_answer"] == int(q["has_D"].sum())
    grid = np.full((50, 4), np.nan, np.float32)
    grid[:, 0] = np.linspace(-4, 4, 50)
    assert (np.diff(models["K"].predict(grid)) >= -1e-9).all()                                 # more of K's evidence never speaks against K
    grid[:, 0], grid[:, 1] = 0.0, np.linspace(-4, 4, 50)
    assert (np.diff(models["P"].predict(grid)) >= -1e-9).all()

    post = gate.posterior(p, kinds)
    assert (post["K"] == p["K"]).all() and np.allclose(post["P"], (1 - p["K"]) * p["P"])
    assert np.allclose(post["D"], (1 - p["K"]) * (1 - p["P"]) * p["D"] * rank.DISCOUNT)
    assert (post["K"] + post["P"] + post["D"] / rank.DISCOUNT <= 1 + 1e-9).all()
    told = gate.posterior({"K": np.array([0.5]), "P": np.array([0.5]), "D": np.array([0.5])}, kinds)
    assert [float(told[k][0]) for k in kinds] == pytest.approx([0.5, 0.25, 0.125 * rank.DISCOUNT])
    priors = {"K": 0.49, "P": 0.1, "D": 0.01}
    for kind in kinds:
        has = post[kind] > 0
        assert np.allclose(gate.blend(post, priors, 1.0)[kind], post[kind]) and np.allclose(gate.blend(post, priors, 0.0)[kind][has], priors[kind])
        assert np.allclose(gate.blend(post, priors, 0.5)[kind], np.sqrt(priors[kind] * post[kind])) and (gate.blend(post, priors, 0.0)[kind][~has] == 0).all()
    # the same queries with noise for columns: every model is left for its share, and without the guard it is kept and told so
    noise = np.random.default_rng(1).normal(size=(len(q), 3)).astype(np.float32)
    flat, info, models = gate.chain(q, noise, ["n0", "n1", "n2"], kinds, rounds=20, procs=1, final=True)
    assert {i["by"] for i in info.values()} == {"share"} and not models and flat["K"][q["set_K"].to_numpy()].std() < 0.02
    kept, info, _ = gate.chain(q, noise, ["n0", "n1", "n2"], kinds, rounds=20, procs=1, guard=False)
    assert {i["by"] for i in info.values()} == {"model"} and kept["K"][q["set_K"].to_numpy()].std() > flat["K"][q["set_K"].to_numpy()].std()


def _sums(folder) -> dict:
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def test_the_lab_on_phase_1(chain, capsys):  # noqa: F811
    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    before = _sums(made)
    capsys.readouterr()
    out = tmp / "gate"
    (out).mkdir()
    (out / "gate_main_columns_D.txt").write_text("of an earlier run")                          # this list has no set D
    (out / "gate_main_rankers_P.txt").write_text("of an earlier run")
    res = gate.run(made, folds, tmp / "bench", out, procs=2, rounds=30)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZGATE")]
    assert _sums(made) == before                                                               # Phase 1 is read, never written
    assert set(res["lists"]) == {"main"} and res["worlds"] == ["A", "B", "C", "D"] and res["strengths"] == [1.0, 0.5]
    main = res["lists"]["main"]
    v, c = main["variants"], main["changes"]
    assert set(v) == {"constant (phase 1)", "by the columns", "by the columns, half", "by the rankers", "by the rankers, half", "control (noise)",
                      "knows the set"} and set(c) == set(v) - {"constant (phase 1)"}
    report = json.loads((made / "rank.json").read_text())
    wrote = report["variants"][main["check"]["variant"]]["board"]         # (the temperatures of rank.json have three decimals: a near tie may turn)
    assert main["check"]["same"] and main["check"]["phase1"] == wrote and all(abs(main["check"]["here"][r] - x) <= 5e-4 for r, x in wrote.items())
    ceiling = report["headroom"]["oracle"]["K and P"]["every"]            # the ceiling Phase 1 printed
    assert abs(c["knows the set"]["every"]["board"] - ceiling["board"]) < 2e-3 and c["knows the set"]["every"]["worlds"].keys() == ceiling["worlds"].keys()
    board = lambda name, role="every": v[name]["board"][role]   # noqa: E731
    assert all(board("knows the set") >= board(name) - 1e-9 for name in v) and board("knows the set") > board("constant (phase 1)") + 0.01
    assert abs(c["control (noise)"]["every"]["board"]) < 0.02                                  # nothing to read: about the constants
    blind = main["chains"]["noise"]["sets"]
    assert all(abs(i["auc"] - 0.5) < 0.15 and i["by"] == "model" for i in blind.values())      # and it tells nothing of the sets
    ins = main["inside"]
    assert set(ins) == {"K", "P"} and all(0 < i["second"]["right"] < i["first"]["right"] <= 1 and 0 < i["second"]["says"] < i["first"]["says"] < 1
                                          for i in ins.values())
    assert ins["K"]["sets"] == int(rank.Sets(chain["table"], "K").use.sum()) and ins["K"]["first"]["right"] + ins["K"]["second"]["right"] <= 1 + 1e-9
    assert set(main["tilts"]) == {"0.5", "2", "4"}
    assert main["tilts"]["4"]["every"]["worlds"]["C"] >= main["tilts"]["2"]["every"]["worlds"]["C"] - 0.01 >= -0.011   # more for PubChem: more in world C
    assert main["tilts"]["0.5"]["every"]["worlds"]["B"] >= -1e-9 >= main["tilts"]["4"]["every"]["worlds"]["B"] - 1e-9     # and less in world B
    assert all(x >= -1e-9 for x in c["knows the set"]["every"]["worlds"].values())
    assert all(n == 0 for leak in res["leaks"].values() for n in leak.values()) and len(res["leaks"]) == len(v)
    assert all(d["worlds"]["D"] == 0 for by_role in c.values() for d in by_role.values())      # no set of this table holds a new molecule
    for by in ("columns", "rankers"):
        info, names = main["chains"][by]["sets"], main["chains"][by]["features"]
        assert set(info) == {"K", "P"} and info["K"]["by"] == "model" and info["K"]["auc"] > 0.7 and info["K"]["loss"] < info["K"]["loss_constant"]
        assert 0 < info["P"]["queries"] < info["K"]["queries"] <= main["counted"] <= main["queries"]   # P is asked where K does not hold it
        assert {n for n in names if n.startswith("K_")} >= {"K_top", "K_lead", "K_ptop", "K_lsize", "K_first_fp", "K_best_lib_best"}
        assert not any(n.startswith("P_") and "lib" in n for n in names) and names[-4:] == gate.ABOUT
        assert not {"n_known", "n_pub", "K_g_n"} & set(names)                                  # nothing counts the databases around the query
        import lightgbm as lgb

        model = lgb.Booster(model_file=str(out / f"gate_main_{by}_K.txt"))
        assert model.feature_name() == names and model.num_trees() == info["K"]["final_rounds"] == 30
        assert (out / f"gate_main_{by}_P.txt").exists() == (info["P"]["by"] == "model")        # an earlier run's model does not stay
    assert not (out / "gate_main_columns_D.txt").exists()
    # in this world the library tells the queries it holds, and the gate may then let PubChem pass the known structures elsewhere
    assert c["by the rankers"]["every"]["worlds"]["C"] > 0 and c["by the rankers"]["every"]["worlds"]["A"] >= -0.01
    half, full = c["by the rankers, half"]["every"]["worlds"], c["by the rankers"]["every"]["worlds"]
    assert abs(half["C"]) <= abs(full["C"]) + 0.02                                             # half the strength moves the lists less
    saved = json.loads((out / "gate.json").read_text())
    assert saved["lists"]["main"]["variants"].keys() == v.keys() and saved["lists"]["main"]["priors"] == report["kaggle"]["priors"]
    assert sum(x.startswith("ZGATE main: ") for x in said) == len(v) and sum("in short" in x for x in said) == 1
    assert sum(x.startswith("ZGATE main, inside a set that holds the answer") for x in said) == 1
    assert sum(x.startswith("ZGATE main, the constants with PubChem's share x0.5 / x2 / x4") for x in said) == 1
    assert any(x.startswith("ZGATE main, checks: the constant gate scores") and "NOT THE SAME" not in x for x in said)
    assert any(x.startswith("ZGATE leaks (must be 0): 0") for x in said) and said[-1].startswith("ZGATE json ")

    # ---- files that are not of one run of Phase 1 are refused
    other = tmp / "rank_other"
    other.mkdir()
    for name in ("table.parquet", "rank.json"):
        (other / name).write_bytes((made / name).read_bytes())
    with pytest.raises(SystemExit, match="ZGATE FAILED: no oof.parquet"):
        gate.read(other)
    oof = pd.read_parquet(made / "oof.parquet")
    oof.iloc[::-1].to_parquet(other / "oof.parquet", index=False)
    with pytest.raises(SystemExit, match="do not hold the same candidates"):
        gate.read(other)
    only_k = pd.read_parquet(made / "table.parquet")
    only_k[only_k["set"] == "K"].to_parquet(other / "table.parquet", index=False)
    oof[oof["set"] == "K"].to_parquet(other / "oof.parquet", index=False)
    with pytest.raises(SystemExit, match="ZGATE FAILED: the table of .* has not both the sets K and P"):
        gate.run(other, folds, tmp / "bench", tmp / "gate_other", procs=2, rounds=10)
    t, report2, sets, scores = gate.read(made)
    assert set(sets) == {"K", "P"} and len(scores["K"]["ranker"]) == len(sets["K"].t) and report2["kaggle"]["K"]["by"] == "ranker"
    assert _sums(made) == before
