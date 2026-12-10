"""casmi26.zero.stack: the second stage over the finished list's first places."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import after, stack
from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def a_frame() -> pd.DataFrame:
    return pd.DataFrame({"li": [3, 3, 3, 7, 7], "final": np.log([0.5, 0.3, 0.1, 0.6, 0.2]), "set": ["K", "P", "P", "P", "K"],
                         "formula": ["C2H6O", "C2H6O", "C3H8O", None, None], "lib_best": [0.9, np.nan, 0.2, np.nan, np.nan], "fp": [1.0, 3.0, 2.0, 0.5, 0.5],
                         "sc": [2.0, 4.0, 0.0, 1.0, 1.0], "set_place": [1, 7, 30, 1, 2]})


def test_the_columns_of_a_candidate():
    x = pd.DataFrame(stack.features(a_frame()), columns=stack.names())
    assert len(stack.names()) == len(set(stack.names())) == 15 + 2 * len(stack.COLS)
    assert x["place"].tolist() == [1, 2, 3, 1, 2] and np.allclose(x["gap"], np.log([1, 0.6, 0.2, 1, 1 / 3]), atol=1e-6)
    assert np.allclose(x["share"], [5 / 9, 3 / 9, 1 / 9, 0.75, 0.25], atol=1e-6) and np.allclose(x["first_share"], [5 / 9] * 3 + [0.75] * 2, atol=1e-6)
    assert np.allclose(x["lead"], [np.log(5 / 3)] * 3 + [np.log(3)] * 2, atol=1e-6)
    assert x["same_set"].tolist() == [1, 0, 0, 1, 0] and x["same_formula"].tolist() == [1, 1, 0, 0, 0] and x["of_formula"][:3].tolist() == [2, 2, 1] and np.isnan(x["of_formula"][3:]).all()
    assert x["inset"].tolist() == [1, 1, 2, 1, 1] and x["is_K"].tolist() == [1, 0, 0, 0, 1] and x["first_P"].tolist() == [0, 0, 0, 1, 1]
    assert np.allclose(x["fp_z"][:3], (np.array([1.0, 3.0, 2.0]) - 2.0) / np.std([1.0, 3.0, 2.0]), atol=1e-5) and x["fp_z"][3:].tolist() == [0.0, 0.0]
    assert np.isnan(x["lib_best_z"][1]) and np.isnan(x["emb"]).all() and np.isnan(x["emb_z"]).all()      # a column the table lacks says nothing
    # the ranker's word of the candidate's own set: next to the list's columns, in the sets that read it
    assert stack.names("ranker") == stack.names() + ["sc", "sc_z", "set_place"] and stack.names("chance") == stack.names("ranker") + ["f_ranker"]
    assert set(stack.CHOSEN_AMONG) < set(stack.SETS) and "chance" not in stack.CHOSEN_AMONG
    r = pd.DataFrame(stack.features(a_frame(), stack.names("chance")), columns=stack.names("chance"))
    assert r[stack.names()].equals(x) and r["sc"].tolist() == [2, 4, 0, 1, 1] and r["set_place"].tolist() == [1, 7, 30, 1, 2] and np.isnan(r["f_ranker"]).all()
    assert np.allclose(r["sc_z"][:3], (np.array([2.0, 4.0, 0.0]) - 2.0) / np.std([2.0, 4.0, 0.0]), atol=1e-5)


def test_the_order_and_what_the_first_is_raised_by():
    g = np.array([3, 3, 3, 7, 7])
    pred = np.array([0.0, 0.8, 0.9, 1.0, 5.0])
    assert stack.ordered(pred, g).tolist() == [2, 1, 0, 1, 0]
    assert stack.ordered(pred, g, bonus=0.85).tolist() == [1, 2, 0, 1, 0]                  # the first passed by the one that beats it by the bonus
    assert stack.ordered(pred, g, bonus=1.0).tolist() == [0, 2, 1, 1, 0]
    assert stack.ordered(pred, g, bonus=4.5).tolist() == [0, 2, 1, 0, 1]
    assert stack.ordered(pred, g, touch=np.array([False] * 3 + [True] * 2)).tolist() == [0, 1, 2, 1, 0]
    assert stack.ordered(np.array([1.0, 1.0, np.nan]), np.array([1, 1, 1])).tolist() == [0, 1, 2]     # ties and blanks keep their places


def test_the_fit_on_the_bench_and_the_kernels_step(chain, capsys, tmp_path):  # noqa: F811
    from casmi26.zero import gate, rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    capsys.readouterr()
    res = stack.fit(made, folds, tmp / "bench", tmp_path / "stack", procs=2, chain=("rankers", 1.0), rounds=30)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZSTACK")]
    measured = [n for n in stack.SETS if n != "docs"]                      # no documentation's table here: the set docs is left out
    assert list(res["sets"]) == measured and len(res["grid"]) == 2 * len(stack.BONUSES) and not res["gate"]["docs"]
    assert sum("made first" in x for x in said) == len(measured) * len(res["grid"]) and sum("its best (the most gold with the silver at" in x for x in said) == len(measured)
    for name, grid in res["sets"].items():
        for cell in grid.values():
            assert cell["set"] == name
            for r in stack.READ:
                c = cell[r]
                assert c["costs"] <= 0 <= c["gains"] and abs(c["gains"] + c["costs"] - c["change"]) < 2e-4
                assert abs(c["paid"] - (stack.GAIN * c["gains"] + stack.COST * c["costs"])) < 2e-4
    every = [res["grid"][f"every {b:g}"] for b in stack.BONUSES]
    assert all(a["lost_first"] >= b["lost_first"] for a, b in zip(every, every[1:]))            # a surer stack takes the first place from fewer answers
    assert res["chosen"]["set"] in stack.CHOSEN_AMONG and res["grid"] is res["sets"][res["chosen"]["set"]]       # `chance` is measured, not chosen
    every = [c for n in stack.CHOSEN_AMONG if n in res["sets"] for c in res["sets"][n].values()]
    assert res["chosen"] == stack.choose(every) and said[-1].startswith("ZSTACK written")
    ok = [c for c in every if c["silver"]["change"] >= stack.SILVER_FLOOR]
    if ok:                                                                  # the most gold that does not lose on the silver
        assert res["chosen"]["silver"]["change"] >= stack.SILVER_FLOOR and res["chosen"]["gold"]["change"] == max(c["gold"]["change"] for c in ok)
    good = res["chosen"]["gold"]["change"] > 0 and res["chosen"]["silver"]["change"] >= stack.SILVER_FLOOR
    assert sum(x.startswith("ZSTACK verdict: ") for x in said) == 1 and ("NO setting gains" in "".join(said)) == (not good)
    with pytest.raises(SystemExit, match="--set docs reads the documentation"):
        stack.fit(made, folds, tmp / "bench", tmp_path / "nodocs", procs=2, chain=("rankers", 1.0), rounds=30, which="docs")
    use = json.loads((tmp_path / "stack" / "stack.json").read_text())
    assert use["set"] == res["chosen"]["set"] and use["features"] == stack.names(use["set"]) and use["phase1"] == gate.mark(json.loads((made / "rank.json").read_text()))
    assert use["bonus"] == res["chosen"]["bonus"] and use["gate"] == {"by": "rankers", "strength": 1.0} and (tmp_path / "stack" / "stack.txt").exists()

    # the kernel's step on the same lists: the model's order, the first raised by the bonus
    f, L, _, now, _, _ = stack.bench_lists(made, folds, tmp / "bench", procs=2, chain=("rankers", 1.0))
    assert all(np.isfinite(f[c].to_numpy(np.float64)).all() for c in stack.OWN) and (f["set_place"] >= 1).all()      # the bench's lists carry the ranker's word
    by_place = f.sort_values(["li", "set", "set_place"], kind="stable")
    assert (f["f_ranker"] <= 1e-9).all() and (by_place.groupby(["li", "set"])["sc"].diff().dropna() <= 1e-9).all()   # a better place in its set: no lower score
    lists = {int(i): g.drop(columns=["li"]).reset_index(drop=True) for i, g in f.groupby("li", sort=True)}
    model, info = stack.load(tmp_path / "stack")
    out, did = stack.rerank(lists, tmp_path / "stack", mark=use["phase1"], procs=1)
    want = stack.ordered(model.predict(stack.features(f, info["features"])), f["li"].to_numpy(), info["bonus"],
                         np.repeat(~((f.groupby("li")["lib_best"].max().to_numpy() >= stack.STRONG) & info["skip_strong"]), f.groupby("li").size().to_numpy()))
    for i, g in f.groupby("li", sort=True):
        order = np.empty(len(g), np.int64)
        order[want[g.index.to_numpy()]] = np.arange(len(g))
        assert out[int(i)]["metric_key"].tolist() == g["metric_key"].to_numpy()[order].tolist()
    assert did["lists"] == len(lists) and did["changed"] == sum(out[i]["metric_key"].tolist() != lists[i]["metric_key"].tolist() for i in lists)
    assert did["firsts_changed"] == sum(out[i]["metric_key"].iloc[0] != lists[i]["metric_key"].iloc[0] for i in lists) and did["changed"] > 0
    assert all(sorted(out[i]["metric_key"]) == sorted(lists[i]["metric_key"]) for i in lists)       # no structure added, none taken
    assert stack.lines(did).startswith(f"ZINFER after stack: the first {stack.DEPTH} places of") and f"the columns of the set {use['set']};" in stack.lines(did)

    # through casmi26.zero.after: the pack's own stack; a pack of another Phase 1 refuses it and the lists stay
    pack = tmp_path / "pack"
    pack.mkdir()
    for name in ("stack.txt", "stack.json"):
        shutil.copyfile(tmp_path / "stack" / name, pack / name)
    shutil.copyfile(made / "rank.json", pack / "rank.json")
    got, told = after.apply("stack", lists, None, pack, [], 0)
    assert told["stack"]["changed"] == did["changed"] and all(got[i]["metric_key"].tolist() == out[i]["metric_key"].tolist() for i in lists)
    assert told["firsts_changed"] == did["firsts_changed"] and any(x.startswith("ZINFER after stack: the first") for x in after.lines(told))
    other = json.loads((made / "rank.json").read_text())
    other["rounds"] = {"changed": 1}
    (pack / "rank.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="another Phase 1"):
        after.apply("stack", lists, None, pack, [], 0)
    broke = []
    got, told = after.apply("stack", lists, None, pack, [], 0, on_error=lambda step, err: broke.append(step))
    assert broke == ["stack"] and told["failed_steps"] == ["stack"] and all(got[i]["metric_key"].tolist() == lists[i]["metric_key"].tolist() for i in lists)
    assert any("ZINFER after stack: FAILED" in x for x in after.lines(told))
    with pytest.raises(FileNotFoundError, match="no stack in"):
        stack.load(tmp_path / "nothing")
    # the set by name: `chance` is written when asked for, and lists without the ranker's word are refused whatever it weighs
    capsys.readouterr()
    named = stack.fit(made, folds, tmp / "bench", tmp_path / "chance", procs=2, chain=("rankers", 1.0), rounds=10, which="chance")
    assert named["chosen"]["set"] == "chance" and "of the set chance" in capsys.readouterr().out
    assert json.loads((tmp_path / "chance" / "stack.json").read_text())["features"] == stack.names("chance")
    got, did2 = stack.rerank(lists, tmp_path / "chance")
    assert did2["set"] == "chance" and all(sorted(got[i]["metric_key"]) == sorted(lists[i]["metric_key"]) for i in lists)
    for c in stack.OWN:
        with pytest.raises(ValueError, match="writes the ranker's word only for the step stack"):
            stack.rerank({i: g.drop(columns=[c]) for i, g in lists.items()}, tmp_path / "chance")
    # the set docs: the documentation and the NP-likeness as they are; a file's lists without them are refused
    assert stack.names("docs") == stack.names("ranker") + ["docs", "docs_z", "np", "np_z"] and "docs" in stack.CHOSEN_AMONG
    assert np.isfinite(f["np"].to_numpy(np.float64)).mean() > 0.5                     # the bench's lists carry the NP-likeness
    rng_d = np.random.default_rng(3)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from casmi26.zero import docs as zdocs
    pc = pd.read_parquet(chain["w"]["pubchem"], columns=["key14", "mass"]).drop_duplicates("key14").sort_values("mass", kind="stable").iloc[::2]
    table_d = tmp_path / "docs.parquet"                                     # every other structure of PubChem is documented
    pq.write_table(pa.table({"key14": pc["key14"].to_numpy(dtype=object), "mass": pc["mass"].to_numpy(np.float64),
                             "sids": rng_d.integers(2, 60, len(pc)).astype(np.int32), "pmids": rng_d.integers(0, 40, len(pc)).astype(np.int32)},
                            schema=zdocs.SCHEMA), table_d, row_group_size=64)
    capsys.readouterr()
    dd = stack.fit(made, folds, tmp / "bench", tmp_path / "docs", docs=table_d, procs=2, chain=("rankers", 1.0), rounds=10)
    assert list(dd["sets"]) == list(stack.SETS) and dd["gate"]["docs"] and "[docs  ]" in capsys.readouterr().out   # with the table every set is measured
    dd = stack.fit(made, folds, tmp / "bench", tmp_path / "docs", docs=table_d, procs=2, chain=("rankers", 1.0), rounds=10, which="docs")
    assert dd["chosen"]["set"] == "docs" and json.loads((tmp_path / "docs" / "stack.json").read_text())["features"] == stack.names("docs")
    rng = np.random.default_rng(1)
    full = {i: g.assign(docs=rng.uniform(0, 5, len(g))) for i, g in lists.items()}
    got, did3 = stack.rerank(full, tmp_path / "docs")
    assert did3["set"] == "docs" and all(sorted(got[i]["metric_key"]) == sorted(full[i]["metric_key"]) for i in full)
    for c in stack.EVID:
        with pytest.raises(ValueError, match="come with --docs and --np"):
            stack.rerank({i: g.drop(columns=[c]) for i, g in full.items()}, tmp_path / "docs")
    with pytest.raises(SystemExit, match="--set is one of"):
        stack.fit(made, folds, tmp / "bench", tmp_path / "odd", which="every")
    # a file whose table lacks a column the model leans on is refused
    if any(max(use["gain"].get(c, 0), use["gain"].get(f"{c}_z", 0)) >= stack.NEEDED for c in stack.COLS):
        lean = max(stack.COLS, key=lambda c: max(use["gain"].get(c, 0), use["gain"].get(f"{c}_z", 0)))
        with pytest.raises(ValueError, match="do not have them"):
            stack.rerank({i: g.drop(columns=[lean]) for i, g in lists.items()}, tmp_path / "stack")
