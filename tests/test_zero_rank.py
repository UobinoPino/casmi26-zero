"""Phase 1 on the synthetic world: the library's evidence, the evidence table, the rankers and the gate.

What must hold: a molecule finds its own spectra only in world A and never the library that plays the query; no column
tells where a candidate comes from; the listwise loss gives honest probabilities; the harness scores chance on noise;
and with a mediocre encoder the library puts the answer first where the library holds it. With lane 4, the derivatives
are a third set that leaves the other two as they were, wins only in the world without a database answer and costs
nothing it is not charged for.
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")

from casmi26.zero import bench, encdata, lane4, lanes, libev, rank, table
from casmi26.zero import fp as zfp
from casmi26.zero.encoder import Data
import test_zero_encoder
from test_zero_encoder import world

# few building blocks, so that most molecules have isomers and a mass window holds several candidates
FEW = {"STARTS": ["c1ccccc1", "Oc1ccc(cc1)", "CC", "OC(=O)C", "NC", "C1CCCCC1"],
       "MIDDLES": ["C", "CC", "O", "CO", "OC", "C(C)", "C(O)", "N(C)", "NC", "CCC", "C(N)", "C(=O)"],
       "ENDS": ["c1ccccc1", "c1ccc(O)cc1", "C(=O)O", "CO", "N", "C1CCCCC1", "C(C)C", "N(C)C", "c1ccc(C)cc1", "C(N)=O"]}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """The world, the encoder's cache, the lanes of an encoder that reads half of the structure, and Phase 1 on them."""
    tmp = tmp_path_factory.mktemp("phase1")
    with pytest.MonkeyPatch.context() as patch:
        for name, parts in FEW.items():
            patch.setattr(test_zero_encoder, name, parts)
        w = world(tmp, n=700, extra=200, bronze=90)
    cache = tmp / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"])
    panel = bench.load_panel(w["folds"])
    rng = np.random.default_rng(0)
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 0.12 + rng.normal(0, 1.0, (len(panel), zfp.NBITS))     # a noisy reading of the structure
    pred = tmp / "panel_pred_fold.npz"
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str), z=z.astype(np.float16),
             e=np.zeros((len(panel), 8), np.float16), mass=panel.frame["mass"].to_numpy())
    lanes.run(w["folds"], pred, tmp / "bench", coconut=w["coconut"], pubchem=w["pubchem"], worlds=("B", "C", "D"))
    info = libev.run(cache, w["folds"], tmp / "bench", tmp / "rank", procs=2)
    t = table.build(w["folds"], tmp / "bench", tmp / "rank", cache, tmp / "rank")
    return {"w": w, "tmp": tmp, "cache": cache, "panel": panel, "lib": info, "table": t}


def test_a_molecule_finds_itself_only_in_world_a_and_never_its_query(chain):
    data = Data(chain["cache"])
    lib = libev.Library(data)
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    names = np.array(data.meta["libs"], dtype=object)
    ev = pd.read_parquet(chain["tmp"] / "rank" / "lib_rows.parquet")
    own = ev[ev["own"]]
    role = dict(zip(chain["panel"].frame["mol"], chain["panel"].frame["role"]))
    assert len(own) > 10 and (own["mol"] == own["cand"]).all() and not (ev.loc[~ev["own"], "mol"] == ev.loc[~ev["own"], "cand"]).any()
    assert {role[m] for m in own["mol"]} <= {"gold", "bronze"} and "gold" in {role[m] for m in own["mol"]}   # silver: only Enveda measured it
    for m in chain["panel"].frame["mol"]:
        i = index[m]
        q = data.query_rows(i, 8)
        kept = lib.own(i, q)
        assert not np.isin(data.row_lib[kept], data.row_lib[q]).any()                                # never the library that plays the query
        if np.isin(names[data.row_lib[q]], libev.ENVEDA_LIBS).any():
            assert not np.isin(names[data.row_lib[kept]], libev.ENVEDA_LIBS).any()                   # nor Enveda's other library
        else:
            assert not np.isin(data.row_inst[kept], data.row_inst[q]).any()                          # a public query: another instrument family
        assert (m in set(own["mol"])) <= (len(kept) > 0)
    assert ev[["lib_best", "lib_mean"]].notna().all().all() and (ev["lib_best"] >= ev["lib_mean"] - 1e-6).all() and ev["lib_best"].between(0, 1).all()
    assert (ev["lib_n"] >= 1).all() and (ev["lib_n"] <= libev.CAP).all()
    assert own["lib_best"].median() > ev.loc[~ev["own"], "lib_best"].median() + 0.2                  # its own spectra look like the query
    assert all(line.startswith("ZLIB") for line in libev.lines(chain["lib"]))


def test_a_copy_of_the_query_is_not_a_second_measurement(chain):
    data = Data(chain["cache"])
    lib = libev.Library(data, cap=3)
    mol = int(np.argmax(np.diff(data.mol_off)))                                                      # the molecule with the most spectra
    rows = data.rows_of(mol)
    q = lib.query(rows[:4])
    ev, copies = lib.evidence(q, [rows[:4], rows[4:], rows[:0]])
    assert copies == 4 and 0.3 < ev[0, 0] < libev.COPY and np.isnan(ev[2]).all()                     # itself left out, the others compared
    picked = lib.pick(rows, q)
    assert len(picked) == 3 and np.isin(picked, rows).all() and len(set(picked)) == 3
    wanted = np.isin(data.row_adduct[rows], q.adduct) & np.isin(lib.row_pol[rows], q.pol)
    assert np.isin(data.row_adduct[picked], q.adduct).sum() == min(3, int(wanted.sum()))             # the query's adducts first
    pos = rows[lib.row_pol[rows] == 1]
    q = lib.query(pos[:2])
    assert np.isfinite(lib.evidence(q, [pos[2:]])[0][0, 0])
    other = libev.Query(q.spectra, q.adduct, -q.pol, q.inst)                                         # the other polarity: nothing to compare
    assert np.isnan(lib.evidence(other, [pos[2:]])[0]).all() and len(lib.pick(pos, other)) == 0


def test_columns_compare_a_candidate_with_the_others_of_its_set():
    gid = np.array([0, 0, 0, 1, 2, 2])
    fp = np.array([1.0, 3.0, 2.0, 5.0, 0.0, 0.0])
    emb = np.array([0.1, 0.2, np.nan, 0.5, 0.3, 0.1])
    lib = {"lib_best": np.array([0.2, np.nan, 0.9, np.nan, np.nan, 0.4]), "lib_mean": np.zeros(6), "lib_same": np.full(6, np.nan)}
    r = table.relative(gid, fp, emb, {"fp": 2.0, "emb": 10.0}, lib)
    assert set(r) == set(table.ENC) | set(table.LIB) | {"g_n"} and all(v.dtype == np.float32 and len(v) == 6 for v in r.values())
    assert r["logit"][:2].tolist() == pytest.approx([3.0, 8.0]) and np.isnan(r["logit"][2])
    assert r["fp_gap"].tolist() == [-2, 0, -1, 0, 0, 0] and np.exp(r["fp_lr"]).round(3).tolist() == [3, 1, 2, 1, 1, 2]
    assert r["fp_z"][:3].tolist() == pytest.approx([-1.2247, 1.2247, 0.0], abs=1e-3) and r["fp_z"][3] == 0
    assert r["emb_z"][:2].tolist() == pytest.approx([-1, 1], abs=1e-4) and np.isnan(r["emb_z"][2]) and np.isnan(r["emb_lr"][2])
    assert r["g_n"].tolist() == pytest.approx(np.log([3, 3, 3, 1, 2, 2]).tolist())
    assert r["lib_top"][:3].tolist() == pytest.approx([0.9] * 3) and np.isnan(r["lib_top"][3]) and r["lib_top"][4:].tolist() == pytest.approx([0.4] * 2)
    assert r["lib_gap"][0] == pytest.approx(0.2 - 0.9) and r["lib_gap"][2] == pytest.approx(0.9 - 0.2) and r["lib_gap"][5] == pytest.approx(0.4)
    assert np.isnan(r["lib_gap"][[1, 3, 4]]).all() and np.exp(r["lib_lr"][[0, 2, 5]]).round(3).tolist() == [2, 1, 1]
    assert table.monotone(["fp", "fp_lr", "g_n", "lib_best", "lib_top"]) == [1, -1, 0, 1, 0]
    assert not set(table.FEATURES["K"]) & {"lane", "set", "in2", "in3", "lib_n", "n_spec", "libs"}   # nothing says where it comes from
    assert not set(table.FEATURES["P"]) & set(table.LIB)


def test_table_keeps_the_sets_apart_and_the_worlds_honest(chain):
    t, panel = chain["table"], chain["panel"]
    info = t.attrs["info"]
    assert set(t["world"]) == {"A", "B", "C", "D"} and set(t["set"]) == {"K", "P"} and not t.duplicated(["mol", "world", "set", "key14"]).any()
    both = t.groupby(["mol", "world", "key14"])["set"].nunique()
    assert (both == 1).all()                                                                         # P leaves out what K holds
    held = {name: d["hold_the_answer"] for name, d in info["sets"].items()}
    n = len(panel)
    assert held["BK"] >= n - 2 and held["CP"] >= n - 2 and held["AK"] == info["sets"]["AK"]["sets"] > 10
    assert held["BP"] == held["CK"] == held["DK"] == held["DP"] == held.get("AP", 0) == 0
    answer = t[t["y"]]
    assert answer.loc[answer["world"] != "A", "lib_best"].isna().all()                              # of itself: nothing, from world B on
    assert answer.loc[answer["world"] == "A", "lib_best"].notna().all()
    a, b = (t[(t["world"] == w) & t["mol"].isin(set(t.loc[t["world"] == "A", "mol"]))].sort_values(["mol", "set", "key14"]) for w in "AB")
    same = [c for c in table.FEATURES["K"] if c not in table.LIB]
    assert len(a) == len(b) and np.allclose(a[same].to_numpy(), b[same].to_numpy(), equal_nan=True)   # world A is B plus its own spectra
    rival = ~a["y"].to_numpy()
    assert np.allclose(a.loc[rival, "lib_best"], b.loc[rival, "lib_best"], equal_nan=True)
    assert t.loc[t["set"] == "P", table.LIB].isna().all().all() and t.loc[t["set"] == "K", "lib_best"].notna().mean() > 0.3
    starts, sizes = table.groups(t["gid"].to_numpy())
    assert (t["gid"].to_numpy()[starts] == np.arange(len(starts))).all() and (np.exp(t["g_n"].to_numpy()[starts]).round() == sizes).all()
    assert (t.groupby("gid")["key14"].apply(lambda s: s.is_monotonic_increasing)).all()              # the order inside a set says nothing
    assert info["world_a"]["silver"]["in_world_a"] == 0 < info["world_a"]["gold"]["in_world_a"] and info["slipped"] == {}
    assert info["query_mass_error_ppm"]["gold"]["under_0.01"] == 1.0                                # this test's queries carry the exact mass
    assert all(line.startswith("ZTABLE") for line in table.lines(info))


def test_listwise_loss_gives_honest_probabilities():
    starts, sizes = np.array([0, 3]), np.array([3, 2])
    s = np.array([0.0, np.log(2.0), np.log(3.0), 5.0, 5.0])
    p = rank.softmax(s, starts, sizes)
    assert p.tolist() == pytest.approx([1 / 6, 2 / 6, 3 / 6, 0.5, 0.5])
    y = np.array([0, 0, 1.0, 1.0, 0])
    assert rank.nll(s, y, starts, sizes) == pytest.approx(-(np.log(0.5) + np.log(0.5)) / 2)
    assert rank.nll(s, np.array([0, 1.0, 1.0, 0, 0]), starts, sizes) == pytest.approx(-np.log(5 / 6))       # two right candidates add; a set without one is skipped
    rng = np.random.default_rng(1)
    n_sets, size = 600, 12
    x = rng.normal(size=(n_sets * size, 3)).astype(np.float32)
    starts, sizes = np.arange(n_sets) * size, np.full(n_sets, size)
    true = 2.0 * x[:, 0] - 1.0 * x[:, 1]                                                           # the third column is noise
    y = np.zeros(len(x))
    for a in starts:
        y[a + rng.choice(size, p=rank.softmax(true[a : a + size], np.array([0]), np.array([size])))] = 1
    assert rank.temperature(3.0 * true, y, starts, sizes) == pytest.approx(3.0, rel=0.25)
    half = starts < 300 * size
    tr, te = np.repeat(half, sizes), np.repeat(~half, sizes)
    feats = ["fp", "fp_lr", "g_n"]                                                                  # held up, held down, free
    model, n = rank.fit(x[tr], y[tr], starts[:300], sizes[:300], np.ones(300), feats, 300,
                        valid=(x[te], y[te], starts[:300], sizes[:300], np.ones(300)))
    pred = model.predict(x[te])
    best, got, flat = rank.nll(true[te], y[te], starts[:300], sizes[:300]), rank.nll(pred, y[te], starts[:300], sizes[:300]), np.log(size)
    assert 5 < n < 300 and best <= got < best + 0.25 * (flat - best)                                # most of what there is to learn
    assert rank.temperature(pred, y[te], starts[:300], sizes[:300]) == pytest.approx(1.0, abs=0.35)
    grid = np.zeros((50, 3), np.float32)
    grid[:, 0] = np.linspace(-3, 3, 50)
    assert (np.diff(model.predict(grid)) >= -1e-9).all()                                           # more of an `up` column never lowers the score
    grid[:, 0], grid[:, 1] = 0, np.linspace(-3, 3, 50)
    assert (np.diff(model.predict(grid)) <= 1e-9).all()


def test_rankers_and_gate_out_of_fold(chain):
    out = chain["tmp"] / "rank"
    res = rank.run(out, chain["w"]["folds"], chain["tmp"] / "bench", out, procs=2, rounds=40)
    v = res["variants"]
    assert set(v) >= {"encoder, K then P", "encoder + gate", "ranker, no library", "ranker K, encoder P", "ranker K and P", "ranker, K only",
                      "library only", "control (noise columns)", "chance (random order)"}
    assert all(n == 0 for d in res["leaks"].values() for n in d.values()) and res["leaks"]["ranker K and P"].keys() == {"A", "B", "C", "D"}
    mrr = lambda name, w, role="every": v[name]["worlds"][w][role]["mrr"]   # noqa: E731
    assert all(mrr(name, "D") == 0 for name in v)                                                   # no lane of this table can find a new molecule
    assert mrr("library only", "A") > 0.9 and mrr("library only", "B") == 0 and mrr("ranker, K only", "C") == 0
    assert mrr("ranker K and P", "A") > mrr("encoder + gate", "A") + 0.05 and mrr("ranker K and P", "A") > mrr("ranker, no library", "A") + 0.05
    assert mrr("ranker K and P", "B") > mrr("chance (random order)", "B") + 0.05                    # the encoder's reading is used
    for role in ("silver", "bronze", "every"):
        assert abs(v["control (noise columns)"]["board"][role] - v["chance (random order)"]["board"][role]) < 0.05, role
    assert v["ranker K and P"]["board"]["gold"] > v["chance (random order)"]["board"]["gold"]
    assert res["priors"]["K"] == pytest.approx(bench.QUOTA["A"] + bench.QUOTA["B"]) and 0.1 < res["priors"]["P"] <= bench.QUOTA["C"]
    saved = json.loads((out / "rank.json").read_text())
    assert saved["kaggle"]["K"]["by"] == "ranker" and saved["kaggle"]["P"]["by"] in ("ranker", "encoder") and saved["kaggle"]["encoder_column"] == "fp"
    assert saved["features"]["K"] == table.FEATURES["K"] and list(saved["gain"]["K"])[0].startswith("lib_")
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(out / "rank_K.txt"))
    assert model.feature_name() == table.FEATURES["K"] and model.num_trees() == 40 and (out / "rank_P.txt").exists()
    lists = pd.read_parquet(out / "lists_rank.parquet")
    assert {"mol", "world", "smiles", "metric_key", "lanes", "rank", "final"} <= set(lists.columns) and lists["rank"].min() == 1
    assert (lists.groupby(["mol", "world"])["final"].apply(lambda s: s.is_monotonic_decreasing)).all()
    oof = pd.read_parquet(out / "oof.parquet")
    assert len(oof) == len(chain["table"]) and set(oof["set"]) == {"K", "P"}

    # ---- what a gate that read the sets could add: never less than the list, and only where the answer is in a set
    head, pres = res["headroom"]["oracle"], res["headroom"]["presence"]
    assert set(head) == {"K and P"} and set(pres) == {"K", "P"} and "headroom" in saved and not any("headroom" in name for name in v)
    for role in ("every", "gold"):
        c = head["K and P"][role]
        assert all(x >= -1e-9 for x in c["worlds"].values()) and c["worlds"]["D"] == 0 and c["board"] >= 0
    assert head["K and P"]["every"]["worlds"]["C"] > 0                       # PubChem's answers stand behind known structures
    assert 0.5 < pres["K"]["ranker"] <= 1 and 0.5 < pres["K"]["library"] <= 1 and all(0 <= x <= 1 for x in pres["P"].values())
    k = rank.Sets(chain["table"], "K")
    assert rank.tells(k, k.has.astype(float)[np.repeat(np.arange(len(k.sizes)), k.sizes)], ("A", "B"), ("C",)) == 1.0
    assert rank.tells(k, np.zeros(len(k.t)), ("A", "B"), ("C",)) == 0.5 and rank.tells(k, np.zeros(len(k.t)), ("E",), ("C",)) is None
    one = rank.gated([(k, np.zeros(len(k.t)), 1.0)], {"K": 0.49})
    per = rank.gated([(k, np.zeros(len(k.t)), 1.0)], {"K": np.full(len(k.sizes), 0.49)})
    pd.testing.assert_frame_equal(one, per)                                  # one prior per set: the same gate
    some = rank.gated([(k, np.zeros(len(k.t)), 1.0)], {"K": k.has.astype(float)})
    assert 0 < len(some) < len(one) and set(zip(some["mol"], some["world"])) == set(zip(k.t["mol"].to_numpy()[k.starts[k.has]], k.world[k.has]))


def test_the_derivatives_are_a_third_set_with_a_ranker_of_their_own(chain):
    w, tmp, base = chain["w"], chain["tmp"], chain["table"]
    n = 100
    lane4.run(w["folds"], tmp / "panel_pred_fold.npz", tmp / "lane4", coconut=w["coconut"], worlds=("B", "C", "D"), choices=("mix",), procs=2,
              limit=n)
    t = table.build(w["folds"], tmp / "bench", tmp / "rank", chain["cache"], tmp / "rank4", lane4=tmp / "lane4")
    info, d = t.attrs["info"], (t["set"] == "D").to_numpy()
    same = ["mol", "world", "set", "key14", "smiles", *table.FEATURES["K"]]
    pd.testing.assert_frame_equal(t.loc[~d, same].reset_index(drop=True), base[same])               # K and P are what they were without it
    assert set(t["set"]) == {"K", "P", "D"} and not t.duplicated(["mol", "world", "key14"]).any()    # D leaves out what K and P hold
    assert t.loc[d, table.DER].notna().all().all() and t.loc[~d, table.DER].isna().all().all() and "d_steps" not in base
    assert t.loc[d, table.LIB].isna().all().all() and (t.loc[d, "lane"] == 4).all() and t.loc[d, "mol"].nunique() <= n
    assert set(t.loc[d, "d_steps"]) <= {1.0, 2.0} and (t.loc[d, "d_votes"] >= np.log(2) - 1e-6).all() and (t.loc[d, "d_prank"] >= 0).all()
    assert np.allclose(t.loc[d, "d_gain"], t.loc[d, "fp"] - t.loc[d, "d_pscore"], atol=1e-4)        # this encoder has the fingerprint score only
    held = {name: v["hold_the_answer"] for name, v in info["sets"].items()}
    assert held["DD"] > 5 and held["BD"] == held["CD"] == held.get("AD", 0) == 0 and held["CP"] == len(chain["panel"])
    made = info["lane4"]
    assert made["molecules"] == n and made["choice"] == "mix" and made["worlds_missing"] == [] and made["order"] == "fp"
    assert any("lane 4: 100 of" in line for line in table.lines(info)) and all(line.startswith("ZTABLE") for line in table.lines(info))
    assert table.features("D", t.columns) == table.FEATURES["D"] and table.monotone(table.DER) == [-1, 1, -1, 0, 0, 0]
    assert not set(table.FEATURES["D"]) & ({"lane", "set", "parent", "path", "p_rank"} | set(table.LIB))
    cols = table.derived_columns([1, 2], [1, 3], [1, 4], [2.0, 1.0], [3.0, 0.5], ["methyl", "hydroxy>+hexose"])
    assert cols["d_steps"].tolist() == [1, 2] and cols["d_votes"].tolist() == pytest.approx([np.log(2), np.log(4)])
    assert cols["d_prank"].tolist() == pytest.approx([0, np.log(4)]) and cols["d_gain"].tolist() == [1.0, -0.5] and cols["d_like"].tolist() == [0, 3]
    rows = pd.DataFrame({"mol": ["a", "a", "a", "b"], "key14": ["k1", "k1", "k2", "k1"], "v": [1, 2, 3, 4]})
    left = table.derived_set(rows, pd.DataFrame({"mol": ["a", "b"], "key14": ["k2", "k9"]}), ["mol", "key14"])
    assert left["v"].tolist() == [1, 4]                                                             # one per key, what the others hold left out

    out = tmp / "rank4"
    res = rank.run(out, w["folds"], tmp / "bench", out, procs=2, rounds=40)
    v = res["variants"]
    assert {"lane 4 by the encoder", "lane 4 by its ranker", "lane 4, measured prior", "ranker K and P", "control (noise columns)"} <= set(v)
    mrr = lambda name, world_, role="every": v[name]["worlds"][world_][role]["mrr"]   # noqa: E731
    assert mrr("ranker K and P", "D") == mrr("encoder + gate", "D") == 0 < mrr("lane 4 by the encoder", "D") and mrr("lane 4 by its ranker", "D") > 0
    assert all(k == 0 for leak in res["leaks"].values() for k in leak.values()) and "lane 4 by its ranker" in res["leaks"]
    before = tmp / "rank" / "rank.json"
    if before.exists():                                       # the lists without the derivatives score what they scored without the lane
        old = json.loads(before.read_text())["variants"]
        assert all(abs(v[name]["board"]["every"] - old[name]["board"]["every"]) < 0.01 for name in ("ranker K and P", "encoder + gate"))
    l4, share = res["lane4"], held["DD"] / n
    assert l4["prior"]["derivatives_hold_the_answer"] == {"D": pytest.approx(share, abs=1e-4)} and l4["by"] in ("ranker", "encoder")
    assert l4["prior"]["D_measured"] == pytest.approx(bench.QUOTA["D"] * share) and l4["prior"]["D"] == pytest.approx(rank.DISCOUNT * bench.QUOTA["D"] * share)
    for name in ("lane 4 by its ranker", "lane 4, measured prior"):
        c = l4["changes"][name]["every"]
        assert c["worlds"]["D"] > 0 and all(c["worlds"][x] <= 1e-9 for x in "ABC")                  # it wins where no database has the answer
        assert c["board"] == pytest.approx(sum(bench.QUOTA[x] * y for x, y in c["worlds"].items()), abs=2e-4) and c["board_calibrated"] < c["board"]
    saved = json.loads((out / "rank.json").read_text())
    kag = saved["kaggle"]
    assert kag["D"]["by"] == l4["by"] and kag["priors"]["D"] == pytest.approx(l4["prior"]["D"]) and kag["priors"]["K"] == pytest.approx(0.49)
    assert kag["lane4"] == {"choice": "mix", "share": {"1": 14, "3": 6, "2": 10}, "top": 300, "per_parent": 300, "ppm": 10.0, "order": "fp"}
    assert saved["features"]["D"] == table.FEATURES["D"] and saved["features"]["K"] == table.FEATURES["K"]
    import lightgbm as lgb

    assert lgb.Booster(model_file=str(out / "rank_D.txt")).feature_name() == table.FEATURES["D"]
    lists = pd.read_parquet(out / "lists_rank4.parquet")
    assert lists["lanes"].astype(str).str.contains("4").any() and not pd.read_parquet(out / "lists_rank.parquet")["lanes"].astype(str).str.contains("4").any()
    oof = pd.read_parquet(out / "oof.parquet")
    assert len(oof) == len(t) and set(oof["set"]) == {"K", "P", "D"}
    head, pres = res["headroom"]["oracle"], res["headroom"]["presence"]     # the derivatives too behind a gate that knows
    assert set(head) == {"K and P", "K, P and D"} and set(pres) == {"K", "P", "D"}
    c = head["K, P and D"]["every"]
    assert c["worlds"]["D"] > 0 and all(x >= -1e-9 for x in c["worlds"].values()) and all(0 <= x <= 1 for x in pres["D"].values())


def test_several_seeds_are_one_model_file_and_the_searched_settings_reach_phase_1(chain, tmp_path):
    import lightgbm as lgb

    # the merged file scores what the mean of its models scores, and reads back the same from disk
    k = rank.Sets(chain["table"], "K")
    feats = table.FEATURES["K"]
    x = k.t[feats].to_numpy(np.float32)
    models = [rank.fit(*k.part(x, k.use), feats, r, params={"seed": s, "feature_fraction": 0.6}, procs=1)[0] for s, r in ((0, 15), (1, 15), (2, 9))]
    one = rank.merged(models)
    want = np.mean([m.predict(x) for m in models], 0)
    assert one.num_trees() == 39 and one.feature_name() == feats and np.abs(one.predict(x) - want).max() < 1e-9
    one.save_model(str(tmp_path / "m.txt"))
    assert np.abs(lgb.Booster(model_file=str(tmp_path / "m.txt")).predict(x) - want).max() < 1e-9
    assert rank.merged(models[:1]) is models[0]
    other = rank.fit(*k.part(x[:, :3], k.use), feats[:3], 5, procs=1)[0]
    with pytest.raises(ValueError, match="same columns"):
        rank.merged([models[0], other])

    # the settings of a search: the trial on all the folds, by the MRR or by the loss, with its rounds
    def study(lr, n):
        return {"params": {"learning_rate": lr, "num_leaves": 9.0, "min_data_in_leaf": 7, "feature_fraction": 0.7, "lambda_l2": 3.0,
                           "min_sum_hessian_in_leaf": 0.01}, "loss": 1.0, "mrr": 0.4, "rounds": n}
    tune = {"final": {k_: {"mrr": {"params": study(0.1, 0)["params"], "inner_mrr": 0.5}, "loss": {"params": study(0.2, 0)["params"]}} for k_ in "KP"},
            "sets": {k_: {"studies": {"all": {"mrr": study(0.1, 25), "loss": study(0.2, 12)}}} for k_ in "KP"}}
    (tmp_path / "tune.json").write_text(json.dumps(tune))
    got = rank.tuned_from(tmp_path / "tune.json", "mrr", ("K", "P"))
    assert got["K"]["rounds"] == 25 and got["K"]["params"]["num_leaves"] == 9 and isinstance(got["K"]["params"]["num_leaves"], int)
    assert rank.tuned_from(tmp_path / "tune.json", "loss", ("P",))["P"]["params"]["learning_rate"] == 0.2
    with pytest.raises(ValueError, match="no search of the set D"):
        rank.tuned_from(tmp_path / "tune.json", "mrr", ("K", "D"))
    with pytest.raises(ValueError, match="mrr or loss"):
        rank.tuned_from(tmp_path / "tune.json", "best", ("K",))
    tune["final"]["K"]["mrr"]["params"]["bagging_freq"] = 1
    (tmp_path / "bad.json").write_text(json.dumps(tune))
    with pytest.raises(ValueError, match="bagging_freq"):
        rank.tuned_from(tmp_path / "bad.json", "mrr", ("K",))

    # Phase 1 with them: K's own ranker takes the settings, its rounds and 3 seeds; the rankers that measure columns do not
    out = tmp_path / "rank"
    res = rank.run(chain["tmp"] / "rank", chain["w"]["folds"], chain["tmp"] / "bench", out, procs=2, rounds=40, tuned={"K": got["K"]}, seeds=3)
    assert set(res["rounds"]["K"]) == {25} and set(res["rounds"]["K_no_library"]) == {40} and set(res["rounds"]["P"]) == {40}
    assert res["final_rounds"] == {"K": 25, "P": 40} and res["tuned"]["K"]["seeds"] == 3
    model = lgb.Booster(model_file=str(out / "rank_K.txt"))
    assert model.num_trees() == 75 and model.feature_name() == feats and lgb.Booster(model_file=str(out / "rank_P.txt")).num_trees() == 40
    saved = json.loads((out / "rank.json").read_text())
    assert saved["params_by_set"]["K"]["num_leaves"] == 9 and saved["params_by_set"]["P"]["num_leaves"] == rank.PARAMS["num_leaves"]
    # the out-of-fold scores are the mean of three seeds' models, each trained without the fold
    f0 = (k.fold == 0)
    rest = k.use & ~f0
    by_hand = np.mean([rank.fit(*k.part(x, rest), feats, 25, procs=1, params={**got["K"]["params"], "seed": s})[0].predict(x[k.rows(f0)])
                       for s in range(3)], 0)
    oof = pd.read_parquet(out / "oof.parquet")
    mine = oof[oof["set"] == "K"]["score"].to_numpy()[k.rows(f0)]
    assert np.abs(mine - by_hand).max() < 1e-9
    assert "ranker K and P" in res["variants"]

    # the command line: seeds without settings are refused, and a set the table lacks is skipped
    with pytest.raises(SystemExit):
        rank.cli(["--table", str(chain["tmp"] / "rank"), "--folds", str(chain["w"]["folds"]), "--lanes", str(chain["tmp"] / "bench"),
                  "--out", str(tmp_path / "no"), "--seeds", "3"])
