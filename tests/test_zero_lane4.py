"""Lane 4: the parents are scored as the encoder scores any candidate, each kind of parent has its places, a child is
found from its parent on real natural products, and on the bench a molecule is never its own parent."""
import json
import multiprocessing
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("scipy")
from rdkit import Chem

from casmi26.zero import bench, derive, lane4, lanes
from casmi26.zero import fp as zfp
from test_zero_derive import MOLS, PAIRS
from test_zero_encoder import world


def table_of(names: list) -> dict:
    smiles = [Chem.MolToSmiles(derive.read(MOLS[n])) for n in names]
    fps, ok = zfp.packed_many(smiles)
    assert ok.all()
    return {"smiles": np.array(smiles, dtype=object), "mass": np.array([derive.mass_of(derive.read(s)) for s in smiles]),
            "key14": np.array([derive.key_of(s) for s in smiles], dtype=object), "fp": fps}


def reads_off(fp: np.ndarray) -> np.ndarray:
    """The bits an encoder that reads the structure off predicts."""
    return ((2.0 * zfp.unpack(fp) - 1.0) * 4.0).astype(np.float32)


@pytest.fixture(scope="module")
def known():
    names = sorted(MOLS)
    return names, lane4.Parents(table_of(names))


def test_the_parents_are_scored_as_any_candidate(known):
    names, P = known
    assert len(P) == len(names) and (np.diff(P.mass) >= 0).all() and P.emb is None and P.mol.shape == (len(names),)
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, zfp.NBITS).astype(np.float32)
    s = P.scores(z, None)
    assert set(s) == {"fp", "tani"} and np.allclose(s["fp"], lanes.fp_scores(P.fp, z), atol=1e-2)
    bits = zfp.unpack(P.fp)
    assert np.allclose(s["fp"], bits @ z, atol=1e-2) and (P.bits.toarray() == bits).all() and np.allclose(P.n_bits, bits.sum(1))
    prob = 1 / (1 + np.exp(-z.astype(np.float64)))
    inter = bits @ prob
    assert np.allclose(s["tani"], inter / (bits.sum(1) + prob.sum() - inter), atol=1e-5)
    for i in (0, 7, 30):
        assert np.allclose(P.tanimoto(P.fp[i]), bench.tanimoto(P.fp, P.fp[i]), atol=1e-6)
    c = derive.combos()
    for i in rng.choice(len(P), 12, replace=False):                       # what a structure can be to a query, against every change
        kinds = P.kinds(P.mass[i])
        tol = P.mass[i] * 1e-5
        for j in range(len(P)):
            near = np.abs((P.mass[i] - P.mass[j]) - c["mass"]) <= tol
            want = 0 if not near.any() else derive.ONE if (near & ~c["zero"] & (c["steps"] == 1)).any() else derive.SAME if (near & c["zero"]).any() \
                else derive.TWO
            assert kinds[j] == want, (names[i], P.key14[j], kinds[j], want)
        assert kinds[i] == derive.SAME
    assert P.window(P.mass[5]).start <= 5 < P.window(P.mass[5]).stop
    assert lane4.sparse_bits(P.fp[:0]).shape == (0, zfp.NBITS)


def test_each_kind_of_parent_has_its_places(known):
    names, P = known
    i = int(np.flatnonzero(P.key14 == derive.key_of(MOLS["quercetin"]))[0])
    s = P.scores(reads_off(P.fp[i]), None)
    kinds = P.kinds(P.mass[i])
    hide = lambda idx: P.key14[idx] == P.key14[i]                           # noqa: E731
    for choice in lane4.CHOICES:
        parents, scores = lane4.parents_of(P, s, kinds, choice, {derive.ONE: 3, derive.SAME: 1, derive.TWO: 2}, hide, "fp")
        got = kinds[parents]
        assert (got == derive.ONE).sum() == 3 and (got == derive.TWO).sum() == 2 and (got == derive.SAME).sum() == 0   # its only isomer is itself
        assert i not in parents and len(set(P.key14[parents])) == len(parents) and (np.diff(scores) <= 0).all()
        assert np.allclose(scores, s["fp"][parents])
    by_enc, _ = lane4.parents_of(P, s, kinds, "enc", {derive.ONE: 4}, hide, "fp")
    one = np.flatnonzero((kinds == derive.ONE) & (P.key14 != P.key14[i]))
    assert set(by_enc) == set(one[np.argsort(-s["fp"][one], kind="stable")[:4]])
    by_tani, _ = lane4.parents_of(P, s, kinds, "tani", {derive.ONE: 4}, hide, "fp")
    assert set(by_tani) == set(one[np.argsort(-s["tani"][one], kind="stable")[:4]])
    mixed, _ = lane4.parents_of(P, s, kinds, "mix", {derive.ONE: 4}, hide, "fp")
    assert set(mixed) <= set(by_enc) | set(by_tani) and len(mixed) == 4
    none, scores = lane4.parents_of(P, s, np.zeros(len(P), np.int8), "mix", None, hide, "fp")
    assert len(none) == 0 and len(scores) == 0
    assert lane4.first_per_key(["a", "b", "a", "c", "b", "d"], 3).tolist() == [0, 1, 3]


def test_a_child_is_found_from_its_parent(known):
    names, P = known
    found = 0
    children = sorted({b for _, b, _ in PAIRS})[::2]
    for child in children:
        i = int(np.flatnonzero(P.key14 == derive.key_of(MOLS[child]))[0])
        z = reads_off(P.fp[i])
        s, kinds = P.scores(z, None), P.kinds(P.mass[i])
        hide = lambda idx, i=i: P.key14[idx] == P.key14[i]                  # noqa: E731
        parents, scores = lane4.parents_of(P, s, kinds, "mix", None, hide, "fp")
        w = P.window(P.mass[i])
        visible = frozenset(k for k in P.key14[w] if k != P.key14[i])
        got = lane4.propose(P, z, None, P.mass[i], parents, scores, {}, {}, {}, "fp", 50, visible)
        r = got["rows"]
        assert len(r["smiles"]) <= 50 and len(set(r["key14"])) == len(r["key14"]) and not set(r["key14"]) & visible
        assert (np.diff(r["score"]) <= 1e-4).all() and all(1 <= k <= len(parents) for k in r["p_rank"]) and min(r["votes"], default=1) >= 1
        assert all(st == path.count(">") + 1 for st, path in zip(r["steps"], r["path"])) and P.key14[i] not in r["parent"]
        if child in ("mevalonolactone",):                                 # a ring that closes changes most of the fingerprint
            continue
        assert r["key14"][0] == P.key14[i], (child, r["key14"][:3])        # the encoder reads the structure off: the child comes first
        found += 1
    assert found >= len(children) - 1


def test_a_lane_short_of_time_asks_fewer_queries_and_gives_them_the_same_rows(known):
    names, P = known
    idx = [int(np.flatnonzero(P.key14 == derive.key_of(MOLS[c]))[0]) for c in sorted({b for _, b, _ in PAIRS})[:8]]
    z, e, mass, todo = np.stack([reads_off(P.fp[i]) for i in idx]), [None] * len(idx), P.mass[idx], np.arange(len(idx))
    full, info, broke = lane4.propose_queries(P, z, e, mass, todo, order="fp", top=50)
    assert not broke and info["queries"] == info["asked"] == len(idx) and info["left"] == 0 and full["mol"].nunique() >= 6
    for procs in (1, 2):                                                   # all the time it needs: the same rows, in whatever order it asked
        same, done, _ = lane4.propose_queries(P, z, e, mass, todo, order="fp", top=50, procs=procs, seconds=1e9, row_seconds=1.0)
        pd.testing.assert_frame_equal(same, full)
        assert done["left"] == 0 and done["asked"] == len(idx) and done["with_derivatives"] == info["with_derivatives"]
    none, done, _ = lane4.propose_queries(P, z, e, mass, todo, order="fp", top=50, seconds=0.0)       # no time: nothing is asked
    assert len(none) == 0 and done["asked"] == 0 and done["left"] == len(idx) and list(none.columns) == list(full.columns)
    assert none["mol"].dtype == full["mol"].dtype and done["with_derivatives"] == 0 and done["derivatives_median"] == 0.0
    # what a proposal will cost after the lane counts in its time: it stops when its proposals have used the time up
    some, done, _ = lane4.propose_queries(P, z, e, mass, todo, order="fp", top=50, seconds=1e6, row_seconds=1e6 / (0.3 * len(full)))
    assert 0 < done["asked"] < len(idx) and done["left"] == len(idx) - done["asked"] and done["queries"] == len(idx)
    kept = full[full["mol"].isin(set(some["mol"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(some.reset_index(drop=True), kept)
    assert len(some) >= 0.3 * len(full) and some["mol"].nunique() <= done["asked"]
    # a worker the system kills takes its query with it: under a time limit the lane does not wait for it to the end
    _REAL.update(query=lane4._query, victim=3)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lane4, "_query", _dies_on_one)
        patch.setattr(lane4, "STALL", 12.0)
        rest, done, broke = lane4.propose_queries(P, z, e, mass, todo, order="fp", top=50, procs=2, seconds=1e9)
    assert done["asked"] == len(idx) - 1 and done["left"] == 1 and not broke and 3 not in set(rest["mol"])
    pd.testing.assert_frame_equal(rest.reset_index(drop=True), full[full["mol"] != 3].reset_index(drop=True))


_REAL: dict = {}


def _dies_on_one(i):
    """casmi26.zero.lane4._query in a worker the system kills on one query."""
    if i == _REAL["victim"] and multiprocessing.current_process().name != "MainProcess":
        os._exit(1)
    return _REAL["query"](i)


def test_a_structure_filed_as_a_salt_is_derived_from_its_parent(tmp_path):
    filed, parent, child, other = "NCCc1ccc(O)cc1.Cl", "NCCc1ccc(O)cc1", "CC(=O)NCCc1ccc(O)cc1", "OCCc1ccc(O)cc1"
    assert derive.read(filed) is None and derive.read(parent) is not None
    fps, ok = zfp.packed_many([parent, other])
    known = {"smiles": np.array([filed, other], dtype=object), "mass": np.array([derive.mass_of(derive.read(x)) for x in (parent, other)]),
             "key14": np.array([derive.key_of(parent), derive.key_of(other)], dtype=object), "fp": fps}
    pd.DataFrame({"smiles": [filed, "CCO"], "parent": [parent, "CCO"]}).to_parquet(tmp_path / "molecules.parquet")
    draw = lane4.parent_forms(tmp_path, known)
    assert draw.tolist() == [parent, other]                                # what the training file does not hold stays as written
    target = derive.mass_of(derive.read(child))
    as_filed, P = lane4.Parents(known), lane4.Parents(known, draw=draw)
    at = int(np.flatnonzero(P.smiles == filed)[0])
    assert P.draw[at] == parent and as_filed.draw[at] == filed and (P.smiles == as_filed.smiles).all()
    assert lane4.derive_all(as_filed, [at], target, {})[at] == {}          # the salt as filed gives nothing
    got = lane4.derive_all(P, [at], target, {})[at]
    assert derive.key_of(child) in {derive.key_of(x) for x in got} and got[Chem.MolToSmiles(Chem.MolFromSmiles(child))] == "+acetyl"


def test_on_the_bench_a_molecule_is_never_its_own_parent(tmp_path):
    w = world(tmp_path, n=300, extra=80)
    panel = bench.load_panel(w["folds"])
    pred = tmp_path / "panel_pred_fold.npz"
    skip = 2
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str)[skip:], z=reads_off(panel.fp)[skip:].astype(np.float16),
             e=np.zeros((len(panel) - skip, 8), np.float16), mass=panel.frame["mass"].to_numpy()[skip:])
    out = tmp_path / "lane4"
    r = lane4.run(w["folds"], pred, out, coconut=w["coconut"], worlds=("B", "D", "E"), oracle=10, procs=2, ckpt=tmp_path / "missing.pt")
    n = len(panel) - skip
    assert r["molecules"] == n and r["order"] == "fp" and set(r["worlds"]) == {"B", "D", "E"}
    assert set(r["worlds"]["D"]) == {"mix", "enc", "tani", "oracle"} and set(r["worlds"]["E"]) == {"mix", "enc", "tani"}
    rows, reach = pd.read_parquet(out / "lane4_rows.parquet"), pd.read_csv(out / "lane4_reach.csv")
    assert list(rows.columns) == ["mol", "world", "lane", "smiles", "key14", "s_fp", "s_emb", "score", "parent", "path", "steps", "votes", "p_rank",
                                  "p_score"]
    assert (rows["lane"] == 4).all() and rows["s_emb"].isna().all() and (rows["score"] == rows["s_fp"]).all() and set(rows["world"]) == {"B", "D", "E"}
    assert rows.groupby(["mol", "world"])["key14"].apply(lambda k: k.is_unique).all() and rows.groupby(["mol", "world"]).size().max() <= lane4.TOP
    assert rows.groupby(["mol", "world"])["score"].apply(lambda v: (np.diff(v.to_numpy()) <= 1e-4).all()).all()

    at = panel.index()
    known = lanes.known_table(w["folds"], w["coconut"])
    fp_of = dict(zip(known["key14"], known["fp"]))
    own = np.array([k in panel.file_keys[at[m]] for m, k in zip(rows["mol"], rows["key14"])])
    itself = np.array([k in panel.file_keys[at[m]] for m, k in zip(rows["mol"], rows["parent"])])
    assert not itself[(rows["world"] != "B").to_numpy()].any() and itself[(rows["world"] == "B").to_numpy()].any()
    assert not own[(rows["world"] == "B").to_numpy()].any()                # there the answer is a known structure of the window: lane 2's
    close = np.array([float(bench.tanimoto(fp_of[k][None], panel.fp[at[m]])[0]) for m, k in zip(rows["mol"], rows["parent"])])
    assert close[(rows["world"] == "E").to_numpy()].max() < bench.RELATIVE and close[(rows["world"] == "D").to_numpy()].max() < 1
    in_window = {m: set(known["key14"][np.abs(known["mass"] - panel.frame["mass"].iloc[i]) <= 1e-5 * panel.frame["mass"].iloc[i]]) - panel.file_keys[i]
                 for m, i in at.items()}
    assert not any(k in in_window[m] for m, k in zip(rows["mol"], rows["key14"]))   # the known structures of the window are lane 2's

    # ---- what the lane reached is what its rows hold
    first = reach[(reach["choice"] == "mix")]
    assert set(first["world"]) == {"B", "D", "E"} and len(first) == 3 * n
    d = first[first["world"] == "D"].set_index("mol")
    holds = rows[own & (rows["world"] == "D").to_numpy()].groupby("mol").size()
    assert set(d.index[d["has"]]) == set(holds.index) and (holds == 1).all()
    rank_in_rows = rows[rows["world"] == "D"].assign(own=own[(rows["world"] == "D").to_numpy()]).groupby("mol")["own"].apply(lambda v: int(np.argmax(v.to_numpy())) + 1)
    assert (d.loc[holds.index, "rank"] == rank_in_rows.loc[holds.index]).all()
    got = r["worlds"]["D"]["mix"]
    assert got["n"] == n and got["has"] == pytest.approx(d["has"].mean()) and 0.05 < got["has"] <= r["worlds"]["D"]["oracle"]["has"] + 0.1
    assert got["top1"] == pytest.approx(got["has"], abs=0.03) and got["mrr25"] == pytest.approx(got["has"], abs=0.03)   # a perfect encoder puts it first
    assert got["one_rule"] + got["two_rules"] == pytest.approx(got["has"]) and sum(got["parent_kind"].values()) == pytest.approx(1.0)
    assert sum(got["rules"].values()) >= d["has"].sum() and r["worlds"]["E"]["mix"]["has"] <= got["has"] + 1e-9
    assert (d["n_parents"] <= sum(lane4.SHARE.values())).all() and (d.loc[d["has"], "p_rank"] >= 1).all() and (d.loc[~d["has"], "p_rank"] == 0).all()
    lines = lane4.report_lines(r)
    assert all(line.startswith("ZLANE4") for line in lines) and any("world B: the answer is among the known structures" in line for line in lines)
    assert any("the rules that gave the answer" in line for line in lines) and any("by role" in line for line in lines)
    roles = got["roles"]
    assert set(roles) <= {"gold", "silver", "bronze"} and sum(v["n"] for v in roles.values()) == n
    assert sum(v["n"] * v["has"] for v in roles.values()) == pytest.approx(d["has"].sum())

    # ---- the same on one core, and on a sample
    again = lane4.run(w["folds"], pred, tmp_path / "again", coconut=w["coconut"], worlds=("B", "D", "E"), oracle=10, procs=1)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "again" / "lane4_rows.parquet"), rows)
    assert again["worlds"]["D"]["mix"]["has"] == got["has"]
    part = lane4.run(w["folds"], pred, tmp_path / "part", coconut=w["coconut"], worlds=("D",), limit=20, choices=("enc",))
    some = pd.read_parquet(tmp_path / "part" / "lane4_rows.parquet")
    assert part["molecules"] == 20 and some["mol"].nunique() <= 20 and set(part["worlds"]["D"]) == {"enc"}
    lane4.cli(["--folds", str(w["folds"]), "--pred", str(pred), "--out", str(tmp_path / "cli"), "--coconut", str(w["coconut"]), "--limit", "5",
               "--parents", "4,2,3", "--worlds", "D"])
    assert (tmp_path / "cli" / "lane4.json").exists()

    # ---- with the time it may take: the same files when there is time to spare; cut short, a random draw of the molecules
    timed = lane4.run(w["folds"], pred, tmp_path / "timed", coconut=w["coconut"], worlds=("B", "D", "E"), oracle=10, procs=2, minutes=600)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "timed" / "lane4_rows.parquet"), rows)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "timed" / "lane4_reach.csv"), reach)
    assert timed["worlds"] == r["worlds"] and timed["molecules"] == timed["asked"] == n and "asked" not in lane4.report_lines(timed)[0]
    first_done = panel.frame["mol"].iloc[int(np.random.default_rng(0).permutation(np.arange(skip, len(panel)))[0])]
    for procs in (1, 2):
        cut = lane4.run(w["folds"], pred, tmp_path / f"cut{procs}", coconut=w["coconut"], worlds=("D",), choices=("enc",), procs=procs, minutes=1e-9)
        done = pd.read_csv(tmp_path / f"cut{procs}" / "lane4_reach.csv")
        assert cut["molecules"] == 1 and cut["asked"] == n and list(done["mol"]) == [first_done] and cut["worlds"]["D"]["enc"]["n"] == 1
        assert f"1 molecules of the {n:,} asked" in lane4.report_lines(cut)[0] and "random draw" in lane4.report_lines(cut)[0]
        assert set(pd.read_parquet(tmp_path / f"cut{procs}" / "lane4_rows.parquet")["mol"]) <= {first_done}
    lane4.cli(["--folds", str(w["folds"]), "--pred", str(pred), "--out", str(tmp_path / "cli2"), "--coconut", str(w["coconut"]), "--limit", "5",
               "--worlds", "D", "--minutes", "600"])
    assert json.loads((tmp_path / "cli2" / "lane4.json").read_text())["params"]["minutes"] == 600


def test_the_spectra_choose_parents_too(known):
    names, P = known
    i = int(np.flatnonzero(P.key14 == derive.key_of(MOLS["quercetin"]))[0])
    s = P.scores(reads_off(P.fp[i]), None)
    kinds = P.kinds(P.mass[i])
    hide = lambda idx: P.key14[idx] == P.key14[i]                           # noqa: E731
    one = np.flatnonzero((kinds == derive.ONE) & (P.key14 != P.key14[i]))
    assert len(one) >= 4
    last = one[np.argsort(s["fp"][one], kind="stable")[:2]]                 # the two the encoder likes least: the spectra name them
    plain = dict(s)
    assert len(lane4.parents_of(P, plain, kinds, "spec", {derive.ONE: 4}, hide, "fp")[0]) == 0     # no neighbours: nothing by them
    mixed = lane4.parents_of(P, plain, kinds, "mix", {derive.ONE: 4}, hide, "fp")[0]
    assert lane4.parents_of(P, plain, kinds, "mix3", {derive.ONE: 4}, hide, "fp")[0].tolist() == mixed.tolist()
    s["spec"] = lane4.spec_scores(len(P), (np.r_[last, i, last[:1]], np.array([0.5, 0.9, 1.0, 0.3], np.float32)))
    assert s["spec"][last].tolist() == pytest.approx([0.5, 0.9]) and (s["spec"] > 0).sum() == 3
    assert not lane4.spec_scores(len(P), None).any()
    by_spec, scores = lane4.parents_of(P, s, kinds, "spec", {derive.ONE: 4}, hide, "fp")
    assert set(by_spec) == set(last) and np.allclose(scores, s["fp"][by_spec])                     # the ones that have a similarity; never itself
    three, _ = lane4.parents_of(P, s, kinds, "mix3", {derive.ONE: 4}, hide, "fp")
    assert len(three) == 4 and last[1] in three and len(set(P.key14[three])) == 4 and i not in three
    assert last[1] not in lane4.parents_of(P, s, kinds, "mix", {derive.ONE: 2}, hide, "fp")[0]     # the two-way mix never asks the spectra
    assert lane4.parents_of(P, s, kinds, "mix", {derive.ONE: 4}, hide, "fp")[0].tolist() == mixed.tolist()


def test_real_queries_choose_their_parents_with_the_spectra_as_the_bench(known):
    names, P = known
    idx = [int(np.flatnonzero(P.key14 == derive.key_of(MOLS[c]))[0]) for c in sorted({b for _, b, _ in PAIRS})[:6]]
    z, e, mass, todo = np.stack([reads_off(P.fp[i]) for i in idx]), [None] * len(idx), P.mass[idx], np.arange(len(idx))
    mix, info, _ = lane4.propose_queries(P, z, e, mass, todo, "mix", order="fp", top=50)
    alone, info3, _ = lane4.propose_queries(P, z, e, mass, todo, "mix3", order="fp", top=50)          # no neighbours: as mix
    pd.testing.assert_frame_equal(alone, mix)
    assert info3["by_spectrum"] is None and "by_spectrum" not in info
    # the neighbours: for each query the two known structures of its kinds the encoder likes least
    spec = {}
    for k, i in enumerate(idx):
        s = P.scores(z[k], None)
        one = np.flatnonzero((P.kinds(mass[k]) == derive.ONE) & (P.key14 != P.key14[i]))
        if len(one) >= 2:
            spec[k] = (one[np.argsort(s["fp"][one], kind="stable")[:2]], np.array([0.9, 0.8], np.float32))
    assert len(spec) >= 2
    rows, done, _ = lane4.propose_queries(P, z, e, mass, todo, "mix3", order="fp", top=50, spec=spec)
    assert done["by_spectrum"] == len(spec) and done["choice"] == "mix3"
    for procs in (2,):
        same, _, _ = lane4.propose_queries(P, z, e, mass, todo, "mix3", order="fp", top=50, spec=spec, procs=procs, seconds=1e9)
        pd.testing.assert_frame_equal(same, rows)
    unseen = [k for k in spec if set(P.key14[spec[k][0]]) & set(rows.loc[rows["mol"] == k, "parent"])]
    assert unseen, "the parents the spectra name give derivatives"
    plain, _, _ = lane4.propose_queries(P, z, e, mass, todo, "mix", order="fp", top=50, spec=spec)          # mix never reads them
    pd.testing.assert_frame_equal(plain, mix)
    # the rows of casmi26.zero.specnb, as the kernel and the bench read them
    Q = lane4.Parents({**table_of(names[:8]), "mol": np.array(names[:8], dtype=object)})
    at = {m: j for j, m in enumerate(Q.mol)}
    f = pd.DataFrame({"mol": [0, 0, 1, 1], "nb": [names[3], names[5], names[1], "nobody"], "own": [False, True, False, False],
                      "sim": np.array([0.7, 0.9, 0.6, 0.99], np.float32)})
    got = lane4.spec_of(f, Q)
    assert got[0][0].tolist() == [at[names[3]]] and got[1][0].tolist() == [at[names[1]]] and got[1][1].tolist() == pytest.approx([0.6])
    assert lane4.spec_of(f.drop(columns="own"), Q)[0][0].tolist() == [at[names[3]], at[names[5]]]       # the kernel's rows have no own
    assert lane4.uses_spec("mix3") and lane4.uses_spec("spec") and not lane4.uses_spec("mix") and not lane4.uses_spec("best")


def test_the_bench_reads_the_neighbours_by_spectrum(tmp_path):
    w = world(tmp_path, n=120, extra=40)
    panel = bench.load_panel(w["folds"])
    pred = tmp_path / "panel_pred_fold.npz"
    np.savez(pred, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str), z=reads_off(panel.fp).astype(np.float16),
             e=np.zeros((len(panel), 8), np.float16), mass=panel.frame["mass"].to_numpy())
    with pytest.raises(ValueError, match="specnb"):
        lane4.run(w["folds"], pred, tmp_path / "no", coconut=w["coconut"], worlds=("D",), choices=("mix", "spec"), limit=3)
    with pytest.raises(ValueError, match="no such way"):
        lane4.run(w["folds"], pred, tmp_path / "no", coconut=w["coconut"], worlds=("D",), choices=("best",), limit=3)
    # neighbours that are what a spectrum would show: the structures of the training file most alike the answer; and the answer itself
    known = lanes.known_table(w["folds"], w["coconut"])
    filed = np.flatnonzero([isinstance(m, str) for m in known["mol"]])
    rows = []
    for i, mol in enumerate(panel.frame["mol"]):
        t = bench.tanimoto(known["fp"][filed], panel.fp[i])
        for j in np.argsort(-t, kind="stable")[:30]:
            rows.append((mol, known["mol"][filed[j]], known["mol"][filed[j]] == mol, float(t[j])))
        rows.append((mol, mol, True, 1.0))
        rows.append((mol, "nobody", False, 0.99))
    nb = tmp_path / "specnb"
    nb.mkdir()
    pd.DataFrame(rows, columns=["mol", "nb", "own", "sim"]).to_parquet(nb / "specnb_rows.parquet", index=False)
    r = lane4.run(w["folds"], pred, tmp_path / "out", coconut=w["coconut"], worlds=("D", "E"), oracle=10, procs=2, choices=("spec", "mix3", "mix"),
                  specnb=nb)
    assert set(r["worlds"]["D"]) == {"spec", "mix3", "mix", "oracle"} and r["params"]["specnb"] == str(nb)
    d = r["worlds"]["D"]
    assert 0.0 < d["spec"]["has"] <= d["oracle"]["has"] + 0.1 and d["mix3"]["has"] > 0.0
    got = pd.read_parquet(tmp_path / "out" / "lane4_rows.parquet")           # the first choice's rows: the parents the spectra chose
    at = panel.index()
    assert not any(k in panel.file_keys[at[m]] for m, k in zip(got["mol"], got["parent"]))          # the answer is never its own parent
    lines = lane4.report_lines(r)
    assert any("parents by the similarity of their spectra" in x for x in lines) and any("their spectra's similarity, the encoder's order" in x for x in lines)
    lane4.cli(["--folds", str(w["folds"]), "--pred", str(pred), "--out", str(tmp_path / "cli"), "--coconut", str(w["coconut"]), "--limit", "5",
               "--worlds", "D", "--choices", "mix3,mix", "--specnb", str(nb)])
    assert set(json.loads((tmp_path / "cli" / "lane4.json").read_text())["worlds"]["D"]) == {"mix3", "mix"}
