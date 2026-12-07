"""The hard negatives (casmi26.zero.mine) and the judge X (casmi26.zero.judge), on the world of the fragments' tests.

What must hold: a molecule's negatives are structures of its own mass window that are not it, the most alike first,
and none from PubChem that the training file holds; the fold copy of the judge never meets the panel nor its margin, as
a query or as a negative; the judge reads the tokens the encoder reads; what it learns on the training molecules ranks
the answer of molecules it never saw; and its score reaches the rankers the same way on the bench and on a query file.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import bench, frag, judge, lanes, mine
from casmi26.zero import fp as zfp
from casmi26.zero.encoder import Data
from test_zero_frag import build_phase

ASKED = {"near": 1, "soft": 1, "iso": 1, "known": 2}     # few of each kind: the windows of this world hold a handful of structures
CFG = judge.Config(d=48, layers=2, heads=4, ff=96, n_freq=16, max_tokens=96, batch=32, group=8, warmup=20, lr=2e-3)


_JUDGED: dict = {}


def build_judged(tmp_path_factory) -> dict:
    """Built once per run: the simulator's tests (test_zero_sim) go on from it."""
    if not _JUDGED:
        _JUDGED.update(_build_judged(tmp_path_factory))
    return _JUDGED


@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    return build_judged(tmp_path_factory)


def _build_judged(tmp_path_factory) -> dict:
    """The world, encoder and Phase 1 of the fragments' tests; on them the negatives, the judge's data and its two copies."""
    ph = build_phase(tmp_path_factory)
    w, tmp = ph["w"], tmp_path_factory.mktemp("judge")
    info = mine.run(w["folds"], w["pubchem"], tmp / "mine", coconut=w["coconut"], procs=2, **ASKED)
    built = judge.build(w["cache"], w["folds"], tmp / "mine", tmp / "xdata", procs=2)
    fold = judge.train(w["cache"], tmp / "xdata", tmp / "x", "fold", minutes=0, steps=300, workers=0, cfg=CFG, device="cpu", eval_minutes=1e9,
                       select=50, log_every=100)
    every = judge.train(w["cache"], tmp / "xdata", tmp / "x", "all", minutes=0, workers=0, cfg=CFG, device="cpu", log_every=100)
    return {"ph": ph, "w": w, "tmp": tmp, "mine": info, "built": built, "fold": fold, "all": every}


# ---- the negatives --------------------------------------------------------------------------------------
def test_the_negatives_are_the_window_without_the_molecule(judged):
    w, tmp, info = judged["w"], judged["tmp"], judged["mine"]
    neg, per = pd.read_parquet(tmp / "mine" / "neg.parquet"), pd.read_parquet(tmp / "mine" / "neg_mols.parquet")
    st = pd.read_parquet(w["folds"] / "molecules.parquet")
    pc = pd.read_parquet(w["pubchem"])
    assert info["schema"] == mine.SCHEMA and info["negatives"] == len(neg) and info["asked"] == ASKED
    assert list(neg.columns) == ["mol", "kind", "smiles", "key14", "sim", "same", "blocked"] and not neg.duplicated(["mol", "key14"]).any()
    assert set(neg["kind"]) == set(mine.KINDS) and len(per) == st["mol"].nunique() == info["molecules"]
    for kind, name in mine.KINDS.items():                                             # no more of a kind than asked, counted per molecule
        n = neg[neg["kind"] == kind].groupby("mol").size()
        assert n.max() <= ASKED[name] and int(n.sum()) == int(per[name].sum()) == info["kinds"][name]["negatives"]
    # never the molecule itself; from PubChem never a structure the training file holds; a known one is a known one
    keys_of = st.groupby("mol")["inchikey14"].agg(set)
    assert not any(k in keys_of[m] for m, k in zip(neg["mol"], neg["key14"]))
    file_keys, coconut = set(st["inchikey14"]), set(pd.read_parquet(w["coconut"])["key14"])
    from_pc = neg["kind"] < 4
    assert not neg.loc[from_pc, "key14"].isin(file_keys).any() and neg.loc[from_pc, "key14"].isin(set(pc["key14"])).all()
    assert neg.loc[~from_pc, "key14"].isin(file_keys | coconut).all()
    # inside the molecule's window, with its mass where the flag says so (the isomers always)
    mass = dict(zip(per["mol"], per["mass"]))
    cand = pd.concat([pc[["key14", "mass"]], st.rename(columns={"inchikey14": "key14"})[["key14", "mass"]]]).drop_duplicates("key14").set_index("key14")["mass"]
    m0 = neg["mol"].map(mass).to_numpy()
    off = np.abs(neg["key14"].map(cand).to_numpy(np.float64) - m0)
    assert (off <= m0 * mine.PPM * 1e-6 + 1e-6).all() and neg.loc[neg["kind"] == 3, "same"].all()
    assert ((off <= mine.same_mass(m0) + 1e-9) == neg["same"].to_numpy()).mean() > 0.99
    # blocked: a structure of the panel or of its margin, or another drawing of one (the same fingerprint)
    role_of = dict(zip(st["inchikey14"], st["role"]))
    hidden_fp = {zfp.packed(s).tobytes() for s in st.loc[st["role"] != "train", "parent"]}
    want = np.array([role_of.get(k, "train") != "train" or zfp.packed(s).tobytes() in hidden_fp for k, s in zip(neg["key14"], neg["smiles"])])
    assert (want == neg["blocked"].to_numpy()).all() and 0 < want.sum() < len(neg) and info["blocked"] == int(want.sum())

    # ---- the most alike of the window, molecule by molecule, against a search of the whole table
    fps, ok = zfp.packed_many(pc["smiles"].tolist())
    usable = ok & ~pc["key14"].isin(file_keys).to_numpy() & ~pc["key14"].duplicated().to_numpy()
    own_fp = {m: zfp.packed_many(g.tolist())[0] for m, g in st.groupby("mol")["parent"]}
    checked = 0
    for m, g in neg[neg["kind"] == 1].groupby("mol"):
        sel = np.flatnonzero(usable & (np.abs(pc["mass"].to_numpy(np.float64) - mass[m]) <= mass[m] * mine.PPM * 1e-6))
        sim = mine.likeness(fps[sel], mine.ones(fps[sel]), own_fp[m])
        sim = sim[sim < 1 - 1e-9]
        assert len(g) == min(ASKED["near"], len(sim)) and np.allclose(np.sort(g["sim"])[::-1], np.sort(sim)[::-1][: len(g)], atol=1e-6)
        row = per[per["mol"] == m].iloc[0]
        assert row["window"] == int((np.abs(pc["mass"].to_numpy(np.float64) - mass[m]) <= mass[m] * mine.PPM * 1e-6).sum())
        checked += 1
    assert checked > 100
    # the other kinds come after the most alike: nothing of the window is more alike than the nearest one
    top = neg[neg["kind"] == 1].groupby("mol")["sim"].max()
    rest = neg[neg["kind"].isin([2, 3])]
    assert len(rest) > 20 and (rest["sim"].to_numpy() <= rest["mol"].map(top).to_numpy() + 1e-6).all()

    # ---- the same on one core; a trial on the first molecules is the head of the whole
    again = mine.run(w["folds"], w["pubchem"], tmp / "mine1", coconut=w["coconut"], procs=1, **ASKED)
    pd.testing.assert_frame_equal(neg, pd.read_parquet(tmp / "mine1" / "neg.parquet"))
    assert again["negatives"] == info["negatives"] and any(line.startswith("ZMINE near") for line in mine.lines(info))
    few = mine.run(w["folds"], w["pubchem"], tmp / "mine_few", coconut=w["coconut"], procs=1, limit=50, **ASKED)
    head = pd.read_parquet(tmp / "mine_few" / "neg.parquet")
    first = set(per.sort_values(["mass", "mol"], kind="stable")["mol"].iloc[:50])
    assert few["molecules"] == 50 and set(head["mol"]) <= first
    pd.testing.assert_frame_equal(head.reset_index(drop=True), neg[neg["mol"].isin(first)].reset_index(drop=True))


# ---- what the judge reads ---------------------------------------------------------------------------------
def test_the_codes_are_packed_and_the_tokens_are_the_encoders():
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (3, 7), (5, 64), (2, 0), (33, 513)):
        codes = rng.integers(0, 4, shape).astype(np.uint8)
        buf = judge.pack(codes)
        assert buf.dtype == np.uint8 and len(buf) == judge.packed_size(*shape) == (shape[0] * shape[1] + 3) // 4
        assert np.array_equal(judge.unpack(buf, *shape), codes)


def test_the_judge_reads_the_tokens_of_the_encoder(judged):
    w = judged["w"]
    data = Data(w["cache"])
    rng = np.random.default_rng(1)
    seen = 0
    for i in rng.choice(len(data.mols), 40, replace=False):
        rows = data.rows_of(int(i))[:6]
        if not len(rows):
            continue
        starts = judge._offsets(data.off[rows + 1] - data.off[rows])[:-1]
        peaks = np.concatenate([np.asarray(data.mz[data.off[r] : data.off[r + 1]], np.float64) for r in rows])
        for cfg, seed in ((CFG, None), (CFG, 7), (judge.Config(max_tokens=24), None), (judge.Config(max_tokens=24), 11)):
            mine_, theirs = (f(*a, cfg, np.random.default_rng(seed) if seed is not None else None)
                             for f, a in ((judge.tokens, (data, rows, starts)), (data.tokens, (rows,))))
            assert set(theirs) | {"pk"} == set(mine_)
            for k, v in theirs.items():
                assert np.array_equal(np.asarray(v), np.asarray(mine_[k])), (k, seed)
            pk = mine_["pk"]
            assert len(pk) == len(mine_["mz"]) and len(set(pk.tolist())) == len(pk) and pk.max(initial=-1) < len(peaks)
            if seed is None:                                          # nothing drawn: a token is its peak
                assert np.array_equal(peaks[pk], mine_["mz"])
            seen += 1
        q = judge.query_tokens(data, rows, CFG)
        assert np.array_equal(q["mz"], judge.tokens(data, rows, starts, CFG)["mz"])
    assert seen > 100


def test_the_data_hold_every_candidates_codes(judged, monkeypatch):
    w, tmp, built = judged["w"], judged["tmp"], judged["built"]
    data = Data(w["cache"])
    xd = judge.XData(tmp / "xdata", data)
    neg = pd.read_parquet(tmp / "mine" / "neg.parquet")
    st = pd.read_parquet(w["folds"] / "molecules.parquet")
    assert built["schema"] == judge.SCHEMA and built["molecules"] == len(xd) > 400 and built["candidates"] == int(xd.n_cand.sum()) == len(xd.kind)
    assert built["uncut"] == 0 and built["bytes"] == int(judge.packed_size(xd.n_cand, xd.n_peaks).sum())
    assert set(data.mols["mol"].to_numpy()[xd.mol]) == set(neg["mol"]) & set(data.mols["mol"])      # every molecule with a negative and spectra
    rep = st.sort_values(["mol", "n_spec", "inchikey14"], ascending=[True, False, True]).drop_duplicates("mol").set_index("mol")["smiles"]
    names = data.mols["mol"].to_numpy(dtype=object)
    for k in (0, 7, len(xd) // 2, len(xd) - 1):
        rows, row_peaks, kind, blocked, codes = xd.block(k)
        mol = names[xd.mol[k]]
        g = neg[neg["mol"] == mol].sort_values("kind", kind="stable")
        assert kind[0] == 0 and not blocked[0] and kind[1:].tolist() == g["kind"].tolist() and blocked[1:].tolist() == g["blocked"].tolist()
        assert set(rows.tolist()) <= set(data.rows_of(int(xd.mol[k])).tolist()) and 0 < len(rows) <= judge.MAX_ROWS
        assert np.array_equal(row_peaks, data.off[rows + 1] - data.off[rows]) and codes.shape == (len(kind), int(row_peaks.sum()))
        want = frag.query_codes([frag.pieces(s) for s in [rep[mol], *g["smiles"]]], frag.spectra_of(data, rows))
        assert np.array_equal(codes, want) and codes.max() <= 3
    # the spectra are made of the molecules' own pieces: the molecule explains more of them than its negatives do
    own, others = [], []
    for k in range(0, len(xd), 5):
        codes = xd.block(k)[4]
        own.append((codes[0] > 0).mean())
        others.append((codes[1:] > 0).mean())
    assert np.mean(own) > np.mean(others) + 0.15
    # another copy of the cache (another node's): the spectra are found by their row in the training file
    other = tmp / "cache_other"
    if not other.exists():
        from casmi26.zero import encdata

        encdata.build(w["data"], w["folds"], other)                   # no COCONUT, as the node of the bench builds it
    xo = judge.XData(tmp / "xdata", Data(other))
    assert np.array_equal(xo.block(3)[4], xd.block(3)[4]) and np.array_equal(Data(other).mz[Data(other).off[xo.rows[0]]], data.mz[data.off[xd.rows[0]]])
    # a folder built for another model of the codes is refused
    bad = tmp / "xdata_bad"
    shutil.copytree(tmp / "xdata", bad)
    meta = json.loads((bad / "x_meta.json").read_text())
    (bad / "x_meta.json").write_text(json.dumps({**meta, "schema": "zero-judge-0"}))
    with pytest.raises(ValueError, match="zero-judge-0"):
        judge.XData(bad, data)
    # a molecule that breaks is left out and said; when many break there is no set to train on
    real, calls = frag.query_codes, {"n": 0}

    def broken(frs, spectra, got=None):
        calls["n"] += 1
        if calls["n"] == 4:
            raise ZeroDivisionError("no codes today")
        return real(frs, spectra, got)

    monkeypatch.setattr(judge.frag, "query_codes", broken)
    hurt = judge.build(w["cache"], w["folds"], tmp / "mine", tmp / "xdata_hurt", procs=1, limit=60)
    assert built["broken"] == 0 and hurt["broken"] == 1 and hurt["molecules"] == 59 and "no codes today" in hurt["broken_first"][0]
    assert len(judge.XData(tmp / "xdata_hurt", data)) == 59
    monkeypatch.setattr(judge.frag, "query_codes", lambda *a, **k: 1 / 0)
    with pytest.raises(RuntimeError, match="not a set to train on"):
        judge.build(w["cache"], w["folds"], tmp / "mine", tmp / "xdata_none", procs=1, limit=60)
    assert not (tmp / "xdata_none" / "x_meta.json").exists()          # a folder that failed is not taken for a whole one


# ---- the two copies ---------------------------------------------------------------------------------------
def test_the_fold_copy_never_meets_the_panel_nor_its_margin(judged):
    w, tmp = judged["w"], judged["tmp"]
    data = Data(w["cache"])
    xd = judge.XData(tmp / "xdata", data)
    role = data.mol_role[xd.mol]
    fold, every = judge.usable(xd, data, "fold"), judge.usable(xd, data, "all")
    assert set(role[fold]) == {"train"} and len(fold) < len(every) == int((xd.n_cand > 1).sum()) and {"gold", "silver", "margin"} <= set(role[every])
    assert judged["fold"]["trained_on"] == len(fold) and judged["all"]["trained_on"] == len(every)
    stream = judge.make_stream(xd, data, CFG, "fold", 0)
    whole = judge.make_stream(xd, data, CFG, "all", 0)
    rng = np.random.default_rng(0)
    some_blocked = 0
    for k in fold[:: max(1, len(fold) // 60)]:
        blocked = xd.block(int(k))[3]
        free = int((~blocked[1:]).sum())
        assert free >= 1                                               # or it would not be in the pool
        s = stream.sample(int(k), rng)
        assert s["codes"].shape == (1 + min(free, CFG.group - 1), len(s["mz"])) and np.array_equal(s["codes"][0], xd.block(int(k))[4][0][s["pk"]])
        if free < len(blocked) - 1:                                    # the all copy sees them, the fold copy does not
            some_blocked += 1
            assert whole.sample(int(k), rng)["codes"].shape[0] == 1 + min(len(blocked) - 1, CFG.group - 1) > s["codes"].shape[0] or len(blocked) > CFG.group
    assert some_blocked > 3
    b = next(iter(stream))
    assert b["codes"].shape[:2] == (CFG.batch, CFG.group) and b["cand"][:, 0].all() and b["codes"].shape[2] == b["mz"].shape[1]
    assert bool((b["codes"] * ~b["mask"][:, None, :]).sum() == 0) and int(b["codes"].max()) <= 3


def test_the_judge_ranks_the_answer_of_molecules_it_never_saw(judged):
    import torch

    w, tmp, fold = judged["w"], judged["tmp"], judged["fold"]
    data = Data(w["cache"])
    xd = judge.XData(tmp / "xdata", data)
    assert fold["steps"] == 300 and fold["best"]["step"] == 300 and judged["all"]["steps"] == 300       # the all copy: as long as the fold's
    assert (tmp / "x" / "judge_fold.pt").exists() and (tmp / "x" / "judge_all.pt").exists()
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    assert scorer.note == {"copy": "fold", "step": 300} and judge.Scorer(tmp / "x" / "judge_all.pt").note["copy"] == "all"
    panel = np.flatnonzero(np.isin(data.mol_role[xd.mol], ["gold", "silver", "bronze"]))
    dev = torch.device("cpu")
    got = judge.evaluate(scorer.model, xd, data, panel, scorer.cfg, dev, False)
    blank = judge.evaluate(judge.build_model(CFG), xd, data, panel, CFG, dev, False)                    # a judge that says nothing: every candidate ties
    assert got["molecules"] == blank["molecules"] > 150
    assert 0.2 < blank["first"] < 0.6 and abs(blank["first"] - np.mean([1 / max(2, n) for n in (xd.n_cand[panel])])) < 0.2
    assert got["first"] > blank["first"] + 0.3 and got["mrr"] > blank["mrr"] + 0.2 and got["first"] > 0.8
    assert got["first"] > got["first_hand"] - 0.1                     # next to the weights by intensity (here they are the truth)
    assert all(d["judge"] > 0.8 for d in got["beats"].values()) and "ZJUDGE" in judge.eval_line("panel", got)
    # a checkpoint taught other codes is refused
    state = torch.load(tmp / "x" / "judge_fold.pt", map_location="cpu", weights_only=False)
    torch.save({**state, "frag": {"tol_da": 0.02, "depth": 3}}, tmp / "x" / "other.pt")
    with pytest.raises(ValueError, match="trained on codes"):
        judge.Scorer(tmp / "x" / "other.pt")


# ---- from the bench to a query file ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def chain(judged):
    """Phase 1 again with the judge's score, the pack with its checkpoint."""
    from casmi26.zero import rank, table

    ph, w, tmp = judged["ph"], judged["w"], judged["tmp"]
    out = tmp / "rank"
    info = frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", out, procs=2, judge=tmp / "x" / "judge_fold.pt")
    t = table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], out, frag=out)
    res = rank.run(out, w["folds"], ph["tmp"] / "bench", out, procs=2, rounds=30)
    pack = tmp / "pack"
    shutil.copytree(ph["pack"], pack)
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(out / name, pack / name)
    shutil.copy(tmp / "x" / "judge_fold.pt", pack / "judge_all.pt")    # the copy the bench used, so that the two can be compared
    return {"frag": info, "table": t, "rank": res, "pack": pack, "out": out}


def test_the_bench_gets_the_judges_score(judged, chain):
    from casmi26.zero import table

    ph, w, tmp, t, res = judged["ph"], judged["w"], judged["tmp"], chain["table"], chain["rank"]
    rows = pd.read_parquet(chain["out"] / "frag_rows.parquet")
    plain = pd.read_parquet(ph["tmp"] / "rank" / "frag_rows.parquet")
    pd.testing.assert_frame_equal(rows.drop(columns="x"), plain)       # the judge adds a column and changes nothing
    assert rows["x"].dtype == np.float32 and rows["x"].notna().mean() > 0.95 and chain["frag"]["judge"]["copy"] == "fold"
    assert any(line.startswith("ZFRAG judge") for line in frag.lines(chain["frag"]))
    # the score is the module's own: the judge's values of the query's peaks, summed over the candidate's codes
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    scorer = judge.Scorer(tmp / "x" / "judge_fold.pt")
    mols = rows["mol"].drop_duplicates().iloc[[0, 5, 17]].tolist()
    queries = [data.query_rows(index[m], frag.MAX_SPEC) for m in mols]
    values = scorer.values(data, [*queries, np.zeros(0, np.int64)])
    assert values[-1].shape == (0, frag.N_CODES)
    for m, q, v in zip(mols, queries, values):
        g = rows[rows["mol"] == m]
        toks = judge.query_tokens(data, q, scorer.cfg)
        assert v.shape == (int((data.off[q + 1] - data.off[q]).sum()), frag.N_CODES) and v.dtype == np.float32
        silent = np.setdiff1d(np.arange(len(v)), toks["pk"])
        assert not v[silent].any() and np.abs(v[toks["pk"]]).sum() > 0                  # a peak the tokens leave out is worth nothing
        frs = [frag.pieces(s) for s in g["smiles"]]
        codes = frag.query_codes(frs, frag.spectra_of(data, q))
        assert np.allclose(judge.Scorer.score(codes, v), g["x"].to_numpy(), atol=1e-4)
    # the same on one core
    frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "rank1", procs=1, judge=tmp / "x" / "judge_fold.pt")
    pd.testing.assert_frame_equal(rows, pd.read_parquet(tmp / "rank1" / "frag_rows.parquet"))

    # ---- the table and the rankers
    assert set(table.JUDGE) <= set(t.columns) and table.features("K", t.columns) == table.FEATURES["K"] + table.FRAG + table.FEAS + table.JUDGE
    assert table.features("P", t.columns, without=("judge",)) == table.FEATURES["P"] + table.FRAG + table.FEAS
    assert table.features("K", ph["table"].columns) == table.FEATURES["K"] + table.FRAG + table.FEAS                 # a table without the judge
    assert len(table.features("K", t.columns)) <= 40 and dict(zip(table.JUDGE, table.monotone(table.JUDGE))) == {"x": 1, "x_z": 1}
    per = t.dropna(subset=["x"]).groupby(["mol", "smiles"])["x"].nunique()
    assert per.max() == 1 and t["x"].notna().mean() > 0.95
    g = t[t["gid"] == t["gid"].iloc[0]]
    if g["x"].notna().sum() > 1 and g["x"].std(ddof=0) > 1e-6:
        assert np.allclose(g["x_z"], (g["x"] - g["x"].mean()) / g["x"].std(ddof=0), atol=1e-4)
    j = t.attrs["info"]["judge"]
    assert j["with_value"] > 0.95 and set(j["sets"]) == {"x", "frag_pars", "logit"}
    assert all(d["first"] > d["chance"] + 0.1 for d in j["sets"]["x"].values())                        # spectra made of pieces
    assert j["sets"]["frag_pars"] == t.attrs["info"]["frag"]["sets"] == ph["table"].attrs["info"]["frag"]["sets"]
    assert any(line.startswith("ZTABLE judge") for line in table.lines(t.attrs["info"]))
    assert res["optional"] == ["frag", "feas", "judge"] and res["features"]["K"] == table.features("K", t.columns)
    assert {"ranker K and P", "ranker without frag", "ranker without judge"} <= set(res["variants"])
    assert sum(res["gain"]["P"].get(c, 0.0) for c in table.FRAG + table.FEAS + table.JUDGE) > 0.1


def test_a_query_file_gets_the_judges_score(judged, chain):
    from casmi26.zero import infer, table

    ph, tmp, pack = judged["ph"], judged["tmp"], chain["pack"]
    out = tmp / "main" / "submission.csv"
    info = infer.run(ph["test"], pack, out, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["judge"]["copy"] == "fold" and info["judge"]["with_value"] > 0.95
    assert any("the judge" in line for line in infer.lines(info) if line.startswith("ZINFER fragments"))
    got = pd.read_parquet(out.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = chain["table"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100
    assert np.allclose(both["x"], both["x_q"], atol=1e-3, equal_nan=True) and np.allclose(both["x_z"], both["x_z_q"], atol=1e-3, equal_nan=True)
    assert np.allclose(both["frag_pars"], both["frag_pars_q"], atol=1e-6, equal_nan=True)
    assert set(json.loads((pack / "rank.json").read_text())["features"]["K"]) <= set(got.columns)
    assert pd.read_csv(out)["molecule_id"].tolist() == ph["asked"]

    # ---- a pack whose rankers read the judge and that lacks its checkpoint: the run stops, or says what it does instead
    bare = tmp / "pack_bare"
    shutil.copytree(pack, bare)
    (bare / "judge_all.pt").unlink()
    with pytest.raises(FileNotFoundError):
        infer.run(ph["test"], bare, tmp / "bare" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, device="cpu")
    soft = infer.run(ph["test"], bare, tmp / "bare" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="stage", device="cpu")
    assert soft["fallbacks"] == ["the judge"] and soft["molecules"] == len(ph["asked"])
    lost = pd.read_parquet(tmp / "bare" / "zinfer_candidates.parquet")
    assert lost["x"].isna().all() and lost["x_z"].isna().all() and lost["frag_pars"].notna().mean() > 0.95

    # ---- a pack of Phase 1 without the judge does not ask for it
    old = infer.run(ph["test"], ph["pack"], tmp / "old" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
    assert "judge" not in old and "x" not in pd.read_parquet(tmp / "old" / "zinfer_candidates.parquet").columns and "fragments" in old
