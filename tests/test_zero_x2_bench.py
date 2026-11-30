"""The judge X2 on the bench and on a query file (casmi26.zero.frag with a judge that reads a simulator,
casmi26.zero.infer with a pack that holds one).

What must hold: the bench gives the judge the bytes of the simulator it was trained next to, whether that simulator
also gives a column of its own (it then runs once for both) or is there for the judge alone; the score is the module's
own; no other simulator is taken for it; a pack whose judge reads a simulator gives a query file the scores the bench
gave, with the simulator among the pack's columns or as judge_sim_all.pt.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import frag, judge, sim, xrich
from casmi26.zero.encoder import Data
from test_zero_x2 import x2  # noqa: F401  (the simulator, its bytes and the two copies of the judge that reads them)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def benched(x2):  # noqa: F811
    """The bench's candidates scored by the judges X1 and X2 next to each other, X2's simulator there for it alone; and
    by X2 as the one judge of a job whose simulator also gives the column s. A table and its rankers of each."""
    from casmi26.zero import rank, table

    x1, jd, w, tmp = x2["x1"], x2["jd"], x2["w"], x2["tmp"]
    ph = jd["ph"]
    ck = {"x1": x1["tmp"] / "x" / "judge_fold.pt", "x2": tmp / "x" / "judge_fold.pt", "s2": tmp / "sim-s2" / "sim_fold.pt"}
    args = (w["cache"], w["folds"], ph["tmp"] / "bench")
    two = frag.run(*args, tmp / "rank2", procs=2, judges=(f"x1={ck['x1']}", f"x2={ck['x2']}"), judge_sims=(f"s2={ck['s2']}",))
    one = frag.run(*args, tmp / "rank1", procs=2, judge=ck["x2"], sim=ck["s2"])
    tables, ranks = {}, {}
    for name, out, kw in (("two", tmp / "rank2", {"judge": "x2"}), ("one", tmp / "rank1", {})):
        tables[name] = table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], out / "t", frag=out, **kw)
        ranks[name] = rank.run(out / "t", w["folds"], ph["tmp"] / "bench", out / "t", procs=2, rounds=30)
    return {"ck": ck, "args": args, "two": two, "one": one, "tables": tables, "ranks": ranks}


def test_the_bench_gives_the_judge_its_simulators_bytes(x2, benched, capsys):  # noqa: F811
    w, tmp, ck, args = x2["w"], x2["tmp"], benched["ck"], benched["args"]
    two, one = pd.read_parquet(tmp / "rank2" / "frag_rows.parquet"), pd.read_parquet(tmp / "rank1" / "frag_rows.parquet")
    assert {"x_x1", "x_x2"} <= set(two.columns) and "s" not in two.columns and not [c for c in two.columns if c.startswith("sim_")]
    assert {"x", "s"} <= set(one.columns) and two["x_x2"].notna().mean() > 0.95 and two["x_x2"].dtype == np.float32
    # the same score whether the simulator is there for the judge alone or gives the column s in the same pass
    assert np.allclose(two["x_x2"], one["x"], atol=1e-4, equal_nan=True) and not np.allclose(two["x_x2"].fillna(0), two["x_x1"].fillna(0))
    # the judge X1 next to it says what it says alone, and the column s is the simulator's own
    frag.run(*args, tmp / "alone", procs=2, judge=ck["x1"], sim=ck["s2"])
    alone = pd.read_parquet(tmp / "alone" / "frag_rows.parquet")
    assert np.allclose(two["x_x1"], alone["x"], atol=1e-5, equal_nan=True) and np.allclose(one["s"], alone["s"], atol=1e-5, equal_nan=True)
    pd.testing.assert_frame_equal(one.drop(columns=["x", "s"]), alone.drop(columns=["x", "s"]))
    # among several simulators compared (--sims) it is found by its weights, whatever it is called there
    named = frag.run(*args, tmp / "named", procs=2, limit=40, judges=(f"x2={ck['x2']}",), sims=(f"mine={ck['s2']}",))
    got = pd.read_parquet(tmp / "named" / "frag_rows.parquet")
    both = got.merge(two[["mol", "smiles", "x_x2"]], on=["mol", "smiles"], suffixes=("", "_ref"))
    assert len(both) == len(got) > 50 and np.allclose(both["x_x2"], both["x_x2_ref"], atol=1e-4, equal_nan=True) and "sim_mine" in got.columns
    assert named["judges"]["x2"]["shares"] == "s2"
    # the score is the module's own: the judge's values, summed over the rich codes joined with the simulator's bytes
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    scorer, sc = judge.Scorer(ck["x2"]), sim.Scorer(ck["s2"])
    assert scorer.shares["weights"] == sim.fingerprint(sc.model) != sim.fingerprint(sim.Scorer(tmp / "sim-s2" / "sim_all.pt").model)
    for m in two["mol"].drop_duplicates().iloc[[0, 5, 17]].tolist():
        q = data.query_rows(index[m], frag.MAX_SPEC)
        v = scorer.values(data, [q])[0]
        g = two[two["mol"] == m]
        smiles = g["smiles"].tolist()
        spectra = frag.spectra_of(data, q)
        codes = xrich.query_codes([frag.pieces(s) for s in smiles], spectra)
        share, lost, _ = sim.peak_table([sc.model], [sim.struct_of(s, sc.cfg) for s in smiles], spectra, data.row_energy[q], data.row_inst[q], CPU)
        by = xrich.share_bytes(share[0], lost[0], [len(mz) for mz, *_ in spectra])
        assert v.shape[1] == 74 and np.allclose(judge.total(v, xrich.join(codes, by)), g["x_x2"].to_numpy(), atol=1e-3, equal_nan=True)
    info = benched["two"]
    assert info["judges"]["x2"]["shares"] == "s2" and "shares" not in info["judges"]["x1"]
    text = "\n".join(frag.lines(info))
    assert "ZFRAG judge x2 (fold copy, step 300, rich codes, with the simulator s2)" in text and "ZFRAG judge x1 (fold copy, step 300, rich codes)" in text
    # no other simulator is taken for it: none given, or the same simulator's other copy
    for kw in ({}, {"sim": tmp / "sim-s2" / "sim_all.pt"}, {"judge_sims": (f"s2={tmp / 'sim-s2' / 'sim_all.pt'}",)}):
        with pytest.raises(ValueError, match="is not among the simulators given"):
            frag.run(*args, tmp / "bad", procs=1, limit=5, judge=ck["x2"], **kw)
    with pytest.raises(ValueError, match="no bytes of it"):
        frag.judged([frag.pieces("CCO")], [np.zeros((1, 3), np.uint16)], np.zeros((3, 74), np.float32))
    with pytest.raises(ValueError, match="bytes of shape"):
        frag.judged([frag.pieces("CCO")], [np.zeros((1, 3), np.uint16)], np.zeros((3, 74), np.float32), np.zeros((1, 2), np.uint8))
    capsys.readouterr()
    frag.cli(["--cache", str(args[0]), "--folds", str(args[1]), "--lanes", str(args[2]), "--out", str(tmp / "cli"), "--limit", "5",
              "--judges", f"x2={ck['x2']}", "--judge-sims", f"s2={ck['s2']}"])
    said = capsys.readouterr().out
    assert "x2 reads s2 (its own pass)" in said and "ZFRAG judge x2" in said and "x_x2" in pd.read_parquet(tmp / "cli" / "frag_rows.parquet").columns


@pytest.mark.parametrize("name", ["two", "one"])
def test_a_query_file_gets_the_score_of_a_judge_that_reads_a_simulator(x2, benched, name):  # noqa: F811
    from casmi26.zero import infer

    jd, tmp, ck = x2["jd"], x2["tmp"], benched["ck"]
    ph = jd["ph"]
    out = tmp / ("rank2" if name == "two" else "rank1") / "t"
    pack = tmp / f"pack-{name}"
    shutil.copytree(ph["pack"], pack)
    for f in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(out / f, pack / f)
    read = {c for v in json.loads((pack / "rank.json").read_text())["features"].values() for c in v}
    assert "x" in read and ("s" in read) == (name == "one")
    shutil.copy(ck["x2"], pack / "judge_all.pt")                       # the copies the bench used, so that the two can be compared
    shutil.copy(ck["s2"], pack / "judge_sim_all.pt")
    (pack / "sim_all.pt").unlink(missing_ok=True)
    if name == "one":                                                  # the rankers read the simulator too: the judge's is the column's
        shutil.copy(ck["s2"], pack / "sim_all.pt")
    sub = tmp / f"main-{name}" / "submission.csv"
    info = infer.run(ph["test"], pack, sub, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["judge"]["shares"] == "s2" and info["judge"]["with_value"] > 0.95
    assert info["judge"]["shares_from"] == ("the simulator of the column s" if name == "one" else "its own simulator in the pack")
    assert f"step 300, reading the simulator s2: {info['judge']['shares_from']}) scored" in "\n".join(infer.lines(info))
    got = pd.read_parquet(sub.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = benched["tables"][name]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100
    assert np.allclose(both["x"], both["x_q"], atol=2e-3, equal_nan=True) and np.allclose(both["x_z"], both["x_z_q"], atol=2e-3, equal_nan=True)
    if name == "one":
        assert np.allclose(both["s"], both["s_q"], atol=1e-4, equal_nan=True)
    assert pd.read_csv(sub)["molecule_id"].tolist() == ph["asked"]
    if name == "two":
        # the pack without the judge's simulator, or with another one under its name: said, and the list is made without the judge's score
        (pack / "judge_sim_all.pt").unlink()
        gone = infer.run(ph["test"], pack, tmp / "gone" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=2, errors="stage", device="cpu")
        assert any("the judge's simulator" in f for f in gone["fallbacks"]) and pd.read_csv(tmp / "gone" / "submission.csv")["molecule_id"].tolist() == ph["asked"]
        assert "NO judge: its score is missing for every candidate" in "\n".join(infer.lines(gone))
        shutil.copy(tmp / "sim-s2" / "sim_all.pt", pack / "judge_sim_all.pt")
        with pytest.raises(Exception, match="is not the simulator the judge was trained next to"):
            infer.run(ph["test"], pack, tmp / "wrong" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
