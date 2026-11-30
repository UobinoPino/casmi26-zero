"""The judge X1 on the bench and on a query file, next to the judge of two bits (casmi26.zero.frag --judges,
casmi26.zero.table --judge, casmi26.zero.variants, casmi26.zero.infer).

What must hold: two judges score the same candidates in one job, each as it would alone, and nothing else of the job
changes; a table reads the judge it is told; the choices are set side by side with what each list scores without its
judge; a pack whose judge reads rich codes gives a query file the scores the bench gave.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi26.zero import frag, judge, variants, xrich
from casmi26.zero.encoder import Data
from test_zero_x1 import x1  # noqa: F401  (the rich data and the two copies of a rich judge)


@pytest.fixture(scope="module")
def compared(x1):  # noqa: F811
    from casmi26.zero import rank, table

    jd, w, tmp = x1["jd"], x1["w"], x1["tmp"]
    ph = jd["ph"]
    two, rich = jd["tmp"] / "x" / "judge_fold.pt", tmp / "x" / "judge_fold.pt"
    out = tmp / "rank"
    info = frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", out, procs=2, judges=(f"base={two}", f"x1={rich}"))
    tables, ranks = {}, {}
    for name in ("base", "x1"):
        tables[name] = table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], out / name, frag=out, judge=name)
        ranks[name] = rank.run(out / name, w["folds"], ph["tmp"] / "bench", out / name, procs=2, rounds=30)
    return {"info": info, "out": out, "two": two, "rich": rich, "tables": tables, "ranks": ranks}


def test_two_judges_score_the_same_candidates(x1, compared, capsys):  # noqa: F811
    jd, w, tmp, out = x1["jd"], x1["w"], x1["tmp"], compared["out"]
    ph = jd["ph"]
    rows = pd.read_parquet(out / "frag_rows.parquet")
    # each judge says what it says alone, as the one judge of a job; nothing else of the job changes
    frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "alone", procs=2, judge=compared["two"])
    alone = pd.read_parquet(tmp / "alone" / "frag_rows.parquet")
    pd.testing.assert_frame_equal(rows.drop(columns=["x_base", "x_x1"]), alone.drop(columns="x"))
    assert np.allclose(rows["x_base"], alone["x"], atol=1e-5, equal_nan=True)
    solo = frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "solo", procs=1, judge=compared["rich"])     # a rich judge alone, one core
    assert solo["judge"]["rich"] == 1 and np.allclose(pd.read_parquet(tmp / "solo" / "frag_rows.parquet")["x"], rows["x_x1"], atol=1e-5, equal_nan=True)
    assert rows["x_x1"].dtype == np.float32 and rows["x_x1"].notna().mean() > 0.95 and not np.allclose(rows["x_x1"].fillna(0), rows["x_base"].fillna(0))
    # the score is the module's own: the rich judge's values of the query's peaks, summed over the candidate's rich codes
    data = Data(w["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    scorer = judge.Scorer(compared["rich"])
    for m in rows["mol"].drop_duplicates().iloc[[0, 5, 17]].tolist():
        q = data.query_rows(index[m], frag.MAX_SPEC)
        v = scorer.values(data, [q])[0]
        g = rows[rows["mol"] == m]
        codes = xrich.query_codes([frag.pieces(s) for s in g["smiles"]], frag.spectra_of(data, q))
        assert v.shape[1] == xrich.N_VALUES and np.allclose(judge.total(v, codes), g["x_x1"].to_numpy(), atol=1e-4)
    info = compared["info"]
    assert set(info["judges"]) == {"base", "x1"} and info["judges"]["x1"]["rich"] == 1 and "rich" not in info["judges"]["base"] and "judge" not in info
    text = "\n".join(frag.lines(info))
    assert "ZFRAG judge base (fold copy" in text and "ZFRAG judge x1 (fold copy, step 300, rich codes)" in text
    # refusals: a name twice, a name without its checkpoint, rich values on codes of two bits
    for bad in ((f"a={compared['two']}", f"a={compared['rich']}"), ("x1",)):
        with pytest.raises(ValueError, match="judge|--judges"):
            frag.run(w["cache"], w["folds"], ph["tmp"] / "bench", tmp / "bad", procs=1, judges=bad)
    with pytest.raises(ValueError, match="rich codes"):
        frag.judged([frag.pieces("CCO")], [np.zeros((1, 3), np.uint8)], np.zeros((3, xrich.N_VALUES), np.float32))
    frag.cli(["--cache", str(w["cache"]), "--folds", str(w["folds"]), "--lanes", str(ph["tmp"] / "bench"), "--out", str(tmp / "cli"), "--limit", "5",
              "--judges", f"x1={compared['rich']}"])
    assert "x_x1" in pd.read_parquet(tmp / "cli" / "frag_rows.parquet").columns and "ZFRAG judge x1" in capsys.readouterr().out


def test_a_table_reads_the_judge_it_is_told(x1, compared):  # noqa: F811
    from casmi26.zero import table

    jd, w, out = x1["jd"], x1["w"], compared["out"]
    ph = jd["ph"]
    rows = pd.read_parquet(out / "frag_rows.parquet")
    for name in ("base", "x1"):
        t = compared["tables"][name]
        both = t.merge(rows[["mol", "smiles", f"x_{name}"]], on=["mol", "smiles"], how="left")
        assert np.allclose(both["x"], both[f"x_{name}"], atol=1e-6, equal_nan=True) and set(table.JUDGE) <= set(t.columns)
        assert t.attrs["info"]["judge"]["name"] == name and any(line.startswith(f"ZTABLE judge ({name})") for line in table.lines(t.attrs["info"]))
        res = compared["ranks"][name]
        assert "judge" in res["optional"] and {"ranker K and P", "ranker without judge"} <= set(res["variants"])
    drop = ["x", "x_z"]
    pd.testing.assert_frame_equal(compared["tables"]["base"].drop(columns=drop), compared["tables"]["x1"].drop(columns=drop))
    # the table of the judge of two bits is the table of the job that ran with it alone
    ref_path = jd["tmp"] / "rank" / "table.parquet"                    # written when the judge's own tests ran in this session
    if ref_path.exists():
        ref, got = pd.read_parquet(ref_path), pd.read_parquet(out / "base" / "table.parquet")
        assert len(ref) == len(got) and np.allclose(ref["x"], got["x"], atol=1e-5, equal_nan=True)
    # a judge the rows do not hold; rows of several judges and no name: a table without a judge
    with pytest.raises(ValueError, match="x_nope"):
        table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], frag=out, judge="nope")
    with pytest.raises(ValueError, match="needs --frag"):
        table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], judge="x1")
    bare = table.build(w["folds"], ph["tmp"] / "bench", ph["tmp"] / "rank", w["cache"], frag=out)
    assert "x" not in bare.columns and "judge" not in bare.attrs["info"]
    # side by side: every choice with what its list scores without its judge
    res = variants.compare(variants.read(out, ["base", "x1", "missing"]))
    assert res["reference"] == "base" and set(res["runs"]) == {"base", "x1"} and "ranker without judge" in res["runs"]["x1"]
    text = "\n".join(variants.lines(res, ["missing"]))
    assert text.count("without the judge") == 2 and "ZVAR x1" in text and "not finished, left out: missing" in text


def test_a_query_file_gets_a_rich_judges_score(x1, compared):  # noqa: F811
    from casmi26.zero import infer

    jd, tmp, out = x1["jd"], x1["tmp"], compared["out"]
    ph = jd["ph"]
    pack = tmp / "pack"
    shutil.copytree(ph["pack"], pack)
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(out / "x1" / name, pack / name)
    shutil.copy(compared["rich"], pack / "judge_all.pt")               # the copy the bench used, so that the two can be compared
    sub = tmp / "main" / "submission.csv"
    info = infer.run(ph["test"], pack, sub, pubchem=ph["w"]["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["judge"]["rich"] == 1 and info["judge"]["with_value"] > 0.95
    got = pd.read_parquet(sub.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = compared["tables"]["x1"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(ph["asked"])]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100
    assert np.allclose(both["x"], both["x_q"], atol=1e-3, equal_nan=True) and np.allclose(both["x_z"], both["x_z_q"], atol=1e-3, equal_nan=True)
    assert np.allclose(both["frag_pars"], both["frag_pars_q"], atol=1e-6, equal_nan=True)                # frag's codes: the first two bits
    assert set(json.loads((pack / "rank.json").read_text())["features"]["K"]) <= set(got.columns)
    assert pd.read_csv(sub)["molecule_id"].tolist() == ph["asked"]
    # one core gives the same file
    one = infer.run(ph["test"], pack, tmp / "one" / "submission.csv", pubchem=ph["w"]["pubchem"], procs=1, errors="raise", device="cpu")
    assert one["judge"]["rich"] == 1 and (tmp / "one" / "submission.csv").read_text() == sub.read_text()
