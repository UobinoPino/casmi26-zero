"""casmi26.zero.faketest: a stand-in for the hidden test from the panel's gold, in the competition's files."""

import pandas as pd
import pyarrow.parquet as pq
import pytest

from casmi26 import synthetic
from casmi26.zero import faketest


@pytest.fixture()
def world(tmp_path):
    comp = synthetic.make(tmp_path / "comp")
    (comp / "sample_submission.csv").write_text("molecule_id,smiles\nm000,C\nm001,C\n")
    (comp / "notes.txt").write_text("x\n")
    tr = pd.read_parquet(comp / "train.parquet")
    m = tr.groupby("inchikey14").agg(smiles=("smiles", "first"), libs=("ingest_lib", lambda s: set(s))).reset_index()
    m["mol"] = m["inchikey14"]
    m["mass"] = 300.0
    m["role"] = ["gold" if faketest.GOLD_LIB in s else "silver" if "enveda-180" in s else "train" for s in m["libs"]]
    m["fold"] = 0
    m.loc[m["role"].eq("gold").cumsum().eq(1) & m["role"].eq("gold"), "fold"] = -1      # one sealed gold molecule
    folds = tmp_path / "folds"
    folds.mkdir()
    m.drop(columns="libs").to_parquet(folds / "molecules.parquet", index=False)
    return comp, folds, tr, m


def test_ids_keep_the_examples_form():
    assert faketest.ids_like(["m000", "m001"], 2) == ["m900001", "m900002"]
    assert faketest.ids_like(["abc"], 1) == ["fake000001"]


def test_the_stand_in_is_gold_in_the_tests_schema_and_leaves_train(world, tmp_path):
    comp, folds, tr, m = world
    gold = m[m["role"].isin(faketest.ROLES) & (m["fold"] >= 0)]
    n = len(gold)
    assert (gold["role"] == "silver").any()
    info = faketest.build(comp, folds, tmp_path / "ds", n=n, owner="OWNER")
    out = tmp_path / "ds"
    test = pq.read_table(out / "test.parquet")
    assert test.schema.equals(pq.read_schema(comp / "test.parquet"))
    t = test.to_pandas()
    assert t["molecule_id"].nunique() == n and t["spectrum_id"].is_unique
    assert not set(t["molecule_id"]) & set(pd.read_parquet(comp / "test.parquet")["molecule_id"])
    truth = pd.read_csv(tmp_path / "ds-truth.csv")
    assert set(truth["inchikey14"]) == set(gold["inchikey14"]) and not (out / "ds-truth.csv").exists()
    sealed = set(m.loc[m["fold"] == -1, "inchikey14"])
    assert not sealed & set(truth["inchikey14"])
    left = pd.read_parquet(out / "train.parquet")
    assert not set(left["inchikey14"]) & set(gold["inchikey14"])
    assert len(left) + info["train_dropped"] == len(tr)
    expect = tr[tr["inchikey14"].isin(set(gold["inchikey14"])) & tr["ingest_lib"].isin(faketest.QUERY_LIBS)]
    assert len(t) == len(expect)
    sub = pd.read_csv(out / "sample_submission.csv")
    assert list(sub.columns) == ["molecule_id", "smiles"] and set(sub["molecule_id"]) == set(t["molecule_id"])
    assert (out / faketest.MARKER).exists() and (out / "notes.txt").exists()
    assert '"OWNER/enveda-casmi26-molecule-id-mass-spectra"' in (out / "dataset-metadata.json").read_text()


def test_keep_train_and_refusals(world, tmp_path):
    comp, folds, tr, m = world
    faketest.build(comp, folds, tmp_path / "k", n=2, keep_train=True)
    assert pq.read_metadata(tmp_path / "k" / "train.parquet").num_rows == len(tr)
    with pytest.raises(FileExistsError):
        faketest.build(comp, folds, tmp_path / "k", n=2)
    with pytest.raises(ValueError, match="only"):
        faketest.build(comp, folds, tmp_path / "big", n=999)


def test_score_reads_a_submission(world, tmp_path, capsys):
    comp, folds, tr, m = world
    faketest.build(comp, folds, tmp_path / "ds", n=3, seed=1)
    truth = pd.read_csv(tmp_path / "ds-truth.csv")
    sub = pd.DataFrame({"molecule_id": truth["molecule_id"], "smiles": ["C;" + s for s in truth["smiles"]]})
    sub.to_csv(tmp_path / "sub.csv", index=False)
    assert faketest.score(tmp_path / "ds-truth.csv", tmp_path / "sub.csv") == pytest.approx(0.5)
    assert "ZFAKE score: MRR@25 0.5000" in capsys.readouterr().out


def test_gold_comes_first_then_silver(world):
    comp, folds, tr, m = world
    ok = m[m["fold"] >= 0]
    n_gold = int((ok["role"] == "gold").sum())
    pick = faketest.choose(m, n_gold + 1, 0, 0, 2000)
    assert (pick["role"] == "gold").sum() == n_gold and (pick["role"] == "silver").sum() == 1
    assert len(faketest.choose(m, 1, 0, 0, 2000)) == 1 and faketest.choose(m, 1, 0, 0, 2000)["role"].iloc[0] == "gold"
