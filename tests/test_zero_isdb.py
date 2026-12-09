"""ISDB-LOTUS (casmi26.zero.isdb): the bank reads the MGF of the in-silico database (a structure once per polarity, the
spectra of the precursor alone left out), a candidate's similarity is read against the predicted spectrum of the query's
polarity only, and on Phase 1 of the synthetic world the answers whose predicted spectrum looks like the query are
found by the lab."""
import json

import numpy as np
import pandas as pd
import pytest

from casmi26.spectra import Spectra
from casmi26.zero import isdb

PEAKS = [(81.07, 20.0), (95.05, 55.0), (109.1, 100.0), (137.06, 35.0), (163.08, 12.0)]


def _mgf(path, records):
    text = []
    for r in records:
        text += ["BEGIN IONS", f"CHARGE={r.get('charge', '1+')}", f"IONMODE={r['mode']}", "COLLISION_ENERGY=energySum", f"SMILES={r['smiles']}",
                 f"INCHIKEY={r['key']}-UHFFFAOYSA-N", f"PRECURSOR_MZ={r['prec']}", *[f"{a} {b} " for a, b in r["peaks"]], "END IONS", ""]
    path.write_text("\n".join(text) + "\n")


def test_the_bank_of_the_mgf(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _mgf(raw / isdb.FILES[0], [
        {"mode": "positive", "smiles": "C", "key": "AAAAAAAAAAAAAA", "prec": 201.1, "peaks": [(201.1, 100.0)]},       # the precursor alone
        {"mode": "positive", "smiles": "CC", "key": "BBBBBBBBBBBBBB", "prec": 201.1, "peaks": PEAKS + [(201.1, 80.0)]},
        {"mode": "positive", "smiles": "CC", "key": "BBBBBBBBBBBBBB", "prec": 201.1, "peaks": PEAKS},                   # a stereoisomer
    ])
    _mgf(raw / isdb.FILES[1], [{"mode": "negative", "charge": "1-", "smiles": "CCC", "key": "CCCCCCCCCCCCCC", "prec": 199.09,
                                "peaks": [(79.96, 100.0), (96.96, 40.0), (151.0, 70.0)]}])
    info = isdb.build(raw, tmp_path / "bank")
    assert info["spectra"] == 2 and info["few_peaks"] == 1 and info["files"][isdb.FILES[0]]["same_structure_again"] == 1
    bank = isdb.Bank(tmp_path / "bank")
    assert bank.keys == {"BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"}
    mz, it = bank.spectra([0]).peaks(0)
    assert mz.max() < 201.1 - 1.6 and len(mz) == len(PEAKS)                       # the precursor went with the cleaning
    q = isdb.ready(Spectra.from_lists([[a + 0.003 for a, _ in PEAKS], [50.0, 60.0, 70.0]], [[b for _, b in PEAKS], [1.0, 1.0, 1.0]]))
    got = isdb.Bank.best(bank, q, np.array([1, 1], np.int8), ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"])
    assert got[0] > 0.95 and np.isnan(got[1]) and np.isnan(got[2])                # no negative query: no similarity for C; D is not there
    neg = bank.best(q, np.array([-1, -1], np.int8), ["BBBBBBBBBBBBBB"])
    assert np.isnan(neg[0])
    either = bank.best(q, np.array([0, 0], np.int8), ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"])
    assert either[0] > 0.95 and 0 <= either[1] < 0.5
    with pytest.raises(FileNotFoundError):
        isdb.build(tmp_path / "nowhere", tmp_path / "x")


def test_centred():
    v = np.array([0.2, np.nan, 0.6, 0.5, np.nan])
    g = np.array([0, 0, 0, 1, 2])
    assert np.allclose(isdb.centred(v, g), [-0.2, 0.0, 0.2, 0.0, 0.0])


pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")
from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_lab_on_phase_1(chain, capsys):  # noqa: F811
    from casmi26.zero import rank
    from casmi26.zero.encoder import Data

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    t = pd.read_parquet(made / "table.parquet")
    data = Data(chain["cache"])
    index = {m: i for i, m in enumerate(data.mols["mol"].to_numpy(dtype=object))}
    pol = pd.read_parquet(chain["cache"] / "rows.parquet", columns=["pol"])["pol"].to_numpy()
    rng = np.random.default_rng(1)
    records, told = [], set()
    answers = t[t["y"] & t["mol"].isin(index)].drop_duplicates("key14")
    for m, key in zip(answers["mol"], answers["key14"]):          # the answer's predicted spectrum: one of its query's, moved a little
        if rng.random() > 0.7:
            continue
        r = int(data.query_rows(index[m], 8)[0])
        mz = np.asarray(data.mz[data.off[r]:data.off[r + 1]], np.float64)
        it = np.asarray(data.it[data.off[r]:data.off[r + 1]], np.float64) * rng.uniform(0.5, 1.5, len(mz))
        if len(mz) < 3:
            continue
        p = 1 if pol[r] >= 0 else -1
        records.append({"mode": "positive" if p > 0 else "negative", "charge": "1+" if p > 0 else "1-", "smiles": "C", "key": key,
                        "prec": float(data.row_prec[r]), "peaks": list(zip(mz + rng.normal(0, 0.003, len(mz)), it))})
        told.add(key)
    others = t[~t["y"] & ~t["key14"].isin(told)].drop_duplicates("key14").head(300)
    for key in others["key14"]:                                   # other candidates: peaks of nothing
        mz = np.sort(rng.uniform(50, 300, 8))
        records.append({"mode": "positive", "smiles": "C", "key": key, "prec": 400.0, "peaks": list(zip(mz, rng.uniform(1, 100, 8)))})
        records.append({"mode": "negative", "charge": "1-", "smiles": "C", "key": key, "prec": 398.0, "peaks": list(zip(mz, rng.uniform(1, 100, 8)))})
    raw = tmp / "isdb_raw"
    raw.mkdir()
    _mgf(raw / isdb.FILES[0], [r for r in records if r["mode"] == "positive"])
    _mgf(raw / isdb.FILES[1], [r for r in records if r["mode"] == "negative"])
    isdb.build(raw, tmp / "isdb_bank")
    info = isdb.score(tmp / "isdb_bank", chain["cache"], made, tmp / "isdb", procs=2)
    rows = pd.read_parquet(tmp / "isdb" / "isdb_rows.parquet")
    assert info["candidates"] == len(rows) > 0 and set(rows["key14"]) <= told | set(others["key14"])
    mine = rows["key14"].isin(told)
    assert rows.loc[mine, "isdb_best"].median() > rows.loc[~mine, "isdb_best"].median() + 0.3
    capsys.readouterr()
    res = isdb.lab(tmp / "isdb" / "isdb_rows.parquet", made, folds, tmp / "bench", tmp / "isdb", procs=2)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZISDB")]
    v = res["variants"]
    assert {"the list of Phase 1", "shipped + isdb 4", "shipped + isdb-c 4", "shipped + lotus 1", "shipped + lotus 1, K only",
            "shipped + isdb 8, K only", "shipped + isdb-c 2, K only"} <= set(v)
    assert any(x.startswith("ZISDB K") for x in said) and said[-1].startswith("ZISDB done")
    ship = [k for k in v if k.startswith("shipped evidence")][0]
    assert v["shipped + isdb 4"]["board"]["every"] > v[ship]["board"]["every"]               # the answers' spectra are there: the lists gain
    assert json.loads((tmp / "isdb" / "isdb_lab.json").read_text())["variants"].keys() == v.keys()
