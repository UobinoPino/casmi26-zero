"""K3: queries and their margin are never trained on; linked queries share a ranker fold; the holdout stays sealed."""
import json

import pandas as pd
import pytest

pytest.importorskip("rdkit")
from casmi26 import k3


def test_k3_marks_queries_margin_and_groups(tmp_path):
    smi = {"G1": "CCCCCCCCO", "G2": "c1ccccc1C(=O)O", "S1": "CC(N)C(=O)O", "B1": "OCC1OC(O)C(O)C(O)C1O",
           "B2": "CCCCCCCCCO", "T1": "c1ccccc1C(=O)OC", "T2": "C1CCNCC1", "T3": "CCCCCCCCCCO"}
    libs = {"G1": "enveda-np-examples", "G2": "enveda-np-examples", "S1": "enveda-180", "B1": "gnps", "B2": "gnps;mona",
            "T1": "gnps", "T2": "enveda-180", "T3": "mona"}
    role = {"G1": "gold", "G2": "gold", "S1": "silver"}
    K = lambda k: k.ljust(14, "X")
    smi = {K(k): v for k, v in smi.items()}; libs = {K(k): v for k, v in libs.items()}; role = {K(k): v for k, v in role.items()}
    rows = [dict(inchikey14=k, n_spec=3, libs=libs[k], metric_key=k, role=role.get(k, "train"), fold=1) for k in smi]
    data = tmp_path / "data"; data.mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "a.parquet")
    pd.DataFrame([dict(inchikey14=k, normalized_smiles=s, ingest_lib=libs[k].split(";")[0]) for k, s in smi.items()]
                 ).to_parquet(data / "train.parquet")
    sk = tmp_path / "splitk"; sk.mkdir()
    pd.DataFrame([dict(inchikey14=K("G1"), metric_key=K("G1"), role="gold", fold=-1), dict(inchikey14=K("G2"), metric_key=K("G2"), role="gold", fold=0),
                  dict(inchikey14=K("S1"), metric_key=K("S1"), role="silver", fold=2)]).to_csv(sk / "splitk_eval.csv", index=False)
    pd.DataFrame({"standard_inchi_key": [K(k) + "-UHFFFAOYSA-N" for k in ("B1", "B2", "T2")]}).to_csv(tmp_path / "coconut.csv", index=False)
    m = k3.build(data, sk, tmp_path / "a.parquet", tmp_path / "coconut.csv", tmp_path / "out", bronze=10, margin=0.5, sealed_bronze=0.0)
    ev = pd.read_csv(tmp_path / "out/splitk_eval.csv"); a = pd.read_parquet(tmp_path / "out/splitk_assignment.parquet")
    r = {k[:2]: v for k, v in zip(a.inchikey14, a.role)}; f = {k[:2]: v for k, v in zip(a.inchikey14, a.fold)}
    e = ev.assign(k=ev.inchikey14.str[:2]).set_index("k")
    assert r["B1"] == "bronze" and r["B2"] == "bronze"        # public natural products; T2 is an Enveda library's: not bronze
    assert r["T2"] == "train" and f["T2"] == 1
    assert r["T1"] == "margin" and r["T3"] == "margin"        # relatives of G2 and of G1 / B2
    assert all(f[k] == -1 for k in ("G1", "G2", "S1", "B1", "B2", "T1", "T3"))
    assert e.loc["G1", "group"] == e.loc["B2", "group"] and e.loc["B2", "fold"] == -1 == e.loc["G1", "fold"]   # linked to the sealed G1
    assert e.loc["G2", "fold"] in range(5) and e.loc["B2", "query_lib"] == "gnps" and e.loc["G2", "query_lib"] == "enveda-np-examples"
    assert json.loads((tmp_path / "out/splitk_manifest.json").read_text())["params"]["folds"] == 5 and m["never_trained_on"] == 7
