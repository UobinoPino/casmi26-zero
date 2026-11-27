"""Phase 3: the PubChem gate (casmi26.gate, HybridSearch.gated, validate --pubchem-gate)."""

import gzip
import itertools

import numpy as np
import pandas as pd
import pytest

from casmi26.gate import final_rank, insert_rows, parse_slots, replay, report
from casmi26.library import main as library_main
from casmi26.submission import validate as validate_submission
from casmi26.synthetic import truth
from casmi26.validate import main as validate_main


def test_insert_rows_and_final_rank_agree():
    n = 30  # longer than every slot (a shorter list gets late insertions appended at its end)
    table = pd.DataFrame({"smiles": [f"b{i}" for i in range(n)], "mkey": [f"b{i}" for i in range(n)]})
    rows = pd.DataFrame({"smiles": ["p0", "p1", "p2"], "mkey": ["p0", "p1", "p2"]})
    for slots, n_pc in itertools.product(["1", "2", "2,4,6", "3,6", "5,10", "10,15,20"], [0, 1, 3]):
        s = parse_slots(slots)
        out = insert_rows(table, rows.head(n_pc), s)
        assert len(out) == len(table) + min(n_pc, len(s))
        for b in range(n):  # every base answer position
            got = out.index[out["smiles"] == f"b{b}"][0] + 1
            assert final_rank(b + 1, np.nan, n_pc, s, True) == got
        for p in range(n_pc):  # every PubChem answer position
            hit = out.index[out["smiles"] == f"p{p}"]
            expect = final_rank(np.nan, p + 1, n_pc, s, True)
            assert (len(hit) and hit[0] + 1 == expect) or (not len(hit) and np.isnan(expect))
    assert final_rank(3, 1, 3, [2], False) == 3  # closed gate: nothing moves
    with pytest.raises(ValueError):
        parse_slots("0,2")


def test_replay_opens_only_where_the_gate_allows():
    frame = pd.DataFrame({
        "class": ["C1", "C2", "C3P", "C3P"], "rr": [1.0, 0.5, 0.0, 0.0], "rank": [1, 2, np.nan, np.nan],
        "gate_lib_max": [0.95, 0.2, 0.1, 0.1], "gate_gap": [3.0, 0.1, 1.0, -2.0], "gate_n_pc": [5, 5, 5, 5],
        "gate_rank_linear": [np.nan, np.nan, 1.0, 1.0], "gate_rank_fp": [np.nan, 2.0, 1.0, 3.0],
    })  # fmt: skip
    rr = replay(frame, lib=0.5, delta=0.0, slots=[2], order="linear")
    # C1: confident library match, closed; C2: open, pushed from 2 to 3; C3P: open once
    assert rr.tolist() == [1.0, pytest.approx(1 / 3), 0.5, 0.0]
    out = report(frame, probe=0.044, log=lambda m: None)
    assert out["best"]["change"] >= 0 and out["shares"]["C3P"] > 0


def _pubchem(tmp_path):
    from rdkit import Chem

    from casmi26.databases import build_pubchem, build_pubchem_smiles

    isomers = ["CCOC(=O)c1ccccc1", "CC(=O)OCc1ccccc1", "COC(=O)Cc1ccccc1", "Cc1ccc(C(=O)OC)cc1",
               "CC(C)(O)c1ccccc1O", "COc1ccccc1CC=O", "CCc1ccc(C(=O)O)cc1", "Cc1cccc(C)c1C(=O)O",
               "OCC1OC(O)C(O)C(O)C1O", "OC1OC(CO)C(O)C(O)C1O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
               "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
               "O=c1cc(-c2ccccc2O)oc2cc(O)cc(O)c12", "O=c1cc(-c2ccc(O)cc2)oc2ccc(O)c(O)c12"]  # fmt: skip
    with gzip.open(tmp_path / "keys.gz", "wt") as fh, gzip.open(tmp_path / "smi.gz", "wt") as fs:
        for cid, s in enumerate(isomers, start=1):
            m = Chem.MolFromSmiles(s)
            fh.write(f"{cid}\t{Chem.MolToInchi(m)}\t{Chem.MolToInchiKey(m)}\n")
            fs.write(f"{cid}\t{s}\n")
    build_pubchem(tmp_path / "keys.gz", tmp_path / "pubchem.parquet")
    out = tmp_path / "pubchem_smiles.parquet"
    build_pubchem_smiles(tmp_path / "smi.gz", tmp_path / "pubchem.parquet", out, row_group=3)
    return out, isomers


def test_gate_submission_and_validation(synthetic_data, tmp_path, monkeypatch):
    from casmi26 import paths
    from casmi26.fpmodel import random_model

    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    pubchem, isomers = _pubchem(tmp_path)
    coconut = ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1", "COC(=O)c1ccc(C)cc1"]
    pd.DataFrame({"smiles": coconut}).to_csv(tmp_path / "coconut.csv", index=False)
    random_model().save(tmp_path / "m.npz")
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "coconut.csv"),
              "--fp-model", str(tmp_path / "m.npz")]  # fmt: skip

    # submission: gate never opens -> exactly our list; always opens -> PubChem-only entries at 2
    plain = library_main([*common, "--out", str(tmp_path / "plain.csv")])
    closed = library_main([*common, "--out", str(tmp_path / "closed.csv"), "--pubchem-gate",
                           str(pubchem), "--set", "gate_delta=1e9"])  # fmt: skip
    pd.testing.assert_frame_equal(pd.read_csv(plain), pd.read_csv(closed))
    opened = library_main([*common, "--out", str(tmp_path / "open.csv"), "--pubchem-gate",
                           str(pubchem), "--set", "gate_delta=-1e9", "--set", "gate_lib=2",
                           "--set", "gate_slots=2", "--set", "gate_order=fp"])  # fmt: skip
    sub = pd.read_csv(opened)
    validate_submission(sub, list(truth()))
    base = pd.read_csv(plain).set_index("molecule_id")["smiles"]
    changed = 0
    for mid, field in zip(sub["molecule_id"], sub["smiles"]):
        ours, now = base[mid].split(";"), field.split(";")
        if now != ours:
            changed += 1
            assert now[0] == ours[0] and now[1] in isomers and now[1] not in coconut
    assert changed > 0

    # validation: records the gate's inputs, class C3P, and replays the grid
    record = validate_main(["--data", str(synthetic_data), "--out-dir", str(tmp_path),
                            "--method", "hybrid", "--database", str(tmp_path / "coconut.csv"),
                            "--fp-model", str(tmp_path / "m.npz"), "--pubchem-gate", str(pubchem),
                            "--classes", "C1,C2,C3P", "--tag", "gate"])  # fmt: skip
    assert record["gate"] is not None and "C3P" in record["summary"]
    assert record["summary"]["C3P"]["mrr"] == 0.0  # our list cannot hold it: only PubChem does
    results = pd.read_csv(next(tmp_path.glob("*_gate.csv")))
    c3p = results[results["class"] == "C3P"]
    assert c3p["gate_answer_listed"].all() and c3p["gate_rank_fp"].notna().any()
    assert record["gate"]["best"]["change"] >= 0


def test_gate_picks_inserted_after_fusion(synthetic_data, tmp_path):
    """--gate-picks leaves our list alone and writes the picks; casmi26-fuse --insert puts them at
    the same positions as the gate itself would."""
    from casmi26.fpmodel import random_model
    from casmi26.fuse import insert, insert_list
    from casmi26.fuse import main as fuse_main

    assert insert_list(["a", "b", "c", "d"], ["x", "y"], [2, 4]) == ["a", "x", "b", "y", "c", "d"]
    assert insert_list(["a", "x", "b"], ["x"], [1]) == ["x", "a", "b"]  # moved, not doubled
    pubchem, _ = _pubchem(tmp_path)
    pd.DataFrame({"smiles": ["O=C(OCC)c1ccccc1", "OC(=O)Cc1ccc(C)cc1"]}).to_csv(
        tmp_path / "coconut.csv", index=False)  # fmt: skip
    random_model().save(tmp_path / "m.npz")
    common = ["--data", str(synthetic_data), "--database", str(tmp_path / "coconut.csv"),
              "--fp-model", str(tmp_path / "m.npz"), "--pubchem-gate", str(pubchem),
              "--set", "gate_delta=-1e9", "--set", "gate_lib=2", "--set", "gate_slots=2,4",
              "--set", "gate_order=linear"]  # fmt: skip
    gated = pd.read_csv(library_main([*common, "--out", str(tmp_path / "gated.csv")]))
    plain = library_main([*common, "--out", str(tmp_path / "plain.csv"),
                          "--gate-picks", str(tmp_path / "picks.csv")])  # fmt: skip
    picks = pd.read_csv(tmp_path / "picks.csv")
    assert len(picks) and set(picks["slots"]) == {"2,4"}
    ungated = pd.read_csv(library_main([*common[:6], "--out", str(tmp_path / "none.csv")]))
    pd.testing.assert_frame_equal(pd.read_csv(plain), ungated)  # our list untouched
    rebuilt, changed = insert(pd.read_csv(plain), picks)
    assert changed == len(picks)
    pd.testing.assert_frame_equal(rebuilt, gated)
    out = fuse_main(["--sub", f"{plain}=1", "--insert", str(tmp_path / "picks.csv"),
                     "--out", str(tmp_path / "fused.csv")])  # fmt: skip
    pd.testing.assert_frame_equal(pd.read_csv(out), gated)
