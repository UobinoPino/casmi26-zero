"""Rank fusion of submissions."""

import pandas as pd

from casmi26.fuse import fuse, fuse_lists, main


def test_fusion_weights_ties_and_tautomers():
    a = ["CCO", "CC(C)=O", "CCN"]  # the heavy list
    b = ["C=C(C)O", "CCO", "CCC"]  # acetone's enol is acetone for the metric
    out = fuse_lists([a, b], [0.7, 0.3], k=2.0)
    assert out[:2] == ["CCO", "CC(C)=O"] and len(out) == 4  # enol merged with acetone
    assert fuse_lists([a, b], [0.3, 0.7], k=2.0)[0] == "C=C(C)O"
    assert fuse_lists([a, b], [0.3, 0.7], k=2.0, protect=1)[0] == "C=C(C)O"
    assert fuse_lists([a, b], [0.7, 0.3], k=2.0, protect=3)[:3] == a


def test_fuse_cli(tmp_path):
    ids = ["m1", "m2"]
    pd.DataFrame({"molecule_id": ids, "smiles": ["CCO;CCN", "C"]}).to_csv(
        tmp_path / "a.csv", index=False
    )
    pd.DataFrame({"molecule_id": ids, "smiles": ["CCN;CCO", "CC"]}).to_csv(
        tmp_path / "b.csv", index=False
    )
    out = main(["--sub", f"{tmp_path / 'a.csv'}=0.8", "--sub", f"{tmp_path / 'b.csv'}=0.2",
                "--out", str(tmp_path / "f.csv")])  # fmt: skip
    df = pd.read_csv(out)
    assert list(df["molecule_id"]) == ids and df["smiles"][0].split(";")[0] == "CCO"
    assert fuse([(df, 1.0)])["smiles"].tolist() == df["smiles"].tolist()


def test_insert_never_moves_a_pick_down():
    from casmi26.fuse import insert_list

    guesses = ["CCO", "CCN", "CCC", "CCCl", "CCBr", "CCI"]
    # a pick engine B already ranks first stays first; the other pick still takes its slot
    out = insert_list(guesses, ["CCO", "c1ccccc1"], [3, 6])
    assert out[0] == "CCO" and out[5] == "c1ccccc1" and out.count("CCO") == 1
    # a pick ranked below its slot moves up to it
    out = insert_list(guesses, ["CCI"], [3])
    assert out[:4] == ["CCO", "CCN", "CCI", "CCC"] and len(out) == 6
    # a tautomer counts as the same structure (acetone's enol at 2 stays above slot 3)
    out = insert_list(["CCO", "C=C(C)O", "CCN"], ["CC(C)=O"], [3])
    assert out == ["CCO", "C=C(C)O", "CCN"]
