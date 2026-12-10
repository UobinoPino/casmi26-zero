from __future__ import annotations

import json

import numpy as np
import pandas as pd

from casmi26.zero import isodiag


def test_what_tells_two_isomers_apart():
    f = {s: isodiag.facts(s) for s in ("Oc1ccccc1C", "Oc1ccc(C)cc1", "COc1ccccc1", "OCc1ccccc1", "C1CCCCC1", "C=CCCCC",
                                       "c1ccc(Cc2ccccc2)cc1", "Cc1ccccc1-c1ccccc1", "CCO", "OC1C(O)C(O)C(CO)OC1Oc1ccccc1")}
    assert isodiag.kind(f["Oc1ccccc1C"], f["Oc1ccc(C)cc1"], True) == "position"          # the cresols: the same groups elsewhere
    assert isodiag.kind(f["COc1ccccc1"], f["OCc1ccccc1"], True) == "substituent"         # a methoxy against a hydroxyl
    assert isodiag.kind(f["C1CCCCC1"], f["C=CCCCC"], True) == "rings"
    assert isodiag.kind(f["c1ccc(Cc2ccccc2)cc1"], f["Cc1ccccc1-c1ccccc1"], True) == "skeleton"
    assert isodiag.kind(f["CCO"], f["Oc1ccccc1C"], False) == "other formula"
    assert isodiag.kind(None, f["CCO"], True) == "unread" and isodiag.facts("not a smiles") is None
    assert f["OC1C(O)C(O)C(CO)OC1Oc1ccccc1"]["sugar"] and not f["Oc1ccccc1C"]["sugar"]
    assert "methoxy 1>0" in isodiag.changed_groups(f["COc1ccccc1"], f["OCc1ccccc1"])
    assert isodiag.mcs_share(("Oc1ccccc1C", "Oc1ccc(C)cc1")) > 0.7 and np.isnan(isodiag.mcs_share(("CCO", "nope")))


def test_the_intensity_each_explains():
    mz = np.array([50.0, 60.0, 70.0, 80.0, 99.5])
    it = np.array([1.0, 2.0, 3.0, 4.0, 100.0])                     # the last peak is at the precursor: left out
    spectra = [(mz, it, 0, 100.0)]
    got = [np.array([[1, 1, 0, 0, 1], [1, 0, 2, 0, 1]], np.uint8)]
    v = isodiag.shares(got, spectra, 0, 1)
    assert np.allclose(v[:4], [0.1, 0.2, 0.3, 0.4]) and v[4] == 4
    assert np.isnan(isodiag.shares(got, [(mz[:0], it[:0], 0, 100.0)], 0, 1)[:4]).all()


def test_a_more_documented_challenger_from_another_set():
    a = pd.DataFrame({"lid": [0, 0, 0, 1, 1, 2, 2, 2], "set": ["K", "P", "P", "K", "P", "K", "P", "K"],
                      "final": [5.0, 4.0, 3.0, 5.0, 4.0, 5.0, 3.0, 4.0], "docs": [1.0, 6.0, 8.0, 7.0, 2.0, 2.0, 3.0, 0.0],
                      "y": [False, True, False, True, False, False, False, True], "formula": ["F", "F", "G", "F", "F", "F", "F", "F"]})
    L = pd.DataFrame({"first_row": [0, 3, 5], "place": [2, 1, 2], "sure": [0.5, 0.9, 0.7], "role": "gold"})
    C = isodiag.challengers(L, a)
    top = C[C["way"] == "top"].sort_values("lid")
    assert top["row"].tolist() == [1, 4, 6] and top["lead"].tolist() == [5.0, -5.0, 1.0] and top["place"].tolist() == [2, 2, 3]
    assert C.loc[C["way"] == "docs", "row"].sort_values().tolist() == [1, 4, 6]          # the other formula's 8 does not count
    said = []
    res = isodiag.cross(L, a, lambda v, r: float(np.mean(v)), said.append)
    d = res["gold top P"]
    assert d["more_if_first_right"] == 0.0 and d["more_if_answer"] == 1.0 and d["more_if_neither"] == 1.0
    assert abs(d["rules"]["0|1"]["board"] - (0.5 - 1 / 6) / 3) < 1e-4 and d["rules"]["0|1"]["changed"] == 2
    assert abs(d["rules"]["2|1"]["board"] - 0.5 / 3) < 1e-4 and d["rules"]["2|1"]["costs"] == 0
    assert d["rules"]["0|0.6"]["changed"] == 1                                            # list 2's first is surer than 0.6
    assert len(said) == 4 and all("of P" in x for x in said)


from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)


def test_the_pairs_of_phase_1(chain, capsys):  # noqa: F811
    from casmi26.zero import errs, rank

    tmp, folds = chain["tmp"], chain["w"]["folds"]
    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, folds, tmp / "bench", made, procs=2, rounds=40)
    capsys.readouterr()
    res = isodiag.run(made, folds, tmp / "bench", tmp / "iso", procs=2, cache=chain["cache"])
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZISO")]
    heads = [x.split("== ")[1].split(":")[0] for x in said if x.startswith("ZISO ==")]
    assert heads == ["pairs", "kinds", "chemistry", "spectrum", "votes", "gate", "crossdocs"]
    assert res["crossdocs"] == {} and "crossdocs_failed" not in res
    P = pd.read_parquet(tmp / "iso" / "isodiag_pairs.parquet")
    assert len(P) == res["pairs"] > 0 and set(P["pair"]) <= {"list", "set"} and set(P["kind"]) <= set(isodiag.KINDS)
    assert (P.loc[~P["isomer"], "kind"].isin(["other formula", "unread"])).all()
    assert (P.loc[P["pair"] == "set", "isomer"]).all() and (P["place"] > 1).all()
    assert (P["smiles_ans"] != P["smiles_first"]).all()
    sp = P[["spec_both", "spec_ans", "spec_first", "spec_neither"]].to_numpy()
    ok = np.isfinite(sp).all(1)
    assert ok.mean() > 0.5 and np.allclose(sp[ok].sum(1), 1.0)                # every bit of the intensity has one owner
    assert any(c.startswith("vote_") for c in P.columns)
    # the list pairs lose what errs says the lists lose once listed
    from casmi26.zero import isosim  # noqa: F401
    eres = errs.run(made, folds, tmp / "bench", tmp / "iso_errs", procs=2)
    for r in errs.READ:
        listed = sum(v["board"] for k, v in eres["loss"][r].items() if "no set" not in k)
        assert abs(sum(res["pairs_by"][r]["board"].values()) - listed) < 2e-3, (r, res["pairs_by"][r], eres["loss"][r])
        for name, d in res["kinds_of"].items():
            if name.startswith(r) and " list " in name:
                scope = name.split()[-1]
                assert abs(sum(v["board"] for v in d["kinds"].values()) - res["pairs_by"][r]["board"][scope]) < 1e-3
    assert said[-1].startswith("ZISO done") and (tmp / "iso" / "isodiag.txt").read_text().splitlines() == said
    assert json.loads((tmp / "iso" / "isodiag.json").read_text())["pairs"] == res["pairs"]
    capsys.readouterr()
    blind = isodiag.run(made, folds, tmp / "bench", tmp / "iso2", procs=1)                 # no cache: no section spectrum
    assert not blind["spectra"] and "spectrum" not in blind and blind["pairs"] == res["pairs"]


def test_the_lists_as_xdocs_leaves_them():
    from casmi26.zero import errs

    a = pd.DataFrame({"lid": [0, 0, 0, 1, 1, 2, 2], "set": ["K", "K", "P", "K", "P", "P", "K"], "final": [5.0, 4.0, 3.0, 5.0, 4.0, 5.0, 4.0],
                      "docs": [1.0, 0.0, 6.0, 1.0, 3.0, 0.0, 9.0], "y": [False, False, True, True, False, False, True]})
    L = pd.DataFrame({"first_row": [0, 3, 5], "place": [3, 1, 2], "role": ["gold", "gold", "silver"]})
    b, d = errs.xdocs(L, a, 3.0)
    assert b["final"].tolist()[2] > 5.0 and b["final"].drop(index=2).tolist() == a["final"].drop(index=2).tolist()
    assert (d["first_of_k"], d["with_p"], d["moved"]["gold"], d["first_was_right"]["gold"], d["now_right"]["gold"]) == (2, 2, 1, 0, 1)
    assert errs.xdocs(L, a, 6.0)[1]["moved"]["gold"] == 0 and "T 3" in errs.xdocs_line(d)
