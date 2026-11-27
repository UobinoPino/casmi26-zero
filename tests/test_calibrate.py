"""calibrate: recovers a known class mix from leaderboard-like points."""

import numpy as np
import pandas as pd

from casmi26 import calibrate


def _run(path, mrr_by_list, role="gold"):
    path.mkdir(parents=True)
    rows = [{"list": li, "molecule_id": f"m{i}", "role": role, "rank": 1 if i < round(10 * v) else None,
             "rr": 1.0 if i < round(10 * v) else 0.0} for li, v in mrr_by_list.items() for i in range(10)]
    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    return path


def test_recovers_the_class_mix_and_predicts_unseen_points(tmp_path):
    lists = ["submission", "grid_a", "grid_b", "stage_base_tail", "stage_pubchem"]
    db = {"submission": 0.6, "grid_a": 0.5, "grid_b": 0.3, "stage_base_tail": 0.9, "stage_pubchem": 0.0}
    pc = {"submission": 0.3, "grid_a": 0.4, "grid_b": 0.6, "stage_base_tail": 0.0, "stage_pubchem": 0.7}
    r_db, r_pc = _run(tmp_path / "db", db), _run(tmp_path / "pc", pc, role="silver")
    w = {"db": 0.5, "pc": 0.2}                             # 30% found nowhere
    lb = pd.DataFrame({"list": lists, "lb": [w["db"] * db[x] + w["pc"] * pc[x] for x in lists]})
    lb.to_csv(tmp_path / "lb.csv", index=False)
    r = calibrate.calibrate({"db": str(r_db), "pc": f"{r_pc}:silver"}, tmp_path / "lb.csv", ["grid_a"])
    assert abs(r["weights"]["db"] - 0.5) < 0.01 and abs(r["weights"]["pc"] - 0.2) < 0.01
    assert abs(r["nowhere"] - 0.3) < 0.02 and r["rmse"] < 1e-3 and r["loo_rmse"] < 1e-2 and r["rank_agreement"] > 0.9
    assert np.isclose(r["other"].set_index("list").loc["grid_a", "calibrated"], 0.5 * 0.5 + 0.2 * 0.4, atol=1e-3)


def test_placeholder_and_duplicate_rows_are_refused(tmp_path):
    import pytest

    r = _run(tmp_path / "db", {"submission": 0.6, "grid_a": 0.5})
    (tmp_path / "lb.csv").write_text("list,lb,note\nsubmission,0.44,x\ngrid_a,A,placeholder\n")
    with pytest.raises(ValueError, match="numeric"):
        calibrate.calibrate({"db": str(r)}, tmp_path / "lb.csv")
    (tmp_path / "lb.csv").write_text("list,lb,note\nsubmission,0.44,x\nsubmission,0.43,again\n")
    with pytest.raises(ValueError, match="twice"):
        calibrate.calibrate({"db": str(r)}, tmp_path / "lb.csv")


def test_a_fixed_share_is_kept_and_the_rest_fitted(tmp_path):
    lists = ["submission", "grid_a", "grid_b", "stage_base_tail", "stage_pubchem"]
    db = {"submission": 0.6, "grid_a": 0.5, "grid_b": 0.3, "stage_base_tail": 0.9, "stage_pubchem": 0.0}
    pc = {"submission": 0.3, "grid_a": 0.4, "grid_b": 0.6, "stage_base_tail": 0.0, "stage_pubchem": 0.7}
    r_db, r_pc = _run(tmp_path / "db", db), _run(tmp_path / "pc", pc, role="silver")
    lb = pd.DataFrame({"list": lists, "lb": [0.5 * db[x] + 0.2 * pc[x] for x in lists]})
    lb.to_csv(tmp_path / "lb.csv", index=False)
    r = calibrate.calibrate({"db": str(r_db), "pc": str(r_pc)}, tmp_path / "lb.csv", fixed={"pc": 0.2})
    assert r["weights"]["pc"] == 0.2 and abs(r["weights"]["db"] - 0.5) < 0.01


def test_a_case_pools_several_runs(tmp_path):
    a = _run(tmp_path / "f0", {"submission": 1.0})
    b = _run(tmp_path / "f1", {"submission": 0.0})
    off = calibrate.offline({"db": f"{a}+{b}"})
    assert off.loc["submission", "db"] == 0.5



def test_sliced_lists_score_a_probe_of_ranks_a_to_b(tmp_path):
    p = tmp_path / "pc"
    p.mkdir()
    rows = [{"list": "stage_pubchem", "molecule_id": f"m{i}", "role": "silver", "rank": r,
             "rr": (1.0 / r) if r and r <= 25 else 0.0} for i, r in enumerate([1, 26, 30, 60, None])]
    pd.DataFrame(rows).to_csv(p / "scores.csv", index=False)
    off = calibrate.offline({"pc": str(p)}, ["stage_pubchem@26-50"])
    assert np.isclose(off.loc["stage_pubchem@26-50", "pc"], (1.0 + 1.0 / 5) / 5)
    assert np.isclose(off.loc["stage_pubchem", "pc"], 1.0 / 5)
