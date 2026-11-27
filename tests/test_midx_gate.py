"""scripts/cells/midx_gate.py: the price-probe cell appended to the midx notebook."""
from pathlib import Path

import numpy as np
import pandas as pd

CELL = Path(__file__).resolve().parents[1] / "scripts" / "cells" / "midx_gate.py"


def _run(root, frac):
    g = {"ROOT": root, "BLANK_FRAC": frac, "__name__": "__main__"}
    exec(CELL.read_text(), g)
    return pd.read_csv(root / "submission.csv", dtype=str, keep_default_na=False), pd.read_csv(root / "gate_conf.csv")


def _data(root, n=20):
    rng = np.random.default_rng(0)
    mids = [f"m{i:03d}" for i in range(n)]
    sub = pd.DataFrame({"molecule_id": mids, "smiles": [";".join(f"C{i}O{j}" for j in range(5)) for i in range(n)]})
    sub.loc[n - 1, "smiles"] = "CCO"                        # a placeholder molecule (not processed)
    sub.to_csv(root / "submission.csv", index=False)
    rows = [dict(molecule_id=m, smiles=f"C{i}O{j}" if i < n - 1 else "CCO", baseline_rank=j + 1, processed=i < n - 1,
                 library_max=i / n, gl=np.nan if i == 3 else rng.random(), ice=rng.random(),
                 neural_score=rng.random(), neural_ok=i != 5) for i, m in enumerate(mids) for j in range(5)]
    pd.DataFrame(rows).to_parquet(root / "neural_candidate_features.parquet")
    return sub


def test_blanks_the_least_confident(tmp_path):
    _data(tmp_path)
    out, c = _run(tmp_path, 0.4)
    assert (out.smiles == "C").sum() == round(0.4 * 19) == c.blanked.sum()
    assert c[c.blanked].conf.max() <= c[~c.blanked].conf.min()
    assert out.smiles.iloc[-1] == "CCO"                      # unprocessed rows untouched


def test_frac_zero_changes_nothing(tmp_path):
    sub = _data(tmp_path)
    out, _ = _run(tmp_path, 0.0)
    assert out.equals(sub.astype(str))


def test_keep_top(tmp_path):
    _data(tmp_path)
    g = {"ROOT": tmp_path, "KEEP_TOP": 1, "__name__": "__main__"}
    exec(CELL.read_text(), g)
    out = pd.read_csv(tmp_path / "submission.csv", dtype=str, keep_default_na=False)
    assert (~out.smiles.str.contains(";")).all() and out.smiles.iloc[0] == "C0O0"
