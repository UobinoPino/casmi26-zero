"""Regressions for K3 validation memory and failed-run summaries."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from casmi26.fpnet2 import Bench, summary


def test_summary_without_completed_models(tmp_path):
    (tmp_path / "models").mkdir()
    assert summary(tmp_path).empty


def test_bench_keeps_candidate_table_on_host(tmp_path):
    pytest.importorskip("torch")
    pd.DataFrame({"sid": [0, 1], "role": ["gold", "silver"], "fold": [0, 1]}).to_csv(
        tmp_path / "bench_meta.csv", index=False
    )
    np.save(tmp_path / "bench_off.npy", np.array([0, 2, 4]))
    packed = np.array([[0], [1], [2], [3]], dtype=np.uint8)
    np.save(tmp_path / "bench_fp.npy", packed)
    data = SimpleNamespace(sid=np.array([0, 1]), lib=np.array([9, 0]), mode=np.ones(2))
    # Construction must not allocate CUDA memory, even for a CUDA benchmark.
    bench = Bench(tmp_path, data, "cuda", folds=[0])
    assert bench.fp.device.type == "cpu"
    assert bench.idx.tolist() == [0]
    np.testing.assert_array_equal(bench.fp.numpy(), packed)
