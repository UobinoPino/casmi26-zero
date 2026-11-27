import json

import numpy as np
import pandas as pd

from casmi26 import pool_ext as pe


def test_csr_merge_and_order():
    m0, m1 = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.5])
    order = pe.merge_order(m0, m1)
    assert order.tolist() == [4, 0, 1, 3, 2]                      # equal mass: the base row first
    off0, d0 = np.array([0, 2, 2, 5]), np.array([1, 1, 3, 3, 3], np.float32)
    off1, d1 = np.array([0, 1, 3]), np.array([7, 9, 9], np.float32)
    off, d = pe.csr_merge(off0, d0, off1, d1, order)
    rows = [d[off[i]:off[i + 1]].tolist() for i in range(5)]
    assert rows == [[9, 9], [1, 1], [], [7], [3, 3, 3]]


def _fake_master(tmp, n0=4):
    """A master whose every table merge reads has n0 base rows (row i: mass i+1, i-sized CSR rows)."""
    d = tmp / "m" / "datasets" / "o" / "b"
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({"key": [f"B{i}" for i in range(n0)], "smiles": ["C"] * n0, "formula": ["CH4"] * n0,
                         "mass": np.arange(1, n0 + 1, dtype=np.float64), "n_heavy": np.ones(n0, np.int16),
                         "src": np.ones(n0, np.int8), "train_sid": np.arange(n0, dtype=np.int64),
                         "np_likeness": np.nan, "pid": np.arange(n0, dtype=np.int64)})
    p = d / pe.META
    p.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(p, index=False)
    width = {"fp": (3,), "hash": (8,), "num": (8,), "fvec": (10,), "cap": (22,), "rec_ok": (), "lsid": (), "lpmid": ()}
    dt = {"fp": np.uint8, "hash": np.int64, "num": np.int16, "fvec": np.int16, "cap": np.uint8, "rec_ok": np.uint8,
          "lsid": np.float16, "lpmid": np.float16}
    for k, suf in pe.FIXED.items():
        (d / suf).parent.mkdir(parents=True, exist_ok=True)
        np.save(d / suf, (np.arange(n0)[(...,) + (None,) * len(width[k])] * np.ones((n0,) + width[k])).astype(dt[k]))
    for k, (so, sd) in pe.CSR.items():
        lens = np.arange(n0)
        off = np.r_[0, np.cumsum(lens)]
        shape = (int(off[-1]), 3) if k in ("atom", "bond") else (int(off[-1]),)
        data = np.repeat(np.arange(n0), lens)
        data = (data[:, None] * np.ones((1, 3)) if len(shape) == 2 else data).astype(np.uint8 if k in ("el", "core", "atom", "bond") else np.float32)
        for s, a in ((so, off), (sd, data)):
            (d / s).parent.mkdir(parents=True, exist_ok=True)
            np.save(d / s, a)
    return tmp / "m"


def test_merge_end_to_end(tmp_path):
    master = _fake_master(tmp_path)
    new = tmp_path / "new"
    new.mkdir()
    # two new rows: mass 2.5 (coco) and 0.5 (pubchemlite); values 100 / 101 everywhere
    pd.DataFrame({"key": ["N0", "N1"], "rkey": ["N0", "N1"], "smiles": ["CC", "CCC"], "formula": ["C2H6", "C3H8"],
                  "mass": [2.5, 0.5], "n_heavy": [2, 3], "source": ["coco", "pubchemlite"], "pc_row": [-1, -1],
                  "row": [0, 1], "lsid": [5.0, 6.0], "lpmid": [0.0, 1.0]}).to_parquet(new / "new_meta.parquet")
    width = {"fp": (3,), "hash": (8,), "num": (8,), "fvec": (10,), "cap": (22,), "rec_ok": ()}
    for k, w in width.items():
        np.save(new / f"new_{k}.npy", (np.array([100, 101])[(...,) + (None,) * len(w)] * np.ones((2,) + w)))
    for k in pe.CSR:
        np.save(new / f"new_{k}_off.npy", np.array([0, 1, 3]))
        v = np.array([100, 101, 101])
        np.save(new / f"new_{k}_data.npy", v[:, None] * np.ones((1, 3)) if k in ("atom", "bond") else v)
    out = tmp_path / "out"
    rep = pe.merge(master, new, ["coco", "pubchemlite"], out)
    files = out / "files" / "o" / "b"
    meta = pd.read_parquet(files / pe.META)
    assert meta.key.tolist() == ["N1", "B0", "B1", "N0", "B2", "B3"] and meta.pid.tolist() == list(range(6))
    assert meta.train_sid.tolist() == [-1, 0, 1, -1, 2, 3] and meta.src.tolist() == [6, 1, 1, 4, 1, 1]
    assert meta.n_heavy.dtype == np.int16 and meta.src.dtype == np.int8
    fp = np.load(files / pe.FIXED["fp"])
    assert fp[:, 0].tolist() == [101, 0, 1, 100, 2, 3] and fp.dtype == np.uint8
    assert np.load(files / pe.FIXED["lsid"]).tolist() == [6, 0, 1, 5, 2, 3]
    off, data = np.load(files / pe.CSR["atom"][0]), np.load(files / pe.CSR["atom"][1])
    rows = [data[off[i]:off[i + 1], 0].tolist() for i in range(6)]
    assert rows == [[101, 101], [], [1], [100], [2, 2], [3, 3, 3]]
    lines = (out / "overrides.txt").read_text().split()
    assert len(lines) == 1 + len(pe.FIXED) + 2 * len(pe.CSR) and all(x.startswith("o/b/") for x in lines)
    assert rep["pool_meta_sha256"] == pe.sha256(files / pe.META)
    # only one source
    rep = pe.merge(master, new, ["coco"], tmp_path / "out2")
    assert rep["rows"] == 5 and json.loads((tmp_path / "out2" / "merge.json").read_text())["new"] == {"coco": 1}


def test_key_lookup_rules():
    keys = np.array([b"BBB", b"AAA", b"BBB", b"CCC"], dtype="S3")
    vals = np.array([1.0, 2.0, 5.0, 3.0], np.float16)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    q = [b"BBB", b"ZZZ", b"AAA", b""]
    v, f = pe.key_lookup(sk, order, vals, q, "first")
    assert v.tolist() == [1.0, 0.0, 2.0, 0.0] and f.tolist() == [True, False, True, False]
    assert pe.key_lookup(sk, order, vals, q, "max")[0].tolist() == [5.0, 0.0, 2.0, 0.0]
    assert pe.key_lookup(sk, order, vals, q, "min")[0].tolist() == [1.0, 0.0, 2.0, 0.0]
