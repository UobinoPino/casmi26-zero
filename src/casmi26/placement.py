"""Class placement: where each evaluation molecule could be found, source by source.

The hidden test's classes are defined by where a molecule lives (class 1: public spectra; class 2:
PubChem or COCONUT but no public spectra; class 3: neither). An offline test is only honest if each
evaluation molecule can be reached only through the sources it really is in. This module records,
for every molecule of splits/splitk_eval.csv:

  other_libs   training libraries with spectra of it besides its query library (class-1 evidence)
  coco         in prvsiyan's COCONUT candidate set (Engine 2's pool)
  bio          in prvsiyan's ChEBI / LIPID MAPS set (Engine 2's pool)
  v2pool       in Ahmed's precomputed pool (Engine 1's pool: training structures and COCONUT)
  pubchem      in the PubChem popularity table (about 105M PubChem structures)
and from them the class it would have on the hidden test: 1 with other public spectra, else 2 when
in PubChem or COCONUT, else 3.

Matching is by metric identity (stereo-free, tautomer-canonical InChIKey first block) where the
source has SMILES, and by the plain InChIKey first block otherwise (PubChem); both keys of the
evaluation molecule are tried. It also prints each source's layout (columns, arrays), which the
pool cleaning that follows depends on.

Pickled source tables are loaded with an allow-list unpickler (numpy, pandas and builtins only):
downloaded files are data, never code.

    uv run python -m casmi26.placement --master /work/$USER/casmi-data --splits S --out S/placement.csv --procs 28
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi26.splitk import metric_keys

QUERY_LIB = {"gold": "enveda-np-examples", "silver": "enveda-180"}
SAFE_BUILTINS = {"list", "dict", "set", "frozenset", "tuple", "str", "int", "float", "bool", "complex",
                 "bytes", "bytearray", "slice", "range", "object"}
SAFE_GLOBALS = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("copyreg", "_reconstructor"),
    ("_codecs", "encode"), ("datetime", "datetime"), ("datetime", "date"), ("datetime", "timedelta"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
}


class _SafeUnpickler(pickle.Unpickler):
    """Builds plain containers, numpy arrays and pandas objects; refuses every other callable."""

    def find_class(self, module, name):
        ok = ((module == "builtins" and name in SAFE_BUILTINS) or (module, name) in SAFE_GLOBALS
              or (module.startswith(("pandas.core.", "pandas._libs.")) and not name.startswith("_") and name[0].isupper())
              or (module == "numpy.dtypes" and name.endswith("DType")))
        if ok:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def load_pickle(path: str | Path):
    return _SafeUnpickler(io.BytesIO(Path(path).read_bytes())).load()


def find(master: Path, name: str) -> Path:
    hits = sorted((master / "datasets").rglob(name), key=lambda p: len(str(p)))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def describe(obj, name: str, log=print) -> None:
    """One line about a source's layout."""
    if isinstance(obj, dict):
        parts = []
        for k, v in obj.items():
            n = len(v) if hasattr(v, "__len__") else ""
            first = v[0] if hasattr(v, "__getitem__") and n else v
            parts.append(f"{k}[{type(v).__name__} {n}]={str(first)[:40]!r}")
        log(f"{name}: dict " + "; ".join(parts))
    elif isinstance(obj, pd.DataFrame):
        log(f"{name}: {len(obj):,} rows, columns {list(obj.columns)}; first row {obj.iloc[0].to_dict() if len(obj) else {}}")
    else:
        log(f"{name}: {type(obj).__name__} {getattr(obj, 'shape', '')} {getattr(obj, 'dtype', '')}")


def _keyset(smiles, procs: int) -> set:
    return {k for k in metric_keys([str(s) for s in smiles], procs) if k}


def _ik14(values) -> set:
    out = set()
    for v in values:
        s = v.decode() if isinstance(v, bytes) else str(v)
        out.add(s[:14])
    return out


def place(master, splits, assignment, train, out, procs: int = 1, log=print) -> pd.DataFrame:
    master, splits = Path(master), Path(splits)
    ev = pd.read_csv(splits / "splitk_eval.csv")
    a = pd.read_parquet(assignment, columns=["inchikey14", "metric_key", "libs"])
    a = a[a.metric_key.isin(set(ev.metric_key))]
    libs = a.groupby("metric_key")["libs"].agg(lambda s: set(";".join(s).split(";")))
    iks = a.groupby("metric_key")["inchikey14"].agg(set)
    t = ev.drop_duplicates("metric_key")[["metric_key", "role", "fold"]].reset_index(drop=True)
    t["iks"] = t.metric_key.map(iks)
    t["other_libs"] = [";".join(sorted(libs[k] - {QUERY_LIB[r]})) for k, r in zip(t.metric_key, t.role)]

    def hit(keys: set, by_ik: bool = False) -> np.ndarray:
        return np.array([(k in keys) or (by_ik and bool(i & keys)) for k, i in zip(t.metric_key, t.iks)])

    # Engine 2's pools (pickled dicts with smiles and keys)
    for name, fname in (("coco", "coco_meta.pkl"), ("bio", "bio_meta.pkl")):
        meta = load_pickle(find(master, fname))
        describe(meta, fname, log)
        smiles = meta.get("smiles") if isinstance(meta, dict) else None
        keys = _keyset(smiles, procs) if smiles is not None else set()
        raw = set(map(str, meta.get("keys", []))) if isinstance(meta, dict) else set()
        t[name] = hit(keys) | hit(raw, by_ik=True)
        log(f"{name}: {len(keys):,} metric keys; eval molecules in it: {int(t[name].sum())}")

    # Engine 1's precomputed pool
    pm_path = find(master, "pool_meta.parquet")
    pm = pq.read_table(pm_path).to_pandas()
    describe(pm.head(3), "pool_meta.parquet", log)
    log(f"pool_meta.parquet: {len(pm):,} rows")
    scol = next((c for c in pm.columns if c.lower() in ("smiles", "smi", "canonical_smiles", "can_smiles")), None)
    keys = _keyset(pm[scol], procs) if scol else set()
    kcols = [c for c in pm.columns if pm[c].dtype == object and pm[c].head(50).astype(str).str.fullmatch(r"[A-Z]{14}").all()]
    raw = set().union(*(set(pm[c].astype(str)) for c in kcols)) if kcols else set()
    t["v2pool"] = hit(keys) | hit(raw, by_ik=True)
    log(f"v2pool: smiles column {scol}, key columns {kcols}; eval molecules in it: {int(t['v2pool'].sum())}")
    for c in pm.columns:
        if pm[c].nunique() <= 20:
            log(f"  pool_meta {c}: {pm[c].value_counts().to_dict()}")
    if scol:
        src = pm[[scol] + [c for c in pm.columns if c != scol and pm[c].nunique() <= 20]].copy()
        src["metric_key"] = metric_keys(src[scol].astype(str).tolist(), procs)
        for c in src.columns[1:-1]:
            sub = src[src.metric_key.isin(set(t.metric_key))]
            log(f"  eval molecules by pool_meta {c}: {sub.drop_duplicates('metric_key')[c].value_counts().to_dict()}")

    # PubChem (plain InChIKey first blocks)
    pc = np.load(find(master, "pc_ik14.npy"), mmap_mode="r")
    describe(pc, "pc_ik14.npy", log)
    want = set(t.metric_key) | set().union(*t.iks)

    def scan(arr) -> set:
        if arr.dtype.kind not in "SU":
            log(f"  cannot match keys stored as {arr.dtype}")
            return set()
        w = np.array([x.encode() if arr.dtype.kind == "S" else x for x in want], dtype=arr.dtype)
        got = set()
        for i in range(0, len(arr), 5_000_000):
            chunk = np.asarray(arr[i:i + 5_000_000])
            got |= _ik14(chunk[np.isin(chunk, w)])
        return got

    found = scan(pc)
    try:
        found |= scan(np.load(find(master, "delta_pc_ik14.npy"), mmap_mode="r"))
    except (FileNotFoundError, ValueError):
        pass
    t["pubchem"] = hit(found, by_ik=True)
    log(f"pubchem: eval molecules in it: {int(t['pubchem'].sum())}")

    t["hidden_class"] = np.where(t.other_libs != "", 1, np.where(t.pubchem | t.coco, 2, 3))
    t = t.drop(columns=["iks"])
    t.to_csv(out, index=False)
    summary = t.groupby("role").agg(
        molecules=("metric_key", "size"), other_libs=("other_libs", lambda s: int((s != "").sum())),
        coco=("coco", "sum"), bio=("bio", "sum"), v2pool=("v2pool", "sum"), pubchem=("pubchem", "sum"),
        class1=("hidden_class", lambda s: int((s == 1).sum())), class2=("hidden_class", lambda s: int((s == 2).sum())),
        class3=("hidden_class", lambda s: int((s == 3).sum())))
    log(summary.to_string())
    for role, g in t.groupby("role"):
        lib_counts = pd.Series([x for s in g.other_libs for x in s.split(";") if x]).value_counts().head(12)
        log(f"{role}: other libraries with spectra of the eval molecules: {lib_counts.to_dict()}")
    Path(out).with_suffix(".json").write_text(json.dumps(summary.reset_index().to_dict("records"), indent=1, default=int))
    return t


def cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", required=True, help="master data: datasets/<owner>/<slug>")
    ap.add_argument("--splits", required=True, help="folder with splitk_eval.csv")
    ap.add_argument("--assignment", default=None, help="splitk_assignment.parquet (default: in --splits)")
    ap.add_argument("--train", default=None, help="unused; kept for symmetry")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    place(a.master, a.splits, a.assignment or Path(a.splits) / "splitk_assignment.parquet", a.train, a.out, a.procs)


if __name__ == "__main__":
    cli()
