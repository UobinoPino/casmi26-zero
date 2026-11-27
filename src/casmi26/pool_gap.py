"""How many structures only Engine 2's candidate pool holds, and which evaluation answers they cover.

V16's Engine 2 searches COCONUT (its own, larger copy), ChEBI/LIPID MAPS and PubChemLite besides the
training structures; Engine 1 searches its precomputed pool (training structures + an older COCONUT).
Engine 1 ranks an answer first ~97% of the time when the answer is in its pool, so structures that
only Engine 2 holds are the candidates for extending Engine 1's pool. This counts them per source
(by InChIKey first block), writes them out for the pool build, and says where the evaluation answers
(splitk_eval.csv) sit: Engine 1's pool, Engine 2-only structures, or neither.

The *_meta.pkl files come from public datasets: they are read with an allow-list unpickler (plain
containers, strings and numpy arrays only), never with pickle.load.

    uv run python -m casmi26.pool_gap --pool-meta .../pool_meta.parquet --e2 coco=.../coco_meta.pkl \
        --e2 bio=.../bio_meta.pkl --e2 pubchemlite=.../pubchemlite_meta.pkl --eval splits/splitk_eval.csv --out DIR
"""

from __future__ import annotations

import argparse
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED = {
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"), ("builtins", "str"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "object"), ("collections", "OrderedDict"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "str_"), ("numpy", "float64"), ("numpy", "float32"), ("numpy", "int64"), ("numpy", "int32"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} from an untrusted pickle")


def safe_load(path) -> object:
    return SafeUnpickler(io.BytesIO(Path(path).read_bytes())).load()


def k14(keys) -> pd.Series:
    return pd.Series([str(k)[:14] if isinstance(k, str) and len(k) >= 14 else None for k in keys], dtype=object)


def gap(pool_meta, e2: dict[str, str], eval_csv=None, out=None, log=print) -> dict:
    pm = pd.read_parquet(pool_meta)
    log(f"Engine 1 pool: {len(pm):,} structures, columns {list(pm.columns)}")
    kcol = next((c for c in ("key", "inchikey14", "ik14", "inchikey") if c in pm.columns), None)
    e1 = set(k14(pm[kcol]).dropna()) if kcol else set()
    log(f"   key column {kcol!r}: {len(e1):,} distinct first blocks")
    frames, rep = [], {}
    for name, path in e2.items():
        m = safe_load(path)
        keys = k14(m["keys"])
        smi = pd.Series(m.get("smiles", m.get("smi", [None] * len(keys))), dtype=object)
        d = pd.DataFrame({"k14": keys, "smiles": smi, "source": name}).dropna(subset=["k14"]).drop_duplicates("k14")
        d["in_e1"] = d["k14"].isin(e1)
        rep[name] = {"structures": len(d), "not_in_engine1": int((~d["in_e1"]).sum())}
        log(f"{name}: {len(d):,} structures, {rep[name]['not_in_engine1']:,} not in Engine 1's pool")
        frames.append(d)
    allx = pd.concat(frames, ignore_index=True).drop_duplicates("k14")
    only = allx[~allx["in_e1"]]
    rep["union_not_in_engine1"] = len(only)
    log(f"all Engine 2 sources: {len(allx):,} structures, {len(only):,} not in Engine 1's pool")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        only[["k14", "smiles", "source"]].to_parquet(Path(out) / "e2_only.parquet", index=False)
        log(f"wrote {Path(out) / 'e2_only.parquet'}")
    if eval_csv:
        ev = pd.read_csv(eval_csv)
        col = "inchikey14" if "inchikey14" in ev.columns else None
        if col:
            ev["in_e1"] = ev[col].str[:14].isin(e1)
            ev["e2_only"] = ev[col].str[:14].isin(set(only["k14"]))
            t = ev.groupby("role")[["in_e1", "e2_only"]].mean().round(3)
            t["neither"] = (1 - t["in_e1"] - t["e2_only"]).round(3)
            log("evaluation answers (share of molecules):\n" + t.to_string())
            rep["eval"] = t
    return rep


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-meta", required=True)
    ap.add_argument("--e2", action="append", required=True, help="NAME=PATH of a *_meta.pkl")
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    gap(a.pool_meta, dict(x.split("=", 1) for x in a.e2), a.eval, a.out)


if __name__ == "__main__":
    cli()
