"""splitK: the folds every model and every evaluation of the unified pipeline share.

One rule assigns every training structure to a fold: fold = crc32(metric key) % K, where the
metric key is the official metric's identity (stereo removed, tautomer canonical, InChIKey14).
Structures that the metric cannot tell apart therefore always land in the same fold.

The evaluation pool is the set of structures measured the way the hidden test is:
  * gold: every structure with spectra in enveda-np-examples (250 natural products, the test's
    instrument and pipeline);
  * silver: silver_keys.txt, Enveda-only natural-product-like structures from enveda-180 that
    PubChem lists (no public spectra, like a hidden class-2 molecule).
A sealed holdout is drawn from the pool (by a second stable hash): its structures get fold -1,
are never trained on by any model, and are scored once, at the end.

Model k of any learned component trains on the structures whose fold is neither k nor -1, so its
predictions for fold k are out of fold; a ranker is trained on those out-of-fold predictions.

Outputs (OUT, default splits/):
  splitk_eval.csv        the evaluation pool: inchikey14, metric_key, role, fold (committed)
  splitk_manifest.json   parameters and counts per fold and role (committed)
  splitk_assignment.parquet  every training structure (not committed: *.parquet is ignored;
                         rebuild it with this command, or recompute any fold with fold_of)

    uv run casmi26-splitk --data data --procs 28
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCHEMA_VERSION = 1
FOLDS = 5
GOLD_LIB = "enveda-np-examples"
HOLDOUT_SALT = "splitk-holdout-v1"
SILVER_KEYS = Path(__file__).with_name("silver_keys.txt")
OUT = Path("splits")


def fold_of(metric_key: str, folds: int = FOLDS) -> int:
    """The fold of a structure from its metric key (before the holdout is taken out)."""
    return zlib.crc32(str(metric_key).encode()) % folds


def holdout_rank(metric_key: str) -> int:
    """Order in which pool structures enter the holdout (independent of the fold hash)."""
    return zlib.crc32(f"{HOLDOUT_SALT}:{metric_key}".encode())


def _keys(smiles: list[str]) -> list[str | None]:
    from casmi26.metric import metric_key

    return [metric_key(s) for s in smiles]


def metric_keys(smiles: list[str], procs: int = 1, chunk: int = 2000) -> list[str | None]:
    """Metric keys of many SMILES, in order (RDKit in `procs` processes)."""
    if procs <= 1 or len(smiles) <= chunk:
        return _keys(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(procs) as ex:
        return [k for part in ex.map(_keys, parts) for k in part]


def structures(train_path: str | Path) -> pd.DataFrame:
    """One row per training structure (inchikey14): its SMILES, spectrum count and libraries."""
    t = pq.read_table(train_path, columns=["inchikey14", "normalized_smiles", "ingest_lib"]).to_pandas()
    g = t.groupby("inchikey14", sort=True)
    out = pd.DataFrame({
        "smiles": g["normalized_smiles"].first(),
        "n_spec": g.size(),
        "libs": g["ingest_lib"].agg(lambda s: ";".join(sorted(set(map(str, s))))),
    })
    return out.reset_index()


def read_keys(path: str | Path) -> set[str]:
    lines = Path(path).read_text().splitlines()
    return {x.strip() for x in lines if x.strip() and not x.startswith("#")}


def assign(
    s: pd.DataFrame,
    silver: set[str],
    folds: int = FOLDS,
    holdout_gold: int = 50,
    holdout_silver: float = 0.2,
) -> pd.DataFrame:
    """Add role, fold and holdout to the structure table `s` (needs inchikey14, metric_key, libs).

    Structures sharing a metric key share role and fold: the most specific role wins (gold, then
    silver), and a metric key in the holdout takes every structure with it."""
    s = s.copy()
    s["metric_key"] = s["metric_key"].fillna(s["inchikey14"])  # unparsable SMILES: its own key
    gold_mk = set(s.loc[s["libs"].str.contains(GOLD_LIB, regex=False), "metric_key"])
    silver_mk = set(s.loc[s["inchikey14"].isin(silver), "metric_key"]) - gold_mk
    s["role"] = np.where(s["metric_key"].isin(gold_mk), "gold", np.where(s["metric_key"].isin(silver_mk), "silver", "train"))
    s["fold"] = [fold_of(k, folds) for k in s["metric_key"]]
    held = set()
    for mks, n in ((gold_mk, int(holdout_gold)), (silver_mk, round(holdout_silver * len(silver_mk)))):
        held |= set(sorted(mks, key=holdout_rank)[: max(0, min(n, len(mks)))])
    s.loc[s["metric_key"].isin(held), "fold"] = -1
    s["fold"] = s["fold"].astype("int8")
    return s


def manifest(s: pd.DataFrame, params: dict) -> dict:
    counts = s.groupby(["role", "fold"]).size().unstack(fill_value=0)
    pool = s[s["role"] != "train"].drop_duplicates("metric_key")
    return {
        "schema_version": SCHEMA_VERSION,
        "params": params,
        "structures": len(s),
        "metric_keys": int(s["metric_key"].nunique()),
        "structures_by_role_and_fold": {r: {str(f): int(v) for f, v in row.items()} for r, row in counts.iterrows()},
        "pool_metric_keys_by_role_and_fold": {
            r: {str(f): int(v) for f, v in grp.groupby("fold").size().items()} for r, grp in pool.groupby("role")
        },
        "eval_sha256": hashlib.sha256(eval_table(s).to_csv(index=False).encode()).hexdigest(),
    }


def eval_table(s: pd.DataFrame) -> pd.DataFrame:
    e = s.loc[s["role"] != "train", ["inchikey14", "metric_key", "role", "fold"]]
    return e.sort_values(["role", "inchikey14"]).reset_index(drop=True)


class Split:
    """The committed split: fold and role of any structure, and which structures a model may see."""

    def __init__(self, out: str | Path = OUT, folds: int | None = None):
        out = Path(out)
        m = json.loads((out / "splitk_manifest.json").read_text())
        self.folds = int(folds or m["params"]["folds"])
        e = pd.read_csv(out / "splitk_eval.csv", dtype={"fold": "int8"})
        self.pool = dict(zip(e["metric_key"], zip(e["role"], e["fold"])))

    def fold(self, metric_key: str) -> int:
        hit = self.pool.get(metric_key)
        return int(hit[1]) if hit else fold_of(metric_key, self.folds)

    def role(self, metric_key: str) -> str:
        hit = self.pool.get(metric_key)
        return hit[0] if hit else "train"

    def trainable(self, metric_key: str, k: int | None) -> bool:
        """May model k train on this structure? (k None: the final model, holdout still excluded)."""
        f = self.fold(metric_key)
        return f != -1 and (k is None or f != k)


def build(data: str | Path, out: str | Path = OUT, silver_keys: str | Path = SILVER_KEYS, folds: int = FOLDS,
          holdout_gold: int = 50, holdout_silver: float = 0.2, procs: int = 1, full: str | Path | None = None) -> dict:
    s = structures(Path(data) / "train.parquet")
    s["metric_key"] = metric_keys(s["smiles"].tolist(), procs)
    silver = read_keys(silver_keys) if Path(silver_keys).exists() else set()
    params = {"folds": folds, "holdout_gold": holdout_gold, "holdout_silver": holdout_silver,
              "holdout_salt": HOLDOUT_SALT, "silver_keys": len(silver)}
    s = assign(s, silver, folds, holdout_gold, holdout_silver)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eval_table(s).to_csv(out / "splitk_eval.csv", index=False)
    m = manifest(s, params)
    (out / "splitk_manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    s.drop(columns=["smiles"]).to_parquet(Path(full) if full else out / "splitk_assignment.parquet", index=False)
    return m


def cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory with train.parquet")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--silver-keys", default=str(SILVER_KEYS))
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--holdout-gold", type=int, default=50, help="gold structures sealed in the holdout")
    ap.add_argument("--holdout-silver", type=float, default=0.2, help="share of silver structures in the holdout")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--full", default=None, help="where to write the full assignment parquet (default: OUT)")
    a = ap.parse_args(argv)
    m = build(a.data, a.out, a.silver_keys, a.folds, a.holdout_gold, a.holdout_silver, a.procs, a.full)
    print(json.dumps({k: m[k] for k in ("structures", "metric_keys", "pool_metric_keys_by_role_and_fold")}, indent=1))


if __name__ == "__main__":
    cli()
