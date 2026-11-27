"""Which panel molecules each structure source lists, and how crowded their mass windows are.

Any panel molecule can play any world of the bench (the answer is taken out of the sources by hand), but its natural
home says which test molecules it resembles: COCONUT lists it = a known natural product; only PubChem = "PubChem
only"; neither = new. Written next to the split as panel_sources.csv (one row per panel molecule: role, fold, mass,
in_coconut, in_pubchem, n_coconut and n_pubchem = structures within +-PPM of its mass).

    uv run python -m casmi26.zero.sources --folds OUT --coconut coconut.parquet --pubchem pubchem_smiles.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.databases import _membership, _window_counts
from casmi26.zero.folds import PANEL_ROLES


def panel_sources(folds, coconut=None, pubchem=None, ppm: float = 10.0) -> pd.DataFrame:
    start = time.time()
    folds = Path(folds)
    s = pd.read_parquet(folds / "molecules.parquet")
    s = s[s["role"].isin(PANEL_ROLES)]
    p = pd.read_csv(folds / "panel.csv")[["mol", "role", "fold", "mass", "formula"]]
    for name, path in (("coconut", coconut), ("pubchem", pubchem)):
        if not path or not Path(path).exists():
            continue
        path = Path(path)
        hit = _membership(path, s["inchikey14"].to_numpy(dtype=object))          # any structure of the molecule
        listed = set(s.loc[hit, "mol"])
        p[f"in_{name}"] = p["mol"].isin(listed)
        mass = p["mass"].to_numpy(np.float64)
        counts = np.zeros(len(p), np.int64)
        ok = np.isfinite(mass)
        counts[ok] = _window_counts(path, mass[ok], ppm)
        p[f"n_{name}"] = counts
        print(f"[{time.time() - start:7.1f}s] {name}: {int(p[f'in_{name}'].sum()):,} of {len(p):,} panel molecules listed", flush=True)
    p.to_csv(folds / "panel_sources.csv", index=False)
    return p


def summary(p: pd.DataFrame) -> list[str]:
    lines = []
    has = [n for n in ("coconut", "pubchem") if f"in_{n}" in p]
    for role in PANEL_ROLES:
        g = p[p["role"] == role]
        if not len(g) or not has:
            continue
        parts = [f"{role} {len(g):,}"]
        for n in has:
            parts.append(f"in {n} {100 * g[f'in_{n}'].mean():.1f}% (window median {np.median(g[f'n_{n}']):,.0f}, p90 {np.quantile(g[f'n_{n}'], 0.9):,.0f})")
        if len(has) == 2:
            parts.append(f"only PubChem {100 * (g.in_pubchem & ~g.in_coconut).mean():.1f}%")
            parts.append(f"in neither {100 * (~g.in_pubchem & ~g.in_coconut).mean():.1f}%")
        lines.append(" | ".join(parts))
    return lines


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--coconut", default=None)
    ap.add_argument("--pubchem", default=None)
    ap.add_argument("--ppm", type=float, default=10.0)
    a = ap.parse_args(argv)
    for line in summary(panel_sources(a.folds, a.coconut, a.pubchem, a.ppm)):
        print("ZSOURCES", line)


if __name__ == "__main__":
    cli()
