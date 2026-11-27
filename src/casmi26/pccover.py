"""How much of PubChem the PubChem channel can reach: Ahmed's PubChem tier (the structures the
channel ranks) against the full PubChem key list, and whether each evaluation molecule is in the
tier's +-10 ppm window at all.

The calibration puts about half of the hidden test out of reach of every channel. The channel
finds most offline PubChem-only answers, so either those test answers are outside the tier (a
larger PubChem selection could reach them) or outside PubChem altogether (class 3).

  tier          structures in the tier; PubChem keys in pc_ik14.npy (+ delta); their ratio
  per role      evaluation molecules (truth.csv of the given runs) whose structure is in their
                tier window (by InChIKey first block), the window size, and how often the
                answer would have been reachable

    uv run python -m casmi26.pccover --master M --runs RUN [RUN ...] --procs 16
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_T: dict = {}


def _find(master: Path, name: str) -> Path:
    hits = sorted((master / "datasets").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def _init(tier_dir):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    d = Path(tier_dir)
    _T.update(mass=np.load(d / "pc_mass.npy", mmap_mode="r"), off=np.load(d / "pc_off.npy", mmap_mode="r"),
              buf=np.load(d / "pc_smiles.npy", mmap_mode="r"))


def _ik14(smi: str):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:  # noqa: BLE001
        return None


def _one(task):
    """(smiles, inchikey14 or None) -> (window size, answer in window)."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    smi, ik = task
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return (0, False)
    ik = ik if isinstance(ik, str) and len(ik) == 14 else (Chem.MolToInchiKey(mol)[:14] if mol else None)
    m = ExactMolWt(mol)
    tol = m * 10e-6
    a, b = int(np.searchsorted(_T["mass"], m - tol)), int(np.searchsorted(_T["mass"], m + tol, "right"))
    off, buf = _T["off"], _T["buf"]
    for i in range(a, b):
        if _ik14(bytes(buf[int(off[i]):int(off[i + 1])]).decode("ascii", "replace")) == ik:
            return (b - a, True)
    return (b - a, False)


def cover(master, runs, procs: int = 8) -> tuple[dict, pd.DataFrame]:
    master = Path(master)
    tier_dir = _find(master, "pc_mass.npy").parent
    n_tier = len(np.load(tier_dir / "pc_mass.npy", mmap_mode="r"))
    n_pc = 0
    for name in ("pc_ik14.npy", "delta_pc_ik14.npy"):
        try:
            n_pc += len(np.load(_find(master, name), mmap_mode="r"))
        except (FileNotFoundError, ValueError):
            pass
    t = pd.concat([pd.read_csv(Path(r) / "truth.csv") for r in runs], ignore_index=True).drop_duplicates("metric_key")
    iks = t["inchikey14"] if "inchikey14" in t else pd.Series([None] * len(t))
    with Pool(procs, initializer=_init, initargs=(str(tier_dir),)) as p:
        res = p.map(_one, list(zip(t["smiles"], iks)), chunksize=4)
    t["tier_window"] = [r[0] for r in res]
    t["in_tier"] = [r[1] for r in res]
    head = {"tier_structures": n_tier, "pubchem_keys": n_pc,
            "tier_share_of_pubchem": round(n_tier / n_pc, 4) if n_pc else None}
    return head, t


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    head, t = cover(a.master, a.runs, a.procs)
    print(head)
    g = t.groupby("role").agg(molecules=("metric_key", "size"), in_tier=("in_tier", "mean"),
                             window_median=("tier_window", "median"))
    print(g.round(3).to_string())
    if a.out:
        t.to_csv(a.out, index=False)


if __name__ == "__main__":
    cli()
