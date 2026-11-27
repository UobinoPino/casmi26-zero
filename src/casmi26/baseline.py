"""Mass-window baseline: training structures within a ppm window of each molecule's neutral mass,
most-measured first. Deliberately simple: it proves the data -> submission path end to end.

    uv run casmi26-baseline --data data --out outputs/submission.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import paths, submission
from casmi26.chem import ADDUCT_DELTA, formula_mass, neutral_mass


def load_structures(data_dir: Path) -> pd.DataFrame:
    """One row per training structure with its monoisotopic mass and spectrum count."""
    cols = ["inchikey14", "normalized_smiles", "molecular_formula"]
    df = pd.read_parquet(Path(data_dir) / "train.parquet", columns=cols)
    table = (
        df.groupby("inchikey14", sort=False)
        .agg(
            smiles=("normalized_smiles", "first"),
            formula=("molecular_formula", "first"),
            n_spectra=("normalized_smiles", "size"),
        )
        .reset_index()
    )
    mass_of = {f: formula_mass(f) for f in table["formula"].dropna().unique()}
    table["mass"] = table["formula"].map(mass_of)
    return (
        table.dropna(subset=["mass"]).sort_values("mass", kind="mergesort").reset_index(drop=True)
    )


def molecule_masses(test: pd.DataFrame) -> pd.Series:
    """Median neutral mass over each molecule's spectra."""

    def one(precursor_mz: float, adduct: str, mode: str) -> float:
        if adduct not in ADDUCT_DELTA:  # unseen adduct string: fall back on the polarity default
            adduct = "[M+H]+" if str(mode).lower().startswith("pos") else "[M-H]-"
        return neutral_mass(precursor_mz, adduct)

    masses = [
        one(mz, a, m)
        for mz, a, m in zip(test["precursor_mz"], test["adduct"], test["ionization_mode"])
    ]
    return pd.Series(masses, index=test["molecule_id"].to_numpy()).groupby(level=0).median()


def candidates(
    mass: float, table: pd.DataFrame, masses: np.ndarray, ppm: float, k: int = 25
) -> list[str]:
    """SMILES ranked for one molecule: in-window by popularity, then nearest masses as filler."""
    picks: list[str] = []
    for window_ppm in (ppm, 5 * ppm):
        lo, hi = np.searchsorted(
            masses, [mass * (1 - window_ppm * 1e-6), mass * (1 + window_ppm * 1e-6)]
        )
        window = table.iloc[lo:hi]
        if len(window) >= k:
            break
    if len(window):
        err = (window["mass"] - mass).abs()
        window = window.assign(err=err).sort_values(["n_spectra", "err"], ascending=[False, True])
        picks = list(window["smiles"])
    if len(picks) < k:
        centre = int(np.searchsorted(masses, mass))
        near = table.iloc[max(0, centre - 3 * k) : centre + 3 * k]
        near = near.assign(err=(near["mass"] - mass).abs()).sort_values("err")
        picks += [s for s in near["smiles"] if s not in picks]
    return picks[: 3 * k]  # headroom: invalid SMILES and duplicate keys are dropped later


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Mass-window baseline for CASMI 2026")
    parser.add_argument("--data", type=Path, default=None, help="folder with train/test parquet")
    parser.add_argument("--out", type=Path, default=None, help="submission.csv path")
    parser.add_argument("--ppm", type=float, default=10.0)
    args = parser.parse_args(argv)

    data = args.data or paths.data_dir()
    out = args.out or paths.output_dir() / "submission.csv"

    table = load_structures(data)
    masses = table["mass"].to_numpy()
    test = pd.read_parquet(
        Path(data) / "test.parquet",
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode"],
    )
    mol_mass = molecule_masses(test)
    ranked = {mid: candidates(m, table, masses, args.ppm) for mid, m in mol_mass.items()}

    ids = list(mol_mass.index)
    sub = submission.build(ranked, ids)
    submission.validate(sub, ids)
    submission.write(sub, out)
    print(f"Wrote {out} ({len(sub)} molecules, {len(table):,} candidate structures)")
    return out


def cli() -> None:
    """Console-script entry point (a non-None return value would become the exit status)."""
    main()


if __name__ == "__main__":
    cli()
