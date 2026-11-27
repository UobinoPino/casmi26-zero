"""Locate competition files the same way on Kaggle and on your own machine."""

from __future__ import annotations

import os
from pathlib import Path

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
KAGGLE_INPUT = Path("/kaggle/input")


def on_kaggle() -> bool:
    return KAGGLE_INPUT.exists()


def run_type() -> str:
    """'Interactive' in the Kaggle editor, 'Batch' in Save Version and scoring runs, 'Local' elsewhere."""
    if not on_kaggle():
        return "Local"
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive")


def data_dir() -> Path:
    """Folder that holds train.parquet / test.parquet.

    Order: $CASMI_DATA_DIR, then any folder under /kaggle/input containing test.parquet
    (mount paths can change, so search rather than hard-code), then ./data locally.
    """
    env = os.environ.get("CASMI_DATA_DIR")
    if env:
        return Path(env)
    if on_kaggle():
        hits = sorted(KAGGLE_INPUT.glob("**/test.parquet"))
        preferred = [h for h in hits if "casmi" in str(h).lower()]
        if preferred or hits:
            return (preferred or hits)[0].parent
        raise FileNotFoundError(
            "test.parquet not found under /kaggle/input. Attach the competition data (Add Input)."
        )
    return Path(__file__).resolve().parents[2] / "data"


def repo_root() -> Path | None:
    """The source checkout this package runs from (local clone, or /tmp/casmi26 on Kaggle), if any."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").exists() else None


def output_dir() -> Path:
    out = Path("/kaggle/working") if on_kaggle() else Path.cwd() / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out
