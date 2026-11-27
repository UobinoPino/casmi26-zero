"""GPU notebook: fingerprint encoder of fold 0 of 4 (casmi26.folds); writes
/kaggle/working/fp_model_fold0.npz.

The v1 recipe (no collision energy, no mass-difference bias, no element head: the encoder of the
0.358 submission), trained without fold 0 of the evaluation pool: the structures with spectra in
enveda-np-examples (gold) and those in src/casmi26/silver_keys.txt (silver: Enveda-only NP-like
structures that PubChem lists) whose InChIKey first block hashes to fold 0. The other folds of
the pool are trained on. `casmi26-validate --oof` then scores every pool molecule with the encoder
that never saw it, and a submission can average all 4. Written by scripts/make_kernels.py.

Inputs: the competition data, casmi26-code, casmi26-wheels, casmi26-coconut. Accelerator: GPU.
The dataset takes ~20 minutes, training ~3-4 hours on a T4; the best checkpoint is written as
training goes, so a run cut short still leaves usable weights.
"""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

FOLD = 0
FOLDS = 4

wheels = sorted(
    {
        str(w)
        for root in Path("/kaggle/input").rglob("casmi26-*")
        if root.is_dir()
        for w in root.rglob("*.whl")
    }
)
if not wheels:
    sys.exit("No wheels found under /kaggle/input: attach casmi26-code and casmi26-wheels.")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True
)
import torch

print("casmi26", version("casmi26"), "| rdkit", version("rdkit"), "| torch", torch.__version__,
      flush=True)  # fmt: skip
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU: slow)",
      flush=True)  # fmt: skip

from casmi26.folds import silver_keys
from casmi26.fptrain import main

if not silver_keys():
    sys.exit("silver_keys.txt is missing from the wheel: `casmi26-db silver-keys`, commit, ship.")
coconut = sorted(Path("/kaggle/input").rglob("coconut*.parquet"))
if not coconut:
    sys.exit("coconut.parquet not found: attach casmi26-coconut.")
main(["--work", "/tmp/fp-work", "--out", f"/kaggle/working/fp_model_fold{FOLD}.npz",
      "--fold", str(FOLD), "--folds", str(FOLDS), "--no-ce", "--dm-bins", "0", "--aux-weight",
      "0", "--steps", "30000", "--max-minutes", "330", "--seed", str(100 + FOLD),
      "--database", str(coconut[0])])  # fmt: skip
