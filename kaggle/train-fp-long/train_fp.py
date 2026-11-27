"""GPU notebook: train the merged-input fingerprint model for longer (55k steps instead of 30k)
and save /kaggle/working/fp_model_long.npz, a drop-in replacement for casmi26-train-fp's output.

Inputs (kernel-metadata.json): the competition data, casmi26-code (the wheel), casmi26-wheels
(RDKit) and casmi26-coconut (decoy structures). Accelerator: GPU. Takes 1-5 hours; the best
checkpoint is written as training goes, so a run cut short still leaves usable weights.
"""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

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

print(
    "casmi26",
    version("casmi26"),
    "| rdkit",
    version("rdkit"),
    "| torch",
    torch.__version__,
    flush=True,
)
print(
    "GPU:",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU: slow)",
    flush=True,
)

from casmi26.fptrain import main

coconut = sorted(Path("/kaggle/input").rglob("coconut*.parquet"))
# Same recipe as casmi26-train-fp, trained longer: the public notebook gained +0.036 on the
# leaderboard from retraining its merged-input model for longer. The best checkpoint is kept.
args = [
    "--work",
    "/tmp/fp-work",
    "--out",
    "/kaggle/working/fp_model_long.npz",
    "--steps",
    "55000",
    "--patience",
    "12",
    "--max-minutes",
    "600",
    "--seed",
    "21",
]
if coconut:
    args += ["--database", str(coconut[0])]
main(args)
