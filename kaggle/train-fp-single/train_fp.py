"""GPU notebook: train the single-spectrum fingerprint model (casmi26.fptrain, --merge-p 0) and
save /kaggle/working/fp_model_single.npz, which the submission kernel reads as this notebook's
output alongside casmi26-train-fp's merged-input model.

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
# Single-spectrum model: never trained on merged inputs, so it reads each spectrum on its own and
# complements the merged-input model of casmi26-train-fp (the submission averages the two).
args = [
    "--work",
    "/tmp/fp-work",
    "--out",
    "/kaggle/working/fp_model_single.npz",
    "--merge-p",
    "0",
    "--steps",
    "40000",
    "--max-minutes",
    "600",
    "--seed",
    "11",
]
if coconut:
    args += ["--database", str(coconut[0])]
main(args)
