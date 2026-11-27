"""GPU notebook: train the single-spectrum fingerprint model v2 (collision energy, mass-difference attention bias,
auxiliary element counts) and save /kaggle/working/fp_model_v2.npz.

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
# Model v2: collision energy input, mass-difference attention bias, element-count auxiliary head
# (all on by default in casmi26.fptrain), 127 in-window decoys per spectrum instead of 63.
args = [
    "--work",
    "/tmp/fp-work",
    "--out",
    "/kaggle/working/fp_model_v2_single.npz",
    "--negatives",
    "127",
    "--steps",
    "40000",
    "--patience",
    "10",
    "--max-minutes",
    "540",
    "--seed",
    "41",
    "--merge-p",
    "0",
]
if coconut:
    args += ["--database", str(coconut[0])]
main(args)
