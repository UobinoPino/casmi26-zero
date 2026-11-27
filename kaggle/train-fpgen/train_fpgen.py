"""GPU notebook: train the class-3 decoder (casmi26.fpgen) and save /kaggle/working/fpgen.npz.

The decoder writes structures (SMILES) from a predicted fingerprint and a molecular formula. It is
pretrained on structures alone (COCONUT plus the training structures): a structure's fingerprint
is computed, so no spectrum is needed. The class-3 checks' answers are kept out of the corpus
(the enveda-np-examples structures, src/casmi26/c3r_keys.txt when the wheel has it, and their
tautomers), so casmi26-validate --denovo --fpgen measures it honestly.

Inputs: the competition data, casmi26-code, casmi26-wheels, casmi26-coconut. Accelerator: GPU
(P100 or T4). The corpus takes ~15 minutes, training fits itself into TRAIN_MINUTES (the best
checkpoint is exported as it goes), then a recovery check from true fingerprints.
Attach this notebook's output to kaggle/submit-fusion-c3 (kernel_sources).
"""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

TRAIN_MINUTES = 540  # a GPU session ends at 12 hours; corpus and check take well under one
STEPS = 150_000  # upper bound; the schedule shrinks to what fits in TRAIN_MINUTES
BATCH = 256
HIDDEN = 512
LAYERS = 3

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

from casmi26.fpgen import main

coconut = sorted(Path("/kaggle/input").rglob("coconut*.parquet"))
if not coconut:
    sys.exit("coconut.parquet not found: attach casmi26-coconut.")
work = Path("/tmp/fpgen-work")
work.mkdir(parents=True, exist_ok=True)
corpus = work / "corpus.npz"
out = Path("/kaggle/working/fpgen.npz")
main(["corpus", "--database", str(coconut[0]), "--out", str(corpus),
      "--workers", str(os.cpu_count() or 4)])  # fmt: skip
main(["train", "--corpus", str(corpus), "--out", str(out), "--steps", str(STEPS),
      "--batch", str(BATCH), "--hidden", str(HIDDEN), "--layers", str(LAYERS),
      "--max-minutes", str(TRAIN_MINUTES)])  # fmt: skip
if not out.exists():
    sys.exit("training exported no model")
main(["check", "--model", str(out), "--corpus", str(corpus), "--n", "100"])
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
