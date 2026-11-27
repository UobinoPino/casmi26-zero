"""GPU notebook: train fingerprint model v3 and save /kaggle/working/fp_model_v3.npz.

v3 = the v2 architecture (collision energy, mass-difference attention bias, element-count head)
trained WITHOUT the C2P validation structures (src/casmi26/c2p_keys.txt: Enveda-only NP-like
molecules that PubChem lists), so the realistic class-2 validation is honest, and with PubChem
entries among the in-window decoys, so it learns to separate the isomers a PubChem window is full
of. Inputs: the competition data, casmi26-code, casmi26-wheels, casmi26-coconut and (for the
PubChem decoys) casmi26-pubchem. Accelerator: GPU. Takes 1-5 hours; the best checkpoint is written
as training goes.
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

from casmi26.databases import C2P_KEYS
from casmi26.fptrain import main

if not C2P_KEYS.exists():
    sys.exit("c2p_keys.txt is missing from the wheel: run `casmi26-db c2p-keys`, commit, push.")
coconut = sorted(Path("/kaggle/input").rglob("coconut*.parquet"))
pubchem = sorted(Path("/kaggle/input").rglob("pubchem_smiles*.parquet"))
args = [
    "--work",
    "/tmp/fp-work",
    "--out",
    "/kaggle/working/fp_model_v3.npz",
    "--holdout-keys",
    str(C2P_KEYS),
    "--negatives",
    "127",
    "--steps",
    "40000",
    "--patience",
    "10",
    "--max-minutes",
    "540",
    "--seed",
    "53",
]
if coconut:
    args += ["--database", str(coconut[0])]
if pubchem:
    args += ["--database", str(pubchem[0]), "--decoy-sample", "500000"]
print("decoys:", *(coconut[:1] + pubchem[:1]) or ["training structures only"], flush=True)
main(args)
