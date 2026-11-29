"""The submission kernel of the new pipeline (internet off): casmi26.zero.infer on the competition's test.parquet.

Attached through the kernel's metadata, which scripts/ship_zero.sh writes:
  the competition data
  casmi26-code      the casmi26 wheel
  casmi26-wheels    rdkit, built for this image's Python
  casmi26-zero      the pack of cluster/zero_pack.sh: the encoder, the two rankers, the known structures, the training
                    spectra the library compares with, and the lists the cluster made of the visible test
  casmi26-zero-db   pubchem_smiles.parquet, the table the bench ranked (the lists main, derived, chain and chain4)
LIST says which list is written: main (the gate over the known structures and PubChem), known (the known structures
alone, by their ranker), library (only the candidates with a reference spectrum, by its similarity) or derived (main
with the derivatives of known structures, lane 4, as a third set of the gate); chain and chain4 are main and derived
through the gate that reads the sets, for a pack that holds a chain (cluster/zero_pack.sh with ZPACK_GATE); pub is main
with the public column after the K ranker, for a pack that holds one (ZPACK_PUB=1); chainpub and chain4pub are chain and
chain4 with that column, for a pack that holds both. PACK is the pack's dataset.
scripts/ship_zero.sh sets both.

A molecule that breaks a step loses that step and is counted. A step that breaks as a whole stops the run: the log of
a scoring run cannot be read, so a list that lacks one of its lanes would be taken on the board for the pipeline's
worth. No other pipeline stands behind this one. On the visible test the lists are compared with the ones the cluster
made of the same file with the same pack: there they must be the same.

Kaggle stops a notebook at nine hours and gives no score. The run is held to HOURS, counted from the kernel's first
line: when that is short, the candidates' pieces and lane 4 are stopped where they are (casmi26.zero.infer says what
is cut first), the molecules not reached are listed without that step, and the log says so (ZINFER TIME SHORT). On
the visible test nothing may be cut: scripts/ship_zero.sh refuses a run that was.
"""

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

T0 = time.time()
LIST = "main"
PACK = "casmi26-zero"
HOURS = float(os.environ.get("ZERO_HOURS", 8.0))                            # (the variable: a rehearsal of a run that is short of time)
INPUT = Path(os.environ.get("ZERO_INPUT", "/kaggle/input"))                 # (the two variables: a rehearsal off Kaggle)
OUT = Path(os.environ.get("ZERO_OUT", "/kaggle/working")) / "submission.csv"


def under(name: str) -> list[Path]:
    """The folders of one of our datasets, wherever Kaggle mounts it."""
    return sorted(p for p in INPUT.rglob(name) if p.is_dir())


wheels = sorted({str(w) for name in ("casmi26-code", "casmi26-wheels") for root in under(name) for w in root.rglob("*.whl")})
if not wheels:
    raise RuntimeError(f"no wheel under {INPUT}: attach casmi26-code and casmi26-wheels")
print("Installing:", *(Path(w).name for w in wheels), sep="\n  ")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
importlib.invalidate_caches()

import casmi26  # noqa: E402
import lightgbm  # noqa: E402
import numpy  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

root = Path(casmi26.__file__).parent
names = sorted(p.relative_to(root.parent).as_posix() for p in root.rglob("*.py"))
code = hashlib.md5("\n".join(f"{n} {hashlib.md5((root.parent / n).read_bytes()).hexdigest()}" for n in names).encode()).hexdigest()[:12]
print(f"casmi26 {version('casmi26')} | rdkit {version('rdkit')} | torch {torch.__version__} | lightgbm {lightgbm.__version__} | "
      f"numpy {numpy.__version__} | pandas {pd.__version__} | pyarrow {pyarrow.__version__} | python {sys.version.split()[0]} | "
      f"{os.cpu_count()} cores", flush=True)
print(f"ZINFER code {code} ({len(names)} modules)", flush=True)      # scripts/ship_zero.sh compares it with the wheel it built

packs = sorted({p.parent for folder in under(PACK) for p in folder.rglob("enc_all.pt")})
if not packs:
    raise RuntimeError(f"no enc_all.pt under a dataset called {PACK}: attach the pack of cluster/zero_pack.sh")
pack = packs[0]
note = json.loads((pack / "pack.json").read_text()) if (pack / "pack.json").exists() else {}
wrong = [name for name, f in (note.get("files") or {}).items() if not (pack / name).exists() or (pack / name).stat().st_size != f["bytes"]]
if wrong or not note.get("files"):
    raise RuntimeError(f"the pack on Kaggle is not as the cluster wrote it: {wrong or 'no pack.json'}")
print(f"ZINFER pack {PACK} of {note.get('made')} (commit {note.get('commit') or 'unknown'}): {len(note['files'])} files, each of the size "
      f"the cluster wrote", flush=True)

pubchem = sorted(p for folder in under("casmi26-zero-db") for p in folder.rglob("pubchem_smiles*.parquet"))
if LIST in ("main", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub"):
    if not pubchem:
        raise RuntimeError(f"no pubchem_smiles.parquet under casmi26-zero-db: the list {LIST} needs it")
    rows, want = pq.ParquetFile(pubchem[0]).metadata.num_rows, (note.get("pubchem") or {}).get("rows")
    print(f"ZINFER PubChem table: {rows:,} structures, " + ("the bench's table" if rows == want else f"NOT the bench's table ({want})"),
          flush=True)

from casmi26.paths import data_dir  # noqa: E402
from casmi26.zero import infer  # noqa: E402

test = data_dir() / "test.parquet"
print(f"ZINFER list {LIST} | Kaggle's scoring run: {'yes' if os.getenv('KAGGLE_IS_COMPETITION_RERUN') else 'no'}", flush=True)
info = infer.run(test, pack, OUT, pubchem=pubchem[0] if pubchem else None, which=LIST, procs=os.cpu_count() or 4, errors="molecule",
                 hours=max(HOURS - (time.time() - T0) / 3600.0, 0.001))

try:  # the submission is written: nothing below may stop a scoring run
    there = pack / f"rehearsal_{LIST}.csv"
    ours = pd.read_csv(OUT).set_index("molecule_id")["smiles"]
    theirs = pd.read_csv(there).set_index("molecule_id")["smiles"] if there.exists() else None
    if theirs is None:
        print(f"ZINFER rehearsal: the pack holds no list {LIST} of the cluster's", flush=True)
    elif len(ours) != len(theirs) or set(ours.index) != set(theirs.index):
        print("ZINFER rehearsal: not the file the cluster rehearsed on (Kaggle's scoring run): nothing to compare", flush=True)
    else:
        theirs = theirs.reindex(ours.index)
        first = float((ours.str.split(";").str[0] == theirs.str.split(";").str[0]).mean())
        print(f"ZINFER rehearsal: the same first structure as on the cluster for {first:.1%} of the {len(ours):,} molecules, the same "
              f"whole list for {float((ours == theirs).mean()):.1%}" + ("" if first >= 0.9 else " | DIFFERENT: this is not the run the "
                                                                          "cluster rehearsed"), flush=True)
except Exception as err:  # noqa: BLE001
    print(f"ZINFER rehearsal: could not be compared ({type(err).__name__}: {err})", flush=True)
print(f"ZINFER DONE list {LIST}: {info['molecules']:,} molecules, {len(info['failed'])} broke a step", flush=True)
