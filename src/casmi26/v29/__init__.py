"""The public v29 pipeline family, run once and assembled three ways (kaggle/v29).

Three public notebooks above 0.40 on the leaderboard are builds of one pipeline:

* "CASMI26 multi-engine fusion + spectral re-ranking" (wangpenghua's v29 "fusion + popularity +
  GLACIER [M+H]+", adapted; list A here),
* "enveda-casmi-2026" (the same code without the popularity prior in the PubChem channel; list B),
* "CASMI 26: From Spectra to Structures" (dmitriigluzdov's attributed v21 reproduction: FPNet A in
  the main engine, half-weight forward models, GLACIER on every adduct, fusion only without a
  strong library match; list C).

Their shared parts: Ahmed Berat Özer's v4 engine (casmi26-v4b-models: library, 710k-structure
pool, analogue generation, FPNet, five feature families, a 160-feature LightGBM ranker), a PubChem
channel (casmi26-v3-models FPNet A+B over the 106M-row PubChem tier, with the popularity prior of
casmi26-pubchem-popularity-prior), ICEBERG and GLACIER forward models re-ordering same-formula
groups, a gated merge, and reciprocal-rank fusion with a second engine (megayak's two-ranker
engine on prvsiyan's analog-propagation baseline, with ChEBI / LIPID MAPS).

Files copied from the v29 notebook (Apache-2.0 Kaggle notebook code; changes marked "casmi26:"):
pv.py, pv_fp.py, casmi_engine.py and eng_runner.py (the second engine), probe_core2.py (CORE + the
v17 popularity patch) and pc_runner.py (the PubChem channel). They are copied to /kaggle/working
and run in their own processes, as in the notebooks. assemble.py holds the list logic of all
three notebooks as plain functions (tested in tests/test_v29.py); kaggle/v29/submit.py runs it all.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_FILES = ("pv.py", "pv_fp.py", "casmi_engine.py", "eng_runner.py")
PUBCHEM_FILES = ("probe_core2.py", "pc_runner.py")


def copy_files(names, dest) -> list[Path]:
    """Copy runtime files of this package to `dest` (the notebooks run them from /kaggle/working)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        out.append(Path(shutil.copy2(HERE / name, dest / name)))
    return out
