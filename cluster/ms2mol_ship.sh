#!/usr/bin/env bash
# Package the MS2Mol-style model for Kaggle and upload it as the PRIVATE dataset robertomanea/casmi26-ms2mol:
# the inference code (ms2mol.py, formula_find.py, diffms_export.py, ms2mol_kaggle.py), DiffMS's MIT-licensed
# sub-formula code (src/mist/utils, with its licence), the model (RUN's best.pt, weights only), the formula ranker,
# an RDKit wheel for Python 3.12 (used only if the Kaggle image lacks RDKit). The weights were trained on the
# competition data (CC BY-NC): private dataset only. Then (AMPCHECK=1) the held-out test again in fp16, as the
# notebook runs it, to check fp16 changes nothing.
#   bash cluster/submit.sh --name msship --host gpu01 --gpus 1 --cpus 8 --mem 32 --hours 3 --no-stage -- env RUN=m1 bash cluster/ms2mol_ship.sh
#   (m2: env RUN=m2 DATA=allpos: its own formula ranker; a new version of the same private dataset)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m1}" D="$DIFFMS_DATA/${DATA:-enveda-ft2}" R="/scratch_local/$USER/ms2mol-runs/$run"   # m2: DATA=allpos
P="$CASMI_NODE/ms2mol-pkg"; rm -rf "$P"; mkdir -p "$P/diffms_src/src/mist" "$P/wheels" "$P/casmi26"
cp "$here"/{ms2mol.py,formula_find.py,diffms_export.py,ms2mol_kaggle.py} "$P/"
cp "$CASMI_REPO/src/casmi26/"{__init__.py,chem.py,fragments.py} "$P/casmi26/"      # our fragment explanation (rescoring)
cp -r "$DIFFMS_DIR/src/mist/utils" "$P/diffms_src/src/mist/"; rm -rf "$P/diffms_src/src/mist/utils/__pycache__"
touch "$P/diffms_src/src/__init__.py" "$P/diffms_src/src/mist/__init__.py"
cp "$DIFFMS_DIR/LICENSE" "$P/diffms_src/LICENSE"
cp "$D/formula_ranker.json" "$P/"
# every training-set structure, as InChIKey first blocks (the competition's column, RDKit's plain key and its
# tautomer-canonical key), for the provenance probe (--exclude-keys)
K="$CASMI_NODE/train_keys.txt"
if [ ! -s "$K" ]; then
  "$DIFFMS_PY" - "/work/$USER/casmi-data/competition/train.parquet" "$K" <<'PY'
import sys
from multiprocessing import Pool
import pyarrow.dataset as pads
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
t = pads.dataset(sys.argv[1]).to_table(columns=["inchikey14", "normalized_smiles"]).to_pandas().drop_duplicates()
keys = set(t.inchikey14.dropna().astype(str))
def two(s):
    try:
        m = Chem.MolFromSmiles(s)
        a = Chem.MolToInchiKey(m)[:14]
        b = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
        return a, b
    except Exception:
        return None, None
with Pool(8) as p:
    for a, b in p.imap_unordered(two, t.normalized_smiles.dropna().unique(), chunksize=500):
        keys.update(k for k in (a, b) if k)
open(sys.argv[2], "w").write("\n".join(sorted(keys)))
print("training keys:", len(keys))
PY
fi
cp "$K" "$P/train_keys.txt"
"$DIFFMS_PY" - "$R/${CKPT:-best}.pt" "$P/model.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
torch.save(dict(model=ck["model"], vocab=ck["vocab"], cfg=ck["cfg"]), sys.argv[2])
print("model: epoch", ck["epoch"], "val loss", round(ck["best"], 4))
PY
uv tool run --from pip pip download -q --only-binary=:all: --no-deps --python-version 3.12 \
  --platform manylinux_2_28_x86_64 -d "$P/wheels" "rdkit==2024.9.4"
printf 'MS2Mol-style model for CASMI26 (run %s). Inference: ms2mol_kaggle.py. diffms_src/: code from coleygroup/DiffMS (MIT licence, diffms_src/LICENSE). Weights trained on the competition data: private.\n' "$run" > "$P/README.txt"
ls -la "$P" "$P/wheels"
bash "$here/upload_models.sh" robertomanea/casmi26-ms2mol "casmi26 ms2mol" "$P"
if [ "${AMPCHECK:-1}" = 1 ] && [ -f "$D/formulas_test_r.tsv" ] && [ "${DATA:-enveda-ft2}" = enveda-ft2 ]; then
  log "held-out test in fp16, as on Kaggle"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --ckpt "$R/${CKPT:-best}.pt" --out "$R/eval-found5r-fp16" --beam 25 \
    --formulas "$D/formulas_test_r.tsv" --nform 5 --amp fp16 2>&1 | grep --line-buffered -v "^EVAL"
  cp -rf "$R/eval-found5r-fp16" "$CASMI_RESULTS/ms2mol/$run/"
fi
log "done"
