#!/usr/bin/env bash
# Contrastive fine-tune of V16's GLACIER on the Enveda timsTOF spectra: ms-pred's train_contr_joint.py with its
# MassSpecGym contrastive settings (configs/glacier/joint_contr_finetune_msg.yaml: entropy contrastive loss, decoys =
# PubChem structures of the same formula), starting from the shipped weights. Unlike the plain fine-tune (board: GLACIER
# 0.464 -> 0.431), the loss rewards scoring the true structure above its isomers, which is how V16 uses GLACIER.
# One train / val spectrum per structure (split_f0_1ps.tsv: contrastive steps cost several forward passes each).
# Weights in the runner's form -> /work/$USER/mspred-models/DATA/glc-SPLIT/glacier.pt
#   bash cluster/submit.sh --name msglc --host gpu01 --gpus 1 --cpus 32 --mem 160 --hours 16 --no-stage -- env SPLIT=f0 EPOCHS=3 bash cluster/mspred_glacier_contr.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/mspred_env.sh"
data="${DATA:-enveda}" split="${SPLIT:-f0}" ep="${EPOCHS:-3}" W="${WORKERS:-16}"
D="$MSPRED_DATA/$data"
[ -f "$D/magma_outputs/magma_tree_with_inten.done" ] || { echo "no GLACIER data on $(hostname -s) (run cluster/mspred_glacier.sh there first)" >&2; exit 2; }
dg16_master > /dev/null
mspred_env
mspred_link "$data"
log() { echo "[$(date -Is)] $*"; }
SHIP="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-glacier/ckpt/glacier.pt"
run="glc-$split${SFX:-}" R="$MSPRED_RUNS/$data/glc-$split${SFX:-}"
mkdir -p "$R" "$MSPRED_DATA/pubchem"
cd "$MSPRED_DIR"
py="$MSPRED_PY"
PC="$MSPRED_DATA/pubchem/pubchem_formulae_inchikey.hdf5"
if [ ! -f "$PC.done" ]; then
  u=https://zenodo.org/records/15529765/files/pubchem_formulae_inchikey.hdf5
  log "PubChem formula -> structures map: $(curl -sIL "$u" | grep -i '^content-length' | tail -1 | tr -d '\r')"
  curl -sSL --retry 5 -o "$PC" "$u" && touch "$PC.done"
  ls -la "$PC"
fi
sp="$D/splits/split_${split}_1ps.tsv"
if [ ! -f "$sp" ]; then
  "$py" - "$D" "$split" <<'PY'
import sys, pandas as pd, numpy as np
d, split = sys.argv[1], sys.argv[2]
s = pd.read_csv(f"{d}/splits/split_{split}.tsv", sep="\t")
lab = pd.read_csv(f"{d}/labels.tsv", sep="\t", usecols=["spec", "inchikey"])
s = s.merge(lab, left_on="name", right_on="spec")
s["ik"] = s["inchikey"].str[:14]
rng = np.random.default_rng(0)
s["r"] = rng.random(len(s))
keep = s[(s.split == "test") | (s.sort_values("r").groupby("ik").cumcount().reindex(s.index) == 0)]
keep[["name", "split"]].to_csv(f"{d}/splits/split_{split}_1ps.tsv", sep="\t", index=False)
print("one spectrum per structure:", keep.split.value_counts().to_dict())
PY
fi
[ -f "$R/ship.ckpt" ] || "$py" "$here/mspred_ckpt.py" lightning "$SHIP" "$R/ship.ckpt"
if [ ! -f "$R/train/.done" ]; then
  log "GLACIER contrastive fine-tune ($ep epochs)"
  "$py" "$here/mspred_ft.py" src/ms_pred/glacier/train_contr_joint.py configs/glacier/joint_contr_finetune_msg.yaml "$SHIP" \
    dataset-name="$data" split-name="split_${split}_1ps.tsv" num-workers="$W" save-dir="$R/train" \
    train-checkpoint="$R/ship.ckpt" pubchem-map-path="$PC" max-epochs="$ep" min-epochs=0
  touch "$R/train/.done"
fi
best=$(find "$R/train" -name "best*.ckpt" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)
[ -n "$best" ] || { log "no best checkpoint"; exit 1; }
out="/work/$USER/mspred-models/$data/$run"; mkdir -p "$out"
"$py" "$here/mspred_ckpt.py" runner "$best" "$out/glacier.pt"
log "test metrics:"; grep -hiE "test_" "$R/train"/*.log 2>/dev/null | tail -n 8 || true
log "weights ($best) -> $out/glacier.pt"
