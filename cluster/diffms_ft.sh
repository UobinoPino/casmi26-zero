#!/usr/bin/env bash
# DiffMS fine-tune on the Enveda timsTOF spectra: every enveda-180 [M+H]+ structure (spectra merged per structure,
# diffms_export.py), split by Murcko scaffold (2% of scaffolds held out as test, 300 of those kept for testing; 3% val),
# starting from the public NPLIB1 end-to-end model (BASE=canopus) or the MassSpecGym one (BASE=msg), at DiffMS's
# fine-tuning learning rate (2e-4). Continues from its own last.ckpt when cut by the 16 h limit (same command again).
# Progress (DiffMS's metrics.csv: train loss, val NLL per epoch) copied to $CASMI_RESULTS/diffms/ft-$BASE$TAG.
# Test afterwards with diffms_zero.sh (DATA=enveda-ft SPLIT=split_eval CKPT=<the printed last.ckpt> TAG=...).
#   bash cluster/submit.sh --name dmft --host gpu01 --gpus 1 --cpus 16 --mem 96 --hours 16 --no-stage -- env EPOCHS=20 bash cluster/diffms_ft.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env
log() { echo "[$(date -Is)] $*"; }
base="${BASE:-canopus}" run="ft-${BASE:-canopus}${TAG:-}"
D="$DIFFMS_DATA/enveda-ft" R="$DIFFMS_RUNS/$run" O="$CASMI_RESULTS/diffms/$run"
mkdir -p "$R" "$O"
if [ ! -f "$D/export.json" ]; then
  log "export (all enveda-180 [M+H]+ structures)"
  seen=$(find "$DIFFMS_DATA/public" -name labels.tsv | tr '\n' ' ')
  "$DIFFMS_PY" "$here/diffms_export.py" --train "/work/$USER/casmi-data/competition/train.parquet" --out "$D" \
    --libs enveda-180 --adducts "[M+H]+" --max-val 2000 --max-test 300 --max-heavy "${MAX_HEAVY:-80}" --seen $seen --workers 16
fi
cat "$D/export.json"
last=$(find "$R" -name "last*.ckpt" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
if [ -n "$last" ]; then
  # weights only (DiffMS's own resume rebuilds the model from the checkpoint's saved config, which our run never
  # wrote); the learning-rate schedule restarts with the new job
  log "continuing from $last"; start=(general.load_weights="$last")
else
  start=(general.load_weights="$DIFFMS_CKPT/diffms/checkpoints/diffms_$base.ckpt")
fi
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 DIFFMS_NO_TEST=1
( while sleep 120; do       # progress to /work: DiffMS's metrics and log
    m=$(find "$R" -name metrics.csv -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
    [ -n "$m" ] && cp -f "$m" "$O/metrics.csv"
    cp -f "$R/run.log" "$O/run.log" 2>/dev/null || true
  done ) &
prog=$!
log "train from ${start[0]}: ${EPOCHS:-20} epochs, batch ${BS:-64}, lr ${LR:-0.0002}"
(cd "$DIFFMS_DIR/src" && "$DIFFMS_PY" spec2mol_main.py dataset="$base" general.name="ft_$base" general.wandb=disabled \
  "${start[@]}" $([ "$base" = msg ] && echo model.encoder_hidden_dim=512 model.encoder_magma_modulo=2048) \
  dataset.datadir="$D" dataset.labels_file="$D/labels.tsv" dataset.split_file="$D/splits/split.tsv" \
  dataset.subform_folder="$D/subformulae" dataset.spec_folder="$D/spec_files" \
  train.n_epochs="${EPOCHS:-20}" train.batch_size="${BS:-64}" train.lr="${LR:-0.0002}" train.num_workers=8 \
  general.sample_every_val=100000 hydra.run.dir="$R") >> "$R/run.log" 2>&1 \
  || { kill $prog; cp -f "$R/run.log" "$O/"; tail -n 40 "$R/run.log"; exit 1; }
kill $prog 2>/dev/null || true
cp -f "$R/run.log" "$O/"
find "$R" -name "*.ckpt" -printf "%T@ %p %s\n" | sort -n | cut -d' ' -f2-
log "done: test with  env DATA=enveda-ft SPLIT=split_eval CKPT=$(find "$R" -name "last*.ckpt" -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2-) TAG=$run NSAMP=10 EBS=25 MODELS=$base bash cluster/diffms_zero.sh"
