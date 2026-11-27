#!/usr/bin/env bash
# Fine-tune V16's ICEBERG (ms-pred 2.1, MassSpecGym msg_all weights, as shipped in its casmi26-iceberg dataset) on the
# competition's Enveda timsTOF spectra (cluster/mspred_data.sh), with ms-pred's own msg_all training settings except
# the learning rate (lower: a fine-tune) and the epochs. Every step is skipped when its output exists, so a run cut by
# the 16 h limit continues where it stopped (the trainers also resume from their last.ckpt).
#   MODE i   intensity model only (fragment trees from the shipped generator)
#   MODE gi  generator, then intensity model on the new generator's trees
#   SPLIT f0 fold-safe (splitK fold 0's evaluation molecules = test: offline check), all = every structure (Kaggle)
# Before training, the shipped intensity model is scored on the same test spectra (same trees in MODE i), so the log
# shows shipped vs fine-tuned on held-out Enveda molecules. Weights in the runner's form go to
# /work/$USER/mspred-models/DATA/ice-MODE-SPLIT/{gen,inten}.pt (28 MB).
#   bash cluster/submit.sh --name ice --gpus 1 --cpus 32 --mem 120 --hours 16 --no-stage -- env MODE=i SPLIT=f0 bash cluster/mspred_iceberg.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/mspred_env.sh"
data="${DATA:-enveda}" mode="${MODE:-i}" split="${SPLIT:-f0}" ep="${EPOCHS:-20}" W="${WORKERS:-16}"
# the data sits on one GPU node's scratch (gpu01): check before building anything here
[ -f "$MSPRED_DATA/$data/magma_outputs/magma_tree.hdf5" ] || { echo "no data on $(hostname -s) (submit with --host gpu01, or run cluster/mspred_data.sh NAME=$data here)" >&2; exit 2; }
dg16_master > /dev/null
mspred_env
mspred_link "$data"
SHIP="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-iceberg/ckpt"
run="ice-$mode-$split${SFX:-}" R="$MSPRED_RUNS/$data/ice-$mode-$split${SFX:-}"
mkdir -p "$R"
cd "$MSPRED_DIR"
CFG=configs/iceberg/msg_all
py="$MSPRED_PY"
log() { echo "[$(date -Is)] $*"; }
[ -f "$R/ship_gen.ckpt" ] || "$py" "$here/mspred_ckpt.py" lightning "$SHIP/gen.pt" "$R/ship_gen.ckpt"
[ -f "$R/ship_inten.ckpt" ] || "$py" "$here/mspred_ckpt.py" lightning "$SHIP/inten.pt" "$R/ship_inten.ckpt"
gen_ckpt="$R/ship_gen.ckpt"
# MODE i: the trees come from the shipped generator and cover every spectrum, whatever the split: one copy per dataset
T="$R"
if [ "$mode" = i ]; then
  for o in "$MSPRED_RUNS/$data"/ice-i-*; do
    [ "$o" != "$R" ] && [ -f "$o/preds_inten.done" ] && { T="$o"; log "reusing the fragment trees of $(basename "$o")"; break; }
  done
fi
if [ "$mode" = gi ]; then
  if [ ! -f "$R/gen/.done" ]; then
    log "generator fine-tune"
    "$py" "$here/mspred_ft.py" src/ms_pred/iceberg/train_gen.py "$CFG/dag_train_msg_all_iceberg.yaml" "$SHIP/gen.pt" \
      dataset-name="$data" split-name="split_$split.tsv" save-dir="$R/gen" max-epochs="$ep" learning-rate="${LR_GEN:-0.0003}" \
      num-workers="$W" batch-size="${BS_GEN:-32}"
    touch "$R/gen/.done"
  fi
  gen_ckpt="$R/gen/ckpt/gen/best.ckpt"
fi
if [ ! -f "$T/preds/.done" ]; then
  # --num-gpu-workers 0: in this process (ms-pred's GPU workers are forked after CUDA is initialised: illegal memory access)
  log "fragment trees for every spectrum ($(basename "$gen_ckpt"))"
  "$py" src/ms_pred/iceberg/predict_gen.py --gpu --dataset-name "$data" --split-name "split_$split.tsv" \
    --checkpoint-pth "$gen_ckpt" --save-dir "$T/preds" --batch-size 96 --num-cpu-workers "$W" --num-gpu-workers 0 \
    --threshold 0.0 --max-nodes 100 --num-decoys 0
  touch "$T/preds/.done"
fi
if [ ! -f "$T/preds_inten.done" ]; then
  log "adding observed intensities to the trees"
  "$py" data_scripts/dag/add_dag_intens.py --pred-dag-path "$T/preds/tree_preds.hdf5" \
    --true-dag-path "$MSPRED_DATA/$data/subformulae/no_subform.hdf5" --out-dag-path "$T/preds_inten.hdf5" --num-workers "$W"
  touch "$T/preds_inten.done"
fi
common=(dataset-name="$data" split-name="split_$split.tsv" magma-dag-folder="$T/preds_inten.hdf5" num-workers="$W")
if [ ! -f "$R/ship_eval/.done" ]; then
  log "the shipped intensity model on the test spectra (the reference)"
  "$py" "$here/mspred_ft.py" src/ms_pred/iceberg/train_inten.py "$CFG/dag_inten_train_msg_all_iceberg.yaml" "$SHIP/inten.pt" \
    "${common[@]}" save-dir="$R/ship_eval" test-checkpoint="$R/ship_inten.ckpt" max-epochs=0 min-epochs=0 || log "reference evaluation failed (continuing)"
  touch "$R/ship_eval/.done"
fi
if [ ! -f "$R/inten/.done" ]; then
  log "intensity fine-tune"
  "$py" "$here/mspred_ft.py" src/ms_pred/iceberg/train_inten.py "$CFG/dag_inten_train_msg_all_iceberg.yaml" "$SHIP/inten.pt" \
    "${common[@]}" save-dir="$R/inten" max-epochs="$ep" min-epochs=0 learning-rate="${LR_INT:-0.0002}"
  touch "$R/inten/.done"
fi
mkdir -p "$R/runner"
"$py" "$here/mspred_ckpt.py" runner "$gen_ckpt" "$R/runner/gen.pt"
"$py" "$here/mspred_ckpt.py" runner "$R/inten/ckpt/inten/best.ckpt" "$R/runner/inten.pt"
out="/work/$USER/mspred-models/$data/$run"; mkdir -p "$out"; cp "$R/runner/gen.pt" "$R/runner/inten.pt" "$out/"
log "test loss, shipped vs fine-tuned (lower is better):"
grep -hiE "test.*loss|loss.*test" "$R/ship_eval"/*.log "$R/inten"/*.log 2>/dev/null | tail -n 8 || true
log "weights -> $out"
