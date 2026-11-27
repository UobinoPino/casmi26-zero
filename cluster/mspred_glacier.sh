#!/usr/bin/env bash
# Fine-tune V16's GLACIER (ms-pred glacier.JointModel, MassSpecGym weights, as shipped in its casmi26-glacier dataset)
# on the competition's Enveda timsTOF spectra (cluster/mspred_data.sh), with ms-pred's MassSpecGym training settings
# except the learning rate (lower: a fine-tune), the epochs and min-epochs 0. Steps are skipped when done; training
# resumes from its last.ckpt after the 16 h limit. EVAL_ONLY=1: only score + export the best checkpoint so far.
#   1 the MAGMa trees with observed intensities (what GLACIER trains on), once per dataset
#   2 the shipped GLACIER on the test spectra (reference; split f0: splitK fold 0's held-out molecules)
#   3 fine-tune   4 the best checkpoint on the same test spectra; runner-form weights ->
#     /work/$USER/mspred-models/DATA/gl-SPLIT/glacier.pt
#   bash cluster/submit.sh --name msgl --host gpu01 --gpus 1 --cpus 32 --mem 120 --hours 16 --no-stage -- env SPLIT=f0 bash cluster/mspred_glacier.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/mspred_env.sh"
data="${DATA:-enveda}" split="${SPLIT:-f0}" ep="${EPOCHS:-8}" W="${WORKERS:-16}"
[ -f "$MSPRED_DATA/$data/magma_outputs/magma_tree.hdf5" ] || { echo "no data on $(hostname -s) (submit with --host gpu01)" >&2; exit 2; }
dg16_master > /dev/null
mspred_env
mspred_link "$data"
SHIP="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-glacier/ckpt/glacier.pt"
run="gl-$split${SFX:-}" R="$MSPRED_RUNS/$data/gl-$split${SFX:-}"
mkdir -p "$R"
cd "$MSPRED_DIR"
py="$MSPRED_PY" CFG=configs/glacier/joint_train_msg.yaml
log() { echo "[$(date -Is)] $*"; }
D="$MSPRED_DATA/$data"
if [ ! -f "$D/magma_outputs/magma_tree_with_inten.done" ]; then
  log "MAGMa trees + observed intensities"
  "$py" data_scripts/dag/add_dag_intens.py --pred-dag-path "$D/magma_outputs/magma_tree.hdf5" \
    --true-dag-path "$D/subformulae/no_subform.hdf5" --out-dag-path "$D/magma_outputs/magma_tree_with_inten.hdf5" \
    --num-workers "${WORKERS_CPU:-30}" --magma-output
  touch "$D/magma_outputs/magma_tree_with_inten.done"
fi
[ -f "$R/ship.ckpt" ] || "$py" "$here/mspred_ckpt.py" lightning "$SHIP" "$R/ship.ckpt"
common=(dataset-name="$data" split-name="split_$split.tsv" num-workers="$W")
if [ ! -f "$R/ship_eval/.done" ]; then
  log "the shipped GLACIER on the test spectra (the reference)"
  "$py" "$here/mspred_ft.py" src/ms_pred/glacier/train_joint.py "$CFG" "$SHIP" "${common[@]}" save-dir="$R/ship_eval" \
    test-checkpoint="$R/ship.ckpt" max-epochs=0 min-epochs=0 || log "reference evaluation failed (continuing)"
  touch "$R/ship_eval/.done"
fi
best="$R/train/version_0/best.ckpt"
if [ -z "${EVAL_ONLY:-}" ] && [ ! -f "$R/train/.done" ]; then
  log "GLACIER fine-tune"
  "$py" "$here/mspred_ft.py" src/ms_pred/glacier/train_joint.py "$CFG" "$SHIP" "${common[@]}" save-dir="$R/train" \
    max-epochs="$ep" min-epochs=0 learning-rate="${LR:-0.00015}"
  touch "$R/train/.done"
fi
[ -f "$best" ] || { log "no best checkpoint yet ($best)"; exit 1; }
log "the fine-tuned GLACIER's best checkpoint on the test spectra"
"$py" -c "import torch; c=torch.load('$best', map_location='cpu', weights_only=False); print('best checkpoint: epoch', c.get('epoch'), 'step', c.get('global_step'))"
"$py" "$here/mspred_ft.py" src/ms_pred/glacier/train_joint.py "$CFG" "$SHIP" "${common[@]}" save-dir="$R/best_eval" \
  test-checkpoint="$best" max-epochs=0 min-epochs=0
out="/work/$USER/mspred-models/$data/$run"; mkdir -p "$out"
"$py" "$here/mspred_ckpt.py" runner "$best" "$out/glacier.pt"
log "test loss, shipped then fine-tuned (lower is better):"
grep -h "test_loss" "$R/ship_eval"/*.log "$R/best_eval"/*.log 2>/dev/null | grep -v "^ " | tail -n 4 || true
log "weights -> $out/glacier.pt"
