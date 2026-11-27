#!/usr/bin/env bash
# Score a fine-tuning run's best checkpoint so far on its test spectra (the same evaluation the run does when it ends;
# for split f0 the held-out evaluation molecules of splitK fold 0), next to the shipped model's reference score, and
# export those weights in the runner's form to /work/$USER/mspred-models/DATA/RUN-best/. Training can resume later.
#   env DATA=enveda RUN=ice-i-f0 bash cluster/mspred_ice_eval.sh       (inside a GPU job on the node holding the run)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/mspred_env.sh"
data="${DATA:-enveda}" run="${RUN:-ice-i-f0}" W="${WORKERS:-16}"
R="$MSPRED_RUNS/$data/$run" split="${run##*-}"
best="$R/inten/ckpt/inten/best.ckpt"
[ -f "$best" ] || { echo "no $best on $(hostname -s)" >&2; exit 2; }
dg16_master > /dev/null
mspred_env
mspred_link "$data"
SHIP="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-iceberg/ckpt"
T="$R"; [ -f "$R/preds_inten.done" ] || for o in "$MSPRED_RUNS/$data"/ice-i-*; do [ -f "$o/preds_inten.done" ] && { T="$o"; break; }; done
cd "$MSPRED_DIR"
"$MSPRED_PY" -c "import torch; c=torch.load('$best', map_location='cpu', weights_only=False); print('best checkpoint: epoch', c.get('epoch'), 'step', c.get('global_step'), {k: v.get('best_model_score') for k, v in c.get('callbacks', {}).items() if isinstance(v, dict) and 'best_model_score' in v})"
"$MSPRED_PY" "$here/mspred_ft.py" src/ms_pred/iceberg/train_inten.py configs/iceberg/msg_all/dag_inten_train_msg_all_iceberg.yaml "$SHIP/inten.pt" \
  dataset-name="$data" split-name="split_$split.tsv" magma-dag-folder="$T/preds_inten.hdf5" num-workers="$W" \
  save-dir="$R/best_eval" test-checkpoint="$best" max-epochs=0 min-epochs=0
echo "== test loss (lower is better): shipped, then this run's best checkpoint"
grep -h "test_loss" "$R/ship_eval"/*.log "$R/best_eval"/*.log 2>/dev/null | tail -n 4
out="/work/$USER/mspred-models/$data/$run-best"; mkdir -p "$out"
"$MSPRED_PY" "$here/mspred_ckpt.py" runner "$R/ship_gen.ckpt" "$out/gen.pt"
"$MSPRED_PY" "$here/mspred_ckpt.py" runner "$best" "$out/inten.pt"
echo "weights -> $out"
