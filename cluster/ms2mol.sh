#!/usr/bin/env bash
# MS2Mol-style model (cluster/ms2mol.py): train on the Enveda export DiffMS's fine-tune made (enveda-ft on gpu01:
# 153k structures, Murcko-scaffold split), then test on its 300 held-out-scaffold molecules with formula-constrained
# beam search, scored like the competition (InChIKey first block, top-1 / top-10 / MRR@25). Runs in DiffMS's Python
# environment (torch 2.3.1, RDKit). Continues from its own last.pt when cut by the 16 h limit (same command again).
# Progress (one line per epoch) in this job's log; metrics and the test score copied to $CASMI_RESULTS/ms2mol/$RUN.
#   bash cluster/submit.sh --name ms2mol --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 16 --no-stage -- env EPOCHS=30 bash cluster/ms2mol.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m1}" D="$DIFFMS_DATA/${DATA:-enveda-ft}"
R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
mkdir -p "$R" "$O"
[ -f "$D/export.json" ] || { echo "no export in $D (run cluster/diffms_ft.sh once: it makes it)" >&2; exit 2; }
export PYTHONUNBUFFERED=1
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  log "train $run: ${EPOCHS:-30} epochs, batch ${BS:-128}, d ${DMODEL:-512}"
  "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --out "$R" --epochs "${EPOCHS:-30}" --batch "${BS:-128}" \
    --d "${DMODEL:-512}" --lr "${LR:-0.0003}" --workers 12 2>&1 | tee -a "$R/train.log" | grep --line-buffered -E "^(data|model|continuing|EPOCH)|Error|Traceback"
  cp -f "$R/metrics.jsonl" "$O/" 2>/dev/null || true
fi
log "test $run on the held-out scaffolds: beam ${BEAM:-25}"
"$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --ckpt "$R/${CKPT:-best}.pt" --out "$R/eval-b${BEAM:-25}" --beam "${BEAM:-25}" \
  2>&1 | tee "$R/eval.log" | grep --line-buffered -v "^EVAL"
cp -rf "$R/eval-b${BEAM:-25}" "$O/"
log "done"
