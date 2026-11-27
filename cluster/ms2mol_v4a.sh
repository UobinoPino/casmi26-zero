#!/usr/bin/env bash
# MS2Mol-style m4a: m2 (board 0.051, classes 2+3 0.032; proxy 0.181) fine-tuned, not retrained:
#   - warm start from m2's best weights (ms2mol.py --init): the 3 new adducts' input columns start at 0
#   - five adducts ([M+H]+ [M+Na]+ [M+NH4]+ [M+K]+ [M-H2O+H]+): the allpos5 export
#   - a fingerprint head on the encoder (Morgan r=2, 2048 bits, BCE added to the loss): structure-aware encoding
#   - no formula-only database examples (they made both m3 runs diverge)
#   - lr 5e-5, 1000 warm-up steps, Adam beta2 0.98, EPOCHS epochs
# Then the same tests as m2's: held-out scaffolds (true formula), the proxy with found and true formulas.
#   bash cluster/submit.sh --name ms4a --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 8 --no-stage -- env RUN=m4a EPOCHS=10 bash cluster/ms2mol_v4a.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m4a}" D="$DIFFMS_DATA/allpos5" P="$DIFFMS_DATA/proxy-np2"
RUNS="/scratch_local/$USER/ms2mol-runs" R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
INIT="${INIT:-$RUNS/m2/best.pt}"
mkdir -p "$R" "$O"
for f in "$D/export.json" "$P/export.json" "$INIT"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
( if [ ! -f "$P/formulas_test_r3.tsv" ]; then      # the five-adduct formula ranker (m3's job may have made it)
    "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --out "$D/formulas_test_r.tsv" --fit "${FIT:-3000}" \
      --model "$D/formula_ranker.json" > "$O/formulas.log" 2>&1
    "$DIFFMS_PY" "$here/formula_find.py" --data "$P" --split test --out "$P/formulas_test_r3.tsv" --model "$D/formula_ranker.json" >> "$O/formulas.log" 2>&1
  fi ) &
fpid=$!
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  log "train $run from $INIT: ${EPOCHS:-10} epochs, lr ${LR:-5e-5}, warm-up ${WARMUP:-1000}, fingerprint head ${FPBITS:-2048} bits x ${FPW:-1.0}"
  "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --out "$R" --init "$INIT" --epochs "${EPOCHS:-10}" --batch "${BS:-128}" \
    --lr "${LR:-5e-5}" --warmup "${WARMUP:-1000}" --beta2 0.98 --workers 12 --meta --n-adducts 5 --max-len 256 --aug 0.5 \
    --fp-bits "${FPBITS:-2048}" --fp-weight "${FPW:-1.0}" \
    2>&1 | tee -a "$R/train.log" | grep --line-buffered -E "^(data|warm start|model|continuing|EPOCH)|Error|Traceback"
  cp -f "$R/metrics.jsonl" "$O/"
fi
wait $fpid || true
grep -h -E "^(RANKER|FORMULA)" "$O/formulas.log" 2>/dev/null | cut -c1-300 || true
ev() {   # ev NAME DATA [eval args...]
  local name="$1" data="$2"; shift 2
  log "test: $name"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$data" --ckpt "$R/${CKPT:-best}.pt" --out "$R/$name" --beam 25 --amp fp16 "$@" \
    2>&1 | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|seconds_per_molecule|formulas)"' || true
  cp -rf "$R/$name" "$O/"
}
ev heldout-all-true "$D" --limit 300
ev proxy-found5 "$P" --formulas "$P/formulas_test_r3.tsv" --nform 5
ev proxy-true "$P"
log "done (m2: proxy found 0.181, proxy true 0.225)"
