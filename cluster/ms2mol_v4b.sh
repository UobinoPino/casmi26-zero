#!/usr/bin/env bash
# MS2Mol-style m4b: m4a fine-tuned further with three changes taken from the MS2Mol paper's ablations
# (chemrxiv-2023-vsmpx-v4, appendix C):
#   - precursor masking (--prec-mask 0.5): the precursor formula and the neutral losses hidden in half the training
#     spectra, so the decoder reads structure from fragments instead of recalling training structures of a formula
#     (their biggest effect after the tokenizer: CASMI close matches 0.32 -> 0.27 without it). Decoding still keeps
#     to the formula, so test time is unchanged.
#   - loss weighted 1 / (entries of the structure) (--weight-structures)
#   - dropout 0.2 (their tuned value; ours was 0.1)
# Every test also re-ranks with the fingerprint head (--fp-weights): candidate score = beam score + w x soft Tanimoto
# to the fingerprint predicted from the spectrum (their reranker's "property predicted from the spectrum" features).
#   bash cluster/submit.sh --name ms4b --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 8 --no-stage -- env RUN=m4b EPOCHS=10 bash cluster/ms2mol_v4b.sh
# Only the tests (e.g. m4a's model with the fingerprint re-ranking):
#   ... -- env RUN=m4a SKIP_TRAIN=1 bash cluster/ms2mol_v4b.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m4b}" D="$DIFFMS_DATA/allpos5" P="$DIFFMS_DATA/proxy-np2"
RUNS="/scratch_local/$USER/ms2mol-runs" R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
INIT="${INIT:-$RUNS/m4a/best.pt}"
FPW_GRID="${FPW_GRID:-0,0.5,1,2,4}"
mkdir -p "$R" "$O"
for f in "$D/export.json" "$P/export.json"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
# the proxy's candidate formulas under the five-adduct ranker, made here if missing (CPU, beside the training).
# The ranker is fitted once on 3000 training spectra and checked on only 300 test spectra: scoring the whole
# allpos5 test split took m4a's job past its 8 h, so its tests never ran.
( if [ ! -s "$P/formulas_test_r3.tsv" ]; then
    if [ ! -s "$D/formula_ranker.json" ]; then
      "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --limit 300 --out "$D/formulas_test_r.tsv" \
        --fit "${FIT:-3000}" --model "$D/formula_ranker.json" > "$O/formulas.log" 2>&1
    fi
    "$DIFFMS_PY" "$here/formula_find.py" --data "$P" --split test --out "$P/formulas_test_r3.tsv" \
      --model "$D/formula_ranker.json" >> "$O/formulas.log" 2>&1
  fi ) &
fpid=$!
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  [ -e "$INIT" ] || { echo "missing $INIT (m4a not finished?)" >&2; exit 2; }
  log "train $run from $INIT: ${EPOCHS:-10} epochs, lr ${LR:-5e-5}, precursor mask ${PMASK:-0.5}, dropout ${DROPOUT:-0.2}, structure weights"
  "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --out "$R" --init "$INIT" --epochs "${EPOCHS:-10}" --batch "${BS:-128}" \
    --lr "${LR:-5e-5}" --warmup "${WARMUP:-1000}" --beta2 0.98 --workers 12 --meta --n-adducts 5 --max-len 256 --aug 0.5 \
    --fp-bits "${FPBITS:-2048}" --fp-weight "${FPW:-1.0}" --prec-mask "${PMASK:-0.5}" --weight-structures \
    --dropout "${DROPOUT:-0.2}" \
    2>&1 | tee -a "$R/train.log" | grep --line-buffered -E "^(data|warm start|model|structure|precursor|continuing|EPOCH)|Error|Traceback"
  cp -f "$R/metrics.jsonl" "$O/"
fi
log "waiting for the proxy formulas"
wait $fpid || true
grep -h -E "^(RANKER|FORMULA)" "$O/formulas.log" 2>/dev/null | cut -c1-300 || true
[ -s "$P/formulas_test_r3.tsv" ] || { echo "no proxy formulas: see $O/formulas.log" >&2; exit 2; }
ev() {   # ev NAME DATA [eval args...]
  local name="$1" data="$2"; shift 2
  log "test: $name"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$data" --ckpt "$R/${CKPT:-best}.pt" --out "$R/$name" --beam 25 --amp fp16 \
    --fp-weights "$FPW_GRID" "$@" 2>&1 | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|seconds_per_molecule|formulas|fp_sim_true|fp_sim_all)"' || true
  python3 - "$R/$name/score.json" <<'PY' || true
import json, sys
r = json.load(open(sys.argv[1]))
print("  by fingerprint weight:", {k: v["mrr25"] for k, v in r.get("by_fp_weight", {}).items()})
PY
  cp -rf "$R/$name" "$O/"
}
ev heldout-all-true "$D" --limit 300
ev proxy-found5 "$P" --formulas "$P/formulas_test_r3.tsv" --nform 5
ev proxy-true "$P"
log "done (m2: proxy found 0.181, proxy true 0.225)"
