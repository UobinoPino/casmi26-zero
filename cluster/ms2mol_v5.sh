#!/usr/bin/env bash
# m5: a CoRe-Gen-style fingerprint-to-structure decoder on m4a (ms2mol_fp.py; arXiv 2605.12980, rebuilt)
#   1. pretrain  the decoder (warm-started from m4a's) on database structures + training structures, each from its
#                own corrupted true fingerprint (corruption 0.3 -> 0.6): EPOCHS_PRE epochs
#   2. finetune  on the training spectra, from the fingerprint m4a's frozen encoder predicts: EPOCHS_FT epochs
#   3. tests     held-out (true formula), proxy (found formulas, top 5), proxy (true formula): m5 alone and m5 ranked
#                together with m4a's candidates from its own tests (ms4aev)
#   bash cluster/submit.sh --name ms5 --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 12 --no-stage -- env RUN=m5 bash cluster/ms2mol_v5.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m5}" D="$DIFFMS_DATA/allpos5" P="$DIFFMS_DATA/proxy-np2"
RUNS="/scratch_local/$USER/ms2mol-runs" R="$RUNS/$run" O="$CASMI_RESULTS/ms2mol/$run"
ENC="${ENC:-$RUNS/m4a/best.pt}" M4A="${M4A:-$RUNS/m4a}"
mkdir -p "$R/pre" "$O"
for f in "$D/export.json" "$P/export.json" "$P/formulas_test_r3.tsv" "$ENC"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
if [ ! -s "$D/db.parquet" ]; then
  mapfile -t pools < <(find "$CASMI_MASTER/datasets" -name pool_meta.parquet)
  log "database structures from ${#pools[@]} pool file(s): ${pools[*]}"
  "$DIFFMS_PY" "$here/ms2mol_db.py" --sources "${pools[@]}" ${DB_EXTRA:-} --exclude "$P/molecules.tsv" "$D/molecules.tsv:test,val" \
    --out "$D/db.parquet" --max "${MAX_DB:-3000000}" --workers 16
fi
log "database structures: $(cat "$D/db.json" | tr -d '\n' | cut -c1-300)"
filt() { tee -a "$1" | grep --line-buffered -E "^(decoder|initialised|pretrain|finetune|pretraining|continuing|EPOCH)|Error|Traceback"; }
if [ "${SKIP_PRE:-0}" != 1 ]; then
  log "pretrain: ${EPOCHS_PRE:-8} epochs, lr ${LR_PRE:-2e-4}"
  "$DIFFMS_PY" "$here/ms2mol_fp.py" pretrain --data "$D" --db "$D/db.parquet" --enc "$ENC" --out "$R/pre" \
    --epochs "${EPOCHS_PRE:-8}" --lr "${LR_PRE:-2e-4}" --batch "${BS:-128}" --workers 14 2>&1 | filt "$R/pre/train.log"
  cp -f "$R/pre/metrics.jsonl" "$O/metrics_pre.jsonl"
fi
if [ "${SKIP_FT:-0}" != 1 ]; then
  log "finetune on m4a's predicted fingerprints: ${EPOCHS_FT:-3} epochs, lr ${LR_FT:-5e-5}"
  "$DIFFMS_PY" "$here/ms2mol_fp.py" finetune --data "$D" --enc "$ENC" --init "$R/pre/best.pt" --out "$R" \
    --epochs "${EPOCHS_FT:-3}" --lr "${LR_FT:-5e-5}" --batch "${BS:-128}" --workers 12 2>&1 | filt "$R/train.log"
  cp -f "$R/metrics.jsonl" "$O/metrics_ft.jsonl"
fi
ev() {   # ev NAME DATA [eval args...]
  local name="$1" data="$2"; shift 2
  log "test: $name"
  "$DIFFMS_PY" "$here/ms2mol_fp.py" eval --data "$data" --enc "$ENC" --ckpt "$R/${CKPT:-best}.pt" --out "$R/$name" \
    --beam 25 --amp fp16 --merge "$M4A/$name/candidates.parquet" "$@" > "$R/$name.log" 2>&1 || { tail -n 20 "$R/$name.log"; return 0; }
  python3 - "$R/$name/score.json" <<'PY' || true
import json, sys
r = json.load(open(sys.argv[1]))
print(f"  n {r['n']}, any candidate {r['any_candidate']}, {r['seconds_per_molecule']} s per molecule")
for k, v in r["by_ranking"].items():
    print(f"  {k:20s} top1 {v['top1']:.4f}  top10 {v['top10']:.4f}  mrr25 {v['mrr25']:.4f}")
PY
  cp -rf "$R/$name" "$O/"
}
ev heldout-all-true "$D" --limit 300
ev proxy-found5 "$P" --formulas "$P/formulas_test_r3.tsv" --nform 5
ev proxy-true "$P"
log "done (m4a: held-out 0.229, proxy found 0.1975, proxy true 0.2505)"
