#!/usr/bin/env bash
# MS2Mol-style m2: what the natural-product proxy said m1 lacks (proxy MRR 0.009, board 0.02, enveda-180 held-out 0.236).
#   data   every positive library in the competition data ([M+H]+ and [M+Na]+), one entry per structure, adduct and
#          library (no mixing of instruments), Murcko-scaffold split as before (the same held-out scaffolds as m1's
#          test); every structure of the proxy library enveda-np-examples left out of all libraries
#   model  the acquisition in every token (adduct, instrument class, Enveda or not, collision energy), SMILES up to
#          256 tokens, spectrum augmentation (peak dropout, intensity noise) on half the samples, EPOCHS epochs
#   formulas  the ranker re-learned on this data, 300 candidates per spectrum (natural products have many)
# Then: held-out scaffolds (all libraries, true formula); enveda-180 held-out with found formulas (m1: 0.236); the
# proxy with found and true formulas (m1: 0.009 / 0.012). Continues where it stopped when cut (same command).
#   bash cluster/submit.sh --name ms2 --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 16 --no-stage -- env RUN=m2 EPOCHS=40 bash cluster/ms2mol_v2.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m2}" D="$DIFFMS_DATA/allpos" P="$DIFFMS_DATA/proxy-np2" TRAIN="/work/$USER/casmi-data/competition/train.parquet"
R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
mkdir -p "$R" "$O"
export PYTHONUNBUFFERED=1
if [ ! -f "$D/export.json" ]; then
  log "export: every positive library, per structure / adduct / library, proxy structures left out"
  "$DIFFMS_PY" "$here/diffms_export.py" --train "$TRAIN" --out "$D" --libs all --adducts "[M+H]+,[M+Na]+" --by-lib \
    --exclude-structures-of enveda-np-examples --max-val 3000 --max-heavy "${MAX_HEAVY:-80}" --workers 16 > "$D.export.log" 2>&1 \
    || { tail -n 20 "$D.export.log"; exit 1; }
fi
python3 -c "import json; d=json.load(open('$D/export.json')); print({k: d.get(k) for k in ('spectra','excluded_structures','entries','by_split','per_lib','per_instrument','over_max_heavy')})"
if [ ! -f "$P/export.json" ]; then
  log "export the proxy (enveda-np-examples, all of it as a test set, with acquisition columns)"
  "$DIFFMS_PY" "$here/diffms_export.py" --train "$TRAIN" --out "$P" --libs enveda-np-examples --adducts "[M+H]+" \
    --test-frac 1.0 --val-frac 0.0 --max-heavy "${MAX_HEAVY:-80}" --workers 16 > /dev/null
fi
# the formula ranker and the formulas, on CPU, while the GPU trains
( if [ ! -f "$P/formulas_test_r2.tsv" ]; then
    "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --out "$D/formulas_test_r.tsv" --fit "${FIT:-3000}" \
      --model "$D/formula_ranker.json" > "$R/formulas.log" 2>&1
    "$DIFFMS_PY" "$here/formula_find.py" --data "$P" --split test --out "$P/formulas_test_r2.tsv" --model "$D/formula_ranker.json" >> "$R/formulas.log" 2>&1
  fi ) &
fpid=$!
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  log "train $run: ${EPOCHS:-40} epochs, batch ${BS:-128}, d ${DMODEL:-512}, acquisition tokens, SMILES <= 256, augmentation 0.5"
  "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --out "$R" --epochs "${EPOCHS:-40}" --batch "${BS:-128}" --d "${DMODEL:-512}" \
    --lr "${LR:-0.0003}" --workers 12 --meta --max-len 256 --aug 0.5 2>&1 | tee -a "$R/train.log" \
    | grep --line-buffered -E "^(data|model|continuing|EPOCH)|Error|Traceback"
  cp -f "$R/metrics.jsonl" "$O/"
fi
wait $fpid || true
grep -h -E "^(RANKER|FORMULA)" "$R/formulas.log" | cut -c1-400
ev() {   # ev NAME DATA [eval args...]
  local name="$1" data="$2"; shift 2
  log "test: $name"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$data" --ckpt "$R/${CKPT:-best}.pt" --out "$R/$name" --beam 25 --amp fp16 "$@" \
    2>&1 | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|seconds_per_molecule|formulas)"' || true
  cp -rf "$R/$name" "$O/"
}
ev heldout-all-true "$D" --limit 300
ev heldout-enveda180-found5 "$D" --lib enveda-180 --limit 300 --formulas "$D/formulas_test_r.tsv" --nform 5
ev proxy-found5 "$P" --formulas "$P/formulas_test_r2.tsv" --nform 5
ev proxy-true "$P"
log "done"
