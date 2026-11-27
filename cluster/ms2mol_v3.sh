#!/usr/bin/env bash
# MS2Mol-style m3 = m2 (board 0.051; proxy 0.181) plus:
#   (1) database structures mixed into training as formula-only examples (ms2mol_db.py: midx's candidate pool;
#       proxy and held-out structures left out), DBR x as many per epoch as there are training spectra
#   (2) fragment rescoring of the candidates (ms2mol_rescore.py), tested on the proxy (and on m2's proxy candidates
#       at once, on CPU, while m3 trains)
#   (3) five adducts: [M+H]+ [M+Na]+ [M+NH4]+ [M+K]+ [M-H2O+H]+ (training, acquisition tokens, formula finder)
# Same model size and 40 epochs as m2; continues where it stopped when cut (same command). The first m3 diverged
# after epoch 1 at m2's settings (lr 3e-4, 2000 warm-up steps): the database examples are longer and spectrum-less,
# so lr 1.5e-4, 6000 warm-up steps, Adam beta2 0.98.
#   bash cluster/submit.sh --name ms3 --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 16 --no-stage -- env RUN=m3 EPOCHS=40 bash cluster/ms2mol_v3.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
dg16_master > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1   # ms2mol / casmi26.fragments for the helpers
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m3}" D="$DIFFMS_DATA/allpos5" P="$DIFFMS_DATA/proxy-np2" TRAIN="/work/$USER/casmi-data/competition/train.parquet"
RUNS="/scratch_local/$USER/ms2mol-runs" R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
mkdir -p "$R" "$O"
[ -f "$P/export.json" ] || { echo "no proxy export $P (cluster/ms2mol_v2.sh makes it)" >&2; exit 2; }
if [ ! -f "$D/export.json" ]; then
  log "export: every positive library, five adducts, per structure / adduct / library, proxy structures left out"
  "$DIFFMS_PY" "$here/diffms_export.py" --train "$TRAIN" --out "$D" --libs all \
    --adducts "[M+H]+,[M+Na]+,[M+NH4]+,[M+K]+,[M-H2O+H]+" --by-lib --exclude-structures-of enveda-np-examples \
    --max-val 3000 --max-heavy "${MAX_HEAVY:-80}" --workers 16 > "$D.export.log" 2>&1 || { tail -n 20 "$D.export.log"; exit 1; }
fi
python3 -c "import json; d=json.load(open('$D/export.json')); print({k: d.get(k) for k in ('spectra','per_adduct_spectra','entries','by_split','per_instrument')})"
# CPU work while the GPU trains: m2's proxy candidates rescored; the formula ranker re-learned (five adducts)
( M2C="$RUNS/m2/proxy-found5/candidates.parquet"
  [ -f "$M2C" ] && "$DIFFMS_PY" "$here/ms2mol_rescore.py" --cands "$M2C" --data "$P" --weights 0,0.5,1,2,4,8 \
    --out "$O/rescore-m2-proxy.json" > "$O/rescore-m2.log" 2>&1
  if [ ! -f "$P/formulas_test_r3.tsv" ]; then
    "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --out "$D/formulas_test_r.tsv" --fit "${FIT:-3000}" \
      --model "$D/formula_ranker.json" > "$O/formulas.log" 2>&1
    "$DIFFMS_PY" "$here/formula_find.py" --data "$P" --split test --out "$P/formulas_test_r3.tsv" --model "$D/formula_ranker.json" >> "$O/formulas.log" 2>&1
  fi ) &
cpid=$!
if [ ! -f "$D/db.parquet" ]; then
  B="$CASMI_MASTER/datasets"
  mapfile -t pools < <(find "$B" -name pool_meta.parquet)
  log "database structures from ${#pools[@]} pool file(s): ${pools[*]}"
  "$DIFFMS_PY" "$here/ms2mol_db.py" --sources "${pools[@]}" ${DB_EXTRA:-} --exclude "$P/molecules.tsv" "$D/molecules.tsv:test,val" \
    --out "$D/db.parquet" --max "${MAX_DB:-3000000}" --workers 16
fi
cat "$D/db.json"; echo
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  log "train $run: ${EPOCHS:-40} epochs, batch ${BS:-128}, d ${DMODEL:-512}, five adducts, database ratio ${DBR:-0.5}, lr ${LR:-0.00015}, warm-up ${WARMUP:-6000} steps, beta2 ${BETA2:-0.98}"
  "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --out "$R" --epochs "${EPOCHS:-40}" --batch "${BS:-128}" --d "${DMODEL:-512}" \
    --lr "${LR:-0.00015}" --warmup "${WARMUP:-6000}" --beta2 "${BETA2:-0.98}" --workers 12 --meta --n-adducts 5 --max-len 256 \
    --aug 0.5 --db "$D/db.parquet" --db-ratio "${DBR:-0.5}" \
    2>&1 | tee -a "$R/train.log" | grep --line-buffered -E "^(data|database|model|continuing|EPOCH)|Error|Traceback"
  cp -f "$R/metrics.jsonl" "$O/"
fi
wait $cpid || true
grep -h "^RESCORE" "$O/rescore-m2.log" 2>/dev/null | sed 's/^RESCORE/RESCORE m2 proxy:/' || true
grep -h -E "^(RANKER|FORMULA)" "$O/formulas.log" | cut -c1-400
ev() {   # ev NAME DATA [eval args...]: decode, then the fragment rescoring of the same candidates
  local name="$1" data="$2"; shift 2
  log "test: $name"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$data" --ckpt "$R/${CKPT:-best}.pt" --out "$R/$name" --beam 25 --amp fp16 "$@" \
    2>&1 | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|seconds_per_molecule|formulas)"' || true
  "$DIFFMS_PY" "$here/ms2mol_rescore.py" --cands "$R/$name/candidates.parquet" --data "$data" --weights 0,0.5,1,2,4,8 \
    --out "$R/$name/rescore.json" | sed "s/^RESCORE/RESCORE $name:/" || true
  cp -rf "$R/$name" "$O/"
}
ev heldout-all-true "$D" --limit 300
ev proxy-found5 "$P" --formulas "$P/formulas_test_r3.tsv" --nform 5
ev proxy-true "$P"
log "done"
