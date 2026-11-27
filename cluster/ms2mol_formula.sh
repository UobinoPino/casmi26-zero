#!/usr/bin/env bash
# The MS2Mol-style test as Kaggle would run it: no true formula. (1) The same export as DiffMS's fine-tune, again
# (deterministic: checked identical) but now with the raw merged peaks (enveda-ft2/peaks.parquet); (2) formulas found
# from each held-out spectrum (cluster/formula_find.py: accuracy printed); (3) the trained model decoded under the
# top 1 and the top 2 formulas found, peaks re-assigned under each. Compare with the true-formula score (m1: MRR 0.258).
# FIT=N learns the formula ranker on N training spectra first; NFORMS (default 5) formulas decoded; WEIGHTS: how much
# the formula's log-probability counts against the model's own score, each scored from the same decode.
#   bash cluster/submit.sh --name msform --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 6 --no-stage -- env RUN=m1 FIT=3000 bash cluster/ms2mol_formula.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m1}" D1="$DIFFMS_DATA/enveda-ft" D="$DIFFMS_DATA/enveda-ft2"
R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run"
mkdir -p "$O"
export PYTHONUNBUFFERED=1
if [ ! -f "$D/export.json" ]; then
  log "export again, with the raw peaks"
  seen=$(find "$DIFFMS_DATA/public" -name labels.tsv | tr '\n' ' ')
  "$DIFFMS_PY" "$here/diffms_export.py" --train "/work/$USER/casmi-data/competition/train.parquet" --out "$D" \
    --libs enveda-180 --adducts "[M+H]+" --max-val 2000 --max-test 300 --max-heavy "${MAX_HEAVY:-80}" --seen $seen --workers 16 > /dev/null
fi
cmp -s "$D1/labels.tsv" "$D/labels.tsv" && cmp -s "$D1/splits/split.tsv" "$D/splits/split.tsv" \
  || { echo "the new export differs from the one the model was trained and tested on" >&2; exit 2; }
# the formula ranker: learned on FIT training spectra (0: the hand-set score), then applied to the held-out ones
F="$D/formulas_test${FIT:+_r}.tsv"
if [ ! -f "$F" ]; then
  log "finding formulas for the held-out spectra${FIT:+ (ranker learned on $FIT training spectra)}"
  "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --out "$F" ${FIT:+--fit $FIT --model $D/formula_ranker.json}
fi
cat "${F%.tsv}.json"; echo
for k in ${NFORMS:-5}; do
  E="$R/eval-found$k${FIT:+r}-b${BEAM:-25}"
  log "decode under the top $k formula(s) found: beam ${BEAM:-25}"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --ckpt "$R/${CKPT:-best}.pt" --out "$E" --beam "${BEAM:-25}" \
    --formulas "$F" --nform "$k" --formula-weights "${WEIGHTS:-0,0.5,1,2,4}" 2>&1 | grep --line-buffered -v "^EVAL"
  cp -rf "$E" "$O/"
done
cp -f "${F%.tsv}".* "$O/"; [ -f "$D/formula_ranker.json" ] && cp -f "$D/formula_ranker.json" "$O/"
log "done"
