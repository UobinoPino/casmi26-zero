#!/usr/bin/env bash
# m6 on the novelty split's hard half AS KAGGLE RUNS IT: formulas found from the spectrum (the five-adduct ranker,
# top 5), not the true formula. m6b: true formula 0.177 offline, board (no training and no pool structure) 0.001.
# If this score is near the true-formula one, formula finding is not what breaks on the board.
#   bash cluster/submit.sh --name ms6f --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 3 --no-stage -- env RUN=m6b bash cluster/ms2mol_v6_found.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"; source "$here/diffms_env.sh"; diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
run="${RUN:-m6b}" D="$DIFFMS_DATA/allpos5" R="/scratch_local/$USER/ms2mol-runs/${RUN:-m6b}" O="$CASMI_RESULTS/ms2mol/${RUN:-m6b}"
S="$D/splits/split_novel.tsv" F="$D/formulas_novel_test.tsv"
for f in "$S" "$R/best.pt" "$D/formula_ranker.json"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }; done
[ -s "$F" ] || "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --split-file "$S" --out "$F" --model "$D/formula_ranker.json" \
  2>&1 | grep -E "^(RANKER|FORMULA)" | cut -c1-300
for n in 1 5; do
  echo "[$(date -Is)] $run hard half, found formulas, top $n"
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --split-file "$S" --split test --ckpt "$R/best.pt" --out "$R/novel-test-found$n" \
    --beam 25 --amp fp16 --formulas "$F" --nform "$n" 2>&1 \
    | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|formulas)"' | sed "s/^/[$run found$n] /" || true
  mkdir -p "$O"; cp -rf "$R/novel-test-found$n" "$O/" || true
done
echo "[$(date -Is)] done (true formula: m6b 0.177)"
