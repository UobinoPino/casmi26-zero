#!/usr/bin/env bash
# Looking for an offline set that behaves like the board (MS2Mol-style m1 alone: board 0.02, enveda-180 held-out
# scaffolds 0.236). LIBS (default the natural-product library enveda-np-examples) exported whole as a test set
# (diffms_export.py), formulas found (the learned ranker from enveda-ft2), the model decoded under the top 5 (fp16,
# as on Kaggle) and under the true formula (separates formula failures from model failures); then hits by
# whether the structure is in the model's training set, similarity to it, size.
#   bash cluster/submit.sh --name msproxy --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 6 --no-stage -- env RUN=m1 bash cluster/ms2mol_proxy.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
log() { echo "[$(date -Is)] $*"; }
run="${RUN:-m1}" libs="${LIBS:-enveda-np-examples}" tag="${TAG:-np}"
T="$DIFFMS_DATA/enveda-ft2" D="$DIFFMS_DATA/proxy-$tag"
R="/scratch_local/$USER/ms2mol-runs/$run" O="$CASMI_RESULTS/ms2mol/$run/proxy-$tag"
mkdir -p "$O"
export PYTHONUNBUFFERED=1
if [ ! -f "$D/export.json" ]; then
  log "export $libs as a test set"
  "$DIFFMS_PY" "$here/diffms_export.py" --train "/work/$USER/casmi-data/competition/train.parquet" --out "$D" \
    --libs "$libs" --adducts "[M+H]+" --test-frac 1.0 --val-frac 0.0 --max-heavy "${MAX_HEAVY:-80}" ${MAX_TEST:+--max-test $MAX_TEST} --workers 16 > /dev/null
fi
python3 -c "import json; d=json.load(open('$D/export.json')); print('entries', d['entries'], '| over 80 heavy atoms', d.get('over_max_heavy'))"
[ -f "$D/formulas_test_r.tsv" ] || "$DIFFMS_PY" "$here/formula_find.py" --data "$D" --split test --out "$D/formulas_test_r.tsv" --model "$T/formula_ranker.json"
cat "$D/formulas_test_r.json"; echo
for mode in found5 true; do
  E="$R/proxy-$tag-$mode"
  log "decode ($mode formula)"
  extra=(); [ "$mode" = found5 ] && extra=(--formulas "$D/formulas_test_r.tsv" --nform 5)
  "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --ckpt "$R/${CKPT:-best}.pt" --out "$E" --beam 25 --amp fp16 "${extra[@]}" \
    2>&1 | grep --line-buffered -E '"(n|top1|top10|mrr25|any_candidate|seconds_per_molecule|formulas)"'
  "$DIFFMS_PY" "$here/ms2mol_analyze.py" --data "$D" --train-data "$T" --eval "$E" --out "$E/analysis.json" > /dev/null
  python3 - "$E/analysis.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
for k in ("by_in_training", "by_nearest_train_similarity", "by_heavy_atoms", "nearest_train_similarity_quantiles"):
    print(k, json.dumps(a.get(k)))
PY
  cp -rf "$E" "$O/"
done
log "done"
