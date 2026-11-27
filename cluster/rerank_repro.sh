#!/usr/bin/env bash
# The reranker inside E006 at the hidden test's scale, before a submission: Kaggle's smoke run only
# has 12 molecules (all library hits, so the reranker path with real candidates never runs there),
# and Kaggle shows no log of its hidden-test rerun. This runs E006 with exactly the edits a
# submission gets (casmi26.rerank edits) on ~400 offline molecules (splitK folds 0 and 1, both
# engines' pools: gold+silver:c2e), from the private dataset's files staged into the master mirror
# (robertomanea/casmi26-rerank), all four models, and prints the RERANK lines (rows, memory, peak
# memory of the notebook process: Kaggle's T4 x2 machine has about 29 GB) and the run's scores.
#   bash cluster/submit.sh --name rrrepro --gpus 1 --cpus 16 --mem 96 --hours 6 --no-stage --wait -- bash cluster/rerank_repro.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
ds="$CASMI_MASTER/datasets/robertomanea/casmi26-rerank"
rm -rf "$ds"; mkdir -p "$ds/casmi26"
printf '"""casmi26: only what the reranker needs on Kaggle."""\n' > "$ds/casmi26/__init__.py"
cp src/casmi26/metric.py src/casmi26/rerank.py "$ds/casmi26/"
cp "$CASMI_RESULTS/rerank/model_ranks.txt" "$ds/model.txt"
for v in all nolib noe1; do cp "$CASMI_RESULTS/rerank/model_$v.txt" "$ds/model_$v.txt"; done
orig="$(ls "$CASMI_MASTER"/kernels/canqiang/casmi26-e006-window-40-ice-fallback-true/*.ipynb | head -1)"
dump="$CASMI_NODE/tmp/e1dump-repro"; rm -rf "$dump"
uv run python -m casmi26.rerank edits --variant all --extra ranks nolib noe1 --dump "$dump" \
  --apply "$orig" "$CASMI_MASTER/kernels/local/e006-rerank/e006-rerank.ipynb"
CASMI_KERNEL=local/e006-rerank CASMI_KERNEL_NAME=rrrepro bash cluster/kaggle_nb.sh "gold+silver:c2e@0,1" \
  > "$CASMI_RESULTS/logs/rrrepro-run.log" 2>&1 || echo "THE RUN FAILED: see $CASMI_RESULTS/logs/rrrepro-run.log"
out="$CASMI_RESULTS/runs/rrrepro-gold-silver-c2e-f01"
echo "== RERANK lines, E1DUMP failures, tracebacks"
grep -rh "RERANK\|E1DUMP\|Traceback\|Error" "$CASMI_RESULTS/logs/rrrepro-run.log" "$out"/*.log 2>/dev/null | cut -c1-400 | sort -u | head -40
echo "== dumps: $(ls "$dump" 2>/dev/null | wc -l) molecules"
for f in submission.csv submission_ranks.csv submission_nolib.csv submission_noe1.csv; do
  [ -f "$out/$f" ] && echo "$f: $(($(wc -l < "$out/$f") - 1)) rows" || echo "$f: MISSING"
done
cat "$out/score_summary.txt" 2>/dev/null | head -30 || true
