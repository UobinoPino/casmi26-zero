#!/usr/bin/env bash
# Copy a DiffMS test run (RUN = its folder name under the runs dir, e.g. zero-canopus-s10) off gpu01's local disk (its log and the finished batches) to /work, where the login node can
# read it, and score whatever batches are finished (diffms_score.py, with the accuracy-vs-samples curve).
# For a run cut by the time limit, or to look at one still running. On gpu01 (the GPU queue reaches it).
#   bash cluster/submit.sh --name dmcollect --host gpu01 --gpus 1 --cpus 4 --mem 16 --hours 1 --no-stage --wait -- env RUN=zero-canopus bash cluster/diffms_collect.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
run="${RUN:?RUN=zero-canopus or zero-msg}"
R="$DIFFMS_RUNS/$run" O="$CASMI_RESULTS/diffms/$run"
mkdir -p "$O"
cp -f "$R/run.log" "$O/" 2>/dev/null || true
ls -l --time-style=+%H:%M "$R/preds" 2>/dev/null | awk 'NR>1 {print $6, $7}' | sort > "$O/batches.txt" || true
echo "finished batch files (time, name):"; cat "$O/batches.txt"
grep -E "^WEIGHTS|Traceback|Error" "$R/run.log" | tail -5 || true
n=$( (ls "$R"/preds/*_pred_*.pkl 2>/dev/null || true) | wc -l)
if [ "$n" -gt 0 ]; then
  "$DIFFMS_PY" "$here/diffms_score.py" --preds "$R/preds" --molecules "$DIFFMS_DATA/enveda-zero/molecules.tsv" --out "$O/score"
else
  echo "no finished batch yet"
fi
