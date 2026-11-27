#!/usr/bin/env bash
# Offline predictions for the two board probes (casmi26.rerank rule) and the recall audit, on the
# honest cases' rows (folds 0-4) and on the holdout's: where each channel puts the answer, and how
# deep the stored lists go (the PubChem channel's ranks 26-50 only exist if its list is longer).
#   bash cluster/submit.sh --name probeoff --cpus 16 --mem 64 --hours 2 --no-stage --wait -- bash cluster/probe_offline.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
W="both=0.29 e1only=0.056 e2only=0.14 pc=0.005"
for rows in rerank_rows rerank_rows_holdout; do
  R="$CASMI_RESULTS/$rows.parquet"
  [ -f "$R" ] || { echo "missing $R"; continue; }
  for rule in e2first pcdeep; do
    echo "== $rows: $rule"
    uv run python -m casmi26.rerank rule --rows "$R" --rule "$rule" --weights $W --lib 0.024:0.954
  done
  echo "== $rows: recall (share of molecules; list lengths)"
  uv run python -m casmi26.rerank recall --rows "$R"
done
