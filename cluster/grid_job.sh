#!/usr/bin/env bash
# E006 on offline tests (default: class 2 silver:c2p and class 1 gold:c1; e.g. gold+silver:c2 for
# answers left in Engine 1's database with every spectrum removed), each followed by a replay of
# its PubChem merge under every rule of cluster/merge_grid.json (src/casmi26/kagglenb.py,
# EPILOGUE), then one table: MRR@25 of every rule on every test. Shipped models, as on the board.
#   bash cluster/submit.sh --name grid --gpus 1 --cpus 16 --mem 96 --hours 16 --no-stage -- bash cluster/grid_job.sh
#   bash cluster/submit.sh --name gridc2 --gpus 1 --cpus 16 --mem 120 --hours 12 --no-stage -- bash cluster/grid_job.sh gold+silver:c2
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
specs=("$@"); [ ${#specs[@]} -gt 0 ] || specs=(silver:c2p gold:c1)
export CASMI_MERGE_GRID="$CASMI_REPO/cluster/merge_grid.json" CASMI_KERNEL_NAME=e006g
bash cluster/kaggle_nb.sh "${specs[@]}"
runs=(); for s in "${specs[@]}"; do r="e006g-${s/:/-}"; runs+=("$CASMI_RESULTS/runs/${r//+/-}"); done
out="$CASMI_RESULTS/runs/e006g-grid.txt"; [ $# -eq 0 ] || out="$CASMI_RESULTS/runs/e006g-grid-$(printf '%s_' "${specs[@]//[:+]/-}" | sed 's/_$//').txt"
uv run python -m casmi26.kagglenb grid "${runs[@]}" | tee "$out"
