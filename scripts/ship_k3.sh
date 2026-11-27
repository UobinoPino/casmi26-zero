#!/usr/bin/env bash
# First board test of the K3 design: the V16 notebook (stage 1, board 0.464/0.465) with the PubChem channel listing 100,
# then a final cell (scripts/cells/k3_merge_cell.py) that replaces its list by our ranker's: the union of its stage
# lists, ranked by ONE XGBoost model on list ranks + our two-tower model's scores. Needs the private dataset
# robertomanea/casmi26-k3 (cluster/k3_ship.sh). The commit run is V16's own 12-molecule run: the cell really runs there
# and must print "K3 MERGE {...}". One submission.
#   bash scripts/ship_k3.sh > kout-logs/casmi26-k3-merge.log 2>&1; tail -n 30 kout-logs/casmi26-k3-merge.log
set -uo pipefail
NB=experiments/kaggle/nb/dg-v16.ipynb
DG="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
SLUG="${SLUG:-casmi26-k3-merge}"; cell="/tmp/$SLUG-cell.py"
{ echo "K3_ON = True"; cat scripts/cells/k3_merge_cell.py; } > "$cell"
mkdir -p kout-logs
APPEND_CELL="$cell" DATASETS="$DG robertomanea/casmi26-k3" FORCE_GPU=1 bash scripts/adopt_file.sh \
  dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures "$SLUG" \
  "V16 stage 1 + K3 learned merge (list ranks + two-tower scores, PubChem 100)" "$NB" "K = 25=>K = 100"
grep -ho 'K3 MERGE[^\\"]*' "kout-$SLUG"/*.log 2>/dev/null | head -2
