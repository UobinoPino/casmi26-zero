#!/usr/bin/env bash
# One V16 (dmitriigluzdov, board 0.464) variant on Kaggle: V16's own datasets plus EXTRA (space-separated, may be
# empty), the literal edits given (each "OLD=>NEW", each must match the notebook exactly once), run and submitted once.
# Record the board score in calibration/board_ledger.csv.
#   bash scripts/ship_dg16.sh SLUG "MESSAGE" "EXTRA DATASETS" ["OLD=>NEW" ...] > kout-logs/SLUG.log 2>&1
set -uo pipefail
NB=experiments/kaggle/nb/dg-v16.ipynb
DG="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
slug="$1" msg="$2" extra="$3"; shift 3
DATASETS="$DG $extra" bash scripts/adopt_file.sh dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures "$slug" "$msg" "$NB" "$@"
