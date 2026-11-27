#!/usr/bin/env bash
# Price probe S1/S2: the midx base (experiments/kaggle/nb/midx.ipynb, unchanged) + a final cell
# (scripts/cells/midx_gate.py) that gives the FRAC least confident molecules the single answer "C". The board drop
# against 0.479 = what midx earns on those molecules = the price of handing their top slots to new candidates.
#   bash scripts/ship_midx_blank.sh 0.4 > kout-logs/casmi26-midx-blank40.log 2>&1
set -uo pipefail
FRAC="$1"; PCT=$(python3 -c "print(round(float('$FRAC')*100))")
SLUG="casmi26-midx-blank$PCT"
cell="/tmp/$SLUG-cell.py"
{ echo "BLANK_FRAC = $FRAC"; cat scripts/cells/midx_gate.py; } > "$cell"
SRC="${SRC:-baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479}"
APPEND_CELL="$cell" FORCE_GPU=1 bash scripts/adopt_file.sh "$SRC" "$SLUG" \
  "midx 0.479 + the $PCT% least confident molecules blanked to C (price probe)" experiments/kaggle/nb/midx.ipynb
grep -h 'GATE frac' "kout-$SLUG"/*.log 2>/dev/null | head -2
