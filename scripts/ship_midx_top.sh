#!/usr/bin/env bash
# Rank probe: the midx base (experiments/kaggle/nb/midx.ipynb, unchanged) with every answer list cut to its first K
# candidates (scripts/cells/midx_gate.py, KEEP_TOP). K = 1: board = share of molecules midx gets right at rank 1, so
# 0.479 minus it = what ranks 2-25 earn (the size of the isomer-ranking prize).
#   bash scripts/ship_midx_top.sh 1 > kout-logs/casmi26-midx-top1.log 2>&1
set -uo pipefail
K="$1"; SLUG="casmi26-midx-top$K"; cell="/tmp/$SLUG-cell.py"
{ echo "KEEP_TOP = $K"; cat scripts/cells/midx_gate.py; } > "$cell"
SRC="${SRC:-baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479}"
APPEND_CELL="$cell" FORCE_GPU=1 bash scripts/adopt_file.sh "$SRC" "$SLUG" \
  "midx 0.479 with every list cut to its first $K (rank probe)" experiments/kaggle/nb/midx.ipynb
grep -h 'KEEP_TOP' "kout-$SLUG"/*.log 2>/dev/null | head -2
