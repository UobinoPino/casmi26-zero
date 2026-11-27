#!/usr/bin/env bash
# Class-3 board probe: the 0.492 notebook + structure editing from rank 3 (scripts/nb_c3edit.py, cluster/c3_kaggle.py),
# with our dataset robertomanea/casmi26-kp attached (fingerprint model and its code); everything else as the 0.492.
# Ranks 1 and 2 are the 0.492's: the board difference is what the edited structures at ranks 3..7 add (the 0.492
# itself varies by about 0.002 from run to run).
# The commit run processes 40 molecules, so the log shows "C3EDIT inserted ..." before the submission is scored.
#   [K=5] [AT=3] [MIN_LEAD=x] bash scripts/ship_0492_c3edit.sh > kout-logs/casmi26-0492-c3edit.log 2>&1; tail -n 30 kout-logs/casmi26-0492-c3edit.log
set -uo pipefail
cd "$(dirname "$0")/.."
K="${K:-5}"; AT="${AT:-3}"
OUT=experiments/kaggle/nb/base_0492_c3edit.ipynb
SLUG="${SLUG:-casmi26-0492-c3edit-k$K}"
uv run python scripts/nb_c3edit.py --base experiments/kaggle/nb/base_0492.ipynb --out "$OUT" --k "$K" --at "$AT" \
  ${MIN_LEAD:+--min-lead "$MIN_LEAD"} || exit 1
st="$(uv run kaggle datasets status robertomanea/casmi26-kp 2>&1)"
grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "robertomanea/casmi26-kp is not ready (status: $st): cluster/kp6.sh uploads it"; exit 1; }
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
NB="$OUT" SLUG="$SLUG" MSG="0.492 + class-3 structure editing, first $K products from rank $AT" \
  ADD_DATASETS="robertomanea/casmi26-kp" bash scripts/ship_base0487.sh
echo "== the class-3 cell in the commit run"
grep -ho 'C3EDIT[^"\\]*\|\[c3edit[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | tail -8
