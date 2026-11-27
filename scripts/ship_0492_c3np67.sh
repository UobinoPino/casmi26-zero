#!/usr/bin/env bash
# Class-3 board probe: the 0.492 notebook + the 67M natural-product-like library from rank 3 (scripts/nb_c3np67.py,
# cluster/c3_np67_kaggle.py), with our datasets robertomanea/casmi26-kp (fingerprint model and its code) and
# robertomanea/casmi26-np67 (the library sorted by mass: cluster/c3_np67idx.sh) attached; everything else as the 0.492.
# Ranks 1 and 2 are the 0.492's: the board difference is what the library's structures at ranks 3.. add (the 0.492
# itself varies by about 0.002 from run to run).
# TTA=libana: the test-time variant of scripts/ship_tta.sh first (board 0.493 alone), then the library: one final cell,
# libana's structures at ranks 3-5 as in its own submission, then the library's first K at rank 3 (libana's move down).
# The commit run is the notebook's smoke run (12 visible molecules with real lists), so its log must show
# "index check: ..." with three non-zero counts and "C3NP67 inserted N structures" with N > 0 before the score.
#   [K=1] [AT=3] [MAX_N=n] [MIN_LEAD=x] [TTA=libana] bash scripts/ship_0492_c3np67.sh > kout-logs/casmi26-0492-c3np67.log 2>&1; tail -n 30 kout-logs/casmi26-0492-c3np67.log
set -uo pipefail
cd "$(dirname "$0")/.."
K="${K:-1}"; AT="${AT:-3}"; TTA="${TTA:-}"
tag="k$K${MAX_N:+-n$MAX_N}"
opts=(--k "$K" --at "$AT" --commit-limit 0 ${MAX_N:+--max-n "$MAX_N"} ${MIN_LEAD:+--min-lead "$MIN_LEAD"})
BASE="${BASE:-experiments/kaggle/nb/base_0492.ipynb}"      # BASE=.../base_0498.ipynb S487=owner/slug: on the 0.498
bt="$(basename "$BASE" .ipynb)"; bt="${bt#base_}"
if [ -n "$TTA" ]; then
  SLUG="${SLUG:-casmi26-$bt-$TTA-np67-$tag}"
  NBF="$BASE"; cell="/tmp/$SLUG-cell.py"
  uv run python scripts/nb_c3np67.py --cell-out "/tmp/$SLUG-np67.py" "${opts[@]}" || exit 1
  { echo "TTA = dict(mode='$TTA')"; cat scripts/cells/tt_lib.py scripts/cells/tta_lib.py scripts/cells/tta_variants.py
    echo; echo; cat "/tmp/$SLUG-np67.py"; } > "$cell"
  python3 -c "import sys; compile(open(sys.argv[1]).read(), 'cell', 'exec')" "$cell" || exit 1
  export APPEND_CELL="$cell"
  MSG="$bt base + test-time: $TTA, then 67M library, first $K same-formula structure(s) from rank $AT${MAX_N:+, n <= $MAX_N}"
else
  SLUG="${SLUG:-casmi26-$bt-c3np67-$tag}"
  NBF="experiments/kaggle/nb/base_${bt}_c3np67.ipynb"
  uv run python scripts/nb_c3np67.py --base "$BASE" --out "$NBF" "${opts[@]}" || exit 1
  MSG="$bt + 67M natural-product-like library, first $K same-formula structure(s) from rank $AT${MAX_N:+, n <= $MAX_N}"
fi
for d in robertomanea/casmi26-kp robertomanea/casmi26-np67; do
  st="$(uv run kaggle datasets status "$d" 2>&1)"
  grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "$d is not ready (status: $st): cluster/kp6.sh / cluster/c3_np67idx.sh upload them"; exit 1; }
done
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
NB="$NBF" SLUG="$SLUG" MSG="$MSG" ADD_DATASETS="robertomanea/casmi26-kp robertomanea/casmi26-np67" \
  bash scripts/ship_base0487.sh "COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'"
echo "== the 67M cell (and the test-time cell) in the commit run"
grep -ho 'C3NP67[^"\\]*\|\[c3np67[^"\\]*\|\[tta\][^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | tail -10
