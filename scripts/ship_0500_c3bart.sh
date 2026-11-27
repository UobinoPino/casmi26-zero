#!/usr/bin/env bash
# Class-3 board probe: the 0.500 base (slim copy) + the fine-tuned decoder's structures from rank 3 (scripts/nb_c3bart.py,
# cluster/c3_bart_kaggle.py), with our datasets robertomanea/casmi26-kp (fingerprint model and its code) and
# robertomanea/casmi26-bart (the decoder's checkpoints and the formula table: cluster/c3_bart_pack.sh) attached; everything
# else as the base. Ranks 1 and 2 are the base's: the board difference is what the decoder adds from rank 3 (the base
# itself varies by about 0.002 from run to run).
#   MODE=inter  the decoder's structures alternate with what stands at ranks 3.., the list's own structure first (default)
#   MODE=dec    alternate, the decoder's structure first        MODE=push  the decoder's K first, the rest below
# The commit run is the notebook's smoke run (12 visible molecules with real lists; COMMIT=fast: the placeholder file), so
# its log must show "C3BART inserted N structures" with N > 0 before the score.
#   [MODE=inter] [K=11] [AT=3] [NF=4] [NCK=0] [COMMIT=smoke] bash scripts/ship_0500_c3bart.sh > kout-logs/casmi26-0500s-c3bart.log 2>&1; tail -n 40 kout-logs/casmi26-0500s-c3bart.log
set -uo pipefail
cd "$(dirname "$0")/.."
MODE="${MODE:-inter}"; K="${K:-11}"; AT="${AT:-3}"; NF="${NF:-4}"; NCK="${NCK:-0}"; COMMIT="${COMMIT:-smoke}"
BASE="${BASE:-experiments/kaggle/nb/base_0500s.ipynb}"
bt="$(basename "$BASE" .ipynb)"; bt="${bt#base_}"
SLUG="${SLUG:-casmi26-$bt-c3bart-$MODE}"
cell="/tmp/$SLUG-cell.py"
uv run python scripts/nb_c3bart.py --cell-out "$cell" --mode "$MODE" --k "$K" --at "$AT" --formulas "$NF" --n-ckpt "$NCK" || exit 1
for d in robertomanea/casmi26-kp robertomanea/casmi26-bart; do
  st="$(uv run kaggle datasets status "$d" 2>&1)"
  grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "$d is not ready (status: $st): cluster/kp6.sh / cluster/c3_bart_pack.sh upload them"; exit 1; }
done
export S487="${S487:-ozertuu/0-498-casmi26-dual-neural-physical-isomer}"
edits=(); [ "$COMMIT" = smoke ] && edits=("COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'")
NB="$BASE" SLUG="$SLUG" MSG="$bt base + decoder (BART) from rank $AT: mode $MODE, k $K, $NF formulas" APPEND_CELL="$cell" \
  ADD_DATASETS="robertomanea/casmi26-kp robertomanea/casmi26-bart" bash scripts/ship_base0487.sh "${edits[@]}"
echo "== the decoder cell in the commit run"
grep -ho 'C3BART[^"\\]*\|\[c3bart[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | tail -24
