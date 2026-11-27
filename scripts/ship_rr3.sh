#!/usr/bin/env bash
# heliosli's rr3 isomer reranker, now with its dataset attached (our first 0.486 re-run lacked it: the source
# kernel's metadata lists it as an empty slug, so it was dropped and rr3 skipped -> 0.477).
#   1. finds the dataset: RR3=owner/slug if given, else every dataset of heliosli (and a search for "rr3") whose file
#      list holds rr3_config.json
#   2. b486rr3: the 0.486 notebook verbatim + that dataset (should reproduce 0.486)
#   3. midxrr3: midx (0.479) + the two rr3 cells at the end (experiments/kaggle/nb/midx_rr3.ipynb) + that dataset
#   [RR3=owner/slug] bash scripts/ship_rr3.sh [find|b486|midx|all]      (default all; the two runs in parallel)
set -uo pipefail
what="${1:-all}"
mkdir -p kout-logs
find_rr3() {
  { uv run kaggle datasets list --user heliosli --csv 2>/dev/null | tail -n +2 | cut -d, -f1
    uv run kaggle datasets list -s rr3 --csv 2>/dev/null | tail -n +2 | cut -d, -f1
    uv run kaggle datasets list -s casmi26 --user heliosli --csv 2>/dev/null | tail -n +2 | cut -d, -f1; } | sort -u |
  while read -r ref; do
    [ -n "$ref" ] || continue
    if uv run kaggle datasets files "$ref" --page-size 200 2>/dev/null | grep -q "rr3_config.json"; then echo "$ref"; fi
  done
}
if [ -z "${RR3:-}" ]; then
  echo "searching for the dataset with rr3_config.json ..."
  mapfile -t hits < <(find_rr3)
  echo "found: ${hits[*]:-none}"
  [ ${#hits[@]} -ge 1 ] || { echo "not found: open https://www.kaggle.com/code/heliosli/casmi26-0-486 -> Input, and run again with RR3=owner/slug"; exit 1; }
  RR3="${hits[0]}"
fi
echo "rr3 dataset: $RR3"
[ "$what" = find ] && exit 0
if [ "$what" = all ] || [ "$what" = b486 ]; then
  ADD_DATASETS="$RR3" bash scripts/adopt_file.sh heliosli/casmi26-0-486 casmi26-b486rr3 "0.486 notebook + its rr3 dataset" \
    experiments/kaggle/nb/base_0486.ipynb > kout-logs/casmi26-b486rr3.log 2>&1 &
  sleep 90
fi
if [ "$what" = all ] || [ "$what" = midx ]; then
  ADD_DATASETS="$RR3" FORCE_GPU=1 bash scripts/adopt_file.sh baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479 casmi26-midx-rr3 \
    "midx 0.479 + heliosli rr3 isomer reranker" experiments/kaggle/nb/midx_rr3.ipynb > kout-logs/casmi26-midx-rr3.log 2>&1 &
fi
wait
for f in kout-logs/casmi26-b486rr3.log kout-logs/casmi26-midx-rr3.log; do
  [ -f "$f" ] && { echo "== $f"; grep -E "attached|cannot be resolved|submit|refused|failed" "$f" | tail -n 4; }
done
grep -ho '\[rr3\][^"\\]*' kout-casmi26-b486rr3/*.log kout-casmi26-midx-rr3/*.log 2>/dev/null | cut -c1-200 | tail -n 6
