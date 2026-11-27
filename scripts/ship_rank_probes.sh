#!/usr/bin/env bash
# Board probes of the 0.487 base's rank histogram: the base unchanged (scripts/ship_base0487.sh) + a final cell
# (scripts/cells/rank_probe.py) that rewrites submission.csv. One submission each:
#   r1  rank 1 alone                     score = share of hidden molecules answered at rank 1
#   r2  rank 2 alone, in slot 1          score = share whose answer sits second (half of it = ceiling of a top-2 swap)
#   r3  ranks 3..25 moved up to 1..23    score = sum over deeper answers of 1/(r - 2)
# Two Kaggle runs at a time (the third waits for a free GPU session); each log in kout-logs/casmi26-p487-<probe>.log.
#   bash scripts/ship_rank_probes.sh [r1 r2 r3]        (default: all three)
# On another base: NB=experiments/kaggle/nb/base_0500s.ipynb PTAG=p0500 S487=ozertuu/0-498-casmi26-dual-neural-physical-isomer
# in front (kernels casmi26-p0500-r1, ...; the dataset list is that notebook's).
set -uo pipefail
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
tag="${PTAG:-p487}"
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(r1 r2 r3)
mkdir -p kout-logs
for m in "${probes[@]}"; do
  case "$m" in r1|r2|r3) ;; *) echo "unknown probe $m (r1, r2, r3)"; exit 2 ;; esac
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-$tag-$m"; cell="/tmp/$slug-cell.py"
  { echo "PROBE_MODE = '$m'"; cat scripts/cells/rank_probe.py; } > "$cell"
  echo "==> probe $m: kernel robertomanea/$slug, log kout-logs/$slug.log"
  SLUG="$slug" MSG="$tag base, rank probe $m" APPEND_CELL="$cell" bash scripts/ship_base0487.sh > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
echo "==> all done:"
for m in "${probes[@]}"; do
  echo "$m: $(grep -ho 'RANK PROBE[^\\"]*' "kout-casmi26-$tag-$m"/*.log 2>/dev/null | head -1) | $(tail -n 1 "kout-logs/casmi26-$tag-$m.log")"
done
