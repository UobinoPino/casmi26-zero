#!/usr/bin/env bash
# Rank probes of the STAGE-1 list inside the 0.487 base (submission_baseline0465.csv: board 0.465 as a whole), to see
# where the board's rank-2 answers (0.078 of the molecules in the final list) come from:
#   r2  stage 1's second candidate alone, in slot 1   score = share of molecules whose answer stage 1 puts second
#   r1  stage 1's first candidate alone               score = share it answers first (final list: 0.448)
# If stage-1 r2 is about 0.078 too, the later layers do not demote answers: nothing to undo. If it is clearly lower,
# a later promotion pushes right answers to rank 2. The commit run is the smoke run, so the probe cell really runs.
#   bash scripts/ship_stage1_probe.sh [r2 r1]        (default: r2; one submission each)
set -uo pipefail
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(r2)
mkdir -p kout-logs
for m in "${probes[@]}"; do
  case "$m" in r1|r2|r3) ;; *) echo "unknown probe $m"; exit 2 ;; esac
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-p465-$m"; cell="/tmp/$slug-cell.py"
  { echo "PROBE_MODE = '$m'"; echo "PROBE_SOURCE = 'submission_baseline0465.csv'"; cat scripts/cells/rank_probe.py; } > "$cell"
  echo "==> stage-1 probe $m: kernel robertomanea/$slug, log kout-logs/$slug.log"
  SLUG="$slug" MSG="0.487 base, stage-1 list, rank probe $m" APPEND_CELL="$cell" \
    bash scripts/ship_base0487.sh "COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'" > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
for m in "${probes[@]}"; do echo "$m: $(grep -ho 'RANK PROBE[^\\"]*' "kout-casmi26-p465-$m"/*.log 2>/dev/null | head -1) | $(tail -n 1 "kout-logs/casmi26-p465-$m.log")"; done
