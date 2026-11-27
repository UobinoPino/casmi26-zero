#!/usr/bin/env bash
# Several FPNet-2 variants on the leaderboard, each with the same merge rule (or none: -), two
# Kaggle runs at a time (the account's GPU limit). Logs in kout-logs/.
#   bash scripts/ship_fpn2_batch.sh RULE VARIANT...      e.g. pcheavy_s4 dec aux rare meta wt
set -uo pipefail
rule="$1"; shift; [ "$rule" = - ] && rule=
mkdir -p kout-logs
for v in "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  log="kout-logs/fpn2-$v${rule:+-$rule}.log"
  echo "==> $v${rule:+ with $rule}: log $log"
  bash scripts/ship_fpn2.sh "$v" $rule > "$log" 2>&1 &
  sleep 30
done
wait
echo "==> all done:"; for v in "$@"; do log="kout-logs/fpn2-$v${rule:+-$rule}.log"; echo "$v: $(tail -n 1 "$log")"; done
