#!/usr/bin/env bash
# After the budget test (fold 0 at two budgets), the rest of Engine 1's fingerprint models at the
# chosen budget, queued one job after another: folds 1+2, folds 3+4, then the real-test model with
# two seeds (an ensemble of two, like the shipped pair). Fold 0 is reused from the budget test.
#   bash cluster/engine1_fp_all.sh MINUTES        (from the login node; MINUTES <= 840)
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
m="$1"; [ "$m" -le 840 ] || { echo "at most 840 minutes (the GPU queue's 16 h, with setup)"; exit 2; }
h=$(( (m + 59) / 60 + 2 ))
prev=
for job in "f12|1:$m 2:$m" "f34|3:$m 4:$m" "full|-1:$m:0 -1:$m:1"; do
  jn="${job%%|*}" pair="${job#*|}"                 # PBS job names: letters, digits, '-' (no ':')
  out="$(bash cluster/submit.sh --name "e1fp-$jn" --gpus 2 --cpus 32 --mem 160 --hours "$h" --no-stage \
         ${prev:+--after "$prev"} -- bash cluster/engine1_fp.sh $pair)"
  echo "$out"
  prev="$(echo "$out" | awk '{print $2}' | tr -d ,)"
done
echo "results: $CASMI_RESULTS/engine1-fp/summary.txt (grows after each job)"
