#!/usr/bin/env bash
# Queue the whole FPNet-2 study (cluster/fpnet2_job.sh): five 2-GPU jobs of ~5 h, each starting when
# the previous one has ended, so the gpu queue's one-job limit is respected without anyone waiting.
#   bash cluster/fpnet2_all.sh          (from the login node: it only calls qsub)
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
prev=
for pair in "base dec" "aug meta" "wt rare" "aux sel.0" "sel.1 sel.2"; do
  out="$(bash cluster/submit.sh --name "fpn2-${pair// /-}" --gpus 2 --cpus 32 --mem 160 --hours 6 --no-stage \
         ${prev:+--after "$prev"} -- bash cluster/fpnet2_job.sh $pair)"
  echo "$out"
  prev="$(echo "$out" | awk '{print $2}' | tr -d ,)"
done
echo "results: $CASMI_RESULTS/fpn2/summary.txt after each job (the table grows), logs in $CASMI_RESULTS/logs"
