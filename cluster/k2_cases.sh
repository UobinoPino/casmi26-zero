#!/usr/bin/env bash
# K2, step 1: the 0.487 base on the honest offline cases (the four class-2 cases of cluster/honest_cases.sh, per
# splitK fold, every FPNet-type model of the pinned 0.465 pipeline replaced by that fold's model, as in
# cluster/dg16_cases.sh). One run leaves the whole ladder: submission_baseline0465 (stage 1), variants/ (neural
# scorer + consensus), _physical0472_control (fragment check), _before_mass_lead, _before_rr8, _pre_apex_extlib,
# submission (final); casmi26.kagglenb scores each list, so the stage-by-stage change is read from one run.
# NOT honest yet in these runs: the two neural scorers and the external library saw the evaluation molecules
# (their gains are an upper bound until the scorers are retrained without them and the library entries removed).
#   c2e  in both engines' pools     c2  Engine 1's pool only      c2pe  Engine 2's only      c2p  neither
# First run (one fold, one case: does it run here, and how long does it take?):
#   bash cluster/submit.sh --name k2smoke --host gpu01 --gpus 1 --cpus 16 --mem 120 --hours 16 --no-stage -- env FOLDS=0 bash cluster/k2_cases.sh c2e
# Runs: $CASMI_RESULTS/runs/b0487chk-full1ABDpc-gold-silver-<case>-f<k>
set -uo pipefail
cd "$(dirname "$0")/.."
export E1CHK_BASE=b0487 CASMI_PC_K="${CASMI_PC_K:-25}" E1CHK_GPUS="${E1CHK_GPUS:-0}"
cases=("$@"); [ ${#cases[@]} -gt 0 ] || cases=(c2e c2 c2pe c2p)
source cluster/b0487_env.sh; source cluster/env.sh
R="$CASMI_RESULTS/runs"
for c in "${cases[@]}"; do
  todo=(); for k in ${FOLDS:-0 1 2 3 4}; do
    [ -f "$R/b0487chk-full1ABDpc${E1CHK_SUFFIX:-}-gold-silver-$c-f$k/scores.csv" ] || todo+=("$k")
  done
  if [ ${#todo[@]} -eq 0 ]; then echo "[$(date -Is)] case $c: all folds done"; continue; fi
  folds="$(IFS=,; echo "${todo[*]}")"
  echo "[$(date -Is)] case $c: folds $folds"
  bash cluster/engine1_check.sh gold+silver "$c" 360 full1,A,B,D,pc "$folds" \
    || echo "[$(date -Is)] case $c: some folds failed (see the logs)"
done
echo "== the ladder, per case (MRR@25 by list and role)"
for c in "${cases[@]}"; do
  for f in "$R"/b0487chk-full1ABDpc${E1CHK_SUFFIX:-}-gold-silver-"$c"-f*/score_summary.txt; do
    [ -f "$f" ] && { echo "-- $f"; cat "$f"; }
  done
done
