#!/usr/bin/env bash
# KP trial: every step of cluster/kp1.sh and cluster/kp2.sh on 80 molecules, with the scorer kit trained for one
# short epoch (about 50 min the first time, 10 min once the trial scorer exists) and the old ttb model standing in
# for a two-tower model added as features. Its numbers mean nothing; it shows that each step runs on this node's
# real files before the long jobs. Everything goes to $CASMI_RESULTS/kp-trial and /scratch_local/$USER/kp-trial;
# candidates, features and rankers of an earlier trial are removed first, its scorer model is kept.
#   bash cluster/submit.sh --name kptrial --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 3 --no-stage -- bash cluster/kp_trial.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R="${CASMI_RESULTS:-/work/$USER/casmi-results}/kp-trial"
rm -rf "$R"/cands.parquet "$R"/cands.parquet.parts "$R"/lib.parquet "$R"/scorer_*.parquet* "$R"/tt_*.parquet "$R"/rank1 "$R"/rank2 "$R"/rank*.log
export KP_TAG=-trial KP_LIMIT="${KP_LIMIT:-80}" KP_TRIALS=2 KP_TT_TRAIN="" KP_TT_FEATS=ttb \
       KP_SCORER_ARGS="--epochs 1 --holdout-hours 0.1 --refit-hours 0.1"
bash "$here/kp1.sh"; echo "== kp1 exit code $?"
bash "$here/kp2.sh"; echo "== kp2 exit code $?"
echo "== TRIAL SUMMARY"
for f in cands.parquet lib.parquet scorer-k3/final_model.pt scorer_k3.parquet tt_ttb.parquet rank1/kp_ranker.json rank2/kp_ranker.json; do
  [ -f "$R/$f" ] && echo "ok       $f" || echo "MISSING  $f"
done
grep -hE "Traceback|Error" "$R"/*.log 2>/dev/null | sort | uniq -c | head -20
exit 0
