#!/usr/bin/env bash
# After stage 1 (cluster/mspred_stage1.sh): the smoke run again (it continues where it failed), then, only if it
# passes, the first real fine-tune: ICEBERG's intensity model, fold-safe (MODE i, SPLIT f0), on the full data.
#   bash cluster/submit.sh --name msrun1 --after JOB --gpus 1 --cpus 32 --mem 120 --hours 16 --no-stage -- bash cluster/mspred_run1.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DATA=enveda_trial MODE=gi SPLIT=f0 EPOCHS=1 bash "$here/mspred_iceberg.sh" || { echo "[$(date -Is)] SMOKE FAILED: no real run"; exit 1; }
echo "[$(date -Is)] SMOKE OK"
DATA=enveda MODE=i SPLIT=f0 EPOCHS="${EPOCHS:-20}" bash "$here/mspred_iceberg.sh"
