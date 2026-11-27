#!/usr/bin/env bash
# The ms-pred program's first GPU job, on the GPU node whose scratch then holds the data for every training job:
# (1) a trial dataset (1,500 structures) and a one-epoch smoke run of the whole ICEBERG fine-tune (generator +
# intensity model), which must work before anything long is trained; (2) the full dataset (cluster/mspred_data.sh
# with every core). The smoke run never stops the data build.
#   bash cluster/submit.sh --name msstage1 --gpus 1 --cpus 96 --mem 200 --hours 16 --no-stage -- bash cluster/mspred_stage1.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
echo "[$(date -Is)] trial data"
NAME=enveda_trial LIMIT=1500 bash "$here/mspred_data.sh" || echo "[$(date -Is)] trial data FAILED"
echo "[$(date -Is)] smoke run: ICEBERG generator + intensity fine-tune, 1 epoch, on the trial data"
DATA=enveda_trial MODE=gi SPLIT=f0 EPOCHS=1 WORKERS=16 bash "$here/mspred_iceberg.sh" && echo "[$(date -Is)] SMOKE OK" \
  || echo "[$(date -Is)] SMOKE FAILED (see above)"
echo "[$(date -Is)] full data"
NAME=enveda bash "$here/mspred_data.sh"
