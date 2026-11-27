#!/usr/bin/env bash
# The new base on the cluster: its data on this GPU node (cluster/dg16_env.sh), Kaggle's own smoke
# output of our copy (robertomanea/casmi26-base-dg16 v1) as the reference, the notebook's smoke run
# (the visible test cut to 12 molecules) and every list compared with Kaggle's (the gate, as for E006:
# our harness may only score the base once it reproduces it).
# GPUs are shared with other users: the job asks for two and runs on the one with more free memory
# (cluster/gpu_pick.sh). The reference may also come from the laptop (Kaggle often answers 429 here):
# scp it into $CASMI_RESULTS/runs/kaggle-dg16-v1/.
#   bash cluster/submit.sh --name dg16smk --gpus 2 --cpus 16 --mem 96 --hours 8 --no-stage -- bash cluster/dg16_smoke.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/gpu_pick.sh"
cd "$CASMI_REPO"
dg16_master
ref="$CASMI_RESULTS/runs/kaggle-dg16-v1"; mkdir -p "$ref"
for try in 1 2 3; do        # Kaggle answers 429 (too many requests) now and then: wait and retry
  [ -s "$ref/submission.csv" ] && [ -s "$ref/pc_lists.json" ] && break
  uv run --group dev kaggle kernels output robertomanea/casmi26-base-dg16/1 -p "$ref" -q \
    --file-pattern '^(submission|submission_reference|baseline_submission)\.csv$|^(e004_candidate_inputs|eng_lists|pc_lists)\.json$' \
    || { echo "reference download failed (try $try): waiting 2 minutes"; sleep 120; }
done
ls -la "$ref"
bash cluster/kaggle_nb.sh          # no run: builds the notebook's environment (its torch picks the GPU)
pick_gpu 12
bash cluster/kaggle_nb.sh smoke
if [ -s "$ref/submission.csv" ]; then
  uv run python -m casmi26.kagglenb compare "$ref" "$CASMI_RESULTS/runs/dg16-smoke"
else
  echo "no Kaggle reference submission.csv yet: compare later with"
  echo "  uv run python -m casmi26.kagglenb compare $ref $CASMI_RESULTS/runs/dg16-smoke"
fi
