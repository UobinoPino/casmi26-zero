#!/usr/bin/env bash
# Run 2: (1) the fold-safe intensity fine-tune's best checkpoint so far on the held-out fold-0 spectra vs the shipped
# model (cluster/mspred_ice_eval.sh; weights to /work for the offline V16 check); (2) the same fine-tune on every
# structure (SPLIT all, the Kaggle model), 12 epochs, reusing the fragment trees already predicted. Step 2 runs only
# when step 1's checkpoint beats the shipped model (STEP2=force runs it anyway).
#   bash cluster/submit.sh --name msrun2 --host gpu01 --gpus 1 --cpus 32 --mem 120 --hours 16 --no-stage -- bash cluster/mspred_run2.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out=$(DATA=enveda RUN=ice-i-f0 bash "$here/mspred_ice_eval.sh" 2>&1 | tee /dev/stderr) || { echo "evaluation FAILED"; exit 1; }
read -r ship mine < <(echo "$out" | grep -o "test_loss : [0-9.]*" | awk '{print $3}' | tail -n 2 | paste -sd' ')
echo "[$(date -Is)] test loss: shipped $ship, fine-tuned (best so far) $mine"
if [ "${STEP2:-}" != force ] && ! awk -v a="$mine" -v b="$ship" 'BEGIN{exit !(a < b - 0.005)}'; then
  echo "[$(date -Is)] the fine-tune does not beat the shipped model by 0.005: no all-data run"; exit 0
fi
echo "[$(date -Is)] all-data intensity fine-tune"
DATA=enveda MODE=i SPLIT=all EPOCHS="${EPOCHS:-12}" bash "$here/mspred_iceberg.sh"
