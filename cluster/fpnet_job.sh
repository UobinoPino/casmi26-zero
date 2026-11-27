#!/usr/bin/env bash
# Retrain the PubChem channel's two fingerprint models (Ahmed's FPNet, casmi26-v3-models fpnet_0/1)
# without any splitK evaluation molecule, one per GPU in parallel, then rerun E006 with them on
# silver:c2p (class 2) and gold:c1 (class 1). The models are for offline evaluation only: a
# submission keeps models trained on everything.
#   bash cluster/submit.sh --name fpnet --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/fpnet_job.sh 480
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
minutes="${1:-480}"
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh                      # no runs: only builds the notebook's environment
kenv="$CASMI_NODE/kenv"
if ! "$kenv/bin/python" -c "import rdkit" 2>/dev/null; then
  "$kenv/bin/pip" install -q --no-index --no-deps "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
fi
ds="$CASMI_MASTER/datasets/ahmedberatozer"
out="$CASMI_RESULTS/models/fpnet-v3-noeval"; mkdir -p "$out"
fw="$CASMI_NODE/fpwork"; mkdir -p "$fw"
args=(--code "$ds/casmi26-v3-models/code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
      --exclude "$CASMI_RESULTS/splits/splitk_eval.csv" --assignment "$CASMI_RESULTS/splits/splitk_assignment.parquet"
      --work "$fw")
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet_retrain "$@"; }
echo "[$(date -Is)] smoke: 2 minutes (builds the spectrum cache once, fails fast)"
CUDA_VISIBLE_DEVICES=0 py "${args[@]}" --ref "$ds/casmi26-v3-models/fpnet_0.pt" --seed 9 --minutes 2 \
  --check-every 0 --val-spectra 300 --out "$CASMI_NODE/fpnet_smoke.pt"
pids=()
for s in 0 1; do
  echo "[$(date -Is)] training fpnet_$s for $minutes min on GPU $s (log: $out/fpnet_$s.log)"
  CUDA_VISIBLE_DEVICES=$s py "${args[@]}" --ref "$ds/casmi26-v3-models/fpnet_$s.pt" --seed "$s" \
    --minutes "$minutes" --out "$out/fpnet_$s.pt" > "$out/fpnet_$s.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
tail -n 2 "$out"/fpnet_*.log
export CASMI_OVERRIDES="ahmedberatozer/casmi26-v3-models/fpnet_0.pt=$out/fpnet_0.pt ahmedberatozer/casmi26-v3-models/fpnet_1.pt=$out/fpnet_1.pt"
CASMI_KERNEL_NAME=e006fp bash cluster/kaggle_nb.sh silver:c2p gold:c1
