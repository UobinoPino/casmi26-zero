#!/usr/bin/env bash
# TT (cluster/tt.py): our own two-tower spectrum model on split K3, one training per GPU, in parallel.
# Each argument is NAME:VARIANT:SEED[:HOURS] (variants: a = 384 wide, 6 layers; b = 512 wide, 8 layers).
# The spectrum cache is built once on this node (about 20-30 minutes for 2.5 M spectra), then reused.
#   bash cluster/submit.sh --name tt --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/tt.sh tta:a:0:14 ttb:b:1:14
# Models: /scratch_local/$USER/tt-runs/NAME/{best,last}.pt, copied to $CASMI_RESULTS/tt/NAME/ with metrics.jsonl.
# A run that already has last.pt is not restarted (delete its folder to train it again).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
SPL="${CASMI_SPLITS:-$CASMI_RESULTS/splits-k3}"
C="/scratch_local/$USER/tt-cache"; RUNS="/scratch_local/$USER/tt-runs"; mkdir -p "$RUNS" "$CASMI_RESULTS/tt"
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh >/dev/null              # no runs: builds the notebook's environment (torch 2.10) if it is missing
kenv="$CASMI_NODE/kenv"
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
py() { "$kenv/bin/python" "$here/tt.py" "$@"; }
if [ ! -f "$C/prepare.json" ]; then
  echo "[$(date -Is)] building the spectrum cache in $C"
  py prepare --train "$CASMI_MASTER/competition/train.parquet" --splits "$SPL" --cache "$C" --procs "${CASMI_CPUS:-16}" || exit 1
fi
cat "$C/prepare.json"; echo
i=0; pids=()
for spec in "$@"; do
  IFS=: read -r name variant seed hours <<< "$spec"
  R="$RUNS/$name"; mkdir -p "$R"
  echo "[$(date -Is)] $name: variant $variant, seed ${seed:-0}, ${hours:-14} h on GPU $i (log $CASMI_RESULTS/tt/$name.log)"
  ( CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 py train --cache "$C" --out "$R" --variant "$variant" --seed "${seed:-0}" \
      --hours "${hours:-14}" --batch "${TT_BATCH:-512}" > "$CASMI_RESULTS/tt/$name.log" 2>&1
    mkdir -p "$CASMI_RESULTS/tt/$name"; cp -f "$R"/best.pt "$R"/last.pt "$R"/metrics.jsonl "$CASMI_RESULTS/tt/$name/" 2>/dev/null ) &
  pids+=($!); i=$((i + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for spec in "$@"; do name="${spec%%:*}"; echo "== $name"; grep -E "^(data:|done)" "$CASMI_RESULTS/tt/$name.log"; grep "^VAL" "$CASMI_RESULTS/tt/$name.log" | tail -n 2 | cut -c1-700; done
exit $rc
