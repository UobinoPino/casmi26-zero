#!/usr/bin/env bash
# Offline runs of the board's re-scorer weight variants, to test whether the offline harness sees what the board
# sees (calibration/board_ledger.csv: GLACIER off 0.406, ICEBERG off 0.452, V16 0.464): V16's honest cases on fold 0
# with CASMI_GL_LAM / CASMI_ICE_LAM set, runs dg16chk-full1ABDpc-<name>-..., the variants side by side (one GPU each).
# Then: bash cluster/ext_report.sh -<name>   (paired with the shipped V16 runs of the same molecules)
#   VARIANT = NAME:VAR=VALUE, e.g. gl0:CASMI_GL_LAM=0 ice0:CASMI_ICE_LAM=0 gl2:CASMI_GL_LAM=2
#   bash cluster/submit.sh --name lamcases --host gpu01 --gpus 2 --cpus 48 --mem 200 --hours 16 --no-stage -- bash cluster/lam_cases.sh gl0:CASMI_GL_LAM=0 ice0:CASMI_ICE_LAM=0
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
vs=("$@"); [ ${#vs[@]} -gt 0 ] || vs=(gl0:CASMI_GL_LAM=0 ice0:CASMI_ICE_LAM=0)
i=0
for v in "${vs[@]}"; do
  name="${v%%:*}" kv="${v#*:}"
  gpu=$(( i % 2 )); i=$((i + 1))
  echo "[$(date -Is)] variant $name ($kv) on GPU $gpu"
  ( export "$kv" E1CHK_SUFFIX="-$name" FOLDS="${FOLDS:-0}" E1CHK_GPU_NEED=0 E1CHK_GPUS="$gpu"
    bash "$here/dg16_cases.sh" c2e c2 c2pe c2p > "$CASMI_RESULTS/logs/lamcases-$name.log" 2>&1
    echo "[$(date -Is)] variant $name done (log $CASMI_RESULTS/logs/lamcases-$name.log)" ) &
  sleep 300      # the second lane starts after the first has checked the data and the notebook environment
  [ $(( i % 2 )) -eq 0 ] && wait
done
wait
