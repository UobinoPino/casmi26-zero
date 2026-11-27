#!/usr/bin/env bash
# Where the MS2Mol-style test score comes from (cluster/ms2mol_analyze.py): hits by similarity of each held-out molecule
# to its closest training structure, rings or not, size. On gpu01, where the export lives; minutes, CPU only.
#   bash cluster/submit.sh --name msan --host gpu01 --gpus 1 --cpus 4 --mem 16 --hours 1 --no-stage --wait -- env RUN=m1 bash cluster/ms2mol_analyze.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
run="${RUN:-m1}" D="$DIFFMS_DATA/${DATA:-enveda-ft}" E="/scratch_local/$USER/ms2mol-runs/${RUN:-m1}/eval-b${BEAM:-25}"
"$DIFFMS_PY" "$here/ms2mol_analyze.py" --data "$D" --eval "$E" --out "$E/analysis.json"
mkdir -p "$CASMI_RESULTS/ms2mol/$run/eval-b${BEAM:-25}" && cp -f "$E"/analysis.* "$CASMI_RESULTS/ms2mol/$run/eval-b${BEAM:-25}/"
