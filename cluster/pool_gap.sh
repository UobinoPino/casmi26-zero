#!/usr/bin/env bash
# Step 1 of extending Engine 1's pool: the structures only V16's Engine 2 holds (casmi26.pool_gap), from
# V16's data on a GPU node's scratch (where it is mirrored: cluster/dg16_env.sh; a node without it
# downloads it first). Output: $CASMI_RESULTS/pool_gap/e2_only.parquet and the counts in the job log.
#   bash cluster/submit.sh --name poolgap --gpus 1 --cpus 8 --mem 64 --hours 2 --no-stage --wait -- bash cluster/pool_gap.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
f() { find "$B" -name "$1" | head -1; }
uv run python -m casmi26.pool_gap --pool-meta "$(f pool_meta.parquet)" \
  --e2 coco="$(f coco_meta.pkl)" --e2 bio="$(f bio_meta.pkl)" --e2 pubchemlite="$(f pubchemlite_meta.pkl)" \
  --eval "$CASMI_RESULTS/splits/splitk_eval.csv" --out "$CASMI_RESULTS/pool_gap"
