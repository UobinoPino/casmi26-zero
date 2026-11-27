#!/usr/bin/env bash
# Step 2 of extending Engine 1's pool: every table Engine 1 reads by pool row, for the structures only
# V16's Engine 2 holds ($CASMI_RESULTS/pool_gap/e2_only.parquet, cluster/pool_gap.sh), built with the
# engine's own functions (casmi26.pool_ext compute, in the notebook environment: same RDKit as the runs),
# after a self-test that those functions reproduce the shipped tables on base rows. The new rows' tables go
# to $CASMI_RESULTS/pool_ext/new (about 1 GB); the merged pool is built per node by cluster/pool_ext_cases.sh.
# A GPU job only because V16's data sits on the GPU nodes' scratch (no GPU is used).
#   bash cluster/submit.sh --name poolext --gpus 1 --cpus 48 --mem 128 --hours 3 --no-stage -- bash cluster/pool_ext.sh
# Exit 3: the self-test failed (report.json says which table); nothing downstream may use the output.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master
bash cluster/kaggle_nb.sh                       # no runs: builds the notebook's environment once
out="$CASMI_RESULTS/pool_ext/new"
mkdir -p "$out"
export NUMBA_CACHE_DIR="$CASMI_NODE/tmp/numba-pool-ext" TMPDIR="$CASMI_NODE/tmp"
mkdir -p "$NUMBA_CACHE_DIR"
rc=0
PYTHONPATH="$CASMI_REPO/src" "$CASMI_NODE/kenv/bin/python" -m casmi26.pool_ext compute --master "$CASMI_MASTER" \
  --gap "$CASMI_RESULTS/pool_gap/e2_only.parquet" --eval "$CASMI_RESULTS/splits/splitk_eval.csv" \
  --out "$out" --workers "${POOL_EXT_WORKERS:-46}" ${POOL_EXT_LIMIT:+--limit "$POOL_EXT_LIMIT"} || rc=$?
echo "== report"; cat "$out/report.json"
du -sh "$out"; du -sh /work/"$USER" 2>/dev/null || true
exit "$rc"
