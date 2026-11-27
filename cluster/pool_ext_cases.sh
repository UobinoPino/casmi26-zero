#!/usr/bin/env bash
# Step 3 of extending Engine 1's pool: V16's honest offline cases (cluster/dg16_cases.sh) with Engine 1's
# pool and row-aligned tables replaced by the extended ones, runs named dg16chk-full1ABDpc-ext-..., next to
# the shipped-pool runs of the same molecules. The merged pool (base + the new rows of POOL_EXT_SOURCES,
# default all three) is built once per node on its scratch from $CASMI_RESULTS/pool_ext/new; refuses to run
# when that build's self-test did not pass. Cases default to c2e c2 (the classes the board calibration
# weighs: in both pools / Engine 1's only), then c2pe c2p.
#   bash cluster/submit.sh --name extcases --gpus 2 --cpus 48 --mem 200 --hours 16 --no-stage -- bash cluster/pool_ext_cases.sh [CASES]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
new="$CASMI_RESULTS/pool_ext/new"
grep -q '"passed": true' "$new/report.json" 2>/dev/null || { echo "pool_ext self-test did not pass (or never ran): $new/report.json" >&2; exit 3; }
dg16_master
src="${POOL_EXT_SOURCES:-coco,bio,pubchemlite}"
ext="$CASMI_NODE/pool_ext/${src//,/-}"
if [ ! -f "$ext/overrides.txt" ] || [ "$new/new_meta.parquet" -nt "$ext/overrides.txt" ]; then
  rm -rf "$ext"
  uv run python -m casmi26.pool_ext merge --master "$CASMI_MASTER" --new "$new" --sources "$src" --out "$ext" || exit 1
fi
cat "$ext/merge.json"
sfx="-ext"; [ "$src" = coco,bio,pubchemlite ] || sfx="-ext-${src//,/-}"
export E1CHK_OVR="$(tr '\n' ' ' < "$ext/overrides.txt")" E1CHK_SUFFIX="$sfx" CASMI_POOL_META_SHA="$(cat "$ext/pool_meta.sha256")"
cases=("$@"); [ ${#cases[@]} -gt 0 ] || cases=(c2e c2 c2pe c2p)
exec bash cluster/dg16_cases.sh "${cases[@]}"
