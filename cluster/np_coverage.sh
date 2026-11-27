#!/usr/bin/env bash
# Coverage of free natural-product databases against our candidate pool, the training set and the
# enveda-np-examples proxy (cluster/np_coverage.py). Reads every database file found in $X, downloaded beforehand on
# the login node (lotus*metadata*.csv.gz, npatlas*.tsv, coconut*.csv); writes $CASMI_RESULTS/np_coverage/.
#   bash cluster/submit.sh --name npcov --cpus 16 --mem 64 --hours 3 --no-stage -- bash cluster/np_coverage.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
X="${X:-/work/$USER/casmi-data/external}"
dbs=()
for f in "$X"/lotus*metadata*.csv.gz; do [ -e "$f" ] && dbs+=("lotus=$f"); done
for f in "$X"/npatlas*.tsv;            do [ -e "$f" ] && dbs+=("npatlas=$f"); done
for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv; do [ -e "$f" ] && dbs+=("coconut=$f") && break; done
[ ${#dbs[@]} -gt 0 ] || { echo "no database files in $X" >&2; exit 2; }
mapfile -t pools < <(find "$CASMI_MASTER/datasets" -name pool_meta.parquet)
echo "pools: ${pools[*]}"; echo "databases: ${dbs[*]}"
cd "$CASMI_REPO"
uv run python "$here/np_coverage.py" --train "$CASMI_MASTER/competition/train.parquet" --pool "${pools[@]}" \
  --db "${dbs[@]}" --out "$CASMI_RESULTS/np_coverage" --workers "${CASMI_CPUS:-16}"
