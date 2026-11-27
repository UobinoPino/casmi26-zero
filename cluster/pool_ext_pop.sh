#!/usr/bin/env bash
# Redo only the popularity of the pool extension's new rows (casmi26.pool_ext popularity): V16's popularity prior
# joins its pool rows to PubChem by scorer key (pc_ik14), not by SMILES. Updates $CASMI_RESULTS/pool_ext/new in place
# (new_meta.parquet's lsid / lpmid, report.json's passed). Exit 3: the shipped values are not reproduced.
#   bash cluster/submit.sh --name poolpop --gpus 1 --cpus 4 --mem 64 --hours 1 --no-stage -- bash cluster/pool_ext_pop.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null
rc=0
uv run python -m casmi26.pool_ext popularity --master "$CASMI_MASTER" --new "$CASMI_RESULTS/pool_ext/new" || rc=$?
python3 -c "import json;r=json.load(open('$CASMI_RESULTS/pool_ext/new/report.json'));print(json.dumps({k:r[k] for k in ('popularity_by_key','passed','new_rows')},indent=1))"
exit "$rc"
