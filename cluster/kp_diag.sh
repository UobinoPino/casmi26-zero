#!/usr/bin/env bash
# Why kp-v4's PubChem world lost its answers (cluster/kp_diag.py). A few minutes, CPU only, on gpu01 (its scratch):
#   bash cluster/submit.sh --name kpdiag --host gpu01 --cpus 4 --mem 32 --hours 1 --no-stage -- bash cluster/kp_diag.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"
pop="$(find /scratch_local/"$USER"/casmi-data-b0487/datasets -name pc_lsynonyms.npy -path '*popularity*' 2>/dev/null | head -1)"
pop="$(dirname "$pop")"
ls -la "$pop/casmi26-pubchem-tier" "$ds/casmi26-pubchem-tier"
"$kenv/bin/python" "$here/kp_diag.py" --v3 "$R0/kp-v3" --v4 "$K" --queries "$R0/kp/queries.parquet" \
  --tier-a "$ds/casmi26-pubchem-tier" --tier-b "$pop/casmi26-pubchem-tier" --pop "$pop"
