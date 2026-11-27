#!/usr/bin/env bash
# Build split K3 (src/casmi26/k3.py) in $CASMI_RESULTS/splits-k3 from splitK and the COCONUT CSV: gold + silver +
# bronze queries, their margin, ranker folds. Prints the manifest (how many structures no base model will train on).
#   bash cluster/submit.sh --name k3 --cpus 28 --mem 64 --hours 2 --no-stage -- bash cluster/k3_build.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
X="${X:-/work/$USER/casmi-data/external}"
co=""; for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv; do [ -e "$f" ] && { co="$f"; break; }; done
[ -n "$co" ] || { echo "no COCONUT csv in $X" >&2; exit 2; }
S="$CASMI_RESULTS/splits"; [ -f "$S/splitk_assignment.parquet" ] || { echo "missing $S/splitk_assignment.parquet" >&2; exit 2; }
cd "$CASMI_REPO"
uv run python -m casmi26.k3 --data "$CASMI_MASTER/competition" --splitk "$S" --assignment "$S/splitk_assignment.parquet" \
  --coconut "$co" --out "$CASMI_RESULTS/splits-k3" --bronze "${BRONZE:-3000}" --margin "${MARGIN:-0.8}" --procs "${CASMI_CPUS:-28}"
cat "$CASMI_RESULTS/splits-k3/splitk_manifest.json"
