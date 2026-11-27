#!/usr/bin/env bash
# Which COCONUT collections do Enveda's structures come from, and what do the real absent ones sit next to?
# (cluster/c3_sources.py). Needs the complete COCONUT CSV (the one that lists collections) in $X.
#   bash cluster/submit.sh --name c3src --cpus 16 --mem 64 --hours 3 --no-stage -- bash cluster/c3_sources.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
X="${X:-/work/$USER/casmi-data/external}"
co=""; for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv; do [ -e "$f" ] && { co="$f"; break; }; done
[ -n "$co" ] || { echo "no COCONUT csv in $X" >&2; exit 2; }
echo "COCONUT file: $co"
cd "$CASMI_REPO"
PYTHONPATH="$here" uv run python "$here/c3_sources.py" --train "$CASMI_MASTER/competition/train.parquet" --coconut "$co" \
  --dark "$CASMI_REPO/src/casmi26/c3r_keys.txt" --out "$CASMI_RESULTS/c3_sources" --workers "${CASMI_CPUS:-16}"
