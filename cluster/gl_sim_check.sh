#!/usr/bin/env bash
# Is the simulated library good? (cluster/gl_sim_check.py) Measured [M+H]+ spectra of the structures the library
# holds on purpose (enveda-np-examples, 3000 of enveda-180) against the simulated ones: own structure against isobaric
# decoys, and a library search by precursor mass with MRR@25. CPU only; it must run on the node that holds the library.
#   bash cluster/submit.sh --name glcheck --host gpu01 --cpus 24 --mem 64 --hours 2 --no-stage -- bash cluster/gl_sim_check.sh
#   SIM_TAG=v1 the library's folder | CHECK_PPM=10 mass window | CHECK_SPEC=12 measured spectra per molecule
# Result: the log (GLCHECK lines and a table) and $CASMI_RESULTS/glsim/<tag>/check.json
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
O="$CASMI_RESULTS/glsim/${SIM_TAG:-v1}"; L="/scratch_local/$USER/glsim/${SIM_TAG:-v1}"
S="$O/structs.tsv"
[ -s "$S" ] || { echo "no list of structures at $S"; exit 2; }
ls "$L"/chunk_*.npz > /dev/null 2>&1 || { echo "no library at $L on $(hostname): queue this job with --host gpu01"; exit 2; }
X="/work/$USER/casmi-data/external"
co=""; for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv; do [ -e "$f" ] && { co="$f"; break; }; done
P="${CASMI_CPUS:-16}"
uv run python "$here/gl_sim_check.py" --lib "$L" --structs "$S" --train "/work/$USER/casmi-data/competition/train.parquet" \
  ${co:+--coconut "$co"} --out "$O/check.json" --ppm "${CHECK_PPM:-10}" --max-spec "${CHECK_SPEC:-12}" \
  --procs "$((P > 4 ? P - 2 : 2))"
