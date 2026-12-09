#!/usr/bin/env bash
# The public column measured on the files of Phase 1 (src/casmi26/zero/pubcol.py): what the spectra a public simulator
# predicts for the known structures (cluster/zero_pub.sh) add to the main list, when they come after the K ranker with
# three numbers fitted on silver's sets, the molecules that simulator has not seen. A measurement: no list for Kaggle
# changes and no file of Phase 1 is written (the bench's cache of metric keys grows, as it does with Phase 1).
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet and rank.json in $CASMI_RESULTS/zero/rank), the store of
#          predicted spectra ($CASMI_RESULTS/zero/pub: pub.json and its arrays), the split, the bench's folder, the
#          training spectra as Phase 1 reads them (its cache on the node's scratch: built again here when it is missing)
#   gives  $CASMI_RESULTS/zero/pubcol: pub_col.json (the three numbers and what was measured) and pub_rows.parquet; the
#          log ends with the lines to read (ZPUBCOL). The line of silver is the one that counts.
# Silver's sets are easy ones (the K ranker has the answer first almost always), so the same three numbers are fitted on
# gold's, on bronze's and on every role's sets too, each fit measured on every role (ZPUBCOL fitted on ...): what the
# column gives where the ranker is weak and the simulator may remember, and what those numbers cost on silver. A pack
# takes silver's numbers, or another role's with ZPUBCOL_FIT in front of cluster/zero_pack.sh.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_pubcol.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment and the spectra are.
# ZENC_RUN=name reads zero/rank-name and zero/bench-name and writes zero/pubcol-name (the store is one for every run);
# ZPUBCOL_STORE=folder reads another store; ZPUBCOL_OUT=folder writes elsewhere. ICEBERG's store
# ($CASMI_RESULTS/zero/iceberg, cluster/zero_pub.sh with ZPUB_MODEL=iceberg; ZPUBCOL_STORE=iceberg says it) writes zero/pubcol-name-ice by itself:
#   ZPUBCOL_STORE=iceberg ZENC_RUN=e6s3x bash cluster/zero_pubcol.sh --submit [--after JOBID]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node=""
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the column is queued there"; }
  for v in ZENC_RUN ZPUBCOL_STORE ZPUBCOL_OUT ZRANK_CACHE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zpubcol --cpus 28 --mem 48 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_pubcol.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
S="${ZPUBCOL_STORE:-$CASMI_RESULTS/zero/pub}"; [ "$S" = iceberg ] && S="$CASMI_RESULTS/zero/iceberg"
ice=""; [ "$(basename "$S")" = iceberg ] && ice="-ice"
O="${ZPUBCOL_OUT:-$CASMI_RESULTS/zero/pubcol${run:+-$run}$ice}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
echo "[$(date -Is)] zero_pubcol on $(hostname): $P cores, Phase 1 in $R, store $S, spectra $C, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZPUBCOL FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZPUBCOL FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZPUBCOL FAILED: no bench in $B (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
[ -s "$S/pub.json" ] && [ -s "$S/pub_mz.npy" ] \
  || { echo "ZPUBCOL FAILED: no store of predicted spectra in $S: bash cluster/zero_pub.sh --submit makes it (grep -h '^ZPUB' $CASMI_RESULTS/logs/zpub.*.log)"; exit 2; }
zero_env || { echo "ZPUBCOL FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O" "$C"
if [ ! -s "$C/meta.json" ]; then                # Phase 1 ran on another node: the same cache, built here (a few minutes)
  [ -s "$comp/train.parquet" ] || { echo "ZPUBCOL FAILED: no training spectra in $C and no train.parquet in $comp to build them from"; exit 2; }
  echo "no training spectra in $C: building them as Phase 1 does"
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZPUBCOL FAILED: the spectra cache"; exit 1; }
fi
"$ZPY" -m casmi26.zero.pubcol --rank "$R" --cache "$C" --store "$S" --folds "$F" --lanes "$B" --out "$O" --procs "$P" \
  || { echo "ZPUBCOL FAILED: the column (above)"; exit 1; }
ls -lh "$O"
echo "ZPUBCOL results: $O"
echo "[$(date -Is)] zero_pubcol done"
