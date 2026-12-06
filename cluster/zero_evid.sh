#!/usr/bin/env bash
# What the evidence weighed in before the lists are cut is worth on the bench (casmi26/zero/evid.py): the candidate's
# mass error against the instrument's, and how documented a candidate is in PubChem (the table of cluster/zero_docs.sh,
# when it is there). A measurement on the files of Phase 1: no list for Kaggle changes, no file of Phase 1 is written
# (the bench's cache of metric keys grows, as it does with Phase 1).
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet and rank.json in $CASMI_RESULTS/zero/rank), the split, the
#          bench's folder (reach.csv, keycache.parquet)
#   gives  $CASMI_RESULTS/zero/evid: evid.json; the log ends with the lines to read (ZEVID)
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=s34 bash cluster/zero_evid.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment is already built.
# ZENC_RUN=name reads zero/rank-name and zero/bench-name and writes zero/evid-name. ZEVID_DOCS=FILE names the
# documentation's table; left out, the one cluster/zero_docs.sh wrote ($CASMI_RESULTS/zero/docs, or this node's
# /scratch_local/$USER/zero-docs); when there is none the mass alone is measured, and the log says so.
# ZEVID_NP=1,2,3 measures the NP-likeness at these weights instead of the module's (casmi26.zero.evid.NP_WEIGHTS), and
# ZEVID_LIB=0.9 the promotion from the library from these similarities only (no spaces in either).
# The lines to read: grep -hE "^ZEVID|FAILED" $(ls -t $CASMI_RESULTS/logs/zevid.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node=""
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  if [ -n "$line" ]; then
    node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"
  else
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    case "$line" in ""|*"databases in /work/"*) ;; *) node="$(sed -E 's/.*zero_db on ([^ :]+): databases in.*/\1/' <<<"$line")" ;; esac
  fi
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measurement is queued there"; }
  for v in ZENC_RUN ZEVID_DOCS ZEVID_NP ZEVID_LIB; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zevid --cpus 28 --mem 48 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_evid.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/evid${run:+-$run}"
P="${CASMI_CPUS:-16}"
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZEVID FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
echo "[$(date -Is)] zero_evid on $(hostname): $P cores, Phase 1 in $R, the documentation's table ${docs:-NOT FOUND (the mass alone)}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZEVID FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZEVID FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZEVID FAILED: no bench in $B (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
zero_env || { echo "ZEVID FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.evid --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${docs:+--docs "$docs"} \
  ${ZEVID_NP:+--np "$ZEVID_NP"} ${ZEVID_LIB:+--lib-from "$ZEVID_LIB"} || { echo "ZEVID FAILED: the measurement"; exit 1; }
echo "ZEVID results: $O"
echo "[$(date -Is)] zero_evid done"
