#!/usr/bin/env bash
# The gate that reads the sets, measured on the files of Phase 1 (casmi26/zero/gate.py): how likely each set of
# candidates of a query is to hold the answer, read from what the set looks like, against the constants the lists use
# today. A measurement: no list for Kaggle changes, no file of Phase 1 is written (the bench's cache of metric keys
# grows, as it does with Phase 1).
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet and rank.json in $CASMI_RESULTS/zero/rank), the split, the
#          bench's folder (reach.csv, keycache.parquet)
#   gives  $CASMI_RESULTS/zero/gate: gate.json and the chains fit on every fold (gate_LIST_BY_SET.txt), which no kernel
#          reads yet; the log ends with the lines to read (ZGATE)
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_gate.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment is already built.
# ZENC_RUN=name reads zero/rank-name and zero/bench-name and writes zero/gate-name;
# ZGATE_ARGS="--strengths 1,0.75,0.5,0.25" goes to casmi26.zero.gate.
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
  else   # the bench has not started yet: it will run where zero_db.sh left the PubChem table (see zero_bench.sh)
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    case "$line" in ""|*"databases in /work/"*) ;; *) node="$(sed -E 's/.*zero_db on ([^ :]+): databases in.*/\1/' <<<"$line")" ;; esac
  fi
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the gate is queued there"; }
  for v in ZENC_RUN ZGATE_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zgate --cpus 28 --mem 48 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_gate.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
G="$CASMI_RESULTS/zero/gate${run:+-$run}"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] zero_gate on $(hostname): $P cores, Phase 1 in $R, results $G"
[ -s "$F/molecules.parquet" ] || { echo "ZGATE FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZGATE FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZGATE FAILED: no bench in $B (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
zero_env || { echo "ZGATE FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$G"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.gate --rank "$R" --folds "$F" --lanes "$B" --out "$G" --procs "$P" ${ZGATE_ARGS:-} || { echo "ZGATE FAILED: the gate"; exit 1; }
ls -lh "$G"
echo "ZGATE results: $G"
echo "[$(date -Is)] zero_gate done"
