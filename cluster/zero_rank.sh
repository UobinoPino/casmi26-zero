#!/usr/bin/env bash
# Phase 1 of the new pipeline on the bench: the library's evidence (src/casmi26/zero/libev.py), what the candidates'
# own pieces explain of the spectra (frag.py), the evidence table (table.py), the rankers and their gate (rank.py), out
# of fold on the panel.
#   needs  the split (zero_prep.sh), the lanes of the bench (zero_bench.sh: lane_rows.parquet, reach.csv and bench.json
#          in $CASMI_RESULTS/zero/bench), the training file
#   gives  $CASMI_RESULTS/zero/rank: lib_rows.parquet, frag_rows.parquet, table.parquet, rank.json, lists_rank.parquet,
#          oof.parquet and the two models for Kaggle (rank_K.txt, rank_P.txt); the log ends with the lines to read
#          (ZLIB, ZFRAG, ZTABLE, ZRANK)
# The library reads the training spectra from a cache of its own on the node's scratch, built once per split (a few
# minutes, no database needed). It never touches the encoder's cache, which a training job may be reading.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_rank.sh --submit [--after JOBID]
# The job is queued on the node of the bench (its log names it; before it starts, the node of the PubChem table), so the
# environment is built once.
# ZENC_RUN=name reads zero/bench-name and writes zero/rank-name; ZRANK_ARGS="--rounds 300" goes to casmi26.zero.rank.
# ZRANK_FRAG=0 leaves the pieces out (the rankers then read the encoder and the library only). If the pieces fail, the
# job says so and goes on without them: the rankers print, with every group of columns, what the list scores without it.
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: Phase 1 is queued there"; }
  for v in ZENC_RUN ZRANK_ARGS ZRANK_FRAG; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zrank --cpus 28 --mem 48 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_rank.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$R" "$C"
echo "[$(date -Is)] zero_rank on $(hostname): $P cores, lanes $B, results $R, spectra $C"
[ -s "$comp/train.parquet" ] || { echo "ZRANK FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZRANK FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$B/lane_rows.parquet" ] && [ -s "$B/reach.csv" ] || { echo "ZRANK FAILED: no lanes in $B: the bench did not finish (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
zero_env || { echo "ZRANK FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZRANK FAILED: the spectra cache"; exit 1; }
echo "== 2 the library's evidence"
"$ZPY" -m casmi26.zero.libev --cache "$C" --folds "$F" --lanes "$B" --out "$R" --procs "$P" || { echo "ZRANK FAILED: the library's evidence"; exit 1; }
echo "== 3 the candidates' own pieces"
frag=()
if [ "${ZRANK_FRAG:-1}" = 1 ]; then
  if "$ZPY" -m casmi26.zero.frag --cache "$C" --folds "$F" --lanes "$B" --out "$R" --procs "$P"; then frag=(--frag "$R")
  else echo "ZRANK warning: the pieces failed (above): the table and the rankers go on WITHOUT them"; fi
else
  echo "ZRANK_FRAG=0: the pieces are left out"
fi
echo "== 4 the evidence table"
"$ZPY" -m casmi26.zero.table --folds "$F" --lanes "$B" --lib "$R" --cache "$C" --out "$R" ${frag[@]+"${frag[@]}"} \
  || { echo "ZRANK FAILED: the evidence table"; exit 1; }
echo "== 5 the rankers and the gate"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.rank --table "$R" --folds "$F" --lanes "$B" --out "$R" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZRANK FAILED: the rankers"; exit 1; }
ls -lh "$R"
echo "ZRANK results: $R"
echo "[$(date -Is)] zero_rank done"
