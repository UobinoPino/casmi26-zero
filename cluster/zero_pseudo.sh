#!/usr/bin/env bash
# What the steps that read a whole file are worth, offline (casmi26/zero/pseudo.py): files like the test are drawn from
# the panel (gold molecules, the worlds in the board's shares, a share of every file drawn as families of relatives) and
# the kernel's own steps after the gate (net, uniq) run on each. A measurement on the files of Phase 1: no list for
# Kaggle changes, no file of Phase 1 or of the bench is written.
#   needs  Phase 1 of the run (zero/rank-RUN: table.parquet, oof.parquet, rank.json), its bench (zero/bench-RUN), the
#          split; the training spectra are cut here when the node has no cache of them yet
#   gives  $CASMI_RESULTS/zero/pseudo-RUN: pseudo.json; the log ends with the lines to read (ZPSEUDO)
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s35 bash cluster/zero_pseudo.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment is already built.
# ZPSEUDO_DOCS=FILE names the documentation's table (left out: the one cluster/zero_docs.sh wrote; when there is none the
# lists carry the mass alone, and the log says so); ZPSEUDO_DRAWS=20 files for every share of relatives, ZPSEUDO_SIZE=400
# molecules a file, ZPSEUDO_RELATIVES=0,0.3,0.6 the shares, ZPSEUDO_CACHE: the folder of the training spectra,
# ZPSEUDO_ARGS: more options of the module (--roles gold,silver  --mass 0  --relative 0.4  --seed 1).
# The lines to read: grep -hE "^ZPSEUDO|FAILED" $(ls -t $CASMI_RESULTS/logs/zpseudo.*.log | head -1)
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
  for v in ZENC_RUN ZPSEUDO_DOCS ZPSEUDO_DRAWS ZPSEUDO_SIZE ZPSEUDO_RELATIVES ZPSEUDO_CACHE ZPSEUDO_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zpseudo --cpus 28 --mem 64 --hours 4 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_pseudo.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/pseudo${run:+-$run}"
C="${ZPSEUDO_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
docs="${ZPSEUDO_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZPSEUDO FAILED: ZPSEUDO_DOCS=$docs is not there"; exit 2
fi
echo "[$(date -Is)] zero_pseudo on $(hostname): $P cores, Phase 1 in $R, spectra $C, the documentation's table ${docs:-NOT FOUND (the lists carry the mass alone)}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZPSEUDO FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZPSEUDO FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZPSEUDO FAILED: no bench in $B (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
[ -s "$comp/train.parquet" ] || { echo "ZPSEUDO FAILED: no train.parquet in $comp"; exit 2; }
zero_env || { echo "ZPSEUDO FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O" "$C"

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZPSEUDO FAILED: the spectra cache"; exit 1; }
echo "== 2 the files and the steps"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.pseudo --rank "$R" --folds "$F" --lanes "$B" --cache "$C" --out "$O" --procs "$P" ${docs:+--docs "$docs"} \
  --draws "${ZPSEUDO_DRAWS:-20}" --size "${ZPSEUDO_SIZE:-400}" --relatives "${ZPSEUDO_RELATIVES:-0,0.3,0.6}" ${ZPSEUDO_ARGS:-} \
  || { echo "ZPSEUDO FAILED: the measurement"; exit 1; }
echo "ZPSEUDO results: $O"
echo "[$(date -Is)] zero_pseudo done"
