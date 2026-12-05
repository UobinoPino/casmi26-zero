#!/usr/bin/env bash
# Do the rankers' settings deserve to change? (casmi26/zero/tune.py) A nested search of the trees' settings for every set
# (K, P, D): for each fold of the panel the search runs on the other four alone, and what it prefers is refit and read
# on the fold it never saw. Every trial is read on the loss and on the MRR of the merged list after the gate. Next to
# it, the average of 5 seeds. A measurement on the files of Phase 1: no list for Kaggle changes, no file of Phase 1 or of
# the bench is written.
#   needs  Phase 1 of the run (zero/rank-RUN: table.parquet, oof.parquet, rank.json), its bench (zero/bench-RUN), the split
#   gives  $CASMI_RESULTS/zero/tune-RUN: tune.json and studies/ (one file per search); the log ends with the lines to
#          read (ZTUNE)
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s35nb bash cluster/zero_tune.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment is already built. The search asks Optuna for its
# trials: when the environment does not have it, the job adds it (uv pip install optuna: a few small packages, nothing
# that is there is touched and the environment is not rebuilt); if that fails the trials are drawn at random and the
# log says so. A job that is stopped goes on from the searches it finished: launch it again.
# ZTUNE_MINUTES=480 the time all the searches may take together (the refits come on top: about an hour), ZTUNE_TRIALS=100
# trials a search may run at most, ZTUNE_SETS=K,P,D the sets searched, ZTUNE_HOURS=12 the job's wall time,
# ZTUNE_ARGS: more options of the module (--seeds 5  --margin 0.003  --sampler random  --threads 4).
# The lines to read: grep -hE "^ZTUNE|FAILED" $(ls -t $CASMI_RESULTS/logs/ztune.*.log | head -1)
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the search is queued there"; }
  for v in ZENC_RUN ZTUNE_MINUTES ZTUNE_TRIALS ZTUNE_SETS ZTUNE_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name ztune --cpus 28 --mem 64 --hours "${ZTUNE_HOURS:-12}" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_tune.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/tune${run:+-$run}"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] zero_tune on $(hostname): $P cores, Phase 1 in $R, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZTUNE FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZTUNE FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZTUNE FAILED: no bench in $B (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
zero_env || { echo "ZTUNE FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
if "$ZPY" -c "import optuna" 2>/dev/null; then
  echo "optuna $("$ZPY" -c "import optuna; print(optuna.__version__)") is in the environment"
else
  echo "[$(date -Is)] optuna is not in the environment: adding it (nothing that is there is touched, the environment is not rebuilt)"
  uv pip install --python "$ZPY" optuna || echo "ZTUNE warning: optuna could not be added"
  "$ZPY" -c "import optuna" 2>/dev/null || echo "ZTUNE warning: no optuna in $ZPY: the trials are drawn at random (the nested measurement is the same)"
fi

# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.tune --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" --minutes "${ZTUNE_MINUTES:-480}" \
  --trials "${ZTUNE_TRIALS:-100}" ${ZTUNE_SETS:+--sets "$ZTUNE_SETS"} ${ZTUNE_ARGS:-} \
  || { echo "ZTUNE FAILED: the search (the searches it finished are kept in $O/studies: the same command goes on from them)"; exit 1; }
echo "ZTUNE results: $O"
echo "[$(date -Is)] zero_tune done"
