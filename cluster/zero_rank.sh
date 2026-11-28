#!/usr/bin/env bash
# Phase 1 of the new pipeline on the bench: the library's evidence (src/casmi26/zero/libev.py), what the candidates'
# own pieces explain of the spectra (frag.py), the evidence table (table.py), the rankers and their gate (rank.py), out
# of fold on the panel.
#   needs  the split (zero_prep.sh), the lanes of the bench (zero_bench.sh: lane_rows.parquet, reach.csv and bench.json
#          in $CASMI_RESULTS/zero/bench), the training file
#   gives  $CASMI_RESULTS/zero/rank: lib_rows.parquet, frag_rows.parquet, table.parquet, rank.json, lists_rank.parquet,
#          oof.parquet and the models for Kaggle (rank_K.txt, rank_P.txt; rank_D.txt with lane 4); the log ends with the
#          lines to read (ZLIB, ZFRAG, ZTABLE, ZRANK)
# When the judge is trained (cluster/zero_judge.sh: $CASMI_RESULTS/zero/judge/judge_fold.pt), step 3 also gives every
# candidate its score, and the rankers read it as one more group of columns; ZRANK_JUDGE=0 leaves it out.
# The same for the simulator (cluster/zero_sim.sh: $CASMI_RESULTS/zero/sim/sim_fold.pt): step 3 gives every candidate
# the cosine between the spectrum predicted for it and the measured ones; ZRANK_SIM=0 leaves it out.
# When lane 4 has run for the table (ZLANE4_TABLE=1 bash cluster/zero_lane4.sh --submit: $CASMI_RESULTS/zero/lane4-table),
# its derivatives get the pieces' evidence too and stand in the table as a third set, D, with a ranker of its own
# (rank_D.txt); the lists without them are measured as before and the log says what they change (ZRANK lane 4).
# ZRANK_LANE4=0 leaves them out.
# The library reads the training spectra from a cache of its own on the node's scratch, built once per split (a few
# minutes, no database needed). It never touches the encoder's cache, which a training job may be reading.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_rank.sh --submit [--after JOBID]
# The job is queued on the node of the bench (its log names it; before it starts, the node of the PubChem table), so the
# environment is built once.
# ZENC_RUN=name reads zero/bench-name and writes zero/rank-name; ZRANK_ARGS="--rounds 300" goes to casmi26.zero.rank.
# ZRANK_FRAG=0 leaves the pieces out (the rankers then read the encoder and the library only). If the pieces fail, the
# job says so and goes on without them (if they fail with the simulator, first without it; then without the judge): the
# rankers print, with every group of columns, what the list scores without it.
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
  for v in ZENC_RUN ZRANK_ARGS ZRANK_FRAG ZRANK_JUDGE ZRANK_SIM ZRANK_LANE4; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zrank --cpus 28 --mem 48 --hours 4 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_rank.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
J="$CASMI_RESULTS/zero/judge/judge_fold.pt"   # the judge does not read the encoder: one for every run
S="$CASMI_RESULTS/zero/sim/sim_fold.pt"       # nor does the simulator
L="$CASMI_RESULTS/zero/lane4-table${run:+-$run}"   # lane 4 run for the table (ZLANE4_TABLE=1 bash cluster/zero_lane4.sh --submit)
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$R" "$C"
echo "[$(date -Is)] zero_rank on $(hostname): $P cores, lanes $B, results $R, spectra $C"
[ -s "$comp/train.parquet" ] || { echo "ZRANK FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZRANK FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$B/lane_rows.parquet" ] && [ -s "$B/reach.csv" ] || { echo "ZRANK FAILED: no lanes in $B: the bench did not finish (grep -h 'ZBENCH' $CASMI_RESULTS/logs/zbench.*.log)"; exit 2; }
zero_env || { echo "ZRANK FAILED: the environment could not be built on $(hostname)"; exit 1; }
lane4=(); more=()
if [ "${ZRANK_LANE4:-1}" != 1 ]; then echo "ZRANK_LANE4=0: the derivatives are left out"
elif [ -s "$L/lane4_rows.parquet" ]; then lane4=(--lane4 "$L"); more=(--more "$L/lane4_rows.parquet"); echo "lane 4: the derivatives of $L are the third set of the table"
else echo "no lane 4 for the table in $L (${run:+ZENC_RUN=$run }ZLANE4_TABLE=1 bash cluster/zero_lane4.sh --submit): the known structures and PubChem only"; fi

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZRANK FAILED: the spectra cache"; exit 1; }
echo "== 2 the library's evidence"
"$ZPY" -m casmi26.zero.libev --cache "$C" --folds "$F" --lanes "$B" --out "$R" --procs "$P" || { echo "ZRANK FAILED: the library's evidence"; exit 1; }
echo "== 3 the candidates' own pieces"
frag=()
if [ "${ZRANK_FRAG:-1}" = 1 ]; then
  judge=()
  if [ "${ZRANK_JUDGE:-1}" != 1 ]; then echo "ZRANK_JUDGE=0: the judge is left out"
  elif [ -s "$J" ]; then judge=(--judge "$J"); echo "the judge: $J"
  else echo "no judge in $J (cluster/zero_judge.sh trains it): the pieces without its score"; fi
  sim=()
  if [ "${ZRANK_SIM:-1}" != 1 ]; then echo "ZRANK_SIM=0: the simulator is left out"
  elif [ -s "$S" ]; then sim=(--sim "$S"); echo "the simulator: $S"
  else echo "no simulator in $S (cluster/zero_sim.sh trains it): the pieces without its score"; fi
  pieces() { "$ZPY" -m casmi26.zero.frag --cache "$C" --folds "$F" --lanes "$B" --out "$R" --procs "$P" ${more[@]+"${more[@]}"} "$@"; }
  if pieces ${judge[@]+"${judge[@]}"} ${sim[@]+"${sim[@]}"}; then frag=(--frag "$R")
  elif [ "${#sim[@]}" -gt 0 ] && { echo "ZRANK warning: the pieces with the simulator failed (above): again WITHOUT the simulator"; pieces ${judge[@]+"${judge[@]}"}; }; then frag=(--frag "$R")
  elif [ "${#judge[@]}" -gt 0 ] && { echo "ZRANK warning: the pieces with the judge failed (above): again WITHOUT the judge"; pieces; }; then frag=(--frag "$R")
  else echo "ZRANK warning: the pieces failed (above): the table and the rankers go on WITHOUT them"; fi
else
  echo "ZRANK_FRAG=0: the pieces are left out"
fi
echo "== 4 the evidence table"
"$ZPY" -m casmi26.zero.table --folds "$F" --lanes "$B" --lib "$R" --cache "$C" --out "$R" ${frag[@]+"${frag[@]}"} ${lane4[@]+"${lane4[@]}"} \
  || { echo "ZRANK FAILED: the evidence table"; exit 1; }
echo "== 5 the rankers and the gate"
# shellcheck disable=SC2086
[ "${#lane4[@]}" -gt 0 ] || rm -f "$R/rank_D.txt" "$R/lists_rank4.parquet"   # an earlier run's, when this one has no derivatives
"$ZPY" -m casmi26.zero.rank --table "$R" --folds "$F" --lanes "$B" --out "$R" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZRANK FAILED: the rankers"; exit 1; }
ls -lh "$R"
echo "ZRANK results: $R"
echo "[$(date -Is)] zero_rank done"
