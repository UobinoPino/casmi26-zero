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
# ZRANK_LANE5=NAME puts the writings of the generator zero/gen-NAME in the set D as well, next to the derivatives (lane 5
# inside the lists): its lane5/lane5_rows.parquet, which python -m casmi26.zero.lane5 rows makes of the panel's
# out-of-fold writings. The writings get the pieces' evidence like every candidate, the ranker of D reads what the
# generator says of each, and the table's line says how many there are (ZTABLE lane 5). It needs lane 4.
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
# ZRANK_SIMS="base wide base_s1" compares simulators on the same candidates (base is cluster/zero_sim.sh's, NAME a run of
# cluster/zero_duo.sh in zero/sim-NAME): the pieces are cut once and every simulator scores them, then each choice of
# ZRANK_VARIANTS="base wide base+base_s1 base+wide+base_s1" (default: each alone, then all together; a+b is the mean of
# their cosines) gets a table and rankers of its own, with the columns that come free with a simulator (the best and
# the worst spectrum, the weighted mean, the distance from the first, the place; with two, their disagreement). The
# results go to zero/rank[-RUN]-sims (ZRANK_TAG changes the ending), one folder per choice: the folder the packs read
# is never touched. The log ends with the choices side by side (ZVAR). ZRANK_HOURS: the job's wall time (default 4, 8
# with ZRANK_SIMS); ZRANK_LANE4=0 halves the candidates when the question is which simulator, not the final list.
# ZRANK_JUDGES="base x1" compares judges the same way (base is cluster/zero_judge.sh's, NAME a judge trained with
# ZJUDGE_RUN=NAME in zero/judge-NAME; a judge of rich codes gets them here by itself): every judge scores the same
# candidates, and a choice says which judge its table reads after an @: "base@x1" is today's simulator with the judge
# x1, "base+base_s1@x1" two seeds of the simulator with it; a choice without @ reads the first judge named. Left to
# themselves the choices are each simulator alone, all together, and the first simulator with every other judge.
# A judge trained next to a simulator (ZJUDGE_SHARES, the judge X2) finds that simulator's fold copy by itself.
# Without ZRANK_SIMS the simulator is today's. Every choice also says what its list scores without the judge.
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
  for v in ZENC_RUN ZRANK_ARGS ZRANK_FRAG ZRANK_JUDGE ZRANK_SIM ZRANK_LANE4 ZRANK_LANE5 ZRANK_SIMS ZRANK_VARIANTS ZRANK_TAG ZRANK_JUDGES; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  if [ -n "${ZRANK_LANE5:-}" ]; then   # writings that are not there stop here, not in the queue
    f="$CASMI_RESULTS/zero/gen-$ZRANK_LANE5/lane5/lane5_rows.parquet"
    [ -s "$f" ] || { echo "ZRANK FAILED: ZRANK_LANE5 names the generator $ZRANK_LANE5 and there is no $f (python -m casmi26.zero.lane5 rows)"; exit 2; }
  fi
  for n in ${ZRANK_JUDGES:-}; do   # a judge that is not there stops here, not in the queue
    f="$CASMI_RESULTS/zero/judge-$n/judge_fold.pt"; [ "$n" = base ] && f="$CASMI_RESULTS/zero/judge/judge_fold.pt"
    [ -s "$f" ] || { echo "ZRANK FAILED: ZRANK_JUDGES names the judge $n and there is no fold copy in $f"; exit 2; }
  done
  for n in ${ZRANK_SIMS:-}; do   # a simulator that is not there stops here, not in the queue
    f="$CASMI_RESULTS/zero/sim-$n/sim_fold.pt"; [ "$n" = base ] && f="$CASMI_RESULTS/zero/sim/sim_fold.pt"
    [ -s "$f" ] || { echo "ZRANK FAILED: ZRANK_SIMS names the simulator $n and there is no fold copy in $f"; exit 2; }
  done
  hours="${ZRANK_HOURS:-$([ -n "${ZRANK_SIMS:-}${ZRANK_JUDGES:-}" ] && echo 8 || echo 4)}"
  exec bash "$here/submit.sh" --name zrank --cpus 28 --mem 48 --hours "$hours" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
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
sims=(${ZRANK_SIMS:-}); simargs=(); variants=(); judges=(${ZRANK_JUDGES:-}); judgeargs=()
[ "${#judges[@]}" -gt 0 ] && [ "${#sims[@]}" = 0 ] && sims=(base)   # judges compared: with today's simulator
if [ "${#sims[@]}" -gt 0 ]; then   # simulators compared: a folder of its own, never the one the packs read
  R="$R-${ZRANK_TAG:-sims}"
  for n in "${sims[@]}"; do
    [[ "$n" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZRANK FAILED: '$n' is not a simulator's name (base, or the NAME of zero/sim-NAME)"; exit 2; }
    f="$CASMI_RESULTS/zero/sim-$n/sim_fold.pt"; [ "$n" = base ] && f="$S"
    [ -s "$f" ] || { echo "ZRANK FAILED: ZRANK_SIMS names the simulator $n and there is no fold copy in $f"; exit 2; }
    simargs+=("$n=$f")
  done
  for n in ${judges[@]+"${judges[@]}"}; do
    [[ "$n" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZRANK FAILED: '$n' is not a judge's name (base, or the NAME of zero/judge-NAME)"; exit 2; }
    f="$CASMI_RESULTS/zero/judge-$n/judge_fold.pt"; [ "$n" = base ] && f="$J"
    [ -s "$f" ] || { echo "ZRANK FAILED: ZRANK_JUDGES names the judge $n and there is no fold copy in $f"; exit 2; }
    judgeargs+=("$n=$f")
  done
  variants=(${ZRANK_VARIANTS:-})
  if [ "${#variants[@]}" = 0 ]; then
    variants=("${sims[@]}"); [ "${#sims[@]}" -gt 1 ] && variants+=("$(IFS=+; echo "${sims[*]}")")
    if [ "${#judges[@]}" -gt 1 ]; then for n in "${judges[@]:1}"; do variants+=("${sims[0]}@$n"); done; fi
  fi
  for v in "${variants[@]}"; do
    vs="${v%%@*}"; vj=""; [[ "$v" == *@* ]] && vj="${v#*@}"
    for n in ${vs//+/ }; do
      [[ " ${sims[*]} " == *" $n "* ]] || { echo "ZRANK FAILED: ZRANK_VARIANTS asks for $v, and $n is not one of ZRANK_SIMS (${sims[*]})"; exit 2; }
    done
    [ -z "$vs" ] && { echo "ZRANK FAILED: ZRANK_VARIANTS asks for $v: a choice names its simulators before the @"; exit 2; }
    if [[ "$v" == *@* ]]; then
      [ "${#judges[@]}" -gt 0 ] && [[ " ${judges[*]} " == *" $vj "* ]] \
        || { echo "ZRANK FAILED: ZRANK_VARIANTS asks for $v, and $vj is not one of ZRANK_JUDGES (${judges[*]:-none named})"; exit 2; }
    fi
  done
  echo "simulators compared: ${sims[*]}${judges[0]:+ | judges: ${judges[*]}} | choices: ${variants[*]} | results $R (the folder the packs read is not touched)"
fi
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
lane5=()
if [ -n "${ZRANK_LANE5:-}" ]; then
  G5="$CASMI_RESULTS/zero/gen-$ZRANK_LANE5/lane5"
  [ -s "$G5/lane5_rows.parquet" ] || { echo "ZRANK FAILED: ZRANK_LANE5 names the generator $ZRANK_LANE5 and there is no lane5_rows.parquet in $G5 (python -m casmi26.zero.lane5 rows)"; exit 2; }
  [ "${#lane4[@]}" -gt 0 ] || { echo "ZRANK FAILED: ZRANK_LANE5 puts the writings in the set D, next to the derivatives: it needs lane 4"; exit 2; }
  lane5=(--lane5 "$G5"); more+=(--more "$G5/lane5_rows.parquet")
  echo "lane 5: the writings of the generator $ZRANK_LANE5 ($G5) join the set D"
fi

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
  if [ "${#judges[@]}" -gt 0 ]; then judge=(--judges "${judgeargs[@]}"); echo "the judges: ${judgeargs[*]}"; fi
  jsims=()   # a judge trained next to a simulator (ZJUDGE_SHARES) reads its shares here too: that simulator's fold copy goes with it
  for a in ${judgeargs[@]+"${judgeargs[@]}"} $([ "${#judges[@]}" = 0 ] && [ "${#judge[@]}" -gt 0 ] && echo "base=$J"); do
    r="$("$ZPY" -c "import sys, torch; print((torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('shares') or {}).get('name') or '')" "${a#*=}" 2>/dev/null)" || r=""
    [ -n "$r" ] || continue
    f="$CASMI_RESULTS/zero/sim-$r/sim_fold.pt"; [ "$r" = base ] && f="$S"
    [ -s "$f" ] || { echo "ZRANK FAILED: the judge ${a%%=*} reads the simulator $r and there is no fold copy in $f"; exit 2; }
    [[ " ${jsims[*]-} " == *" $r=$f "* ]] || jsims+=("$r=$f")
  done
  if [ "${#jsims[@]}" -gt 0 ]; then judge+=(--judge-sims "${jsims[@]}"); echo "the simulators the judges read: ${jsims[*]}"; fi
  if [ "${#sims[@]}" -gt 0 ]; then echo "the simulators: ${simargs[*]}"
  elif [ "${ZRANK_SIM:-1}" != 1 ]; then echo "ZRANK_SIM=0: the simulator is left out"
  elif [ -s "$S" ]; then sim=(--sim "$S"); echo "the simulator: $S"
  else echo "no simulator in $S (cluster/zero_sim.sh trains it): the pieces without its score"; fi
  pieces() { "$ZPY" -m casmi26.zero.frag --cache "$C" --folds "$F" --lanes "$B" --out "$R" --procs "$P" ${more[@]+"${more[@]}"} "$@"; }
  if [ "${#sims[@]}" -gt 0 ]; then   # the simulators are what this job compares: without them it has nothing to say
    pieces ${judge[@]+"${judge[@]}"} --sims "${simargs[@]}" || { echo "ZRANK FAILED: the pieces with the simulators ${sims[*]}"; exit 1; }
    frag=(--frag "$R")
  elif pieces ${judge[@]+"${judge[@]}"} ${sim[@]+"${sim[@]}"}; then frag=(--frag "$R")
  elif [ "${#sim[@]}" -gt 0 ] && { echo "ZRANK warning: the pieces with the simulator failed (above): again WITHOUT the simulator"; pieces ${judge[@]+"${judge[@]}"}; }; then frag=(--frag "$R")
  elif [ "${#judge[@]}" -gt 0 ] && { echo "ZRANK warning: the pieces with the judge failed (above): again WITHOUT the judge"; pieces; }; then frag=(--frag "$R")
  else echo "ZRANK warning: the pieces failed (above): the table and the rankers go on WITHOUT them"; fi
else
  echo "ZRANK_FRAG=0: the pieces are left out"
fi
if [ "${#sims[@]}" -gt 0 ]; then
  [ "${#frag[@]}" -gt 0 ] || { echo "ZRANK FAILED: ZRANK_SIMS compares simulators on the candidates' pieces, and the pieces were left out (ZRANK_FRAG=0)"; exit 2; }
  bad=0; dirs=()
  for v in "${variants[@]}"; do
    vs="${v%%@*}"; vj="${judges[0]:-}"; [[ "$v" == *@* ]] && vj="${v#*@}"   # the judge of the choice: after the @, else the first named
    d="${v//+/-}"; d="${d//@/--}"
    V="$R/$d"; dirs+=("$d"); mkdir -p "$V"
    echo "== 4 the evidence table with the simulators: ${vs//+/ + }${vj:+, the judge $vj}"
    # shellcheck disable=SC2086
    "$ZPY" -m casmi26.zero.table --folds "$F" --lanes "$B" --lib "$R" --cache "$C" --out "$V" "${frag[@]}" --sims ${vs//+/ } ${vj:+--judge "$vj"} \
      ${lane4[@]+"${lane4[@]}"} ${lane5[@]+"${lane5[@]}"} || { echo "ZRANK FAILED: the evidence table of the choice $v"; bad=1; continue; }
    echo "== 5 the rankers and the gate with the simulators: ${vs//+/ + }${vj:+, the judge $vj}"
    [ "${#lane4[@]}" -gt 0 ] || rm -f "$V/rank_D.txt" "$V/lists_rank4.parquet"   # an earlier run's, when this one has no derivatives
    rm -f "$V/rank.json"                                                          # an earlier run's must not stand for this one
    # shellcheck disable=SC2086
    "$ZPY" -m casmi26.zero.rank --table "$V" --folds "$F" --lanes "$B" --out "$V" --procs "$P" ${ZRANK_ARGS:-} \
      || { echo "ZRANK FAILED: the rankers of the choice $v"; bad=1; }
  done
  echo "== 6 the choices side by side"
  "$ZPY" -m casmi26.zero.variants --root "$R" --names "${dirs[@]}" --out "$R/variants.json"
  echo "ZRANK results: $R (one folder per choice: ${dirs[*]})"
  [ "$bad" = 0 ] || exit 1
  echo "[$(date -Is)] zero_rank done"
  exit 0
fi
echo "== 4 the evidence table"
"$ZPY" -m casmi26.zero.table --folds "$F" --lanes "$B" --lib "$R" --cache "$C" --out "$R" ${frag[@]+"${frag[@]}"} ${lane4[@]+"${lane4[@]}"} ${lane5[@]+"${lane5[@]}"} \
  || { echo "ZRANK FAILED: the evidence table"; exit 1; }
echo "== 5 the rankers and the gate"
# shellcheck disable=SC2086
[ "${#lane4[@]}" -gt 0 ] || rm -f "$R/rank_D.txt" "$R/lists_rank4.parquet"   # an earlier run's, when this one has no derivatives
"$ZPY" -m casmi26.zero.rank --table "$R" --folds "$F" --lanes "$B" --out "$R" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZRANK FAILED: the rankers"; exit 1; }
ls -lh "$R"
echo "ZRANK results: $R"
echo "[$(date -Is)] zero_rank done"
