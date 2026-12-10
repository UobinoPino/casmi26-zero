#!/usr/bin/env bash
# A simulator read only inside a list's block of one formula (casmi26/zero/isocol.py), measured on the bench's lists:
# the candidates that share their formula with another of their list's first 25 get the cosine of the simulator's fold
# copy (never saw the panel or its margin), and the isomers of the first are ordered again by it inside their block,
# on two bases: the list as it is (no stack, no xdocs) and the list as the pack's stack orders it (its stack.json; the
# model grown out of fold). Next to it the table's column s (the run's own simulator) and GLACIER where
# zero_pubcol.sh wrote its column. No file of Phase 1 or of the pack is written.
#   needs  Phase 1 (zero_rank.sh), the split, the bench's folder, the simulator's fold copy (zero/sim-NAME/sim_fold.pt,
#          NAME from ZISOEVAL_SIMS, default iso: cluster/zero_duo.sh with ZDUO_GPU0="sim:iso"), and the library's
#          spectra cache on the bench's node (ZRANK_CACHE, /scratch_local/$USER/zero-lib/cache; built there when missing)
#   gives  $CASMI_RESULTS/zero/isoeval[-RUN]/isocol.json and iso_rows.parquet; the log ends with the lines to read (ZISOCOL)
# From the login node (every option after --submit goes to submit.sh; --after JOBID waits for the GPU job):
#   ZENC_RUN=e6s3x bash cluster/zero_isoeval.sh --submit [--after JOBID]
# ZISOEVAL_SIMS="iso iso2"   the simulators scored (zero/sim-NAME each); ZISOEVAL_STACK=file   another stack.json for
# the base `stack` (default: the pack's; without one: set docs, bonus 0, every list); ZSTACK_GATE, ZEVID_DOCS as
# cluster/zero_stack.sh. ZISOEVAL_SEEN=FILE   the structures GLACIER and ICEBERG were trained on (MassSpecGym.tsv, its
# folds ZISOEVAL_SEEN_FOLDS, default train,val): every change split by answers seen and not seen in their training.
# The lines to read: grep -hE "^ZISOCOL|FAILED" $(ls -t $CASMI_RESULTS/logs/zisoeval.*.log | head -1)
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measure is queued there, where the spectra's cache is"; }
  for v in ZENC_RUN ZISOEVAL_SIMS ZISOEVAL_STACK ZSTACK_GATE ZEVID_DOCS ZRANK_CACHE ZISOEVAL_SEEN ZISOEVAL_SEEN_FOLDS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zisoeval --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_isoeval.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
K="$CASMI_RESULTS/zero/pack${run:+-$run}"; O="$CASMI_RESULTS/zero/isoeval${run:+-$run}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
sims=(); names=""
for n in ${ZISOEVAL_SIMS:-iso}; do
  case "$n" in *[!A-Za-z0-9_]*) echo "ZISOCOL FAILED: ZISOEVAL_SIMS holds names of simulators (zero/sim-NAME), not '$n'"; exit 2 ;; esac
  [ -s "$CASMI_RESULTS/zero/sim-$n/sim_fold.pt" ] || { echo "ZISOCOL FAILED: no fold copy of the simulator $n in $CASMI_RESULTS/zero/sim-$n (ZDUO_GPU0=\"sim:$n\" bash cluster/zero_duo.sh --submit trains it)"; exit 2; }
  sims+=(--sim "$n=$CASMI_RESULTS/zero/sim-$n"); names="${names:+$names, }$n"
done
cols=()
g="$CASMI_RESULTS/zero/pubcol${run:+-$run}/pub_rows.parquet"
[ -s "$g" ] && cols+=(--col "glacier=$g:g")
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZISOCOL FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
st="${ZISOEVAL_STACK:-$K/stack.json}"
[ -s "$st" ] || { [ -z "${ZISOEVAL_STACK:-}" ] || { echo "ZISOCOL FAILED: ZISOEVAL_STACK=$st is not there"; exit 2; }; st=""; }
gate="${ZSTACK_GATE:-}"
if [ -z "$gate" ] && [ -s "$K/gate.json" ]; then
  gate="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s:%g" % (d["by"], float(d["strength"])))' "$K/gate.json" 2>/dev/null)"
fi
[ "$gate" = "constants" ] && gate=""
seen="${ZISOEVAL_SEEN:-}"
[ -z "$seen" ] || [ -s "$seen" ] || { echo "ZISOCOL FAILED: ZISOEVAL_SEEN=$seen is not there"; exit 2; }
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZISOCOL FAILED: ZSTACK_GATE is constants or BY:STRENGTH, not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_isoeval on $(hostname): $P cores, Phase 1 in $R, the simulators $names, $([ ${#cols[@]} -gt 0 ] && echo "GLACIER's column, ")the stack ${st:-of 10 Dec (docs, bonus 0, every list)}, the gate ${gate:-the constants of rank.json}, the documentation's table ${docs:-NOT FOUND (no docs)}, ${seen:+seen and unseen by $seen (folds ${ZISOEVAL_SEEN_FOLDS:-train,val}), }the spectra $C, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZISOCOL FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZISOCOL FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZISOCOL FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZISOCOL FAILED: the environment could not be built on $(hostname)"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" "$C"
if [ ! -s "$C/meta.json" ]; then
  echo "== the spectra's cache is not on $(hostname): built in $C"
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZISOCOL FAILED: the spectra cache"; exit 1; }
fi
"$ZPY" -m casmi26.zero.isocol --rank "$R" --folds "$F" --lanes "$B" --cache "$C" --out "$O" --procs "$P" "${sims[@]}" ${cols[@]+"${cols[@]}"} \
  ${st:+--stack "$st"} ${docs:+--docs "$docs"} ${gate:+--gate "$gate"} ${seen:+--seen "$seen" --seen-folds "${ZISOEVAL_SEEN_FOLDS-train,val}"} \
  || { echo "ZISOCOL FAILED: the measure (above)"; exit 1; }
echo "ZISOCOL results: $O"
echo "[$(date -Is)] zero_isoeval done"
