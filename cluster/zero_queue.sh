#!/usr/bin/env bash
# Everything the new pipeline has left to run on the cluster, queued in one go from the login node. Each job waits for
# the jobs whose files it reads, and two jobs that write one folder never run together.
#   bash cluster/zero_queue.sh             queues the jobs, then says what is in the queue and what each waits for
#   bash cluster/zero_queue.sh --dry       says the same and queues nothing
#   bash cluster/zero_queue.sh --results   the lines to read of every job of the last queue, in its order, what is
#                                          still waiting or running, and the end of the log of a job that failed
# The jobs, in the order they are queued (the CPU jobs that share a node run one at a time, in this order; the GPU node
# takes the simulator, the judge and the all copies, one after the other):
#    1 ens        the encoders read as one (zero_ens.sh): base and the runs of ZQ_RUNS (default "s1 k128"); minutes
#    2 gate       the gate's lab on the Phase 1 that is there (zero_gate.sh)
#    3 jdata      the judge's data (zero_judge.sh), and behind it, on the GPU,
#      judge      the judge X
#    4 sim        the simulator S (zero_sim.sh), on the GPU from the start
#    5 all        the all copies of the runs of ZQ_RUNS (zero_all.sh), on the GPU after the judge and the simulator
#    6 bench-ens  the bench of the encoders read as one (ZENC_RUN=ens zero_bench.sh)
#    7 rank       Phase 1 again on the first encoder (zero_rank.sh): it finds the judge and the simulator
#    8 pack       its pack, rehearsed and uploaded (zero_pack.sh): the list main with X and S
#    9 rank-ens   Phase 1 of the encoders read as one, with X and S
#   10 lane4      lane 4 measured with them, once X and S are through (zero_lane4.sh; it stops by itself within
#                 ZQ_LANE4_HOURS, default 3)
#   11 table4     lane 4 for the evidence table (ZLANE4_TABLE=1; within ZQ_TABLE_HOURS, default 5, it stops and keeps
#                 a random draw of the panel)
#   12 rank-ens4  Phase 1 of the encoders read as one again, the derivatives as a third set
#   13 gate-ens   the gate's lab on it
#   14 ens-all    the encoders read as one again, after the all copies: Kaggle's file takes them
#   15 pack-ens   the pack of the encoders read as one, uploaded: main, known, library and, with lane 4, derived
# Phase 1 may take 6 hours instead of the 4 of zero_rank.sh: it reads the judge and the simulator for the first time.
# Nothing is queued while other jobs of yours are in the queue (two Phase 1 would write over each other): --anyway
# queues all the same. A job the queue refuses leaves out the jobs that wait for it, the others stay; the last lines
# say which. What was queued is written to $CASMI_RESULTS/zero/queue/ (--results reads the last file there).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
set +u; . /etc/profile.d/pbs.sh 2>/dev/null || true; set -u
Z="$CASMI_RESULTS/zero"; Q="$Z/queue"
TAGS='^Z[A-Z][A-Z0-9]+ |FAILED|Traceback|Error: |^\[[^]]*\] exit [0-9]'

mode=queue; anyway=0
for a in "$@"; do
  case "$a" in
    --dry) mode=dry ;;
    --results) mode=results ;;
    --anyway) anyway=1 ;;
    *) echo "usage: bash cluster/zero_queue.sh [--dry | --results] [--anyway]" >&2; exit 2 ;;
  esac
done

if [ "$mode" = results ]; then
  last="$(ls "$Q"/*.tsv 2>/dev/null | sort | tail -1)"
  [ -n "$last" ] || { echo "no queue written in $Q yet: bash cluster/zero_queue.sh queues the jobs"; exit 1; }
  echo "ZQUEUE results of the queue of ${last##*/} ($(date '+%Y-%m-%d %H:%M'))"
  waiting=0; running=0; ended=0; failed=0
  while IFS=$'\t' read -r key id log needs cmd; do
    if state="$(qstat "$id" 2>/dev/null < /dev/null | awk 'NR > 2 { print $(NF - 1); exit }')" && [ -n "$state" ]; then
      case "$state" in R|E) what="running"; running=$((running + 1)) ;; *) what="waiting ($state)$( [ "$needs" = - ] || echo ", after $needs" )"; waiting=$((waiting + 1)) ;; esac
    elif [ -s "$log" ]; then
      rc="$(sed -n 's/^\[[^]]*\] exit \([0-9][0-9]*\)$/\1/p' "$log" | tail -1)"
      if [ "${rc:-}" = 0 ]; then what="ended well"; else what="ENDED BADLY (exit ${rc:-unknown})"; failed=$((failed + 1)); fi
      ended=$((ended + 1))
    else
      what="ENDED WITH NO LOG (see qsub's mail, or ~/*.o*)"; rc=1; ended=$((ended + 1)); failed=$((failed + 1))
    fi
    echo
    echo "== $key  $id  $what"
    [ -s "$log" ] || continue
    grep -a -E "$TAGS" "$log"
    case "$what" in ENDED*) echo "-- the last 40 lines of $log"; tail -40 "$log" ;; esac
  done < "$last"
  echo
  echo "ZQUEUE: $ended ended ($failed badly), $running running, $waiting waiting"
  exit 0
fi

runs=(); for r in ${ZQ_RUNS-s1 k128}; do runs+=("$r"); done
[ "${#runs[@]}" -ge 1 ] && [ "${#runs[@]}" -le 2 ] || { echo 'ZQUEUE FAILED: ZQ_RUNS names one or two runs beside base (zero_all.sh trains one per GPU): ZQ_RUNS="s1 k128"'; exit 2; }
stop=0
for r in base "${runs[@]}"; do   # what the jobs read first must be there: a job that fails in a second takes the others with it
  d="$Z/enc-$r"; [ "$r" = base ] && d="$Z/enc"
  [ -s "$d/enc_fold.pt" ] && [ -s "$d/panel_pred_fold.npz" ] || { echo "ZQUEUE FAILED: no fold copy of the run $r in $d (ls $Z | grep enc; ZQ_RUNS=\"...\" names the runs beside base)"; stop=1; }
done
[ -s "$Z/bench/lane_rows.parquet" ] || { echo "ZQUEUE FAILED: no bench of the first encoder in $Z/bench (bash cluster/zero_bench.sh --submit)"; stop=1; }
[ -s "$Z/rank/rank.json" ] && [ -s "$Z/rank/oof.parquet" ] || { echo "ZQUEUE FAILED: no Phase 1 of the first encoder in $Z/rank (bash cluster/zero_rank.sh --submit)"; stop=1; }
[ "$stop" = 0 ] || exit 2
if [ "$mode" = queue ]; then
  command -v qsub >/dev/null || { echo "ZQUEUE FAILED: no qsub here: this runs on the login node"; exit 2; }
  mine="$(qselect -u "$USER" 2>/dev/null | wc -l)"
  if [ "$mine" -gt 0 ] && [ "$anyway" != 1 ]; then
    qstat -u "$USER" 2>/dev/null
    echo "ZQUEUE FAILED: $mine jobs of yours are in the queue already and nothing was added: wait for them, or bash cluster/zero_queue.sh --anyway if none of them is of the new pipeline"
    exit 1
  fi
  mkdir -p "$Q"; record="$Q/$(date +%Y%m%d-%H%M%S).tsv"; : > "$record"
fi

declare -A ID=()
queued=0; left=()
q() {   # q "KEYS" "NEEDS" [VAR=VALUE ...] SCRIPT [OPTIONS ...]: one script queued behind the jobs NEEDS names
  local keys="$1" needs="$2"; shift 2
  local envs=() k miss="" after="" out rc ids logs show="" first="${keys%% *}"
  while [[ "${1:-}" == *=* ]]; do envs+=("$1"); [[ "$1" == *" "* ]] && show+="${1%%=*}=\"${1#*=}\" " || show+="$1 "; shift; done
  local script="$1"; shift
  for k in $needs; do
    if [ -z "${ID[$k]:-}" ]; then miss="$miss $k"
    elif [ "$mode" = dry ] || qstat "${ID[$k]}" >/dev/null 2>&1 < /dev/null; then after="${after:+$after:}${ID[$k]}"; fi   # a job that is over holds nobody
  done
  show+="bash cluster/$script --submit${*:+ $*}${after:+ --after $after}"
  if [ -n "$miss" ]; then
    printf '  %-10s NOT QUEUED: it waits for%s, which is not in the queue\n' "$first" "$miss"; left+=("$first"); return 1
  fi
  if [ "$mode" = dry ]; then
    for k in $keys; do ID[$k]="$k"; queued=$((queued + 1)); done
    printf '  %-10s %s%s\n' "$first" "$show" "$( [ "$keys" = "$first" ] || echo "   (two jobs: ${keys// /, then })" )"; return 0
  fi
  out="$(env ${envs[@]+"${envs[@]}"} bash "$here/$script" --submit "$@" ${after:+--after "$after"} 2>&1)"; rc=$?
  ids="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out")"; logs="$(sed -n 's/^job [^,]*, log: \([^ ]*\).*/\1/p' <<<"$out")"
  if [ -z "$ids" ]; then
    printf '  %-10s NOT QUEUED (%s):\n' "$first" "$show"; sed 's/^/      /' <<<"$out" | tail -6; left+=("$first"); return 1
  fi
  local i=0 n line; n="$(wc -l <<<"$ids")"
  for k in $keys; do   # the judge's script queues two jobs: the data first, the training last
    i=$((i + 1)); line=$(( i < n ? i : n ))
    if [ "$i" -gt "$n" ] && [ "$rc" != 0 ]; then   # the first job is in the queue, this one was refused
      printf '  %-10s NOT QUEUED (behind %s):\n' "$k" "$first"; sed 's/^/      /' <<<"$out" | tail -4; left+=("$k"); continue
    fi
    ID[$k]="$(sed -n "${line}p" <<<"$ids")"
    printf '%s\t%s\t%s\t%s\t%s\n' "$k" "${ID[$k]}" "$(sed -n "${line}p" <<<"$logs")" "$( [ "$i" = 1 ] && echo "${needs:--}" | sed 's/ /, /g' || echo "$first" )" "$show" >> "$record"
    printf '  %-10s %-16s %s\n' "$k" "${ID[$k]}" "$( [ "$i" = 1 ] && echo "$show" || echo "(behind $first)" )"
    queued=$((queued + 1))
  done
  sleep 2   # submit.sh names a job's log by the second: two jobs of one name never share it
}

all="base ${runs[*]}"
[ "$mode" = dry ] && echo "ZQUEUE, nothing is queued (--dry): the jobs in their order, each with the jobs it waits for" \
                  || echo "ZQUEUE on $(hostname), commit $(git -C "$CASMI_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown): job, id, command"
q "ens"         ""                       ZENS_RUNS="$all" zero_ens.sh
q "gate"        ""                       zero_gate.sh
q "jdata judge" ""                       zero_judge.sh
q "sim"         ""                       zero_sim.sh
q "all"         "judge sim"              ZALL_RUNS="${runs[*]}" zero_all.sh
q "bench-ens"   "ens"                    ZENC_RUN=ens zero_bench.sh
q "rank"        "judge sim gate"         zero_rank.sh --hours 6
q "pack"        "rank"                   zero_pack.sh
q "rank-ens"    "bench-ens judge sim"    ZENC_RUN=ens zero_rank.sh --hours 6
q "lane4"       "ens rank-ens"           ZENC_RUN=ens zero_lane4.sh --hours "${ZQ_LANE4_HOURS:-3}"   # behind X and S: they come first
q "table4"      "lane4"                  ZENC_RUN=ens ZLANE4_TABLE=1 zero_lane4.sh --hours "${ZQ_TABLE_HOURS:-5}"
q "rank-ens4"   "table4"                 ZENC_RUN=ens zero_rank.sh --hours 6
q "gate-ens"    "rank-ens4"              ZENC_RUN=ens zero_gate.sh
q "ens-all"     "all table4"             ZENS_RUNS="$all" zero_ens.sh
q "pack-ens"    "ens-all gate-ens"       ZENC_RUN=ens zero_pack.sh

echo
if [ "$mode" = dry ]; then
  echo "ZQUEUE: $queued jobs would be queued (bash cluster/zero_queue.sh queues them)"
else
  echo "ZQUEUE: $queued jobs in the queue${left[*]:+; NOT queued: ${left[*]} (the lines above say why)}"
  echo "ZQUEUE record: $record"
  echo "ZQUEUE next: qstat -u $USER says what runs; bash cluster/zero_queue.sh --results gives the lines to read, whenever (paste them whole)"
fi
