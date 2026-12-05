#!/usr/bin/env bash
# Lane 4 of the new pipeline on the bench: the derivatives of the known structures the encoder finds nearest to the
# query (src/casmi26/zero/derive.py and lane4.py), measured alone in worlds D and E, where the database lanes are empty.
#   needs  the split (zero_prep.sh), the encoder's fold copy (zero_enc.sh: panel_pred_fold.npz and enc_fold.pt in
#          $CASMI_RESULTS/zero/enc), COCONUT (zero_db.sh)
#   gives  $CASMI_RESULTS/zero/lane4: lane4_rows.parquet (the proposals), lane4_reach.csv, lane4.json; the log ends with
#          the lines to read (ZLANE4): how often the answer is among the derivatives, where the encoder puts it, which
#          rules gave it, for every way of choosing the parents, and what a perfect choice of parents would reach
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_lane4.sh --submit [--after JOBID]
# ZLANE4_LIMIT=N panel molecules drawn at random (default 1500: a measure; 0: all of them),
# ZLANE4_WORLDS=D,E, ZLANE4_ORACLE=30 (0: no count with the parents a perfect encoder would choose),
# ZLANE4_PARENTS=14,6,10 (one rule away, isomers, two rules away), ZLANE4_CHOICES=mix,enc,tani (the first gives the
# proposals), ZLANE4_TOP=300 (derivatives kept per molecule, by the encoder), ZENC_RUN=name reads zero/enc-name and
# writes zero/lane4-name, ZLANE4_ARGS: more options of the module.
# The job never dies with nothing written: half an hour before the hours it asked for are over (8 for the measure, 12
# for the table; --hours H after --submit changes them) it stops, writes what it has done and reports on that, a random
# draw of the molecules asked for (ZLANE4_MINUTES=N: the minutes it may take instead).
#
# ZLANE4_SPEC=1 is the measure with the parents chosen with the spectrum too (the choices spec and mix3 of lane4.py,
# next to mix): the job first finds every panel molecule's neighbours by spectrum (cluster/zero_specnb.sh, in this same
# job, unless $CASMI_RESULTS/zero/specnb holds them already), then measures ZLANE4_CHOICES (default mix,spec,mix3) and
# writes zero/lane4-spec[-RUN]: the folders of the other runs are not touched.
#   ZENC_RUN=name ZLANE4_SPEC=1 bash cluster/zero_lane4.sh --submit
#
# ZLANE4_TABLE=1 is the run the evidence table needs, once the measure says how the parents are best chosen:
#   ZLANE4_TABLE=1 [ZLANE4_CHOICES=mix] [ZLANE4_PARENTS=14,6,10] [ZLANE4_TOP=300] bash cluster/zero_lane4.sh --submit
# every panel molecule, the worlds of the bench (B,C,D), one way of choosing the parents (the first of ZLANE4_CHOICES),
# no oracle; it writes $CASMI_RESULTS/zero/lane4-table, which cluster/zero_rank.sh reads when it is there: the
# derivatives become a third set of candidates with a ranker of its own, and the rankers' log says what the list gains
# and loses with them (ZRANK lane 4).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  if [ ! -s "$DBW/coconut.parquet" ] && [ ! -s "$HOME/casmi-db/coconut.parquet" ]; then   # COCONUT on one node's scratch: that node
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    if [ -z "$line" ]; then
      echo "no COCONUT table on /work and no log of cluster/zero_db.sh in $CASMI_RESULTS/logs: the parents would be the training file's only"
    else
      node="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\1/' <<<"$line")"; node="${node%%.*}"
      dir="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\2/' <<<"$line")"
      case "$dir" in
        /work/*) echo "zero_db.sh writes its tables to $dir: any node reads them" ;;
        *) opts+=(--host "$node"); echo "COCONUT is on the scratch of $node ($dir): lane 4 is queued on that node" ;;
      esac
    fi
  fi
  if [ "${ZLANE4_SPEC:-0}" = 1 ] && [ "${ZLANE4_TABLE:-0}" = 1 ]; then
    echo "ZLANE4 FAILED: ZLANE4_SPEC=1 is a measure: it does not go with ZLANE4_TABLE=1 (the table the rankers read is not touched)"; exit 2
  fi
  for v in ZENC_RUN ZLANE4_TABLE ZLANE4_SPEC ZLANE4_LIMIT ZLANE4_WORLDS ZLANE4_ORACLE ZLANE4_PARENTS ZLANE4_CHOICES ZLANE4_TOP ZLANE4_ARGS ZLANE4_MINUTES \
           ZSPECNB_TOP ZSPECNB_MINUTES ZSPECNB_CACHE ZSPECNB_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  hours=8; [ "${ZLANE4_TABLE:-0}" = 1 ] && hours=12                # the measure, or the whole panel in three worlds
  args=("$@"); for ((j = 0; j < ${#args[@]}; j++)); do [ "${args[j]}" = "--hours" ] && hours="${args[j+1]:-$hours}"; done
  spare=30; [ "${ZLANE4_SPEC:-0}" = 1 ] && spare=150               # the neighbours by spectrum come first: two hours at most
  if [ -z "${ZLANE4_MINUTES:-}" ] && [[ "$hours" =~ ^[0-9]+$ ]] && [ "$(( hours * 60 ))" -gt "$spare" ]; then keep+=("ZLANE4_MINUTES=$(( hours * 60 - spare ))"); fi
  exec bash "$here/submit.sh" --name zlane4 --cpus 28 --mem 64 --hours "$hours" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_lane4.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; E="$CASMI_RESULTS/zero/enc${run:+-$run}"
if [ "${ZLANE4_TABLE:-0}" = 1 ]; then   # for the evidence table: everything the table holds, nothing it does not read
  O="$CASMI_RESULTS/zero/lane4-table${run:+-$run}"; mode="for the evidence table"
  worlds="${ZLANE4_WORLDS:-B,C,D}"; oracle=0; limit="${ZLANE4_LIMIT:-0}"; choices="${ZLANE4_CHOICES:-mix}"; choices="${choices%%,*}"
else
  O="$CASMI_RESULTS/zero/lane4${run:+-$run}"; mode="the measure"
  worlds="${ZLANE4_WORLDS:-D,E}"; oracle="${ZLANE4_ORACLE:-30}"; limit="${ZLANE4_LIMIT:-1500}"; choices="${ZLANE4_CHOICES:-mix,enc,tani}"
fi
spec=()
if [ "${ZLANE4_SPEC:-0}" = 1 ]; then    # the parents chosen with the spectrum too: a measure of its own, in a folder of its own
  [ "${ZLANE4_TABLE:-0}" = 1 ] && { echo "ZLANE4 FAILED: ZLANE4_SPEC=1 is a measure: it does not go with ZLANE4_TABLE=1"; exit 2; }
  N="$CASMI_RESULTS/zero/specnb"
  O="$CASMI_RESULTS/zero/lane4-spec${run:+-$run}"; mode="the measure, with the parents chosen with the spectrum"
  choices="${ZLANE4_CHOICES:-mix,spec,mix3}"
  spec=(--specnb "$N")
fi
P="${CASMI_CPUS:-16}"
mkdir -p "$O"
echo "[$(date -Is)] zero_lane4 on $(hostname), $mode: $P cores, encoder $E, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZLANE4 FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$E/panel_pred_fold.npz" ] || { echo "ZLANE4 FAILED: no panel_pred_fold.npz in $E: the encoder's fold copy did not finish (grep -h 'ZENC' $CASMI_RESULTS/logs/zenc.*.log)"; exit 2; }
[ -s "$E/enc_fold.pt" ] || echo "ZLANE4 warning: no enc_fold.pt in $E: the fingerprint score only"

co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
[ -n "$co" ] && echo "COCONUT: $co" || echo "ZLANE4 warning: no COCONUT table on $(hostname): the parents are the training file's structures only"

if zero_env; then py=("$ZPY")
else echo "ZLANE4 warning: the environment with torch could not be built on $(hostname): the fingerprint score only"; py=(uv run python); fi
if [ "${#spec[@]}" -gt 0 ]; then
  if [ -s "$N/specnb_rows.parquet" ]; then echo "neighbours by spectrum: $N holds them already (rm -r that folder to make them again)"
  else
    echo "== the neighbours by spectrum first (cluster/zero_specnb.sh)"
    ZSPECNB_MINUTES="${ZSPECNB_MINUTES:-120}" bash "$here/zero_specnb.sh" || { echo "ZLANE4 FAILED: the neighbours by spectrum (the lines ZSPECNB above)"; exit 1; }
  fi
fi
# shellcheck disable=SC2086
"${py[@]}" -m casmi26.zero.lane4 --folds "$F" --pred "$E/panel_pred_fold.npz" --ckpt "$E/enc_fold.pt" ${co:+--coconut "$co"} --out "$O" --procs "$P" \
  --worlds "$worlds" --oracle "$oracle" --limit "$limit" --parents "${ZLANE4_PARENTS:-14,6,10}" --choices "$choices" \
  --top "${ZLANE4_TOP:-300}" ${ZLANE4_MINUTES:+--minutes "$ZLANE4_MINUTES"} ${spec[@]+"${spec[@]}"} ${ZLANE4_ARGS:-} \
  || { echo "ZLANE4 FAILED: the lane (see the lines above)"; exit 1; }
ls -lh "$O"
echo "ZLANE4 results: $O"
[ "${ZLANE4_TABLE:-0}" = 1 ] && echo "ZLANE4 next: ${run:+ZENC_RUN=$run }bash cluster/zero_rank.sh --submit (Phase 1 again, with the derivatives as a third set)"
echo "[$(date -Is)] zero_lane4 done"
