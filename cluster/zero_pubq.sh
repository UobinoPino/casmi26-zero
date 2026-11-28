#!/usr/bin/env bash
# The public column's three jobs, queued from the login node behind the jobs of cluster/zero_queue.sh:
#   pub         the simulation (zero_pub.sh): on the GPU, once the queue's GPU jobs (judge, sim, all) have ended
#   pubcol      the column measured on the first encoder's Phase 1 (zero_pubcol.sh), after pub
#   pubcol-ens  the same on the encoders read as one, after pub and after the queue's last Phase 1 (rank-ens4)
# A job of the queue that is over holds nobody. The three are added to the queue's record, so that
#   bash cluster/zero_queue.sh --results
# shows them with the others (their lines start with ZPUB and ZPUBCOL).
#   bash cluster/zero_pubq.sh [--dry]      --dry queues nothing and prints the three commands
# A simulation that is in the queue already (bash cluster/zero_pub.sh --submit) is not queued twice: the measures wait
# for that one.
# Queuing pub is what starts its downloads when it runs: ms-pred's code from GitHub and the GLACIER checkpoint the
# authors publish (cluster/zero_pub.sh says from where). ZPUB_* variables set here go to that job.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
set +u; . /etc/profile.d/pbs.sh 2>/dev/null || true; set -u
Q="$CASMI_RESULTS/zero/queue"
dry=0
case "${1:-}" in "") ;; --dry) dry=1 ;; *) echo "usage: bash cluster/zero_pubq.sh [--dry]" >&2; exit 2 ;; esac
[ "$dry" = 1 ] || command -v qsub >/dev/null || { echo "ZPUBQ FAILED: no qsub here: this runs on the login node"; exit 2; }
last="$(ls "$Q"/*.tsv 2>/dev/null | sort | tail -1)"
[ -n "$last" ] && echo "ZPUBQ behind the queue of ${last##*/}" || echo "ZPUBQ no queue written in $Q: the jobs wait for each other only"

id_of() { [ -n "$last" ] && awk -F'\t' -v k="$1" '$1 == k { id = $2 } END { print id }' "$last"; }
behind() {   # the ids of the queue's jobs named that are still in the queue, as --after takes them
  local out="" k id
  for k in "$@"; do id="$(id_of "$k")"; [ -n "$id" ] && qstat "$id" >/dev/null 2>&1 < /dev/null && out="${out:+$out:}$id"; done
  echo "$out"
}
declare -A ID=()
q() {   # q KEY "AFTER" [VAR=VALUE ...] SCRIPT
  local key="$1" after="$2"; shift 2
  local envs=() show="" out id log
  while [[ "${1:-}" == *=* ]]; do envs+=("$1"); show+="$1 "; shift; done
  show+="bash cluster/$1 --submit${after:+ --after $after}"
  if [ "$dry" = 1 ]; then ID[$key]="<$key>"; printf '  %-10s %s\n' "$key" "$show"; return 0; fi
  out="$(env ${envs[@]+"${envs[@]}"} bash "$here/$1" --submit ${after:+--after "$after"} 2>&1)"
  id="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"; log="$(sed -n 's/^job [^,]*, log: \([^ ]*\).*/\1/p' <<<"$out" | tail -1)"
  if [ -z "$id" ]; then printf '  %-10s NOT QUEUED (%s):\n' "$key" "$show"; sed 's/^/      /' <<<"$out" | tail -6; return 1; fi
  ID[$key]="$id"
  [ -n "$last" ] && printf '%s\t%s\t%s\t%s\t%s\n' "$key" "$id" "$log" "${after:--}" "$show" >> "$last"
  printf '  %-10s %-16s %s\n' "$key" "$id" "$show"
  sleep 2   # submit.sh names a job's log by the second
}

have="$(qselect -u "$USER" -N zpub 2>/dev/null < /dev/null | tail -1)"
if [ -n "$have" ]; then   # the simulation was queued by hand already: one is enough
  ID[pub]="$have"; printf '  %-10s %-16s is in the queue already: the measures wait for it\n' pub "$have"
  if [ "$dry" != 1 ] && [ -n "$last" ] && ! cut -f2 "$last" | grep -qx -- "$have"; then   # into the record: its log is named in its job script
    job="$(ls -t "$CASMI_RESULTS"/jobs/zpub.*.pbs 2>/dev/null | head -1)"
    log="$( [ -n "$job" ] && sed -n 's/^exec > "\([^"]*\)" 2>&1$/\1/p' "$job" | tail -1)"
    printf '%s\t%s\t%s\t%s\t%s\n' pub "$have" "${log:-unknown}" - "bash cluster/zero_pub.sh --submit (by hand)" >> "$last"
  fi
else
  q pub "$(behind judge sim all)" zero_pub.sh || { echo "ZPUBQ FAILED: the simulation was not queued, so neither are its measures"; exit 1; }
fi
left=0
q pubcol "${ID[pub]}" zero_pubcol.sh || left=1
more="$(behind rank-ens4)"
q pubcol-ens "${ID[pub]}${more:+:$more}" ZENC_RUN=ens zero_pubcol.sh || left=1
[ "$dry" = 1 ] && { echo "ZPUBQ nothing was queued (--dry)"; exit 0; }
[ "$left" = 0 ] || echo "ZPUBQ a measure was not queued (above): bash cluster/zero_pubcol.sh --submit --after ${ID[pub]} queues it again"
echo "ZPUBQ results, with the queue's: bash cluster/zero_queue.sh --results   (alone: grep -hE '^ZPUB|FAILED|exit [0-9]' $CASMI_RESULTS/logs/zpub*.log | tail -60)"
