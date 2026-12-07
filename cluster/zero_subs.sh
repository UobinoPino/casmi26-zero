#!/usr/bin/env bash
# The targets of the substructure head (src/casmi26/zero/subs.py): every peak of every training spectrum labelled with
# the piece of its own molecule that explains it, and that piece's formula. No GPU, no database, no model: it is the
# same cutting and the same reading the ranker's evidence uses (casmi26.zero.frag), run on the answer instead of on a
# candidate, so a peak is labelled here exactly when the ranker says the true molecule explains it.
#   needs  the encoder's data cache (cluster/zero_enc.sh wrote it on a node's scratch) and the split (zero_prep.sh)
#   gives  $CASMI_RESULTS/zero/subs: sub_code.npy, sub_frag.npy, sub_comp.npy, subs.json; the log ends with the lines
#          to read (ZSUBS). It lands on /work, so the training job on any node can read it
# The cache lives on one node's scratch, so the job is queued on that node (the newest zenc log names it). It only
# reads the cache, which a training job may be reading at the same time; it writes nothing there.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_subs.sh --submit [--after JOBID]
# ZSUBS_HOST=node overrides the node; ZSUBS_OUT=name writes zero/subs-name; ZSUBS_LIMIT=N labels the first N molecules
# only (a rehearsal of your own); ZSUBS_HOURS the job's wall time (default 3); ZSUBS_CPUS its cores (default 16).
# ZSUBS_AGAIN=1 labels again a folder that is already whole (by default the job stops and says it is there).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  node="${ZSUBS_HOST:-}"
  if [ -z "$node" ]; then
    line="$(grep -h "zero_enc on \|zero_ab on " "$CASMI_RESULTS"/logs/zenc.*.log "$CASMI_RESULTS"/logs/zab.*.log "$CASMI_RESULTS"/logs/zduo.*.log 2>/dev/null | tail -1)"
    [ -n "$line" ] && node="$(sed -E 's/.*zero_(enc|ab) on ([^ :]+):.*/\2/' <<<"$line")"
  fi
  node="${node%%.*}"
  [ -n "$node" ] || { echo "ZSUBS FAILED: no zenc or zab log says which node holds the encoder's cache: set ZSUBS_HOST=node"; exit 2; }
  echo "the encoder's cache is on $node: the labels are made there"
  keep=()
  for v in ZSUBS_OUT ZSUBS_LIMIT ZSUBS_AGAIN ZENC_WORK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zsubs --host "$node" --cpus "${ZSUBS_CPUS:-16}" --mem 64 --hours "${ZSUBS_HOURS:-3}" --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_subs.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"
F="$CASMI_RESULTS/zero/folds"
O="$CASMI_RESULTS/zero/subs${ZSUBS_OUT:+-$ZSUBS_OUT}"
P="${CASMI_CPUS:-16}"
mkdir -p "$O"
echo "[$(date -Is)] zero_subs on $(hostname): $P cores, cache $C, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZSUBS FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZSUBS FAILED: no data cache in $C on $(hostname): cluster/zero_enc.sh writes it (submit with --host the node of its log)"; exit 2; }
if [ -s "$O/subs.json" ] && [ "${ZSUBS_AGAIN:-0}" != 1 ]; then
  echo "ZSUBS the labels are already in $O (ZSUBS_AGAIN=1 to make them again):"
  cat "$O/subs.json"
  exit 0
fi
zero_env || { echo "ZSUBS FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 rehearsal: the first 2,000 molecules, to a folder of its own"
S="$O.rehearsal"
"$ZPY" -m casmi26.zero.subs --cache "$C" --folds "$F" --out "$S" --procs "$P" --limit 2000 \
  || { echo "ZSUBS FAILED: the rehearsal (nothing was written to $O)"; exit 1; }

echo "== 2 every molecule of the cache"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.subs --cache "$C" --folds "$F" --out "$O" --procs "$P" ${ZSUBS_LIMIT:+--limit $ZSUBS_LIMIT} \
  || { echo "ZSUBS FAILED: the labels"; exit 1; }
case "$S" in *".rehearsal") rm -rf "$S" ;; esac    # the rehearsal's own folder, so that nothing mistakes it for the labels
du -sh "$O"
ls -lh "$O"
echo "ZSUBS results: $O (an encoder reads them with --subs $O)"
echo "[$(date -Is)] zero_subs done"
