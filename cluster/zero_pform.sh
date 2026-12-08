#!/usr/bin/env bash
# The subformulas of the peaks (src/casmi26/zero/pform.py): for every molecule of the encoder's cache, the formula of
# the precursor chosen from its own spectra (the mass, then the formula whose pieces explain the most intensity), and
# every peak labelled with the piece of that formula that explains it. Nothing of the answer is read: the test's
# spectra are labelled the same way on Kaggle. The answer's formula is read only to say how often the choice is right.
# No GPU, no model.
#   needs  the encoder's data cache (cluster/zero_enc.sh wrote it on a node's scratch) and, for the simulated spectra,
#          the simulator's spectra next to it (simspec-s2a by default, ZPFORM_SIM=name for another)
#   gives  $CASMI_RESULTS/zero/pform: cache/, sim-fold/, sim-all/ (pf_peak.npy, pf_hit.npy, pf_row.npy, pform.json each);
#          the log's lines to read are ZPFORM. It lands on /work: copy it to the laptop and to Modal's volume, and the
#          encoder reads it with --pform DIR
# The cache lives on one node's scratch, so the job is queued on that node (the newest zenc log names it). It only
# reads the cache, which a training job may be reading at the same time; it writes nothing there.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_pform.sh --submit [--after JOBID]
# ZPFORM_HOST=node overrides the node; ZPFORM_OUT=name writes zero/pform-name; ZPFORM_SIM=name reads $W/simspec-name
# (none: no simulated spectra); ZPFORM_HOURS the job's wall time (default 4); ZPFORM_CPUS its cores (default 16).
# ZPFORM_AGAIN=1 labels again a folder that is already whole (by default the job stops and says it is there).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  node="${ZPFORM_HOST:-}"
  if [ -z "$node" ]; then
    line="$(grep -h "zero_enc on \|zero_ab on " "$CASMI_RESULTS"/logs/zenc.*.log "$CASMI_RESULTS"/logs/zab.*.log "$CASMI_RESULTS"/logs/zduo.*.log 2>/dev/null | tail -1)"
    [ -n "$line" ] && node="$(sed -E 's/.*zero_(enc|ab) on ([^ :]+):.*/\2/' <<<"$line")"
  fi
  node="${node%%.*}"
  [ -n "$node" ] || { echo "ZPFORM FAILED: no zenc or zab log says which node holds the encoder's cache: set ZPFORM_HOST=node"; exit 2; }
  echo "the encoder's cache is on $node: the labels are made there"
  keep=()
  for v in ZPFORM_OUT ZPFORM_SIM ZPFORM_AGAIN ZENC_WORK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zpform --host "$node" --cpus "${ZPFORM_CPUS:-16}" --mem 64 --hours "${ZPFORM_HOURS:-4}" --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_pform.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"
SIMNAME="${ZPFORM_SIM:-s2a}"
SIM=""; [ "$SIMNAME" = none ] || SIM="$W/simspec-$SIMNAME"
O="$CASMI_RESULTS/zero/pform${ZPFORM_OUT:+-$ZPFORM_OUT}"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] zero_pform on $(hostname): $P cores, cache $C, simulated spectra ${SIM:-none}, results $O"
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZPFORM FAILED: no data cache in $C on $(hostname): cluster/zero_enc.sh writes it (submit with --host the node of its log)"; exit 2; }
if [ -n "$SIM" ] && [ ! -s "$SIM/fold/rows.parquet" ] && [ ! -s "$SIM/all/rows.parquet" ]; then
  echo "ZPFORM FAILED: no simulated spectra in $SIM on $(hostname) (ZPFORM_SIM=name for $W/simspec-name, ZPFORM_SIM=none for none)"
  ls -d "$W"/simspec-* 2>/dev/null
  exit 2
fi
if [ -s "$O/cache/pform.json" ] && [ "${ZPFORM_AGAIN:-0}" != 1 ]; then
  echo "ZPFORM the labels are already in $O (ZPFORM_AGAIN=1 to make them again):"
  grep -h '"molecules"\|"right"\|"explained_by_intensity"' "$O"/*/pform.json
  exit 0
fi
zero_env || { echo "ZPFORM FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 rehearsal: the first 2,000 molecules of the cache, to a folder of its own (how often the formula is right, and the speed)"
S="$O.rehearsal"
"$ZPY" -m casmi26.zero.pform --cache "$C" --out "$S" --procs "$P" --limit 2000 \
  || { echo "ZPFORM FAILED: the rehearsal (nothing was written to $O)"; exit 1; }
rm -rf "$S"

echo "== 2 every molecule of the cache${SIM:+ and of the simulated spectra}"
mkdir -p "$O"
"$ZPY" -m casmi26.zero.pform --cache "$C" --out "$O" --procs "$P" ${SIM:+--sim "$SIM"} \
  || { echo "ZPFORM FAILED: the labels"; exit 1; }
du -sh "$O" "$O"/*
echo "ZPFORM results: $O (an encoder reads them with --pform $O; on Modal: --pform BUNDLE/pform)"
echo "[$(date -Is)] zero_pform done"
