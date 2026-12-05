#!/usr/bin/env bash
# The query's neighbours in the library, on the bench (src/casmi26/zero/specnb.py): for every panel molecule, the
# molecules of the training file whose spectra look like its query's when a group may have changed (the fragments that
# carry the group are moved by the difference of the precursors).
#   needs  the split (zero_prep.sh); the training spectra are cut here when the node has no cache of them yet
#   gives  $CASMI_RESULTS/zero/specnb: specnb_rows.parquet (mol, nb, own, sim, direct, n, shift), specnb.json; the log
#          ends with the lines to read (ZSPECNB): how alike the answer and its neighbours by spectrum are
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_specnb.sh --submit [--after JOBID]
# ZSPECNB_LIMIT=N panel molecules drawn at random (default 0: all of them), ZSPECNB_TOP=200 neighbours kept per molecule,
# ZSPECNB_MINUTES=N the minutes the neighbours may take (when they are over, the molecules done, a random draw, are
# written), ZSPECNB_CACHE: the folder of the training spectra, ZSPECNB_ARGS: more options of the module.
# cluster/zero_lane4.sh runs this script inside its own job when asked for the parents chosen with the spectrum
# (ZLANE4_SPEC=1) and the table is not there yet.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZSPECNB_LIMIT ZSPECNB_TOP ZSPECNB_MINUTES ZSPECNB_CACHE ZSPECNB_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zspecnb --cpus 28 --mem 64 --hours 4 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_specnb.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
F="$CASMI_RESULTS/zero/folds"; O="$CASMI_RESULTS/zero/specnb"
C="${ZSPECNB_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$O" "$C"
echo "[$(date -Is)] zero_specnb on $(hostname): $P cores, spectra $C, results $O"
[ -s "$comp/train.parquet" ] || { echo "ZSPECNB FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZSPECNB FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
zero_env || { echo "ZSPECNB FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZSPECNB FAILED: the spectra cache"; exit 1; }
echo "== 2 the neighbours by spectrum"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.specnb --cache "$C" --folds "$F" --out "$O" --procs "$P" --top "${ZSPECNB_TOP:-200}" --limit "${ZSPECNB_LIMIT:-0}" \
  ${ZSPECNB_MINUTES:+--minutes "$ZSPECNB_MINUTES"} ${ZSPECNB_ARGS:-} \
  || { echo "ZSPECNB FAILED: the neighbours (see the lines above)"; exit 1; }
ls -lh "$O"
echo "ZSPECNB results: $O"
echo "[$(date -Is)] zero_specnb done"
