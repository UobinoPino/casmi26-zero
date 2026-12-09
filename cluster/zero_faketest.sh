#!/usr/bin/env bash
# A stand-in for the hidden test (src/casmi26/zero/faketest.py): 400 timsTOF molecules of the panel, every gold one and then silver (never the sealed
# fold), written as the competition's files, with train.parquet stripped of their spectra. Uploaded to Kaggle as a
# private dataset, it lets a public notebook (or ours) run every stage on 400 molecules and be timed, with no
# submission spent. No GPU, no model: it reads $CASMI_MASTER/competition and $CASMI_RESULTS/zero/folds.
#   gives  $CASMI_RESULTS/zero/faketest<N> (the dataset: test.parquet, train.parquet, sample_submission.csv,
#          casmi-faketest.txt, dataset-metadata.json) and faketest<N>-truth.csv beside it (the answers: never upload)
# From the login node (every option after --submit goes to submit.sh):
#   ZFAKE_OWNER=kaggle-user bash cluster/zero_faketest.sh --submit
# ZFAKE_N molecules (default 400), ZFAKE_SEED the draw (default 0), ZFAKE_KEEP=1 keeps their spectra in train.parquet.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZFAKE_OWNER ZFAKE_N ZFAKE_SEED ZFAKE_KEEP; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zfake --cpus 4 --mem 48 --hours 2 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_faketest.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
N="${ZFAKE_N:-400}"
O="$CASMI_RESULTS/zero/faketest$N${ZFAKE_SEED:+-s$ZFAKE_SEED}"
echo "[$(date -Is)] zero_faketest on $(hostname): $N molecules, results $O"
[ -s "$CASMI_RESULTS/zero/folds/molecules.parquet" ] || { echo "ZFAKE FAILED: no split in $CASMI_RESULTS/zero/folds"; exit 2; }
[ -e "$O" ] && { echo "ZFAKE FAILED: $O is already there (delete it, or ZFAKE_SEED=1 for another draw)"; exit 2; }
zero_env || { echo "ZFAKE FAILED: the environment could not be built on $(hostname)"; exit 1; }
args=(build --comp "$CASMI_MASTER/competition" --folds "$CASMI_RESULTS/zero/folds" --out "$O" --n "$N" --seed "${ZFAKE_SEED:-0}")
[ -n "${ZFAKE_OWNER:-}" ] && args+=(--owner "$ZFAKE_OWNER")
[ "${ZFAKE_KEEP:-0}" = 1 ] && args+=(--keep-train)
"$ZPY" -m casmi26.zero.faketest "${args[@]}" || { echo "ZFAKE FAILED: see above"; exit 1; }
ls -la "$O"
echo "ZFAKE done: $O"
