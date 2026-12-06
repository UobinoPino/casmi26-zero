#!/usr/bin/env bash
# The simulator specialised on the query's neighbours (src/casmi26/zero/sadapt.py), measured: on the margin's molecules
# with their hard negatives, the very judge the simulator's training reports, S as it is against S whose last layers
# took a few steps on the measured spectra of the training molecules most like the query's first candidates. Nothing
# is trained for good and nothing the other jobs read is changed. On the CPU queue, no GPU.
#   needs  the split (zero_prep.sh), the training file, the judge's mining (zero/judge/mine/neg.parquet) and the fold
#          copy of the simulator (zero/sim-NAME/sim_fold.pt, NAME from ZSAD_SIM, default s3)
#   gives  $CASMI_RESULTS/zero/sadapt-NAME/sadapt.json and sadapt_queries.parquet; the log ends with the lines to read
#          (ZSADAPT)
# It reads the training spectra from the library's cache on the node's scratch (the one of zero_rank.sh, built there
# once per split; built here when the node has none) and cuts the training file's structures once on the same scratch
# (a quarter of an hour the first time). Then about half an hour on 28 cores.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_sadapt.sh --submit
# ZSAD_SIM=s3l another simulator; ZSAD_ARGS="--steps 10 --lr 1e-3 --k 32" other settings (python -m casmi26.zero.sadapt -h);
# ZSAD_LIMIT=100 a part of the judge's molecules; ZSAD_HOURS the job's wall time (default 6).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node="$(grep -h "zero_rank on " "$CASMI_RESULTS"/logs/zrank.*.log 2>/dev/null | tail -1 | sed -E 's/.*zero_rank on ([^ :]+):.*/\1/')"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "Phase 1 ran on $node: the measure is queued there, where the spectra's cache is"; }
  for v in ZSAD_SIM ZSAD_ARGS ZSAD_LIMIT ZSAD_CACHE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zsadapt --cpus 28 --mem 64 --hours "${ZSAD_HOURS:-6}" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_sadapt.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
NAME="${ZSAD_SIM:-s3}"
case "$NAME" in *[!A-Za-z0-9_]*|"") echo "ZSADAPT FAILED: ZSAD_SIM is the name of a simulator (zero/sim-NAME), not '$NAME'"; exit 2 ;; esac
F="$CASMI_RESULTS/zero/folds"; M="$CASMI_RESULTS/zero/judge/mine"; S="$CASMI_RESULTS/zero/sim-$NAME"; O="$CASMI_RESULTS/zero/sadapt-$NAME"
C="${ZSAD_CACHE:-/scratch_local/$USER/zero-lib/cache}"; W="/scratch_local/$USER/zero-sadapt"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$O" "$C" "$W"
echo "[$(date -Is)] zero_sadapt on $(hostname): $P cores, simulator $S, results $O, spectra $C"
[ -s "$comp/train.parquet" ] || { echo "ZSADAPT FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZSADAPT FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$M/neg.parquet" ] || { echo "ZSADAPT FAILED: no mined negatives in $M (cluster/zero_judge.sh makes them)"; exit 2; }
[ -s "$S/sim_fold.pt" ] || { echo "ZSADAPT FAILED: no fold copy of the simulator $NAME in $S"; exit 2; }
zero_env || { echo "ZSADAPT FAILED: the environment could not be built on $(hostname)"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZSADAPT FAILED: the spectra cache"; exit 1; }
echo "== 2 S as it is and S specialised on the neighbours, on the judge's molecules"
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.sadapt --cache "$C" --folds "$F" --neg "$M" --ckpt "$S/sim_fold.pt" --structs "$W/structs" --out "$O" --procs "$P" \
  ${ZSAD_LIMIT:+--limit "$ZSAD_LIMIT"} ${ZSAD_ARGS:-} || { echo "ZSADAPT FAILED: the measure (above)"; exit 1; }
echo "[$(date -Is)] zero_sadapt done"
