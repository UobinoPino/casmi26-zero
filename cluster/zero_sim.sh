#!/usr/bin/env bash
# The simulator S of the new pipeline (src/casmi26/zero/sim.py), trained from scratch: a network over the molecule's
# graph that predicts how the intensity of a spectrum is shared among the pieces of the structure (frag.py cuts them),
# given the adduct, the collision energy and the instrument. It learns from the training file alone, each molecule's
# own structure against its measured spectra; as a judge it gives every candidate the cosine between the spectrum it
# would give and the measured ones (the column s of the evidence table).
#   one job on a GPU node:
#     1 the training spectra: the encoder's cache when this node has it (read only), else read again
#     2 a rehearsal on 400 molecules, on the GPU, both copies for half a minute each with the real model: a mistake
#       that would show after hours shows now
#     3 every molecule's structure cut once, with the atoms of every piece (a few minutes; kept on the node's scratch)
#     4 the two copies. `fold` never meets the panel nor its margin, trains for ZSIM_MINUTES (default 150) and keeps
#       the step with the best cosine on the margin's molecules; `all` trains on everything, the model for Kaggle.
#       With two GPUs they train side by side (the all copy keeps a checkpoint every 10 minutes and the one nearest to
#       the fold copy's choice is taken); with one, the all copy follows for as many steps as the fold copy kept
#   gives  $CASMI_RESULTS/zero/sim: sim_fold.pt, sim_fold.json, sim_all.pt, fold.log, all.log; the log ends with the
#          lines to read (ZSIM)
# With the hard negatives of the judge's job ($CASMI_RESULTS/zero/judge/mine) every check also says how often the fold
# copy puts a margin molecule's own structure before them, next to the fragments' fixed column.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_sim.sh --submit [--after JOBID]
# Phase 1 reads the simulator by itself when it finds it: bash cluster/zero_rank.sh --submit --after <this job>
# ZSIM_ARGS="--layers 4 --d 256 ..." changes the model (python -m casmi26.zero.sim train -h); ZSIM_GPUS=1 trains the
# copies one after the other on one GPU; ZSIM_HOURS the job's wall time (default 7). ZSIM_ONLY=all trains the all copy
# alone, for the steps the fold copy of $CASMI_RESULTS/zero/sim chose (when a job gave the fold copy and lost the other).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=(); for v in ZSIM_ARGS ZSIM_MINUTES ZSIM_GPUS ZSIM_REHEARSAL ZSIM_CPU ZSIM_SIDE ZSIM_WORK ZSIM_ONLY ZSIM_KEEP; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  g="${ZSIM_GPUS:-2}"; [ "${ZSIM_ONLY:-}" = all ] && g=1
  exec bash "$here/submit.sh" --name zsim --host "${ZSIM_HOST:-gpu01}" --gpus "$g" --cpus $(( g > 1 ? 28 : 14 )) --mem $(( g > 1 ? 96 : 56 )) \
    --hours "${ZSIM_HOURS:-7}" --no-stage "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_sim.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
F="$CASMI_RESULTS/zero/folds"; J="$CASMI_RESULTS/zero/sim"; M="$CASMI_RESULTS/zero/judge/mine"
W="${ZSIM_WORK:-/scratch_local/$USER/zero-sim}"
P="${CASMI_CPUS:-16}"; MIN="${ZSIM_MINUTES:-150}"
comp="$CASMI_MASTER/competition"
mkdir -p "$J" "$W"
echo "[$(date -Is)] zero_sim on $(hostname): $P cores, $MIN minutes per copy, results $J, work $W"
[ -s "$F/molecules.parquet" ] || { echo "ZSIM FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
zero_env || { echo "ZSIM FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
gpus="${ZSIM_GPUS:-$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')}"
seen="$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')"
[ "${gpus:-0}" -le "${seen:-0}" ] || gpus="$seen"
dev=cuda
if [ "${gpus:-0}" -lt 1 ]; then
  [ "${ZSIM_CPU:-0}" = 1 ] || { echo "ZSIM FAILED: torch sees no GPU on $(hostname)"; exit 1; }
  dev=cpu; gpus=1
fi
side=1; [ "$gpus" -ge 2 ] && side=2
[ "$dev" = cpu ] && [ "${ZSIM_SIDE:-1}" = 2 ] && side=2   # rehearsals without a GPU: the two copies side by side all the same
only="${ZSIM_ONLY:-}"
case "$only" in ""|all) ;; *) echo "ZSIM FAILED: ZSIM_ONLY is 'all' or nothing, not '$only'"; exit 2 ;; esac
[ "$only" = all ] && side=1
WK=$(( (P - 2 * side) / side )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
neg=(); [ -s "$M/neg.parquet" ] && neg=(--neg "$M")
[ "${#neg[@]}" -gt 0 ] && echo "hard negatives for the checks: $M" || echo "no hard negatives in $M (cluster/zero_judge.sh mines them): the checks say the cosine only"

echo "== 1 the training spectra"
C="/scratch_local/$USER/zero-enc/cache"   # read only: a training job may be reading it too
if [ ! -s "$C/meta.json" ] || [ ! -s "$C/rows.parquet" ]; then
  C="$W/cache"; mkdir -p "$C"
  echo "no encoder's cache on $(hostname): the spectra are read again into $C"
  [ -s "$comp/train.parquet" ] || { echo "ZSIM FAILED: no train.parquet in $comp"; exit 2; }
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZSIM FAILED: the spectra cache"; exit 1; }
fi
echo "spectra: $C"
export OMP_NUM_THREADS=2
[ "$dev" = cpu ] && export OMP_NUM_THREADS="$P"

train() {   # gpu, copy, out, then the arguments of casmi26.zero.sim train
  local gpu="$1" copy="$2" out="$3"; shift 3
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" "$ZPY" -m casmi26.zero.sim train --cache "$C" --folds "$F" --out "$out" --copy "$copy" --device "$dev" "$@" ${ZSIM_ARGS:-}
}

echo "== 2 rehearsal"
if [ "${ZSIM_REHEARSAL:-1}" = 1 ] && [ -z "$only" ]; then
  S="$W/rehearsal"; mkdir -p "$S"
  { train 0 fold "$S" --structs "$S/structs" --limit 400 --minutes 0.5 --workers 2 --eval-minutes 0.2 --select 100 --rank-select 30 ${neg[@]+"${neg[@]}"} \
      && train "$(( side - 1 ))" all "$S/all" --structs "$S/structs" --limit 400 --minutes 0.3 --workers 2 --keep-every 0.1 \
      && "$ZPY" -m casmi26.zero.sim pick --fold "$S/sim_fold.json" --from "$S/all" --out "$S/all/sim_all_picked.pt" \
      && train 0 all "$S" --structs "$S/structs" --limit 400 --workers 2; } > "$J/rehearsal.log" 2>&1
  rc=$?
  { grep -E "^ZSIM (structures|copy|the margin)" "$J/rehearsal.log"; grep -E "^\[zsim.*(steps/s|parameters)" "$J/rehearsal.log" | tail -2; } | cut -c1-260
  [ "$rc" = 0 ] || { tail -40 "$J/rehearsal.log"; echo "ZSIM FAILED: the rehearsal (nothing was trained; whole output in $J/rehearsal.log)"; exit 1; }
  echo "rehearsal: the structures, the fold copy, the all copy next to it and after it, and the choice went from the first step to the last file"
else
  echo "no rehearsal"
fi

echo "== 3 the structures"
"$ZPY" -m casmi26.zero.sim structures --folds "$F" --out "$W/structs" --procs "$P" || { echo "ZSIM FAILED: the structures"; exit 1; }

O="$W/out"; A="$W/all"; mkdir -p "$O" "$A"
put() { cp "$1" "$J/$2.tmp" && mv "$J/$2.tmp" "$J/$2" || { rm -f "$J/$2.tmp"; echo "ZSIM FAILED: $2 did not fit in $J ($(df -h "$J" | tail -1 | awk '{print $4}') free): it stays in $(dirname "$1") on $(hostname)"; exit 1; }; }
if [ "$only" = all ]; then
  echo "== 4 training: the all copy alone, $WK workers (follow with: tail -2 $J/all.log)"
  [ -s "$J/sim_fold.json" ] || { echo "ZSIM FAILED: ZSIM_ONLY=all needs the fold copy's choice, and there is no sim_fold.json in $J"; exit 2; }
  cp "$J/sim_fold.json" "$O/sim_fold.json" || { echo "ZSIM FAILED: $O cannot be written"; exit 1; }
  train 0 all "$O" --structs "$W/structs" --workers "$WK" > "$J/all.log" 2>&1 || { tail -30 "$J/all.log"; echo "ZSIM FAILED: the all copy (log $J/all.log)"; exit 1; }
  echo "== 5 results"
  grep -E "^ZSIM|copy all:" "$J/all.log" | cut -c1-260
  put "$O/sim_all.pt" sim_all.pt
  ls -lh "$J"
  echo "ZSIM results: $J"
  echo "ZSIM next: bash cluster/zero_pack.sh --submit   (the pack takes $J/sim_all.pt when the rankers read the simulator)"
  echo "[$(date -Is)] zero_sim done"
  exit 0
fi

echo "== 4 training: $MIN minutes per copy, $WK workers each (follow with: tail -2 $J/fold.log)"
( k=0; while sleep 60; do   # every half hour, where the copies are, in this log too
    k=$((k + 1)); [ $((k % ${ZSIM_BEAT:-30})) = 0 ] || continue
    echo "[$(date -Is)] fold: $(grep -E 'check, step|steps/s' "$J/fold.log" 2>/dev/null | tail -1 | cut -c1-200) | all: $(grep -E 'steps/s' "$J/all.log" 2>/dev/null | tail -1 | cut -c1-90)"
  done ) &
beat=$!; disown "$beat" 2>/dev/null   # not a job of this shell any more: stopping it leaves no line in the log
stop_beat() { kill "$beat" 2>/dev/null; }
if [ "$side" = 2 ]; then
  train 0 fold "$O" --structs "$W/structs" --minutes "$MIN" --workers "$WK" ${neg[@]+"${neg[@]}"} > "$J/fold.log" 2>&1 & p_fold=$!
  train 1 all "$A" --structs "$W/structs" --minutes "$MIN" --workers "$WK" --keep-every "${ZSIM_KEEP:-10}" > "$J/all.log" 2>&1 & p_all=$!
  wait "$p_fold"; rc_fold=$?
  if [ "$rc_fold" != 0 ]; then   # the bench needs this copy: without it the other is not worth its hours
    pkill -P "$p_all" 2>/dev/null; kill "$p_all" 2>/dev/null; wait "$p_all" 2>/dev/null; stop_beat
    tail -30 "$J/fold.log"; echo "ZSIM FAILED: the fold copy (exit $rc_fold, log $J/fold.log); the all copy was stopped"; exit 1
  fi
  wait "$p_all"; rc_all=$?
  stop_beat
  [ "$rc_all" = 0 ] || { tail -30 "$J/all.log"; echo "ZSIM FAILED: the all copy (exit $rc_all, log $J/all.log); the fold copy is in $O"; }
else
  [ "$dev" = cpu ] || echo "one GPU: the all copy follows the fold copy"
  train 0 fold "$O" --structs "$W/structs" --minutes "$MIN" --workers "$WK" ${neg[@]+"${neg[@]}"} > "$J/fold.log" 2>&1; rc_fold=$?
  [ "$rc_fold" = 0 ] || { stop_beat; tail -30 "$J/fold.log"; echo "ZSIM FAILED: the fold copy (exit $rc_fold, log $J/fold.log)"; exit 1; }
  train 0 all "$O" --structs "$W/structs" --workers "$WK" > "$J/all.log" 2>&1; rc_all=$?
  stop_beat
  [ "$rc_all" = 0 ] || { tail -30 "$J/all.log"; echo "ZSIM FAILED: the all copy (exit $rc_all, log $J/all.log); the fold copy is in $O"; }
fi

echo "== 5 results"
grep -E "^\[zsim.*(parameters|copy fold on|as a judge:)" "$J/fold.log" | cut -c1-260
grep -E "^ZSIM" "$J/fold.log"
put "$O/sim_fold.pt" sim_fold.pt
put "$O/sim_fold.json" sim_fold.json
if [ "$rc_all" = 0 ]; then
  if [ "$side" = 2 ]; then
    "$ZPY" -m casmi26.zero.sim pick --fold "$O/sim_fold.json" --from "$A" --out "$A/sim_all_picked.pt" || { echo "ZSIM FAILED: the choice of the all copy's checkpoint"; exit 1; }
    put "$A/sim_all_picked.pt" sim_all.pt
  else
    grep -E "^ZSIM" "$J/all.log"
    put "$O/sim_all.pt" sim_all.pt
  fi
fi
ls -lh "$J"
echo "ZSIM results: $J"
[ "$rc_all" = 0 ] || { echo "ZSIM: the bench can read the fold copy; the pack needs sim_all.pt: ZSIM_ONLY=all bash cluster/zero_sim.sh --submit trains it alone"; exit 1; }
echo "ZSIM next: bash cluster/zero_rank.sh --submit   (Phase 1 again: it finds $J/sim_fold.pt by itself)"
echo "[$(date -Is)] zero_sim done"
