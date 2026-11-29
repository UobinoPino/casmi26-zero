#!/usr/bin/env bash
# The all copy of runs that have only their fold copy (the experiments of cluster/zero_ab.sh): the model Kaggle reads
# of a run, trained on every molecule with the run's own model and seed, one run per GPU. Worth its hours only for a
# run that goes to Kaggle, alone or among several encoders read as one (cluster/zero_ens.sh).
#   needs  on this node, the data cache cluster/zero_enc.sh wrote (it is not rebuilt: the copy must read what the fold
#          copy read); each run's fold copy in $CASMI_RESULTS/zero/enc-NAME (enc_fold.json: the model, the seed, the
#          step the fold copy chose)
#   gives  $CASMI_RESULTS/zero/enc-NAME/enc_all.pt, the all copy's checkpoint nearest to the step the fold copy chose
#          (enc_all.json and all.log beside it); the log ends with the lines to read (ZALL)
# From the login node (every option after --submit goes to submit.sh):
#   ZALL_RUNS="s1 k128" bash cluster/zero_all.sh --submit [--after JOBID]
# One or two runs per job. ZALL_MINUTES: minutes per run (default 300, the base run's and zero_ab.sh's: give what the
# fold copies were given, because the learning rate follows the minutes); ZALL_HOST: the node (default gpu01).
# Then cluster/zero_ens.sh again: it puts the new copies in the whole's enc_all.pt, and cluster/zero_pack.sh packs it.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  [ -n "${ZALL_RUNS:-}" ] || { echo 'set the runs: ZALL_RUNS="s1 k128" bash cluster/zero_all.sh --submit'; exit 2; }
  keep=(); for v in ZALL_RUNS ZALL_MINUTES ZALL_REHEARSAL ZENC_WORK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zall --host "${ZALL_HOST:-gpu01}" --gpus 2 --cpus 30 --mem 128 --hours 8 --no-stage "$@" -- \
    env "${keep[@]}" bash cluster/zero_all.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"
MIN="${ZALL_MINUTES:-300}"; P="${CASMI_CPUS:-16}"
names=()
for r in ${ZALL_RUNS:-}; do
  [[ "$r" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZALL FAILED: '$r' is not a run name (the NAME of zero/enc-NAME)"; exit 2; }
  [ "$r" != base ] || { echo "ZALL FAILED: base is the run of cluster/zero_enc.sh, which trains its all copy itself"; exit 2; }
  case " ${names[*]:-} " in *" $r "*) echo "ZALL FAILED: the run $r is named twice in ZALL_RUNS"; exit 2 ;; esac
  names+=("$r")
done
n="${#names[@]}"
[ "$n" -ge 1 ] || { echo 'ZALL FAILED: nothing to run: ZALL_RUNS="s1 k128"'; exit 2; }
[ "$n" -le 2 ] || { echo "ZALL FAILED: two runs at most per job, one per GPU: queue the others in a second job (--after this one)"; exit 2; }
echo "[$(date -Is)] zero_all on $(hostname): $P cores, $MIN minutes per run, cache $C, runs ${names[*]}"
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZALL FAILED: no data cache in $C on $(hostname): it is written by cluster/zero_enc.sh (the job must run on its node)"; exit 2; }

zero_env || { echo "ZALL FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
gpus="${ZENC_GPUS:-$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')}"
[ "${gpus:-0}" -ge 1 ] || [ "${ZENC_CPU:-0}" = 1 ] || { echo "ZALL FAILED: torch sees no GPU on $(hostname)"; exit 1; }

args=()
for i in "${!names[@]}"; do   # each run's own model and seed, read from its fold copy
  name="${names[$i]}"; R="$CASMI_RESULTS/zero/enc-$name"; O="$W/out-$name"
  [ -s "$R/enc_fold.json" ] && [ -s "$R/enc_fold.pt" ] || { echo "ZALL FAILED: no fold copy of the run $name in $R (ls $CASMI_RESULTS/zero | grep enc)"; exit 2; }
  arg="$("$ZPY" - "$R/enc_fold.json" <<'PY'
import json
import sys
from dataclasses import asdict

from casmi26.zero.encoder import Config

res = json.load(open(sys.argv[1]))
if "ensemble" in res or "cfg" not in res:
    sys.exit("it is not one run of the encoder (several encoders read as one have no copy to train)")
flags = {"d": "d", "layers": "layers", "heads": "heads", "ff": "ff", "batch": "batch", "lr": "lr", "k-known": "k_known", "k-bank": "k_bank",
         "warmup": "warmup", "max-tokens": "max_tokens"}
cfg = res["cfg"]
other = {k: (cfg.get(k), v) for k, v in asdict(Config(**{key: cfg[key] for key in flags.values()})).items() if cfg.get(k) != v}
if other:
    sys.exit(f"its fold copy was trained with options this script does not pass (field: then, now): {other}. A run of cluster/zero_duo.sh "
             f"gets its all copy from that script: the same command again trains only what is missing")
print(" ".join(f"--{flag} {cfg[key]}" for flag, key in flags.items()), "--seed", int(res.get("seed") or 0))
PY
)" || { echo "ZALL FAILED: the run $name: $R/enc_fold.json does not say how to train its all copy (see the line above)"; exit 2; }
  [ ! -s "$R/enc_all.pt" ] || { echo "ZALL FAILED: the run $name has its all copy already ($R/enc_all.pt): take it out of ZALL_RUNS"; exit 2; }
  args+=("$arg")
  mkdir -p "$O"
  cp "$R/enc_fold.json" "$O/enc_fold.json" || { echo "ZALL FAILED: $O cannot be written"; exit 1; }   # `pick` reads there the step the fold copy chose
  echo "run $name: all copy with $arg (the fold copy chose step $("$ZPY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("best_step"))' "$R/enc_fold.json"))"
done

side=1; [ "${gpus:-0}" -ge 2 ] && [ "$n" -ge 2 ] && side=2
WK=$(( (P - 4) / side )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
export OMP_NUM_THREADS=2
train() {   # gpu minutes out arguments...
  local gpu="$1" minutes="$2" out="$3"; shift 3
  CUDA_VISIBLE_DEVICES="$gpu" "$ZPY" -m casmi26.zero.encoder train --cache "$C" --out "$out" --copy all --minutes "$minutes" \
    --workers "$WK" "$@"
}

echo "== 1 rehearsal"   # a model too large for the GPU or a cache that changed shows now, not at the end of the night
if [ "${ZALL_REHEARSAL:-1}" = 1 ]; then
  for i in "${!names[@]}"; do
    S="$W/rehearsal-all"; R="$CASMI_RESULTS/zero/enc-${names[$i]}"; mkdir -p "$S"
    # shellcheck disable=SC2086
    { train 0 "${ZALL_REHEARSAL_MINUTES:-0.8}" "$S" --eval-minutes 0.3 ${args[$i]} && "$ZPY" -m casmi26.zero.encoder pick --out "$S"; } > "$R/rehearsal_all.log" 2>&1
    rc=$?
    grep -E "^\[zenc.*(steps/s|parameters)" "$R/rehearsal_all.log" | tail -2
    [ "$rc" = 0 ] || { tail -40 "$R/rehearsal_all.log"; echo "ZALL FAILED: the rehearsal of ${names[$i]} (nothing was trained; whole output in $R/rehearsal_all.log)"; exit 1; }
  done
  echo "rehearsal: every run went from the first step to the last file"
fi

echo "== 2 training: $MIN minutes per run, $WK workers each (follow with: tail -2 $CASMI_RESULTS/zero/enc-${names[0]}/all.log)"
( k=0; while sleep 60; do   # every half hour, where the runs are, in this log too
    k=$((k + 1)); [ $((k % 30)) = 0 ] || continue
    line="[$(date -Is)]"
    for name in "${names[@]}"; do line="$line $name: $(tail -1 "$CASMI_RESULTS/zero/enc-$name/all.log" 2>/dev/null | cut -c1-120) |"; done
    echo "$line"
  done ) &
beat=$!
rcs=()
if [ "$side" = 2 ]; then
  pids=()
  for i in 0 1; do
    # shellcheck disable=SC2086
    train "$i" "$MIN" "$W/out-${names[$i]}" ${args[$i]} > "$CASMI_RESULTS/zero/enc-${names[$i]}/all.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; rcs+=($?); done
else
  [ "$n" -lt 2 ] || echo "one device only: the runs go one after the other"
  for i in "${!names[@]}"; do
    # shellcheck disable=SC2086
    train 0 "$MIN" "$W/out-${names[$i]}" ${args[$i]} > "$CASMI_RESULTS/zero/enc-${names[$i]}/all.log" 2>&1; rcs+=($?)
  done
fi
pkill -P "$beat" 2>/dev/null; kill "$beat" 2>/dev/null; wait "$beat" 2>/dev/null

echo "== 3 results"
bad=0; done_runs=()
for i in "${!names[@]}"; do
  name="${names[$i]}"; O="$W/out-$name"; R="$CASMI_RESULTS/zero/enc-$name"
  [ "${rcs[$i]}" = 0 ] || { bad=1; tail -25 "$R/all.log"; echo "ZALL FAILED: run $name (exit ${rcs[$i]}, log $R/all.log)"; continue; }
  "$ZPY" -m casmi26.zero.encoder pick --out "$O"
  [ -s "$O/enc_all.pt" ] || { bad=1; echo "ZALL FAILED: run $name: no checkpoint of the all copy in $O (log $R/all.log)"; continue; }
  ok=1
  for f in enc_all.pt enc_all.json; do
    cp "$O/$f" "$R/$f.tmp" && mv "$R/$f.tmp" "$R/$f" || { rm -f "$R/$f.tmp"; ok=0; echo "ZALL FAILED: $f of $name did not fit in $R: it stays in $O on $(hostname)"; }
  done
  [ "$ok" = 1 ] || { bad=1; continue; }
  done_runs+=("$name")
  echo "ZALL run $name: $(tail -1 "$R/all.log" | cut -c1-140)"
done
echo "ZALL all copies written: ${done_runs[*]:-none} (in $CASMI_RESULTS/zero/enc-NAME/enc_all.pt; every checkpoint stays in $W/out-NAME on $(hostname))"
[ "${#done_runs[@]}" -ge 1 ] && echo "ZALL next: cluster/zero_ens.sh again with the same ZENS_RUNS (it takes the new copies for Kaggle), then ZENC_RUN=ens bash cluster/zero_pack.sh --submit"
[ "$bad" = 0 ] || exit 1
echo "[$(date -Is)] zero_all done"
