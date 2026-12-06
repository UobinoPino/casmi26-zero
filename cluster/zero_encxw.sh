#!/usr/bin/env bash
# Several cross-fits of the encoder read as one, for the generators (casmi26.zero.encoder held): the list Kaggle sees
# is read by several encoders as one, so a generator should learn from the mistakes of the whole, not of one member.
# Each member is a recipe whose two halves cluster/zero_encx.sh trained (ZENC_RUN=name ZENC_ARGS=recipe): their fold
# copies are on this node's scratch. For every training molecule the two members' halves that never saw it are asked
# the same queries, their logits are averaged each by its scale (casmi26.zero.ensemble, as on Kaggle), and what the
# whole says is written as the conditions a generator is shown.
#   1 members      the ones of the list whose two halves are on the scratch; with fewer than ZENCXW_NEED (2) of them,
#                  the first missing one is trained here by cluster/zero_encx.sh (5 hours and a half), one at most
#   2 the whole    part 0 on GPU 0, part 1 on GPU 1, some minutes
#   3 results      $CASMI_RESULTS/zero/encx-NAME (NAME: ZENCXW_NAME, default whole): held_cond_0.npz, held_cond_1.npz
#                  (the files gen train --real reads), held_whole_0.json, held_whole_1.json, the logs; the lines to
#                  read (ZENC held whole) say what a condition holds for the held molecules, for each member alone,
#                  and for the panel as the encoders of Kaggle read it (ZENCXW_PANEL, default enc-ens6's)
#   bash cluster/zero_encxw.sh --submit [--after JOBID]
# ZENCXW_MEMBERS: name|recipe;name|recipe;... in the order they are wanted. The name base is the cross-fit without a
# name (zero/encx, 1 December): it is read when its halves are still there, never trained again here.
# ZENC_DEVICES names the GPUs to use when others fill some of the node's (ZENC_DEVICES=1: the second one only), here
# and in a training this job starts.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
name="${ZENCXW_NAME:-whole}"
spec="${ZENCXW_MEMBERS:-base|;x6e1b|--max-tokens 256 --pair 1;x6s1|--seed 1}"
need="${ZENCXW_NEED:-2}"
case "$need" in ''|*[!0-9]*|0|1) echo "ZENC FAILED: ZENCXW_NEED is the number of members wanted, 2 or more, not '$need'"; exit 2 ;; esac
case "$name" in ''|*[!A-Za-z0-9_]*) echo "ZENC FAILED: ZENCXW_NAME is a short name of letters and digits, not '$name'"; exit 2 ;; esac
IFS=';' read -ra items <<<"$spec"
names=(); recipes=()
for item in "${items[@]}"; do
  n="${item%%|*}"; n="${n//[[:space:]]/}"; a=""; [[ "$item" == *"|"* ]] && a="${item#*|}"
  [ -n "$n" ] || continue
  case "$n" in *[!A-Za-z0-9_]*) echo "ZENC FAILED: '$n' is not a member's name (ZENCXW_MEMBERS=\"name|recipe;name|recipe\")"; exit 2 ;; esac
  case " ${names[*]-} " in *" $n "*) echo "ZENC FAILED: the member $n comes twice"; exit 2 ;; esac
  names+=("$n"); recipes+=("$a")
done
[ "${#names[@]}" -ge "$need" ] || { echo "ZENC FAILED: $need members are wanted and ZENCXW_MEMBERS names ${#names[@]}"; exit 2; }

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=(); for v in ZENCXW_NAME ZENCXW_MEMBERS ZENCXW_NEED ZENCXW_PANEL ZENCXW_TRAIN ZENC_WORK ZENC_DRAWS ZENC_MINUTES ZENC_DEVICES; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  echo "the members ${names[*]} read as one encoder ($need at least), to $CASMI_RESULTS/zero/encx-$name"
  exec bash "$here/submit.sh" --name zencxw --host "${ZENCXW_HOST:-gpu01}" --gpus 2 --cpus 30 --mem 128 --hours "${ZENCXW_HOURS:-8}" --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_encxw.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
F="$CASMI_RESULTS/zero/folds"; R="$CASMI_RESULTS/zero/encx-$name"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"; O="$W/outx-whole-$name"
DRAWS="${ZENC_DRAWS:-4}"
panel="${ZENCXW_PANEL:-$CASMI_RESULTS/zero/enc-ens6/panel_pred_fold.npz}"
mkdir -p "$R" "$O" || { echo "ZENC FAILED: $R or $O cannot be written"; exit 1; }
echo "[$(date -Is)] zero_encxw on $(hostname): members ${names[*]}, $need at least, results $R, work $W"
[ -s "$F/molecules.parquet" ] || { echo "ZENC FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
folder() { [ "$1" = base ] && echo "$W/outx" || echo "$W/outx-$1"; }       # where cluster/zero_encx.sh leaves a member's halves
there() { local d k; d="$(folder "$1")"; for k in 0 1; do [ -s "$d/h$k/enc_fold.pt" ] && [ -s "$d/h$k/enc_fold.json" ] || return 1; done; }

echo "== 1 members"
have=(); trained=0
for i in "${!names[@]}"; do
  n="${names[$i]}"
  if there "$n"; then have+=("$n"); echo "member $n: its two halves are in $(folder "$n")"; continue; fi
  if [ "${#have[@]}" -ge "$need" ]; then echo "member $n: not on $(hostname), and not needed"; continue; fi
  if [ "$n" = base ]; then echo "member base: its halves of 1 December are no longer in $(folder base): another member takes its place"; continue; fi
  left=0; for j in "${!names[@]}"; do [ "$j" -gt "$i" ] && there "${names[$j]}" && left=$((left + 1)); done
  if [ $(( ${#have[@]} + left )) -ge "$need" ]; then echo "member $n: not on $(hostname), and not needed (others further on are)"; continue; fi
  if [ "$trained" -ge "${ZENCXW_TRAIN:-1}" ]; then echo "member $n: not on $(hostname), and this job trains ${ZENCXW_TRAIN:-1} member at most"; continue; fi
  echo "member $n: not on $(hostname): its two halves are trained here (cluster/zero_encx.sh, recipe: ${recipes[$i]:-the default})"
  ZENC_RUN="$n" ZENC_ARGS="${recipes[$i]}" bash "$here/zero_encx.sh"; rc=$?
  trained=$((trained + 1))
  echo "[$(date -Is)] back in zero_encxw: the training of $n ended with exit $rc"
  there "$n" && have+=("$n") || echo "ZENC warning: the member $n has not left its two halves in $(folder "$n")"
done
if [ "${#have[@]}" -lt "$need" ]; then
  echo "ZENC FAILED: ${#have[@]} of the $need members wanted have their two halves on $(hostname) (${have[*]:-none}; looked in $W for: ${names[*]}). Train one more with: bash cluster/submit.sh --name zencx --host gpu01 --gpus 2 --cpus 30 --mem 128 --hours 8 --no-stage -- env ZENC_RUN=NAME \"ZENC_ARGS=RECIPE\" bash cluster/zero_encx.sh  and launch this again"
  exit 1
fi
[ -s "$C/known_fp.npy" ] || { echo "ZENC FAILED: the data cache $C is not on $(hostname): cluster/zero_encx.sh builds it"; exit 1; }

echo "== 2 the whole: ${have[*]} read as one encoder, $DRAWS conditions for every held molecule"
zero_env || { echo "ZENC FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
dev=(); gpus=2; devs=(${ZENC_DEVICES:-0 1})
for d in "${devs[@]}"; do case "$d" in ''|*[!0-9]*) echo "ZENC FAILED: ZENC_DEVICES names GPUs by number (ZENC_DEVICES=1), not '$d'"; exit 2 ;; esac; done
if [ "${ZENC_CPU:-0}" = 1 ]; then dev=(--device cpu); [ -n "${ZENC_DEVICES:-}" ] && gpus="${#devs[@]}"
else
  gpus="$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')"
  [ "${gpus:-0}" -ge 1 ] || { echo "ZENC FAILED: torch sees no GPU on $(hostname)"; exit 1; }
  [ -n "${ZENC_DEVICES:-}" ] && gpus="${#devs[@]}"
  [ "$gpus" -ge 2 ] || devs=("${devs[0]}")
  for d in "${devs[@]:0:2}"; do
    "$ZPY" -c 'import sys, torch; f, t = torch.cuda.mem_get_info(int(sys.argv[1])); print(f"GPU {sys.argv[1]}: {f / 2**30:.1f} GB free of {t / 2**30:.1f}")' "$d" || { echo "ZENC FAILED: GPU $d cannot be read on $(hostname)"; exit 1; }
  done
fi
[ -s "$panel" ] && echo "the panel as Kaggle's encoders read it: $panel" || { echo "ZENC warning: no $panel: the lines say nothing of the panel"; panel=""; }
export OMP_NUM_THREADS=$(( ${CASMI_CPUS:-16} / 2 > 0 ? ${CASMI_CPUS:-16} / 2 : 1 ))
part() {   # gpu part
  local g="$1" k="$2" n dirs=()
  for n in "${have[@]}"; do dirs+=("$(folder "$n")/h$k"); done
  CUDA_VISIBLE_DEVICES="$([ "${ZENC_CPU:-0}" = 1 ] && echo "" || echo "$g")" "$ZPY" -m casmi26.zero.encoder held --cache "$C" --folds "$F" --hold "$k/2" \
    --members "${dirs[@]}" --out "$O" --draws "$DRAWS" ${panel:+--panel-pred "$panel"} ${dev[@]+"${dev[@]}"}
}
rm -f "$O"/held_cond_?.npz "$O"/held_whole_?.json
if [ "${gpus:-0}" -ge 2 ]; then
  part "${devs[0]}" 0 > "$R/held_0.log" 2>&1 & p1=$!
  part "${devs[1]}" 1 > "$R/held_1.log" 2>&1 & p2=$!
  wait "$p1"; r1=$?; wait "$p2"; r2=$?
else
  part "${devs[0]}" 0 > "$R/held_0.log" 2>&1; r1=$?
  part "${devs[0]}" 1 > "$R/held_1.log" 2>&1; r2=$?
fi

echo "== 3 results"
[ "$r1" = 0 ] || { tail -25 "$R/held_0.log"; echo "ZENC FAILED: part 0 (exit $r1, log $R/held_0.log)"; }
[ "$r2" = 0 ] || { tail -25 "$R/held_1.log"; echo "ZENC FAILED: part 1 (exit $r2, log $R/held_1.log)"; }
[ "$r1" = 0 ] && [ "$r2" = 0 ] || exit 1
for k in 0 1; do
  for f in "held_cond_$k.npz" "held_whole_$k.json"; do
    cp "$O/$f" "$R/$f.tmp" && mv "$R/$f.tmp" "$R/$f" || { rm -f "$R/$f.tmp"; echo "ZENC FAILED: $f did not fit in $R (quota -s): it stays in $O on $(hostname)"; exit 1; }
  done
  grep -h "^ZENC" "$R/held_$k.log"
done
ls -lh "$R"
echo "ZENC results: $R/held_cond_0.npz and held_cond_1.npz, of the members ${have[*]}"
echo "[$(date -Is)] zero_encxw done"
