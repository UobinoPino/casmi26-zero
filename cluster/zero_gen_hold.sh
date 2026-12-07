#!/usr/bin/env bash
# What holding G's beam to the query's mass is worth (casmi26.zero.massbeam), and what writing a molecule from several
# readings of its query is worth (casmi26.zero.lane5 --conds), on the panel, before a kernel uses either. The margin
# test of casmi26.zero.gen on the same molecules with the same weights: the beam free, the beam held, and the beam held
# from the bits of each encoder of the pack alone; then the encoder's order of each and of every condition together
# (casmi26.zero.lane5 measure: what the kernel's --rerank reads). A measurement: no weights and no list for Kaggle
# change. One job on one GPU of gpu01:
#   bash cluster/zero_gen_hold.sh --submit
#   needs  zero/gen-RUN/gen.pt (the weights before the tuning on the whole panel: the panel's structures were kept out
#          of their training, so the test reads structures they never saw) and the encoder run they were trained
#          with (zero/enc-RUN: panel_pred_fold.npz, enc_fold.pt)
#   gives  zero/gen-RUN/hold: free, held and cond-NAME of every encoder of the pack whose own panel predictions are
#          on /work (margin.json, panel_gen.parquet each), and union.log
# ZGEN_RUN (g6), ZENC_RUN (ens6), ZHOLD_WIDTH (256, the bench's beam), ZHOLD_N (silver and bronze molecules each, 150;
# gold: all), ZHOLD_CONDS=0 leaves out the members' conditions, ZHOLD_AGAIN=1 writes every test again, ZHOLD_HOST (gpu01).
# The lines to read: grep -hE "ZGEN|ZL5|FAILED" $CASMI_RESULTS/logs/zghold.*.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
Z="$CASMI_RESULTS/zero"
grun="${ZGEN_RUN:-g6}"; erun="${ZENC_RUN:-ens6}"
G="$Z/gen-$grun"; E="$Z/enc-$erun"; F="$Z/folds"; O="$G/hold"

if [ "${1:-}" = "--submit" ]; then
  shift
  [ -s "$G/gen.pt" ] || { echo "ZGEN FAILED: no $G/gen.pt"; exit 2; }
  [ -s "$E/panel_pred_fold.npz" ] || { echo "ZGEN FAILED: no $E/panel_pred_fold.npz (ZENC_RUN names the encoder G was trained with)"; exit 2; }
  keep=(); for v in ZGEN_RUN ZENC_RUN ZHOLD_WIDTH ZHOLD_N ZHOLD_CONDS ZHOLD_AGAIN; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zghold --host "${ZHOLD_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours 4 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_gen_hold.sh run
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
[ "${1:-}" = run ] || { echo "zero_gen_hold.sh: from the login node: bash cluster/zero_gen_hold.sh --submit" >&2; exit 2; }
P="${CASMI_CPUS:-12}"; W="${ZHOLD_WIDTH:-256}"; N="${ZHOLD_N:-150}"
echo "[$(date -Is)] zero_gen_hold on $(hostname): $G/gen.pt, encoder $E, beam $W, $N silver and $N bronze molecules and every gold one"
zero_env || { echo "ZGEN FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
dev=cuda; [ "${ZGEN_CPU:-0}" = 1 ] && dev=cpu
if [ "$dev" = cuda ]; then
  gpu="$("$ZPY" -c 'import torch; n = torch.cuda.device_count(); f = [torch.cuda.mem_get_info(i)[0] for i in range(n)]; i = max(range(n), key=f.__getitem__); print(i, f"{f[i] / 2**30:.1f}")')" \
    || { echo "ZGEN FAILED: no GPU readable on $(hostname)"; exit 1; }
  export CUDA_VISIBLE_DEVICES="${gpu%% *}"
  echo "GPU ${gpu%% *}: ${gpu##* } GB free (the one with the most)"
fi
export OMP_NUM_THREADS=2
mkdir -p "$O"
for mode in free held; do
  mkdir -p "$O/$mode"
  hold=(); [ "$mode" = held ] && hold=(--hold)
  if [ -s "$O/$mode/panel_gen.parquet" ] && [ "${ZHOLD_AGAIN:-0}" != 1 ]; then
    echo "== the margin test, the beam $mode: written already, left alone ($O/$mode; ZHOLD_AGAIN=1 writes it again)"
    grep -E "^ZGEN" "$O/$mode/margin.log" 2>/dev/null | grep -v "test 1"
    continue
  fi
  echo "== the margin test, the beam $mode"
  "$ZPY" -m casmi26.zero.gen margin --ckpt "$G/gen.pt" --pred "$E/panel_pred_fold.npz" --folds "$F" --out "$O/$mode" --device "$dev" \
    --procs "$P" --test-n "$N" --test-true 0 --width "$W" ${hold[@]+"${hold[@]}"} > "$O/$mode/margin.log" 2>&1 \
    || { echo "ZGEN FAILED: the margin test, the beam $mode (tail $O/$mode/margin.log)"; tail -5 "$O/$mode/margin.log"; exit 1; }
  grep -E "^ZGEN" "$O/$mode/margin.log" | grep -v "test 1"
done
members=()
if [ "${ZHOLD_CONDS:-1}" != 0 ] && [ -s "$E/enc_all.pt" ]; then
  names="$("$ZPY" -c 'import sys, torch; s = torch.load(sys.argv[1], map_location="cpu", weights_only=False); print(" ".join(map(str, s.get("names") or [])))' "$E/enc_all.pt" 2>/dev/null)"
  for n in $names; do
    [ -s "$Z/enc-$n/panel_pred_fold.npz" ] && members+=("$n")
  done
  echo "the pack's encoders: ${names:-none named}; with their own panel predictions: ${members[*]:-none}"
fi
for n in ${members[@]+"${members[@]}"}; do                            # one condition per member: the union is what --conds writes from
  mkdir -p "$O/cond-$n"
  if [ -s "$O/cond-$n/panel_gen.parquet" ] && [ "${ZHOLD_AGAIN:-0}" != 1 ]; then
    echo "== the bits of the encoder $n alone: written already, left alone"
    grep -E "^ZGEN" "$O/cond-$n/margin.log" 2>/dev/null | grep -v "test 1" | sed "s/^ZGEN /ZGEN cond-$n | /"
    continue
  fi
  echo "== the margin test, the bits of the encoder $n alone, the beam held"
  "$ZPY" -m casmi26.zero.gen margin --ckpt "$G/gen.pt" --pred "$Z/enc-$n/panel_pred_fold.npz" --folds "$F" --out "$O/cond-$n" --device "$dev" \
    --procs "$P" --test-n "$N" --test-true 0 --width "$W" --hold > "$O/cond-$n/margin.log" 2>&1 \
    || { echo "ZGEN warning: the margin test of the encoder $n (tail $O/cond-$n/margin.log)"; tail -3 "$O/cond-$n/margin.log"; continue; }
  grep -E "^ZGEN" "$O/cond-$n/margin.log" | grep -v "test 1" | sed "s/^ZGEN /ZGEN cond-$n | /"
done
if [ -s "$E/enc_fold.pt" ]; then
  for mode in free held; do
    echo "== the encoder's order of the writings, the beam $mode"
    "$ZPY" -m casmi26.zero.lane5 measure --writings "$O/$mode" --pred "$E/panel_pred_fold.npz" --ckpt "$E/enc_fold.pt" --folds "$F" \
      --procs "$P" > "$O/$mode/measure.log" 2>&1 || { echo "ZGEN warning: the encoder's order, the beam $mode (tail $O/$mode/measure.log)"; tail -3 "$O/$mode/measure.log"; continue; }
    grep -E "^Z" "$O/$mode/measure.log" | sed "s/^/ZL5 $mode | /"
  done
  if [ "${#members[@]}" -ge 1 ]; then
    echo "== the encoder's order of the writings of every condition together (the held beam and the members')"
    all=("$O/held"); for n in "${members[@]}"; do [ -s "$O/cond-$n/panel_gen.parquet" ] && all+=("$O/cond-$n"); done
    "$ZPY" -m casmi26.zero.lane5 measure --writings "${all[@]}" --pred "$E/panel_pred_fold.npz" --ckpt "$E/enc_fold.pt" --folds "$F" \
      --procs "$P" > "$O/union.log" 2>&1 || { echo "ZGEN warning: the conditions together (tail $O/union.log)"; tail -3 "$O/union.log"; }
    grep -E "^Z" "$O/union.log" | sed "s/^/ZL5 ${#all[@]} conditions | /"
  fi
else
  echo "ZGEN warning: no $E/enc_fold.pt: the encoder's order is not measured"
fi
echo "[$(date -Is)] zero_gen_hold done"
