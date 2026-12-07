#!/usr/bin/env bash
# What holding G's beam to the query's mass is worth (casmi26.zero.massbeam), on the panel, before a kernel uses it:
# the margin test of casmi26.zero.gen twice on the same molecules with the same weights, the beam free and the beam
# held, and the encoder's order of both (casmi26.zero.lane5 measure: what the kernel's --rerank reads). A measurement:
# no weights and no list for Kaggle change. One job on one GPU of gpu01:
#   bash cluster/zero_gen_hold.sh --submit
#   needs  zero/gen-RUN/gen.pt (the weights before the tuning on the whole panel: the panel's structures were kept out
#          of their training, so the test reads structures they never saw) and the encoder run they were trained
#          with (zero/enc-RUN: panel_pred_fold.npz, enc_fold.pt)
#   gives  zero/gen-RUN/hold/free and zero/gen-RUN/hold/held (margin.json, panel_gen.parquet)
# ZGEN_RUN (g6), ZENC_RUN (ens6), ZHOLD_WIDTH (256, the bench's beam), ZHOLD_N (silver and bronze molecules each, 150;
# gold: all), ZHOLD_HOST (gpu01). The lines to read: grep -hE "ZGEN|ZL5|FAILED" $CASMI_RESULTS/logs/zghold.*.log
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
  keep=(); for v in ZGEN_RUN ZENC_RUN ZHOLD_WIDTH ZHOLD_N; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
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
  echo "== the margin test, the beam $mode"
  "$ZPY" -m casmi26.zero.gen margin --ckpt "$G/gen.pt" --pred "$E/panel_pred_fold.npz" --folds "$F" --out "$O/$mode" --device "$dev" \
    --procs "$P" --test-n "$N" --test-true 0 --width "$W" ${hold[@]+"${hold[@]}"} > "$O/$mode/margin.log" 2>&1 \
    || { echo "ZGEN FAILED: the margin test, the beam $mode (tail $O/$mode/margin.log)"; tail -5 "$O/$mode/margin.log"; exit 1; }
  grep -E "^ZGEN" "$O/$mode/margin.log" | grep -v "test 1"
done
if [ -s "$E/enc_fold.pt" ]; then
  for mode in free held; do
    echo "== the encoder's order of the writings, the beam $mode"
    "$ZPY" -m casmi26.zero.lane5 measure --writings "$O/$mode" --pred "$E/panel_pred_fold.npz" --ckpt "$E/enc_fold.pt" --folds "$F" \
      --procs "$P" > "$O/$mode/measure.log" 2>&1 || { echo "ZGEN warning: the encoder's order, the beam $mode (tail $O/$mode/measure.log)"; tail -3 "$O/$mode/measure.log"; continue; }
    grep -E "^Z" "$O/$mode/measure.log" | sed "s/^/ZL5 $mode | /"
  done
else
  echo "ZGEN warning: no $E/enc_fold.pt: the encoder's order is not measured"
fi
echo "[$(date -Is)] zero_gen_hold done"
