#!/usr/bin/env bash
# DreaMS's public weights as a spectrum encoder of ours (src/casmi26/zero/dreams.py). One job on a GPU of gpu01:
#   1 convert  $CASMI_RESULTS/zero/dreams/ssl_model.ckpt (downloaded by hand from the login node) into dreams_ssl.pt:
#              the weights alone, read without running anything of the file (skipped when dreams_ssl.pt is there)
#   2 check    the masked-peak head on 3,000 of our spectra: a model read rightly names the masked peaks' m/z far
#              better than the control (the most common m/z); a WARNING line when it does not
#   3 embed    every row of the spectra cache: zero/dreams/emb-ssl (emb.npy, ok.npy, emb.json); projected on 256 axes
#              when the whole would pass ZD_MAX_GB (1.5)
# From the login node, in a few seconds (it only queues):
#   bash cluster/zero_dreams.sh --submit
# The job waits for G (the zgen job in the queue); ZD_AFTER=JOBID waits for that job instead, ZD_AFTER=none for none.
# The job takes the GPU with the most free memory and halves a batch the GPU has no room for.
# ZD_HOURS=3, ZD_CHECK=3000 spectra, ZD_BATCH=256, ZD_MAX_GB=1.5, ZD_DIMS=256, ZD_LIMIT (rows, for a rehearsal), ZD_CPU=1 (no GPU).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
Z="$CASMI_RESULTS/zero"; D="$Z/dreams"; F="$Z/folds"; OUT="$D/emb-ssl"

if [ "${1:-}" = "--submit" ]; then
  { [ -s "$D/dreams_ssl.pt" ] || [ -s "$D/ssl_model.ckpt" ]; } || { echo "ZD FAILED: neither $D/ssl_model.ckpt nor $D/dreams_ssl.pt: download the checkpoint first"; exit 2; }
  case "${ZD_AFTER:-}" in
    none) gq="" ;;
    "") gq="$(qstat -u "$USER" 2>/dev/null | awk '$4=="zgen"{sub(/\..*/,"",$1); print $1}' | tail -1)"
        [ -n "$gq" ] && echo "ZD the job waits for G (the job $gq)" || echo "ZD no zgen job in the queue: the job starts when a GPU is free" ;;
    *) gq="$ZD_AFTER"; echo "ZD the job waits for the job $gq" ;;
  esac
  keep=(); for v in ZD_CHECK ZD_MAX_GB ZD_DIMS ZD_LIMIT ZD_CPU ZD_BATCH; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zdreams --host "${ZD_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours "${ZD_HOURS:-3}" --no-stage ${gq:+--after "$gq"} -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_dreams.sh run
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
[ "${1:-}" = run ] || { echo "zero_dreams.sh: from the login node: bash cluster/zero_dreams.sh --submit" >&2; exit 2; }
P="${CASMI_CPUS:-12}"
W="${ZD_WORK:-/scratch_local/$USER/zero-dreams}"
comp="$CASMI_MASTER/competition"
mkdir -p "$D" "$W"

cache_of() {   # a cache of the spectra this node has (read only), else one of its own; prints its folder
  local c
  for c in "/scratch_local/$USER/zero-enc/cache" "/scratch_local/$USER/zero-judge/cache" "${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}" "$W/cache"; do
    if [ -s "$c/meta.json" ] && [ -s "$c/rows.parquet" ]; then echo "$c"; return 0; fi
  done
  c="$W/cache"; mkdir -p "$c"
  echo "no cache of the spectra on $(hostname): they are read again into $c" >&2
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$c" --procs "$P" >&2 || return 1
  echo "$c"
}

echo "[$(date -Is)] zero_dreams on $(hostname): $P cores, folder $D"
zero_env || { echo "ZD FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
dev=cuda
if [ "$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')" -lt 1 ]; then
  [ "${ZD_CPU:-0}" = 1 ] || { echo "ZD FAILED: torch sees no GPU on $(hostname)"; exit 1; }
  dev=cpu
fi
export OMP_NUM_THREADS="$P"
echo "== 1 convert"
if [ -s "$D/dreams_ssl.pt" ] && { [ ! -s "$D/ssl_model.ckpt" ] || [ "$D/dreams_ssl.pt" -nt "$D/ssl_model.ckpt" ]; }; then
  echo "kept: $D/dreams_ssl.pt"
else
  "$ZPY" -m casmi26.zero.dreams convert --ckpt "$D/ssl_model.ckpt" --out "$D" || { echo "ZD FAILED: the conversion of $D/ssl_model.ckpt"; exit 1; }
fi
C="$(cache_of)" || { echo "ZD FAILED: the spectra cache"; exit 1; }
echo "spectra: $C"
echo "== 2 check"
"$ZPY" -m casmi26.zero.dreams check --model "$D/dreams_ssl.pt" --cache "$C" --n "${ZD_CHECK:-3000}" --device "$dev" | tee "$D/check.log" \
  || { echo "ZD FAILED: the check"; exit 1; }
"$ZPY" - "$D/check.log" <<'PY' || echo "ZD WARNING: the masked peaks are named little better than the control: the weights may not have been read rightly (the embeddings are written all the same: read the check line before using them)"
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"within 1 Da ([0-9.]+)% \(control, the batch's most common m/z: ([0-9.]+)%", t)
sys.exit(0 if m and float(m.group(1)) > float(m.group(2)) + 3 else 1)
PY
echo "== 3 embed"
"$ZPY" -m casmi26.zero.dreams embed --model "$D/dreams_ssl.pt" --cache "$C" --out "$OUT" --device "$dev" \
  --batch "${ZD_BATCH:-256}" --max-gb "${ZD_MAX_GB:-1.5}" --dims "${ZD_DIMS:-256}" ${ZD_LIMIT:+--limit "$ZD_LIMIT"} || { echo "ZD FAILED: the embeddings"; exit 1; }
du -sh "$D"/* | sed "s#$D/##"
[ ! -s "$D/ssl_model.ckpt" ] || echo "ZD the original checkpoint is no longer needed (dreams_ssl.pt holds its weights): rm $D/ssl_model.ckpt frees $(du -sh "$D/ssl_model.ckpt" | cut -f1)"
echo "ZD ready: $D/dreams_ssl.pt, $OUT"
echo "[$(date -Is)] zero_dreams done"
