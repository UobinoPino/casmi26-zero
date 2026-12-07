#!/usr/bin/env bash
# The public spectral libraries outside the training file (casmi26.zero.extlib), as a bank the kernel reads with
# scripts/ship_zero.sh --ext. Nothing of the bench or of Phase 1 reads it: their measures stay what they were.
#   needs  the downloads in $CASMI_RESULTS/zero/extlib/raw (.mgf, .msp, .zip, gzipped or not: MassBank, MSnLib,
#          Enveda-180, MultiMS2) and the split ($CASMI_RESULTS/zero/folds/molecules.parquet)
#   gives  $CASMI_RESULTS/zero/extlib/bank (ext_*.npy, ext_*.parquet, ext_meta.json) and, uploaded, the private Kaggle
#          dataset <account>/casmi26-zero-extlib
#   bash cluster/zero_extlib.sh --submit      a CPU job (28 cores, about half an hour)
# ZEXT_UPLOAD=0: the bank only. A bank that is there is built again only with ZEXT_AGAIN=1. ZEXT_RAW, ZEXT_OUT: other folders.
# The lines to read: grep -hE "ZEXT|FAILED" $CASMI_RESULTS/logs/zext.*.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZEXT_UPLOAD ZEXT_AGAIN ZEXT_RAW ZEXT_OUT ZEXT_MAX; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zext --cpus 28 --mem 96 --hours 4 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_extlib.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
X="$CASMI_RESULTS/zero/extlib"
RAW="${ZEXT_RAW:-$X/raw}"; OUT="${ZEXT_OUT:-$X/bank}"; F="$CASMI_RESULTS/zero/folds"
P="${CASMI_CPUS:-16}"
slug="casmi26-zero-extlib"
echo "[$(date -Is)] zero_extlib on $(hostname): $P cores, downloads $RAW, bank $OUT"
[ -d "$RAW" ] && ls "$RAW" | grep -qiE '\.(mgf|msp|zip)(\.gz)?$' || { echo "ZEXT FAILED: no .mgf, .msp or .zip in $RAW (the download of the libraries)"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZEXT FAILED: no split in $F"; exit 2; }
if [ -s "$OUT/ext_meta.json" ] && [ "${ZEXT_AGAIN:-0}" != 1 ]; then
  echo "ZEXT the bank is there already: kept (ZEXT_AGAIN=1 builds it again)"
  zero_env >/dev/null 2>&1; "${ZPY:-python3}" -c "import json, sys; from casmi26.zero.extlib import lines; print(chr(10).join(lines(json.load(open(sys.argv[1])))))" "$OUT/ext_meta.json"
else
  zero_env || { echo "ZEXT FAILED: the environment could not be built on $(hostname)"; exit 1; }
  rm -rf "$OUT.tmp"; mkdir -p "$OUT.tmp"
  "$ZPY" -m casmi26.zero.extlib build --raw "$RAW" --folds "$F" --out "$OUT.tmp" --procs "$P" ${ZEXT_MAX:+--max-per-mol "$ZEXT_MAX"} \
    || { rm -rf "$OUT.tmp"; echo "ZEXT FAILED: the bank was not built"; exit 1; }
  rm -rf "$OUT"; mv "$OUT.tmp" "$OUT"
fi
ls -lh "$OUT"; du -sh "$OUT"

if [ "${ZEXT_UPLOAD:-1}" != 1 ]; then
  echo "ZEXT bank ready in $OUT, not uploaded (ZEXT_UPLOAD=0)"
  echo "[$(date -Is)] zero_extlib done"; exit 0
fi
# the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
owner="${KAGGLE_USERNAME:-$("${ZPY:-python3}" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZEXT FAILED: no Kaggle account found: the bank waits in $OUT"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$OUT" > "$X/upload.log" 2>&1
rc=$?; tail -3 "$X/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$X/upload.log" || { tail -15 "$X/upload.log"; echo "ZEXT FAILED: the upload of $slug (whole output in $X/upload.log); the bank waits in $OUT: launch again, it is not built twice"; exit 1; }
echo "ZEXT uploaded: $slug (ready)"
echo "ZEXT done: on the laptop, bash scripts/ship_zero.sh --run RUN --ext ... \"MESSAGE\""
echo "[$(date -Is)] zero_extlib done"
