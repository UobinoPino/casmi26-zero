#!/usr/bin/env bash
# What ISDB-LOTUS is worth on the bench (casmi26/zero/isdb.py): the spectra CFM-ID predicted for the natural products of
# LOTUS against the panel's queries, as evidence on top of what the lists for Kaggle already take (mass 1, docs 0.2,
# np 1). A measurement on the files of Phase 1: no list for Kaggle changes, no file of Phase 1 is written.
#   needs  the two MGF files in $CASMI_RESULTS/zero/isdb/raw (isdb_lotus_pos_energySum.mgf, isdb_lotus_neg_energySum.mgf,
#          Zenodo record 14887271), Phase 1 (zero_rank.sh), the split, the bench's folder
#   gives  $CASMI_RESULTS/zero/isdb/bank (built once: ZISDB_AGAIN=1 builds it again) and $CASMI_RESULTS/zero/isdb-lab[-NAME]:
#          isdb_rows.parquet, isdb_score.json, isdb_lab.json; the log ends with the lines to read (ZISDB)
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s35 bash cluster/zero_isdb.sh --submit [--after JOBID]
# The job is queued on the node of the bench, where the environment is built and the library's cache of the training
# spectra lives (zero_rank.sh; it is built again here if the node lost it).
# ZISDB_UPLOAD=1: the bank alone, uploaded as the private Kaggle dataset casmi26-zero-isdb (what the kernels of
#   scripts/ship_zero.sh --isdb W attach); no measurement then, and Phase 1 is not needed.
# The lines to read: grep -hE "^ZISDB|FAILED" $(ls -t $CASMI_RESULTS/logs/zisdb.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node=""
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measurement is queued there"; }
  for v in ZENC_RUN ZISDB_AGAIN ZISDB_UPLOAD ZEVID_DOCS ZRANK_CACHE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zisdb --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_isdb.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
X="$CASMI_RESULTS/zero/isdb"; RAW="$X/raw"; BANK="$X/bank"; O="$CASMI_RESULTS/zero/isdb-lab${run:+-$run}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZISDB FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
echo "[$(date -Is)] zero_isdb on $(hostname): $P cores, Phase 1 in $R, bank $BANK, spectra $C, the documentation's table ${docs:-NOT FOUND (no docs)}, results $O"
ls "$RAW"/isdb_lotus_*_energySum.mgf >/dev/null 2>&1 || [ -s "$BANK/isdb_meta.parquet" ] \
  || { echo "ZISDB FAILED: no isdb_lotus_*_energySum.mgf in $RAW (Zenodo record 14887271)"; exit 2; }
if [ "${ZISDB_UPLOAD:-0}" != 1 ]; then
  [ -s "$F/molecules.parquet" ] || { echo "ZISDB FAILED: no split in $F"; exit 2; }
  [ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
    || { echo "ZISDB FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
  [ -s "$B/reach.csv" ] || { echo "ZISDB FAILED: no bench in $B"; exit 2; }
fi
zero_env || { echo "ZISDB FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 the bank"
if [ -s "$BANK/isdb_meta.parquet" ] && [ "${ZISDB_AGAIN:-0}" != 1 ]; then
  echo "the bank is there ($BANK): not built again"
else
  rm -rf "$BANK.tmp"
  "$ZPY" -m casmi26.zero.isdb build --raw "$RAW" --out "$BANK.tmp" || { echo "ZISDB FAILED: the bank"; exit 1; }
  rm -rf "$BANK" && mv "$BANK.tmp" "$BANK"
fi
if [ "${ZISDB_UPLOAD:-0}" = 1 ]; then
  slug=casmi26-zero-isdb
  ls -lh "$BANK"; du -sh "$BANK"
  # the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
  owner="${KAGGLE_USERNAME:-$("${ZPY:-python3}" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
  [ -n "$owner" ] || { echo "ZISDB FAILED: no Kaggle account found: the bank waits in $BANK"; exit 1; }
  bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$BANK" > "$X/upload.log" 2>&1
  rc=$?; tail -3 "$X/upload.log" | grep -o "status: .*" | tail -1
  [ "$rc" = 0 ] && grep -q "ready" "$X/upload.log" || { tail -15 "$X/upload.log"; echo "ZISDB FAILED: the upload of $slug (whole output in $X/upload.log); the bank waits in $BANK: launch again, it is not built twice"; exit 1; }
  echo "ZISDB uploaded: $slug (ready)"
  echo "ZISDB done: on the laptop, bash scripts/ship_zero.sh ... --isdb 2 ... \"MESSAGE\""
  echo "[$(date -Is)] zero_isdb done"; exit 0
fi
echo "== 2 the training spectra (the cache of zero_rank.sh)"
mkdir -p "$C" "$O"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZISDB FAILED: the spectra cache"; exit 1; }
echo "== 3 the panel's queries against the predicted spectra"
"$ZPY" -m casmi26.zero.isdb score --bank "$BANK" --cache "$C" --rank "$R" --out "$O" --procs "$P" || { echo "ZISDB FAILED: the similarities"; exit 1; }
echo "== 4 the lab"
"$ZPY" -m casmi26.zero.isdb lab --rows "$O/isdb_rows.parquet" --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${docs:+--docs "$docs"} \
  || { echo "ZISDB FAILED: the lab"; exit 1; }
echo "ZISDB results: $O"
echo "[$(date -Is)] zero_isdb done"
