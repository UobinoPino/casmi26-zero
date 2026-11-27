#!/usr/bin/env bash
# The encoder E of the new pipeline (src/casmi26/zero/encoder.py), trained from scratch: both copies, one per GPU.
#   1 environment  this node's Python with torch (cluster/zero_env.sh), built once
#   2 data         casmi26.zero.encdata: the spectra cleaned for a model, the known structures (training file and
#                  COCONUT) and the PubChem decoys, cached on this node's scratch (kept while split and sources stay)
#   3 rehearsal    two minutes of both copies from the first step to the last file, with the real model: a mistake that
#                  would show at the end of the night shows now, and nothing is trained
#   4 training     copy `fold` on GPU 0 (never sees the panel nor its margin; chooses its checkpoint on the margin),
#                  copy `all` on GPU 1 (every molecule: the model for Kaggle), ZENC_MINUTES each (default 300)
#   5 results      enc_all.pt = the `all` checkpoint at the step the fold copy chose; the two models, the panel's
#                  predictions and the reports go to $CASMI_RESULTS/zero/enc; the log ends with the lines to read (ZENC)
# Needs the split of cluster/zero_prep.sh. Uses the tables of cluster/zero_db.sh when this node sees them: without
# PubChem the known structures are the only decoys, and the log says so (ZENC_NEED_PUBCHEM=1 stops instead).
#   bash cluster/submit.sh --name zenc --host gpu01 --gpus 2 --cpus 30 --mem 128 --hours 8 --no-stage -- bash cluster/zero_enc.sh
# While it trains, from the login node: tail -2 /work/$USER/casmi-results/zero/enc/fold.log
# ZENC_RUN=name keeps another run's results apart (zero/enc-name); ZENC_ARGS="--layers 10 ..." changes the model.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; R="$CASMI_RESULTS/zero/enc${run:+-$run}"; B="$CASMI_RESULTS/zero/bank/pubchem_bank.parquet"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"; O="$W/out${run:+-$run}"; S="$W/rehearsal"
X="${X:-/work/$USER/casmi-data/external}"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"
MIN="${ZENC_MINUTES:-300}"; P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$R" "$C" "$O" "$S"
echo "[$(date -Is)] zero_enc on $(hostname): $P cores, $MIN minutes per copy, results $R, work $W ($(df -h "$W" | tail -1 | awk '{print $4}') free)"
[ -s "$comp/train.parquet" ] || { echo "ZENC FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZENC FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
uv run python - "$F/manifest.json" <<'PY' || { echo "ZENC FAILED: the split in $F did not pass its check (ZSUMMARY lines of zero_prep.sh)"; exit 2; }
import json
import sys

sys.exit(0 if (json.load(open(sys.argv[1])).get("check") or {}).get("ok") else 1)
PY

echo "== 1 environment"
zero_env || { echo "ZENC FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
gpus="${ZENC_GPUS:-$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')}"
[ "${gpus:-0}" -ge 1 ] || [ "${ZENC_CPU:-0}" = 1 ] || { echo "ZENC FAILED: torch sees no GPU on $(hostname)"; exit 1; }

echo "== 2 data"
co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "$W/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
if [ -z "$co" ]; then   # zero_db.sh has not written its table yet: build it here from the export zero_prep.sh used
  for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv "$X"/coconut*.zip; do
    [ -e "$f" ] || continue
    uv run casmi26-db coconut "$f" --out "$W/coconut.parquet.tmp" && mv "$W/coconut.parquet.tmp" "$W/coconut.parquet" && co="$W/coconut.parquet"
    break
  done
fi
pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet" "$B"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$co" ] && echo "COCONUT: $co" || echo "ZENC warning: no COCONUT table on $(hostname): the known structures are the training file's only"
if [ -n "$pc" ]; then echo "PubChem: $pc"
else
  echo "ZENC warning: no PubChem table visible from $(hostname) ($DBW, $DBS, $B): training WITHOUT PubChem decoys"
  [ "${ZENC_NEED_PUBCHEM:-0}" = 1 ] && { echo "ZENC FAILED: ZENC_NEED_PUBCHEM=1"; exit 2; }
fi
uv run python -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" ${co:+--coconut "$co"} ${pc:+--pubchem "$pc"} \
  --bank-share "${ZERO_BANK_SHARE:-0.03}" --procs "$P" || { echo "ZENC FAILED: the data cache"; exit 1; }

WK=$(( (P - 4) / 2 )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
export OMP_NUM_THREADS=2
train() {   # gpu copy minutes out [more arguments]
  local gpu="$1" copy="$2" minutes="$3" out="$4"; shift 4
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" "$ZPY" -m casmi26.zero.encoder train --cache "$C" --out "$out" --copy "$copy" --minutes "$minutes" \
    --workers "$WK" ${ZENC_ARGS:-} "$@"
}

echo "== 3 rehearsal"
if [ "${ZENC_REHEARSAL:-1}" = 1 ]; then
  { train 0 fold "${ZENC_REHEARSAL_MINUTES:-1.5}" "$S" --eval-minutes 0.5 --select 300 \
      && train 0 all 0.7 "$S" --eval-minutes 0.3 && "$ZPY" -m casmi26.zero.encoder pick --out "$S"; } > "$R/rehearsal.log" 2>&1
  rc=$?
  grep -E "^\[zenc.*(steps/s|parameters)" "$R/rehearsal.log" | tail -4
  [ "$rc" = 0 ] || { tail -40 "$R/rehearsal.log"; echo "ZENC FAILED: the rehearsal (nothing was trained; whole output in $R/rehearsal.log)"; exit 1; }
  echo "rehearsal: both copies ran from the first step to the last file"
fi

echo "== 4 training: $MIN minutes per copy, $WK workers each (follow with: tail -2 $R/fold.log)"
( n=0; while sleep 60; do   # every half hour, where the two copies are, in this log too
    n=$((n + 1)); [ $((n % 30)) = 0 ] || continue
    echo "[$(date -Is)] fold: $(tail -1 "$R/fold.log" 2>/dev/null | cut -c1-150) | all: $(tail -1 "$R/all.log" 2>/dev/null | cut -c1-110)"
  done ) &
beat=$!
if [ "${gpus:-0}" -ge 2 ]; then
  train 0 fold "$MIN" "$O" > "$R/fold.log" 2>&1 & p1=$!
  train 1 all "$MIN" "$O" > "$R/all.log" 2>&1 & p2=$!
  wait "$p1"; r1=$?; wait "$p2"; r2=$?
else
  echo "one device only: the two copies run one after the other"
  train 0 fold "$MIN" "$O" > "$R/fold.log" 2>&1; r1=$?
  train 0 all "$MIN" "$O" > "$R/all.log" 2>&1; r2=$?
fi
pkill -P "$beat" 2>/dev/null; kill "$beat" 2>/dev/null; wait "$beat" 2>/dev/null

echo "== 5 results"
[ "$r1" = 0 ] || { tail -25 "$R/fold.log"; echo "ZENC FAILED: the fold copy (exit $r1, log $R/fold.log)"; }
[ "$r2" = 0 ] || { tail -25 "$R/all.log"; echo "ZENC FAILED: the all copy (exit $r2, log $R/all.log)"; }
"$ZPY" -m casmi26.zero.encoder pick --out "$O"
for f in enc_fold.pt enc_all.pt enc_fold.json enc_all.json panel_pred_fold.npz panel_ranks_fold.csv; do
  [ -s "$O/$f" ] || continue
  cp "$O/$f" "$R/$f.tmp" && mv "$R/$f.tmp" "$R/$f" || { rm -f "$R/$f.tmp"; echo "ZENC warning: $f did not fit in $R: it stays in $O on $(hostname)"; }
done
"$ZPY" -m casmi26.zero.encoder table --out "$O"
ls -lh "$R"
echo "ZENC results: $R (every checkpoint of the all copy stays in $O on $(hostname))"
[ "$r1" = 0 ] && [ "$r2" = 0 ] || exit 1
echo "[$(date -Is)] zero_enc done"
