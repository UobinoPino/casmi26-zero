#!/usr/bin/env bash
# A cross-fit of the encoder E over the training molecules, in two halves, one per GPU (src/casmi26/zero/encoder.py,
# --hold): each half is a fold copy that also leaves out, as answers and as decoys, one half of the trainable
# molecules (the halves follow the generic Murcko scaffold: a skeleton is left out whole), and at the end writes
# what it says of them. Together the two files hold, for every training molecule, the bits an encoder that never
# met it would show a generator, mistakes included: what casmi26.zero.gen needs to learn the encoder's real errors
# from far more molecules than the panel has.
#   1 environment  as cluster/zero_enc.sh
#   2 data         the same cache as cluster/zero_enc.sh, on this node's scratch (built if it is not there)
#   3 rehearsal    a minute and a half of one half, from the first step to the file of the held molecules
#   4 training     half 0 on GPU 0, half 1 on GPU 1, ZENC_MINUTES each (default 300)
#   5 results      $CASMI_RESULTS/zero/encx[-RUN]: held_cond_0.npz, held_cond_1.npz, the two reports and logs; the
#                  log ends with the lines to read (ZENC), where what a condition holds for the held molecules stands
#                  next to what it holds for the panel
#   bash cluster/submit.sh --name zencx --host gpu01 --gpus 2 --cpus 30 --mem 128 --hours 8 --no-stage -- bash cluster/zero_encx.sh
# While it trains, from the login node: tail -2 /work/$USER/casmi-results/zero/encx/h0.log
# ZENC_RUN=name keeps another run's results apart; ZENC_ARGS changes the model (not --k-hard nor --sim-share: a half
# cannot hold what those tables were built with); ZENC_DRAWS is the number of conditions written per molecule (4).
# ZENC_DEVICES names the GPUs to use when others fill some of the node's (ZENC_DEVICES=1: the second one only, the
# two halves one after the other; ZENC_DEVICES="1 0": half 0 on GPU 1).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; R="$CASMI_RESULTS/zero/encx${run:+-$run}"; B="$CASMI_RESULTS/zero/bank/pubchem_bank.parquet"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"; O="$W/outx${run:+-$run}"; S="$W/rehearsal-x"
X="${X:-/work/$USER/casmi-data/external}"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"
MIN="${ZENC_MINUTES:-300}"; P="${CASMI_CPUS:-16}"; DRAWS="${ZENC_DRAWS:-4}"
comp="$CASMI_MASTER/competition"
mkdir -p "$R" "$C" "$O/h0" "$O/h1" "$S"
echo "[$(date -Is)] zero_encx on $(hostname): $P cores, $MIN minutes per half, results $R, work $W ($(df -h "$W" | tail -1 | awk '{print $4}') free)"
[ -s "$comp/train.parquet" ] || { echo "ZENC FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZENC FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }

echo "== 1 environment"
zero_env || { echo "ZENC FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
gpus="${ZENC_GPUS:-$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')}"
[ "${gpus:-0}" -ge 1 ] || [ "${ZENC_CPU:-0}" = 1 ] || { echo "ZENC FAILED: torch sees no GPU on $(hostname)"; exit 1; }
devs=(${ZENC_DEVICES:-0 1})
for d in "${devs[@]}"; do case "$d" in ''|*[!0-9]*) echo "ZENC FAILED: ZENC_DEVICES names GPUs by number (ZENC_DEVICES=1), not '$d'"; exit 2 ;; esac; done
if [ -n "${ZENC_DEVICES:-}" ]; then
  [ "${#devs[@]}" -le 2 ] || { echo "ZENC FAILED: ZENC_DEVICES names one GPU or two"; exit 2; }
  gpus="${#devs[@]}"; echo "the GPUs asked for: ${devs[*]}"
  if [ "${ZENC_CPU:-0}" != 1 ]; then
    for d in "${devs[@]}"; do
      "$ZPY" -c 'import sys, torch; f, t = torch.cuda.mem_get_info(int(sys.argv[1])); print(f"GPU {sys.argv[1]}: {f / 2**30:.1f} GB free of {t / 2**30:.1f}")' "$d" \
        || { echo "ZENC FAILED: GPU $d cannot be read on $(hostname)"; exit 1; }
    done
  fi
fi

echo "== 2 data"
co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "$W/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet" "$B"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$co" ] && echo "COCONUT: $co" || echo "ZENC warning: no COCONUT table on $(hostname): the known structures are the training file's only"
[ -n "$pc" ] && echo "PubChem: $pc" || echo "ZENC warning: no PubChem table visible from $(hostname): training WITHOUT PubChem decoys"
uv run python -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" ${co:+--coconut "$co"} ${pc:+--pubchem "$pc"} \
  --bank-share "${ZERO_BANK_SHARE:-0.03}" --procs "$P" || { echo "ZENC FAILED: the data cache"; exit 1; }

WK=$(( (P - 4) / 2 )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
export OMP_NUM_THREADS=2
half() {   # gpu half minutes out [more arguments]
  local gpu="$1" k="$2" minutes="$3" out="$4"; shift 4
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" "$ZPY" -m casmi26.zero.encoder train --cache "$C" --out "$out" --copy fold --minutes "$minutes" \
    --workers "$WK" --folds "$F" --hold "$k/2" --hold-draws "$DRAWS" ${ZENC_ARGS:-} "$@"
}

echo "== 3 rehearsal"
if [ "${ZENC_REHEARSAL:-1}" = 1 ]; then
  rm -f "$S/held_cond.npz"
  half "${devs[0]}" 0 "${ZENC_REHEARSAL_MINUTES:-1.5}" "$S" --eval-minutes 0.5 --select 300 > "$R/rehearsal.log" 2>&1
  rc=$?
  grep -E "^\[zenc.*(steps/s|parameters|cross-fit)" "$R/rehearsal.log" | tail -4
  [ "$rc" = 0 ] && [ -s "$S/held_cond.npz" ] || { tail -40 "$R/rehearsal.log"; echo "ZENC FAILED: the rehearsal (nothing was trained; whole output in $R/rehearsal.log)"; exit 1; }
  echo "rehearsal: a half ran from the first step to the file of its held molecules"
fi

echo "== 4 training: $MIN minutes per half, $WK workers each (follow with: tail -2 $R/h0.log)"
( n=0; while sleep 60; do   # every half hour, where the two halves are, in this log too
    n=$((n + 1)); [ $((n % 30)) = 0 ] || continue
    echo "[$(date -Is)] half 0: $(tail -1 "$R/h0.log" 2>/dev/null | cut -c1-130) | half 1: $(tail -1 "$R/h1.log" 2>/dev/null | cut -c1-130)"
  done ) &
beat=$!
if [ "${gpus:-0}" -ge 2 ]; then
  half "${devs[0]}" 0 "$MIN" "$O/h0" > "$R/h0.log" 2>&1 & p1=$!
  half "${devs[1]}" 1 "$MIN" "$O/h1" > "$R/h1.log" 2>&1 & p2=$!
  wait "$p1"; r1=$?; wait "$p2"; r2=$?
else
  echo "one device only: the two halves run one after the other"
  half "${devs[0]}" 0 "$MIN" "$O/h0" > "$R/h0.log" 2>&1; r1=$?
  half "${devs[0]}" 1 "$MIN" "$O/h1" > "$R/h1.log" 2>&1; r2=$?
fi
pkill -P "$beat" 2>/dev/null; kill "$beat" 2>/dev/null; wait "$beat" 2>/dev/null

echo "== 5 results"
[ "$r1" = 0 ] || { tail -25 "$R/h0.log"; echo "ZENC FAILED: half 0 (exit $r1, log $R/h0.log)"; }
[ "$r2" = 0 ] || { tail -25 "$R/h1.log"; echo "ZENC FAILED: half 1 (exit $r2, log $R/h1.log)"; }
for k in 0 1; do
  for f in held_cond.npz enc_fold.json; do
    [ -s "$O/h$k/$f" ] || continue
    to="$R/${f%.*}_$k.${f##*.}"
    cp "$O/h$k/$f" "$to.tmp" && mv "$to.tmp" "$to" || { rm -f "$to.tmp"; echo "ZENC warning: $f of half $k did not fit in $R: it stays in $O/h$k on $(hostname)"; }
  done
  grep -h "^ZENC" "$R/h$k.log" | sed "s/^ZENC /ZENC half $k | /"
done
ls -lh "$R"
[ "$r1" = 0 ] && [ "$r2" = 0 ] && [ -s "$R/held_cond_0.npz" ] && [ -s "$R/held_cond_1.npz" ] || exit 1
echo "ZENC results: $R/held_cond_0.npz and held_cond_1.npz"
echo "[$(date -Is)] zero_encx done"
