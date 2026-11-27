#!/usr/bin/env bash
# Part C (docs/FPNET_ANALISI.md): variants of the fingerprint model against the recipe in use, on equal terms.
# Every argument is a variant of casmi26.fpnet2, or several joined by "+" (dec+rare = the dec recipe with the rare-bit
# loss). Each is trained as the K3 model was (every K3 query and its margin held out, validation picks the checkpoint)
# for C3V_MIN minutes at batch 256, two at a time, one per L4. As soon as a model is saved it scores all the K3
# molecules (logits + rank of the answer in its PubChem window), and after every pair the table of
# cluster/c3_fpcmp.py is printed again with every variant trained so far: retrieval and fingerprint quality, each
# against the reference. A variant whose model or predictions exist is not redone: the job can be queued again as it is.
#   bash cluster/submit.sh --name c3fpvar --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 8 --no-stage -- \
#     bash cluster/c3_fpvar.sh dec dec+meta+rare+wt dec+meta+wt dec+rare
#   C3V_MIN=180 minutes of training each | C3V_SEED=0 | C3V_REF=dec the variant the others are compared with
# Results: $CASMI_RESULTS/c3/fpvar.log and fpvar.json; models and logs in $CASMI_RESULTS/engine1-fp-k3/ (var<MIN>-*);
# predictions in /scratch_local/$USER/c3/fpvar/.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh >/dev/null            # no runs: builds the notebook's environment only
kenv="$CASMI_NODE/kenv"
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
ds="$CASMI_MASTER/datasets/ahmedberatozer"
SPL="$CASMI_RESULTS/splits-k3"
[ -f "$SPL/splitk_assignment.parquet" ] || { echo "missing $SPL/splitk_assignment.parquet" >&2; exit 2; }
R="$CASMI_RESULTS/engine1-fp-k3"; mkdir -p "$R/models" "$R/logs"
N="$CASMI_NODE/fpn2-k3"; code="$N/code"; data="$N/data-v2"; shared="$N/shared"; mkdir -p "$N"
Q="/scratch_local/$USER/c3/fpvar"; mkdir -p "$Q"
C="$CASMI_RESULTS/c3"; mkdir -p "$C"
ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$ds/casmi26-v3-models/fpnet_0.pt"
m="${C3V_MIN:-180}"; seed="${C3V_SEED:-0}"; base="${C3V_REF:-dec}"
vars=("$@"); [ "${#vars[@]}" -gt 0 ] || vars=(dec dec+meta+rare+wt dec+meta+wt dec+rare)
echo "[$(date -Is)] c3_fpvar on $(hostname): ${vars[*]} | $m minutes each, seed $seed | architecture from $ref"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
py code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
py prepare --work "$data" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" --splits "$SPL" --procs 30 \
  || { echo "prepare failed" >&2; exit 1; }
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet" --shared "$shared" --data "$data" --ref "$ref")
py cache --code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet" --shared "$shared" \
  || { echo "cache failed" >&2; exit 1; }
name() { local s=""; [ "$seed" = 0 ] || s="-s$seed"; echo "var${m}-${1//+/_}$s"; }
one() {   # gpu, slot, slots, variant
  local v="$4" nm; nm="$(name "$4")"
  if [ ! -s "$R/models/$nm.pt" ]; then
    echo "[$(date -Is)] $nm: variant $v, $m min on GPU $1 (log $R/logs/$nm.log)"
    CUDA_VISIBLE_DEVICES="$1" CASMI_CPU_SLICE="$2/$3" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      py train "${common[@]}" --variant "$v" --splitk-fold -1 --seed "$seed" --minutes "$m" \
         --workers $(( ${CASMI_CPUS:-32} / $3 - 3 )) --batch "${E1FP_BATCH:-256}" --work "$N/w-$nm" --out "$R/models/$nm.pt" \
         > "$R/logs/$nm.log" 2>&1
    [ -s "$R/models/$nm.pt" ] || { echo "[$(date -Is)] $nm: TRAINING FAILED, see $R/logs/$nm.log"; tail -n 5 "$R/logs/$nm.log" | cut -c1-400; return 1; }
  else
    echo "[$(date -Is)] $nm: model already there"
  fi
  if [ ! -s "$Q/$nm.csv" ] || [ ! -s "$Q/$nm.npz" ]; then
    echo "[$(date -Is)] $nm: predictions for the K3 molecules on GPU $1 (log $R/logs/$nm.pred.log)"
    CUDA_VISIBLE_DEVICES="$1" py predict "${common[@]}" --work "$N/w-pred-$nm" --folds=0,1,2,3,4,-1 --out "$Q/$nm.tmp" \
      --models "$R/models/$nm.pt" > "$R/logs/$nm.pred.log" 2>&1 \
      && mv "$Q/$nm.tmp.npz" "$Q/$nm.npz" && mv "$Q/$nm.tmp.csv" "$Q/$nm.csv" \
      || { echo "[$(date -Is)] $nm: PREDICTION FAILED, see $R/logs/$nm.pred.log"; tail -n 5 "$R/logs/$nm.pred.log" | cut -c1-400; return 1; }
  fi
}
table() {   # every variant of this budget with predictions; the reference first, then the K3 model in use (360 minutes, batch 64)
  local specs=() f nm b; b="$(name "$base")"
  [ -s "$Q/$b.csv" ] && specs+=("$b=$Q/$b")
  [ -s "$R/models/queries.csv" ] && [ -s "$R/models/queries.npz" ] && specs+=("in-use-360m=$R/models/queries")
  for f in "$Q"/var"$m"-*.csv; do
    [ -s "$f" ] || continue
    nm="$(basename "$f" .csv)"; case "$nm" in *.tmp) continue ;; esac
    [ "$nm" = "$b" ] || specs+=("$nm=$Q/$nm")
  done
  [ "${#specs[@]}" -ge 2 ] || { echo "fewer than two models with predictions: no table yet"; return 0; }
  {
    echo "[$(date -Is)] variants trained $m minutes at batch ${E1FP_BATCH:-256}, K3 held out; validation of each (checkpoint chosen):"
    for f in "$R"/logs/var"$m"-*.log; do
      case "$f" in *.pred.log) continue ;; esac
      echo "   $(basename "$f" .log): $(grep -a "selected the step" "$f" | tail -n 1 | sed 's/.*selected/selected/' | cut -c1-120)" \
           "| $(grep -a "samples/s" "$f" | tail -n 1 | sed 's/.*| //' | cut -c1-80)"
    done
    OMP_NUM_THREADS="${CASMI_CPUS:-8}" "$kenv/bin/python" "$here/c3_fpcmp.py" --data "$data" --bits "$ds/casmi26-v2-pool/fp_bits.npy" \
      --out "$C/fpvar" "${specs[@]}"
  } 2>&1 | tee "$C/fpvar.log"
}
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1; [ "$ngpu" -le 2 ] || ngpu=2
rc=0
for ((i = 0; i < ${#vars[@]}; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < ${#vars[@]}; g++)); do one "$g" "$g" "$ngpu" "${vars[$((i + g))]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  table
done
echo "[$(date -Is)] c3_fpvar done (rc $rc)"
exit "$rc"
