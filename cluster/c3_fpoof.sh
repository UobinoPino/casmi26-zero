#!/usr/bin/env bash
# Decoder line (BART), step B2 at scale: our fingerprint model's honest predictions for ALL the training structures.
# The structures are cut in C3O_N parts (crc of the structure key); model k is the K3 recipe (cluster/engine1_fp.sh,
# E1FP_TAG=-k3: variant dec, every K3 query and its margin held out, validation picks the checkpoint) that also never
# sees part k, and at the end it writes its logits for every structure of part k: up to 6 of its spectra, merged per
# polarity, as for a query. Two trainings at once, one per L4; the arguments are the parts, taken two by two. A part
# whose files exist is skipped, one whose model exists is only predicted: the job can be queued again as it is.
#   bash cluster/submit.sh --name c3fpoof --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 15 --no-stage -- bash cluster/c3_fpoof.sh 0 1 2 3
#   C3O_N=4 parts | C3O_MIN=360 minutes of training each (the K3 model's budget)
#   C3O_VARIANT=dec: another variant of casmi26.fpnet2 (dec+mz+rare); its files carry the variant's name and go to their
#   own folder, /scratch_local/$USER/c3/bart/oof-dec_mz_rare/oofK-ofN-dec_mz_rare.oofall.{npz,csv}
# Results: /scratch_local/$USER/c3/bart/oof/oofK-ofN.oofall.{npz,csv}; models and logs in $CASMI_RESULTS/engine1-fp-k3/.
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
v="${C3O_VARIANT:-dec}"; tag=""; [ "$v" = dec ] || tag="-${v//+/_}"
O="/scratch_local/$USER/c3/bart/oof$tag"; mkdir -p "$O"
C="$CASMI_RESULTS/c3"; mkdir -p "$C"
ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$ds/casmi26-v3-models/fpnet_0.pt"
n="${C3O_N:-4}"; m="${C3O_MIN:-360}"
echo "[$(date -Is)] c3_fpoof on $(hostname): variant $v, parts $* of $n, $m minutes each | architecture from $ref | files in $O"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
py code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
py prepare --work "$data" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" --splits "$SPL" --procs 30 \
  || { echo "prepare failed" >&2; exit 1; }
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet" --shared "$shared" --data "$data" --ref "$ref")
py cache --code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet" --shared "$shared" \
  || { echo "cache failed" >&2; exit 1; }
one() {   # gpu, slot, slots, part
  local k="$4" nm="oof$4-of$n$tag"
  if [ -s "$O/$nm.oofall.csv" ] && [ -s "$O/$nm.oofall.npz" ]; then echo "[$(date -Is)] $nm: already written"; return 0; fi
  if [ -s "$R/models/$nm.pt" ]; then
    echo "[$(date -Is)] $nm: model there, predictions only on GPU $1 (log $R/logs/$nm.pred.log)"
    CUDA_VISIBLE_DEVICES="$1" py oofall "${common[@]}" --crc-fold "$k/$n" --oof-dir "$O" --work "$N/w-$nm" --out "$R/models/$nm.pt" \
      --models "$R/models/$nm.pt" > "$R/logs/$nm.pred.log" 2>&1
    return $?
  fi
  echo "[$(date -Is)] $nm: part $k of $n held out, $m min on GPU $1 (log $R/logs/$nm.log)"
  CUDA_VISIBLE_DEVICES="$1" CASMI_CPU_SLICE="$2/$3" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    py train "${common[@]}" --variant "$v" --splitk-fold -1 --crc-fold "$k/$n" --oof-dir "$O" --seed 0 --minutes "$m" \
       --workers $(( ${CASMI_CPUS:-32} / $3 - 3 )) --batch "${E1FP_BATCH:-256}" --work "$N/w-$nm" --out "$R/models/$nm.pt" \
       > "$R/logs/$nm.log" 2>&1
}
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1; [ "$ngpu" -le 2 ] || ngpu=2
parts=("$@"); [ "${#parts[@]}" -gt 0 ] || parts=($(seq 0 $((n - 1))))
rc=0
for ((i = 0; i < ${#parts[@]}; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < ${#parts[@]}; g++)); do one "$g" "$g" "$ngpu" "${parts[$((i + g))]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
done
{
for k in "${parts[@]}"; do
  nm="oof$k-of$n$tag"; echo "== $nm"
  grep -ah "selected\|oofall\|Error\|Traceback" "$R/logs/$nm.log" "$R/logs/$nm.pred.log" 2>/dev/null | grep -v "structures, " | tail -n 4 | cut -c1-600
  [ -s "$O/$nm.oofall.csv" ] && echo "   $(($(wc -l < "$O/$nm.oofall.csv") - 1)) structures in $O/$nm.oofall.npz ($(du -h "$O/$nm.oofall.npz" | cut -f1))" || echo "   NOT WRITTEN"
done
} | tee "$C/fpoof$tag.log"
echo "[$(date -Is)] c3_fpoof done (rc $rc)"
exit "$rc"
