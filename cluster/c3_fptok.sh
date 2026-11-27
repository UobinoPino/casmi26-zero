#!/usr/bin/env bash
# Part C, a check on a model trained with the `meta` variant (instrument and library tokens): were its K3 predictions
# hurt by the tokens it was given? The standard prediction tells the model every spectrum is timsTOF from enveda-180
# (the tokens chosen for the test). Here the same model predicts the K3 molecules again with
#   true-tokens      each spectrum's own instrument and library
#   true-instrument  its own instrument, library enveda-180
#   lib-np-examples  its own instrument, library enveda-np-examples (gold's) for every molecule
#   no-tokens        both tokens removed
# and cluster/c3_fpcmp.py puts them beside the reference and the standard prediction. No training, and no GPU unless
# C3T_GPU names one (the L4s are usually busy training): the four predictions run side by side on the CPU.
#   bash cluster/submit.sh --name c3fptok --host gpu01 --cpus 8 --mem 96 --hours 2 --no-stage -- bash cluster/c3_fptok.sh
#   bash cluster/c3_fptok.sh [MODEL-NAME]     default var180-dec_meta_rare_wt | C3T_REF=var180-dec | C3T_GPU=0
# Result: $CASMI_RESULTS/c3/fptok.log and fptok.json; predictions in /scratch_local/$USER/c3/fpvar/tok/.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
kenv="$CASMI_NODE/kenv"; [ -x "$kenv/bin/python" ] || { echo "no $kenv on $(hostname): run with --host gpu01" >&2; exit 1; }
ds="$CASMI_MASTER/datasets/ahmedberatozer"
SPL="$CASMI_RESULTS/splits-k3"
R="$CASMI_RESULTS/engine1-fp-k3"; N="$CASMI_NODE/fpn2-k3"; code="$N/code"; data="$N/data-v2"; shared="$N/shared"
Q="/scratch_local/$USER/c3/fpvar"; T="$Q/tok"; mkdir -p "$T"
C="$CASMI_RESULTS/c3"; mkdir -p "$C"
nm="${1:-var180-dec_meta_rare_wt}"; base="${C3T_REF:-var180-dec}"
for f in "$R/models/$nm.pt" "$Q/$nm.csv" "$Q/$nm.npz" "$Q/$base.csv" "$data/bench_meta.csv" "$code/casmi/fpnet.py"; do
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done
ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$ds/casmi26-v3-models/fpnet_0.pt"
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet" --shared "$shared" --data "$data" --ref "$ref")
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
th=$(( ${CASMI_CPUS:-8} / 4 )); [ "$th" -ge 1 ] || th=1
where="the CPU, $th threads each"; [ -z "${C3T_GPU:-}" ] || where="GPU $C3T_GPU"
echo "[$(date -Is)] c3_fptok on $(hostname): $nm, four predictions on $where"
one() {   # label, then the predict options
  local lab="$1"; shift
  if [ -s "$T/$nm.$lab.csv" ] && [ -s "$T/$nm.$lab.npz" ]; then echo "[$(date -Is)] $lab: already written"; return 0; fi
  CUDA_VISIBLE_DEVICES="${C3T_GPU:-}" OMP_NUM_THREADS="$th" MKL_NUM_THREADS="$th" OPENBLAS_NUM_THREADS="$th" \
    py predict "${common[@]}" --work "$N/w-tok-$lab" --folds=0,1,2,3,4,-1 --out "$T/$nm.$lab.tmp" --models "$R/models/$nm.pt" "$@" \
      > "$R/logs/$nm.tok-$lab.log" 2>&1 \
    && mv "$T/$nm.$lab.tmp.npz" "$T/$nm.$lab.npz" && mv "$T/$nm.$lab.tmp.csv" "$T/$nm.$lab.csv" && echo "[$(date -Is)] $lab: written" \
    || { echo "[$(date -Is)] $lab: FAILED, see $R/logs/$nm.tok-$lab.log"; tail -n 6 "$R/logs/$nm.tok-$lab.log" | cut -c1-400; return 1; }
}
pids=()
one true-tokens --tokens true & pids+=($!)
one true-instrument --tokens instr & pids+=($!)
one lib-np-examples --tokens instr --test-lib 9 & pids+=($!)
one no-tokens --tokens none & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
specs=("$base=$Q/$base" "standard=$Q/$nm")
for lab in true-tokens true-instrument lib-np-examples no-tokens; do [ -s "$T/$nm.$lab.csv" ] && specs+=("$lab=$T/$nm.$lab"); done
{
  echo "[$(date -Is)] $nm predicted with other tokens; standard = timsTOF and enveda-180 for every spectrum (rc $rc)"
  sed -n '/role x instrument x library/,/tokens:/p' "$R/logs/$nm.tok-true-tokens.log" 2>/dev/null | cut -c1-200
  [ "${#specs[@]}" -ge 3 ] && OMP_NUM_THREADS="${CASMI_CPUS:-8}" "$kenv/bin/python" "$here/c3_fpcmp.py" --data "$data" \
    --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$C/fptok" "${specs[@]}"
} 2>&1 | tee "$C/fptok.log"
echo "[$(date -Is)] c3_fptok done (rc $rc)"
exit "$rc"
