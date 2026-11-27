#!/usr/bin/env bash
# The pipeline's public fingerprint models on the K3 molecules, next to ours, with the table of cluster/c3_fpcmp.py:
# are our models better at ranking the PubChem window than the ones the PubChem channel of the public notebooks uses?
#   pub-A+B        fpnet_*.pt of ahmedberatozer/casmi26-v3-models (the channel's A and B)
#   pub-full1      ahmedberatozer/casmi26-fpnet-full1 (Engine 1's bank)
#   pub-fold0      dmitriigluzdov/casmi26-fold-safe-fpnet (trained without its own identity fold 0)
#   pub-channel    A + B + fold0, logits averaged: what the PubChem channel scores with
#   ours-2seeds    the two 360-minute models of the reference recipe, averaged (when both exist)
# READ WITH CARE: the public models were trained on the K3 molecules (all of train.parquet; fold0 on four fifths of
# it), ours were not. Their numbers here are upper bounds: ours winning is a result, ours losing is not.
#   bash cluster/submit.sh --name c3fppub --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 1 --no-stage -- bash cluster/c3_fppub.sh
#   C3P_REF=dec+mz+rare+bkt the recipe of ours the others are compared with (its 360-minute model, else the 180-minute one)
# Results: $CASMI_RESULTS/c3/fppub.log and fppub.json; predictions in /scratch_local/$USER/c3/fpvar/pub-*.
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
R="$CASMI_RESULTS/engine1-fp-k3"
N="$CASMI_NODE/fpn2-k3"; code="$N/code"; data="$N/data-v2"; shared="$N/shared"; mkdir -p "$N"
Q="/scratch_local/$USER/c3/fpvar"; mkdir -p "$Q"
C="$CASMI_RESULTS/c3"; mkdir -p "$C"
ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$ds/casmi26-v3-models/fpnet_0.pt"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
py code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
py prepare --work "$data" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" --splits "$SPL" --procs 14 \
  || { echo "prepare failed" >&2; exit 1; }
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet" --shared "$shared" --data "$data" --ref "$ref")
py cache --code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet" --shared "$shared" \
  || { echo "cache failed" >&2; exit 1; }

mapfile -t AB < <(find "$ds/casmi26-v3-models" -maxdepth 3 -name 'fpnet_*.pt' | sort)
F1="$ds/casmi26-fpnet-full1/fpnet_full1.pt"
F0="$(find "$CASMI_MASTER/datasets" -maxdepth 5 -name 'fpnet_fold0.pt' 2>/dev/null | head -n 1)"
echo "[$(date -Is)] c3_fppub on $(hostname) | A, B: ${AB[*]:-none} | full1: $F1 | fold0: ${F0:-not found}"
if [ -n "$F0" ]; then      # what the fold-safe dataset says about its fold: needed to find the molecules it has not seen
  fd="$(dirname "$F0")"; ls -la "$fd" | cut -c1-160
  cmp -s "$fd/fp_bits.npy" "$ds/casmi26-v2-pool/fp_bits.npy" && echo "fold0: same fingerprint bits as the pool" || echo "fold0: fp_bits.npy differs from the pool's or is missing"
  [ -f "$fd/MODEL_INPUTS.json" ] && head -c 3000 "$fd/MODEL_INPUTS.json" && echo
fi
"$kenv/bin/python" - ${AB[@]+"${AB[@]}"} "$F1" ${F0:+"$F0"} <<'PY'
import sys, torch
for p in sys.argv[1:]:
    try:
        c = torch.load(p, map_location="cpu", weights_only=False)
        print(f"   {p}: nbits {c.get('nbits')} d {c.get('d')} layers {c.get('layers')} ext {c.get('ext')} keys {sorted(k for k in c if k != 'model')}")
    except Exception as e:
        print(f"   {p}: NOT READ {e!r}")
PY

pred() {   # name, models...
  local nm="$1"; shift
  if [ -s "$Q/$nm.csv" ] && [ -s "$Q/$nm.npz" ]; then echo "[$(date -Is)] $nm: predictions already there"; return 0; fi
  for f in "$@"; do [ -s "$f" ] || { echo "[$(date -Is)] $nm: skipped, no file $f"; return 1; }; done
  echo "[$(date -Is)] $nm: predictions for the K3 molecules ($# models; log $R/logs/$nm.pred.log)"
  CUDA_VISIBLE_DEVICES=0 py predict "${common[@]}" --work "$N/w-pred-$nm" --folds=0,1,2,3,4,-1 --out "$Q/$nm.tmp" \
    --models "$@" > "$R/logs/$nm.pred.log" 2>&1 \
    && mv "$Q/$nm.tmp.npz" "$Q/$nm.npz" && mv "$Q/$nm.tmp.csv" "$Q/$nm.csv" \
    || { echo "[$(date -Is)] $nm: PREDICTION FAILED, see $R/logs/$nm.pred.log"; tail -n 5 "$R/logs/$nm.pred.log" | cut -c1-400; return 1; }
}
rc=0
[ "${#AB[@]}" -ge 1 ] && { pred pub-A+B "${AB[@]}" || rc=1; }
pred pub-full1 "$F1" || rc=1
if [ -n "$F0" ]; then
  pred pub-fold0 "$F0" || rc=1
  [ "${#AB[@]}" -ge 1 ] && { pred pub-channel "${AB[@]}" "$F0" || rc=1; }
fi
r="${C3P_REF:-dec+mz+rare+bkt}"; r="${r//+/_}"
s1="$R/models/var360-$r.pt"; s2="$R/models/var360-${r}_s1.pt"
[ -s "$s1" ] && [ -s "$s2" ] && { pred ours-2seeds "$s1" "$s2" || rc=1; }

specs=()
for nm in "var360-$r" "var180-$r"; do [ -s "$Q/$nm.csv" ] && { specs+=("$nm=$Q/$nm"); break; }; done
[ "${#specs[@]}" -eq 1 ] || { echo "no predictions of ours for ${r} (var360- or var180-) in $Q: train it with cluster/c3_fpvar.sh first"; exit 1; }
have() { local x; for x in "${specs[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
for nm in ours-2seeds "var360-${r}_s1" "var180-$r" var180-dec_mz_rare; do
  [ -s "$Q/$nm.csv" ] && ! have "$nm=$Q/$nm" && specs+=("$nm=$Q/$nm")
done
for f in "$Q"/var360-*.csv "$Q"/var180-*bkt*.csv; do      # every model of ours trained with batches by length
  [ -s "$f" ] || continue
  nm="$(basename "$f" .csv)"; case "$nm" in *.tmp) continue ;; esac
  have "$nm=$Q/$nm" || specs+=("$nm=$Q/$nm")
done
[ -s "$R/models/queries.csv" ] && [ -s "$R/models/queries.npz" ] && specs+=("in-use-360m=$R/models/queries")
for nm in pub-channel pub-A+B pub-fold0 pub-full1; do [ -s "$Q/$nm.csv" ] && specs+=("$nm=$Q/$nm"); done
{
  echo "[$(date -Is)] ours (K3 held out) against the public models (trained ON the K3 molecules: their numbers are upper bounds)"
  OMP_NUM_THREADS="${CASMI_CPUS:-8}" "$kenv/bin/python" "$here/c3_fpcmp.py" --data "$data" --bits "$ds/casmi26-v2-pool/fp_bits.npy" \
    --out "$C/fppub" "${specs[@]}"
} 2>&1 | tee "$C/fppub.log"
echo "[$(date -Is)] c3_fppub done (rc $rc)"
exit "$rc"
