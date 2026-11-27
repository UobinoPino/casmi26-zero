#!/usr/bin/env bash
# FP4's offline stand-in: two fingerprint voices mixed on the K3 molecules (cluster/c3_fpmix.py). Default: A = the model
# in use (the public recipe trained by us without the K3 molecules, 360 minutes), B = our best recipe trained the same
# way (dec+mz+rare+bkt+c2). The table says which weight of B is best and what the mix gains over each voice alone;
# the public models themselves cannot be used here (they were trained on the K3 molecules).
# CPU only, a few minutes; on the node that holds the predictions (/scratch_local/$USER/c3/fpvar: gpu01).
#   bash cluster/submit.sh --name c3fpmix --host gpu01 --cpus 8 --mem 32 --hours 1 --no-stage -- bash cluster/c3_fpmix.sh
#   C3M_A="name=prefix[,prefix]" C3M_B="name=prefix[,prefix]" other voices | C3M_W="0.25 0.5 1 2" | arguments: passed on (--limit 300)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
kenv="$CASMI_NODE/kenv"; ds="$CASMI_MASTER/datasets/ahmedberatozer"
R="$CASMI_RESULTS/engine1-fp-k3"; Q="/scratch_local/$USER/c3/fpvar"; C="$CASMI_RESULTS/c3"; data="$CASMI_NODE/fpn2-k3/data-v2"
A="${C3M_A:-in-use-360m=$R/models/queries}"
B="${C3M_B:-bkt+c2=$Q/var360-dec_mz_rare_bkt_c2}"
[ -x "$kenv/bin/python" ] && [ -s "$data/bench_meta.csv" ] || { echo "no $kenv or $data on $(hostname): run on gpu01" >&2; exit 1; }
for s in "$A" "$B"; do
  IFS=, read -ra ps <<< "${s#*=}"
  for p in "${ps[@]}"; do [ -s "$p.npz" ] && [ -s "$p.csv" ] || { echo "no predictions $p.npz / .csv; there are:" >&2; ls "$Q" | grep npz | head -40 >&2; exit 1; }; done
done
echo "[$(date -Is)] c3_fpmix on $(hostname): A $A | B $B"
OMP_NUM_THREADS="${CASMI_CPUS:-8}" "$kenv/bin/python" "$here/c3_fpmix.py" --data "$data" --bits "$ds/casmi26-v2-pool/fp_bits.npy" \
  --out "$C/fpmix" "$A" "$B" --weights ${C3M_W:-0.25 0.5 1 2} "$@" 2>&1 | tee "$C/fpmix.log"
echo "[$(date -Is)] c3_fpmix done: $C/fpmix.log"
