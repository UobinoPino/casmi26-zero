#!/usr/bin/env bash
# The 67M natural-product-like library as a candidate source for class 3 (CPU only). cluster/c3.sh measured that it
# holds 14 % of the class-3 answers among ~900 structures of the same formula; missing: where our fingerprint model
# (the honest K3 FPNet, the score that ranks every other candidate of ours) puts the answer among them. Every K3
# molecule with honest logits can tell, so the ranking is measured on ~1200 molecules, not on 36.
# Needs the node that holds the library (/scratch_local/$USER/c3/np67: gpu01, where c3.sh downloaded it).
#   bash cluster/submit.sh --name c3np67 --host gpu01 --cpus 28 --mem 64 --hours 6 --no-stage -- bash cluster/c3_np67rank.sh
#   C3R_N=1200 molecules (all of class 3 + others at random)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, code, F, ds, P
C="$R0/c3"; X="/scratch_local/$USER/c3"
f67=(); for f in "$X"/np67/*; do [[ -f "$f" && "$f" != *.part ]] && f67+=("$f"); done
[ ${#f67[@]} -gt 0 ] || { echo "no 67M file in $X/np67 on $(hostname): run with --host gpu01 (C3_STEPS=np67 bash cluster/c3.sh downloads it)" >&2; exit 1; }
echo "[$(date -Is)] c3_np67rank on $(hostname): ${f67[*]}"
PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" np67-rank --set "$C/c3_set.parquet" --file "${f67[@]}" \
  --out "$C/np67_rank.parquet" --fp-npz "$F.npz" --fp-csv "$F.csv" --code "$code" --bits "$ds/casmi26-v2-pool/fp_bits.npy" \
  --n "${C3R_N:-1200}" --procs "$((P > 4 ? P - 2 : 2))" 2>&1 | tee "$C/np67_rank.log"
echo "[$(date -Is)] c3_np67rank done"
