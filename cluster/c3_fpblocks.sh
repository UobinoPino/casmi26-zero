#!/usr/bin/env bash
# The fingerprint model's seven bit families on the K3 molecules (docs/FPNET_ANALISI.md, A1): how well each family is
# predicted, what each is worth for retrieval in the PubChem window, and seven weights fitted and judged out of fold.
# CPU only, a few minutes; needs the bench that casmi26.fpnet2 prepare left on gpu01 and the K3 model's query logits.
#   bash cluster/submit.sh --name c3fpblk --host gpu01 --cpus 4 --mem 48 --hours 1 --no-stage -- bash cluster/c3_fpblocks.sh
# Result: $CASMI_RESULTS/c3/fp_blocks.log and fp_blocks.json
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
kenv="$CASMI_NODE/kenv"; [ -x "$kenv/bin/python" ] || { echo "no $kenv on $(hostname): run with --host gpu01" >&2; exit 1; }
ds="$CASMI_MASTER/datasets/ahmedberatozer"
F="$CASMI_RESULTS/engine1-fp-k3/models/queries"; D="$CASMI_NODE/fpn2-k3/data-v2"; C="$CASMI_RESULTS/c3"; mkdir -p "$C"
for f in "$F.npz" "$F.csv" "$D/bench_meta.csv" "$D/bench_off.npy" "$D/bench_fp.npy"; do [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }; done
OMP_NUM_THREADS="${CASMI_CPUS:-4}" "$kenv/bin/python" "$here/c3_fpblocks.py" --fp-npz "$F.npz" --fp-csv "$F.csv" --data "$D" \
  --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$C/fp_blocks" 2>&1 | tee "$C/fp_blocks.log"
