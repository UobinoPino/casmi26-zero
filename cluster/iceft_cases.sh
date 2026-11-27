#!/usr/bin/env bash
# Offline check of a fine-tuned ICEBERG inside V16: the honest cases (cluster/dg16_cases.sh) on the folds the model
# never saw (default fold 0, for the fold-safe ice-i-f0 model), with casmi26-iceberg's ckpt/gen.pt and ckpt/inten.pt
# replaced, runs named dg16chk-full1ABDpc-iceft-...; then compare with: bash cluster/ext_report.sh -iceft
#   bash cluster/submit.sh --name icecases --gpus 2 --cpus 48 --mem 200 --hours 16 --no-stage -- env MODEL=enveda/ice-i-f0-best bash cluster/iceft_cases.sh [CASES]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
M="/work/$USER/mspred-models/${MODEL:-enveda/ice-i-f0-best}"
[ -f "$M/gen.pt" ] && [ -f "$M/inten.pt" ] || { echo "no weights in $M" >&2; exit 2; }
b=dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-iceberg/ckpt
export E1CHK_OVR="$b/gen.pt=$M/gen.pt $b/inten.pt=$M/inten.pt" E1CHK_SUFFIX="${SUFFIX:--iceft}" FOLDS="${FOLDS:-0}" E1CHK_GPU_NEED=0
cases=("$@"); [ ${#cases[@]} -gt 0 ] || cases=(c2e c2 c2pe c2p)
exec bash "$here/dg16_cases.sh" "${cases[@]}"
