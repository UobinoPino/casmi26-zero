#!/usr/bin/env bash
# Separate public-trained MIST/FRIGID experiment; the original 0.492 and demo paths are unchanged.
# DRY=1 builds the notebook only. Otherwise checks dataset readiness, pushes, waits and submits.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=experiments/kaggle/nb/base_0492_frigid_public.ipynb
SLUG="${SLUG:-casmi26-0492-frigid-public}"
FRIGID_DATASET="${FRIGID_DATASET:-robertomanea/casmi26-frigid-public}"
AT="${AT:-2}"                       # AT=3: the candidate goes to rank 3, ranks 1 and 2 stay as the 0.492's
[ "$AT" = 2 ] || SLUG="${SLUG}-r$AT"
uv run python scripts/nb_frigid_public.py --base experiments/kaggle/nb/base_0492.ipynb --out "$OUT" --at "$AT"
[ -z "${DRY:-}" ] || { echo "DRY: built $OUT for $SLUG"; exit 0; }
kg() { uv tool run --from kaggle --with six kaggle "$@"; }
if status="$(kg datasets status "$FRIGID_DATASET" 2>&1)"; then :; else
  rc=$?; printf 'Cannot check %s:\n%s\n' "$FRIGID_DATASET" "$status" >&2; exit "$rc"
fi
if ! printf '%s\n' "$status" | grep -qi ready; then
  printf 'Dataset %s is not processed yet:\n%s\n' "$FRIGID_DATASET" "$status" >&2; exit 1
fi
SRC="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
SRC="${SRC#*kaggle.com/code/}"; SRC="${SRC%%\?*}"; SRC="${SRC%/}"
meta="$(mktemp -d -t frigid-public-meta.XXXXXX)"
trap 'rm -rf -- "$meta"' EXIT
kg kernels pull "$SRC" -p "$meta" -m >/dev/null
datasets="$(uv run python - "$meta/kernel-metadata.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(' '.join(x for x in m.get('dataset_sources', []) if x.strip()))
PY
)"
DATASETS="$datasets" ADD_DATASETS="${ADD_DATASETS:+$ADD_DATASETS }$FRIGID_DATASET" \
ADD_KERNELS="popwenman/casmi26-scorer-train-v80${ADD_KERNELS:+ $ADD_KERNELS}" FORCE_GPU=1 \
bash scripts/adopt_file.sh "$SRC" "$SLUG" \
  "0.492 + public trained MIST/FRIGID (candidate at rank $AT, sim>=0.7)" "$OUT"
