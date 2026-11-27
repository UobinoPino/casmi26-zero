#!/usr/bin/env bash
# The new baseline: the 0.487 notebook (casmi26-v589-alex0484-extlib) in its safe-runtime copy
# (experiments/kaggle/nb/base_0487safe.ipynb), with the inputs that version had: the competition data, its datasets,
# and popwenman's casmi26-scorer-train-v80 kernel output (the second neural scorer).
# Source metadata: S487=owner/slug of the 0.487 notebook if you know it; otherwise ozertuu's notebook, minus the two
# inputs the 0.487 version does not have (the LOTUS candidates, which would switch on a backfill it never ran, and
# ozertuu's scorer dataset). The final dataset list is printed before the push.
#   [S487=owner/slug] bash scripts/ship_base0487.sh > kout-logs/casmi26-base0487.log 2>&1; tail -n 40 kout-logs/casmi26-base0487.log
# NB: another notebook file with the same inputs (base_0492.ipynb). SLUG / MSG: another kernel name and submission message; APPEND_CELL=FILE.py: a cell after the last one (a probe:
# scripts/ship_rank_probes.sh). Without them: the base itself.
set -uo pipefail
SRC="${S487:-ozertuu/0-485-sota-casmi26-from-peaks-to-structures}"
SLUG="${SLUG:-casmi26-base0487}"
SRC="${SRC#*kaggle.com/code/}"; SRC="${SRC%%\?*}"; SRC="${SRC%/}"
d="/tmp/ship-$SLUG-meta"; rm -rf "$d"; mkdir -p "$d"
uv run kaggle kernels pull "$SRC" -p "$d" -m >/dev/null || { echo "could not pull $SRC"; exit 1; }
DS=$(uv run python - "$d/kernel-metadata.json" "${S487:+keep}" <<'PY'
import json, sys, re
m = json.load(open(sys.argv[1])); keep_all = len(sys.argv) > 2 and sys.argv[2] == "keep"
ds = [x for x in m.get("dataset_sources", []) if x.strip()]
drop = [] if keep_all else [x for x in ds if re.search(r"lotus|scorer", x, re.I)]
print(" ".join(x for x in ds if x not in drop))
print("dropped: " + (", ".join(drop) or "none"), file=sys.stderr)
PY
)
echo "source $SRC | datasets: $DS"
DATASETS="$DS" ADD_KERNELS="popwenman/casmi26-scorer-train-v80" FORCE_GPU=1 bash scripts/adopt_file.sh "$SRC" "$SLUG" \
  "${MSG:-0.487 notebook (TAU 0.80), safe-runtime copy, v80 scorer attached}" "${NB:-experiments/kaggle/nb/base_0487safe.ipynb}" "$@"   # "$@": notebook edits "OLD=>NEW"
grep -ho 'OURS BUNDLE READY[^"\\]*\|OURS: private[^"\\]*\|ENSEMBLE[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | head -3
