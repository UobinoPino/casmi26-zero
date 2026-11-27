#!/usr/bin/env bash
# The public 0.479 notebook (casmi26-midx-exact-dedup-fill: the 0.465 pipeline + neural RRF on ranks 2-25 at 0.75 +
# fragment-check leader moves on the V2 order + documentation prior / exact-key dedup / outsider fill on ranks 2-25)
# as OUR base: its own datasets (the source kernel's metadata), the exact local copy of the notebook we analysed
# (experiments/kaggle/nb/midx.ipynb), GPU on, run once and submitted once. Prints whether the source kernel's current
# code equals our copy (if not, its latest version is not the one we read).
#   bash scripts/ship_midx.sh > kout-logs/casmi26-midx-base.log 2>&1; tail -n 25 kout-logs/casmi26-midx-base.log
set -uo pipefail
NB=experiments/kaggle/nb/midx.ipynb
ref="${SRC:-$(uv run kaggle kernels list -s "casmi26-midx-exact-dedup-fill" --csv 2>/dev/null | awk -F, 'NR>1 && $1 ~ /\/casmi26-midx-exact-dedup-fill$/ {print $1; exit}')}"
[ -n "$ref" ] || { echo "the source kernel was not found by search: rerun with SRC=owner/slug (from its Kaggle URL)"; exit 1; }
echo "source kernel: $ref"
chk="/tmp/midx-src"; rm -rf "$chk"; mkdir -p "$chk"
uv run kaggle kernels pull "$ref" -p "$chk" -m >/dev/null 2>&1 && uv run python - "$chk" "$NB" <<'PY'
import glob, hashlib, json, sys
code = lambda p: hashlib.sha256("\n".join("".join(c["source"]) for c in json.load(open(p))["cells"] if c["cell_type"] == "code").encode()).hexdigest()
src = [p for p in glob.glob(sys.argv[1] + "/*.ipynb")]
m = json.load(open(sys.argv[1] + "/kernel-metadata.json"))
print("source datasets:", m.get("dataset_sources"), "| gpu", m.get("enable_gpu"), "| kernels", m.get("kernel_sources"))
print("source code == our copy:", bool(src) and code(src[0]) == code(sys.argv[2]))
PY
FORCE_GPU=1 bash scripts/adopt_file.sh "$ref" casmi26-midx-base "midx 0.479 public notebook as our base (unchanged)" "$NB"
