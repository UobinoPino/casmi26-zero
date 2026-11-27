#!/usr/bin/env bash
# New baseline: the 0.485 and 0.486 public notebooks re-run on our account exactly as downloaded (public page scores
# have not always reproduced here: 0.478 pages gave 0.468 and 0.476), and their combination (0.485 + the 0.486's rr3
# isomer reranker). Each runs through scripts/adopt_file.sh: the source kernel gives the metadata (competition, GPU,
# image, its datasets and kernel outputs), our local notebook file replaces its code. Logs in kout-logs/.
#   S485=owner/slug S486=owner/slug bash scripts/ship_base3.sh [b485 b486 combo]     (default: all three, in parallel)
set -uo pipefail
: "${S485:?set S485=owner/slug of the 0.485 notebook (its Kaggle URL)}"
: "${S486:?set S486=owner/slug of the 0.486 notebook}"
# accept a pasted URL too: keep owner/slug only (no https://www.kaggle.com/code/, no ?scriptVersionId=...)
slug() { local x="${1#*kaggle.com/code/}"; x="${x%%\?*}"; x="${x%/}"; echo "$x"; }
S485=$(slug "$S485"); S486=$(slug "$S486")
echo "sources: 0.485 = $S485 | 0.486 = $S486"
NB=experiments/kaggle/nb
mkdir -p kout-logs
which=("${@:-b485 b486 combo}"); which=(${which[@]})
# the datasets the 0.486 notebook attaches that the 0.485 one does not (heliosli's rr3 package)
extra() {
  local d=/tmp/ship-base3-meta; rm -rf "$d"; mkdir -p "$d/a" "$d/b"
  uv run kaggle kernels pull "$S485" -p "$d/a" -m >/dev/null && uv run kaggle kernels pull "$S486" -p "$d/b" -m >/dev/null || return 1
  uv run python - "$d/a/kernel-metadata.json" "$d/b/kernel-metadata.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(" ".join(x for x in b.get("dataset_sources", []) if x not in a.get("dataset_sources", [])))
PY
}
for w in "${which[@]}"; do
  case "$w" in
    b485) bash scripts/adopt_file.sh "$S485" casmi26-b485 "0.485 notebook verbatim" "$NB/base_0485.ipynb" > kout-logs/casmi26-b485.log 2>&1 & ;;
    b486) bash scripts/adopt_file.sh "$S486" casmi26-b486 "0.486 notebook verbatim" "$NB/base_0486.ipynb" > kout-logs/casmi26-b486.log 2>&1 & ;;
    combo)
      add=$(extra) || { echo "could not read the two notebooks' metadata"; exit 1; }
      echo "combo: datasets added from the 0.486 notebook: ${add:-none}"
      ADD_DATASETS="$add" bash scripts/adopt_file.sh "$S485" casmi26-combo-rr3 "0.485 + rr3 isomer reranker" \
        "$NB/combo_0485_rr3.ipynb" > kout-logs/casmi26-combo-rr3.log 2>&1 & ;;
    *) echo "unknown: $w (b485, b486, combo)"; exit 2 ;;
  esac
  sleep 90      # Kaggle runs two GPU sessions at a time; adopt_file.sh waits for a free one
done
echo "started: ${which[*]} (follow: tail -f kout-logs/casmi26-{b485,b486,combo-rr3}.log)"
wait
for f in kout-logs/casmi26-b485.log kout-logs/casmi26-b486.log kout-logs/casmi26-combo-rr3.log; do
  [ -f "$f" ] && { echo "== $f"; grep -E "datasets|attached|submit|refused|failed|ERROR" "$f" | tail -n 5; }
done
