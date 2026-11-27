#!/usr/bin/env bash
# Board probe of the simulated-spectra library: a notebook of ONE cell (scripts/cells/gl_lib_probe.py), no pipeline.
# For each test molecule with an [M+H]+ spectrum, the library structures of its mass (every usable COCONUT structure,
# dataset robertomanea/casmi26-glsim from cluster/gl_lib_pack.sh) ordered by the similarity of their simulated spectrum
# to the measured ones. The run takes minutes; ONE SUBMISSION per probe, sent as soon as the commit run ends (when the
# day's five are used, the launcher tries again every 10 minutes until Kaggle takes it).
#   gll    the 25 best library candidates
#          around 0.02 or less  the lane holds nothing: closed
#          0.10 or more         a lane of its own; next: its candidates that the 0.509 list does not hold
#   gll1   only the best one (not in the default set): the share of molecules the library answers at rank 1
#   0.000  the probe did not run in the scoring run; it is not a result
# The commit run prints "GLL PROBE {...}": molecules with an [M+H]+ spectrum, answered, candidates per molecule.
# Only the notebook's metadata (competition, image) come from the public 0.509 notebook; its datasets are not attached.
#   bash scripts/ship_gll_probe.sh [gll gll1] > kout-logs/gll-probe.log 2>&1; tail -n 6 kout-logs/gll-probe.log
set -uo pipefail
cd "$(dirname "$0")/.."
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(gll)
SRC="${S509:-ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products}"
DS="${GLL_DATASET:-robertomanea/casmi26-glsim}"
what() {
  case "$1" in
    gll) echo "simulated COCONUT library searched by mass, the 25 best" ;;
    gll1) echo "simulated COCONUT library searched by mass, only the best" ;;
    *) return 1 ;;
  esac
}
for m in "${probes[@]}"; do
  what "$m" >/dev/null || { echo "unknown probe $m (gll, gll1)"; exit 2; }
done
uv run python -c "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" scripts/cells/gl_lib_probe.py \
  || { echo "scripts/cells/gl_lib_probe.py does not parse"; exit 1; }
uv run kaggle datasets files "$DS" 2>&1 | grep -q "gl_lib_mass" \
  || { echo "the dataset $DS does not list gl_lib_mass.npy yet (not uploaded, or Kaggle is still processing it): not shipped"; exit 1; }
mkdir -p kout-logs
for m in "${probes[@]}"; do
  slug="casmi26-probe-$m"; nb="/tmp/$slug.ipynb"
  uv run python - scripts/cells/gl_lib_probe.py "$nb" "$m" <<'PY' || exit 1
import json, sys
code = f"PROBE_MODE = '{sys.argv[3]}'\n" + open(sys.argv[1], encoding="utf-8").read()
nb = {"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": code.splitlines(True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
print("notebook of one cell:", sys.argv[2], len(code), "chars")
PY
  echo "==> probe $m: kernel robertomanea/$slug, log kout-logs/$slug.log"
  DATASETS="$DS" bash scripts/adopt_file.sh "$SRC" "$slug" "library probe $m: $(what "$m")" "$nb" > "kout-logs/$slug.log" 2>&1
done
echo "==> all done:"
for m in "${probes[@]}"; do
  slug="casmi26-probe-$m"
  echo "$m: $(grep -ho 'GLL PROBE.\{0,900\}' "kout-$slug"/*.log 2>/dev/null | sed -e 's/\\n.*$//' -e 's/\\"/"/g' | head -n 1)"
  echo "    $(grep -h 'Successfully submitted\|the run failed\|push failed\|could not pull\|not shipped' "kout-logs/$slug.log" | tail -n 1 | cut -c1-200)"
done
