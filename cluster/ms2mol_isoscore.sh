#!/usr/bin/env bash
# Can m4a rank same-formula isomers better than the fragment score? (ms2mol_isoscore.py; the test before building an
# rr3-style overlay). Three test sets, each true structure among up to 49 same-formula database/training structures:
# the held-out split (500 molecules), its enveda-180 part, the enveda-np-examples proxy (209).
#   bash cluster/submit.sh --name msiso --host gpu01 --gpus 1 --cpus 8 --mem 64 --hours 3 --no-stage -- bash cluster/ms2mol_isoscore.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
D="$DIFFMS_DATA/allpos5" P="$DIFFMS_DATA/proxy-np2" RUNS="/scratch_local/$USER/ms2mol-runs"
CK="${CKPT:-$RUNS/m4a/best.pt}" O="$CASMI_RESULTS/ms2mol/isoscore"
mkdir -p "$O"
run() {   # run NAME DATA [args...]
  local name="$1" data="$2"; shift 2
  echo "[$(date -Is)] $name"
  "$DIFFMS_PY" "$here/ms2mol_isoscore.py" --data "$data" --db "$D/db.parquet" --ckpt "$CK" --out "$O/$name" "$@" 2>&1 |
    grep --line-buffered -E "^ISOSCORE|Error|Traceback" || true
  python3 - "$O/$name/isoscore.json" <<'PY' || true
import json, sys
r = json.load(open(sys.argv[1]))
print(f"  n {r['n']}, median group {r['group_median']}, random MRR {r['random_mrr']}")
for k, v in r["all"].items():
    g = r["group_ge_5"].get(k, {})
    print(f"  {k:8s} MRR {v['mrr']:.3f} top1 {v['top1']:.3f} | groups>=5: MRR {g.get('mrr', 0):.3f} top1 {g.get('top1', 0):.3f}")
PY
}
if [ "${HARD:-0}" = 1 ]; then      # decoys = the most similar same-formula structures (closer to a real candidate list)
  run heldout-hard "$D" --split test --limit 500 --hard
  run proxy-hard "$P" --split test --limit 0 --hard
else
  run heldout "$D" --split test --limit 500
  run heldout-enveda180 "$D" --split test --limit 500 --libs enveda-180
  run proxy "$P" --split test --limit 0
fi
echo "[$(date -Is)] done"
