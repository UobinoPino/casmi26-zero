#!/usr/bin/env bash
# FPNet-2 (src/casmi26/fpnet2.py): train up to two variants at once, one per L4, for
# CASMI_FPN2_MINUTES (default 240), score each on the bench (the PubChem channel's task on the
# out-of-fold silver and gold molecules), then package and upload each finished variant as the
# private Kaggle dataset robertomanea/casmi26-fpn2-<variant> (base also yields cal; sel is uploaded
# once its three folds sel.0, sel.1, sel.2 exist).
# The bench data (prepare) and the spectrum cache are built once per node (~15 min).
#   bash cluster/submit.sh --name fpn2 --gpus 2 --cpus 32 --mem 160 --hours 6 --no-stage -- bash cluster/fpnet2_job.sh base dec
# or the whole study, five jobs queued one after the other: bash cluster/fpnet2_all.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
minutes="${CASMI_FPN2_MINUTES:-240}"
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh                       # no runs: builds the notebook's environment only
kenv="$CASMI_NODE/kenv"
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
ds="$CASMI_MASTER/datasets/ahmedberatozer"
R="$CASMI_RESULTS/fpn2"; mkdir -p "$R/models"
N="$CASMI_NODE/fpn2"; code="$N/code"; data="$N/data"; shared="$N/shared"; mkdir -p "$N"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
py code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
py prepare --work "$data" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" \
  --splits "$CASMI_RESULTS/splits" --procs 30
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$CASMI_RESULTS/splits" --assignment "$CASMI_RESULTS/splits/splitk_assignment.parquet"
        --shared "$shared" --data "$data" --ref "$ds/casmi26-v3-models/fpnet_0.pt")
py cache --code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet" --shared "$shared"
if [ ! -f "$R/reference.json" ]; then
  f1="$CASMI_RESULTS/models/fpnet-v3-noeval"
  CUDA_VISIBLE_DEVICES=0 py reference "${common[@]}" --work "$N/w-ref" --out "$R/reference.json" --models \
    "shipped=$ds/casmi26-v3-models/fpnet_0.pt,$ds/casmi26-v3-models/fpnet_1.pt" "fpnet1=$f1/fpnet_0.pt,$f1/fpnet_1.pt"
fi
gpu=0; pids=()
for v in "$@"; do
  echo "[$(date -Is)] training $v on GPU $gpu for $minutes min (log: $R/$v.log)"
  CUDA_VISIBLE_DEVICES=$gpu py train "${common[@]}" --variant "$v" --work "$N/w-$v" --out "$R/models/$v.pt" \
    --minutes "$minutes" --workers 12 > "$R/$v.log" 2>&1 &
  pids+=($!); gpu=$((gpu + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for v in "$@"; do echo "== $v"; grep -h "samples/s\|done\|Error\|error" "$R/$v.log" | tail -n 3; done
upload() {
  name="$1"; shift
  py package --variant "$name" --code "$code" --out "$N/pkg-$name" "$@" >/dev/null
  bash cluster/upload_models.sh "robertomanea/casmi26-fpn2-$name" "casmi26 fpn2 $name" "$N/pkg-$name" | tail -n 2
}
for v in "$@"; do
  case "$v" in
    sel.*) ;;
    base) upload base "$R/models/base.pt"; upload cal "$R/models/base_cal.pt" ;;
    *) [ -f "$R/models/$v.pt" ] && upload "$v" "$R/models/$v.pt" ;;
  esac
done
if ls "$R"/models/sel.{0,1,2}.pt >/dev/null 2>&1 && [ ! -f "$R/sel.uploaded" ]; then
  upload sel "$R"/models/sel.0.pt "$R"/models/sel.1.pt "$R"/models/sel.2.pt && touch "$R/sel.uploaded"
fi
py summary "$R" | tee "$R/summary.txt"
exit "$rc"
