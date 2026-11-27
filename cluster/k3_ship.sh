#!/usr/bin/env bash
# Fit the ranker of the first board test (list ranks + ONE two-tower model's scores, no other feature), print its
# out-of-fold table (the prediction to write down), and upload what the Kaggle cell needs as the PRIVATE dataset
# robertomanea/casmi26-k3: tt.py, <model>_best.pt, k3_ranker.json, k3_features.json. Run on the node that holds
# /scratch_local/$USER/k3-proto (cluster/k3_tt_proto.sh made it).
#   bash cluster/submit.sh --name k3ship --host gpu01 --cpus 16 --mem 64 --hours 2 --no-stage -- bash cluster/k3_ship.sh tta
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
M="${1:-tta}"; W="/scratch_local/$USER/k3-proto"; D="$CASMI_RESULTS/k3-kaggle"; kenv="$CASMI_NODE/kenv"
runs="$CASMI_RESULTS/runs/dg16chk-full1ABDpc-gold-silver-c2*-f[0-4]"
for f in "$W/rows.parquet" "$W/scores_$M.parquet" "$CASMI_RESULTS/tt/$M/best.pt"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 2; }; done
rm -rf "$D"; mkdir -p "$D"
"$kenv/bin/python" -c "
import pandas as pd, sys
w, m = sys.argv[1], sys.argv[2]
pd.read_parquet(f'{w}/scores_{m}.parquet').rename(columns={'tt_fp': f'{m}_fp', 'tt_cos': f'{m}_cos'}).to_parquet(f'{w}/scores_only_{m}.parquet', index=False)" "$W" "$M"
cd "$CASMI_REPO"
# an older xgboost writes the model: every later version (Kaggle's) reads it
# shellcheck disable=SC2086
uv run --with "xgboost==2.1.4" python cluster/k3_rank_proto.py $runs --rows-cache "$W/rows.parquet" --extra "$W/scores_only_$M.parquet" \
  --save-model "$D" --out "$CASMI_RESULTS/k3_proto_ship.json"
cp "$here/tt.py" "$D/tt.py"; cp "$CASMI_RESULTS/tt/$M/best.pt" "$D/${M}_best.pt"
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-k3", "id": "robertomanea/casmi26-k3", "licenses": [{"name": "CC0-1.0"}]}
META
ls -la "$D"
if uv run --group dev kaggle datasets files robertomanea/casmi26-k3 >/dev/null 2>&1; then
  uv run --group dev kaggle datasets version -p "$D" -m "ranker: list ranks + $M ($(date -I))"
else
  uv run --group dev kaggle datasets create -p "$D"
fi
echo "uploaded: wait a few minutes for Kaggle to process the dataset, then on the laptop: bash scripts/ship_k3.sh"
