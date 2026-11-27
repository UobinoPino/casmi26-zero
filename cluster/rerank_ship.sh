#!/usr/bin/env bash
# The unified reranker's shipped form: trained on the honest cases' rows of folds 0-4 (casmi26.rerank
# build), at the calibrated class mix, with only the channels' ranks and list memberships (the
# variant that kept most of the offline gain and depends least on which FPNet models produced the
# lists), then uploaded with the code that applies it as the PRIVATE Kaggle dataset
# robertomanea/casmi26-rerank (model trained on competition data: CC BY-NC, stays private).
#   bash cluster/submit.sh --name rrship --cpus 16 --mem 64 --hours 2 --no-stage -- bash cluster/rerank_ship.sh
# Then, on the laptop: bash scripts/ship_rerank.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
O="$CASMI_RESULTS/rerank"; mkdir -p "$O"
W="both=0.29 e1only=0.056 e2only=0.14 pc=0.005"
R="$CASMI_RESULTS/rerank_rows.parquet"
# the shipped variant (model.txt) and the three ablations, for leaderboard comparisons
# (scripts/ship_rerank_variants.sh): every feature, no library features, no Engine 1 inputs
uv run python -m casmi26.rerank train --rows "$R" --weights $W --keep _rank in_ n_ --drop e1f_ --out "$O/model_ranks.txt"
uv run python -m casmi26.rerank train --rows "$R" --weights $W --out "$O/model_all.txt"
uv run python -m casmi26.rerank train --rows "$R" --weights $W --drop e1f_lib --out "$O/model_nolib.txt"
uv run python -m casmi26.rerank train --rows "$R" --weights $W --drop e1f_ --out "$O/model_noe1.txt"
d="$CASMI_NODE/rerank-dataset"; rm -rf "$d"; mkdir -p "$d/casmi26"
printf '"""casmi26: only what the reranker needs on Kaggle."""\n' > "$d/casmi26/__init__.py"
cp src/casmi26/metric.py src/casmi26/rerank.py "$d/casmi26/"
cp "$O/model_ranks.txt" "$d/model.txt"
for v in all nolib noe1; do cp "$O/model_$v.txt" "$d/model_$v.txt"; done
git rev-parse HEAD > "$d/COMMIT"
bash cluster/upload_models.sh robertomanea/casmi26-rerank "casmi26 rerank" "$d"
