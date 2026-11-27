#!/usr/bin/env bash
# Upload our two-tower model (cluster/tt.py + <name>_best.pt) as the PRIVATE Kaggle dataset robertomanea/casmi26-tt,
# for the test-time variant tt2 (scripts/ship_tta.sh tt2). Login node or any job: no GPU needed.
#   bash cluster/tt_upload.sh tta2
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
# env.sh selects node-local scratch for training, unavailable on login01.
# Uploads need only Kaggle: use its isolated tool environment and a home cache,
# avoiding the project's training dependencies and the shared /work quota.
export UV_CACHE_DIR="$HOME/.cache/uv"
kg() { uv tool run --from kaggle --with six kaggle "$@"; }
M="${1:-tta2}"; D="$CASMI_RESULTS/tt-kaggle"
ck="$CASMI_RESULTS/tt/$M/best.pt"; [ -f "$ck" ] || ck="/scratch_local/$USER/tt-runs/$M/best.pt"
[ -f "$ck" ] || { echo "no best.pt for $M" >&2; exit 2; }
rm -rf "$D"; mkdir -p "$D"
cp "$here/tt.py" "$D/tt.py"; cp "$ck" "$D/${M}_best.pt"
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-tt", "id": "robertomanea/casmi26-tt", "licenses": [{"name": "CC0-1.0"}]}
META
ls -la "$D"
cd "$CASMI_REPO"
kg --version
if kg datasets files robertomanea/casmi26-tt >/dev/null 2>&1; then
  kg datasets version -p "$D" -m "$M ($(date -I))"
else
  kg datasets create -p "$D"
fi
echo "uploaded: give Kaggle a few minutes to process it, then on the laptop: bash scripts/ship_tta.sh tt2"
