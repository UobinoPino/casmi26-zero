#!/usr/bin/env bash
# The 67M library as a Kaggle dataset (CPU only): c3.py np67-index turns the library's SMILES file into one parquet
# file sorted by exact mass (mass, formula, SMILES; small row groups), so the notebook finds a molecule's same-formula
# structures in a second instead of reading 100M lines. Uploaded as the private dataset robertomanea/casmi26-np67.
# Needs the node that holds the library (/scratch_local/$USER/c3/np67: gpu01).
#   bash cluster/submit.sh --name c3np67idx --host gpu01 --cpus 28 --mem 64 --hours 4 --no-stage -- bash cluster/c3_np67idx.sh
#   C3I_UPLOAD=0: build only
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, P
C="$R0/c3"; X="/scratch_local/$USER/c3"; D="$X/np67idx"; mkdir -p "$D"
f67=(); for f in "$X"/np67/*; do [[ -f "$f" && "$f" != *.part ]] && f67+=("$f"); done
[ ${#f67[@]} -gt 0 ] || { echo "no 67M file in $X/np67 on $(hostname): run with --host gpu01" >&2; exit 1; }
echo "[$(date -Is)] c3_np67idx on $(hostname): ${f67[*]} -> $D"
if [ ! -s "$D/np67_index.json" ]; then
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" np67-index --file "${f67[@]}" --out "$D/np67_index.parquet" \
    --procs "$((P > 4 ? P - 2 : 2))" 2>&1 | tee "$C/np67_index.log"
fi
[ -s "$D/np67_index.json" ] || { echo "the index was not written" >&2; exit 1; }
cat "$D/np67_index.json"; echo
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-np67", "id": "robertomanea/casmi26-np67", "licenses": [{"name": "other"}],
 "subtitle": "67M natural-product-like structures (Tay et al. 2023), sorted by mass"}
META
ls -la "$D"; du -sh "$D"
if [ "${C3I_UPLOAD:-1}" = 1 ]; then
  cd "$CASMI_REPO"
  if uv run --group dev kaggle datasets files robertomanea/casmi26-np67 >/dev/null 2>&1; then
    uv run --group dev kaggle datasets version -p "$D" -m "67M library index ($(date -I))" --dir-mode skip
  else
    uv run --group dev kaggle datasets create -p "$D" --dir-mode skip
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_0492_c3np67.sh"
fi
echo "[$(date -Is)] c3_np67idx done"
