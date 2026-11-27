#!/usr/bin/env bash
# Decoder line (BART): the Kaggle dataset robertomanea/casmi26-bart for cluster/c3_bart_kaggle.py. The checkpoints
# (without their training state, about 0.6 GB each), the corpus's formula table (formula, mass, how many structures)
# and a manifest; then the upload. The checkpoints are on gpu01's own disk, so the job runs there.
#   bash cluster/submit.sh --name c3bartpack --host gpu01 --cpus 4 --mem 32 --hours 1 --no-stage -- bash cluster/c3_bart_pack.sh
#   C3P_CKPTS="ft3_b/best ft2_a/best" (under /scratch_local/$USER/c3/bart/runs, without .pt) | C3P_UPLOAD=0: no upload
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
C="$CASMI_RESULTS/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; RO="${C3P_RUNS:-$X/bart/runs}"; D="$X/bart/kaggle-ds"; mkdir -p "$D"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; fpy="$fenv/bin/python"
[ -x "$fpy" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
chk="import torch, pyarrow, pandas"
fpp=""
if PYTHONPATH="$X/frigid_site" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/bart/pylib"; fi
files=()
for c in ${C3P_CKPTS:-ft3_b/best ft2_a/best}; do
  [ -s "$RO/$c.pt" ] || { echo "no $RO/$c.pt" >&2; exit 1; }
  files+=("$RO/$c.pt")
done
echo "[$(date -Is)] c3_bart_pack on $(hostname): ${files[*]} -> $D"
rm -f "$D"/bart_*.pt "$D"/formulas.npz "$D"/bart_manifest.json
PYTHONPATH="$fpp" "$fpy" "$here/c3_bart.py" pack --ckpt "${files[@]}" --corpus "$O" --out "$D" || { echo "pack failed" >&2; exit 1; }
cat "$D/bart_manifest.json"; echo
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-bart", "id": "robertomanea/casmi26-bart", "licenses": [{"name": "other"}],
 "subtitle": "Fingerprint-to-structure decoder (BART) and its formula table"}
META
ls -la "$D"; du -sh "$D"
if [ "${C3P_UPLOAD:-1}" = 1 ]; then
  cd "$CASMI_REPO"
  if uv run --group dev kaggle datasets files robertomanea/casmi26-bart >/dev/null 2>&1; then
    uv run --group dev kaggle datasets version -p "$D" -m "decoder checkpoints ($(date -I))" --dir-mode skip
  else
    uv run --group dev kaggle datasets create -p "$D" --dir-mode skip
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_0500_c3bart.sh"
fi
echo "[$(date -Is)] c3_bart_pack done"
