#!/usr/bin/env bash
# A fine-tuned ICEBERG (weights in the runner's form, cluster/mspred_iceberg.sh / mspred_ice_eval.sh) as the PRIVATE
# Kaggle dataset robertomanea/casmi26-iceberg-ft (trained on competition data: stays private): ice_ft_gen.pt,
# ice_ft_inten.pt (names V16's find() never matches), ICE_FT_MANIFEST.json (hashes, which ckpt file each replaces, the
# model's name) and scripts/ice_ft_apply.py, which the notebook runs (scripts/ship_iceft_dg16.sh).
#   bash cluster/submit.sh --name iceship --cpus 4 --mem 16 --hours 1 --no-stage --wait -- env MODEL=enveda/ice-i-f0-best bash cluster/ice_ft_ship.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
M="/work/$USER/mspred-models/${MODEL:?MODEL=DATA/RUN}"
[ -f "$M/gen.pt" ] && [ -f "$M/inten.pt" ] || { echo "no weights in $M" >&2; exit 2; }
d="$CASMI_NODE/iceft-dataset"; rm -rf "$d"; mkdir -p "$d"
cp "$M/gen.pt" "$d/ice_ft_gen.pt"; cp "$M/inten.pt" "$d/ice_ft_inten.pt"
cp scripts/ice_ft_apply.py "$d/ice_ft_apply.py"
uv run python - "$d" "$MODEL" "$(git rev-parse HEAD)" <<'PY'
import hashlib, json, sys
from pathlib import Path
d, model, commit = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sha = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("ice_ft_gen.pt", "ice_ft_inten.pt")}
m = {"model": model, "commit": commit, "ckpt": {"ckpt/gen.pt": "ice_ft_gen.pt", "ckpt/inten.pt": "ice_ft_inten.pt"}, "sha256": sha}
(d / "ICE_FT_MANIFEST.json").write_text(json.dumps(m, indent=1))
print(json.dumps(m, indent=1))
PY
bash cluster/upload_models.sh robertomanea/casmi26-iceberg-ft "casmi26 iceberg fine-tuned" "$d"
