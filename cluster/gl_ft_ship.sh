#!/usr/bin/env bash
# A fine-tuned GLACIER (runner-form weights, cluster/mspred_glacier.sh) as the PRIVATE Kaggle dataset
# robertomanea/casmi26-glacier-ft (SLUG: another dataset, e.g. casmi26-glacier-ctr for the contrastive model):
# gl_ft_glacier.pt, GL_FT_MANIFEST.json and scripts/gl_ft_apply.py (see ice_ft_ship.sh).
#   bash cluster/submit.sh --name glship --cpus 4 --mem 16 --hours 1 --no-stage --wait -- env MODEL=enveda/gl-f0 bash cluster/gl_ft_ship.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
M="/work/$USER/mspred-models/${MODEL:?MODEL=DATA/RUN}"
[ -f "$M/glacier.pt" ] || { echo "no weights in $M" >&2; exit 2; }
d="$CASMI_NODE/glft-dataset"; rm -rf "$d"; mkdir -p "$d"
cp "$M/glacier.pt" "$d/gl_ft_glacier.pt"; cp scripts/gl_ft_apply.py "$d/gl_ft_apply.py"
uv run python - "$d" "$MODEL" "$(git rev-parse HEAD)" <<'PY'
import hashlib, json, sys
from pathlib import Path
d, model, commit = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
m = {"model": model, "commit": commit, "ckpt": {"ckpt/glacier.pt": "gl_ft_glacier.pt"},
     "sha256": {"gl_ft_glacier.pt": hashlib.sha256((d / "gl_ft_glacier.pt").read_bytes()).hexdigest()}}
(d / "GL_FT_MANIFEST.json").write_text(json.dumps(m, indent=1))
print(json.dumps(m, indent=1))
PY
bash cluster/upload_models.sh "robertomanea/${SLUG:-casmi26-glacier-ft}" "${SLUG:-casmi26-glacier-ft}" "$d"
