#!/usr/bin/env bash
# Upload model files from the cluster as a PRIVATE Kaggle dataset (new, or a new version of it), then
# wait until Kaggle has processed it, so a notebook can attach it at once.
#   bash cluster/upload_models.sh OWNER/SLUG "TITLE" FILE_OR_FOLDER...
# The weights were trained on the competition data (CC BY-NC): the dataset stays private.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
user="${1%%/*}" slug="${1#*/}" title="$2"; shift 2
d="$CASMI_NODE/upload-$slug"; rm -rf "$d"; mkdir -p "$d"
for f in "$@"; do                     # files, or a folder whose content is uploaded as is
  if [ -d "$f" ]; then cp -r "$f"/. "$d/"; else cp "$f" "$d/"; fi
done
printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}\n' "$title" "$user" "$slug" > "$d/dataset-metadata.json"
ls -la "$d"
if uv run --group dev kaggle datasets status "$user/$slug" >/dev/null 2>&1; then
  uv run --group dev kaggle datasets version -p "$d" -m "update" --dir-mode zip
else
  uv run --group dev kaggle datasets create -p "$d" --dir-mode zip      # private unless --public
fi
for i in $(seq 60); do
  s="$(uv run --group dev kaggle datasets status "$user/$slug" 2>&1 || true)"
  echo "status: $s"; [[ "$s" == *ready* ]] && break; sleep 30
done
echo "dataset $user/$slug"
