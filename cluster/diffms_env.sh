# Sourced by the DiffMS jobs: coleygroup/DiffMS (MIT) at a pinned commit on this node's scratch, its own uv environment
# (Python 3.9, torch 2.3.1 + cu118, PyG 2.3.1, RDKit 2024.09.4: the versions its README pins), and the public
# checkpoints: Zenodo 23542112 (end-to-end DiffMS models + pretrained decoders) and 23303289 (MIST encoders).
#   diffms_env    build or check it; sets DIFFMS_DIR, DIFFMS_PY, DIFFMS_DATA, DIFFMS_CKPT, DIFFMS_RUNS
DIFFMS_COMMIT=6d62bbe8a72469e55f923a34f20c1370ddc56fcc
DIFFMS_DIR="$CASMI_NODE/DiffMS"
DIFFMS_DATA="${DIFFMS_DATA:-/scratch_local/$USER/diffms-data}"
DIFFMS_CKPT="${DIFFMS_CKPT:-/scratch_local/$USER/diffms-ckpt}"
DIFFMS_RUNS="${DIFFMS_RUNS:-/scratch_local/$USER/diffms-runs}"
diffms_zenodo() {   # diffms_zenodo RECORD DIR: every file of a Zenodo record, once (sizes printed)
  local rec="$1" dir="$2"; mkdir -p "$dir"
  [ -f "$dir/.done" ] && return 0
  curl -sSL --retry 5 "https://zenodo.org/api/records/$rec" -o "$dir/record.json" || return 1
  python3 - "$dir/record.json" > "$dir/files.tsv" <<'PY' || return 1
import json, sys
r = json.load(open(sys.argv[1]))
print("license", (r.get("metadata", {}).get("license") or {}).get("id"), file=sys.stderr)
for f in r["files"]:
    print(f["key"], f["size"], f["links"]["self"], sep="\t")
PY
  while IFS=$'\t' read -r key size url; do
    echo "  $rec/$key  $((size / 1000000)) MB"
    [ -s "$dir/$key" ] && [ "$(stat -c %s "$dir/$key")" = "$size" ] && continue
    curl -sSL --retry 5 -o "$dir/$key" "$url" || return 1
  done < "$dir/files.tsv"
  touch "$dir/.done"
}
diffms_env() {
  umask 077
  if [ ! -d "$DIFFMS_DIR/.git" ]; then git clone -q https://github.com/coleygroup/DiffMS.git "$DIFFMS_DIR" || return 1; fi
  (cd "$DIFFMS_DIR" && { [ "$(git rev-parse HEAD)" = "$DIFFMS_COMMIT" ] || { git fetch -q origin && git checkout -q -f "$DIFFMS_COMMIT"; }; }) || return 1
  python3 "$CASMI_REPO/cluster/diffms_patch.py" "$DIFFMS_DIR" || return 1
  if [ ! -f "$DIFFMS_DIR/.venv/.casmi_ok" ]; then
    echo "[$(date -Is)] building the DiffMS environment (about 10 minutes)"
    (cd "$DIFFMS_DIR" && env -u UV_FROZEN -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT bash -c '
       uv venv -q --python 3.9 .venv &&
       uv pip install -q --python .venv/bin/python torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118 &&
       uv pip install -q --python .venv/bin/python rdkit==2024.9.4 pyarrow -e . &&
       touch .venv/.casmi_ok') || return 1
  fi
  export DIFFMS_PY="$DIFFMS_DIR/.venv/bin/python" DIFFMS_DIR DIFFMS_DATA DIFFMS_CKPT DIFFMS_RUNS
  mkdir -p "$DIFFMS_DATA" "$DIFFMS_RUNS"
  diffms_zenodo 23542112 "$DIFFMS_CKPT/diffms" || return 1
  diffms_zenodo 23303289 "$DIFFMS_CKPT/mist" || return 1
  export PYTHONPATH="$DIFFMS_DIR:$DIFFMS_DIR/src${PYTHONPATH:+:$PYTHONPATH}"   # its code imports both src.x and x
  (cd "$DIFFMS_DIR/src" && "$DIFFMS_PY" -c "import torch, torch_geometric, rdkit, spec2mol_main; print('DiffMS env: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| pyg', torch_geometric.__version__, '| rdkit', rdkit.__version__)")
}
