# Sourced by the ms-pred jobs: ms-pred at the commit V16's ICEBERG / GLACIER runners ship (708148c), on this node's
# scratch, patched for fine-tuning (cluster/mspred_patch.py), with its own uv environment (torch 2.6 + cu124, DGL,
# PyG, RDKit 2025.03 -- the RDKit ICEBERG needs).
#   mspred_env    build or check it; sets MSPRED_DIR, MSPRED_PY, MSPRED_DATA
MSPRED_COMMIT=708148c2a8eb0c32120644436fefd2fe90cd2214
MSPRED_DIR="$CASMI_NODE/ms-pred"
# data and runs on the node's scratch (tens of GB: /work's 50 GB quota cannot hold them); GPU jobs land on gpu01, whose
# scratch therefore holds them for every training job (a job on another node rebuilds the data first)
MSPRED_DATA="${MSPRED_DATA:-/scratch_local/$USER/mspred-data}"
MSPRED_RUNS="${MSPRED_RUNS:-/scratch_local/$USER/mspred-runs}"
mspred_env() {
  umask 077
  if [ ! -d "$MSPRED_DIR/.git" ]; then git clone -q https://github.com/coleygroup/ms-pred.git "$MSPRED_DIR" || return 1; fi
  (cd "$MSPRED_DIR" && { [ "$(git rev-parse HEAD)" = "$MSPRED_COMMIT" ] || { git fetch -q origin && git checkout -q -f "$MSPRED_COMMIT"; }; }) || return 1
  python3 "$CASMI_REPO/cluster/mspred_patch.py" "$MSPRED_DIR" || return 1
  if [ ! -f "$MSPRED_DIR/.venv/.casmi_ok" ]; then
    echo "[$(date -Is)] building the ms-pred environment (about 10 minutes)"
    # its own environment: env.sh's UV_FROZEN / UV_PROJECT_ENVIRONMENT belong to this repo's (ms-pred has no uv.lock,
    # and an inherited UV_PROJECT_ENVIRONMENT would make uv replace the repo's environment with ms-pred's)
    (cd "$MSPRED_DIR" && env -u UV_FROZEN -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="$MSPRED_DIR/.venv" \
      uv sync --python 3.11 --extra cu124 \
      && env -u UV_FROZEN -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT uv pip install --python .venv/bin/python pyarrow \
      && touch .venv/.casmi_ok) || return 1
  fi
  export MSPRED_PY="$MSPRED_DIR/.venv/bin/python" MSPRED_DIR MSPRED_DATA MSPRED_RUNS
  mkdir -p "$MSPRED_DATA" "$MSPRED_RUNS" "$MSPRED_DIR/data/spec_datasets"
  "$MSPRED_PY" -c "import torch, dgl, rdkit, ms_pred; print('ms-pred env: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| dgl', dgl.__version__, '| rdkit', rdkit.__version__)"
}
mspred_link() {   # mspred_link NAME: data/spec_datasets/NAME inside the checkout -> $MSPRED_DATA/NAME
  ln -sfn "$MSPRED_DATA/$1" "$MSPRED_DIR/data/spec_datasets/$1"
}
