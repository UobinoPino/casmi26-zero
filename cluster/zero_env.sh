# The Python of the new pipeline's models (sourced, after env.sh): this node's own environment with torch, built once
# (the project's environment of uv.lock has no torch). torch 2.10 and Python 3.12 are Kaggle's, so a model trained
# here loads there; RDKit is the metric's version.
#   source cluster/zero_env.sh; zero_env || exit 1; "$ZPY" -m casmi26.zero.encoder ...
zero_env() {
  local env="${CASMI_NODE:?}/zenv" pkgs="torch==2.10.0 numpy pandas pyarrow rdkit==2026.3.3 scipy lightgbm"
  if [ "$(cat "$env/.ready" 2>/dev/null)" != "$pkgs" ]; then
    echo "[$(date -Is)] building $env: $pkgs"
    rm -rf "$env"
    uv venv --seed --python 3.12 "$env" || return 1
    # shellcheck disable=SC2086
    uv pip install --python "$env/bin/python" $pkgs || return 1
    echo "$pkgs" > "$env/.ready"
  fi
  export ZPY="$env/bin/python" PYTHONPATH="$CASMI_REPO/src"
  "$ZPY" - <<'PY'
import sys

import numpy
import pandas
import rdkit
import torch

n = torch.cuda.device_count()
print(f"zenv: python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}, pandas {pandas.__version__}, "
      f"rdkit {rdkit.__version__}, {n} GPU" + (f" ({torch.cuda.get_device_name(0)})" if n else ""))
PY
}
