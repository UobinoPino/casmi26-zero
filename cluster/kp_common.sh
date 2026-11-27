# Sourced by cluster/kp1.sh and cluster/kp2.sh: paths, the notebook environment, the helpers.
source "$here/env.sh"
SPL="${CASMI_SPLITS:-$CASMI_RESULTS/splits-k3}"
K="$CASMI_RESULTS/kp${KP_TAG:-}"; W="/scratch_local/$USER/kp${KP_TAG:-}"; mkdir -p "$K" "$W"      # KP_TAG: a run kept apart (e.g. -trial)
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh >/dev/null              # no runs: builds the notebook's environment (torch) if it is missing
kenv="$CASMI_NODE/kenv"
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
"$kenv/bin/python" -c "import scipy" 2>/dev/null || uv pip install -q --python "$kenv/bin/python" scipy \
  || "$kenv/bin/pip" install -q scipy || { echo "scipy is missing in $kenv and could not be installed" >&2; exit 2; }
ds="$CASMI_MASTER/datasets/ahmedberatozer"
train="$CASMI_MASTER/competition/train.parquet"
code="$CASMI_NODE/fpn2-k3/code"
[ -d "$code/casmi" ] || PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
F="$CASMI_RESULTS/engine1-fp-k3/models/queries"
[ -f "$F.npz" ] || { echo "missing $F.npz (the fingerprint model's query logits: E1FP_PREDICT run)" >&2; exit 2; }
P="${CASMI_CPUS:-16}"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/kp.py" "$@"; }
rank() { uv run --with "xgboost==2.1.4" python cluster/kp_rank.py "$@"; }
# the scorer kit (train.py, prepare.py, model.py, features.py, config.json): where the 0.487 base's data has it, else downloaded
find_kit() {
  local d
  for d in /scratch_local/"$USER"/casmi-data-b0487/datasets/sanpier "$CASMI_MASTER"/datasets/sanpier /work/"$USER"/casmi-data/datasets/sanpier "$W"/kit; do
    [ -d "$d" ] && kit="$(find "$d" -name train.py -path '*casmi_spectrum_model_v1*' 2>/dev/null | head -1)" && [ -n "$kit" ] && { kit="$(dirname "$kit")"; return 0; }
  done
  mkdir -p "$W/kit" && uv run --group dev kaggle datasets download -d sanpier/casmi-spectrum-model-v1 -p "$W/kit" --unzip >/dev/null 2>&1
  kit="$(find "$W/kit" -name train.py -path '*casmi_spectrum_model_v1*' 2>/dev/null | head -1)"; [ -n "$kit" ] && kit="$(dirname "$kit")"
  [ -n "$kit" ]
}
