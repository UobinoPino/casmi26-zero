#!/usr/bin/env bash
# Run a public Kaggle notebook (default: E006, public 0.440) on this node, unchanged except for paths
# (src/casmi26/kagglenb.py), once per RUN, in order; stop at the first failure.
#   RUN = smoke          the visible test, which the notebook itself cuts to 12 molecules: the
#                        output must match Kaggle's (gate 1)
#         ROLE:SETTING[@FOLDS]  an offline test built from training molecules, e.g. gold:c1 (class 1: gold
#                        molecules all have other public spectra), silver:c2p (class 2: silver
#                        molecules are in PubChem only; c2p = c2 + out of Engine 1's pool); its answers are hidden from the
#                        training file and the run is scored at the end (folds 0-4: the holdout stays sealed;
#                        @FOLDS, e.g. gold:c2@3, only those splitK folds' molecules: run e006-gold-c2-f3;
#                        e, e.g. gold+silver:c2e: the answers also stay in Engine 2's candidate pool, as
#                        COCONUT entries, as the hidden test's answers are)
# Each run's outputs (lists, audits, logs; not the simulators' site packages) go to
# $CASMI_RESULTS/runs/<kernel name>-<run>/ as soon as that run ends.
#   bash cluster/submit.sh --name e006 --gpus 1 --cpus 16 --mem 96 --hours 16 --no-stage -- bash cluster/kaggle_nb.sh smoke gold:c1 gold:c2
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
KERNEL="${CASMI_KERNEL:-canqiang/casmi26-e006-window-40-ice-fallback-true}"
short="${CASMI_KERNEL_NAME:-e006}"
cd "$CASMI_REPO"
nbdir="$CASMI_MASTER/kernels/$KERNEL"
if ! ls "$nbdir"/*.ipynb >/dev/null 2>&1; then
  mkdir -p "$nbdir"; uv run --group dev kaggle kernels pull "$KERNEL" -p "$nbdir"
fi
nb="$(ls "$nbdir"/*.ipynb | head -1)"
echo "notebook $nb sha256 $(sha256sum "$nb" | cut -c1-16)"

# The notebook's Python: a separate environment, close to Kaggle's (Python 3.12, torch 2.10).
# The notebook installs its own RDKit wheels into it.
# Kaggle's image has many more packages; these are the ones the notebook and its simulators import
# (on Kaggle only pygmtools is missing, and the simulators stub it). A changed list rebuilds the env.
kenv="$CASMI_NODE/kenv"
pkgs="torch==2.10.0 numpy pandas pyarrow scipy scikit-learn lightgbm numba tqdm joblib packaging h5py multiprocess platformdirs pyyaml pillow fsspec[http] typing_extensions requests matplotlib networkx seaborn ipython"
if [ "$(cat "$kenv/.ready" 2>/dev/null)" != "$pkgs" ]; then
  rm -rf "$kenv"
  uv venv --seed --python 3.12 "$kenv"
  # shellcheck disable=SC2086
  uv pip install --python "$kenv/bin/python" $pkgs
  echo "$pkgs" > "$kenv/.ready"
fi
gpu="$("$kenv/bin/python" -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")')"
[ -n "$gpu" ] || { echo "no CUDA device visible to torch" >&2; exit 1; }
echo "GPU $gpu, $(nproc) cores"

for spec in "$@"; do
  folds="0,1,2,3,4" fsuf=""
  if [ "${spec#*@}" != "$spec" ]; then folds="${spec##*@}"; spec="${spec%@*}"; fsuf="-f${folds//,/}"; fi
  run="$short-${spec/:/-}$fsuf"; run="${run//+/-}"
  root="$CASMI_NODE/runs/$run"; out="$CASMI_RESULTS/runs/$run"
  rm -rf "$root"; mkdir -p "$root" "$out"
  if [ "$spec" = smoke ]; then
    comp="$CASMI_MASTER/competition"
  else
    roles="${spec%%:*}"; setting="${spec##*:}"; hide="" e2=""
    base="${setting:0:2}"; flags="${setting:2}"   # c1 | c2, then p (out of Engine 1's pool), e (in Engine 2's)
    [[ "$flags" == *p* ]] && hide=1
    [[ "$flags" == *e* ]] && e2=1
    [[ "$flags" =~ ^[pe]*$ ]] || { echo "unknown setting $setting (c1 or c2, then p and/or e)" >&2; exit 2; }
    comp="$CASMI_NODE/evalcomp/${roles//+/-}-$base$fsuf"
    if [ ! -f "$comp/truth.csv" ] || [ ! -f "$comp/e2_extra.csv" ]; then
      rm -rf "$comp"
      uv run python -m casmi26.kagglenb evalcomp --comp "$CASMI_MASTER/competition" \
        --splits "${CASMI_SPLITS:-$CASMI_RESULTS/splits}" --assignment "${CASMI_SPLITS:-$CASMI_RESULTS/splits}/splitk_assignment.parquet" \
        --out "$comp" --roles "${roles//+/,}" --setting "$base" --folds "$folds"
    fi
    cp "$comp/truth.csv" "$comp/evalcomp.json" "$out/"
  fi
  echo "[$(date -Is)] run $run on $comp"
  # CASMI_OVERRIDES: space-separated owner/slug/file=PATH, e.g. retrained models (see fpnet_job.sh)
  ovr=(); for o in ${CASMI_OVERRIDES:-}; do ovr+=(--override "$o"); done
  uv run python -m casmi26.kagglenb prepare --notebook "$nb" --root "$root" --master "$CASMI_MASTER" --comp "$comp" \
    ${hide:+--hide "$comp/truth.csv"} "${ovr[@]}"
  "$kenv/bin/pip" freeze > "$out/pip_freeze.txt"
  # third-party modules the notebook or the datasets' code import that this environment lacks
  # (packages the simulators install at run time, such as pytorch_lightning, are listed too)
  mods="$(uv run python -m casmi26.kagglenb imports --root "$root")"
  "$kenv/bin/python" - $mods <<'PY' | tee "$out/missing_modules.txt"
import importlib.util, sys
miss = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]
print("modules not importable here:", " ".join(miss) or "none")
PY
  rc=0
  # cuBLAS picks reduction orders at random unless told not to: fixed workspaces make GPU runs repeatable
  hidefile=""; [ -f "$root/hide_pids.npy" ] && hidefile="$root/hide_pids.npy"
  (cd "$root/working" && CASMI_GPU_NAME="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
    CASMI_HIDE_PIDS="$hidefile" CASMI_E2_EXTRA="${e2:+$comp/e2_extra.csv}" "$kenv/bin/python" "$root/run.py") || rc=$?
  # only the run's top-level files up to 50 MB (lists, audits, logs) and merge_grid/: /work's quota
  # cannot take the notebooks' working folders (V16 leaves GBs of library and simulator copies there)
  rsync -a --max-size=50m --include='merge_grid/' --include='merge_grid/**' --include='variants/' --include='variants/**' --exclude='*/' "$root/working/" "$out/"
  cp "$root/prepare.json" "$out/"
  echo "[$(date -Is)] run $run exit $rc -> $out"
  [ "$rc" = 0 ] || exit "$rc"
  if [ -f "$out/truth.csv" ]; then
    uv run python -m casmi26.kagglenb score --run "$out" --truth "$out/truth.csv" --out "$out/scores.csv" | tee "$out/score_summary.txt"
  fi
done
