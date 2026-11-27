# Sourced by every job that runs the 0.487 base (experiments/kaggle/nb/base_0487safe.ipynb: the public 0.465
# pipeline pinned inside it, then the neural scorers, consensus, fragment check, final layer, mass prior, ExtLib)
# on a GPU node. Its own master on this node's /scratch_local, as for V16 (cluster/dg16_env.sh): the ten datasets
# the scored version had, reused from the V16 master of this node when it is there (else from /work), the rest
# downloaded once per node; popwenman's v80 scorer is a kernel output, kept beside the datasets (the notebook
# finds it by name). The notebook comes from the repository.
export CASMI_MASTER=/scratch_local/$USER/casmi-data-b0487 CASMI_KERNEL=local/b0487 CASMI_KERNEL_NAME="${CASMI_KERNEL_NAME:-b0487}"
B0487_DATASETS="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet samartalwar/casmi-2026-spectral-library-massbankharmonized sanpier/casmi-spectrum-model-v1 takumuhata/casmi26-extlib sanpier/catalogue-experiment-saner metric/rdkit-2026-3-3-wheel"
b0487_master() {
  mkdir -p "$CASMI_MASTER/kernels/local/b0487"
  cp -u "$CASMI_REPO/experiments/kaggle/nb/base_0487safe.ipynb" "$CASMI_MASTER/kernels/local/b0487/"
  df -h /scratch_local | tail -1
  local old=/work/"$USER"/casmi-data
  [ -d /scratch_local/"$USER"/casmi-data-dg16/datasets ] && old=/scratch_local/"$USER"/casmi-data-dg16
  # shellcheck disable=SC2086
  (cd "$CASMI_REPO" && uv run --group dev python -m casmi26.mirror --old "$old" --new "$CASMI_MASTER" $B0487_DATASETS)
  local v80="$CASMI_MASTER/datasets/popwenman/casmi26-scorer-train-v80"
  if [ ! -f "$v80/.complete" ]; then
    mkdir -p "$v80"
    (cd "$CASMI_REPO" && uv run --group dev kaggle kernels output popwenman/casmi26-scorer-train-v80 -p "$v80") && touch "$v80/.complete"
  fi
  find "$v80" -name final_model.pt | head -1 | grep -q . || { echo "v80 scorer (final_model.pt) not in $v80" >&2; return 1; }
  [ -d "$CASMI_MASTER/competition" ] || ln -sfn "$(readlink -f "$old/competition")" "$CASMI_MASTER/competition"
}
