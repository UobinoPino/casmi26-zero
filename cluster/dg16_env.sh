# Sourced by every job that runs the new base (dmitriigluzdov V16, board 0.464) on a GPU node. Its data
# lives on this node's /scratch_local, not /work (17.6 GB of its 5 datasets are not in the old master
# and /work's 50 GB quota cannot hold them): casmi26.mirror links the 15 GB the old master already
# holds (hash-checked) and downloads the rest, once per node (a later job on the same node only checks).
# The notebook itself comes from /work/$USER/casmi-data-dg16/kernels/local/dg16/ (copied from the laptop).
export CASMI_MASTER=/scratch_local/$USER/casmi-data-dg16 CASMI_KERNEL=local/dg16 CASMI_KERNEL_NAME="${CASMI_KERNEL_NAME:-dg16}"
DG16_DATASETS="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
dg16_master() {
  mkdir -p "$CASMI_MASTER/kernels/local/dg16"
  cp -u /work/"$USER"/casmi-data-dg16/kernels/local/dg16/*.ipynb "$CASMI_MASTER/kernels/local/dg16/"
  df -h /scratch_local | tail -1
  # shellcheck disable=SC2086
  (cd "$CASMI_REPO" && uv run --group dev python -m casmi26.mirror --old /work/"$USER"/casmi-data --new "$CASMI_MASTER" $DG16_DATASETS)
}
