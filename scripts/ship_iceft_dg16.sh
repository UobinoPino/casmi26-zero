#!/usr/bin/env bash
# V16 (dmitriigluzdov, board 0.464) with its ICEBERG re-scorer's weights fine-tuned on the competition's Enveda timsTOF
# spectra (private dataset robertomanea/casmi26-iceberg-ft, cluster/ice_ft_ship.sh). One edit, matching once: right
# after V16 finds its casmi26-iceberg package, ice_ft_apply.py points ICE_PKG at a copy holding the new weights.
# Offline: intensity test loss on held-out fold-0 Enveda molecules 0.384 (shipped) -> 0.214 (fine-tuned).
#   bash scripts/ship_iceft_dg16.sh SLUG "MESSAGE" > kout-logs/SLUG.log 2>&1
set -uo pipefail
NB=experiments/kaggle/nb/dg-v16.ipynb
DG="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
E1="    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\\n=>    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\\n    exec(open(find('ice_ft_apply.py')).read())  # casmi26 fine-tuned ICEBERG\\n"
DATASETS="$DG robertomanea/casmi26-iceberg-ft" bash scripts/adopt_file.sh dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures \
  "${1:-casmi26-dg16-iceft}" "${2:-dg16 + ICEBERG intensity model fine-tuned on Enveda timsTOF}" "$NB" "$E1"
