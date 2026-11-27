#!/usr/bin/env bash
# V16 (dmitriigluzdov, board 0.464) with Engine 1's pool extended by the structures only its Engine 2 holds
# (private dataset robertomanea/casmi26-pool-ext, cluster/ext_ship.sh). Three edits, each matching once:
#   after V16 builds its v4b work tree, run ext_apply.py (re-points Engine 1's pool folder and row-aligned tables)
#   the pool popularity arrays: the extended ones
#   the external-reference step's pool_meta hash pin: the extended file's hash
# Offline (cluster/ext_report.sh): decoy cost -0.002 calibrated; +0.045 if the e2only class's answers are now found.
#   bash scripts/ship_ext_dg16.sh > kout-logs/casmi26-dg16-poolext.log 2>&1; tail -n 20 kout-logs/casmi26-dg16-poolext.log
set -uo pipefail
NB=experiments/kaggle/nb/dg-v16.ipynb
DG="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
E1="V4CODE = V43_DETERMINISM['work_source_root']\\n=>V4CODE = V43_DETERMINISM['work_source_root']\\nexec(open(find('ext_apply.py')).read())  # casmi26 Engine 1 pool extension\\n"
E2="POOL_POP = np.load(find('pool_lsid.npy')).astype(np.float64) + np.load(find('pool_lpmid.npy')).astype(np.float64)=>POOL_POP = np.load(EXT_LSID).astype(np.float64) + np.load(EXT_LPMID).astype(np.float64)"
E3="'pool_meta.parquet': '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'=>'pool_meta.parquet': EXT_POOL_META_SHA"
DATASETS="$DG robertomanea/casmi26-pool-ext" bash scripts/adopt_file.sh dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures \
  casmi26-dg16-poolext "dg16 + Engine 1 pool extended with Engine 2-only structures" "$NB" "$E1" "$E2" "$E3"
