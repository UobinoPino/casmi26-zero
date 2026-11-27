#!/usr/bin/env bash
# Board probe: the MS2Mol-style model alone (experiments/kaggle/nb/ms2mol_probe.ipynb + the private dataset
# robertomanea/casmi26-ms2mol). Metadata (competition, Docker image) from our own midx-base kernel; the datasets
# replaced by ours only; GPU on. Pushed, run, submitted once.
#   bash scripts/ship_ms2mol_probe.sh > kout-logs/casmi26-ms2mol-probe.log 2>&1; tail -n 30 kout-logs/casmi26-ms2mol-probe.log
set -uo pipefail
# SLUG: the kernel (one per kind of probe); extra arguments: notebook edits "OLD=>NEW", e.g.
#   SLUG=casmi26-ms2mol-prov MSG="..." bash scripts/ship_ms2mol_probe.sh "EXCLUDE_TRAIN = False=>EXCLUDE_TRAIN = True"
SLUG="${SLUG:-casmi26-ms2mol-probe}"
# EXTRA_DATASETS: more datasets to attach (FWD needs dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets)
DATASETS="robertomanea/casmi26-ms2mol ${EXTRA_DATASETS:-}" FORCE_GPU=1 bash scripts/adopt_file.sh robertomanea/casmi26-midx-base \
  "$SLUG" "${MSG:-MS2Mol-style model alone}" experiments/kaggle/nb/ms2mol_probe.ipynb "$@"
grep -h -E "exclude-keys|SHARD 0/|MS2MOL|forward models|FWD:|submission.csv:" "kout-$SLUG"/*.log 2>/dev/null | cut -c1-300 | tail -n 6
