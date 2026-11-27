#!/usr/bin/env bash
# The ms-pred training data from the competition's spectra (casmi26.mspred_export: Enveda timsTOF, positive
# [M+H]+ / [M+Na]+, at most MAXPER spectra per structure; split_all.tsv and the fold-safe split_f0.tsv), then what
# ICEBERG / GLACIER / SCARF training reads: MAGMa fragment trees (magma_outputs/magma_tree.hdf5) and subformula labels
# (subformulae/no_subform.hdf5). Each step is skipped when its output exists, so a rerun continues.
#   bash cluster/submit.sh --name msdata --cpus 28 --mem 120 --hours 48 --no-stage -- env NAME=enveda bash cluster/mspred_data.sh
#   trial: env NAME=enveda_trial LIMIT=1500 (the first 1,500 structures: timings for the full run)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/mspred_env.sh"
mspred_env
name="${NAME:-enveda}" D="$MSPRED_DATA/${NAME:-enveda}" W="${WORKERS:-$(nproc)}"
if [ ! -f "$D/export.json" ]; then
  echo "[$(date -Is)] export -> $D"
  PYTHONPATH="$CASMI_REPO/src" "$MSPRED_PY" -m casmi26.mspred_export --train "/work/$USER/casmi-data/competition/train.parquet" \
    --splits "$CASMI_RESULTS/splits" --out "$D" --max-per-structure "${MAXPER:-3}" ${LIMIT:+--limit "$LIMIT"}
fi
mspred_link "$name"
cd "$MSPRED_DIR"
n=$(($(wc -l < "$D/labels.tsv") - 1))
if [ ! -f "$D/magma_outputs/magma_tree.hdf5" ]; then
  echo "[$(date -Is)] MAGMa on $n spectra, $W workers"; t0=$(date +%s)
  "$MSPRED_PY" src/ms_pred/magma/run_magma.py --spectra-dir "$D/spec_files.hdf5" --spec-labels "$D/labels.tsv" \
    --output-dir "$D/magma_outputs" --max-peaks 50 --ppm-diff 20 --workers "$W"
  echo "[$(date -Is)] MAGMa done: $(( $(date +%s) - t0 )) s for $n spectra"
fi
if [ ! -d "$D/subformulae/no_subform.hdf5" ] && [ ! -f "$D/subformulae/no_subform.hdf5" ]; then
  echo "[$(date -Is)] subformulae"; t0=$(date +%s)
  mkdir -p "$D/subformulae"
  "$MSPRED_PY" data_scripts/forms/01_assign_subformulae.py --data-dir "$D" --labels-file "$D/labels.tsv" --use-all \
    --output-dir no_subform.hdf5 --num-workers "$W"
  echo "[$(date -Is)] subformulae done: $(( $(date +%s) - t0 )) s"
fi
cat "$D/export.json"; du -sh "$D"/* 2>/dev/null; du -sh /work/"$USER" 2>/dev/null
