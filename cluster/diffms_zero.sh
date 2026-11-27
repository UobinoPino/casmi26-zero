#!/usr/bin/env bash
# DiffMS step 2: the public end-to-end checkpoints (NPLIB1 = canopus, MassSpecGym = msg), untouched, on held-out Enveda
# timsTOF molecules: NTEST structures from scaffolds held out of the split (diffms_export.py), 100 samples each, then
# competition-style scoring (diffms_score.py: InChIKey first block, top-1 / top-10 / MRR@25, seen vs unseen by the
# public checkpoints' training sets) and the time per molecule (decides whether it fits in a Kaggle run).
# NSAMP samples per molecule (time grows with it: 100 took > 3 min per molecule on an L4), EBS molecules per batch (each
# finished batch is reported, with its time, in this job's log and copied to $CASMI_RESULTS/diffms/<run>).
#   bash cluster/submit.sh --name dmzero --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 8 --no-stage -- env NTEST=300 NSAMP=10 EBS=25 MODELS=canopus bash cluster/diffms_zero.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env
log() { echo "[$(date -Is)] $*"; }
rm -f "$DIFFMS_CKPT"/mist/msg_synthetic.tar.gz "$DIFFMS_CKPT"/mist/canopus_synthetic.tar.gz   # 14 GB of training extras
P="$DIFFMS_DATA/public"; mkdir -p "$P/msg" "$P/canopus"
if [ ! -f "$P/.done" ]; then   # the public checkpoints' training labels: which held-out structures they may have seen
  tar -xzf "$DIFFMS_CKPT/diffms/msg_preprocessed.tar.gz" -C "$P/msg" --wildcards '*labels.tsv'
  tar -xzf "$DIFFMS_CKPT/mist/canopus_all.tar.gz" -C "$P/canopus" --wildcards '*labels.tsv'
  touch "$P/.done"
fi
seen=$(find "$P" -name labels.tsv | tr '\n' ' '); log "public label files: $seen"
# DATA / SPLIT / CKPT / TAG: test other weights (e.g. a fine-tune: DATA=enveda-ft SPLIT=split_eval CKPT=... TAG=ft1)
D="$DIFFMS_DATA/${DATA:-enveda-zero}"
SP="$D/splits/${SPLIT:-split}.tsv"
if [ ! -f "$D/export.json" ]; then
  [ "${DATA:-enveda-zero}" = enveda-zero ] || { echo "no export in $D" >&2; exit 2; }
  log "export"
  "$DIFFMS_PY" "$here/diffms_export.py" --train "/work/$USER/casmi-data/competition/train.parquet" --out "$D" \
    --libs enveda-180 --adducts "[M+H]+" --max-train 3000 --max-val 200 --max-test "${NTEST:-300}" --seen $seen --workers 16
fi
[ -f "$D/.printed" ] || { cat "$D/export.json"; touch "$D/.printed"; }
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1
for ds in ${MODELS:-canopus msg}; do
  run="zero-$ds-s${NSAMP:-100}${TAG:+-$TAG}" R="$DIFFMS_RUNS/$run" O="$CASMI_RESULTS/diffms/$run"
  CK="${CKPT:-$DIFFMS_CKPT/diffms/checkpoints/diffms_$ds.ckpt}"
  mkdir -p "$O"
  if [ ! -f "$R/score/score.json" ]; then
    rm -rf "$R"; mkdir -p "$R"
    log "test $ds: ${NSAMP:-100} samples per molecule"
    t0=$(date +%s)
    (  # progress: each finished batch (with minutes since start) into this log; DiffMS's log copied to /work
      seen=0
      while sleep 60; do
        n=$( (ls "$R"/preds/*_pred_*.pkl 2>/dev/null || true) | wc -l)
        if [ "$n" -gt "$seen" ]; then log "$ds: $n batches of ${EBS:-25} molecules done, $(( ($(date +%s) - t0) / 60 )) min"; seen=$n; fi
        cp -f "$R/run.log" "$O/run.log" 2>/dev/null || true
      done ) &
    prog=$!
    (cd "$DIFFMS_DIR/src" && "$DIFFMS_PY" spec2mol_main.py dataset="$ds" general.name="zero_$ds" general.wandb=disabled \
      general.test_only=weights general.load_weights="$CK" \
      general.test_samples_to_generate="${NSAMP:-100}" $([ "$ds" = msg ] && echo model.encoder_hidden_dim=512 model.encoder_magma_modulo=2048) \
      dataset.datadir="$D" dataset.labels_file="$D/labels.tsv" dataset.split_file="$SP" \
      dataset.subform_folder="$D/subformulae" dataset.spec_folder="$D/spec_files" train.eval_batch_size="${EBS:-25}" \
      hydra.run.dir="$R") > "$R/run.log" 2>&1 || { kill $prog; cp -f "$R/run.log" "$O/"; tail -n 40 "$R/run.log"; exit 1; }
    kill $prog 2>/dev/null || true
    t1=$(date +%s)
    n=$(awk -F'\t' 'NR>1 && $2=="test"' "$SP" | wc -l)
    log "test $ds done: $((t1 - t0)) s for $n molecules ($(( (t1 - t0) / (n > 0 ? n : 1) )) s each, setup included)"
    grep -E "^WEIGHTS|test/acc_at|test/validity" "$R/run.log" | tail -n 8 || true
    "$DIFFMS_PY" "$here/diffms_score.py" --preds "$R/preds" --molecules "$D/molecules.tsv" --out "$R/score" \
      --samples "$(python3 -c "n=${NSAMP:-100}; print(','.join(str(k) for k in (1, 2, 5, 10, 20, 50, 100) if k <= n))")"
    cp -rf "$R/score" "$R/run.log" "$O/"
  else
    log "test $ds: already scored"; cat "$R/score/score.json"
  fi
done
