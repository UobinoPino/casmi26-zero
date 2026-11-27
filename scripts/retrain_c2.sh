#!/usr/bin/env bash
# Retrain the class-2 models with the panel structures held out, measure them on held-out isomer
# panels, re-validate, and write ranker_c2.json. Logs: experiments/logs/<tag>_*.log (not committed).
#
#   bash scripts/retrain_c2.sh [TAG]          # TAG default v7; ~1-1.5 h
#
# Then read the panel table and the lab's "VERDICT (class 2)" line (or send the logs), and ship
# with scripts/ship.sh only if the verdict says it helps.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-v7}"
DB="${COCONUT:-$HOME/casmi-db/coconut.parquet}"
LOGS=experiments/logs
mkdir -p "$LOGS"
step() { printf '\n==> %s (log %s)\n' "$1" "$LOGS/${TAG}_$2.log"; }

step "fragment model, panel structures held out" fragmodel
uv run casmi26-fragmodel --out src/casmi26/fragmodel.json 2>&1 | tee "$LOGS/${TAG}_fragmodel.log"

step "isomer re-ranker (hard negatives, parsimony scores), panel structures held out" isorank
uv run casmi26-isorank --database "$DB" --spectra 10000 --out src/casmi26/isorank.json \
  2>&1 | tee "$LOGS/${TAG}_isorank.log"

step "held-out isomer panels per library" panel
uv run casmi26-panel --database "$DB" 2>&1 | tee "$LOGS/${TAG}_panel.log"

step "validation features" validate
uv run casmi26-validate --method hybrid --classes C1,C2,C2h --database "$DB" \
  --fp-model models/fp_model.npz --fp-model models/fp_model_single.npz \
  --cleavage src/casmi26/cleavage.json --fragmodel src/casmi26/fragmodel.json \
  --isorank src/casmi26/isorank.json --save-features "experiments/features/$TAG.pkl" --tag "$TAG" \
  2>&1 | tee "$LOGS/${TAG}_validate.log"

step "class-2 ranker: verdict and ranker_c2.json" lab
uv run casmi26-lab --features "experiments/features/$TAG.pkl" --scope database \
  --sets evidence_core,evidence_c2 --splits 5 --write --out src/casmi26/ranker_c2.json \
  2>&1 | tee "$LOGS/${TAG}_lab.log"

step "what each feature adds (information, miss panel, marginal utility)" discover
uv run casmi26-lab --features "experiments/features/$TAG.pkl" --scope discover \
  2>&1 | tee "$LOGS/${TAG}_discover.log"

printf '\n==> done. Verdict:\n'
grep -E "VERDICT \(class 2\)|isomer panel \(answer|class-2 connectivity work" "$LOGS/${TAG}_lab.log" || true
