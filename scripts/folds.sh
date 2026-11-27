#!/usr/bin/env bash
# Fold encoders (casmi26.folds, README 10j): the silver set, four GPU notebooks that each never see
# a quarter of the evaluation pool, then out-of-fold validation. Logs: experiments/logs/<tag>_*.log.
#
#   bash scripts/folds.sh prep              # src/casmi26/silver_keys.txt (needs PubChem); ~10 min
#   bash scripts/ship.sh --add "..." --commit "..." --push-only \
#       kaggle/train-fp-fold0 "fold 0" kaggle/train-fp-fold1 "fold 1" \
#       kaggle/train-fp-fold2 "fold 2" kaggle/train-fp-fold3 "fold 3"
#   bash scripts/folds.sh push 2 3          # only if Kaggle refused folds 2 and 3 (GPU session limit)
#   bash scripts/folds.sh status            # the four notebooks
#   bash scripts/folds.sh fetch             # models/fp_model_fold{0..3}.npz from completed notebooks
#   bash scripts/folds.sh validate [TAG]    # TAG default folds1; ~1-2 h on 16 cores
#
# `validate` runs the gold set (enveda-np-examples) with the submission's encoders (v1 + single)
# and with the fold encoders out of fold, compares the two per molecule, then the silver set
# (class 2, fold encoders out of fold): ~1000 more test-instrument molecules.
set -euo pipefail
cd "$(dirname "$0")/.."
CMD="${1:-}"
OWNER=robertomanea
FOLDS=(0 1 2 3)
DB="${COCONUT:-$HOME/casmi-db/coconut.parquet}"
if [[ -z "${PUBCHEM:-}" ]]; then
  for p in "$HOME/casmi-db/pubchem-dataset/pubchem_smiles.parquet" "$HOME/casmi-db/pubchem_smiles.parquet"; do
    [[ -f "$p" ]] && { PUBCHEM="$p"; break; }
  done
fi
LOGS=experiments/logs
mkdir -p "$LOGS" models
MODELS=(--cleavage src/casmi26/cleavage.json --fragmodel src/casmi26/fragmodel.json
        --isorank src/casmi26/isorank.json)
FOLDM=()
for k in "${FOLDS[@]}"; do FOLDM+=(--fp-model "models/fp_model_fold$k.npz"); done

case "$CMD" in
prep)
  [[ -n "${PUBCHEM:-}" && -f "$PUBCHEM" ]] || { echo "PubChem parquet not found: PUBCHEM=/path/pubchem_smiles.parquet bash scripts/folds.sh prep"; exit 1; }
  if [[ -f src/casmi26/silver_keys.txt ]]; then
    echo "src/casmi26/silver_keys.txt exists: kept (delete it to rebuild; the fold notebooks must use the same file)"
  else
    printf '\n==> silver set: Enveda-only NP-like training structures in PubChem (log %s)\n' "$LOGS/prep_silver.log"
    uv run casmi26-db silver-keys --pubchem "$PUBCHEM" --n 1000 2>&1 | tee "$LOGS/prep_silver.log"
  fi
  uv run python - <<'EOF'
from casmi26.folds import FOLDS, fold_of, silver_keys
keys = silver_keys()
sizes = [sum(fold_of(k) == f for k in keys) for f in range(FOLDS)]
print(f"silver set: {len(keys)} keys; per fold {sizes}")
EOF
  printf '\n==> done. Ship src/casmi26/silver_keys.txt with the code, then push the four fold notebooks.\n'
  ;;
push)
  shift
  for k in "$@"; do uv run kaggle kernels push -p "kaggle/train-fp-fold$k"; done
  ;;
status)
  for k in "${FOLDS[@]}"; do uv run kaggle kernels status "$OWNER/casmi26-train-fp-fold$k" || true; done
  ;;
fetch)
  for k in "${FOLDS[@]}"; do
    out="kout-fp-fold$k"
    rm -rf "$out" && mkdir -p "$out"
    uv run kaggle kernels output "$OWNER/casmi26-train-fp-fold$k" -p "$out" >/dev/null || true
    if [[ -f "$out/fp_model_fold$k.npz" ]]; then
      cp "$out/fp_model_fold$k.npz" models/
      echo "models/fp_model_fold$k.npz  $(grep -E 'best validation MRR' "$out"/*.log 2>/dev/null | tail -1 || true)"
    else
      echo "fold $k: no fp_model_fold$k.npz yet ($(uv run kaggle kernels status "$OWNER/casmi26-train-fp-fold$k" 2>&1 | tail -1))"
    fi
  done
  ;;
validate)
  TAG="${2:-folds1}"
  for k in "${FOLDS[@]}"; do
    [[ -f "models/fp_model_fold$k.npz" ]] || { echo "no models/fp_model_fold$k.npz: bash scripts/folds.sh fetch"; exit 1; }
  done
  [[ -f src/casmi26/silver_keys.txt ]] || { echo "no src/casmi26/silver_keys.txt: bash scripts/folds.sh prep"; exit 1; }
  step() { printf '\n==> %s (log %s)\n' "$1" "$LOGS/${TAG}_$2.log"; }
  latest() { ls -t experiments/validate/*_"$1".csv | head -1; }

  step "gold, the submission's encoders (v1 + single)" v1
  uv run casmi26-validate --method hybrid --classes C1,C2,C2h --database "$DB" \
    --fp-model models/fp_model.npz --fp-model models/fp_model_single.npz "${MODELS[@]}" \
    --tag "${TAG}_v1" 2>&1 | tee "$LOGS/${TAG}_v1.log"

  step "gold, fold encoders out of fold (each molecule scored by the encoder that never saw it)" oof
  uv run casmi26-validate --method hybrid --classes C1,C2,C2h --database "$DB" "${FOLDM[@]}" \
    "${MODELS[@]}" --oof --tag "${TAG}_oof" 2>&1 | tee "$LOGS/${TAG}_oof.log"

  step "gold: fold encoder (B) vs v1 + single (A), per molecule" compare
  uv run casmi26-compare "$(latest "${TAG}_v1")" "$(latest "${TAG}_oof")" 2>&1 | tee "$LOGS/${TAG}_compare.log"

  step "silver (class 2), fold encoders out of fold" silver
  uv run casmi26-validate --method hybrid --lib enveda-180 --gold-keys src/casmi26/silver_keys.txt \
    --classes C2,C2h --database "$DB" "${FOLDM[@]}" "${MODELS[@]}" --oof --tag "${TAG}_silver" \
    2>&1 | tee "$LOGS/${TAG}_silver.log"

  printf '\n==> done. Fingerprint model alone and the full pipeline:\n'
  for t in v1 oof silver; do
    echo "-- $t"
    grep -E "fingerprint model alone|^(C1|C2|C2h) +[0-9]" "$LOGS/${TAG}_$t.log" | tail -4 || true
  done
  cat "$LOGS/${TAG}_compare.log"
  ;;
*)
  echo "usage: bash scripts/folds.sh prep | push K... | status | fetch | validate [TAG]"; exit 2 ;;
esac
