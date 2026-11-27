#!/usr/bin/env bash
# Class 3 (v0.18): the real-absent set, the forward model, class-3 validation with the decoder,
# then the C3 ranker, the class-3 gate and the insertion policy. Logs: experiments/logs/<tag>_*.log.
#
#   bash scripts/c3.sh prep            # C3R keys (needs PubChem) + forward model; ~15 min
#   bash scripts/c3.sh run [TAG]       # TAG default c3v1; validation + fit; ~1-2 h on 16 cores
#
# Between the two: the decoder trains on a Kaggle GPU (kaggle/train-fpgen, ~10 h) and is
# downloaded to models/fpgen.npz:
#   bash scripts/ship.sh --add "..." --commit "..." --push-only kaggle/train-fpgen "decoder"
#   uv run kaggle kernels output robertomanea/casmi26-train-fpgen -p models/
# Without models/fpgen.npz `run` measures the analog edits alone (harness, gate and policy still
# work). Then read the harness table and the "VERDICT (class 3)" line (or send the logs).
set -euo pipefail
cd "$(dirname "$0")/.."
CMD="${1:-run}"
TAG="${2:-c3v1}"
DB="${COCONUT:-$HOME/casmi-db/coconut.parquet}"
PUBCHEM="${PUBCHEM:-$HOME/casmi-db/pubchem_smiles.parquet}"
FPGEN="${FPGEN:-models/fpgen.npz}"
LOGS=experiments/logs
mkdir -p "$LOGS" experiments/c3
step() { printf '\n==> %s (log %s)\n' "$1" "$LOGS/${TAG}_$2.log"; }
FP=(--fp-model models/fp_model.npz --fp-model models/fp_model_single.npz)
W=()  # WORKERS=8 bash scripts/c3.sh run ...: fewer processes when memory is short
[[ -n "${WORKERS:-}" ]] && W=(--workers "$WORKERS")
MODELS=(--cleavage src/casmi26/cleavage.json --fragmodel src/casmi26/fragmodel.json
        --isorank src/casmi26/isorank.json --fwdmodel src/casmi26/fwdmodel.json)

if [[ "$CMD" == prep ]]; then
  TAG=prep
  if [[ -f src/casmi26/c3r_keys.txt ]]; then
    echo "src/casmi26/c3r_keys.txt exists: kept"
  elif [[ -f "$PUBCHEM" ]]; then
    step "C3R keys: NP-like training structures in neither PubChem nor COCONUT" c3r
    uv run casmi26-db c3r-keys --pubchem "$PUBCHEM" --coconut "$DB" --n 300 \
      2>&1 | tee "$LOGS/${TAG}_c3r.log"
  else
    echo "no $PUBCHEM: no C3R set (set PUBCHEM=... to build it); C3h alone will judge class 3"
  fi
  step "forward model (intensity of each fragment ion)" fwdmodel
  uv run casmi26-fwdmodel --out src/casmi26/fwdmodel.json 2>&1 | tee "$LOGS/${TAG}_fwdmodel.log"
  printf '\n==> done. Commit src/casmi26/fwdmodel.json%s before training the decoder on Kaggle.\n' \
    "$([[ -f src/casmi26/c3r_keys.txt ]] && echo ' and src/casmi26/c3r_keys.txt')"
  exit 0
fi
[[ "$CMD" == run ]] || { echo "usage: bash scripts/c3.sh prep | run [TAG]"; exit 2; }
[[ -f src/casmi26/fwdmodel.json ]] || { echo "no src/casmi26/fwdmodel.json: bash scripts/c3.sh prep"; exit 1; }
DEC=()
if [[ -f "$FPGEN" ]]; then DEC=(--fpgen "$FPGEN"); else echo "no $FPGEN: analog edits only"; fi

step "class-3 validation on enveda-np-examples: C1, C2, C2h (the gate's negatives), C3, C3h" validate
uv run casmi26-validate --method hybrid --classes C1,C2,C2h,C3,C3h --database "$DB" "${FP[@]}" \
  "${MODELS[@]}" --denovo "${DEC[@]}" "${W[@]}" --save-c3 "experiments/c3/$TAG.pkl" --tag "$TAG" \
  2>&1 | tee "$LOGS/${TAG}_validate.log"
RUNS=(--run "$(ls -t experiments/validate/*_"$TAG".csv | head -1)" --features "experiments/c3/$TAG.pkl")

if [[ -f src/casmi26/c3r_keys.txt ]]; then
  step "C3R: real class-3 molecules (in no database)" c3r
  uv run casmi26-validate --method hybrid --lib all --gold-keys src/casmi26/c3r_keys.txt \
    --classes C3R --database "$DB" "${FP[@]}" "${MODELS[@]}" --denovo "${DEC[@]}" "${W[@]}" \
    --save-c3 "experiments/c3/${TAG}r.pkl" --tag "${TAG}r" 2>&1 | tee "$LOGS/${TAG}_c3r.log"
  RUNS+=(--run "$(ls -t experiments/validate/*_"${TAG}r".csv | head -1)" --features "experiments/c3/${TAG}r.pkl")
fi

step "C3 ranker, class-3 gate, insertion policy" fit
uv run casmi26-c3 fit "${RUNS[@]}" --c3-share 0.4 2>&1 | tee "$LOGS/${TAG}_fit.log"

printf '\n==> done. Harness and verdict:\n'
grep -A 6 "class-3 harness" "$LOGS/${TAG}_fit.log" || true
grep -E "VERDICT \(class 3\)|kernel setting" "$LOGS/${TAG}_fit.log" || true
