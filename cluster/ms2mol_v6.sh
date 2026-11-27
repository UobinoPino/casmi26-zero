#!/usr/bin/env bash
# MS2Mol-style m6: two models trained from scratch IN PARALLEL (one per GPU) on the novelty split
# (cluster/ms2mol_novel_split.py: the real absent natural products held out, half of them with every relative at
# Tanimoto >= 0.6 taken out of training too), so that for the first time the score we train against is the board's
# class 3 (m4a: Murcko held-out 0.229, board without training and pool structures 0.003).
#   m6a  control: m2's recipe on the five-adduct export, with the fingerprint head
#        (--meta --n-adducts 5 --max-len 256 --aug 0.5 --fp-bits 2048, lr 3e-4)
#   m6b  the MS2Mol paper's regularisation against recall: precursor masked half of the time, loss weighted
#        1 / (entries of the structure), dropout 0.2, every spectrum augmented
# Same data, vocabulary rule, size and epochs: the difference on "test" (hard) is the recipe's effect on novel
# structures; "test_easy" shows what recall adds. Training continues from last.pt when the job is run again.
#   bash cluster/submit.sh --name ms6 --host gpu01 --gpus 2 --cpus 28 --mem 200 --hours 16 --no-stage -- bash cluster/ms2mol_v6.sh
#   SKIP_TRAIN=1: only the tests.  EPOCHS (default 18).  VARIANTS="a b" (one of them: that one on GPU 0).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env > /dev/null
export PYTHONPATH="$here:$CASMI_REPO/src:$PYTHONPATH" PYTHONUNBUFFERED=1
log() { echo "[$(date -Is)] $*"; }
D="$DIFFMS_DATA/allpos5" RUNS="/scratch_local/$USER/ms2mol-runs"
[ -e "$D/export.json" ] || { echo "missing $D/export.json" >&2; exit 2; }
S="$D/splits/split_novel.tsv"
if [ ! -f "$S" ]; then
  "$DIFFMS_PY" "$here/ms2mol_novel_split.py" --data "$D" --keys "$CASMI_REPO/src/casmi26/c3r_keys.txt" --margin "${MARGIN:-0.6}"
fi
mkdir -p "$CASMI_RESULTS/ms2mol"; cp -f "$D/splits/split_novel.json" "$CASMI_RESULTS/ms2mol/split_novel.json"
extra_a=""
extra_b="--prec-mask 0.5 --weight-structures --dropout 0.2"
one() {   # one VARIANT GPU
  local v="$1" gpu="$2" run="m6$1" aug=0.5 extra
  [ "$v" = b ] && aug=1.0
  extra="$(eval echo "\$extra_$v")"
  local R="$RUNS/$run" O="$CASMI_RESULTS/ms2mol/$run"; mkdir -p "$R" "$O"
  export CUDA_VISIBLE_DEVICES="$gpu"
  if [ "${SKIP_TRAIN:-0}" != 1 ]; then
    log "train $run on GPU $gpu: ${EPOCHS:-18} epochs, aug $aug $extra"
    # shellcheck disable=SC2086
    "$DIFFMS_PY" "$here/ms2mol.py" train --data "$D" --split-file "$S" --out "$R" --epochs "${EPOCHS:-18}" --batch "${BS:-128}" \
      --lr "${LR:-3e-4}" --warmup 2000 --beta2 0.98 --workers 12 --meta --n-adducts 5 --max-len 256 --aug "$aug" \
      --fp-bits 2048 --fp-weight 1.0 $extra \
      2>&1 | tee -a "$R/train.log" | grep --line-buffered -E "^(data|model|continuing|EPOCH)|Error|Traceback" | sed "s/^/[$run] /"
    cp -f "$R/metrics.jsonl" "$O/" || true
  fi
  for sp in test test_easy; do
    log "test $run: $sp (true formula)"
    "$DIFFMS_PY" "$here/ms2mol.py" eval --data "$D" --split-file "$S" --split "$sp" --ckpt "$R/${CKPT:-best}.pt" --out "$R/novel-$sp" \
      --beam 25 --amp fp16 --limit "${LIMIT:-400}" 2>&1 \
      | grep --line-buffered -E '^ "(n|top1|top10|mrr25|any_candidate|seconds_per_molecule)"' | sed "s/^/[$run $sp] /" || true
    cp -rf "$R/novel-$sp" "$O/" || true
  done
}
gpu=0; pids=()
for v in ${VARIANTS:-a b}; do
  case "$v" in a|b) ;; *) echo "unknown variant $v" >&2; exit 2 ;; esac
  one "$v" "$gpu" & pids+=($!)
  gpu=$((gpu + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
log "done rc $rc (board reference: m4a without training and pool structures 0.003)"
exit $rc
