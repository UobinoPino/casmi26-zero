#!/usr/bin/env bash
# Decoder line (BART), step B2 at scale, continued: each try of cluster/c3_bart_ft2.sh goes on from its own last
# checkpoint (the same pairs, the same evaluation), with the learning rate started again. ft2's rate falls to a tenth
# over its 30,000 steps while the 300 molecules' hit@25 on the predicted fingerprints was still rising (0.21 at step
# 10,000 of try b). Try a on GPU 0, try b on GPU 1, as in ft2.
#   bash cluster/submit.sh --name c3bartft3 --host gpu01 --gpus 2 --cpus 16 --mem 96 --hours 6 --after JOBID --no-stage -- bash cluster/c3_bart_ft3.sh
#   C3G_TRIES="a b" | C3G_FROM=last (or best, best_rest) | C3G_STEPS=40000 | C3G_LR=3e-5 | C3G_BATCH=128 | C3G_EVERY=2000 | C3G_BEAMS=25 | C3G_OUT=/scratch_local/$USER/c3/bart/runs
# Each try keeps three checkpoints in C3G_OUT/ft3_<try>/ (about 0.6 GB each, on the node's own disk: /work has a quota):
#   last.pt, best.pt (hit@25 of the 300 + of class 3) and best_rest.pt (hit@25 of the 300 alone). Logs: $CASMI_RESULTS/c3/bart_ft3_<try>.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; F="$X/bart/oof"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; py="$fenv/bin/python"
[ -x "$py" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -s "$O/fp_noise.npz" ] || { echo "no $O/fp_noise.npz: cluster/c3_bart_corpus.sh writes it" >&2; exit 1; }
nf=0; for f in "$F"/oof*.oofall.npz; do [ -s "$f" ] && [ -s "${f%.npz}.csv" ] && nf=$((nf + 1)); done
[ "$nf" -ge 1 ] || { echo "no out-of-fold predictions in $F: cluster/c3_fpoof.sh writes them" >&2; exit 1; }
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration"
if PYTHONPATH="$X/frigid_site" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/bart/pylib"; fi
"$py" -c "$chk" || { echo "no environment with torch and transformers (cluster/c3_bart.sh sets it up)" >&2; exit 1; }
RO="${C3G_OUT:-$X/bart/runs}"; mkdir -p "$RO"
echo probe > "$C/.quota_probe" 2>/dev/null && rm -f "$C/.quota_probe" || { echo "cannot write in $C: the /work quota is full, free some space first" >&2; exit 1; }
tries=(${C3G_TRIES:-a b}); from="${C3G_FROM:-last}"; lr="${C3G_LR:-3e-5}"
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1
echo "[$(date -Is)] c3_bart_ft3 on $(hostname): tries ${tries[*]} from ft2_<try>/$from.pt, ${C3G_STEPS:-40000} steps at $lr, checkpoints in $RO"
ft() {   # gpu, try
  local init="$RO/ft2_$2/$from.pt"
  [ -s "$init" ] || { echo "no $init: try $2 skipped" | tee "$C/bart_ft3_$2.log" >&2; return 1; }
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false "$py" "$here/c3_bart.py" finetune --init "$init" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$RO/ft3_$2" --oof "$F/oof*.oofall.npz" --steps "${C3G_STEPS:-40000}" --batch "${C3G_BATCH:-128}" \
    --lr "$lr" --warmup 500 --eval-every "${C3G_EVERY:-2000}" --beams "${C3G_BEAMS:-25}" --exact 0.0 > "$C/bart_ft3_$2.log" 2>&1
}
rc=0
for ((i = 0; i < ${#tries[@]}; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < ${#tries[@]}; g++)); do ft "$g" "${tries[$((i + g))]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
done
for t in "${tries[@]}"; do
  echo "== ft3_$t (from ft2_$t/$from.pt, lr $lr)"
  grep -a "start \|EVAL\|DONE\|Error\|Traceback\|skipped" "$C/bart_ft3_$t.log" | sed 's/ | true_c3.*| pred_c3/ | pred_c3/' | cut -c1-400 | tail -n 24
  ls -la "$RO/ft3_$t"/*.pt 2>/dev/null | awk '{print "   " $5 / 1e9 " GB " $NF}'
done
echo "[$(date -Is)] c3_bart_ft3 done (rc $rc)"
exit "$rc"
