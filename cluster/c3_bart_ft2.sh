#!/usr/bin/env bash
# Decoder line (BART), step B2 at scale: the pre-trained decoder continued on real pairs for ALL the training structures,
# our fingerprint model's out-of-fold predicted probabilities (cluster/c3_fpoof.sh) -> structure, plus the K3 pairs of
# cluster/c3_bart_ft.sh. Same evaluation as before (class 3 + 300 other K3 molecules), so the lines compare directly:
# the first fine-tuning, on 3,893 pairs, reached pred hit@10 0.09 of the 300 and 3 of the 36 of class 3 from runs/noise.
# Two tries at once, one per L4, both from runs/noise: learning rate 1e-4 (a) and 3e-5 (b).
#   bash cluster/submit.sh --name c3bartft2 --host gpu01 --gpus 2 --cpus 16 --mem 96 --hours 8 --no-stage -- bash cluster/c3_bart_ft2.sh
#   C3F_OUT=/scratch_local/$USER/c3/bart/runs (checkpoints) | C3F_INIT=noise/last.pt | C3F_STEPS=30000 | C3F_BATCH=128 | C3F_LRS="1e-4 3e-5" | C3F_EVERY=2000 | C3F_BEAMS=25 (the lines show hit@1, hit@10, hit@25: what counts for the board is ranks 3-25) | C3F_TAG= (another try kept apart)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; R="$C/bart/runs"; F="$X/bart/oof"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; py="$fenv/bin/python"
[ -x "$py" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -s "$O/fp_noise.npz" ] || { echo "no $O/fp_noise.npz: cluster/c3_bart_corpus.sh writes it" >&2; exit 1; }
nf=0; for f in "$F"/oof*.oofall.npz; do [ -s "$f" ] && [ -s "${f%.npz}.csv" ] && nf=$((nf + 1)); done
[ "$nf" -ge 1 ] || { echo "no out-of-fold predictions in $F: cluster/c3_fpoof.sh writes them" >&2; exit 1; }
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration"
if PYTHONPATH="$X/frigid_site" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/bart/pylib"; fi
"$py" -c "$chk" || { echo "no environment with torch and transformers (cluster/c3_bart.sh sets it up)" >&2; exit 1; }
tag="${C3F_TAG:-}"; init="$R/${C3F_INIT:-noise/last.pt}"
# the checkpoints (about 0.6 GB each, two per try) go to the node's own disk: /work has a quota; the logs stay on /work
RO="${C3F_OUT:-$X/bart/runs}"; mkdir -p "$RO"
echo probe > "$C/.quota_probe" 2>/dev/null && rm -f "$C/.quota_probe" || { echo "cannot write in $C: the /work quota is full, free some space first" >&2; exit 1; }
[ -s "$init" ] || { echo "no $init" >&2; exit 1; }
lrs=(${C3F_LRS:-1e-4 3e-5}); names=(a b c d)
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1
echo "[$(date -Is)] c3_bart_ft2 on $(hostname): $nf files of out-of-fold predictions in $F, start $init, learning rates ${lrs[*]}, checkpoints in $RO"
ft() {   # gpu, name, lr
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false "$py" "$here/c3_bart.py" finetune --init "$init" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$RO/ft2_$2$tag" --oof "$F/oof*.oofall.npz" --steps "${C3F_STEPS:-30000}" --batch "${C3F_BATCH:-128}" \
    --lr "$3" --warmup 500 --eval-every "${C3F_EVERY:-2000}" --beams "${C3F_BEAMS:-25}" --exact 0.0 > "$C/bart_ft2_$2$tag.log" 2>&1
}
pids=()
for i in "${!lrs[@]}"; do
  if [ "$i" -lt "$ngpu" ]; then ft "$i" "${names[$i]}" "${lrs[$i]}" & pids+=($!); fi
done
for p in "${pids[@]}"; do wait "$p"; done
for i in "${!lrs[@]}"; do [ "$i" -ge "$ngpu" ] && ft 0 "${names[$i]}" "${lrs[$i]}"; done
for i in "${!lrs[@]}"; do echo "== ${names[$i]} (lr ${lrs[$i]})"; grep -a "start \|EVAL\|DONE\|Error\|Traceback" "$C/bart_ft2_${names[$i]}$tag.log" | cut -c1-560 | tail -n 20; done
echo "[$(date -Is)] c3_bart_ft2 done"
