#!/usr/bin/env bash
# Decoder line (BART), step B2 in its first form: each pre-trained run (cluster/c3_bart.sh) continued on real pairs, our
# fingerprint model's honest predicted probabilities -> structure, for the K3 molecules that are not in the evaluation
# (about 3,900). One start per L4: GPU 0 from runs/exact, GPU 1 from runs/noise. The log's "EVAL step 0" is the start as
# it is; what must move is "pred" (pre-training alone: 0 of 300, 1-2 of 36 on class 3).
#   bash cluster/submit.sh --name c3bartft --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 3 --no-stage -- bash cluster/c3_bart_ft.sh
#   C3F_RUNS="exact noise" | C3F_CKPT=last.pt | C3F_STEPS=6000 | C3F_LR=5e-5 | C3F_EXACT=0.0 | C3F_TAG= (a second try kept apart)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; R="$C/bart/runs"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; py="$fenv/bin/python"
[ -x "$py" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -s "$O/fp_noise.npz" ] || { echo "no $O/fp_noise.npz: cluster/c3_bart_corpus.sh writes it" >&2; exit 1; }
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration"
if PYTHONPATH="$X/frigid_site" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$py" -c "$chk" 2>/dev/null; then export PYTHONPATH="$X/bart/pylib"; fi
"$py" -c "$chk" || { echo "no environment with torch and transformers (cluster/c3_bart.sh sets it up)" >&2; exit 1; }
tag="${C3F_TAG:-}"
echo "[$(date -Is)] c3_bart_ft on $(hostname): runs $R"
runs=(${C3F_RUNS:-exact noise})
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1
ft() {   # gpu, name
  local init="$R/$2/${C3F_CKPT:-last.pt}"
  [ -s "$init" ] || { echo "no $init" >&2; return 1; }
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false "$py" "$here/c3_bart.py" finetune --init "$init" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$R/ft_$2$tag" --steps "${C3F_STEPS:-6000}" --lr "${C3F_LR:-5e-5}" --exact "${C3F_EXACT:-0.0}" \
    > "$C/bart_ft_$2$tag.log" 2>&1
}
pids=()
for i in "${!runs[@]}"; do
  if [ "$i" -lt "$ngpu" ]; then ft "$i" "${runs[$i]}" & pids+=($!); fi
done
for p in "${pids[@]}"; do wait "$p"; done
for i in "${!runs[@]}"; do [ "$i" -ge "$ngpu" ] && ft 0 "${runs[$i]}"; done
for r in "${runs[@]}"; do echo "== from $r"; grep -a "start \|EVAL\|DONE\|Error\|Traceback" "$C/bart_ft_$r$tag.log" | cut -c1-430 | tail -n 16; done
echo "[$(date -Is)] c3_bart_ft done"
