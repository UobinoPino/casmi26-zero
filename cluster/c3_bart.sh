#!/usr/bin/env bash
# Decoder line (BART), step B1: pre-training on the corpus of cluster/c3_bart_corpus.sh, one run per L4:
#   GPU 0  noise  the exact fingerprint seen through our fingerprint model's errors (80 % of the inputs)
#   GPU 1  exact  exact fingerprints only (MS-BART's way): the comparison that says what the noise buys
# Each run evaluates itself every 10,000 steps on K3 molecules the corpus never held (all of class 3 + 300 others):
# "true" = from the exact fingerprint (FRIGID's oracle on class 3 was 0.55 reached), "pred" = from the honest predicted
# one (FRIGID with our encoder: first candidate right for 1 of 33). A job stops at its time budget and the next one
# resumes from last.pt: submit it again as it is.
#   bash cluster/submit.sh --name c3bart --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 16 --no-stage -- bash cluster/c3_bart.sh
#   C3B_HOURS=15 | C3B_RUNS="noise exact" | C3B_STEPS=300000 | C3B_BATCH=256
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; R="$C/bart/runs"; mkdir -p "$R"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"
[ -x "$fenv/bin/python" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -s "$O/corpus.json" ] || { echo "no corpus in $O: cluster/c3_bart_corpus.sh builds it" >&2; exit 1; }
# transformers: FRIGID's own copy sits in frigid_site, not in its environment; if that does not import either, it is
# installed from PyPI into its own folder (once), without its dependencies' heavy parts (torch and numpy stay FRIGID's)
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
py="$fenv/bin/python"
if [ -d "$X/frigid_site" ] && PYTHONPATH="$X/frigid_site" "$py" -c "$chk" 2>/dev/null; then
  export PYTHONPATH="$X/frigid_site"
elif ! "$py" -c "$chk" 2>/dev/null; then
  B="$X/bart/pylib"
  if ! PYTHONPATH="$B" "$py" -c "$chk" 2>/dev/null; then
    echo "transformers not found: installing it into $B (no other package of the environment is touched)"
    rm -rf "$B"; "$py" -m pip install -q --no-deps --target "$B" "transformers==4.56.2" "tokenizers>=0.22,<0.23" "huggingface_hub>=0.34,<1.0" \
      safetensors regex fsspec filelock pyyaml tqdm requests packaging typing_extensions || exit 1
  fi
  export PYTHONPATH="$B"
fi
"$py" -c "$chk" || { echo "no environment with torch and transformers" >&2; exit 1; }
echo "python $py${PYTHONPATH:+ (PYTHONPATH $PYTHONPATH)}"
echo "[$(date -Is)] c3_bart on $(hostname): corpus $O; runs $R"
runs=(${C3B_RUNS:-noise exact})
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1
train() {   # gpu, name
  local ex=0.2; [ "$2" = exact ] && ex=1.0
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false "$py" "$here/c3_bart.py" train --corpus "$O" --set "$C/c3_set.parquet" \
    --out "$R/$2" --resume --hours "${C3B_HOURS:-15}" --steps "${C3B_STEPS:-300000}" --batch "${C3B_BATCH:-256}" --exact "$ex" \
    --workers 6 >> "$C/bart_$2.log" 2>&1
}
pids=()
for i in "${!runs[@]}"; do
  if [ "$i" -lt "$ngpu" ]; then train "$i" "${runs[$i]}" & pids+=($!); fi
done
for p in "${pids[@]}"; do wait "$p"; done
for i in "${!runs[@]}"; do [ "$i" -ge "$ngpu" ] && train 0 "${runs[$i]}"; done
for r in "${runs[@]}"; do echo "== $r"; grep -a "EVAL\|DONE\|Error\|Traceback" "$C/bart_$r.log" | tail -n 8; done
echo "[$(date -Is)] c3_bart done"
