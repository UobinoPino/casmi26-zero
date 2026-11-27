#!/usr/bin/env bash
# Decoder line (BART), the measure before the Kaggle notebook: the fine-tuned decoder as the test would use it.
# The EVAL lines of c3_bart_ft2.sh / c3_bart_ft3.sh hand the decoder the molecule's true formula; the test has only the
# precursor mass. Here, on the same 336 molecules (class 3 + 300 others of K3):
#   0  c3_bart.py formfit (once, a few minutes on one L4): element counts from the predicted fingerprint, fitted on the
#      fine-tuning's own pairs. With the mass they give formulas that need no library: for two thirds of class 3 the
#      corpus does not hold the true formula at all
#   1  c3_bart.py gen (FRIGID environment, one checkpoint per L4): beams from the true formula and from each of the first
#      C3N_FORMULAS formulas the mass gives, two ways: the corpus's formulas within C3N_PPM, the most frequent first
#      ('corpus'), and the formulas around the fitted counts, the nearest first ('fitted')
#   2  c3.py bart-score (notebook environment, CPU): the pool of each molecule filtered (structure, mass), repeats removed,
#      ordered by our fingerprint model's score, by the decoder's score or by beam rank; one checkpoint and all together;
#      per variant the answer first / in the first 10 / in the first 23, and what the list would earn from rank 3
#      The other molecules are split by our fingerprint model's own retrieval (answer in its first 25, or missed): the
#      board's molecules with no answer in the list are like class 3 or like the missed ones, not like the found ones.
#   bash cluster/submit.sh --name c3bartgen --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 2 --no-stage -- bash cluster/c3_bart_gen.sh
#   C3N_CKPTS="ft3_b/best ft2_a/best" (under /scratch_local/$USER/c3/bart/runs, without .pt) | C3N_FORMULAS=8 | C3N_PPM=10 | C3N_BEAMS=25 | C3N_REDO=1 (generate again) | C3N_FORMFIT=0 (corpus formulas only)
# Results: $CASMI_RESULTS/c3/bart_gen.log (the table), bart_gen.json, bart_gen2/<checkpoint>.parquet (every beam), bart_formfit.log.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, code, ds, P (the notebook environment: the fingerprints of step 2)
C="$CASMI_RESULTS/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; RO="${C3N_RUNS:-$X/bart/runs}"; D="$C/bart_gen"; mkdir -p "$D"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; fpy="$fenv/bin/python"
[ -x "$fpy" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -s "$O/fp_noise.npz" ] || { echo "no $O/fp_noise.npz: cluster/c3_bart_corpus.sh writes it" >&2; exit 1; }
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration"
fpp=""
if PYTHONPATH="$X/frigid_site" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/bart/pylib"; fi
PYTHONPATH="$fpp" "$fpy" -c "$chk" || { echo "no environment with torch and transformers (cluster/c3_bart.sh sets it up)" >&2; exit 1; }
cks=(${C3N_CKPTS:-ft3_b/best ft2_a/best})
ff=""
if [ "${C3N_FORMFIT:-1}" = 1 ]; then
  ff="$RO/formfit.pt"; D="$C/bart_gen2"; mkdir -p "$D"
  if [ ! -s "$ff" ]; then
    echo "[$(date -Is)] formfit: element counts from the predicted fingerprint (log $C/bart_formfit.log)"
    TOKENIZERS_PARALLELISM=false PYTHONPATH="$fpp" "$fpy" "$here/c3_bart.py" formfit --corpus "$O" --set "$C/c3_set.parquet" --out "$ff" \
      --oof "$X/bart/oof/oof*.oofall.npz" --ppm "${C3N_PPM:-10}" > "$C/bart_formfit.log" 2>&1
  fi
  grep -a "standard error\|EVAL\|Error\|Traceback" "$C/bart_formfit.log" 2>/dev/null | cut -c1-600
  [ -s "$ff" ] || { echo "formfit was not written (see $C/bart_formfit.log): corpus formulas only" >&2; ff=""; }
fi
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1
echo "[$(date -Is)] c3_bart_gen on $(hostname): checkpoints ${cks[*]} in $RO, ${C3N_FORMULAS:-8} formulas within ${C3N_PPM:-10} ppm, beams ${C3N_BEAMS:-25}"
gen() {   # gpu, checkpoint
  local nm="${2//\//-}"
  [ -s "$RO/$2.pt" ] || { echo "no $RO/$2.pt: skipped" >&2; return 1; }
  if [ -z "${C3N_REDO:-}" ] && [ -s "$D/$nm.parquet" ] && [ -s "$D/$nm.mols.parquet" ]; then echo "$nm: beams already written"; return 0; fi
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false PYTHONPATH="$fpp" "$fpy" "$here/c3_bart.py" gen --ckpt "$RO/$2.pt" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$D/$nm" --beams "${C3N_BEAMS:-25}" --formulas "${C3N_FORMULAS:-8}" --ppm "${C3N_PPM:-10}" ${ff:+--formfit "$ff"} > "$D/$nm.log" 2>&1
}
for ((i = 0; i < ${#cks[@]}; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < ${#cks[@]}; g++)); do gen "$g" "${cks[$((i + g))]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
done
pre=()
for c in "${cks[@]}"; do
  nm="${c//\//-}"; echo "== $nm"; grep -a "DONE\|Error\|Traceback" "$D/$nm.log" 2>/dev/null | cut -c1-500
  [ -s "$D/$nm.parquet" ] && pre+=("$D/$nm")
done
[ "${#pre[@]}" -ge 1 ] || { echo "no beams were written: see $D/*.log" >&2; tail -n 20 "$D"/*.log >&2; exit 1; }
PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" bart-score --gen "${pre[@]}" --set "$C/c3_set.parquet" --noise "$O/fp_noise.npz" \
  --fp-csv "$F.csv" --code "$code" --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$C/bart_gen" --ppm "${C3N_PPM:-10}" --procs "$((P > 4 ? P - 2 : 2))" 2>&1 | tee "$C/bart_gen.log"
echo "[$(date -Is)] c3_bart_gen done"
