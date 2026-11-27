#!/usr/bin/env bash
# Decoder line (BART) on another fingerprint model: the whole chain again, to see whether better fingerprints reach the
# decoder. C3H_VARIANT names the variant of casmi26.fpnet2 (docs/FPNET_ANALISI.md, part 8); it needs
#   its K3 predictions      /scratch_local/$USER/c3/fpvar/var<MIN>-<variant>.{npz,csv}       (cluster/c3_fpvar.sh)
#   its out-of-fold files   /scratch_local/$USER/c3/bart/oof-<variant>/oof*.oofall.{npz,csv}  (cluster/c3_fpoof.sh, C3O_VARIANT)
# Steps:
#   1  c3.py bart-noise: the K3 molecules' logits of that model beside their true bits (fp_noise-<variant>.npz), what the
#      decoder's evaluation and its K3 training rows read
#   2  c3_bart.py finetune, two tries at once, one per L4, the evaluation of ft2 / ft3 (class 3 + 300 other K3 molecules):
#        a  from the pre-trained decoder (runs/noise/last.pt), learning rate 1e-4, 30,000 steps: ft2_a's recipe
#        b  from the best decoder of the fingerprint model in use (ft3_b/best.pt), 3e-5, 20,000 steps
#      To compare: with the model in use the 300 molecules reached hit@25 0.24-0.25 and class 3 4-6 of 36.
#   3  the measure in the test's conditions (formula from the mass, the corpus's formulas): c3_bart.py gen for the two
#      best checkpoints and c3.py bart-score, with the same three groups of molecules as cluster/c3_bart_gen.sh
#      (to compare: retrieval misses, tail 0.037-0.040; class 3, tail 0.006-0.022)
#   bash cluster/submit.sh --name c3bartft4 --host gpu01 --gpus 2 --cpus 16 --mem 96 --hours 9 --after JOBID --no-stage -- bash cluster/c3_bart_ft4.sh
#   C3H_VARIANT=dec+mz+rare | C3H_MIN=180 | C3H_STEPS_A=30000 | C3H_STEPS_B=20000 | C3H_BATCH=128 | C3H_EVERY=2000 | C3H_BEAMS=25 | C3H_FORMULAS=8
# Results: $CASMI_RESULTS/c3/bart_ft4_{a,b}-<variant>.log (EVAL lines), bart_gen-<variant>.log (the table) and .json;
# checkpoints in /scratch_local/$USER/c3/bart/runs/ft4_{a,b}-<variant>/.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, code, ds, F, P (the notebook environment: fingerprints, bart-score)
C="$CASMI_RESULTS/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; RO="$X/bart/runs"; R="$C/bart/runs"
v="${C3H_VARIANT:-dec+mz+rare}"; t="${v//+/_}"; m="${C3H_MIN:-180}"
Q="$X/fpvar/var$m-$t"; FO="$X/bart/oof-$t"; NZ="$X/bart/noise/fp_noise-$t.npz"; D="$C/bart_gen-$t"; mkdir -p "$D" "$RO" "$(dirname "$NZ")"
fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; fpy="$fenv/bin/python"
[ -x "$fpy" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
for f in "$Q.npz" "$Q.csv" "$O/corpus.json" "$C/c3_set.parquet"; do [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }; done
nf=0; for f in "$FO"/oof*.oofall.npz; do [ -s "$f" ] && [ -s "${f%.npz}.csv" ] && nf=$((nf + 1)); done
[ "$nf" -ge 1 ] || { echo "no out-of-fold predictions in $FO: C3O_VARIANT=$v cluster/c3_fpoof.sh writes them" >&2; exit 1; }
chk="import torch, transformers, pyarrow, pandas, rdkit; from transformers import BartForConditionalGeneration"
fpp=""
if PYTHONPATH="$X/frigid_site" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/frigid_site"
elif PYTHONPATH="$X/bart/pylib" "$fpy" -c "$chk" 2>/dev/null; then fpp="$X/bart/pylib"; fi
PYTHONPATH="$fpp" "$fpy" -c "$chk" || { echo "no environment with torch and transformers (cluster/c3_bart.sh sets it up)" >&2; exit 1; }
echo probe > "$C/.quota_probe" 2>/dev/null && rm -f "$C/.quota_probe" || { echo "cannot write in $C: the /work quota is full, free some space first" >&2; exit 1; }
echo "[$(date -Is)] c3_bart_ft4 on $(hostname): fingerprint variant $v, $nf out-of-fold files in $FO, K3 predictions $Q"

# 1 ---- the K3 molecules' logits of this fingerprint model beside the true bits
if [ ! -s "$NZ" ]; then
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" bart-noise --set "$C/c3_set.parquet" --fp-npz "$Q.npz" --fp-csv "$Q.csv" \
    --code "$code" --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$NZ" || { echo "bart-noise failed" >&2; exit 1; }
fi
[ -s "$NZ" ] || { echo "no $NZ" >&2; exit 1; }

# 2 ---- the two fine-tunings
inits=("$R/noise/last.pt" "$RO/ft3_b/best.pt"); lrs=(1e-4 3e-5); steps=("${C3H_STEPS_A:-30000}" "${C3H_STEPS_B:-20000}"); names=(a b)
ft() {   # gpu, index
  local i="$2"; local nm="ft4_${names[$i]}-$t"
  [ -s "${inits[$i]}" ] || { echo "no ${inits[$i]}: try ${names[$i]} skipped" | tee "$C/bart_$nm.log" >&2; return 1; }
  if [ -s "$RO/$nm/best.pt" ] && grep -aq "DONE" "$C/bart_$nm.log" 2>/dev/null; then echo "$nm: already fine-tuned"; return 0; fi
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false PYTHONPATH="$fpp" "$fpy" "$here/c3_bart.py" finetune --init "${inits[$i]}" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$RO/$nm" --oof "$FO/oof*.oofall.npz" --noise "$NZ" --steps "${steps[$i]}" --batch "${C3H_BATCH:-128}" \
    --lr "${lrs[$i]}" --warmup 500 --eval-every "${C3H_EVERY:-2000}" --beams "${C3H_BEAMS:-25}" --exact 0.0 > "$C/bart_$nm.log" 2>&1
}
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1; [ "$ngpu" -le 2 ] || ngpu=2
rc=0
for ((i = 0; i < 2; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < 2; g++)); do ft "$g" "$((i + g))" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
done
cks=()
for i in 0 1; do
  nm="ft4_${names[$i]}-$t"
  echo "== $nm (from ${inits[$i]}, lr ${lrs[$i]})"
  grep -a "start \|EVAL\|DONE\|Error\|Traceback\|skipped" "$C/bart_$nm.log" 2>/dev/null | sed 's/ | true_c3.*| pred_c3/ | pred_c3/' | cut -c1-400 | tail -n 20
  [ -s "$RO/$nm/best.pt" ] && cks+=("$nm/best")
done
[ "${#cks[@]}" -ge 1 ] || { echo "no fine-tuned checkpoint: see $C/bart_ft4_*-$t.log" >&2; exit 1; }

# 3 ---- the test's conditions: formula from the mass (the corpus's formulas), every checkpoint, the three groups
gen() {   # gpu, checkpoint
  local nm="${2//\//-}"
  if [ -z "${C3H_REDO:-}" ] && [ -s "$D/$nm.parquet" ] && [ -s "$D/$nm.mols.parquet" ]; then echo "$nm: beams already written"; return 0; fi
  CUDA_VISIBLE_DEVICES="$1" TOKENIZERS_PARALLELISM=false PYTHONPATH="$fpp" "$fpy" "$here/c3_bart.py" gen --ckpt "$RO/$2.pt" --corpus "$O" \
    --set "$C/c3_set.parquet" --out "$D/$nm" --noise "$NZ" --beams "${C3H_BEAMS:-25}" --formulas "${C3H_FORMULAS:-8}" --ppm 10 > "$D/$nm.log" 2>&1
}
for ((i = 0; i < ${#cks[@]}; i += ngpu)); do
  pids=()
  for ((g = 0; g < ngpu && i + g < ${#cks[@]}; g++)); do gen "$g" "${cks[$((i + g))]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
done
pre=()
for c in "${cks[@]}"; do
  nm="${c//\//-}"; echo "== $nm"; grep -a "DONE\|Error\|Traceback" "$D/$nm.log" 2>/dev/null | cut -c1-500
  [ -s "$D/$nm.parquet" ] && pre+=("$D/$nm")
done
[ "${#pre[@]}" -ge 1 ] || { echo "no beams were written: see $D/*.log" >&2; tail -n 20 "$D"/*.log >&2; exit 1; }
PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" bart-score --gen "${pre[@]}" --set "$C/c3_set.parquet" --noise "$NZ" \
  --fp-csv "$F.csv" --code "$code" --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$C/bart_gen-$t" --ppm 10 --procs "$((P > 4 ? P - 2 : 2))" 2>&1 | tee "$C/bart_gen-$t.log"
echo "[$(date -Is)] c3_bart_ft4 done (rc $rc)"
exit "$rc"
