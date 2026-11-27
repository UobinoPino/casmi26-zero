#!/usr/bin/env bash
# After cluster/c3_e2e.sh, one experiment per L4 at the same time:
#   GPU 0  fpnet   FRIGID fed by OUR fingerprint model instead of MIST, on the molecules of c3_e2e.sh with the
#                  pipeline's formula: the honest K3 FPNet (engine1-fp-k3, never saw these molecules) predicts 1,464 of
#                  the 4,096 ECFP4 bits; the others stay off. The plan's "variant A" question: on structures far from
#                  the training set (bronze), is our model a better input for the decoder than the fine-tuned MIST?
#                  Read against e2e.log's "pf" block: same molecules, same formula, same 30 attempts.
#   GPU 1  ft-all  the Kaggle version of the fine-tuned encoder: the same recipe as runs/ft with nothing held out but a
#                  random 1 % (the K3 and c3r structures are trained on). Needs the CPU job first:
#     bash cluster/submit.sh --name c3e-all --cpus 28 --mem 96 --hours 10 --no-stage -- env C3E_TAG=-all C3E_HELDOUT=0 C3E_STEPS="env data cache" bash cluster/c3_enc.sh
#                  It cannot be compared offline with runs/ft (it saw the test molecules of every offline set): it is
#                  uploaded only if runs/ft earns its place on the board.
#   bash cluster/submit.sh --name c3next --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 8 --after JOBID --no-stage -- bash cluster/c3_next.sh
#   C3N_HOURS=3 generation budget | C3N_THR=0.5 our model's bit threshold | C3E_HOURS=6 training budget
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, F (the K3 fingerprint model's query logits), ds, P
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$C/e2e"
c3py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" "$@"; }
A="$X/frigid_assets"; site="$X/frigid_site"; fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"
echo "[$(date -Is)] c3_next on $(hostname)"

# ---- GPU 1: the all-data fine-tuning, when its features are there
if [ -f "$C/enc-all/compact/shard_00/val/manifest.json" ]; then
  ( CASMI_CPUS=8 C3E_TAG=-all C3E_HELDOUT=0 C3E_RUNS=ft C3E_GPU=1 C3E_STEPS="env train" C3E_HOURS="${C3E_HOURS:-6}" \
      bash "$here/c3_enc.sh" > "$C/enc_all.log" 2>&1 ) & pt=$!
else
  echo "no features at $C/enc-all/compact (the CPU job c3e-all): ft-all is skipped"
fi

# ---- GPU 0: FRIGID from our fingerprint model
if [ -s "$O/mols_pf.tsv" ] && [ -f "$A/DLM.ckpt" ] && [ -x "$fenv/bin/python" ]; then
  dl="$(python3 -c "import time; print(time.time() + ${C3N_HOURS:-3} * 3600)")"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
    "$fenv/bin/python" "$here/c3_oracle.py" --assets "$A" --mols "$O/mols_pf.tsv" --out "$O/fpnet.jsonl" --deadline "$dl" \
    --max-attempts "${C3X_ATTEMPTS:-30}" --threshold "${C3N_THR:-0.5}" --fp-npz "$F.npz" --fp-csv "$F.csv" \
    --fp-bits "$ds/casmi26-v2-pool/fp_bits.npy" > "$O/fpnet.log" 2>&1
  echo "== $O/fpnet.log"; grep -aE '"event"|Traceback|Error' "$O/fpnet.log" | tail -n 5
  echo "== fpnet: why molecules got no candidates"; grep -o '"error": "[^"]*' "$O/fpnet.jsonl" | cut -c1-80 | sort | uniq -c | sort -rn | head -5
  { echo "#### fpnet: our fingerprint model's ECFP4 bits, the pipeline's formula"
    c3py oracle-score --mols "$O/mols_pf.tsv" --preds "$O/fpnet.jsonl"
    [ -s "$O/pf.jsonl" ] && { echo; echo "#### pf (again, for the comparison): fine-tuned MIST, the pipeline's formula"
      c3py oracle-score --mols "$O/mols_pf.tsv" --preds "$O/pf.jsonl"; }
  } 2>&1 | tee "$C/next.log"
else
  echo "no $O/mols_pf.tsv or no FRIGID environment here: run cluster/c3_e2e.sh first (gpu01)"
fi
[ -n "${pt:-}" ] && { wait "$pt"; echo "== ft-all"; tail -n 25 "$C/enc_all.log"; }
echo "[$(date -Is)] c3_next done"
