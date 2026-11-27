#!/usr/bin/env bash
# FRIGID end to end on K3, as it runs on Kaggle: our fine-tuned encoder (cluster/c3_enc.sh, runs/ft/best.pt) and the
# formula of the pipeline's first candidate, on molecules of every class. The oracle runs gave the answer's formula
# and looked at class 3 only; the board asks two more things:
#   - how often is the pipeline's formula the answer's (for class 3 its first candidate is a wrong structure)?
#   - where the gate opens, is FRIGID's first candidate right more often than the pipeline's first / second?
# One experiment per L4, on the same molecules:
#   GPU 0  pf  the pipeline's formula (the Kaggle situation)
#   GPU 1  tf  the answer's formula   (what a right formula would give: the gap is the formula's cost)
# The log ends with, per class and gate threshold, the MRR change of inserting FRIGID's first candidate at rank 1, 2
# or 3 against the list the molecule has offline: the rule for the notebook's insertion rank.
#   bash cluster/submit.sh --name c3e2e --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 4 --no-stage -- bash cluster/c3_e2e.sh
#   C3X_N=400 molecules (all of the set's class 3 + others at random) | C3X_HOURS=3 | C3X_ATTEMPTS=30 | C3X_ENC=ft
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, train, K (kp-v4 results), P
C="$R0/c3"; X="/scratch_local/$USER/c3"; E="$C/enc"; O="$C/e2e"; mkdir -p "$O"
c3py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" "$@"; }
enc="$E/runs/${C3X_ENC:-ft}/best.pt"
A="$X/frigid_assets"; site="$X/frigid_site"; fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"
[ -f "$A/DLM.ckpt" ] && [ -x "$fenv/bin/python" ] && [ -d "$site" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
[ -f "$enc" ] || { echo "no $enc: cluster/c3_enc.sh trains it" >&2; exit 1; }
echo "[$(date -Is)] c3_e2e on $(hostname): encoder $enc; results $O"

sc="$K/rank2_nopop/kp_scores.parquet"
[ -s "$O/mols_pf.tsv" ] || c3py k3-in --set "$C/c3_set.parquet" --scores "$sc" --cands "$K/cands.parquet" --out "$O/mols_pf.tsv" \
  --n "${C3X_N:-400}" 2>&1 | tee "$O/k3_in.log"
[ -s "$O/mols_pf.tsv" ] || { echo "no input written" >&2; exit 1; }
"$kenv/bin/python" -c "
import pandas as pd, sys
d = pd.read_csv(sys.argv[1], sep='\t', dtype=str)
d['formula'] = d.formula_true
d.to_csv(sys.argv[2], sep='\t', index=False)" "$O/mols_pf.tsv" "$O/mols_tf.tsv" || exit 1
[ -s "$O/spectra.parquet" ] || c3py oracle-spectra --mols "$O/mols_pf.tsv" --queries "$R0/kp/queries.parquet" --train "$train" \
  --out "$O/spectra.parquet" || exit 1
thr="$("$kenv/bin/python" -c "
import json, sys
best = None
for l in open(sys.argv[1]):
    j = json.loads(l)
    if j.get('event') == 'validation' and j.get('is_best'): best = j
print(round(best['calibration']['threshold'], 4) if best else 0.187)" "$(dirname "$enc")/metrics.jsonl" 2>/dev/null || echo 0.187)"
echo "threshold $thr; $(( $(wc -l < "$O/mols_pf.tsv") - 1 )) molecules"

dl="$(python3 -c "import time; print(time.time() + ${C3X_HOURS:-3} * 3600)")"
run() {   # gpu, name
  CUDA_VISIBLE_DEVICES="$1" PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
    "$fenv/bin/python" "$here/c3_oracle.py" --assets "$A" --mols "$O/mols_$2.tsv" --out "$O/$2.jsonl" --deadline "$dl" \
    --max-attempts "${C3X_ATTEMPTS:-30}" --threshold "$thr" --encoder "$enc" --spectra "$O/spectra.parquet" --features "$here" > "$O/$2.log" 2>&1
}
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"
run 0 pf & p0=$!
if [ "$ngpu" -ge 2 ]; then run 1 tf & p1=$!; fi
wait "$p0"; [ -n "${p1:-}" ] && wait "$p1"
[ "$ngpu" -ge 2 ] || run 0 tf
for n in pf tf; do echo "== $O/$n.log"; grep -aE '"event"|Traceback|Error' "$O/$n.log" | tail -n 4; done
echo "== pf: why molecules got no candidates"; grep -o '"error": "[^"]*' "$O/pf.jsonl" | cut -c1-80 | sort | uniq -c | sort -rn | head -6
{ cat "$O/k3_in.log" 2>/dev/null
  echo; echo "#### pf: the pipeline's formula (as on Kaggle)"
  c3py oracle-score --mols "$O/mols_pf.tsv" --preds "$O/pf.jsonl"
  echo; echo "#### tf: the answer's formula"
  c3py oracle-score --mols "$O/mols_pf.tsv" --preds "$O/tf.jsonl"
} 2>&1 | tee "$C/e2e.log"
echo "reading: 'MRR change per molecule of this class' is offline, against the K3 list of the world that holds the answer"
echo "(pool world for class 3). Board estimate = share of class 3 x its change + share of class 1/2 x its change."
echo "[$(date -Is)] c3_e2e done"
