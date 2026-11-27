#!/usr/bin/env bash
# Class 3, the two measurements that come before any training (cluster/c3.py, cluster/c3_oracle.py):
#   report  the editing results re-read with the set's current class-3 definition (in no source: 36 molecules, not
#           the 188 "not in PubChem" of the first edit run), and the value of putting the first products at ranks
#           3.. instead of rank 2. No generation is rerun: it reads edit/edits.parquet.
#   oracle  FRIGID's decoder alone on the class-3 molecules (the set's + the 300 c3r training structures), with the
#           answer's formula and, one experiment per L4 at the same time:
#             GPU 0   the answer's own fingerprint            -> what the decoder can do at best
#             GPU 1   that fingerprint degraded (C3O_KEEP)    -> what it does with an encoder of that quality
#           Both write one line per molecule as they go; a rerun continues. The log ends with reach / hit@k by size
#           and the seconds per molecule (the Kaggle budget: 9 h for ~400 molecules on a T4).
# Needs the FRIGID environment c3.sh built on this node (/scratch_local/$USER/c3: fenv-*, frigid_site, frigid_assets).
#   bash cluster/submit.sh --name c3o --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 8 --no-stage -- bash cluster/c3_oracle.sh
#   C3O_N=160 molecules per experiment (all of the set's class 3 + c3r up to N; 0: all 336) | C3O_KEEP=0.75
#   rehearse  the board probe's insertion code (c3.py edit-insert, what scripts/ship_0492_c3edit.sh runs on Kaggle) on
#           the K3 molecules with empty lists: a check that it runs here before it runs there.
#   C3O_HOURS=6.5 generation budget | C3O_STEPS="report rehearse oracle"
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, train, K (kp-v4 results), P
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$C/oracle"; mkdir -p "$O"
STEPS="${C3O_STEPS:-report rehearse oracle}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
c3py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" "$@"; }
[ -f "$C/c3_set.parquet" ] || { echo "no $C/c3_set.parquet: run cluster/c3.sh first" >&2; exit 1; }
echo "[$(date -Is)] c3_oracle on $(hostname): steps '$STEPS'; results $O"

if has report; then
  if [ -f "$C/edit/edits.parquet" ]; then
    c3py edit-report --set "$C/c3_set.parquet" --edits "$C/edit/edits.parquet" --choice "$C/edit/edit_choice.json" \
      --scores "$K/rank2_nopop/kp_scores.parquet" --out "$C/edit/edit_report.csv" 2>&1 | tee "$C/edit_report.log"
  else
    echo "no $C/edit/edits.parquet: the report is skipped (C3_STEPS=edit bash cluster/c3.sh writes it)"
  fi
fi

if has rehearse; then      # the Kaggle step's own code path on the K3 molecules: empty lists in, the first 5 products out
  q="$R0/kp/queries.parquet"
  "$kenv/bin/python" -c "import pandas as pd, sys; q = pd.read_parquet(sys.argv[1], columns=['molecule_id']); pd.DataFrame({'molecule_id': q.molecule_id.astype(str).drop_duplicates(), 'smiles': 'C'}).to_csv(sys.argv[2], index=False)" "$q" "$O/rehearse_in.csv"
  c3py edit-insert --queries "$q" --hits "$K/hits.parquet" --fp-npz "$F.npz" --fp-csv "$F.csv" --code "$code" \
    --bits "$ds/casmi26-v2-pool/fp_bits.npy" --sub-in "$O/rehearse_in.csv" --sub-out "$O/rehearse_out.csv" --procs "$((P - 2))" 2>&1 | tee "$C/rehearse.log"
fi

if has oracle; then
  A="$X/frigid_assets"; site="$X/frigid_site"
  fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"
  if [ ! -f "$A/DLM.ckpt" ] || [ ! -x "$fenv/bin/python" ] || [ ! -d "$site" ]; then
    echo "the FRIGID environment is not on $(hostname) ($A, $X/fenv-*, $site): run on the node where c3.sh built it" >&2
    echo "(gpu01), or rebuild it there: rm $C/frigid_smoke.jsonl; C3_STEPS='set frigid' C3_FRIGID_N=2 bash cluster/c3.sh" >&2
    exit 1
  fi
  ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"
  keep="${C3O_KEEP:-0.75}"
  mols="$O/oracle_mols.tsv"
  [ -s "$mols" ] || c3py oracle-in --set "$C/c3_set.parquet" --keys "$CASMI_REPO/src/casmi26/c3r_keys.txt" --train "$train" \
    --out "$mols" --n "${C3O_N:-160}" --procs "$P" || exit 1
  dl="$(python3 -c "import time; print(time.time() + ${C3O_HOURS:-6.5} * 3600)")"
  run() {   # gpu, keep, name
    CUDA_VISIBLE_DEVICES="$1" PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
      "$fenv/bin/python" "$here/c3_oracle.py" --assets "$A" --mols "$mols" --out "$O/$3.jsonl" --keep "$2" --deadline "$dl" \
      ${C3O_MAX_ATTEMPTS:+--max-attempts "$C3O_MAX_ATTEMPTS"} ${C3O_N_REQUIRED:+--n-required "$C3O_N_REQUIRED"} > "$O/$3.log" 2>&1
  }
  echo "[$(date -Is)] $(( $(wc -l < "$mols") - 1 )) molecules; GPUs $ngpu; GPU 0: true fingerprint$([ "$ngpu" -ge 2 ] && echo "; GPU 1: keep $keep")"
  run 0 1.0 exact & p0=$!
  if [ "$ngpu" -ge 2 ]; then
    run 1 "$keep" "keep${keep/./}" & p1=$!
  else
    echo "one GPU only: the degraded-fingerprint experiment runs after the first one"
  fi
  wait "$p0"; [ -n "${p1:-}" ] && wait "$p1"
  [ "$ngpu" -ge 2 ] || run 0 "$keep" "keep${keep/./}"
  for f in "$O"/exact.log "$O"/keep*.log; do echo "== $f"; grep -E '"event"|Traceback|Error' "$f" | tail -n 5; done
  c3py oracle-score --mols "$mols" --preds "$O"/exact.jsonl "$O"/keep*.jsonl 2>&1 | tee "$C/oracle.log"
  echo "decision rule (plan v2): reach@25 with the true fingerprint < 0.25 -> FRIGID is dropped; otherwise the gap"
  echo "between the two experiments says how much an encoder is worth, and the seconds per molecule set the Kaggle budget."
fi
echo "[$(date -Is)] c3_oracle done"
