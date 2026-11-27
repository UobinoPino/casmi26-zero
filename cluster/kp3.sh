#!/usr/bin/env bash
# KP job 3: the second version of the pipeline (results in $CASMI_RESULTS/kp-v2; the first version's files stay).
# New against cluster/kp1.sh + kp2.sh:
#   generators  tta2 and the library analogs join the fingerprint model and tta; 300 PubChem structures per generator
#   features    PubChem popularity (the tier-aligned arrays of dmitriigluzdov/casmi26-pubchem-popularity-prior:
#               substance records, synonyms, LOTUS references, natural-product membership ...), natural-product
#               likeness (RDKit NP_Score), the fragment check (casmi.frag: how much of the spectrum the candidate's
#               bond-breaking fragments explain), the analog generator's rank
#   ranker      30 settings instead of 12, selection on 0.5 gold + 0.4 bronze + 0.1 silver, every family removed in
#               turn, sealed fold, and honest scores for every query (kp_scores.parquet: the start of the ICEBERG /
#               GLACIER stage)
#   GPU 1       a third two-tower model in the background (KP_TT_TRAIN, default ttb2:b:1:10)
#   bash cluster/submit.sh --name kp3 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/kp3.sh
# A finished step is not redone: the same command continues after a time-out. KP_LIMIT=N: a trial on N molecules.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
K1="${CASMI_RESULTS:-/work/$USER/casmi-results}/kp"            # the first version: queries, the retrained scorer
export KP_TAG="${KP_TAG:--v2}"
source "$here/kp_common.sh"
echo "[$(date -Is)] KP job 3 on $(hostname); results in $K"
[ -f "$W/queries.parquet" ] || cp "$K1/queries.parquet" "$K1/queries.parquet.rows.npy" "$W/" || exit 2
pop="$(find /scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets "$CASMI_MASTER"/datasets \
        -name pc_lsid.npy 2>/dev/null | head -1)"; pop="${pop:+$(dirname "$pop")}"
echo "popularity dataset: ${pop:-NOT FOUND (no popularity features)}"
tpid=""; tname=""
spec="${KP_TT_TRAIN-ttb2:b:1:10}"
if [ -n "$spec" ]; then
  IFS=: read -r tname tv ts th <<< "$spec"
  if [ -f "$CASMI_RESULTS/tt/$tname/done" ]; then echo "two-tower $tname: already trained"; tname=""; else
    C="/scratch_local/$USER/tt-cache"; R="/scratch_local/$USER/tt-runs/$tname"; mkdir -p "$R" "$CASMI_RESULTS/tt/$tname"
    echo "[$(date -Is)] GPU 1: two-tower $tname (variant $tv, seed ${ts:-0}, ${th:-10} h; log $CASMI_RESULTS/tt/$tname.log)"
    ( CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 "$kenv/bin/python" "$here/tt.py" train --cache "$C" --out "$R" --variant "$tv" \
        --seed "${ts:-0}" --hours "${th:-10}" --batch "${TT_BATCH:-512}" > "$CASMI_RESULTS/tt/$tname.log" 2>&1
      rc=$?; cp -f "$R"/best.pt "$R"/last.pt "$R"/metrics.jsonl "$CASMI_RESULTS/tt/$tname/" 2>/dev/null
      [ $rc -eq 0 ] && touch "$CASMI_RESULTS/tt/$tname/done"; exit $rc ) &
    tpid=$!
  fi
fi
lane() {
  export CUDA_VISIBLE_DEVICES=0
  local lim=(); [ -n "${KP_LIMIT:-}" ] && lim=(--limit "$KP_LIMIT")
  local asg="$SPL/splitk_assignment.parquet" q="$W/queries.parquet" tts="" m f
  for m in ${KP_TT:-tta tta2}; do f="$CASMI_RESULTS/tt/$m/best.pt"; [ -f "$f" ] && tts="$tts,$m=$f"; done
  echo "[$(date -Is)] two-tower generators: ${tts#,}"
  if [ ! -f "$K/hits.parquet" ]; then
    py library --train "$train" --queries "$q" --hits-out "$K/hits.parquet" --assignment "$asg" --query-rows "$q.rows.npy" --procs "$((P / 2))" || return 1
  fi
  if [ ! -f "$K/cands.parquet" ]; then
    py stagea --queries "$q" --out "$K/cands.parquet" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" \
      --fp-npz "$F.npz" --fp-csv "$F.csv" --tt "${tts#,}" --hits "$K/hits.parquet" ${pop:+--pop "$pop"} --topn "${KP_TOPN:-300}" \
      --procs "$((P - 6))" "${lim[@]}" || return 1
  fi
  if [ ! -f "$K/lib.parquet" ]; then
    py library --train "$train" --queries "$q" --cands "$K/cands.parquet" --out "$K/lib.parquet" --assignment "$asg" \
      --query-rows "$q.rows.npy" --procs "$((P / 2))" || return 1
  fi
  local feats=(--feat "$K/lib.parquet")
  if [ ! -f "$K/frag.parquet" ]; then
    py frag --queries "$q" --cands "$K/cands.parquet" --code "$code" --out "$K/frag.parquet.tmp" --procs "$((P - 6))" \
      && mv "$K/frag.parquet.tmp" "$K/frag.parquet" || echo "FRAGMENT FEATURES FAILED: the ranker runs without them"
  fi
  [ -f "$K/frag.parquet" ] && feats+=(--feat "$K/frag.parquet")
  local sc="$K1/scorer-k3"
  if [ -f "$sc/final_model.pt" ]; then
    if [ ! -f "$K/scorer_k3.parquet" ]; then
      py scorer --bundle "$sc" --ckpt "$sc/final_model.pt" --queries "$q" --cands "$K/cands.parquet" --out "$K/scorer_k3.parquet.tmp" \
        --procs "$((P - 6))" && mv "$K/scorer_k3.parquet.tmp" "$K/scorer_k3.parquet" || echo "SCORER FEATURES FAILED: the ranker runs without them"
    fi
    [ -f "$K/scorer_k3.parquet" ] && feats+=(--feat "$K/scorer_k3.parquet")
  else
    echo "no retrained scorer in $sc: the ranker runs without its features"
  fi
  for f in ${KP_FEATS:-}; do feats+=(--feat "$f"); done
  echo "[$(date -Is)] ranker: ${feats[*]}"
  rank --cands "$K/cands.parquet" "${feats[@]}" --splits "$SPL" --out "$K/rank" --trials "${KP_TRIALS:-30}" --threads "$((P - 6))" --ablate \
    2>&1 | tee "$K/rank.log"
}
( lane ) || echo "LANE FAILED: see above; the two-tower training continues"
if [ -n "$tpid" ]; then
  echo "[$(date -Is)] waiting for the two-tower training"
  wait "$tpid"; echo "two-tower $tname exit code $?"
  grep -E "^(done|RESTORED)" "$CASMI_RESULTS/tt/$tname.log" | tail -n 6 | cut -c1-300
  grep "^VAL" "$CASMI_RESULTS/tt/$tname.log" | tail -n 2 | cut -c1-500
fi
ls -la "$K" "$K/rank" 2>/dev/null | head -40
