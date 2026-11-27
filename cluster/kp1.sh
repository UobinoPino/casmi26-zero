#!/usr/bin/env bash
# KP job 1 (two GPUs, one job). Everything the one-ranker pipeline needs except the scorer's features:
#   GPU 0  the scorer kit retrained without the K3 queries and their margin (cluster/scorer_k3.py, up to 11.8 h)
#   GPU 1  a second two-tower model with the divergence guard (KP_TT_TRAIN, default tta2:a:0:10 = 10 h), and next to it:
#          the queries' spectra -> candidates with the retrieval scores (stage A) -> library features -> a first
#          ranker without the scorer (cluster/kp_rank.py): the pipeline's first honest numbers, about 2 h in
#   bash cluster/submit.sh --name kp1 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/kp1.sh
# KP_TT: two-tower runs used as generators if their best.pt exists (default: tta). KP_LIMIT=N: only N molecules (a trial).
# KP_TT_TRAIN="": no two-tower training. KP_SKIP_SCORER=1: no scorer training (a rerun after a time-out of the other lane).
# KP_ALL=1: also the kit on every row (the scorer for Kaggle, not used offline), on GPU 1.
# KP_SCORER_ARGS: passed to cluster/scorer_k3.py (a trial: "--epochs 1 --holdout-hours 0.1 --refit-hours 0.1"). KP_TAG: see kp_common.sh.
# A finished step is not redone (its file exists): the same command continues after a time-out.
# Results: $CASMI_RESULTS/kp/{cands,lib}.parquet, rank1/, scorer-k3/, *.log; $CASMI_RESULTS/tt/<name>/
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/kp_common.sh"
echo "[$(date -Is)] KP job 1 on $(hostname); results in $K"
spid=""; apid=""; tpid=""; tname=""
if [ -z "${KP_SKIP_SCORER:-}" ] && [ ! -f "$K/scorer-k3/final_model.pt" ]; then
  if find_kit; then
    echo "[$(date -Is)] GPU 0: scorer kit from $kit (log $K/scorer_k3.log)"
    # shellcheck disable=SC2086
    ( CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 "$kenv/bin/python" "$here/scorer_k3.py" --kit "$kit" --train "$train" \
        --assignment "$SPL/splitk_assignment.parquet" --work "$W/scorer-work" --out "$K/scorer-k3" ${KP_SCORER_ARGS:-} > "$K/scorer_k3.log" 2>&1 ) &
    spid=$!
    if [ -n "${KP_ALL:-}" ] && [ ! -f "$K/scorer-all/final_model.pt" ]; then
      echo "[$(date -Is)] GPU 1: the same kit on every row, for Kaggle (log $K/scorer_all.log)"
      # shellcheck disable=SC2086
      ( CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 "$kenv/bin/python" "$here/scorer_k3.py" --kit "$kit" --train "$train" \
          --work "$W/scorer-work-all" --out "$K/scorer-all" ${KP_SCORER_ARGS:-} > "$K/scorer_all.log" 2>&1 ) &
      apid=$!
    fi
  else
    echo "SCORER KIT NOT FOUND (sanpier/casmi-spectrum-model-v1): the scorer is not trained in this job" >&2
  fi
fi
spec="${KP_TT_TRAIN-tta2:a:0:10}"
if [ -n "$spec" ]; then
  IFS=: read -r tname tv ts th <<< "$spec"
  if [ -f "$CASMI_RESULTS/tt/$tname/done" ]; then echo "two-tower $tname: already trained"; tname=""; else
    C="/scratch_local/$USER/tt-cache"; R="/scratch_local/$USER/tt-runs/$tname"; mkdir -p "$R" "$CASMI_RESULTS/tt/$tname"
    [ -f "$C/prepare.json" ] || "$kenv/bin/python" "$here/tt.py" prepare --train "$train" --splits "$SPL" --cache "$C" --procs 8 || exit 1
    echo "[$(date -Is)] GPU 1: two-tower $tname (variant $tv, seed ${ts:-0}, ${th:-10} h; log $CASMI_RESULTS/tt/$tname.log)"
    ( CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 "$kenv/bin/python" "$here/tt.py" train --cache "$C" --out "$R" --variant "$tv" \
        --seed "${ts:-0}" --hours "${th:-10}" --batch "${TT_BATCH:-512}" > "$CASMI_RESULTS/tt/$tname.log" 2>&1
      rc=$?; cp -f "$R"/best.pt "$R"/last.pt "$R"/metrics.jsonl "$CASMI_RESULTS/tt/$tname/" 2>/dev/null
      [ $rc -eq 0 ] && touch "$CASMI_RESULTS/tt/$tname/done"; exit $rc ) &
    tpid=$!
  fi
fi
# the candidates-to-ranker lane: a failure here never ends the job (the trainings go on; the same command resumes it)
lane() {
  export CUDA_VISIBLE_DEVICES=1
  local lim=(); [ -n "${KP_LIMIT:-}" ] && lim=(--limit "$KP_LIMIT")
  [ -f "$W/queries.parquet" ] || py queries --train "$train" --splits "$SPL" --out "$W/queries.parquet" || return 1
  cp -f "$W/queries.parquet" "$W/queries.parquet.rows.npy" "$K/" 2>/dev/null
  local tts="" m f s
  for m in ${KP_TT:-tta}; do
    f="$CASMI_RESULTS/tt/$m/best.pt"; s="/scratch_local/$USER/tt-runs/$m/best.pt"
    [ -f "$f" ] || { [ -f "$s" ] && mkdir -p "$CASMI_RESULTS/tt/$m" && cp -f "$s" "$f"; }
    [ -f "$f" ] && tts="$tts,$m=$f"
  done
  echo "[$(date -Is)] two-tower generators: ${tts#,}"
  if [ ! -f "$K/cands.parquet" ]; then
    py stagea --queries "$W/queries.parquet" --out "$K/cands.parquet" --code "$code" --pool "$ds/casmi26-v2-pool" \
      --pc "$ds/casmi26-pubchem-tier" --fp-npz "$F.npz" --fp-csv "$F.csv" --tt "${tts#,}" --procs "$((P - 8))" "${lim[@]}" || return 1
  fi
  if [ ! -f "$K/lib.parquet" ]; then
    py library --train "$train" --queries "$W/queries.parquet" --cands "$K/cands.parquet" --out "$K/lib.parquet" \
      --assignment "$SPL/splitk_assignment.parquet" --query-rows "$W/queries.parquet.rows.npy" --procs "$((P / 2))" || return 1
  fi
  echo "[$(date -Is)] first ranker (no scorer features yet)"
  rank --cands "$K/cands.parquet" --feat "$K/lib.parquet" --splits "$SPL" --out "$K/rank1" --trials "${KP_TRIALS:-6}" \
    --threads "$((P / 2))" 2>&1 | tee "$K/rank1.log"
}
( lane ) || echo "LANE FAILED (candidates / library / first ranker): see above; the trainings continue"
if [ -n "$tpid" ]; then
  echo "[$(date -Is)] waiting for the two-tower training"
  wait "$tpid"; echo "two-tower $tname exit code $?"
  grep -E "^(data:|done|RESTORED)" "$CASMI_RESULTS/tt/$tname.log" | tail -n 8 | cut -c1-300
  grep "^VAL" "$CASMI_RESULTS/tt/$tname.log" | tail -n 3 | cut -c1-500
fi
if [ -n "$spid" ]; then
  echo "[$(date -Is)] waiting for the scorer training"
  wait "$spid"; echo "scorer training exit code $?"
  grep -E "TRAIN FILE|CFG|PREP_DONE|TRAIN_RESULT|SCORER_K3_DONE|Error|Traceback" "$K/scorer_k3.log" | cut -c1-600 | tail -n 12
fi
if [ -n "$apid" ]; then
  wait "$apid"; echo "all-rows scorer training exit code $?"
  grep -E "TRAIN_RESULT|SCORER_K3_DONE|Error|Traceback" "$K/scorer_all.log" | cut -c1-600 | tail -n 6
fi
ls -la "$K" "$K/scorer-k3" 2>/dev/null | head -40
