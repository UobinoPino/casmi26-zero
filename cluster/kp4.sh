#!/usr/bin/env bash
# KP job 4: the pipeline's third version, in two stages (results in $CASMI_RESULTS/kp-v3; earlier versions stay).
#   stage A    generators: fingerprint model, tta, tta2, ttb2 (new: the best two-tower so far), library analogs
#   features   library, fragments, retrained scorer, popularity (counts only), NP-likeness, and (new) the formula check:
#              how much of the spectrum the candidate's formula explains
#   stage 1    XGBoost over all candidates, 16 settings; the membership flags (pop_np, pop_src_mask) are left out: every
#              query molecule was chosen from COCONUT, so "is a natural product" marked the answer (the PubChem-only world
#              reached MRR = listed share); one extra run without the remaining popularity features measures them
#   2nd-stage  on the first 15 candidates per molecule (honest stage-1 scores):
#   features   ICEBERG (GPU 0) and GLACIER (GPU 1), the notebook's shipped packages; kept for gold and silver only
#              (their MassSpecGym training holds public-library molecules like bronze); the molecular network among the
#              query molecules (N-1c's score, per world)
#   stage 2    XGBoost on those 15, 16 settings, every family removed in turn, sealed fold
#   bash cluster/submit.sh --name kp4 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/kp4.sh
# A finished step is not redone: the same command continues after a time-out. KP_LIMIT=N: a trial on N molecules.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
K1="$R0/kp"; K2="$R0/kp-v2"
export KP_TAG="${KP_TAG:--v3}"
source "$here/kp_common.sh"
echo "[$(date -Is)] KP job 4 on $(hostname); results in $K"
[ -f "$W/queries.parquet" ] || cp "$K1/queries.parquet" "$K1/queries.parquet.rows.npy" "$W/" || exit 2
q="$W/queries.parquet"; asg="$SPL/splitk_assignment.parquet"
roots=(/scratch_local/"$USER"/casmi-data-dg16/datasets /scratch_local/"$USER"/casmi-data-b0487/datasets /work/"$USER"/casmi-data/datasets "$CASMI_MASTER"/datasets)
pop="$(find "${roots[@]}" -name pc_lsid.npy 2>/dev/null | head -1)"; pop="${pop:+$(dirname "$pop")}"
ice="$(find "${roots[@]}" -path '*casmi26-iceberg*' -name ice_runner.py 2>/dev/null | head -1)"; ice="${ice:+$(dirname "$ice")}"
gl="$(find "${roots[@]}" -path '*casmi26-glacier*' -name gl_runner.py 2>/dev/null | head -1)"; gl="${gl:+$(dirname "$gl")}"
echo "popularity: ${pop:-NOT FOUND} | ICEBERG: ${ice:-NOT FOUND} | GLACIER: ${gl:-NOT FOUND}"
lim=(); [ -n "${KP_LIMIT:-}" ] && lim=(--limit "$KP_LIMIT")
export CUDA_VISIBLE_DEVICES=0
fpy() { "$kenv/bin/python" "$here/kp_fwd.py" "$@"; }

# ---- stage A and the first-stage features
tts=""; for m in ${KP_TT:-tta tta2 ttb2}; do f="$R0/tt/$m/best.pt"; [ -f "$f" ] && tts="$tts,$m=$f"; done
echo "[$(date -Is)] generators: fingerprint, library analogs, two-tower ${tts#,}"
[ -f "$K/hits.parquet" ] || { [ -f "$K2/hits.parquet" ] && [ -z "${KP_LIMIT:-}" ] && cp "$K2/hits.parquet" "$K/"; } || true
[ -f "$K/hits.parquet" ] || py library --train "$train" --queries "$q" --hits-out "$K/hits.parquet" --assignment "$asg" \
  --query-rows "$q.rows.npy" --procs "$((P / 2))" || exit 1
[ -f "$K/cands.parquet" ] || py stagea --queries "$q" --out "$K/cands.parquet" --code "$code" --pool "$ds/casmi26-v2-pool" \
  --pc "$ds/casmi26-pubchem-tier" --fp-npz "$F.npz" --fp-csv "$F.csv" --tt "${tts#,}" --hits "$K/hits.parquet" \
  ${pop:+--pop "$pop"} --topn "${KP_TOPN:-300}" --procs "$((P - 6))" "${lim[@]}" || exit 1
[ -f "$K/lib.parquet" ] || py library --train "$train" --queries "$q" --cands "$K/cands.parquet" --out "$K/lib.parquet" \
  --assignment "$asg" --query-rows "$q.rows.npy" --procs "$((P / 2))" || exit 1
[ -f "$K/frag.parquet" ] || { py frag --queries "$q" --cands "$K/cands.parquet" --code "$code" --out "$K/frag.parquet.tmp" \
  --procs "$((P - 6))" && mv "$K/frag.parquet.tmp" "$K/frag.parquet"; } || echo "FRAGMENT FEATURES FAILED"
[ -f "$K/fx.parquet" ] || { py formula --queries "$q" --cands "$K/cands.parquet" --out "$K/fx.parquet.tmp" --procs "$((P - 6))" \
  && mv "$K/fx.parquet.tmp" "$K/fx.parquet"; } || echo "FORMULA FEATURES FAILED"
sc="$K1/scorer-k3"
if [ -f "$sc/final_model.pt" ] && [ ! -f "$K/scorer_k3.parquet" ]; then
  py scorer --bundle "$sc" --ckpt "$sc/final_model.pt" --queries "$q" --cands "$K/cands.parquet" --out "$K/scorer_k3.parquet.tmp" \
    --procs "$((P - 6))" && mv "$K/scorer_k3.parquet.tmp" "$K/scorer_k3.parquet" || echo "SCORER FEATURES FAILED"
fi
f1=(); for f in lib frag fx scorer_k3; do [ -f "$K/$f.parquet" ] && f1+=(--feat "$K/$f.parquet"); done

# ---- stage 1
if [ ! -f "$K/rank1/kp_scores.parquet" ]; then
  echo "[$(date -Is)] stage 1: ${f1[*]}"
  rank --cands "$K/cands.parquet" "${f1[@]}" --splits "$SPL" --out "$K/rank1" --trials "${KP_TRIALS1:-16}" --threads "$((P - 6))" \
    --ablate --ablate-families popularity 2>&1 | tee "$K/rank1.log"
fi
[ -f "$K/rank1/kp_scores.parquet" ] || { echo "STAGE 1 FAILED: no kp_scores.parquet" >&2; exit 1; }
S1="$K/rank1/kp_scores.parquet"

# ---- second-stage features: ICEBERG (GPU 0), GLACIER (GPU 1), the network (CPU), at the same time
pids=()
if [ -n "$ice" ] && [ ! -f "$K/fwd_ice.parquet" ]; then
  ( CUDA_VISIBLE_DEVICES=0 fpy fwd --which ice --scores "$S1" --cands "$K/cands.parquet" --queries "$q" --train "$train" \
      --ice-pkg "$ice" --work "$W/fw" --site "$W/ice_site" --out "$K/fwd_ice.parquet" --topk "${KP_TOPK:-15}" --budget 5 ) > "$K/fwd_ice.log" 2>&1 &
  pids+=($!)
fi
if [ -n "$ice" ] && [ -n "$gl" ] && [ ! -f "$K/fwd_gl.parquet" ]; then
  ( sleep 120; CUDA_VISIBLE_DEVICES=1 fpy fwd --which gl --scores "$S1" --cands "$K/cands.parquet" --queries "$q" --train "$train" \
      --ice-pkg "$ice" --gl-pkg "$gl" --work "$W/fw" --site "$W/ice_site" --out "$K/fwd_gl.parquet" --topk "${KP_TOPK:-15}" --budget 5 ) > "$K/fwd_gl.log" 2>&1 &
  pids+=($!)
fi
[ -f "$K/net.parquet" ] || fpy net --scores "$S1" --cands "$K/cands.parquet" --queries "$q" --out "$K/net.parquet" 2>&1 | tail -n 3
for p in "${pids[@]}"; do wait "$p"; done
for f in fwd_ice fwd_gl; do echo "== $f"; grep -E "FWD|molecules with|status|n_scored|FAILED|Error|Traceback" "$K/$f.log" 2>/dev/null | tail -n 6 | cut -c1-400; done
f2=("${f1[@]}"); for f in fwd_ice fwd_gl net; do [ -f "$K/$f.parquet" ] && f2+=(--feat "$K/$f.parquet"); done

# ---- stage 2
echo "[$(date -Is)] stage 2: ${f2[*]}"
rank --cands "$K/cands.parquet" "${f2[@]}" --stage1 "$S1" --topk "${KP_TOPK:-15}" --splits "$SPL" --out "$K/rank2" \
  --trials "${KP_TRIALS2:-16}" --threads "$((P - 6))" --ablate 2>&1 | tee "$K/rank2.log"
ls -la "$K" "$K/rank2" 2>/dev/null | head -40
