#!/usr/bin/env bash
# FPNet and the public second engine on split Z, measured by the rankers of Phase 1 (src/casmi26/zero/fpn.py, engine2.py).
#   gpu  FPNet (src/casmi26/fpnet2.py, the `dec` recipe) trained as our encoder's fold copy: on the molecules of role
#        `train` only, its checkpoint chosen on the panel's gold and silver; ZFPN_SEEDS (default "0 1") trainings at
#        once, one per L4, their mean is the member. Then every candidate of the table of Phase 1 (zero/rank[-RUN]) gets
#        its score f . z, and FPNet alone is set against our encoder's fingerprint score on the same sets (ZFPN).
#   e2   on the node of the bench: the table with the group fpn; the second engine's 31 columns on the rows of the set
#        K and its trees on the panel's folds, whose log-odds are the column e2 of the ranker of K (ZE2); the rankers
#        and the gate on that table (ZRANK, with `ranker without fpn`, `without e2` and `without FPNet`, both out);
#        and the lists side by side with the ones of Phase 1 (ZFPNCMP).
#   needs  the split (zero/folds), Phase 1 of the run (zero/rank[-RUN]/table.parquet, zero/bench[-RUN]); the
#          neighbours by spectrum (zero/specnb: cluster/zero_specnb.sh runs inside the e2 job when they are missing)
#   gives  zero/fpn[TAG]/models/*.pt (the fold copies), zero/fpn[TAG]/run[-RUN]/ (fpn_rows.parquet, fpn_fps.npy,
#          fpn.json) and zero/fpn[TAG]/run[-RUN]/rank/ (table.parquet, e2.json, e2_K.txt, rank.json, the rankers). The
#          folder Phase 1 and the packs read is never touched; nothing of it reaches Kaggle.
# From the login node (every option after --submit goes to the first job's submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_fpn.sh --submit [--after JOBID]
# queues the GPU job and the e2 job after it. ZFPN_STAGE=gpu or e2 queues one of them (e2 alone: the models and scores
# are there). ZFPN_MINUTES=300 per training, ZFPN_VARIANT=dec, ZFPN_TAG keeps another training apart, ZFPN_E2=0 measures
# FPNet alone, ZRANK_ARGS goes to casmi26.zero.rank.
# ZFPN_CHECKS=1: the second engine's checks too, each a line of the rankers: `ranker, e2 as e2alt_noana` (its trees without
# the analogs), `e2 as e2alt_nofpn` (without FPNet) and `ranker, e2 nested` (the column honest two levels down):
#   ZENC_RUN=e6s3x ZFPN_STAGE=e2 ZFPN_CHECKS=1 bash cluster/zero_fpn.sh --submit A model already written is kept: the job scores it again.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/fpn${ZFPN_TAG:-}"; M="$O/models"; X="$O/run${run:+-$run}"; T="$X/rank"
read -r -a seeds <<<"${ZFPN_SEEDS:-0 1}"
minutes="${ZFPN_MINUTES:-300}"; variant="${ZFPN_VARIANT:-dec}"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZENC_RUN ZFPN_TAG ZFPN_SEEDS ZFPN_MINUTES ZFPN_VARIANT ZFPN_BATCH ZFPN_E2 ZFPN_CHECKS ZRANK_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  [ -s "$R/table.parquet" ] || { echo "ZFPN FAILED: no table of Phase 1 in $R (${run:+ZENC_RUN=$run }bash cluster/zero_rank.sh --submit)"; exit 2; }
  [ -s "$F/molecules.parquet" ] || { echo "ZFPN FAILED: no split in $F"; exit 2; }
  [ "${#seeds[@]}" -ge 1 ] && [ "${#seeds[@]}" -le 2 ] || { echo "ZFPN FAILED: ZFPN_SEEDS names one or two seeds (one training per L4)"; exit 2; }
  stage="${ZFPN_STAGE:-both}"; id=""
  case "$stage" in both|gpu|e2) ;; *) echo "ZFPN FAILED: ZFPN_STAGE is both, gpu or e2"; exit 2 ;; esac
  if [ "$stage" != e2 ]; then
    hours=$(( (minutes + 59) / 60 + 4 )); [ "$hours" -gt 16 ] && hours=16
    out="$(bash "$here/submit.sh" --name zfpn --gpus 2 --cpus 32 --mem 160 --hours "$hours" --no-stage "$@" -- \
      env ${keep[@]+"${keep[@]}"} bash cluster/zero_fpn.sh gpu)" || { echo "$out"; exit 1; }
    echo "$out"
    id="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"
    [ "$stage" = gpu ] && exit 0
    [ -n "$id" ] || { echo "the GPU job's id could not be read: queue the rest yourself, ZFPN_STAGE=e2 bash cluster/zero_fpn.sh --submit --after JOBID"; exit 1; }
    set --                                                # the caller's options went to the GPU job
  fi
  opts=()
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  node=""; [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"; node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the e2 job is queued there"; }
  exec bash "$here/submit.sh" --name zfpne2 --cpus 28 --mem 64 --hours "${ZFPN_E2_HOURS:-8}" --no-stage ${opts[@]+"${opts[@]}"} \
    ${id:+--after "$id"} "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_fpn.sh e2
fi

cd "$CASMI_REPO"
if [ "${1:-}" = gpu ]; then
  echo "[$(date -Is)] zero_fpn gpu on $(hostname): seeds ${seeds[*]}, $minutes min, $variant; models $M; scores $X"
  set -e
  bash cluster/kaggle_nb.sh                       # no runs: builds the notebook's environment only
  set +e
  kenv="$CASMI_NODE/kenv"
  "$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
    "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
  ds="$CASMI_MASTER/datasets/ahmedberatozer"; pool="$ds/casmi26-v2-pool"; train="$CASMI_MASTER/competition/train.parquet"
  N="$CASMI_NODE/zfpn${ZFPN_TAG:-}"; code="$N/code"; data="$N/data"; shared="$CASMI_NODE/fpn2/shared"; SPL="$O/splits"
  mkdir -p "$M" "$O/logs" "$X" "$data"
  py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m "$@"; }
  py casmi26.zero.fpn splits --folds "$F" --out "$SPL" || { echo "ZFPN FAILED: the split in FPNet's form"; exit 1; }
  # Ahmed's public datasets (code, pool, PubChem tier): downloaded here when this checkout of the data lacks one
  need() {
    local d="$ds/$1"
    if [ "${2:-}" != again ]; then
      [ -f "$d/.complete" ] || [ -n "$(find "$d" -mindepth 1 -maxdepth 1 ! -name '.*' 2>/dev/null | head -1)" ] && return 0
    fi
    echo "[$(date -Is)] ahmedberatozer/$1 is not in $d: downloading it"
    rm -rf "$d"; mkdir -p "$d"
    (cd "$CASMI_REPO" && uv run --group dev kaggle datasets download "ahmedberatozer/$1" -p "$d" --unzip) && touch "$d/.complete"
  }
  for x in casmi26-v3-models casmi26-v2-pool casmi26-pubchem-tier; do
    need "$x" || { echo "ZFPN FAILED: the dataset ahmedberatozer/$x could not be downloaded to $ds/$x"; exit 1; }
  done
  fp="$(find "$ds/casmi26-v3-models" -path '*/casmi/fpnet.py' 2>/dev/null | head -1)"
  [ -n "$fp" ] || fp="$(find "$ds" -maxdepth 6 -path '*/casmi/fpnet.py' ! -path "*/fpnet_base.py" 2>/dev/null | head -1)"
  if [ -z "$fp" ]; then                                  # the folder is there without the code: the dataset once more
    need casmi26-v3-models again || { echo "ZFPN FAILED: ahmedberatozer/casmi26-v3-models could not be downloaded"; exit 1; }
    fp="$(find "$ds/casmi26-v3-models" -path '*/casmi/fpnet.py' 2>/dev/null | head -1)"
  fi
  [ -n "$fp" ] || { echo "ZFPN FAILED: no casmi/fpnet.py (Ahmed's code) under $ds"; exit 1; }
  v3code="$(dirname "$(dirname "$fp")")"; echo "Ahmed's code: $v3code"
  [ -s "$pool/fp_bits.npy" ] || { p2="$(find "$ds" -maxdepth 4 -name train_structs.parquet 2>/dev/null | head -1)"; [ -n "$p2" ] && pool="$(dirname "$p2")"; }
  [ -s "$pool/fp_bits.npy" ] || { echo "ZFPN FAILED: no pool (fp_bits.npy, train_structs.parquet) under $ds"; exit 1; }
  pc="$ds/casmi26-pubchem-tier"; [ -s "$pc/pc_mass.npy" ] || { p2="$(find "$ds" -maxdepth 4 -name pc_mass.npy 2>/dev/null | head -1)"; [ -n "$p2" ] && pc="$(dirname "$p2")"; }
  echo "pool: $pool | PubChem tier: $pc"
  ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$(find "$ds/casmi26-v3-models" -name 'fpnet_0.pt' 2>/dev/null | head -1)"
  [ -f "$ref" ] || { echo "ZFPN FAILED: no FPNet checkpoint to copy the architecture from (fpnet_full1.pt or fpnet_0.pt)"; exit 1; }
  echo "architecture from $ref"
  py casmi26.fpnet2 code --v3code "$v3code" --dest "$code" >/dev/null || { echo "ZFPN FAILED: Ahmed's code"; exit 1; }
  # the PubChem decoys of the training structures do not depend on the split: an earlier preparation on this node lends them
  for f in bank_fp.npy bank_n.npy bank_row.npy; do
    [ -e "$data/$f" ] || [ ! -s "$CASMI_NODE/fpn2/data-v2/$f" ] || ln -s "$CASMI_NODE/fpn2/data-v2/$f" "$data/$f"
  done
  py casmi26.fpnet2 prepare --work "$data" --code "$code" --pool "$pool" --pc "$pc" --splits "$SPL" \
    --procs $(( ${CASMI_CPUS:-32} - 2 )) || { echo "ZFPN FAILED: FPNet's bench of the panel"; exit 1; }
  common=(--code "$code" --pool "$pool" --train "$train" --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet"
          --shared "$shared" --data "$data" --ref "$ref")
  py casmi26.fpnet2 cache --code "$code" --pool "$pool" --train "$train" --shared "$shared" || { echo "ZFPN FAILED: the spectra's cache"; exit 1; }
  i=0; pids=(); models=(); n="${#seeds[@]}"
  for s in "${seeds[@]}"; do
    nm="fold-$variant-${minutes}m-s$s"; models+=("$M/$nm.pt")
    if [ -s "$M/$nm.pt" ]; then echo "kept $M/$nm.pt (trained before)"; continue; fi
    echo "[$(date -Is)] $nm on GPU $i (log $O/logs/$nm.log)"
    CUDA_VISIBLE_DEVICES=$i CASMI_CPU_SLICE="$i/$n" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      py casmi26.fpnet2 train "${common[@]}" --variant "$variant" --splitk-fold -1 --val-fold 0 --seed "$s" --minutes "$minutes" \
      --workers $(( ${CASMI_CPUS:-32} / n - 3 )) --batch "${ZFPN_BATCH:-256}" --work "$N/w-$nm" --out "$M/$nm.pt" > "$O/logs/$nm.log" 2>&1 &
    pids+=($!); i=$((i + 1))
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
  have=()
  for m in "${models[@]}"; do
    nm="$(basename "$m" .pt)"
    grep -h "selected\|done\|Error" "$O/logs/$nm.log" 2>/dev/null | tail -n 2 | cut -c1-400
    [ -s "$m" ] && have+=("$m") || echo "ZFPN warning: no model $m (log $O/logs/$nm.log)"
  done
  [ "${#have[@]}" -gt 0 ] || { echo "ZFPN FAILED: no model was trained"; exit 1; }
  echo "== the candidates of $R by ${#have[@]} model(s)"
  CUDA_VISIBLE_DEVICES=0 py casmi26.zero.fpn score --table "$R/table.parquet" --folds "$F" --code "$code" --pool "$pool" --train "$train" \
    --shared "$shared" --work "$N/w-score" --models "${have[@]}" --out "$X" --procs $(( ${CASMI_CPUS:-32} - 2 )) \
    || { echo "ZFPN FAILED: the scores of the candidates"; exit 1; }
  echo "ZFPN results: $X"
  echo "[$(date -Is)] zero_fpn gpu done"
  exit 0
fi

if [ "${1:-}" = e2 ]; then
  source "$here/zero_env.sh"
  P="${CASMI_CPUS:-16}"; S="$CASMI_RESULTS/zero/specnb"
  echo "[$(date -Is)] zero_fpn e2 on $(hostname): $P cores, table $R, FPNet $X, results $T"
  [ -s "$X/fpn_rows.parquet" ] || { echo "ZFPN FAILED: no scores of FPNet in $X: the GPU job did not finish (grep -h ZFPN $CASMI_RESULTS/logs/zfpn.*.log)"; exit 2; }
  zero_env || { echo "ZFPN FAILED: the environment could not be built on $(hostname)"; exit 1; }
  mkdir -p "$T"
  echo "== 1 the table with FPNet's group"
  "$ZPY" -m casmi26.zero.fpn add --from "$R" --rows "$X/fpn_rows.parquet" --out "$T" || { echo "ZFPN FAILED: the table with FPNet"; exit 1; }
  if [ "${ZFPN_E2:-1}" = 1 ]; then
    if [ ! -s "$S/specnb_rows.parquet" ]; then
      echo "== 2a the neighbours by spectrum (no $S/specnb_rows.parquet): cluster/zero_specnb.sh inside this job"
      bash cluster/zero_specnb.sh || { echo "ZFPN FAILED: the neighbours by spectrum"; exit 1; }
    fi
    echo "== 2 the second engine: 31 columns on the set K, its trees on the panel's folds"
    "$ZPY" -m casmi26.zero.engine2 --table "$T" --rows "$X/fpn_rows.parquet" --fps "$X" --specnb "$S" --folds "$F" --out "$T" --procs "$P" \
      $([ "${ZFPN_CHECKS:-0}" = 1 ] && echo --checks) || { echo "ZFPN FAILED: the second engine"; exit 1; }
  else
    echo "ZFPN_E2=0: FPNet alone"
  fi
  echo "== 3 the rankers and the gate"
  rm -f "$T/rank.json" "$T/rank_D.txt" "$T/lists_rank4.parquet"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.rank --table "$T" --folds "$F" --lanes "$B" --out "$T" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZFPN FAILED: the rankers"; exit 1; }
  echo "== 4 against Phase 1"
  "$ZPY" - "$R/rank.json" "$T/rank.json" <<'PY'
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
def board(r, name):
    v = (r.get("variants") or {}).get(name)
    return v and v.get("board")
main = "ranker K and P" if "ranker K and P" in new["variants"] else "ranker K, encoder P"
for name in (main, "ranker without fpn", "ranker without e2", "ranker without FPNet"):
    b = board(new, name)
    if b:
        print(f"ZFPNCMP {name:24s} on the board if the shares are right: " + ", ".join(f"{k} {v:.4f}" for k, v in b.items())
              + (" | the list minus this one: " + ", ".join(f"{k} {board(new, main)[k] - v:+.4f}" for k, v in b.items()) if name != main else ""))
b = board(old, main)
if b:
    print(f"ZFPNCMP Phase 1 of the run ({sys.argv[1]}, its own settings): " + ", ".join(f"{k} {v:.4f}" for k, v in b.items())
          + " (the line that judges FPNet is `without FPNet` above: the same rankers and settings without it)")
PY
  echo "ZFPN results: $T (nothing here reaches Kaggle)"
  echo "[$(date -Is)] zero_fpn e2 done"
  exit 0
fi
echo "usage: bash cluster/zero_fpn.sh --submit (from the login node), or ... gpu | e2 (inside a job)"; exit 2
