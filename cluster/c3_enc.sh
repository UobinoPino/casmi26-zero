#!/usr/bin/env bash
# Class 3, our own fingerprint encoder for FRIGID: the official MIST (coleygroup/MIST @48e339b, MIT) trained on the
# competition's training spectra with its own tools, unchanged. The oracle said the decoder finds 55 % of class 3 from
# the true fingerprint and 30 % at Tanimoto 0.61: the encoder is what is missing.
#
# CPU steps (no GPU; any node; hours, most of it the feature builder, one process per shard):
#   env    MIST's source (GitHub archive at the pinned commit) + an environment with torch, h5py, rdkit, pyyaml
#   data   cluster/c3_mistdata.py: train.parquet -> $S shards in MIST's dataset layout. Held out by structure:
#          test = K3 bronze + c3r (the oracle's class-3 molecules), val = K3 gold + silver
#   cache  mist.data.build_all_cache per shard, in parallel -> the compact features (on /work: small, read by the GPU job)
# GPU steps (one L4 each, at the same time; needs the node of c3_oracle.sh for the last one):
#   train  GPU 0  ft       the public checkpoint (mist_canopus_aug.ckpt) fine-tuned on our spectra
#          GPU 1  scratch  the same architecture from random weights, our spectra only (no question about any
#                          external weight)
#          Both are stopped at C3E_HOURS if still running (a rerun resumes from last.pt); best.pt (by validation Tanimoto on K3 gold + silver) is what is used after.
#   eval   each best.pt through the oracle harness on the first C3E_EVAL class-3 molecules: its fingerprint's Tanimoto
#          to the truth, then FRIGID. Same molecules and same table as oracle2.log's "mist" row: directly comparable.
#
#   CPU now:   bash cluster/submit.sh --name c3e-prep --cpus 28 --mem 96 --hours 10 --no-stage -- env C3E_STEPS="env data cache" bash cluster/c3_enc.sh
#   GPU after: bash cluster/submit.sh --name c3e --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 14 --no-stage -- env C3E_STEPS="env train eval" C3E_HOURS=11 bash cluster/c3_enc.sh
#   C3E_SHARDS=24 | C3E_LIMIT=structures (a quick check) | C3E_HOURS=11 training budget | C3E_EVAL=60 | C3E_EVAL_HOURS=2
#   C3E_BATCH=256 per step and GPU | C3E_LR_FT=1e-4 | C3E_LR=3.75e-4 | C3E_STEPS_MAX=120000 (scratch; ft runs half)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, train, P, CASMI_REPO
TAG="${C3E_TAG:-}"                           # C3E_TAG=-all with C3E_HELDOUT=0: the Kaggle version, nothing held out but a random 1 %
C="$R0/c3"; E="$C/enc$TAG"; X="/scratch_local/$USER/c3"; XE="$X/enc$TAG"; O="$C/oracle"
mkdir -p "$E" "$XE" "$C/enc" "$X/enc"
STEPS="${C3E_STEPS:-env data cache}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
S="${C3E_SHARDS:-24}"
COMMIT=48e339b
src="$C/enc/mist-src"                       # on /work: the CPU node and the GPU node read the same source (every C3E_TAG too)
menv="$X/enc/menv"                          # per node
mpy() { PYTHONPATH="$src/src" "$menv/bin/python" "$@"; }
echo "[$(date -Is)] c3_enc on $(hostname): steps '$STEPS'; results $E; scratch $XE"

if has env; then
  if [ ! -f "$src/src/mist/train_scaled.py" ]; then
    rm -rf "$src" "$E/mist-dl"; mkdir -p "$E/mist-dl" "$C/enc" "$X/enc"
    curl -sSL --retry 5 -o "$E/mist-dl/mist.tar.gz" "https://github.com/coleygroup/MIST/archive/$COMMIT.tar.gz" \
      && tar -xzf "$E/mist-dl/mist.tar.gz" -C "$E/mist-dl" && mv "$E/mist-dl"/MIST-* "$src" && rm -rf "$E/mist-dl"
    [ -f "$src/src/mist/train_scaled.py" ] || {
      echo "MIST's source did not download: unpack outputs/frigid-public/downloads/mist-source.zip from the laptop so that" >&2
      echo "$src/src/mist/train_scaled.py exists, and run again" >&2; exit 1; }
  fi
  if ! "$menv/bin/python" -c "import torch, h5py, yaml, rdkit, pandas, pyarrow" 2>/dev/null; then
    rm -rf "$menv"; uv venv -q --seed --python 3.12 "$menv" && \
      uv pip install -q --python "$menv/bin/python" "torch==2.10.0" numpy pandas pyarrow h5py pyyaml rdkit || { echo "environment failed" >&2; exit 1; }
  fi
  mpy -c "import torch, mist.train_scaled, mist.data.build_all_cache; print('MIST environment: torch', torch.__version__, '| cuda', torch.cuda.is_available())" || exit 1
fi

if has data; then
  if ! grep -q '"version": 2' "$XE/data/mistdata.json" 2>/dev/null; then      # version 2: no peak at the bare adduct ion
    rm -rf "$XE/data" "$E/compact" "$E/cache-logs"
    held=(--queries "$R0/kp/queries.parquet" --splits "$SPL" --keys "$CASMI_REPO/src/casmi26/c3r_keys.txt")
    [ "${C3E_HELDOUT:-1}" = 1 ] || held=()
    mpy "$here/c3_mistdata.py" --train "$train" "${held[@]}" --out "$XE/data" --shards "$S" ${C3E_LIMIT:+--limit "$C3E_LIMIT"} 2>&1 | tee "$E/mistdata.log"
    [ -f "$XE/data/mistdata.json" ] || { echo "the dataset was not written" >&2; exit 1; }
    cp "$XE/data/mistdata.json" "$E/"
  else
    echo "dataset already at $XE/data ($(tr -d '\n' < "$XE/data/mistdata.json" | cut -c1-200))"
  fi
fi

if has cache; then
  [ -f "$XE/data/mistdata.json" ] || { echo "no $XE/data on $(hostname): the data step runs on the same node as cache" >&2; exit 1; }
  mkdir -p "$E/compact" "$E/cache-logs"
  build() {   # shard index: val and test come from shard 00 only
    local i="$1" sp=(--splits train)
    [ "$i" = 00 ] && sp=()
    [ -f "$E/compact/shard_$i/train/manifest.json" ] && { [ "$i" != 00 ] || [ -f "$E/compact/shard_$i/test/manifest.json" ]; } && return 0
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 mpy -m mist.data.build_all_cache --dataset-name canopus_all --data-dir "$XE/data/shard_$i" \
      --output "$E/compact/shard_$i" "${sp[@]}" > "$E/cache-logs/shard_$i.log" 2>&1
  }
  n=0; fail=0; pids=()
  for d in "$XE"/data/shard_*; do
    i="${d##*_}"; build "$i" & pids+=($!); n=$((n + 1))
    if [ "$n" -ge "$((P > 2 ? P - 1 : 1))" ]; then wait "${pids[0]}" || fail=1; pids=("${pids[@]:1}"); n=$((n - 1)); fi
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  for f in "$E"/cache-logs/shard_*.log; do tail -n 1 "$f" | cut -c1-200 | sed "s|^|$(basename "$f"): |"; done | tail -n 40
  "$kenv/bin/python" - "$E/compact" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); tot = {}
for m in sorted(root.glob("shard_*/*/manifest.json")):
    j = json.loads(m.read_text()); tot[j["split"]] = tot.get(j["split"], 0) + j["rows"]
print("CACHE rows", tot, "| shards with train:", len(list(root.glob("shard_*/train/manifest.json"))))
PY
  [ "$fail" = 0 ] || { echo "a shard's builder failed: see $E/cache-logs (a rerun continues with the missing shards)" >&2; exit 1; }
fi

SHA=9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195
pub="${C3O_MIST:-$X/mist_canopus_aug.ckpt}"
if has train; then
  [ -f "$E/compact/shard_00/val/manifest.json" ] || { echo "no features at $E/compact: run the CPU steps first" >&2; exit 1; }
  ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"
  [ -s "$pub" ] && [ "$(sha256sum "$pub" | cut -d' ' -f1)" = "$SHA" ] || { echo "no public checkpoint at $pub (c3_oracle2.sh downloads it): ft is skipped" >&2; pub=""; }
  mpy "$here/c3_enc_cfg.py" --compact "$E/compact" --base "$src/configs/noaug/canopus.yaml" --out "$E/cfg" ${pub:+--public "$pub"} \
    --batch "${C3E_BATCH:-256}" --lr "${C3E_LR:-0.000375}" --lr-ft "${C3E_LR_FT:-0.0001}" --max-steps "${C3E_STEPS_MAX:-120000}" || exit 1
  hours="${C3E_HOURS:-11}"
  fit() {   # gpu, name, extra arguments. A rerun resumes from last.pt.
    local g="$1" n="$2"; shift 2
    local out="$E/runs/$n" start=("$@")
    [ -f "$out/last.pt" ] && start=(--resume "$out/last.pt")
    [ -f "$out/run_manifest.json" ] && [ ! -f "$out/last.pt" ] && rm -rf "$out"
    CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$src/src" timeout "$(python3 -c "print(int($hours * 3600))")" \
      "$menv/bin/python" -m mist.train_scaled --config "$E/cfg/$n.yaml" --output-dir "$out" --device cuda "${start[@]}" > "$E/train_$n.log" 2>&1
  }
  g1=1; [ "$ngpu" -ge 2 ] || g1=0
  runs=" ${C3E_RUNS:-ft scratch} "; g0="${C3E_GPU:-0}"       # C3E_RUNS=ft C3E_GPU=1: the fine-tuning alone, on the second card
  [[ "$runs" == *" ft "* ]] || pub=""
  [[ "$runs" == *" scratch "* ]] || ngpu=1
  [ -n "$pub" ] && { fit "$g0" ft --initialize-from "$(cat "$E/cfg/ft_init.txt")" --initialize-state ema_model & p0=$!; }
  if [ "$ngpu" -ge 2 ] || [ -z "$pub" ]; then fit "$g1" scratch & p1=$!; else echo "one GPU: only ft is trained"; fi
  [ -n "${p0:-}" ] && wait "$p0"; [ -n "${p1:-}" ] && wait "$p1"
  for n in ft scratch; do
    [ -f "$E/train_$n.log" ] || continue
    echo "== $n: validations (mean Tanimoto on K3 gold + silver)"
    grep -a '"event": "validation"' "$E/train_$n.log" | "$kenv/bin/python" -c "
import json, sys
for l in sys.stdin:
    try: j = json.loads(l)
    except Exception: continue
    sm = j.get('spectrum_metrics', {})
    print('  step', j.get('step'), '| mean Tanimoto', round(sm.get('mean_tanimoto', 0), 4), '| median', round(sm.get('median_tanimoto', 0), 4), '| best so far', round(j.get('best_mean_tanimoto', 0), 4), '| threshold', round(j.get('calibration', {}).get('threshold', 0), 3), '| h', round(j.get('elapsed_seconds', 0) / 3600, 2))" | tail -n 12
    grep -aE "Traceback|Error" "$E/train_$n.log" | tail -n 3
    ls -la "$E/runs/$n"/best.pt 2>/dev/null
  done 2>&1 | tee "$C/enc_train$TAG.log"
fi

if has eval; then
  A="$X/frigid_assets"; site="$X/frigid_site"; fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"; mols="$O/oracle_mols.tsv"
  [ -f "$A/DLM.ckpt" ] && [ -x "$fenv/bin/python" ] && [ -s "$O/oracle_spectra.parquet" ] || {
    echo "the FRIGID environment or $O/oracle_spectra.parquet is missing on $(hostname): eval runs where c3_oracle2.sh ran" >&2; exit 1; }
  nev="${C3E_EVAL:-60}"; head -n "$((nev + 1))" "$mols" > "$E/eval_mols.tsv"
  dl="$(python3 -c "import time; print(time.time() + ${C3E_EVAL_HOURS:-2} * 3600)")"
  thr() {   # the probability at which bits are on: the best validation's calibration (as many bits on as the truth has)
    "$kenv/bin/python" -c "
import json, sys
best = None
for l in open(sys.argv[1]):
    j = json.loads(l)
    if j.get('event') == 'validation' and j.get('is_best'): best = j
print(round(best['calibration']['threshold'], 4) if best else 0.187)" "$E/runs/$1/metrics.jsonl" 2>/dev/null || echo 0.187
  }
  g=0; pids=()
  for n in ft scratch; do
    [ -f "$E/runs/$n/best.pt" ] || { echo "no $E/runs/$n/best.pt"; continue; }
    echo "eval $n: threshold $(thr "$n")"
    CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
      "$fenv/bin/python" "$here/c3_oracle.py" --assets "$A" --mols "$E/eval_mols.tsv" --out "$E/eval_$n.jsonl" --deadline "$dl" \
      --max-attempts "${C3E_ATTEMPTS:-30}" --threshold "$(thr "$n")" --encoder "$E/runs/$n/best.pt" --spectra "$O/oracle_spectra.parquet" --features "$here" > "$E/eval_$n.log" 2>&1 &
    pids+=($!); g=$(( (g + 1) % $(nvidia-smi -L | wc -l) ))
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for n in ft scratch; do [ -f "$E/eval_$n.log" ] && { echo "== eval_$n.log"; grep -E '"event"|Traceback|Error' "$E/eval_$n.log" | tail -n 4; }; done
  fs=(); for f in "$O/mist.jsonl" "$O/att30.jsonl" "$E/eval_ft.jsonl" "$E/eval_scratch.jsonl"; do [ -s "$f" ] && fs+=("$f"); done
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" oracle-score --mols "$E/eval_mols.tsv" --preds "${fs[@]}" 2>&1 | tee "$C/enc_eval.log"
  echo "rows: mist = the public encoder, att30 = the true fingerprint (both on these same molecules where they were run),"
  echo "eval_ft / eval_scratch = ours. Leakage note: the c3r molecules and K3 bronze were never in the encoder's training."
fi
echo "[$(date -Is)] c3_enc done"
