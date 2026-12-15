#!/usr/bin/env bash
# The generators of lane 5 on a rented GPU (one machine, one GPU, a terminal): the bundle of
# cluster/zero_gen_export.sh, unpacked, trains here with the same code as on the cluster.
#   tar -xf casmi-gen.tar            # src/ data/ folds/ pred/ runs/ and this file
#   bash gen_cloud.sh setup          # what is missing is installed (rdkit, pandas, pyarrow); the GPU and the files are checked
#   bash gen_cloud.sh train KIND NAME MINUTES [options of casmi26.zero.gen train: --dim 768 --layers 12 --batch 512 ...]
#   bash gen_cloud.sh status         # where every run is
#   bash gen_cloud.sh pack NAME ...  # results-NAME.tar of each run, to carry back
# KIND: g (one symbol at a time) or f (flow matching). train starts the run in the background (the terminal and the
# browser may be closed) and writes runs/NAME/train.log. The first time, a rehearsal of a minute with a tiny model
# comes before, so that a broken setup costs nothing. The weights are saved every half hour: when the machine stops
# or is restarted, THE SAME train COMMAND AGAIN goes on from them, and the minutes done count. MINUTES is the whole
# training, not what is left. A run that is done is left alone. With weights carried from the cluster in runs/NAME
# (zero_gen_export.sh NAME), the first train of NAME goes on from them.
# GEN_DEVICE=cpu: no GPU (rehearsals). GEN_PY: the python to use (default: python3).
set -uo pipefail
cd "$(dirname "$0")" || exit 1
PY="${GEN_PY:-python3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
dev="${GEN_DEVICE:-cuda}"
cores="$(nproc 2>/dev/null || echo 4)"
WK=$(( cores - 2 )); [ "$WK" -gt 16 ] && WK=16; [ "$WK" -lt 2 ] && WK=2
KP=$(( cores )); [ "$KP" -gt 12 ] && KP=12
pred=(--pred pred/panel_pred_fold.npz --folds folds)

files() {
  local f bad=0
  for f in src/casmi26/zero/gen.py data/mols.parquet data/vocab.json data/data.json folds/molecules.parquet folds/panel.csv pred/panel_pred_fold.npz; do
    [ -s "$f" ] || { echo "GEN FAILED: no $f here ($PWD): unpack casmi-gen.tar in this folder"; bad=1; }
  done
  return "$bad"
}

case "${1:-}" in
setup)
  files || exit 2
  "$PY" -c "import torch" 2>/dev/null || { echo "GEN FAILED: this python ($PY) has no torch: take a machine image with PyTorch, or  pip install torch"; exit 1; }
  for m in rdkit:rdkit==2026.3.3 pandas:pandas pyarrow:pyarrow; do
    "$PY" -c "import ${m%%:*}" 2>/dev/null && continue
    echo "installing ${m#*:}"
    "$PY" -m pip install -q "${m#*:}" || "$PY" -m pip install -q "${m%%:*}" || { echo "GEN FAILED: ${m%%:*} could not be installed"; exit 1; }
  done
  "$PY" - "$dev" <<'EOF' || exit 1
import json, sys
import numpy, pandas, rdkit, torch
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}, pandas {pandas.__version__}, rdkit {rdkit.__version__}")
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available():
        sys.exit("GEN FAILED: torch sees no GPU: switch the machine to one with a GPU, then setup again")
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.0f} GB")
from casmi26.zero import gen
print("\n".join(gen.data_report(json.load(open("data/data.json")))))
EOF
  echo "disk: $(df -h . | tail -1 | awk '{print $4}') free here; $cores cores"
  echo "GEN setup done. Next:  bash gen_cloud.sh train g NAME MINUTES"
  ;;
train)
  kind="${2:-}"; name="${3:-}"; minutes="${4:-}"
  [[ "$kind" =~ ^[gf]$ ]] && [[ "$name" =~ ^[a-z0-9]+$ ]] && [[ "$minutes" =~ ^[0-9]+$ ]] \
    || { echo "usage: bash gen_cloud.sh train g|f NAME MINUTES [options]   (NAME: lowercase letters and digits; MINUTES: the whole training)"; exit 2; }
  shift 4
  files || exit 2
  out="runs/$name"; mkdir -p "$out"
  if [ -s "$out/pid" ] && kill -0 "$(cat "$out/pid")" 2>/dev/null; then
    echo "GEN $name is training already (process $(cat "$out/pid")):  bash gen_cloud.sh status"; exit 0
  fi
  if [ -s "$out/gen.pt" ] && [ -s "$out/gen.json" ] && [ -s "$out/margin.json" ]; then
    echo "GEN $name: trained and tested already, left alone:"; grep -h '^ZGEN' "$out/train.log" | tail -12; exit 0
  fi
  if [ -s "$out/gen.pt" ] && [ -s "$out/gen.json" ]; then
    echo "GEN $name: the model is there, its margin test is not: the test alone, in the background"
    nohup "$PY" -m casmi26.zero.gen margin --ckpt "$out/gen.pt" "${pred[@]}" --out "$out" --device "$dev" --procs "$KP" >> "$out/train.log" 2>&1 &
    echo $! > "$out/pid"; exit 0
  fi
  if [ ! -s "$out/gen.pt" ]; then
    echo "GEN $name: rehearsal (a tiny model, first step to last file)"
    rm -rf "$out/rehearsal"
    "$PY" -m casmi26.zero.gen train --data data --out "$out/rehearsal" --kind "$kind" --name "$name" --steps 40 --dim 64 --layers 2 --heads 4 \
      --ff 128 --batch 32 --workers 2 --device "$dev" "${pred[@]}" --test-n 3 --test-true 3 --test-gold 3 --width 8 --samples 8 --flow-steps 8 \
      --procs 2 > "$out/rehearsal.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ] || [ ! -s "$out/rehearsal/gen.pt" ]; then
      echo "GEN FAILED $name: its rehearsal (exit $rc), the run does not start. The end of $out/rehearsal.log:"; tail -15 "$out/rehearsal.log"; exit 1
    fi
    rm -rf "$out/rehearsal"
    echo "GEN $name: rehearsal passed"
    : > "$out/train.log"
  else
    echo "GEN $name: it goes on from the weights saved $(date -r "$out/gen.pt" '+%m-%d %H:%M')"
    echo "---- [$(date -Is)] the training goes on" >> "$out/train.log"
  fi
  echo "$kind $minutes $*" > "$out/launch.txt"
  nohup "$PY" -m casmi26.zero.gen train --data data --out "$out" --kind "$kind" --name "$name" --minutes "$minutes" --workers "$WK" \
    --device "$dev" "${pred[@]}" --procs "$KP" --resume "$@" >> "$out/train.log" 2>&1 &
  echo $! > "$out/pid"
  echo "GEN $name: training in the background (process $!), $minutes minutes in all, then the margin test. Follow it:  tail -f $out/train.log"
  ;;
status)
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  shopt -s nullglob
  for out in runs/*/; do
    name="$(basename "$out")"; state="stopped"
    [ -s "$out/pid" ] && kill -0 "$(cat "$out/pid")" 2>/dev/null && state="running"
    [ -s "$out/gen.json" ] && [ "$state" = stopped ] && state="trained"
    [ -s "$out/margin.json" ] && [ "$state" != running ] && state="trained and tested"
    echo "== $name: $state$( [ -s "$out/launch.txt" ] && echo " (launched as: $(cat "$out/launch.txt"))" )"
    [ -s "$out/train.log" ] && { grep -h "held structures\|goes on\|at this pace" "$out/train.log" | tail -4; grep -h "step .* loss" "$out/train.log" | tail -1; grep -h '^ZGEN' "$out/train.log" | grep -v "noise" | tail -10; }
    [ "$state" = stopped ] && [ -s "$out/gen.pt" ] && echo "   stopped before its end: the same train command again goes on from the weights saved $(date -r "$out/gen.pt" '+%m-%d %H:%M')"
  done
  ;;
pack)
  shift
  [ "$#" -gt 0 ] || { echo "usage: bash gen_cloud.sh pack NAME ..."; exit 2; }
  for name in "$@"; do
    out="runs/$name"
    [ -s "$out/gen.pt" ] || { echo "GEN FAILED: no gen.pt in $out"; exit 2; }
    keep=(); for f in gen.pt gen.json margin.json panel_gen.parquet train.log launch.txt; do [ -s "$out/$f" ] && keep+=("$f"); done
    tar -cf "results-$name.tar" -C "$out" "${keep[@]}" && echo "GEN results-$name.tar ($(du -h "results-$name.tar" | cut -f1)): ${keep[*]}"
  done
  ;;
*)
  sed -n '2,17p' "$0"; exit 2 ;;
esac
