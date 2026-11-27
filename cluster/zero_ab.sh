#!/usr/bin/env bash
# Two experiments on the encoder E at once, one per GPU. Each is a fold copy with its own arguments, read next to the
# base run (cluster/zero_enc.sh) on the panel none of them has trained on. No `all` copy is trained: an experiment
# needs only the offline number, so one night answers two questions instead of one.
#   ZAB_A="name|arguments"  ZAB_B="name|arguments"    arguments of `python -m casmi26.zero.encoder train`
#   bash cluster/submit.sh --name zab --host gpu01 --gpus 2 --cpus 30 --mem 128 --hours 8 --no-stage [--after JOBID] -- \
#     env ZAB_A="s1|--seed 1" ZAB_B="k128|--k-bank 128" bash cluster/zero_ab.sh
# A second seed of the base recipe (s1 above) is the noise between two runs: an experiment counts only when it moves
# the panel by more than that.
# Needs the data cache cluster/zero_enc.sh wrote on this node. It is not rebuilt here: every run must read what the
# base run read. ZAB_MINUTES: minutes per run (default: the base run's 300).
# Results: $CASMI_RESULTS/zero/enc-NAME (enc_fold.pt, enc_fold.json, panel_pred_fold.npz, panel_ranks_fold.csv), so
#   ZENC_RUN=NAME bash cluster/zero_bench.sh --submit      measures a run in the whole PubChem window too.
# The log ends with the lines to read (ZAB): the base run and the experiments side by side.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/zero_env.sh"
cd "$CASMI_REPO"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"
MIN="${ZAB_MINUTES:-${ZENC_MINUTES:-300}}"; P="${CASMI_CPUS:-16}"
names=(); args=()
for spec in "${ZAB_A:-}" "${ZAB_B:-}"; do
  [ -n "$spec" ] || continue
  name="${spec%%|*}"; arg=""; [ "$spec" != "$name" ] && arg="${spec#*|}"
  [[ "$name" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZAB FAILED: '$name' is not a run name (letters, digits, _), in '$spec'"; exit 2; }
  [ "$name" != base ] || { echo "ZAB FAILED: 'base' is the name of the run of zero_enc.sh"; exit 2; }
  names+=("$name"); args+=("$arg")
done
[ "${#names[@]}" -ge 1 ] || { echo 'ZAB FAILED: nothing to run: set ZAB_A="name|arguments" (and ZAB_B)'; exit 2; }
[ "${#names[@]}" -lt 2 ] || [ "${names[0]}" != "${names[1]}" ] || { echo "ZAB FAILED: the two runs have the same name"; exit 2; }
echo "[$(date -Is)] zero_ab on $(hostname): $P cores, $MIN minutes per run, cache $C"
for i in "${!names[@]}"; do echo "run ${names[$i]}: fold copy with ${args[$i]:-the base arguments}"; done
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZAB FAILED: no data cache in $C on $(hostname): it is written by cluster/zero_enc.sh (submit with --host gpu01, after it)"; exit 2; }

zero_env || { echo "ZAB FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
gpus="${ZENC_GPUS:-$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')}"
[ "${gpus:-0}" -ge 1 ] || [ "${ZENC_CPU:-0}" = 1 ] || { echo "ZAB FAILED: torch sees no GPU on $(hostname)"; exit 1; }

n="${#names[@]}"; side=1; [ "${gpus:-0}" -ge 2 ] && [ "$n" -ge 2 ] && side=2
WK=$(( (P - 4) / side )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
export OMP_NUM_THREADS=2
train() {   # gpu minutes out arguments...
  local gpu="$1" minutes="$2" out="$3"; shift 3
  CUDA_VISIBLE_DEVICES="$gpu" "$ZPY" -m casmi26.zero.encoder train --cache "$C" --out "$out" --copy fold --minutes "$minutes" \
    --workers "$WK" "$@"
}

echo "== 1 rehearsal"   # a wrong argument or a model too large for the GPU shows now, not at the end of the night
if [ "${ZAB_REHEARSAL:-1}" = 1 ]; then
  for i in "${!names[@]}"; do
    S="$W/rehearsal-ab"; R="$CASMI_RESULTS/zero/enc-${names[$i]}"; mkdir -p "$S" "$R"
    # shellcheck disable=SC2086
    train 0 "${ZAB_REHEARSAL_MINUTES:-1.2}" "$S" --eval-minutes 0.4 --select 300 ${args[$i]} > "$R/rehearsal.log" 2>&1
    rc=$?
    grep -E "^\[zenc.*(steps/s|parameters)" "$R/rehearsal.log" | tail -2
    [ "$rc" = 0 ] || { tail -40 "$R/rehearsal.log"; echo "ZAB FAILED: the rehearsal of ${names[$i]} (nothing was trained; whole output in $R/rehearsal.log)"; exit 1; }
  done
  echo "rehearsal: every run went from the first step to the last file"
fi

echo "== 2 training: $MIN minutes per run, $WK workers each (follow with: tail -2 $CASMI_RESULTS/zero/enc-${names[0]}/fold.log)"
( k=0; while sleep 60; do   # every half hour, where the runs are, in this log too
    k=$((k + 1)); [ $((k % 30)) = 0 ] || continue
    line="[$(date -Is)]"
    for name in "${names[@]}"; do line="$line $name: $(tail -1 "$CASMI_RESULTS/zero/enc-$name/fold.log" 2>/dev/null | cut -c1-120) |"; done
    echo "$line"
  done ) &
beat=$!
rcs=()
if [ "$side" = 2 ]; then
  pids=()
  for i in 0 1; do
    O="$W/out-${names[$i]}"; R="$CASMI_RESULTS/zero/enc-${names[$i]}"; mkdir -p "$O" "$R"
    # shellcheck disable=SC2086
    train "$i" "$MIN" "$O" ${args[$i]} > "$R/fold.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; rcs+=($?); done
else
  [ "$n" -lt 2 ] || echo "one device only: the runs go one after the other"
  for i in "${!names[@]}"; do
    O="$W/out-${names[$i]}"; R="$CASMI_RESULTS/zero/enc-${names[$i]}"; mkdir -p "$O" "$R"
    # shellcheck disable=SC2086
    train 0 "$MIN" "$O" ${args[$i]} > "$R/fold.log" 2>&1; rcs+=($?)
  done
fi
pkill -P "$beat" 2>/dev/null; kill "$beat" 2>/dev/null; wait "$beat" 2>/dev/null

echo "== 3 results"
bad=0
for i in "${!names[@]}"; do
  name="${names[$i]}"; O="$W/out-$name"; R="$CASMI_RESULTS/zero/enc-$name"
  [ "${rcs[$i]}" = 0 ] || { bad=1; tail -25 "$R/fold.log"; echo "ZAB FAILED: run $name (exit ${rcs[$i]}, log $R/fold.log)"; }
  for f in enc_fold.pt enc_fold.json panel_pred_fold.npz panel_ranks_fold.csv; do
    [ -s "$O/$f" ] || continue
    cp "$O/$f" "$R/$f.tmp" && mv "$R/$f.tmp" "$R/$f" || { rm -f "$R/$f.tmp"; echo "ZAB warning: $f of $name did not fit in $R: it stays in $O on $(hostname)"; }
  done
  echo "-- $name"
  "$ZPY" -m casmi26.zero.encoder table --out "$O"
done
"$ZPY" - "$CASMI_RESULTS/zero" base "${names[@]}" <<'PY'
import json
import sys
from pathlib import Path

root, names = Path(sys.argv[1]), sys.argv[2:]
roles = ("gold", "silver", "bronze", "every")
print("ZAB the panel, never trained on: answer first / MRR@25 / in the first 25, with the known structures and the PubChem sample "
      "as candidates (the score `both`)")
print(f"ZAB {'run':10} {'steps':>8} {'chosen':>8} {'margin':>7} | " + " | ".join(f"{r:^17}" for r in roles) + " | arguments")
base = None
for name in names:
    path = root / ("enc" if name == "base" else f"enc-{name}") / "enc_fold.json"
    if not path.exists():
        print(f"ZAB {name:10} no result in {path.parent}")
        continue
    res = json.loads(path.read_text())
    panel = res.get("panel") or {}
    cells = []
    for role in roles:
        d = (panel.get(role) or {}).get("both_all")
        cells.append(f"{d['top1']:.3f} {d['mrr25']:.3f} {d['hit25']:.3f}" if d else f"{'-':^17}")
    cfg, std = res.get("cfg") or {}, None
    try:
        from casmi26.zero.encoder import Config
        std = Config()
    except Exception:
        pass
    diff = [f"{k}={v}" for k, v in cfg.items() if std is not None and getattr(std, k, v) != v]
    if res.get("seed"):
        diff.append(f"seed={res['seed']}")
    print(f"ZAB {name:10} {res.get('steps', 0):>8,} {res.get('best_step', 0):>8,} {res.get('best_score', 0):>7.4f} | "
          + " | ".join(cells) + " | " + (", ".join(diff) or "base"))
    every = (panel.get("every") or {}).get("both_all")
    if name == "base":
        base = every
    elif base and every:
        print(f"ZAB {name:10} against the base run, every panel molecule: MRR@25 {every['mrr25'] - base['mrr25']:+.4f}, "
              f"first {every['top1'] - base['top1']:+.4f}, in the first 25 {every['hit25'] - base['hit25']:+.4f}")
print("ZAB the margin column is each run's own selection score: with another seed it is read on other molecules")
PY
ls -lh "$CASMI_RESULTS"/zero/enc-"${names[0]}" 2>/dev/null
[ "$bad" = 0 ] || exit 1
echo "[$(date -Is)] zero_ab done"
