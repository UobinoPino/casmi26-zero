#!/usr/bin/env bash
# Engine 1's fingerprint model (FPNet, the `dec` recipe of src/casmi26/fpnet2.py) trained on the
# splitK folds: up to two trainings at once, one per L4, each pinned to half of the job's cores.
# Each argument is FOLD:MINUTES[:SEED]; FOLD -1 is the model for the real test (all folds but the
# holdout). Model k never trains on fold k, the holdout, or the evaluation molecules of fold k+1
# (its validation, which picks the checkpoint); it writes its out-of-fold logits for fold k.
# When the five fold models of one budget exist, their average is scored on nothing but written
# for the holdout (sealed: read once, at the end).
#   bash cluster/submit.sh --name e1fp --gpus 2 --cpus 32 --mem 160 --hours 14 --no-stage -- bash cluster/engine1_fp.sh 0:360 0:720
# Results: $CASMI_RESULTS/engine1-fp/{models,logs}/, summary.txt (validation and out-of-fold MRR@25).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
bash cluster/kaggle_nb.sh                       # no runs: builds the notebook's environment only
kenv="$CASMI_NODE/kenv"
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "$CASMI_MASTER"/datasets/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl | head -1)"
ds="$CASMI_MASTER/datasets/ahmedberatozer"
# CASMI_SPLITS: another split directory (split K3: $CASMI_RESULTS/splits-k3; there fold -1 = every query molecule and its
# margin, so "-1:MINUTES" trains the one model that is honest for all queries); E1FP_TAG keeps its files apart (e.g. -k3).
SPL="${CASMI_SPLITS:-$CASMI_RESULTS/splits}"; echo "splits: $SPL"
R="$CASMI_RESULTS/engine1-fp${E1FP_TAG:-}"; mkdir -p "$R/models" "$R/logs"
N="$CASMI_NODE/fpn2${E1FP_TAG:-}"; code="$N/code"; data="$N/data-v2"; shared="$N/shared"; mkdir -p "$N"
ref="$ds/casmi26-fpnet-full1/fpnet_full1.pt"; [ -f "$ref" ] || ref="$ds/casmi26-v3-models/fpnet_0.pt"
echo "architecture from $ref"
py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 "$@"; }
py code --v3code "$ds/casmi26-v3-models/code" --dest "$code" >/dev/null
py prepare --work "$data" --code "$code" --pool "$ds/casmi26-v2-pool" --pc "$ds/casmi26-pubchem-tier" \
  --splits "$SPL" --procs 30
common=(--code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet"
        --splits "$SPL" --assignment "$SPL/splitk_assignment.parquet"
        --shared "$shared" --data "$data" --ref "$ref")
py cache --code "$code" --pool "$ds/casmi26-v2-pool" --train "$CASMI_MASTER/competition/train.parquet" --shared "$shared"
# E1FP_PREDICT=FOLDS (e.g. 0,1,2,3,4,-1): no training. The models E1FP_MODELS (default: this split's full-360m.pt) give the
# logits of the query molecules of those folds and each answer's rank in its PubChem window ($R/models/queries.npz/.csv);
# then, with E1FP_PROTO=1, the learned-merge prototype (cluster/k3_rank_proto.py) with the fingerprint score as a feature.
if [ -n "${E1FP_PREDICT:-}" ]; then
  q="$R/models/queries"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=0 py predict "${common[@]}" --work "$N/w-predict" --folds="$E1FP_PREDICT" --out "$q" --models ${E1FP_MODELS:-$R/models/full-360m.pt}
  "$kenv/bin/python" - "$q.csv" <<'PY'
import sys, pandas as pd
m = pd.read_csv(sys.argv[1]); m = m[m["rank"] > 0]
print("PUBCHEM WINDOW RETRIEVAL by the fingerprint model alone (answer among up to 1,500 PubChem structures within 10 ppm)")
for (role, sealed), g in m.groupby(["role", m.fold.eq(-1)]):
    r = g["rank"]
    print(f"  {role:7s} {'sealed' if sealed else 'folds '} n {len(g):5d} | first {(r == 1).mean():.3f} | top 5 {(r <= 5).mean():.3f} | top 25 {(r <= 25).mean():.3f} | "
          f"top 100 {(r <= 100).mean():.3f} | top 200 {(r <= 200).mean():.3f} | MRR@25 {g.mrr25.mean():.3f} | median window {int(g.window.median())}")
PY
  if [ -n "${E1FP_PROTO:-}" ]; then     # E1FP_PROTO=1: on the October V16 runs of the four cases (gold + silver, fold models)
    E1FP_PROTO_RUNS="${E1FP_PROTO_RUNS:-$CASMI_RESULTS/runs/dg16chk-full1ABDpc-gold-silver-c2*-f[0-4]}"
    # shellcheck disable=SC2086
    uv run --with xgboost python cluster/k3_rank_proto.py $E1FP_PROTO_RUNS --fp-npz "$q.npz" --fp-csv "$q.csv" --fp-code "$code" \
      --fp-bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$R/k3_proto_fp.json"
  fi
  exit 0
fi
# A fourth field names another fpnet2 variant than dec (FOLD:MINUTES:SEED:VARIANT, e.g. -1:360:0:aug): a second
# reading of the same spectra for the ranker; its files carry the variant's name (full-360m-aug.pt).
name() { local f="${1%%:*}" rest="${1#*:}"; local m="${rest%%:*}" s="${rest#*:}" v=dec; [ "$s" = "$rest" ] && s=0
         case "$s" in *:*) v="${s#*:}"; s="${s%%:*}" ;; esac
         echo "$([ "$f" = -1 ] && echo full || echo "fold$f")-${m}m$([ "$s" = 0 ] || echo "-s$s")$([ "$v" = dec ] || echo "-$v")"; }
i=0; pids=(); n=$#
for spec in "$@"; do
  f="${spec%%:*}" rest="${spec#*:}"; m="${rest%%:*}" s="${rest#*:}"; [ "$s" = "$rest" ] && s=0
  v=dec; case "$s" in *:*) v="${s#*:}"; s="${s%%:*}" ;; esac
  nm="$(name "$spec")"
  echo "[$(date -Is)] $nm: fold $f, $m min, seed $s on GPU $i (log $R/logs/$nm.log)"
  CUDA_VISIBLE_DEVICES=$i CASMI_CPU_SLICE="$i/$n" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    py train "${common[@]}" --variant "$v" --splitk-fold "$f" --seed "$s" --minutes "$m" --workers $(( ${CASMI_CPUS:-32} / n - 3 )) \
       --batch "${E1FP_BATCH:-256}" --work "$N/w-$nm" --out "$R/models/$nm.pt" > "$R/logs/$nm.log" 2>&1 &
  pids+=($!); i=$((i + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for spec in "$@"; do nm="$(name "$spec")"; echo "== $nm"; grep -h "samples/s\|selected\|done\|Error" "$R/logs/$nm.log" | tail -n 3 | cut -c1-400; done
# the holdout, once per budget, from the average of the five fold models (written, not printed)
for m in $(ls "$R"/models/fold0-*m.pt 2>/dev/null | sed 's/.*fold0-\([0-9]*\)m.pt/\1/'); do
  ms=("$R"/models/fold{0,1,2,3,4}-${m}m.pt)
  if ls "${ms[@]}" >/dev/null 2>&1 && [ ! -f "$R/models/holdout-${m}m.csv" ]; then
    CUDA_VISIBLE_DEVICES=0 py predict "${common[@]}" --work "$N/w-predict" --folds=-1 --out "$R/models/holdout-${m}m" \
      --models "${ms[@]}" > "$R/logs/holdout-${m}m.log" 2>&1 && echo "holdout logits written for the ${m}-minute fold models"
  fi
done
py summary "$R" | tee "$R/summary.txt"
exit "$rc"
