#!/usr/bin/env bash
# The learned merge with the two-tower model's scores (cluster/tt.py) next to the fingerprint model's: on the October
# V16 runs of the four cases (gold + silver). Run on the node that trained the models (their best.pt is on its scratch).
#   1 the runs' best.pt -> $CASMI_RESULTS/tt/NAME/   2 the queries' spectra   3 the candidates of the runs
#   4 tt_fp / tt_cos for every candidate, per model   5 the ranker: ranks + fingerprint score + the two-tower scores
#   bash cluster/submit.sh --name k3tt --host gpu01 --gpus 1 --cpus 16 --mem 80 --hours 3 --no-stage -- bash cluster/k3_tt_proto.sh tta
# Arguments: the two-tower runs to use (default: tta). Output: $CASMI_RESULTS/k3_proto_tt.json and the printed tables.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
SPL="${CASMI_SPLITS:-$CASMI_RESULTS/splits-k3}"
kenv="$CASMI_NODE/kenv"; W="/scratch_local/$USER/k3-proto"; mkdir -p "$W" "$CASMI_RESULTS/tt"
F="$CASMI_RESULTS/engine1-fp-k3/models/queries"; code="$CASMI_NODE/fpn2-k3/code"
bits="$CASMI_MASTER/datasets/ahmedberatozer/casmi26-v2-pool/fp_bits.npy"
runs="$CASMI_RESULTS/runs/dg16chk-full1ABDpc-gold-silver-c2*-f[0-4]"
models=("$@"); [ ${#models[@]} -gt 0 ] || models=(tta)
cd "$CASMI_REPO"
for m in "${models[@]}"; do
  mkdir -p "$CASMI_RESULTS/tt/$m"
  for f in best.pt last.pt metrics.jsonl; do [ -f "/scratch_local/$USER/tt-runs/$m/$f" ] && cp -f "/scratch_local/$USER/tt-runs/$m/$f" "$CASMI_RESULTS/tt/$m/"; done
  [ -f "$CASMI_RESULTS/tt/$m/best.pt" ] || { echo "no best.pt for $m" >&2; exit 2; }
  echo "== $m: its validations (step, minutes, mean MRR)"
  "$kenv/bin/python" -c "
import json,sys
r=[json.loads(l) for l in open(sys.argv[1])]
b=max(r,key=lambda x:x['crit']); print('best', b['step'], b['minutes'], round(b['crit'],4), json.dumps({k:v['mrr'] for k,v in b['val'].items()}))
print('curve', [(x['step'], round(x['crit'],3)) for x in r][::max(1,len(r)//12)])" "$CASMI_RESULTS/tt/$m/metrics.jsonl"
done
[ -f "$W/queries.parquet" ] || "$kenv/bin/python" "$here/tt.py" queries --train "$CASMI_MASTER/competition/train.parquet" --splits "$SPL" --out "$W/queries.parquet"
# shellcheck disable=SC2086
[ -f "$W/cands.parquet" ] || uv run --with xgboost python cluster/k3_rank_proto.py $runs --rows-cache "$W/rows.parquet" --dump-cands "$W/cands.parquet"
extra=""
for m in "${models[@]}"; do
  "$kenv/bin/python" "$here/tt.py" score --ckpt "$CASMI_RESULTS/tt/$m/best.pt" --spectra "$W/queries.parquet" --cands "$W/cands.parquet" \
    --out "$W/scores_$m.parquet" --procs "${CASMI_CPUS:-16}" || exit 1
  extra="$W/scores_$m.parquet"          # one model's scores as features (the first argument's if several are given: see below)
done
"$kenv/bin/python" - "$W" "${models[@]}" <<'PY'
import sys, pandas as pd
w, ms = sys.argv[1], sys.argv[2:]
d = None
for m in ms:
    x = pd.read_parquet(f"{w}/scores_{m}.parquet").rename(columns={"tt_fp": f"{m}_fp", "tt_cos": f"{m}_cos"})
    d = x if d is None else d.merge(x, on=["molecule_id", "smiles"], how="outer")
d.to_parquet(f"{w}/scores_all.parquet", index=False)
print("two-tower scores:", list(d.columns), len(d))
PY
echo "== ranker: list ranks + fingerprint score + two-tower scores"
# shellcheck disable=SC2086
uv run --with xgboost python cluster/k3_rank_proto.py $runs --rows-cache "$W/rows.parquet" --fp-npz "$F.npz" --fp-csv "$F.csv" --fp-code "$code" \
  --fp-bits "$bits" --extra "$W/scores_all.parquet" --out "$CASMI_RESULTS/k3_proto_tt.json"
