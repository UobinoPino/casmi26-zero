#!/usr/bin/env bash
# KP job 2: the scorer's features on every candidate, then the final ranker: tuned out of fold, without each
# feature family in turn, and read once on the sealed fold.
#   bash cluster/submit.sh --name kp2 --host gpu01 --gpus 1 --cpus 32 --mem 160 --hours 12 --no-stage -- bash cluster/kp2.sh
# KP_TT_FEATS: two-tower runs whose scores become features if their best.pt exists (default: tta2 ttb2).
# KP_SCORERS: NAME=FOLDER pairs (default: k3=$CASMI_RESULTS/kp/scorer-k3); each folder holds final_model.pt and the
# kit's model.py, features.py, config.json. KP_FEATS: more feature files (parquet with mol, key and score columns).
# Results: $CASMI_RESULTS/kp/scorer_<name>.parquet, rank2/ (kp_ranker.json, kp_features.json, kp_oof.parquet, ...)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/kp_common.sh"
[ -f "$K/cands.parquet" ] && [ -f "$K/lib.parquet" ] || { echo "run cluster/kp1.sh first (cands.parquet, lib.parquet)" >&2; exit 2; }
[ -f "$W/queries.parquet" ] || cp "$K/queries.parquet" "$W/queries.parquet"
feats=(--feat "$K/lib.parquet")
for spec in ${KP_SCORERS:-k3=$K/scorer-k3}; do
  name="${spec%%=*}"; dir="${spec#*=}"
  [ -f "$dir/final_model.pt" ] || { echo "scorer $name: no final_model.pt in $dir, skipped" >&2; continue; }
  o="$K/scorer_$name.parquet"
  if [ ! -f "$o" ]; then
    py scorer --bundle "$dir" --ckpt "$dir/final_model.pt" --queries "$W/queries.parquet" --cands "$K/cands.parquet" \
      --out "$o.tmp" --procs "$((P - 4))" || exit 1
    if [ "$name" = k3 ]; then mv "$o.tmp" "$o"; else                      # a second scorer keeps its own column names
      "$kenv/bin/python" -c "
import sys, pandas as pd
d = pd.read_parquet(sys.argv[1]); n = sys.argv[3]
d.rename(columns={c: c.replace('sc_', f'sc{n}_') for c in d.columns if c.startswith('sc_')}).to_parquet(sys.argv[2], index=False)" "$o.tmp" "$o" "$name" && rm -f "$o.tmp"
    fi
  fi
  feats+=(--feat "$o")
done
# two-tower models that are not generators (trained after stage A): their scores as features
have="$("$kenv/bin/python" -c "import sys, pyarrow.parquet as pq; print(' '.join(pq.read_schema(sys.argv[1]).names))" "$K/cands.parquet")"
for m in ${KP_TT_FEATS-tta2 ttb2}; do
  ck="$CASMI_RESULTS/tt/$m/best.pt"; o="$K/tt_$m.parquet"
  [ -f "$ck" ] || { s="/scratch_local/$USER/tt-runs/$m/best.pt"; [ -f "$s" ] && mkdir -p "$CASMI_RESULTS/tt/$m" && cp -f "$s" "$ck"; }
  [ -f "$ck" ] || { echo "two-tower $m: no best.pt, skipped"; continue; }
  case " $have " in *" ${m}_cos "*) echo "two-tower $m: already a generator"; continue ;; esac
  if [ ! -f "$o" ]; then
    "$kenv/bin/python" -c "
import sys, pandas as pd
pd.read_parquet(sys.argv[1], columns=['mol', 'smiles']).rename(columns={'mol': 'molecule_id'}).drop_duplicates().to_parquet(sys.argv[2], index=False)" "$K/cands.parquet" "$W/tt_cands.parquet" || exit 1
    "$kenv/bin/python" "$here/tt.py" score --ckpt "$ck" --spectra "$W/queries.parquet" --cands "$W/tt_cands.parquet" \
      --out "$W/tt_$m.parquet" --procs "$((P - 4))" || exit 1
    "$kenv/bin/python" -c "
import sys, pandas as pd
c = pd.read_parquet(sys.argv[1], columns=['mol', 'key', 'smiles']); n = sys.argv[4]
x = pd.read_parquet(sys.argv[2]).rename(columns={'molecule_id': 'mol', 'tt_fp': n + '_fp', 'tt_cos': n + '_cos'}).drop_duplicates(['mol', 'smiles'])
c.merge(x, on=['mol', 'smiles'], how='left').drop(columns='smiles').to_parquet(sys.argv[3], index=False)
print('two-tower', n, 'scores for', len(c), 'candidates')" "$K/cands.parquet" "$W/tt_$m.parquet" "$o" "$m" || exit 1
  fi
  feats+=(--feat "$o")
done
for f in ${KP_FEATS:-}; do feats+=(--feat "$f"); done
echo "[$(date -Is)] final ranker: ${feats[*]}"
rank --cands "$K/cands.parquet" "${feats[@]}" --splits "$SPL" --out "$K/rank2" --trials "${KP_TRIALS:-12}" --threads "$((P - 2))" --ablate \
  2>&1 | tee "$K/rank2.log"
ls -la "$K/rank2"
