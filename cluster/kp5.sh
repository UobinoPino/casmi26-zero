#!/usr/bin/env bash
# KP job 5: what the Kaggle notebook (experiments/kaggle/nb/kp.ipynb) needs, then the PRIVATE dataset robertomanea/casmi26-kp.
#   1 stage 1 without popularity (every pop_* feature out), with stage 1's chosen settings (no search: 16 settings
#     all landed within 0.007)
#   2 ICEBERG / GLACIER for the candidates that list brings into its first 15 (the rest were scored by kp4.sh)
#   3 stage 2 with and without popularity, WITHOUT the network features (the test-time step is N-1c, its own version)
#   4 the dataset: code (kp*.py, tt.py, n1c_public.py, the casmi26 package), the fingerprint model's code, the
#     fingerprint model, tta / tta2 / ttb2, the retrained scorer, the four rankers, the train key table, xgboost 2.1.4
#   bash cluster/submit.sh --name kp5 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 4 --no-stage -- bash cluster/kp5.sh
# A finished step is not redone. KP5_UPLOAD=0: build the dataset folder only.
# Uploads default to a new version; KP5_UPLOAD_MODE=create explicitly creates the first dataset.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"; K1="$R0/kp"
export KP_TAG=-v3
source "$here/kp_common.sh"
echo "[$(date -Is)] KP job 5 on $(hostname); results in $K"
[ -f "$W/queries.parquet" ] || cp "$K1/queries.parquet" "$K1/queries.parquet.rows.npy" "$W/" || exit 2
q="$W/queries.parquet"
roots=(/scratch_local/"$USER"/casmi-data-dg16/datasets /scratch_local/"$USER"/casmi-data-b0487/datasets /work/"$USER"/casmi-data/datasets "$CASMI_MASTER"/datasets)
ice="$(find "${roots[@]}" -path '*casmi26-iceberg*' -name ice_runner.py 2>/dev/null | head -1)"; ice="${ice:+$(dirname "$ice")}"
gl="$(find "${roots[@]}" -path '*casmi26-glacier*' -name gl_runner.py 2>/dev/null | head -1)"; gl="${gl:+$(dirname "$gl")}"
fpy() { "$kenv/bin/python" "$here/kp_fwd.py" "$@"; }
C1="$("$kenv/bin/python" -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['config']))" "$K/rank1/kp_features.json")" || exit 2
C2="$("$kenv/bin/python" - "$K/rank2/kp_trials.csv" <<'PY'
import json, sys, pandas as pd
r = pd.read_csv(sys.argv[1]).sort_values("selection", ascending=False).iloc[0]
print(json.dumps(dict(objective=r.objective, max_depth=int(r.max_depth), learning_rate=float(r.learning_rate),
                      subsample=float(r.subsample), colsample_bytree=float(r.colsample_bytree),
                      min_child_weight=int(r.min_child_weight), reg_lambda=float(r.reg_lambda), rounds=[int(r.rounds)])))
PY
)" || exit 2
echo "stage-1 settings $C1"; echo "stage-2 settings $C2"
f1=(); for f in lib frag fx scorer_k3; do f1+=(--feat "$K/$f.parquet"); done
export CUDA_VISIBLE_DEVICES=0

# ---- 1 stage 1 without popularity
if [ ! -f "$K/rank1_nopop/kp_scores.parquet" ]; then
  rank --cands "$K/cands.parquet" "${f1[@]}" --drop '^pop_' --config "$C1" --splits "$SPL" --out "$K/rank1_nopop" \
    --threads "$((P - 6))" 2>&1 | tee "$K/rank1_nopop.log" | grep -vE "^\[rank .*trial|Warning"
fi
[ -f "$K/rank1_nopop/kp_ranker.json" ] || { echo "STAGE 1 WITHOUT POPULARITY FAILED" >&2; exit 1; }

# ---- 2 ICEBERG (GPU 0) / GLACIER (GPU 1) for the new candidates of that list
pids=()
[ -f "$K/fwd_ice2.parquet" ] || { ( CUDA_VISIBLE_DEVICES=0 fpy fwd --which ice --scores "$K/rank1_nopop/kp_scores.parquet" --have "$K/fwd_ice.parquet" \
    --cands "$K/cands.parquet" --queries "$q" --train "$train" --ice-pkg "$ice" --work "$W/fw2" --site "$W/ice_site" \
    --out "$K/fwd_ice2.parquet" --topk 15 --budget 3 ) > "$K/fwd_ice2.log" 2>&1 & pids+=($!); }
[ -f "$K/fwd_gl2.parquet" ] || { ( sleep 60; CUDA_VISIBLE_DEVICES=1 fpy fwd --which gl --scores "$K/rank1_nopop/kp_scores.parquet" --have "$K/fwd_gl.parquet" \
    --cands "$K/cands.parquet" --queries "$q" --train "$train" --ice-pkg "$ice" --gl-pkg "$gl" --work "$W/fw2" --site "$W/ice_site" \
    --out "$K/fwd_gl2.parquet" --topk 15 --budget 3 ) > "$K/fwd_gl2.log" 2>&1 & pids+=($!); }
for p in "${pids[@]}"; do wait "$p"; done
for f in fwd_ice2 fwd_gl2; do echo "== $f"; grep -E "already scored|FWD|status|FAILED|Traceback" "$K/$f.log" 2>/dev/null | tail -n 4 | cut -c1-300; done
for f in ice gl; do [ -f "$K/fwd_${f}2.parquet" ] || cp "$K/fwd_$f.parquet" "$K/fwd_${f}2.parquet"; done
f2=("${f1[@]}" --feat "$K/fwd_ice2.parquet" --feat "$K/fwd_gl2.parquet")

# ---- 3 stage 2, with and without popularity, no network features
[ -f "$K/rank2_pop/kp_ranker.json" ] || rank --cands "$K/cands.parquet" "${f2[@]}" --stage1 "$K/rank1/kp_scores.parquet" --topk 15 \
  --config "$C2" --splits "$SPL" --out "$K/rank2_pop" --threads "$((P - 6))" 2>&1 | tee "$K/rank2_pop.log" | grep -vE "^\[rank .*trial|Warning"
[ -f "$K/rank2_nopop/kp_ranker.json" ] || rank --cands "$K/cands.parquet" "${f2[@]}" --stage1 "$K/rank1_nopop/kp_scores.parquet" --topk 15 \
  --drop '^pop_' --config "$C2" --splits "$SPL" --out "$K/rank2_nopop" --threads "$((P - 6))" 2>&1 | tee "$K/rank2_nopop.log" | grep -vE "^\[rank .*trial|Warning"
for r in rank1/kp_ranker.json rank1_nopop/kp_ranker.json rank2_pop/kp_ranker.json rank2_nopop/kp_ranker.json; do
  [ -f "$K/$r" ] || { echo "MISSING $K/$r" >&2; exit 1; }
done

# ---- 4 the dataset
D="/scratch_local/$USER/kp-dataset"; st="$W/kp-code"
rm -rf "$D" "$st"; mkdir -p "$D" "$st/casmi26/assets"
cp "$here"/kp.py "$here"/kp_rank.py "$here"/kp_fwd.py "$here"/kp_kaggle.py "$here"/tt.py "$CASMI_REPO/scripts/cells/n1c_public.py" "$st/"
cp "$CASMI_REPO/src/casmi26/metric.py" "$CASMI_REPO/src/casmi26/fpnet2.py" "$st/casmi26/"; : > "$st/casmi26/__init__.py"
cp "$CASMI_REPO/src/casmi26/assets/casmi_fpnet_override.py" "$st/casmi26/assets/"
tar -cf "$D/code.tar" -C "$st" .
tar -cf "$D/fpcode.tar" -C "$code" casmi
tar -cf "$D/scorer.tar" -C "$K1/scorer-k3" final_model.pt model.py features.py config.json || exit 1
cp "$R0/engine1-fp-k3/models/full-360m.pt" "$D/fp_full-360m.pt" || exit 1
for m in tta tta2 ttb2; do cp "$R0/tt/$m/best.pt" "$D/${m}_best.pt" || exit 1; done
cp "$K/rank1/kp_ranker.json" "$D/rank_s1_pop.json"; cp "$K/rank1_nopop/kp_ranker.json" "$D/rank_s1_nopop.json"
cp "$K/rank2_pop/kp_ranker.json" "$D/rank_s2_pop.json"; cp "$K/rank2_nopop/kp_ranker.json" "$D/rank_s2_nopop.json"
"$kenv/bin/python" -c "
import sys, pandas as pd
pd.read_parquet(sys.argv[1], columns=['inchikey14', 'metric_key']).dropna().drop_duplicates('inchikey14').to_parquet(sys.argv[2], index=False)" \
  "$SPL/splitk_assignment.parquet" "$D/train_keys.parquet" || exit 1
"$kenv/bin/pip" download -q xgboost-cpu==2.1.4 --no-deps --only-binary=:all: --python-version 3.12 \
  --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 -d "$D" || echo "xgboost wheel not downloaded: Kaggle's own xgboost will be used"
"$kenv/bin/python" - "$D" "$K" <<'PY'
import hashlib, json, os, sys
d, k = sys.argv[1:3]
man = {f: hashlib.md5(open(os.path.join(d, f), 'rb').read()).hexdigest() for f in sorted(os.listdir(d))}
info = {}
for r in ("rank1", "rank1_nopop", "rank2_pop", "rank2_nopop"):
    p = os.path.join(k, r, "kp_features.json")
    if os.path.exists(p):
        j = json.load(open(p))
        info[r] = dict(selection=j.get("selection"), sealed=j.get("sealed"), config=j.get("config"), n_features=len(j.get("features", [])))
json.dump(dict(files=man, rankers=info), open(os.path.join(d, "kp_manifest.json"), "w"), indent=1)
print("MANIFEST", {r: round(v["selection"], 4) for r, v in info.items() if v.get("selection")})
PY
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-kp", "id": "robertomanea/casmi26-kp", "licenses": [{"name": "CC0-1.0"}]}
META
ls -la "$D"; du -sh "$D"
if [ "${KP5_UPLOAD:-1}" = 1 ]; then
  cd "$CASMI_REPO" || exit 1
  # Use the same isolated client as tt_upload.sh, not the project's old Kaggle client.
  export UV_CACHE_DIR="$HOME/.cache/uv"
  kg() { uv tool run --from kaggle --with six kaggle "$@"; }
  mode="${KP5_UPLOAD_MODE:-version}"
  case "$mode" in
    create|version) ;;
    *) echo "KP5_UPLOAD_MODE must be create or version, got: $mode" >&2; exit 2 ;;
  esac
  if kg --version; then :; else
    rc=$?
    echo "Kaggle client setup failed; dataset was not uploaded" >&2
    exit "$rc"
  fi
  # A failed existence probe may mean bad credentials or denied access, not a missing dataset.
  # Creation is therefore explicit; never turn an authentication failure into a create attempt.
  upload=(datasets "$mode" -p "$D" --dir-mode skip)
  [ "$mode" != version ] || upload+=(-m "KP rankers and models ($(date -I))")
  if kg "${upload[@]}"; then :; else
    rc=$?
    echo "Kaggle dataset $mode failed; dataset was not uploaded" >&2
    echo "Check authentication/access. Use KP5_UPLOAD_MODE=create only for the first upload." >&2
    exit "$rc"
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_kp.sh pop_nott"
fi
