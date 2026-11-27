#!/usr/bin/env bash
# KP job 6: the repair (results in $CASMI_RESULTS/kp-v4; kp-v3 stays). What changes against kp-v3:
#   class 1    the 0.492 engine's library search (entropy similarity + adduct-shifted matches) as ranker features, and
#              the 0.492 APEX rule after the ranker: an external match (extlib, MassBank without the competition's own
#              spectra, the knowledge table's spectra) goes to rank 1; its thresholds chosen here, out of fold
#   pools      + the 0.492 second engine's pool (COCONUT + ChEBI / LIPID MAPS + PubChemLite), all of its 10 ppm window
#              (first 1000 by the fingerprint model); training structures in the window always kept
#   PubChem    the 0.492 channel's shortlist: the whole window scored by the ECFP4 pass (first 5000) + the 200 most
#              documented (ln SIDs + ln PMIDs + 0.5 ln synonyms), then 300 per generator; no random thinning
#   popularity pinned to the 14-array copy (the job stops on a copy without them)
#   models     unchanged: the fingerprint model, tta / tta2 / ttb2, the retrained scorer, ICEBERG / GLACIER
# Then stage 1 and stage 2 (with and without popularity), the APEX thresholds, the Kaggle dataset (uploaded).
#   bash cluster/submit.sh --name kp6 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 16 --no-stage -- bash cluster/kp6.sh
# A finished step is not redone: after a time-out the same command continues. KP6_UPLOAD=0: no upload.
# fwd_{ice,gl}_prev.parquet in the results folder: candidates ICEBERG / GLACIER already scored (a rerun's earlier output).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
K1="$R0/kp"; K3="$R0/kp-v3"
export KP_TAG="${KP_TAG:--v4}"
source "$here/kp_common.sh"
echo "[$(date -Is)] KP job 6 on $(hostname); results in $K"
[ -f "$W/queries.parquet" ] || cp "$K1/queries.parquet" "$K1/queries.parquet.rows.npy" "$W/" || exit 2
q="$W/queries.parquet"; asg="$SPL/splitk_assignment.parquet"
roots=(/scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets /work/"$USER"/casmi-data/datasets "$CASMI_MASTER"/datasets)
fd() { local f; f="$(find "${roots[@]}" "$@" 2>/dev/null | head -1)"; [ -n "$f" ] && dirname "$f"; }
pop="$(fd -name pc_lsynonyms.npy -path '*popularity*')"
tier="$ds/casmi26-pubchem-tier"        # Ahmed's: the popularity dataset's own copy stores masses that are not its SMILES
                                      # (stage A checks 400 rows and stops on a mismatch); the popularity arrays fit both
coco="$(fd -name coco_meta.pkl -path '*coconut-casmi26-candidates*')"
bio="$(fd -name bio_meta.pkl -path '*casmi-chebi-lmsd-structures*')"
pcl="$(fd -name pubchemlite_meta.pkl)"
extlib="$(fd -name ext_meta.parquet)"
mbd="$(fd -name spectra.parquet -path '*massbank*')"
kt="$(fd -name external_delta.parquet)"; kt="${kt:+$(dirname "$kt")}"
ice="$(fd -path '*casmi26-iceberg*' -name ice_runner.py)"; gl="$(fd -path '*casmi26-glacier*' -name gl_runner.py)"
for v in pop tier coco bio pcl extlib mbd kt ice gl; do printf '  %-7s %s\n' "$v" "${!v:-NOT FOUND}"; done
[ -n "$pop" ] && [ -f "$tier/pc_smiles.npy" ] || { echo "the 14-array popularity copy with its PubChem tier is missing" >&2; exit 2; }
"$kenv/bin/python" -c "import numba" 2>/dev/null || uv pip install -q --python "$kenv/bin/python" numba || "$kenv/bin/pip" install -q numba \
  || { echo "numba is missing in $kenv and could not be installed" >&2; exit 2; }
c1() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/kp_c1.py" "$@"; }
fpy() { "$kenv/bin/python" "$here/kp_fwd.py" "$@"; }
export CUDA_VISIBLE_DEVICES=0

# ---- the second pool, the external libraries and every query molecule's matches
[ -f "$W/pool2.parquet" ] || c1 pool2 ${coco:+--coco "$coco"} ${bio:+--bio "$bio"} ${pcl:+--pclite "$pcl"} --v2pool "$ds/casmi26-v2-pool" \
  --out "$W/pool2.parquet" || exit 1
[ -f "$K/ext/meta.parquet" ] || c1 ext ${extlib:+--extlib "$extlib"} ${mbd:+--massbank "$mbd/spectra.parquet"} ${kt:+--table "$kt"} \
  --out "$K/ext" --train "$train" --query-rows "$q.rows.npy" || exit 1
[ -f "$K/match.parquet" ] || c1 match --store "$K/ext" --queries "$q" --out "$K/match.parquet" --procs "$((P - 6))" || exit 1

# ---- stage A and the first-stage features
tts=""; for m in tta tta2 ttb2; do f="$R0/tt/$m/best.pt"; [ -f "$f" ] && tts="$tts,$m=$f"; done
[ -f "$K/hits.parquet" ] || cp "$K3/hits.parquet" "$K/" 2>/dev/null || py library --train "$train" --queries "$q" --hits-out "$K/hits.parquet" \
  --assignment "$asg" --query-rows "$q.rows.npy" --procs "$((P / 2))" || exit 1
[ -f "$K/cands.parquet" ] || py stagea --queries "$q" --out "$K/cands.parquet" --code "$code" --pool "$ds/casmi26-v2-pool" \
  --pc "$tier" --fp-npz "$F.npz" --fp-csv "$F.csv" --tt "${tts#,}" --hits "$K/hits.parquet" --pop "$pop" \
  --pool2 "$W/pool2.parquet" --pool2-cap 1000 --pc-pass1 5000 --pc-pop 200 --topn 300 --procs "$((P - 6))" || exit 1
[ -f "$K/lib.parquet" ] || py library --train "$train" --queries "$q" --cands "$K/cands.parquet" --out "$K/lib.parquet" \
  --assignment "$asg" --query-rows "$q.rows.npy" --procs "$((P / 2))" || exit 1
[ -f "$K/ent.parquet" ] || c1 entropy --train "$train" --queries "$q" --cands "$K/cands.parquet" --out "$K/ent.parquet" \
  --assignment "$asg" --query-rows "$q.rows.npy" --procs "$((P - 6))" || exit 1
[ -f "$K/fx.parquet" ] || { py formula --queries "$q" --cands "$K/cands.parquet" --out "$K/fx.parquet.tmp" --procs "$((P - 6))" \
  && mv "$K/fx.parquet.tmp" "$K/fx.parquet"; } || echo "FORMULA FEATURES FAILED"
sc="$K1/scorer-k3"
[ -f "$K/scorer_k3.parquet" ] || { py scorer --bundle "$sc" --ckpt "$sc/final_model.pt" --queries "$q" --cands "$K/cands.parquet" \
  --out "$K/scorer_k3.parquet.tmp" --procs "$((P - 6))" && mv "$K/scorer_k3.parquet.tmp" "$K/scorer_k3.parquet"; } || echo "SCORER FEATURES FAILED"
[ -f "$K/frag.parquet" ] || { py frag --queries "$q" --cands "$K/cands.parquet" --code "$code" --out "$K/frag.parquet.tmp" \
  --procs "$((P - 6))" && mv "$K/frag.parquet.tmp" "$K/frag.parquet"; } || echo "FRAGMENT FEATURES FAILED"
f1=(); for f in lib ent frag fx scorer_k3; do [ -f "$K/$f.parquet" ] && f1+=(--feat "$K/$f.parquet"); done

# ---- stage 1, with popularity (settings searched) and without (the same settings)
if [ ! -f "$K/rank1/kp_scores.parquet" ]; then
  echo "[$(date -Is)] stage 1: ${f1[*]}"
  rank --cands "$K/cands.parquet" "${f1[@]}" --splits "$SPL" --out "$K/rank1" --trials "${KP_TRIALS1:-8}" --threads "$((P - 6))" \
    2>&1 | tee "$K/rank1.log" | grep -vE "^\[rank .*trial|Warning"
fi
[ -f "$K/rank1/kp_features.json" ] || { echo "STAGE 1 FAILED" >&2; exit 1; }
C1="$("$kenv/bin/python" -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['config']))" "$K/rank1/kp_features.json")"
[ -f "$K/rank1_nopop/kp_scores.parquet" ] || rank --cands "$K/cands.parquet" "${f1[@]}" --drop '^pop_' --config "$C1" --splits "$SPL" \
  --out "$K/rank1_nopop" --threads "$((P - 6))" 2>&1 | tee "$K/rank1_nopop.log" | grep -vE "^\[rank .*trial|Warning"
[ -f "$K/rank1_nopop/kp_ranker.json" ] || { echo "STAGE 1 WITHOUT POPULARITY FAILED" >&2; exit 1; }

# ---- ICEBERG (GPU 0) / GLACIER (GPU 1) for the first 15 of both lists; what kp-v3 scored is kept
python_union() { "$kenv/bin/python" - "$@" <<'PY'
import sys, pandas as pd
a, b, o = sys.argv[1:4]
pd.concat([pd.read_parquet(a).assign(qid=lambda d: "p" + d.qid), pd.read_parquet(b).assign(qid=lambda d: "n" + d.qid)]).to_parquet(o, index=False)
PY
}
[ "$W/s1_union.parquet" -nt "$K/rank1_nopop/kp_scores.parquet" ] || python_union "$K/rank1/kp_scores.parquet" "$K/rank1_nopop/kp_scores.parquet" "$W/s1_union.parquet" || exit 1
pids=()
if [ -n "$ice" ] && [ ! -f "$K/fwd_ice.parquet" ]; then
  ( CUDA_VISIBLE_DEVICES=0 fpy fwd --which ice --scores "$W/s1_union.parquet" --have "$(ls "$K/fwd_ice_prev.parquet" 2>/dev/null || echo "$K3/fwd_ice2.parquet")" --cands "$K/cands.parquet" \
      --queries "$q" --train "$train" --ice-pkg "$ice" --work "$W/fw" --site "$W/ice_site" --out "$K/fwd_ice.parquet" --topk 15 \
      --budget "${KP_FWD_HOURS:-4}" ) > "$K/fwd_ice.log" 2>&1 & pids+=($!)
fi
if [ -n "$ice" ] && [ -n "$gl" ] && [ ! -f "$K/fwd_gl.parquet" ]; then
  ( sleep 120; CUDA_VISIBLE_DEVICES=1 fpy fwd --which gl --scores "$W/s1_union.parquet" --have "$(ls "$K/fwd_gl_prev.parquet" 2>/dev/null || echo "$K3/fwd_gl2.parquet")" --cands "$K/cands.parquet" \
      --queries "$q" --train "$train" --ice-pkg "$ice" --gl-pkg "$gl" --work "$W/fw" --site "$W/ice_site" --out "$K/fwd_gl.parquet" \
      --topk 15 --budget "${KP_FWD_HOURS:-4}" ) > "$K/fwd_gl.log" 2>&1 & pids+=($!)
fi
for p in "${pids[@]}"; do wait "$p"; done
for f in fwd_ice fwd_gl; do echo "== $f"; grep -E "already scored|FWD|status|FAILED|Traceback" "$K/$f.log" 2>/dev/null | tail -n 4 | cut -c1-300; done
f2=("${f1[@]}"); for f in fwd_ice fwd_gl; do [ -f "$K/$f.parquet" ] && f2+=(--feat "$K/$f.parquet"); done

# ---- stage 2, with popularity (settings searched, families removed in turn) and without (the same settings)
[ -f "$K/rank2_pop/kp_ranker.json" ] || rank --cands "$K/cands.parquet" "${f2[@]}" --stage1 "$K/rank1/kp_scores.parquet" --topk 15 \
  --splits "$SPL" --out "$K/rank2_pop" --trials "${KP_TRIALS2:-8}" --threads "$((P - 6))" --ablate --ablate-families library,popularity,source \
  2>&1 | tee "$K/rank2_pop.log" | grep -vE "^\[rank .*trial|Warning"
[ -f "$K/rank2_pop/kp_features.json" ] || { echo "STAGE 2 FAILED" >&2; exit 1; }
C2="$("$kenv/bin/python" -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['config']))" "$K/rank2_pop/kp_features.json")"
[ -f "$K/rank2_nopop/kp_ranker.json" ] || rank --cands "$K/cands.parquet" "${f2[@]}" --stage1 "$K/rank1_nopop/kp_scores.parquet" --topk 15 \
  --drop '^pop_' --config "$C2" --splits "$SPL" --out "$K/rank2_nopop" --threads "$((P - 6))" 2>&1 | tee "$K/rank2_nopop.log" \
  | grep -vE "^\[rank .*trial|Warning"
for r in rank1 rank1_nopop rank2_pop rank2_nopop; do [ -f "$K/$r/kp_ranker.json" ] || { echo "MISSING $K/$r" >&2; exit 1; }; done

# ---- the APEX rule's thresholds, per version, on the honest lists
for v in pop nopop; do
  [ -f "$K/apex_$v.json" ] || c1 apex-eval --scores "$K/rank2_$v/kp_scores.parquet" --match "$K/match.parquet" --ent "$K/ent.parquet" \
    --out "$K/apex_$v.json" 2>&1 | tee "$K/apex_$v.log"
done

# ---- the dataset
D="/scratch_local/$USER/kp-dataset"; st="$W/kp-code"
rm -rf "$D" "$st"; mkdir -p "$D" "$st/casmi26/assets"
cp "$here"/kp.py "$here"/kp_rank.py "$here"/kp_fwd.py "$here"/kp_kaggle.py "$here"/kp_c1.py "$here"/tt.py "$CASMI_REPO/scripts/cells/n1c_public.py" "$st/"
cp "$CASMI_REPO/src/casmi26/metric.py" "$CASMI_REPO/src/casmi26/fpnet2.py" "$st/casmi26/"; : > "$st/casmi26/__init__.py"
cp "$CASMI_REPO/src/casmi26/assets/casmi_fpnet_override.py" "$st/casmi26/assets/"
tar -cf "$D/code.tar" -C "$st" .
tar -cf "$D/fpcode.tar" -C "$code" casmi
tar -cf "$D/scorer.tar" -C "$K1/scorer-k3" final_model.pt model.py features.py config.json || exit 1
cp "$R0/engine1-fp-k3/models/full-360m.pt" "$D/fp_full-360m.pt" || exit 1
for m in tta tta2 ttb2; do cp "$R0/tt/$m/best.pt" "$D/${m}_best.pt" || exit 1; done
cp "$K/rank1/kp_ranker.json" "$D/rank_s1_pop.json"; cp "$K/rank1_nopop/kp_ranker.json" "$D/rank_s1_nopop.json"
cp "$K/rank2_pop/kp_ranker.json" "$D/rank_s2_pop.json"; cp "$K/rank2_nopop/kp_ranker.json" "$D/rank_s2_nopop.json"
for v in pop nopop; do [ -f "$K/apex_$v.json" ] && cp "$K/apex_$v.json" "$D/"; done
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
    j = json.load(open(os.path.join(k, r, "kp_features.json")))
    info[r] = dict(selection=j.get("selection"), sealed=j.get("sealed"), config=j.get("config"), n_features=len(j.get("features", [])))
json.dump(dict(files=man, rankers=info, version="kp-v4",
               pop_need="lsid,lpmid,lsynonyms,lpatent,np,src_mask,n_depositors,n_vendors,lmesh,lotus_refs,formula_isomers",
               pc_pass1=5000, pc_pop=200, pool2_cap=1000, topn=300), open(os.path.join(d, "kp_manifest.json"), "w"), indent=1)
print("MANIFEST", {r: round(v["selection"], 4) for r, v in info.items() if v.get("selection")})
PY
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-kp", "id": "robertomanea/casmi26-kp", "licenses": [{"name": "CC0-1.0"}]}
META
ls -la "$D"; du -sh "$D"
if [ "${KP6_UPLOAD:-1}" = 1 ]; then
  cd "$CASMI_REPO"
  if uv run --group dev kaggle datasets files robertomanea/casmi26-kp >/dev/null 2>&1; then
    uv run --group dev kaggle datasets version -p "$D" -m "KP v4: 0.492 class-1 search, pools and PubChem shortlist ($(date -I))" --dir-mode skip
  else
    uv run --group dev kaggle datasets create -p "$D" --dir-mode skip
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_kp.sh nopop_nott"
fi
echo "[$(date -Is)] KP job 6 done"
