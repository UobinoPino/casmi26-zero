#!/usr/bin/env bash
# KP v4 parity (cluster/kp_parity4.py): the casmi26-kp dataset kp6 uploaded (/scratch_local/$USER/kp-dataset), run with
# its own code exactly as Kaggle runs it, on an offline competition folder of SEALED split-K3 molecules whose spectra
# are all removed from train (setting c2: no answer is a training structure, as on the board); then the comparison
# with the offline sealed scores of the same molecules. Needs cluster/c3.sh's c3_set.parquet. About 1-2 h.
#   bash cluster/submit.sh --name kppar4 --host gpu01 --gpus 1 --cpus 32 --mem 160 --hours 4 --no-stage -- bash cluster/kp_parity4.sh
# PARITY_ROLES (default gold,silver,bronze), PARITY_N (default 400 molecules of the sealed fold).
# PARITY_HIDE=1 (default): the Kaggle path reads a copy of the v2 pool without the answers (the pool lists every training
# structure, so the answers would stay candidates as training structures without spectra, which no board molecule is);
# its files go to parity4h. PARITY_HIDE=0: the pool as it is (parity4, the first run).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export KP_TAG=-v4
source "$here/kp_common.sh"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
D="/scratch_local/$USER/kp-dataset"
[ -f "$D/rank_s2_nopop.json" ] && [ -f "$D/apex_nopop.json" ] || { echo "no v4 casmi26-kp dataset in $D: run cluster/kp6.sh first" >&2; exit 1; }
[ -f "$R0/c3/c3_set.parquet" ] || { echo "no $R0/c3/c3_set.parquet: run cluster/c3.sh (C3_STEPS=set is enough) first" >&2; exit 1; }
HIDE="${PARITY_HIDE:-1}"
P0="$W/parity4$([ "$HIDE" = 1 ] && echo h)"; E="$W/parity4/comp"; mkdir -p "$P0"
if [ ! -f "$E/truth.csv" ]; then
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -c "
import sys
from casmi26 import kagglenb
kagglenb.evalcomp(sys.argv[1], sys.argv[2], sys.argv[2] + '/splitk_assignment.parquet', sys.argv[3],
                  roles=tuple(sys.argv[4].split(',')), folds=(-1,), setting='c2', max_mols=int(sys.argv[5]))" \
    "$CASMI_MASTER/competition" "$SPL" "$E" "${PARITY_ROLES:-gold,silver,bronze}" "${PARITY_N:-400}" || exit 1
fi
for f in code:kpcode fpcode:kpfp scorer:kpscorer; do rm -rf "$P0/${f#*:}"; mkdir -p "$P0/${f#*:}"; tar -xf "$D/${f%%:*}.tar" -C "$P0/${f#*:}"; done
echo "dataset code: kp_kaggle.py $(md5sum < "$P0/kpcode/kp_kaggle.py" | cut -c1-8) | repo $(md5sum < "$here/kp_kaggle.py" | cut -c1-8)"
whl="$(ls "$D"/xgboost*.whl 2>/dev/null | head -1)"
[ -n "$whl" ] && [ ! -d "$P0/xgb/xgboost" ] && "$kenv/bin/pip" install -q --no-index --no-deps --target "$P0/xgb" "$whl"
roots=(/scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets /work/"$USER"/casmi-data/datasets)
if [ "$HIDE" = 1 ]; then                       # the shortest path wins in kp_kaggle's find(): /scratch_local/$USER/ph/...
  H="/scratch_local/$USER/ph"
  [ -f "$H/casmi26-v2-pool/pool_meta.parquet" ] || PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/kp_parity4.py" hide-pool \
    --pool "$ds/casmi26-v2-pool" --set "$R0/c3/c3_set.parquet" --truth "$E/truth.csv" --out "$H/casmi26-v2-pool" --procs "$P" || exit 1
  roots=("$H" "${roots[@]}")
fi
inp="$(IFS=:; echo "${roots[*]}")"
export KAGGLE_IS_COMPETITION_RERUN=1 PYTHONPATH="$P0/xgb:$P0/kpcode:$CASMI_REPO/src"
if [ ! -f "$P0/out/variants/submission_nopop_nott.csv" ]; then
  "$kenv/bin/python" "$P0/kpcode/kp_kaggle.py" --variant nopop_nott --dataset "$D" --code "$P0/kpcode" --fpcode "$P0/kpfp" \
    --scorer "$P0/kpscorer" --work "$P0/work" --out "$P0/out" --test "$E/test.parquet" --input "$inp" 2>&1 | tee "$K/parity4$([ "$HIDE" = 1 ] && echo h)_run.log"
fi
[ -f "$P0/out/variants/submission_nopop_nott.csv" ] || { echo "THE KAGGLE PATH FAILED: see $K/parity4*_run.log" >&2; exit 1; }
"$kenv/bin/python" "$here/kp_parity4.py" --truth "$E/truth.csv" --kaggle "$P0/work" --variants "$P0/out/variants" --offline "$K" \
  --set "$R0/c3/c3_set.parquet" 2>&1 | tee "$K/parity4$([ "$HIDE" = 1 ] && echo h).log"
grep -h "^\[kp.*\] *pool \|^  pool " "$K/parity4$([ "$HIDE" = 1 ] && echo h)_run.log" 2>/dev/null | head -2   # which pool the Kaggle path read
