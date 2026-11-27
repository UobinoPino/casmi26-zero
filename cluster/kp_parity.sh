#!/usr/bin/env bash
# Parity test of the Kaggle path (cluster/kp_parity.py): an offline competition folder of split-K3 molecules (default:
# the 250 gold ones, the closest to the hidden test; their own Enveda spectra are the test spectra, every other library's
# spectra of them stay in train, as offline), the EXACT Kaggle code and dataset (from cluster/kp5.sh) run on it, then
# the comparison with the offline path. About an hour.
#   bash cluster/submit.sh --name kppar --host gpu01 --gpus 1 --cpus 32 --mem 160 --hours 3 --no-stage -- bash cluster/kp_parity.sh
# PARITY_ROLES=gold,silver,bronze PARITY_N=600: other molecules.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export KP_TAG=-v3
source "$here/kp_common.sh"
D="/scratch_local/$USER/kp-dataset"
[ -f "$D/rank_s2_nopop.json" ] || KP5_UPLOAD=0 bash "$here/kp5.sh" || exit 1
P0="$W/parity"; E="$P0/enveda-comp"; mkdir -p "$P0"
if [ ! -f "$E/truth.csv" ]; then
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -c "
import sys
from casmi26 import kagglenb
kagglenb.evalcomp(sys.argv[1], sys.argv[2], sys.argv[2] + '/splitk_assignment.parquet', sys.argv[3],
                  roles=tuple(sys.argv[4].split(',')), folds=(-1, 0, 1, 2, 3, 4), setting='c1', max_mols=int(sys.argv[5]))" \
    "$CASMI_MASTER/competition" "$SPL" "$E" "${PARITY_ROLES:-gold}" "${PARITY_N:-250}" || exit 1
fi
for f in code:kpcode fpcode:kpfp scorer:kpscorer; do mkdir -p "$P0/${f#*:}"; tar -xf "$D/${f%%:*}.tar" -C "$P0/${f#*:}"; done
# the dataset's code as Kaggle ran it, with today's kp_kaggle.py (same steps; it only adds --out / --test / --input)
cp "$here/kp_kaggle.py" "$P0/kpcode/kp_kaggle.py"
whl="$(ls "$D"/xgboost*.whl 2>/dev/null | head -1)"
[ -n "$whl" ] && [ ! -d "$P0/xgb/xgboost" ] && "$kenv/bin/pip" install -q --no-index --no-deps --target "$P0/xgb" "$whl"
roots=(/scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets /work/"$USER"/casmi-data/datasets)
inp="$(IFS=:; echo "${roots[*]}")"
export KAGGLE_IS_COMPETITION_RERUN=1 PYTHONPATH="$P0/xgb:$P0/kpcode:$CASMI_REPO/src"
if [ ! -f "$P0/out/variants/submission_pop_nott.csv" ]; then
  "$kenv/bin/python" "$P0/kpcode/kp_kaggle.py" --variant pop_nott --dataset "$D" --code "$P0/kpcode" --fpcode "$P0/kpfp" \
    --scorer "$P0/kpscorer" --work "$P0/work" --out "$P0/out" --test "$E/test.parquet" --input "$inp" 2>&1 | tee "$K/parity_run.log"
fi
[ -f "$P0/out/variants/submission_pop_nott.csv" ] || { echo "THE KAGGLE PATH FAILED: see $K/parity_run.log" >&2; exit 1; }
"$kenv/bin/python" "$here/kp_parity.py" --truth "$E/truth.csv" --kaggle "$P0/work" --variants "$P0/out/variants" --offline "$K" \
  --dataset "$D" 2>&1 | tee "$K/parity.log"
