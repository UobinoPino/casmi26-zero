#!/usr/bin/env bash
# A store of predicted spectra (cluster/zero_pub.sh) uploaded as the private Kaggle dataset the step iso of the kernel
# reads (scripts/ship_zero.sh --after ...,iso --iso glacier|iceberg|...): GLACIER's store ($CASMI_RESULTS/zero/pub) as
# casmi26-zero-glacier, ICEBERG's ($CASMI_RESULTS/zero/iceberg) as casmi26-zero-iceberg. Only the store's five files go
# (pub.json, pub_keys.parquet, pub_off.npy, pub_mz.npy, pub_it.npy), not the checkpoints nor the work folders.
# On Kaggle the hidden test's candidates are not known in advance: a store helps a list only for the structures it
# holds. GLACIER's holds every known structure (about 720 thousand); ICEBERG's, made for the bench, holds only the
# bench's isomers until zero_pub.sh predicts the same list as GLACIER's:
#   ZPUB_MODEL=iceberg ZPUB_STRUCTS=$CASMI_RESULTS/zero/pub/structs.tsv bash cluster/zero_pub.sh --submit
# From the login node (every option after --submit goes to submit.sh):
#   ZSIMUP=glacier bash cluster/zero_simup.sh --submit        (or ZSIMUP=iceberg)
# The lines to read: grep -hE "^ZSIMUP" $(ls -t $CASMI_RESULTS/logs/zsimup.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=(); for v in ZSIMUP ZSIMUP_STORE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zsimup --cpus 4 --mem 16 --hours 2 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_simup.sh
fi

cd "$CASMI_REPO"
name="${ZSIMUP:-}"
case "$name" in
  glacier) S="${ZSIMUP_STORE:-$CASMI_RESULTS/zero/pub}" ;;
  iceberg) S="${ZSIMUP_STORE:-$CASMI_RESULTS/zero/iceberg}" ;;
  *) echo "ZSIMUP FAILED: ZSIMUP is glacier or iceberg, not '$name'"; exit 2 ;;
esac
slug="casmi26-zero-$name"
echo "[$(date -Is)] zero_simup on $(hostname): the store $S as $slug"
files=(pub.json pub_keys.parquet pub_off.npy pub_mz.npy pub_it.npy)
for f in "${files[@]}"; do [ -s "$S/$f" ] || { echo "ZSIMUP FAILED: no $S/$f: cluster/zero_pub.sh makes the store"; exit 2; }; done
n="$(python3 -c "import json,sys; i=json.load(open(sys.argv[1])); print(i.get('structures') or i.get('stored') or '')" "$S/pub.json" 2>/dev/null)"
du -ch "${files[@]/#/$S/}" | tail -1
echo "ZSIMUP the store holds ${n:-an unknown number of} structures"
if [ -n "$n" ] && [ "$n" -lt 500000 ] 2>/dev/null; then
  echo "ZSIMUP WARNING: $n structures only: on the hidden test most candidates will have no value (see the head of this script)"
fi
X="$CASMI_RESULTS/zero/simup-$name"; mkdir -p "$X"
owner="${KAGGLE_USERNAME:-$(python3 -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZSIMUP FAILED: no Kaggle account found"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "${files[@]/#/$S/}" > "$X/upload.log" 2>&1
rc=$?; tail -3 "$X/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$X/upload.log" || { tail -15 "$X/upload.log"; echo "ZSIMUP FAILED: the upload of $slug (whole output in $X/upload.log)"; exit 1; }
echo "ZSIMUP uploaded: $slug (ready)"
echo "[$(date -Is)] zero_simup done"
