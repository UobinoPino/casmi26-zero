#!/usr/bin/env bash
# The KP pipeline on the hidden test (experiments/kaggle/nb/kp.ipynb, cluster/kp_kaggle.py): one kernel and one
# submission per version. Every run writes all four versions; the argument picks the one submitted.
#   pop_nott     popularity features, no test-time step       pop_tt     + N-1c (the 0.492 notebook's test-time network)
#   nopop_nott   no popularity features, no test-time step    nopop_tt   + N-1c
#   bash scripts/ship_kp.sh pop_nott        (log kout-logs/casmi26-kp-<version>.log; kernel robertomanea/casmi26-kp-<version>)
# The commit run processes 40 molecules (a check); the scoring rerun processes all of them (about 2-3 hours).
set -uo pipefail
V="${1:?which version: pop_nott | pop_tt | nopop_nott | nopop_tt}"
case "$V" in pop_nott|pop_tt|nopop_nott|nopop_tt) ;; *) echo "unknown version $V"; exit 1 ;; esac
SRC="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"       # pulled for its metadata only (competition, GPU, image)
slug="casmi26-kp-${V//_/-}"
mkdir -p kout-logs
# our dataset must exist and be processed before a push: without it Kaggle drops it from the inputs and the run fails
if ! st="$(uv run kaggle datasets status robertomanea/casmi26-kp 2>&1)"; then
  printf 'Cannot check robertomanea/casmi26-kp status:\n%s\n' "$st" >&2
  exit 1
fi
files=""; page_args=(); previous_token=""
while :; do
  if ! page="$(uv run kaggle datasets files robertomanea/casmi26-kp --page-size 200 "${page_args[@]}" 2>&1)"; then
    printf 'Cannot list robertomanea/casmi26-kp files:\n%s\n' "$page" >&2
    exit 1
  fi
  files+=$'\n'"$page"
  token="$(printf '%s\n' "$page" | sed -n 's/^Next Page Token = //p' | tail -n 1)"
  [ -n "$token" ] || break
  [ "$token" != "$previous_token" ] || { echo "Kaggle repeated a file-list page token" >&2; exit 1; }
  previous_token="$token"; page_args=(--page-token "$token")
done
n=0
# Kaggle may unpack code.tar into code/ while processing the dataset.
for required in 'kp_manifest[.]json' '(code[.]tar|code/kp_kaggle[.]py)' 'rank_s2_nopop[.]json'; do
  if grep -qE "^[[:space:]]*$required[[:space:]]" <<< "$files"; then n=$((n + 1)); fi
done
if [ "$n" -lt 3 ] || ! grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st"; then
  echo "robertomanea/casmi26-kp is not ready (status: $st; key files listed: $n of 3)."
  echo "Run cluster/kp6.sh on the cluster (it uploads the dataset), wait until the status says ready, then run this again."
  exit 1
fi
DATASETS="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior robertomanea/casmi26-kp metric/rdkit-2026-3-3-wheel takumuhata/casmi26-extlib samartalwar/casmi-2026-spectral-library-massbankharmonized dmitriigluzdov/casmi26-natural-product-knowledge-table ahmedberatozer/casmi26-pubchem-tier" \
FORCE_GPU=1 bash scripts/adopt_file.sh "$SRC" "$slug" "KP one-ranker pipeline: $V" experiments/kaggle/nb/kp.ipynb \
  "KP_VARIANT = 'pop_nott'=>KP_VARIANT = '$V'" 2>&1 | tee "kout-logs/$slug.log"
ship_rc=${PIPESTATUS[0]}
[ "$ship_rc" -eq 0 ] || exit "$ship_rc"
echo "== $V"
grep -h "SUBMITTED\|ranked first\|KP done\|FAILED\|Traceback\|AssertionError" "kout-$slug"/*.log 2>/dev/null | tail -8 | cut -c1-300
