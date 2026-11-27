#!/usr/bin/env bash
# The 0.509 base (scripts/ship_base0509.sh) + our fingerprint model (the `all` pair, dataset robertomanea/casmi26-fpall)
# as a further voice of the VIRTUAL TIER, the layer that proposes structures no database holds (class 3).
# scripts/nb_fp4.py --tier 1 edits a copy of the base: the tier cell's vt_core.py / vt_runner.py and one cell before the
# run cell (scripts/cells/fp4_voice.py). Every derivative of the mass window is scored by our model as well; the tier's
# fingerprint score becomes z(public three models) + TW * z(ours), both z over the window, for the candidates and for
# the pipeline's own answers alike. Route prior, spectrum scorers and merge rule are the published ones.
# CHANNEL=0 (default): the PubChem channel and the pinned pipeline stay the published ones, byte for byte, so the score
# against 0.509 is the tier voice alone. CHANNEL=1: the PubChem-channel voice of scripts/ship_0509_fp4.sh as well.
# The commit run is a fast commit; the tier cell still runs on 12 visible molecules, so its log must show
# "FP4 tier voice: ..", "FP4 tier applied N of 12" and "FP4 tier audit {...}". In the scoring run a tier that failed
# or ran without the voice stops the notebook on purpose (no silent copy of the base).
#   bash scripts/ship_0509_fp4t.sh > kout-logs/casmi26-0509-fp4t.log 2>&1; tail -n 40 kout-logs/casmi26-0509-fp4t.log
#   TW=0.5 (weight in the tier)   CHANNEL=1 with W=0.5 N1=1000 (weight and extra shortlist in the PubChem channel)
#   SLUG, E180X=11, APPEND_CELL and "OLD=>NEW" arguments as in scripts/ship_base0509.sh
set -uo pipefail
cd "$(dirname "$0")/.."
TW="${TW:-0.5}"; CHANNEL="${CHANNEL:-0}"; W="${W:-0.5}"; N1="${N1:-1000}"
if [ "$CHANNEL" = 1 ]; then
  tag="fp4ct-w$(echo "$W" | tr -d .)-t$(echo "$TW" | tr -d .)"; [ "$N1" = 1000 ] || tag="$tag-n$N1"
  what="our fingerprint model in the PubChem channel (weight $W, extra shortlist $N1) and in the virtual tier (weight $TW)"
else
  tag="fp4t-t$(echo "$TW" | tr -d .)"
  what="our fingerprint model in the virtual tier, weight $TW (PubChem channel as published)"
fi
export SLUG="${SLUG:-casmi26-0509-$tag}"
nb="/tmp/$SLUG-fp4.ipynb"
st="$(uv run kaggle datasets status robertomanea/casmi26-fpall 2>&1)"
grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "robertomanea/casmi26-fpall is not ready (status: $st): cluster/fpall_pack.sh uploads it"; exit 1; }
uv run python scripts/nb_fp4.py --base "${BASE:-experiments/kaggle/nb/base_0509s.ipynb}" --out "$nb" --channel "$CHANNEL" --tier 1 \
  --tw "$TW" --w "$W" --n1 "$N1" || exit 1
mkdir -p kout-logs
NB="$nb" ADD_DATASETS="robertomanea/casmi26-fpall" MSG="${MSG:-0.509 base + $what${E180X:+, E180X 1.1}}" \
  bash scripts/ship_base0509.sh "$@"
rc=$?
echo "== FP4 in the commit run"
grep -ho 'FP4[^"\\]*\|fp4 [^"\\]*\|VT OVERLAY[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-300 | tail -n 10
exit "$rc"
