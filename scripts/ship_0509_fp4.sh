#!/usr/bin/env bash
# The 0.509 base (scripts/ship_base0509.sh) + FP4: our fingerprint model (the `all` pair, dataset robertomanea/casmi26-fpall
# made by cluster/fpall_pack.sh) as a fourth voice of the PubChem channel. scripts/nb_fp4.py edits a copy of the base:
# the pinned pipeline's PubChem cell (hash recomputed) and one cell before the run cell (scripts/cells/fp4_voice.py).
# The PubChem-only candidates are ordered by z(public three models) + W * z(ours); the gate quantities stay the public
# models'; our own first N1 structures of the mass window join the public shortlist of 5000. Nothing else changes.
# The commit run is a fast commit: the cell predicts for the 12 molecules of the smoke subset, so its log must show
# "FP4 logits {'molecules': 12, ...}". In the scoring run a failure of the prediction, or a channel that ran without
# the voice, stops the notebook on purpose (no silent copy of the base).
#   bash scripts/ship_0509_fp4.sh > kout-logs/casmi26-0509-fp4.log 2>&1; tail -n 40 kout-logs/casmi26-0509-fp4.log
#   W=0.5 (1.0: equal voices: kernel ...-w10)   N1=1000 (0: the public shortlist alone: kernel ...-n0)
#   SMOKE=1  the commit run is the smoke run (every stage on 12 visible molecules, about half an hour more): its log
#            then also shows "FP4 audit {...}" from the real channel before the scoring run starts
#   SLUG, E180X=11, APPEND_CELL and "OLD=>NEW" arguments as in scripts/ship_base0509.sh
set -uo pipefail
cd "$(dirname "$0")/.."
W="${W:-0.5}"; N1="${N1:-1000}"
tag="w$(echo "$W" | tr -d .)"; [ "$N1" = 1000 ] || tag="$tag-n$N1"
export SLUG="${SLUG:-casmi26-0509-fp4-$tag}"
nb="/tmp/$SLUG-fp4.ipynb"
st="$(uv run kaggle datasets status robertomanea/casmi26-fpall 2>&1)"
grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "robertomanea/casmi26-fpall is not ready (status: $st): cluster/fpall_pack.sh uploads it"; exit 1; }
uv run python scripts/nb_fp4.py --base "${BASE:-experiments/kaggle/nb/base_0509s.ipynb}" --out "$nb" --w "$W" --n1 "$N1" || exit 1
mkdir -p kout-logs
edits=(); [ "${SMOKE:-0}" = 1 ] && edits+=("COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'")
NB="$nb" ADD_DATASETS="robertomanea/casmi26-fpall" \
  MSG="${MSG:-0.509 base + FP4: our fingerprint model in the PubChem channel, weight $W, extra shortlist $N1${E180X:+, E180X 1.1}}" \
  bash scripts/ship_base0509.sh ${edits[@]+"${edits[@]}"} "$@"
rc=$?
echo "== FP4 in the commit run"
grep -ho 'FP4[^"\\]*\|fp4 [^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-260 | tail -n 8
exit "$rc"
