#!/usr/bin/env bash
# Way 2's base: our safe 0.487 copy + the public test-time molecular-network step N-1c, inserted before the
# external-library overlay (experiments/kaggle/nb/base_0492.ipynb). LAM = weight of the network term (reported on the
# public board: 0.25 -> 0.488, 0.35 -> 0.492, 0.50 -> 0.484). The commit run is the fast one: N-1c only prints its
# "[n1c] ..." line on the scoring rerun, which we cannot see; use SMOKE=1 to make the commit run process 12 molecules.
#   [LAM=0.35] [SMOKE=1] bash scripts/ship_base0492.sh > kout-logs/casmi26-base0492.log 2>&1; tail -n 30 kout-logs/casmi26-base0492.log
set -uo pipefail
LAM="${LAM:-0.35}"
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
SLUG="${SLUG:-casmi26-base0492$([ "$LAM" = 0.35 ] || echo "-l${LAM//./}")}"
edits=(); [ "$LAM" = 0.35 ] || edits+=("N1C_LAM, N1C_TAU = 0.35, 0.6=>N1C_LAM, N1C_TAU = $LAM, 0.6")
[ "${SMOKE:-0}" = 1 ] && edits+=("COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'")
NB=experiments/kaggle/nb/base_0492.ipynb SLUG="$SLUG" MSG="0.487 safe copy + N-1c molecular network (lambda $LAM)" \
  bash scripts/ship_base0487.sh "${edits[@]}"
grep -ho '\[n1c\][^\\"]*' "kout-$SLUG"/*.log 2>/dev/null | head -2
