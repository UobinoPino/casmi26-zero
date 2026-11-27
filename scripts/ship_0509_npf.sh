#!/usr/bin/env bash
# The 0.509 base (scripts/ship_base0509.sh) + the public NPF step: kozykappa's notebook "casmi 0509 vt plus npf c1 125",
# which differs from the public 0.509 notebook in two places only (scripts/nb_npf.py compares them):
#   NPF  a prior on the natural-product family (alkaloids, terpenoids, ...), from the family mix of the 250
#        enveda-np-examples against the natural-product table. Ranks 2-25, rank 1 never moves. After NPX, before E180X.
#        The cell is scripts/cells/npf_prior.py, kozykappa's, byte for byte. It reads no new dataset.
#   C1   the virtual tier's rank-1 margin, 1.5 -> 1.25.
# Public forks of this step show 0.511 and 0.512 in their titles; the top-100 line was 0.510 on 2026-11-25.
# The commit run is a fast commit: the NPF cell runs its self-test and a small family model, so its log must show
# "[npf] commit dry run ok: {... "gate_ok": true ...}". With "gate_ok": false the scoring run changes nothing through
# NPF (the cell fails closed), and what is scored is the margin alone.
#   bash scripts/ship_0509_npf.sh > kout-logs/casmi26-0509-npf.log 2>&1; tail -n 40 kout-logs/casmi26-0509-npf.log
#   NPF=0  the margin alone        C1=1.5  NPF alone        (each against 0.509)
#   SLUG, E180X=11, APPEND_CELL and "OLD=>NEW" arguments as in scripts/ship_base0509.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NPF="${NPF:-1}"; C1="${C1:-1.25}"
tag=""; what=""
if [ "$NPF" = 1 ]; then tag="npf"; what="NPF family prior on ranks 2-25"; fi
if [ "$C1" != "1.5" ]; then
  tag="${tag:+$tag-}c$(echo "$C1" | tr -d .)"; what="${what:+$what, }tier rank-1 margin 1.5 -> $C1"
fi
[ -n "$tag" ] || { echo "NPF=0 with C1=1.5 is the base itself: scripts/ship_base0509.sh"; exit 1; }
export SLUG="${SLUG:-casmi26-0509-$tag}"
nb="/tmp/$SLUG-npf.ipynb"
uv run python scripts/nb_npf.py --base "${BASE:-experiments/kaggle/nb/base_0509s.ipynb}" --out "$nb" --npf "$NPF" --c1 "$C1" \
  ${AGAINST:+--against "$AGAINST"} || exit 1
mkdir -p kout-logs
NB="$nb" MSG="${MSG:-0.509 base + $what (the public step by kozykappa)${E180X:+, E180X 1.1}}" bash scripts/ship_base0509.sh "$@"
rc=$?
echo "== NPF and the tier rule in the commit run"
grep -ho '\[npf\].\{0,1500\}' "kout-$SLUG"/*.log 2>/dev/null | sed -e 's/\\n.*$//' -e 's/\\"/"/g' | cut -c1-1100 | tail -n 3
grep -ho 'VT OVERLAY[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-260 | tail -n 2
exit "$rc"
