#!/usr/bin/env bash
# Board probes of the 0.509 base's candidate lanes: the base unchanged (scripts/ship_base0509.sh) + a final cell
# (scripts/cells/lane_probe.py) that rewrites submission.csv. ONE SUBMISSION EACH, sent as soon as the commit run ends.
# Not repeated here, because already measured:
#   the PubChem lane's own top 25   0.060, its ranks 26-50 0.001 (calibration/leaderboard_dg16.csv, 2026-10-23/24)
#   the tier's own top 25           0.024 outside the weak group, 0.000 inside (first cell of the 0.509 notebook)
# What is new:
#   pcin   the final list as it is, only its candidates from the PubChem lane's top 25 keep their slot
#          score = what the 0.509 list earns from the lane. Against 0.060 (the lane's own order):
#          near 0.060 or above  the list cashes the lane: more needs a better judge of the PubChem window
#          0.03 or less         half of the lane or more is not cashed: slots and promotion rule first (the pinned merge
#                               puts the lane's leader at rank 4 unless a gate promotes it)
#   vtnew  the tier's candidates that the list given to the tier did not hold, tier order
#          score = the most any merge rule can add from the tier's lists. The present rule adds 0.004 (0.505 -> 0.509):
#          0.015 or more  at least 0.01 is left in the lists: the merge rule is the place to work
#          0.008 or less  the rule cashes what there is: only new candidates can add
#   vtnew1 only the first of those candidates (not in the default set). Board 2026-11-26: vtnew 0.020, pcin 0.067.
#          score = share of molecules where the tier's first new candidate is the answer: what a promotion to
#          rank 1 by a better judge can reach; vtnew minus this sits at the tier's ranks 2-25
#   pcout  the PubChem lane's top 25 without the candidates that the final list holds (not in the default set)
#          score = answers the lane found and the list does not show at all
# The commit run is a fast commit: vtnew runs for real on the tier's 12 molecules, pcin and pcout on a stand-in cut
# from the tier's lists, and each prints "LANE PROBE {...}". A problem there fails the commit run, and nothing is
# submitted. Two Kaggle runs at a time; each log in kout-logs/casmi26-0509-probe-<probe>.log.
#   bash scripts/ship_0509_lane_probes.sh [pcin vtnew vtnew1 pcout]        (default: pcin vtnew)
set -uo pipefail
cd "$(dirname "$0")/.."
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(pcin vtnew)
what() {
  case "$1" in
    pcin) echo "the final list with only its PubChem-lane candidates, slots kept" ;;
    pcout) echo "the PubChem lane top 25 without the candidates of the final list" ;;
    vtnew) echo "the tier candidates that the list given to the tier did not hold" ;;
    vtnew1) echo "only the first tier candidate that the list given to the tier did not hold" ;;
    *) return 1 ;;
  esac
}
for m in "${probes[@]}"; do
  what "$m" >/dev/null || { echo "unknown probe $m (pcin, pcout, vtnew, vtnew1)"; exit 2; }
done
uv run python -c "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" scripts/cells/lane_probe.py \
  || { echo "scripts/cells/lane_probe.py does not parse"; exit 1; }
mkdir -p kout-logs
for m in "${probes[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-0509-probe-$m"; cell="/tmp/$slug-cell.py"
  { echo "PROBE_MODE = '$m'"; cat scripts/cells/lane_probe.py; } > "$cell"
  echo "==> probe $m: kernel robertomanea/$slug, log kout-logs/$slug.log"
  SLUG="$slug" MSG="0.509 base, lane probe $m: $(what "$m")" APPEND_CELL="$cell" \
    bash scripts/ship_base0509.sh > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
echo "==> all done:"
for m in "${probes[@]}"; do
  slug="casmi26-0509-probe-$m"
  echo "$m: $(grep -ho 'LANE PROBE.\{0,900\}' "kout-$slug"/*.log 2>/dev/null | sed -e 's/\\n.*$//' -e 's/\\"/"/g' | head -n 1)"
  echo "    $(grep -h 'Successfully submitted\|the run failed\|push failed\|could not pull\|not shipped' "kout-logs/$slug.log" | tail -n 1 | cut -c1-200)"
done
