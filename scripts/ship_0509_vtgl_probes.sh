#!/usr/bin/env bash
# Board probes of GLACIER as the judge of the virtual tier's candidates: the 0.509 base unchanged
# (scripts/ship_base0509.sh) + a final cell (scripts/cells/vtgl_probe.py) that scores the tier's new candidates with
# GLACIER, as the pinned pipeline scores its own lists, and rewrites submission.csv. ONE SUBMISSION EACH, sent as soon
# as the commit run ends. To compare with (board, 2026-11-26): vtnew 0.020, the same candidates in the tier's own
# order, and vtnew1, only the first of them.
#   vtgl   the tier's new candidates in GLACIER's order, top 25
#          above 0.020  GLACIER orders them better than the fingerprint model: it becomes the tier's merge rule
#          0.020 or below  the judge adds nothing on these candidates: the merge rule stays as it is
#   vtgl1  only the first of GLACIER's order: against vtnew1, the share of molecules a promotion to rank 1 can win
#   vtglf  the tier's order and GLACIER's fused by rank (not in the default set)
#   0.000  on any of them: GLACIER did not run in the scoring run (crash or no time); it is not a result
# The commit run is a fast commit: the tier runs on 12 molecules with 50 candidates each and GLACIER scores them for
# real (the cell builds the simulator site itself there). It prints "VTGL PROBE {...}" with the time GLACIER would
# need on 400 molecules; a problem fails the commit run, and nothing is submitted.
# Before launching: no other Kaggle GPU session open (a push refused for the GPU limit still creates a version, and
# the retry then submits nothing: 2026-11-26, vtnew1).
#   bash scripts/ship_0509_vtgl_probes.sh [vtgl vtgl1 vtglf]        (default: vtgl vtgl1)
set -uo pipefail
cd "$(dirname "$0")/.."
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(vtgl vtgl1)
what() {
  case "$1" in
    vtgl) echo "the tier candidates new to the list, in GLACIER order" ;;
    vtgl1) echo "only the first tier candidate new to the list, by GLACIER" ;;
    vtglf) echo "the tier candidates new to the list, tier rank + GLACIER rank" ;;
    *) return 1 ;;
  esac
}
for m in "${probes[@]}"; do
  what "$m" >/dev/null || { echo "unknown probe $m (vtgl, vtgl1, vtglf)"; exit 2; }
done
uv run python -c "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" scripts/cells/vtgl_probe.py \
  || { echo "scripts/cells/vtgl_probe.py does not parse"; exit 1; }
mkdir -p kout-logs
for m in "${probes[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-0509-probe-$m"; cell="/tmp/$slug-cell.py"
  { echo "PROBE_MODE = '$m'"; cat scripts/cells/vtgl_probe.py; } > "$cell"
  echo "==> probe $m: kernel robertomanea/$slug, log kout-logs/$slug.log"
  SLUG="$slug" MSG="0.509 base, tier probe $m: $(what "$m")" APPEND_CELL="$cell" \
    bash scripts/ship_base0509.sh > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
echo "==> all done:"
for m in "${probes[@]}"; do
  slug="casmi26-0509-probe-$m"
  echo "$m: $(grep -ho 'VTGL PROBE.\{0,1100\}' "kout-$slug"/*.log 2>/dev/null | sed -e 's/\\n.*$//' -e 's/\\"/"/g' | head -n 1)"
  echo "    $(grep -h 'Successfully submitted\|the run failed\|push failed\|could not pull\|not shipped' "kout-logs/$slug.log" | tail -n 1 | cut -c1-200)"
done
