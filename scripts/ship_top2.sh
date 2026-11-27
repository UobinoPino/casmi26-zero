#!/usr/bin/env bash
# The 0.487 base + the top-2 swap by ICEBERG and GLACIER (scripts/cells/top2_swap.py), with the rule fitted offline
# (cluster/k2_top2.py --fit-rule -> src/casmi26/top2_rule.json). One kernel and one submission per threshold on
# P(answer is second); two Kaggle runs at a time. The commit run is the smoke run (12 molecules, every stage), so
# the swap cell really runs there: its "TOP2 threshold ..." line must show pairs scored (not "TOP2 skipped").
#   bash scripts/ship_top2.sh 0.6 0.4 0.25 0.1        (default: 0.8; logs kout-logs/casmi26-top2-t<T>.log)
set -uo pipefail
R=src/casmi26/top2_rule.json
[ -s "$R" ] || { echo "missing $R (fit it on the cluster, then copy it here)"; exit 1; }
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
ts=("$@"); [ ${#ts[@]} -gt 0 ] || ts=(0.8)
mkdir -p kout-logs
for T in "${ts[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-top2s-t${T//./}"; cell="/tmp/$slug-cell.py"
  { echo "TOP2_RULE = $(python3 -c "import json; print(repr(json.load(open('$R'))))")"; echo "TOP2_T = $T"; cat scripts/cells/top2_swap.py; } > "$cell"
  echo "==> threshold $T: kernel robertomanea/$slug, log kout-logs/$slug.log"
  SLUG="$slug" MSG="0.487 base + top-2 swap by ICEBERG and GLACIER (P >= $T)" APPEND_CELL="$cell" \
    bash scripts/ship_base0487.sh "COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'" > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
for T in "${ts[@]}"; do slug="casmi26-top2s-t${T//./}"; echo "$T: $(grep -ho 'TOP2 [^"\\]*' "kout-$slug"/*.log 2>/dev/null | head -1) | $(tail -n 1 "kout-logs/$slug.log")"; done
