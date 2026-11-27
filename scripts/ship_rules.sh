#!/usr/bin/env bash
# Submit E006 with alternative PubChem merge rules (the offline grid: cluster/merge_grid.json,
# kagglenb grid), one private kernel and one submission per rule, two at a time (Kaggle's limit).
# Literal edits of E006's notebook, identical to what the grid replay set (the knobs are only read
# in the merge cell). Uses scripts/adopt_multi.sh (adopt.sh with several edits).
#   bash scripts/ship_rules.sh [RULE ...]     (default: the four below; logs in kout-logs/)
set -uo pipefail
SRC=canqiang/casmi26-e006-window-40-ice-fallback-true
source "$(dirname "$0")/merge_rules.sh"
rules=("$@"); [ ${#rules[@]} -gt 0 ] || rules=(promote_s2_pop0 pcfirst_all pcheavy_s4 promote_r0)
mkdir -p kout-logs
pids=()
for r in "${rules[@]}"; do
  [ -n "${EDITS[$r]:-}" ] || { echo "unknown rule $r"; exit 2; }
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done   # Kaggle: at most 2 GPU batch sessions at once
  IFS='|' read -r -a e <<< "${EDITS[$r]}"
  slug="casmi26-e006-rule-${r//_/-}"
  echo "==> $r: kernel robertomanea/$slug, log kout-logs/$slug.log"
  bash scripts/adopt_multi.sh "$SRC" "$slug" "E006 merge rule $r (${DESC[$r]})" "${e[@]}" > "kout-logs/$slug.log" 2>&1 &
  pids+=($!); sleep 20     # one push at a time
done
for p in "${pids[@]}"; do wait "$p"; done
echo "==> all done; submissions:"; for r in "${rules[@]}"; do slug="casmi26-e006-rule-${r//_/-}"; echo "$r: $(tail -n 1 kout-logs/$slug.log)"; done
