#!/usr/bin/env bash
# Submit E006 with its PubChem channel using an FPNet-2 variant (the private dataset
# robertomanea/casmi26-fpn2-<VARIANT>, uploaded by cluster/fpnet2_job.sh): the channel gets that
# dataset's code folder (Ahmed's casmi package + our fpnet override) and its fpnet_*.pt models (one
# or more: the channel averages them; E006 asserted exactly two). Optionally with a merge rule of
# scripts/merge_rules.sh. Nothing else in E006 changes. Uses scripts/adopt_multi.sh.
#   bash scripts/ship_fpn2.sh VARIANT [RULE]
set -euo pipefail
v="$1" rule="${2:-}"
source "$(dirname "$0")/merge_rules.sh"
edits=("'/kaggle/working/pc_runner.py', V3CODE, V3MOD,=>'/kaggle/working/pc_runner.py', os.path.dirname(os.path.dirname(find('casmi26-fpn2-$v/**/casmi/fpnet_base.py'))), os.path.dirname(find('casmi26-fpn2-$v/**/fpnet_0.pt')),"
       "assert len(models) == 2, models=>assert len(models) >= 1, models")
slug="casmi26-e006-fpn2-$v" msg="E006, PubChem channel FPNet-2 $v"
if [ -n "$rule" ]; then
  [ -n "${EDITS[$rule]:-}" ] || { echo "unknown rule $rule"; exit 2; }
  IFS='|' read -r -a e <<< "${EDITS[$rule]}"
  edits+=("${e[@]}"); slug="$slug-${rule//_/-}"; msg="$msg, merge rule $rule"
fi
ADD_DATASETS="robertomanea/casmi26-fpn2-$v" bash scripts/adopt_multi.sh canqiang/casmi26-e006-window-40-ice-fallback-true \
  "$slug" "$msg" "${edits[@]}"
