#!/usr/bin/env bash
# Everything the V16 honest cases tell (cluster/dg16_cases.sh): finished folds per case, each case's
# pooled scores per list and role, where the answers sit in the PubChem channel's 100-deep lists, and
# the calibration on V16's board points (calibration/leaderboard_dg16.csv; the library-hit share pinned
# at the probe's 0.024, its offline scores from E006's class-1 run when one exists).
#   bash cluster/submit.sh --name dg16rep --cpus 8 --mem 32 --hours 1 --no-stage --wait -- bash cluster/dg16_report.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
R="$CASMI_RESULTS/runs"; P="$R/dg16chk-full1ABDpc-gold-silver"
declare -A runs
for c in c2e c2 c2pe c2p; do
  list=$(ls -d "$P-$c"-f*/scores.csv 2>/dev/null | xargs -r -n1 dirname | paste -sd+)
  runs[$c]="$list"
  echo "$c: $(echo "$list" | tr + '\n' | grep -c . ) of 5 folds finished"
done
for c in c2e c2 c2pe c2p; do
  [ -n "${runs[$c]}" ] || continue
  echo; echo "== $c pooled (key lists)"
  uv run python -m casmi26.kagglenb pool $(echo "${runs[$c]}" | tr + ' ') 2>/dev/null \
    | grep -E "^ *list |^ *(submission|stage_base_tail|stage_engine2|stage_pubchem|stage_prefusion) " | cut -c1-140
done
echo; echo "== where the answer sits in the PubChem channel's list (share of molecules)"
uv run python - "${runs[c2e]}" "${runs[c2]}" "${runs[c2pe]}" "${runs[c2p]}" <<'PY'
import sys
from pathlib import Path
import pandas as pd
rows = []
for case, spec in zip(["c2e", "c2", "c2pe", "c2p"], sys.argv[1:]):
    if not spec:
        continue
    sc = pd.concat([pd.read_csv(Path(r) / "scores.csv") for r in spec.split("+")])
    d = sc[sc["list"] == "stage_pubchem"]
    for role, g in d.groupby("role"):
        r = g["rank"]
        rows.append({"case": case, "role": role, "molecules": len(g), "top1": (r == 1).mean(),
                     "top25": r.le(25).mean(), "26-50": r.between(26, 50).mean(), "51-100": r.between(51, 100).mean(),
                     "any": r.notna().mean(), "median_len": g["list_len"].median()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
PY
echo; echo "== calibration on V16's board points"
lib=$(ls -d "$R"/e006-gold-c1 "$R"/e006-gold-silver-c1 "$R"/e006*-c1 2>/dev/null | head -1)
args=(--case "both=${runs[c2e]}" --case "e1only=${runs[c2]}" --case "e2only=${runs[c2pe]}" --case "pc=${runs[c2p]}")
[ -n "$lib" ] && [ -f "$lib/scores.csv" ] && { args+=(--case "lib=$lib" --fix lib=0.024); echo "library-hit case from $lib (E006)"; }
uv run python -m casmi26.calibrate "${args[@]}" --leaderboard calibration/leaderboard_dg16.csv \
  --lists submission stage_base_tail stage_engine2 stage_pubchem stage_prefusion "stage_pubchem@26-50" "stage_pubchem@51-75" "stage_pubchem@76-100"
