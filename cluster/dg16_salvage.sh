# Sourced by cluster/dg16_cases.sh. salvage RUN: a run that finished on this node but whose results never
# reached /work (the copy hit the quota) is copied again (top-level files only) from this node's scratch
# and scored, instead of being rerun. Finished = its working folder holds submission.csv and
# e004_candidate_inputs.json and its log has no traceback. Returns 1 when there is nothing to salvage.
salvage() {
  local run="$1" root="$CASMI_NODE/runs/$1" out="$CASMI_RESULTS/runs/$1" log="$CASMI_RESULTS/logs/$2"
  [ -s "$root/working/submission.csv" ] && [ -s "$root/working/e004_candidate_inputs.json" ] || return 1
  [ -f "$log" ] && grep -q "Traceback" "$log" && return 1
  [ -f "$out/truth.csv" ] || return 1
  rsync -a --max-size=50m --include='merge_grid/' --include='merge_grid/**' --exclude='*/' "$root/working/" "$out/" || return 1
  cp "$root/prepare.json" "$out/" 2>/dev/null || true
  (cd "$CASMI_REPO" && uv run python -m casmi26.kagglenb score --run "$out" --truth "$out/truth.csv" --out "$out/scores.csv" > "$out/score_summary.txt") || return 1
  echo "[$(date -Is)] salvaged $run from this node's scratch"
}
