#!/usr/bin/env bash
# The second stage (casmi26/zero/stack.py): one small re-ranker of the finished list's first 25 places, fitted on the
# bench's lists out of fold. The job measures it (every bonus, on every list and on the lists the library does not
# recognise; gains and costs apart, and as September paid them), writes the setting that pays most and one model on every
# list, and puts the two files in the run's pack, where the kernel's step stack (--after stack) finds them.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder
#   gives  $CASMI_RESULTS/zero/stack[-NAME]/stack.txt and stack.json; copies of them in zero/pack[-NAME] when that pack is
#          of the same Phase 1
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s35 bash cluster/zero_stack.sh --submit [--after JOBID]
# ZSTACK_GATE=rankers:1 | columns:0.5 | constants   the gate that merges the sets; left out: the chain of the pack's gate.json
# ZSTACK_SET=list|ranker|chance|docs   the set of columns to write (casmi26.zero.stack.SETS); left out: the one of list,
#                     ranker and docs that gains the most gold without losing silver. Every set is measured and printed
# ZSTACK_FOR=name     the pack the files go to (zero/pack-name); left out: the run's own. A pack of another Phase 1 takes
#                     them only with ZSTACK_ANY=1 (the kernel then orders that pack's lists with this run's model)
# ZSTACK_UPLOAD=1     uploads the pack again, with the two files (cluster/upload_models.sh, as cluster/zero_pack.sh does)
# The lines to read: grep -hE "^ZSTACK|FAILED" $(ls -t $CASMI_RESULTS/logs/zstack.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node=""
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the fit is queued there"; }
  for v in ZENC_RUN ZSTACK_GATE ZSTACK_SET ZSTACK_FOR ZSTACK_ANY ZSTACK_UPLOAD ZEVID_DOCS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zstack --cpus 28 --mem 64 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_stack.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/stack${run:+-$run}"
to="${ZSTACK_FOR:-$run}"; K="$CASMI_RESULTS/zero/pack${to:+-$to}"; slug="casmi26-zero${to:+-$to}"
P="${CASMI_CPUS:-16}"
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZSTACK FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
gate="${ZSTACK_GATE:-}"
if [ -z "$gate" ]; then                                    # the chain the pack for Kaggle follows
  for f in "$K/gate.json" "$CASMI_RESULTS/zero/pack${run:+-$run}/gate.json"; do
    [ -s "$f" ] || continue
    gate="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s:%g" % (d["by"], float(d["strength"])))' "$f" 2>/dev/null)"
    [ -n "$gate" ] && { echo "the gate of $f: $gate"; break; }
  done
fi
[ "$gate" = "constants" ] && gate=""
case "${ZSTACK_SET:-}" in ""|list|ranker|chance|docs) ;; *) echo "ZSTACK FAILED: ZSTACK_SET is list, ranker, chance or docs, not '$ZSTACK_SET'"; exit 2 ;; esac
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZSTACK FAILED: ZSTACK_GATE is constants or BY:STRENGTH, BY columns or rankers (rankers:1), not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_stack on $(hostname): $P cores, Phase 1 in $R, the documentation's table ${docs:-NOT FOUND (no docs)}, the gate: ${gate:-the constants of rank.json}, results $O, the pack $K"
[ -s "$F/molecules.parquet" ] || { echo "ZSTACK FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZSTACK FAILED: no Phase 1 in $R (table.parquet, oof.parquet, rank.json). The runs that have one: $(ls -d "$CASMI_RESULTS"/zero/rank*/ 2>/dev/null | while read -r d; do [ -s "$d/table.parquet" ] && basename "$d"; done | tr '\n' ' ')"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZSTACK FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZSTACK FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.stack --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${docs:+--docs "$docs"} ${gate:+--gate "$gate"} \
  ${ZSTACK_SET:+--set "$ZSTACK_SET"} $([ "${ZSTACK_ANY:-0}" = 1 ] && echo --any-phase1) || { echo "ZSTACK FAILED: the fit"; exit 1; }
[ -s "$O/stack.txt" ] && [ -s "$O/stack.json" ] || { echo "ZSTACK FAILED: the fit wrote no model in $O"; exit 1; }

# ---- into the pack, when it is of this Phase 1 (or ZSTACK_ANY=1 says another may take it)
if [ ! -s "$K/rank.json" ]; then
  echo "ZSTACK the model waits in $O: no pack in $K (cluster/zero_pack.sh makes it; ZSTACK_FOR=name names another)"
  echo "[$(date -Is)] zero_stack done"; exit 0
fi
same="$("$ZPY" -c '
import json, sys
from casmi26.zero import gate
print(int(gate.mark(json.load(open(sys.argv[1]))) == gate.mark(json.load(open(sys.argv[2])))))' "$R/rank.json" "$K/rank.json" 2>/dev/null)"
if [ "$same" != 1 ] && [ "${ZSTACK_ANY:-0}" != 1 ]; then
  echo "ZSTACK the model waits in $O: the pack $K is of another Phase 1 than $R. Fit on the pack's own run (ZENC_RUN=${to:-NAME}), or ZSTACK_ANY=1 to let that pack take this model"
  echo "[$(date -Is)] zero_stack done"; exit 0
fi
for f in stack.txt stack.json; do cp "$O/$f" "$K/$f.tmp" && mv "$K/$f.tmp" "$K/$f" || { echo "ZSTACK FAILED: could not write $K/$f"; exit 1; }; done
echo "ZSTACK in the pack: $K/stack.txt and stack.json$([ "$same" = 1 ] || echo " (the pack is of another Phase 1: ZSTACK_ANY=1)")"
if [ "${ZSTACK_UPLOAD:-0}" != 1 ]; then
  echo "ZSTACK not uploaded (ZSTACK_UPLOAD=1 uploads the pack $slug again with the two files)"
  echo "[$(date -Is)] zero_stack done"; exit 0
fi
owner="${KAGGLE_USERNAME:-$("$ZPY" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZSTACK FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the pack waits in $K"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$K" > "$O/upload.log" 2>&1
rc=$?; tail -3 "$O/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$O/upload.log" || { tail -15 "$O/upload.log" | sed -E "s#$owner#OWNER#g"; echo "ZSTACK FAILED: the upload of $slug (whole output in $O/upload.log); the pack waits in $K"; exit 1; }
echo "ZSTACK uploaded: $slug (ready). On the laptop: bash scripts/ship_zero.sh ... --after stack,fr325"
echo "[$(date -Is)] zero_stack done"
