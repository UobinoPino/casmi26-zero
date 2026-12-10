#!/usr/bin/env bash
# The promotion of a candidate of PubChem over a first of the known structures, learned (casmi26/zero/promo.py): what
# would take the place of the kernel's step xdocs and its two thresholds set by hand. The job measures it on the lists of
# Phase 1 as zero_errs.sh makes them, out of fold by molecule, with every choice (the columns, the chance a promotion
# asks) made without the fold it is read on, and the hand rule through the same; then it writes one model on every fold.
# No file of Phase 1 is written, and no pack is touched.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder, the
#          documentation's table: docs2.parquet (cluster/zero_docs2.sh: with the names and the patents) when it is
#          there, else docs.parquet (the deposits and the articles alone: the log says which)
#   gives  $CASMI_RESULTS/zero/promo[-NAME]: promo_lines.txt (the lines), promo_measure.json, and promo.txt + promo.json
#          (the model and its setting) when a setting gains on the gold with the silver kept
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_promo.sh --submit [--after JOBID]
# The gate that merges the sets, as zero_errs.sh: ZERRS_GATE=rankers:1 | columns:0.5 | constants; left out: the chain the
# pack for Kaggle follows (gate.json of zero/pack-RUN, or of zero/pack-$ZERRS_PACK, e6s35 when that is left out too).
# ZEVID_DOCS=FILE names the documentation's table.
# The lines to read: grep -hE "^ZPROMO|FAILED" $(ls -t $CASMI_RESULTS/logs/zpromo.*.log | head -1)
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measure is queued there"; }
  for v in ZENC_RUN ZERRS_GATE ZERRS_PACK ZEVID_DOCS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zpromo --cpus 28 --mem 64 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_promo.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/promo${run:+-$run}"
P="${CASMI_CPUS:-16}"
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs2.parquet" "/scratch_local/$USER/zero-docs/docs2.parquet" \
           "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
fi
[ -n "$docs" ] && [ -s "$docs" ] || { echo "ZPROMO FAILED: no documentation table (${docs:-$CASMI_RESULTS/zero/docs/docs2.parquet}); ZEVID_DOCS names another"; exit 2; }
case "$docs" in *docs2.parquet) ;; *) echo "ZPROMO the table is $docs: the deposits and the articles alone (bash cluster/zero_docs2.sh --submit builds the one with the names and the patents)" ;; esac
gate="${ZERRS_GATE:-}"
if [ -z "$gate" ]; then                                    # the chain the pack for Kaggle follows
  for f in "$CASMI_RESULTS/zero/pack${run:+-$run}/gate.json" "$CASMI_RESULTS/zero/pack-${ZERRS_PACK:-e6s35}/gate.json"; do
    [ -s "$f" ] || continue
    gate="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s:%g" % (d["by"], float(d["strength"])))' "$f" 2>/dev/null)"
    [ -n "$gate" ] && { echo "the gate of $f: $gate"; break; }
  done
fi
[ "$gate" = "constants" ] && gate=""
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZPROMO FAILED: ZERRS_GATE is constants or BY:STRENGTH, BY columns or rankers (rankers:1), not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_promo on $(hostname): $P cores, Phase 1 in $R, the documentation's table $docs, the gate: ${gate:-the constants of rank.json}"
[ -s "$F/molecules.parquet" ] || { echo "ZPROMO FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZPROMO FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZPROMO FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZPROMO FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.promo --rank "$R" --folds "$F" --lanes "$B" --out "$O" --docs "$docs" --procs "$P" \
  ${gate:+--gate "$gate"} || { echo "ZPROMO FAILED: the measure"; exit 1; }
echo "ZPROMO results: $O"
echo "[$(date -Is)] zero_promo done"
