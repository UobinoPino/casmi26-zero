#!/usr/bin/env bash
# Where the lists go wrong, by how much, and why (casmi26/zero/errs.py): a reading of the files of Phase 1, list by
# list and ranker by ranker, on the lists with the evidence the lists for Kaggle take (mass 1, docs 0.2, np 1). Every
# candidate is kept, so the answer's place is known past 25 too. No file of Phase 1 is written. The last section (stack)
# trains a small re-ranker of the merged first places out of fold: what a second stage over the merged list would pay.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder
#   gives  $CASMI_RESULTS/zero/errs[-NAME]/errs.txt (the lines), errs.json, errs_lists.parquet, errs_sets.parquet
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_errs.sh --submit [--after JOBID]
# Columns no ranker read, next to the table's own (as cluster/zero_isosim.sh names them):
#   ZERRS_SIMS="glacier iceberg"   glacier is the column g of zero/pubcol-RUN, iceberg the column g of zero/pubcol-RUN-ice;
#     a word NAME=FILE:COLUMN reads another file (mol, key14 or key, COLUMN). Left out: the two, where their files are
#     there. ZERRS_SIMS=none: the table's columns alone.
# The gate that merges the sets:
#   ZERRS_GATE=rankers:1 | columns:0.5 | ...   the chain of casmi26.zero.gate, fitted out of fold (BY:STRENGTH, as ZPACK_GATE)
#   ZERRS_GATE=constants                       the constants of rank.json
#   left out: the chain the pack for Kaggle follows (gate.json of zero/pack-RUN, or of zero/pack-$ZERRS_PACK, e6s35 when
#   that is left out too); the constants when no pack holds a chain. The first line of the log says which.
# A column of a file counts in the sets the file was asked for: where under 5% of a set's candidates have a value, the few
# that do are the answers themselves and the column is left empty there (the log says so).
# The lists as the kernel's step xdocs leaves them (--after xdocs, T 3 there): ZERRS_XDOCS=3 (results in errs-RUN-xd3).
# The lines to read: grep -hE "^ZERRS|FAILED" $(ls -t $CASMI_RESULTS/logs/zerrs.*.log | head -1)
#   or the file itself: $CASMI_RESULTS/zero/errs[-NAME]/errs.txt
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the reading is queued there"; }
  for v in ZENC_RUN ZERRS_SIMS ZERRS_GATE ZERRS_PACK ZEVID_DOCS ZERRS_XDOCS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zerrs --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_errs.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
xd="${ZERRS_XDOCS:-}"
[[ -z "$xd" || "$xd" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "ZERRS FAILED: ZERRS_XDOCS is the lead T of the step xdocs, like 3, not $xd"; exit 2; }
O="$CASMI_RESULTS/zero/errs${run:+-$run}${xd:+-xd$xd}"
P="${CASMI_CPUS:-16}"
words="${ZERRS_SIMS:-}"
if [ -z "$words" ]; then                                   # the public simulators' columns, where a job wrote them
  [ -s "$CASMI_RESULTS/zero/pubcol${run:+-$run}/pub_rows.parquet" ] && words="glacier"
  [ -s "$CASMI_RESULTS/zero/pubcol${run:+-$run}-ice/pub_rows.parquet" ] && words="${words:+$words }iceberg"
fi
[ "$words" = "none" ] && words=""
sims=(); names=""
for w in $words; do
  case "$w" in
    glacier) f="$CASMI_RESULTS/zero/pubcol${run:+-$run}/pub_rows.parquet"; w="glacier=$f:g" ;;
    iceberg) f="$CASMI_RESULTS/zero/pubcol${run:+-$run}-ice/pub_rows.parquet"; w="iceberg=$f:g" ;;
    *=table:*) f="" ;;
    *=*:*) f="${w#*=}"; f="${f%:*}" ;;
    *) echo "ZERRS FAILED: ZERRS_SIMS takes glacier, iceberg, none or NAME=FILE:COLUMN, not $w"; exit 2 ;;
  esac
  [ -z "$f" ] || [ -s "$f" ] || { echo "ZERRS FAILED: no $f for ${w%%=*} (cluster/zero_pubcol.sh writes it)"; exit 2; }
  sims+=(--sim "$w"); names="${names:+$names, }${w%%=*}"
done
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZERRS FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
gate="${ZERRS_GATE:-}"
if [ -z "$gate" ]; then                                    # the chain the pack for Kaggle follows
  for f in "$CASMI_RESULTS/zero/pack${run:+-$run}/gate.json" "$CASMI_RESULTS/zero/pack-${ZERRS_PACK:-e6s35}/gate.json"; do
    [ -s "$f" ] || continue
    gate="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s:%g" % (d["by"], float(d["strength"])))' "$f" 2>/dev/null)"
    [ -n "$gate" ] && { echo "the gate of $f: $gate"; break; }
  done
fi
[ "$gate" = "constants" ] && gate=""
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZERRS FAILED: ZERRS_GATE is constants or BY:STRENGTH, BY columns or rankers (rankers:1), not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_errs on $(hostname): $P cores, Phase 1 in $R, the documentation's table ${docs:-NOT FOUND (no docs)}, columns no ranker read: ${names:-none}, the gate: ${gate:-the constants of rank.json (no pack with a chain was found: ZERRS_GATE=rankers:1 for a chain)}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZERRS FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZERRS FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZERRS FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZERRS FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.errs --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${sims[@]+"${sims[@]}"} \
  ${docs:+--docs "$docs"} ${gate:+--gate "$gate"} ${xd:+--xdocs "$xd"} || { echo "ZERRS FAILED: the reading"; exit 1; }
echo "ZERRS results: $O"
echo "[$(date -Is)] zero_errs done"
