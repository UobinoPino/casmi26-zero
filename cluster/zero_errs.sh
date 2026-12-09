#!/usr/bin/env bash
# Where the lists go wrong, by how much, and why (casmi26/zero/errs.py): a reading of the files of Phase 1, list by
# list and ranker by ranker, on the lists with the evidence the lists for Kaggle take (mass 1, docs 0.2, np 1). Every
# candidate is kept, so the answer's place is known past 25 too. Nothing is trained, no file of Phase 1 is written.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder
#   gives  $CASMI_RESULTS/zero/errs[-NAME]/errs.txt (the lines), errs.json, errs_lists.parquet, errs_sets.parquet
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_errs.sh --submit [--after JOBID]
# Columns no ranker read, next to the table's own (as cluster/zero_isosim.sh names them):
#   ZERRS_SIMS="glacier iceberg"   glacier is the column g of zero/pubcol-RUN, iceberg the column g of zero/pubcol-RUN-ice;
#     a word NAME=FILE:COLUMN reads another file (mol, key14 or key, COLUMN). Left out: the two, where their files are
#     there. ZERRS_SIMS=none: the table's columns alone.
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
  for v in ZENC_RUN ZERRS_SIMS ZEVID_DOCS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zerrs --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_errs.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/errs${run:+-$run}"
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
echo "[$(date -Is)] zero_errs on $(hostname): $P cores, Phase 1 in $R, the documentation's table ${docs:-NOT FOUND (no docs)}, columns no ranker read: ${names:-none}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZERRS FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZERRS FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZERRS FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZERRS FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.errs --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${sims[@]+"${sims[@]}"} \
  ${docs:+--docs "$docs"} || { echo "ZERRS FAILED: the reading"; exit 1; }
echo "ZERRS results: $O"
echo "[$(date -Is)] zero_errs done"
