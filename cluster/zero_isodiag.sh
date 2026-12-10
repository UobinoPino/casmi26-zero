#!/usr/bin/env bash
# Why the lists put the wrong candidate first (casmi26/zero/isodiag.py): every wrong first candidate next to the answer,
# as structures (what kind of isomer: position, substituent, skeleton, rings), as spectra (the query's intensity the
# fragments of each explain) and as votes (which column prefers which), with the lists casmi26.zero.errs makes (the
# same gate, the same evidence: mass 1, docs 0.2, np 1). No file of Phase 1 is written.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder, and for the
#          spectra the library's cache on the bench's node (ZRANK_CACHE, /scratch_local/$USER/zero-lib/cache)
#   gives  $CASMI_RESULTS/zero/isodiag[-NAME]/isodiag.txt (the lines), isodiag.json, isodiag_pairs.parquet
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_isodiag.sh --submit [--after JOBID]
# ZERRS_SIMS, ZERRS_GATE, ZERRS_PACK and ZEVID_DOCS as cluster/zero_errs.sh (the same lists).
# ZERRS_XDOCS=3: the lists as the kernel's step xdocs leaves them (results in isodiag-RUN-xd3).
# Without the cache the section spectrum is left out (the log says so).
# The lines to read: grep -hE "^ZISO|FAILED" $(ls -t $CASMI_RESULTS/logs/ziso.*.log | head -1)
#   or the file itself: $CASMI_RESULTS/zero/isodiag[-NAME]/isodiag.txt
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
  for v in ZENC_RUN ZERRS_SIMS ZERRS_GATE ZERRS_PACK ZEVID_DOCS ZERRS_XDOCS ZRANK_CACHE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name ziso --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_isodiag.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
xd="${ZERRS_XDOCS:-}"
[[ -z "$xd" || "$xd" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "ZISO FAILED: ZERRS_XDOCS is the lead T of the step xdocs, like 3, not $xd"; exit 2; }
O="$CASMI_RESULTS/zero/isodiag${run:+-$run}${xd:+-xd$xd}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
[ -s "$C/meta.json" ] || { echo "no cache in $C (not the bench's node?): the section spectrum is left out"; C=""; }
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
    *) echo "ZISO FAILED: ZERRS_SIMS takes glacier, iceberg, none or NAME=FILE:COLUMN, not $w"; exit 2 ;;
  esac
  [ -z "$f" ] || [ -s "$f" ] || { echo "ZISO FAILED: no $f for ${w%%=*} (cluster/zero_pubcol.sh writes it)"; exit 2; }
  sims+=(--sim "$w"); names="${names:+$names, }${w%%=*}"
done
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZISO FAILED: ZEVID_DOCS=$docs is not there"; exit 2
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
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZISO FAILED: ZERRS_GATE is constants or BY:STRENGTH, BY columns or rankers (rankers:1), not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_isodiag on $(hostname): $P cores, Phase 1 in $R, the spectra ${C:-NOT FOUND}, the documentation's table ${docs:-NOT FOUND (no docs)}, columns no ranker read: ${names:-none}, the gate: ${gate:-the constants of rank.json (no pack with a chain was found: ZERRS_GATE=rankers:1 for a chain)}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZISO FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZISO FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZISO FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZISO FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.isodiag --rank "$R" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${sims[@]+"${sims[@]}"} \
  ${docs:+--docs "$docs"} ${gate:+--gate "$gate"} ${xd:+--xdocs "$xd"} ${C:+--cache "$C"} || { echo "ZISO FAILED: the reading"; exit 1; }
echo "ZISO results: $O"
echo "[$(date -Is)] zero_isodiag done"
