#!/usr/bin/env bash
# The isomers of a list put in order again after the ranker by a simulator's similarity (casmi26/zero/isosim.py): in
# every list, the candidates at the places 3-25 with the formula of the first are sorted again inside their places by
# -place + W x z (z of the similarity among them). A measurement on the files of Phase 1 (out of fold), on the list with
# the evidence the lists for Kaggle take (mass 1, docs 0.2, np 1): no list for Kaggle changes, no file of Phase 1 is
# written.
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder
#   gives  $CASMI_RESULTS/zero/isosim[-NAME][-COL]/isosim_lab.json; the log ends with the lines to read (ZISOSIM)
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_isosim.sh --submit [--after JOBID]
# The similarity: the column s of the table (our simulator S3, out of fold), unless
#   ZISOSIM_ROWS=file ZISOSIM_COL=name   the values of a file (mol, key14 or key, name), like GLACIER's:
#   ZISOSIM_ROWS=$CASMI_RESULTS/zero/pubcol-e6s3x/pub_rows.parquet ZISOSIM_COL=g   (cluster/zero_pubcol.sh writes it)
#   ZISOSIM_ALSO=s   a second simulator, a column of the table: each alone and the two together (GLACIER and S3)
# The lines to read: grep -hE "^ZISOSIM|FAILED" $(ls -t $CASMI_RESULTS/logs/zisosim.*.log | head -1)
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
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measurement is queued there"; }
  for v in ZENC_RUN ZISOSIM_ROWS ZISOSIM_COL ZISOSIM_ALSO ZEVID_DOCS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zisosim --cpus 28 --mem 64 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_isosim.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
col="${ZISOSIM_COL:-s}"; rows="${ZISOSIM_ROWS:-}"; also="${ZISOSIM_ALSO:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
O="$CASMI_RESULTS/zero/isosim${run:+-$run}-$col${also:++$also}"
P="${CASMI_CPUS:-16}"
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
elif [ ! -s "$docs" ]; then
  echo "ZISOSIM FAILED: ZEVID_DOCS=$docs is not there"; exit 2
fi
echo "[$(date -Is)] zero_isosim on $(hostname): $P cores, Phase 1 in $R, the similarity ${rows:+of $rows, }column $col${also:+ and the column $also of the table}, the documentation's table ${docs:-NOT FOUND (no docs)}, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZISOSIM FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZISOSIM FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZISOSIM FAILED: no bench in $B"; exit 2; }
[ -z "$rows" ] || [ -s "$rows" ] || { echo "ZISOSIM FAILED: ZISOSIM_ROWS=$rows is not there"; exit 2; }
zero_env || { echo "ZISOSIM FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.isosim lab --rank "$R" --folds "$F" --lanes "$B" --out "$O" --col "$col" ${rows:+--rows "$rows"} ${also:+--also "$also"} --procs "$P" \
  ${docs:+--docs "$docs"} || { echo "ZISOSIM FAILED: the lab"; exit 1; }
echo "ZISOSIM results: $O"
echo "[$(date -Is)] zero_isosim done"
