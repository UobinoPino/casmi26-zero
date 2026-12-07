#!/usr/bin/env bash
# The evidence table and the rankers again, with the pieces' evidence read against the query's other candidates
# (casmi26.zero.table FEAS, the group `feas`: frag_top, which no ranker read, the spread of frag_one, frag_top and
# frag_cut over the set, the explained share's distance from the best of the set and the log of its place).
# The pieces are NOT cut again: their rows are the ones cluster/zero_rank.sh already wrote, and the new columns are
# arithmetic on them. So this job needs no GPU and no database, and it may run while the GPUs train something else.
# The folder the packs read is never touched: everything goes to a folder of its own.
#   needs  $CASMI_RESULTS/zero/rank[-RUN]: lib_rows.parquet and frag_rows.parquet (cluster/zero_rank.sh wrote them),
#          the split (cluster/zero_prep.sh) and the lanes of the bench (cluster/zero_bench.sh)
#   gives  $CASMI_RESULTS/zero/rank[-RUN]-feas: table.parquet, rank.json, lists_rank.parquet, oof.parquet and the
#          models; the log ends with the lines to read (ZTABLE, ZRANK)
# The two lines to compare in the log:
#   ZRANK ranker K and P              the rankers with the new columns
#   ZRANK ranker without feas         the same rankers without them, every other column the same
# and, next to them, `ZRANK ranker without the pieces`, which leaves out both groups of the pieces' evidence.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_feas.sh --submit [--after JOBID]
# ZENC_RUN=name says which lanes to read (zero/bench-name) and, with no ZFEAS_FROM, which pieces (zero/rank-name);
# ZFEAS_FROM=DIR reads the pieces of DIR instead, and writes beside it. A folder of a run that compared simulators or
# judges (cluster/zero_rank.sh ZRANK_SIMS, ZRANK_JUDGES) holds one column per simulator and per judge: the job takes
# the only one where there is one, and otherwise asks for ZFEAS_SIMS="NAME ..." and ZFEAS_JUDGE=NAME, the choice whose
# folder the pack reads (the ending of a choice's folder, a+b being the mean of two simulators, NAME after an @ the judge).
# ZFEAS_TAG=name changes the ending (default feas); ZRANK_ARGS="--rounds 300" goes to casmi26.zero.rank;
# ZFEAS_HOURS the job's wall time (default 4); ZRANK_LANE4=0 leaves the derivatives out, ZRANK_LANE5=NAME puts the
# writings of the generator zero/gen-NAME in the set D as cluster/zero_rank.sh does (it needs lane 4).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZENC_RUN ZFEAS_FROM ZFEAS_TAG ZFEAS_SIMS ZFEAS_JUDGE ZRANK_ARGS ZRANK_LANE4 ZRANK_LANE5 ZRANK_CACHE; do
    [ -n "${!v:-}" ] && keep+=("$v=${!v}")
  done
  run="${ZENC_RUN:-}"
  src="${ZFEAS_FROM:-$CASMI_RESULTS/zero/rank${run:+-$run}}"
  for f in lib_rows.parquet frag_rows.parquet; do   # what is not there stops here, not in the queue
    [ -s "$src/$f" ] || { echo "ZFEAS FAILED: no $f in $src (cluster/zero_rank.sh writes it; ZFEAS_FROM names another folder)"; exit 2; }
  done
  if [ -n "${ZRANK_LANE5:-}" ]; then
    f="$CASMI_RESULTS/zero/gen-$ZRANK_LANE5/lane5/lane5_rows.parquet"
    [ -s "$f" ] || { echo "ZFEAS FAILED: ZRANK_LANE5 names the generator $ZRANK_LANE5 and there is no $f (python -m casmi26.zero.lane5 rows)"; exit 2; }
  fi
  exec bash "$here/submit.sh" --name zfeas --cpus 28 --mem 48 --hours "${ZFEAS_HOURS:-4}" --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_feas.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"
SRC="${ZFEAS_FROM:-$CASMI_RESULTS/zero/rank${run:+-$run}}"
OUT="$SRC-${ZFEAS_TAG:-feas}"
L="$CASMI_RESULTS/zero/lane4-table${run:+-$run}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$OUT" "$C"
echo "[$(date -Is)] zero_feas on $(hostname): $P cores, the pieces of $SRC, lanes $B, results $OUT"
[ -s "$comp/train.parquet" ] || { echo "ZFEAS FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZFEAS FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$B/lane_rows.parquet" ] && [ -s "$B/reach.csv" ] || { echo "ZFEAS FAILED: no lanes in $B: the bench did not finish"; exit 2; }
for f in lib_rows.parquet frag_rows.parquet; do
  [ -s "$SRC/$f" ] || { echo "ZFEAS FAILED: no $f in $SRC (cluster/zero_rank.sh writes it)"; exit 2; }
done
zero_env || { echo "ZFEAS FAILED: the environment could not be built on $(hostname)"; exit 1; }
"$ZPY" -c 'import sys
import pyarrow.parquet as pq
from casmi26.zero import frag
have = set(pq.read_schema(sys.argv[1]).names)
miss = [c for c in (*frag.COLUMNS, "cand_mass") if c not in have]
sys.exit(f"the pieces rows hold no {miss}: they were written by an older casmi26.zero.frag" if miss else 0)' "$SRC/frag_rows.parquet" \
  || { echo "ZFEAS FAILED: the pieces' rows of $SRC are not the ones this table needs (above): run cluster/zero_rank.sh again"; exit 2; }

# the pieces' rows and the library's, read where they are: nothing of $SRC is written to
lane4=(); more=()
if [ "${ZRANK_LANE4:-1}" != 1 ]; then echo "ZRANK_LANE4=0: the derivatives are left out"
elif [ -s "$L/lane4_rows.parquet" ]; then lane4=(--lane4 "$L"); more=(--more "$L/lane4_rows.parquet"); echo "lane 4: the derivatives of $L are the third set of the table"
else echo "no lane 4 for the table in $L: the known structures and PubChem only"; fi
lane5=()
if [ -n "${ZRANK_LANE5:-}" ]; then
  G5="$CASMI_RESULTS/zero/gen-$ZRANK_LANE5/lane5"
  [ -s "$G5/lane5_rows.parquet" ] || { echo "ZFEAS FAILED: ZRANK_LANE5 names the generator $ZRANK_LANE5 and there is no lane5_rows.parquet in $G5"; exit 2; }
  [ "${#lane4[@]}" -gt 0 ] || { echo "ZFEAS FAILED: ZRANK_LANE5 puts the writings in the set D: it needs lane 4"; exit 2; }
  lane5=(--lane5 "$G5")
  echo "lane 5: the writings of the generator $ZRANK_LANE5 ($G5) join the set D"
fi

# The simulator and the judge of the table: a folder written with --sim and --judge holds their columns as s and x, and
# there is nothing to name; one written with --sims and --judges (cluster/zero_rank.sh ZRANK_SIMS, ZRANK_JUDGES) holds
# one column per simulator and per judge, and the table must be told which to read, as the choice's folder was.
pick="$("$ZPY" - "$SRC/frag_rows.parquet" "${ZFEAS_SIMS:-}" "${ZFEAS_JUDGE:-}" <<'PY'
import sys

import pyarrow.parquet as pq

path, want_s, want_j = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
have = set(pq.read_schema(path).names)
sims = sorted(c[4:] for c in have if c.startswith("sim_") and not c.endswith(("_max", "_min", "_w")))
judges = sorted(c[2:] for c in have if c.startswith("x_") and c != "x_z")
out = []
if want_s:
    miss = [n for n in want_s if n not in sims]
    if miss:
        sys.exit(f"ZFEAS_SIMS names {' '.join(miss)} and the pieces' rows hold {' '.join(sims) or 'no simulator'}")
    out.append("SIMS=" + " ".join(want_s))
elif "s" in have or not sims:
    out.append("SIMS=")                                   # one simulator, its cosine already in the column s (or none)
elif len(sims) == 1:
    out.append("SIMS=" + sims[0])
else:
    sys.exit(f"the pieces' rows hold several simulators ({' '.join(sims)}): say which with ZFEAS_SIMS=\"NAME ...\", "
             "as the choice's folder was written")
if want_j:
    if len(want_j) > 1:
        sys.exit(f"ZFEAS_JUDGE takes one judge, not {' '.join(want_j)}")
    if want_j[0] not in judges:
        sys.exit(f"ZFEAS_JUDGE names {want_j[0]} and the pieces' rows hold {' '.join(judges) or 'no judge'}")
    out.append("JUDGE=" + want_j[0])
elif "x" in have or not judges:
    out.append("JUDGE=")                                  # one judge, its score already in the column x (or none)
elif len(judges) == 1:
    out.append("JUDGE=" + judges[0])
else:
    sys.exit(f"the pieces' rows hold several judges ({' '.join(judges)}): say which with ZFEAS_JUDGE=NAME")
print("\n".join(out))
PY
)" || { echo "ZFEAS FAILED: the simulator and the judge of $SRC (above)"; exit 2; }
SIMS="$(sed -n 's/^SIMS=//p' <<<"$pick")"; JUDGE="$(sed -n 's/^JUDGE=//p' <<<"$pick")"
simargs=(); [ -n "$SIMS" ] && simargs=(--sims $SIMS)      # shellcheck disable=SC2206
jarg=(); [ -n "$JUDGE" ] && jarg=(--judge "$JUDGE")
echo "the table reads${SIMS:+ the simulator(s) $SIMS}${JUDGE:+ and the judge $JUDGE}$([ -z "$SIMS$JUDGE" ] && echo " the pieces' own columns s and x, if the rows hold them")"

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZFEAS FAILED: the spectra cache"; exit 1; }
echo "== 2 the evidence table, the pieces read against the query's other candidates"
"$ZPY" -m casmi26.zero.table --folds "$F" --lanes "$B" --lib "$SRC" --cache "$C" --out "$OUT" --frag "$SRC" \
  ${simargs[@]+"${simargs[@]}"} ${jarg[@]+"${jarg[@]}"} ${lane4[@]+"${lane4[@]}"} ${lane5[@]+"${lane5[@]}"} \
  || { echo "ZFEAS FAILED: the evidence table"; exit 1; }
"$ZPY" -c 'import sys
import pyarrow.parquet as pq
from casmi26.zero import table
have = set(pq.read_schema(sys.argv[1]).names)
miss = [c for c in table.FEAS if c not in have]
sys.exit(f"the table holds none of {miss}" if miss else 0)' "$OUT/table.parquet" \
  || { echo "ZFEAS FAILED: the table has no group feas (above): the rankers would say nothing new"; exit 1; }
echo "== 3 the rankers and the gate"
[ "${#lane4[@]}" -gt 0 ] || rm -f "$OUT/rank_D.txt" "$OUT/lists_rank4.parquet"   # an earlier run's, when this one has no derivatives
rm -f "$OUT/rank.json"                                                            # an earlier run's must not stand for this one
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.rank --table "$OUT" --folds "$F" --lanes "$B" --out "$OUT" --procs "$P" ${ZRANK_ARGS:-} \
  || { echo "ZFEAS FAILED: the rankers"; exit 1; }
echo "ZFEAS the lines to compare: 'ZRANK ranker K and P' (with the new columns), 'ZRANK ranker without feas' (without them)"
echo "ZFEAS and 'ZRANK ranker without the pieces' (without both groups of the pieces' evidence)"
ls -lh "$OUT"
echo "ZFEAS results: $OUT (the folder the packs read, $SRC, was not touched)"
echo "[$(date -Is)] zero_feas done"
