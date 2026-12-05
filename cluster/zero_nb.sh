#!/usr/bin/env bash
# The query's neighbours by spectrum as columns of the rankers (src/casmi26/zero/table.py: a_best, a_mean, a_z for every
# candidate, d_pspec for a derivative), measured on a run that already has its table: the table gets the new columns,
# nothing else of it is made again, and the rankers are grown on it. The log says what the lists score with the
# columns and without them (ZRANK ranker without ana; ZRANK lane 4 by its ranker, without ana, without pspec).
#   needs  the run's Phase 1 ($CASMI_RESULTS/zero/rank-FROM: table.parquet, table.json) and its bench (zero/bench-FROM);
#          the neighbours ($CASMI_RESULTS/zero/specnb: cluster/zero_specnb.sh, or the measure ZLANE4_SPEC=1 of
#          cluster/zero_lane4.sh, which makes them); for d_pspec, the folder the run's derivatives came from
#          (zero/lane4-table-RUN: ZNB_LANE4=RUN)
#   gives  $CASMI_RESULTS/zero/rank-NAME (table, rankers, lists, as cluster/zero_rank.sh leaves them) and nb.txt, which
#          says where it came from; zero/enc-NAME and zero/bench-NAME: links to the run's encoder and bench
# From the login node (every option after --submit goes to submit.sh):
#   ZNB_FROM=e6s35 ZNB_LANE4=ens6 bash cluster/zero_nb.sh --submit [--after JOBID]
# ZNB_FROM: the run whose table is read (a run of cluster/zero_rank.sh or a choice of cluster/zero_pick.sh); ZNB_NAME:
# the run it becomes (default FROM followed by nb; lowercase letters and digits); ZNB_LANE4: the run whose lane 4 gave
# the table its derivatives (without it the derivatives get no d_pspec); ZRANK_ARGS: more options of the rankers.
# The run FROM is never touched. The kernel makes the same columns for the test (casmi26.zero.infer, when the pack's
# rankers read them): NAME goes through cluster/zero_gate.sh and cluster/zero_pack.sh as any run does (ZENC_RUN=NAME).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
from="${ZNB_FROM:-}"; name="${ZNB_NAME:-${from}nb}"
Z="$CASMI_RESULTS/zero"
R="$Z/rank-$from"; O="$Z/rank-$name"; B="$Z/bench-$from"; N="$Z/specnb"; F="$Z/folds"
L=""; [ -n "${ZNB_LANE4:-}" ] && L="$Z/lane4-table-$ZNB_LANE4"

check() {   # what can be told before the queue as well as in the job
  [ -n "$from" ] || { echo "ZNB FAILED: ZNB_FROM names the run whose table is read (ZNB_FROM=e6s35 ZNB_LANE4=ens6 bash cluster/zero_nb.sh --submit)"; return 2; }
  [[ "$name" =~ ^[a-z0-9]+$ ]] || { echo "ZNB FAILED: '$name' is not a name for a run (lowercase letters and digits)"; return 2; }
  [ "$name" != "$from" ] || { echo "ZNB FAILED: the new run needs a name of its own, not $from"; return 2; }
  [ -s "$R/table.parquet" ] && [ -s "$R/table.json" ] || { echo "ZNB FAILED: no table in $R (ZNB_FROM=$from)"; return 2; }
  [ -s "$B/bench.json" ] || { echo "ZNB FAILED: no bench of the run $from in $B"; return 2; }
  if [ -n "$L" ] && [ ! -s "$L/lane4_rows.parquet" ]; then echo "ZNB FAILED: ZNB_LANE4=$ZNB_LANE4 and there is no lane4_rows.parquet in $L"; return 2; fi
  if [ -e "$O" ] && [ ! -s "$O/nb.txt" ]; then echo "ZNB FAILED: $O is a run of its own, not one this script made: take another ZNB_NAME"; return 2; fi
  for l in "$Z/enc-$name" "$Z/bench-$name"; do
    if [ -e "$l" ] && [ ! -L "$l" ]; then echo "ZNB FAILED: $l is a run's own folder: take another ZNB_NAME"; return 2; fi
  done
  return 0
}

if [ "${1:-}" = "--submit" ]; then
  shift
  check || exit 2
  [ -s "$N/specnb_rows.parquet" ] || echo "no neighbours in $N yet: the job needs them when it starts (--after JOBID of the job that makes them)"
  [ -n "$L" ] || echo "ZNB_LANE4 is not set: the derivatives get no d_pspec (ZNB_LANE4=RUN reads zero/lane4-table-RUN)"
  keep=("ZNB_FROM=$from" "ZNB_NAME=$name")
  for v in ZNB_LANE4 ZRANK_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name znb --cpus 28 --mem 64 --hours 10 --no-stage "$@" -- \
    env "${keep[@]}" bash cluster/zero_nb.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] zero_nb on $(hostname): $P cores, the run $from with the neighbours' columns becomes the run $name ($O)"
check || exit 2
[ -s "$N/specnb_rows.parquet" ] || { echo "ZNB FAILED: no neighbours in $N: bash cluster/zero_specnb.sh --submit first"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZNB FAILED: no split in $F"; exit 2; }
zero_env || { echo "ZNB FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
echo "$from with the neighbours of $N${L:+ and the parents of $L}, started $(date '+%Y-%m-%d %H:%M:%S')" > "$O/nb.txt"

echo "== 1 the run's table with the neighbours' columns"
"$ZPY" -m casmi26.zero.table --from "$R" --specnb "$N" --folds "$F" --out "$O" ${L:+--lane4 "$L"} --procs "$P" \
  || { echo "ZNB FAILED: the table"; exit 1; }
echo "== 2 the rankers and the gate"
rm -f "$O/rank.json"                                                   # an earlier run's must not stand for this one
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.rank --table "$O" --folds "$F" --lanes "$B" --out "$O" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZNB FAILED: the rankers"; exit 1; }
E="$(readlink -f "$Z/enc-$from")"; BB="$(readlink -f "$B")"
ln -sfn "$E" "$Z/enc-$name" && ln -sfn "$BB" "$Z/bench-$name" || { echo "ZNB FAILED: the links enc-$name and bench-$name could not be made in $Z"; exit 1; }
ls -lh "$O"
echo "ZNB results: $O (enc-$name and bench-$name are links to $(basename "$E") and $(basename "$BB"))"
echo "[$(date -Is)] zero_nb done"
