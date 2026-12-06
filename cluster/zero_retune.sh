#!/usr/bin/env bash
# Phase 1 again on a run's own table, with the rankers' settings a nested search chose (casmi26.zero.tune): the run FROM
# becomes the run NAME, with the same table, encoder and bench and new rankers; nothing of FROM is touched. The sets
# named train their main ranker with the settings of the search on all five folds (by the MRR, or by the loss) and
# with several seeds, their scores averaged out of fold and merged into one model file for Kaggle (casmi26.zero.rank
# --tune): the kernel reads it as any other, no new wheel. NAME then goes through cluster/zero_gate.sh and
# cluster/zero_pack.sh as any run does (ZENC_RUN=NAME).
#   needs  $CASMI_RESULTS/zero/rank-FROM (table.parquet, table.json), zero/bench-FROM, zero/enc-FROM and the search's
#          tune.json (cluster/zero_tune.sh: zero/tune-TUNE)
#   gives  $CASMI_RESULTS/zero/rank-NAME (table, rankers, lists, as cluster/zero_rank.sh leaves them) and retune.txt,
#          which says where it came from; zero/enc-NAME and zero/bench-NAME: links to FROM's encoder and bench. The log
#          ends with the lines to read (ZRANK), the variant `ranker K and P` and the lane 4 lines next to FROM's
#   ZRT_FROM=e6s3 ZRT_TUNE=e6s35nb bash cluster/zero_retune.sh --submit [--after JOBID]
# ZRT_NAME: the run it becomes (default FROM followed by t; lowercase letters and digits); ZRT_TUNE: the search, the NAME
# of zero/tune-NAME or a path to a tune.json; ZRT_PICK: mrr (default) or loss; ZRT_SETS: the sets that take the
# settings (default K,P,D; a set the table lacks is skipped); ZRT_SEEDS: seeds per set (default 5); ZRANK_ARGS: more
# options of casmi26.zero.rank; ZRT_HOURS: the job's wall time (default 10).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
from="${ZRT_FROM:-}"; name="${ZRT_NAME:-${from}t}"
Z="$CASMI_RESULTS/zero"
R="$Z/rank-$from"; O="$Z/rank-$name"; B="$Z/bench-$from"; F="$Z/folds"
tune="${ZRT_TUNE:-}"; case "$tune" in */*|*.json) TJ="$tune" ;; "") TJ="" ;; *) TJ="$Z/tune-$tune/tune.json" ;; esac
pick="${ZRT_PICK:-mrr}"; sets="${ZRT_SETS:-K,P,D}"; seeds="${ZRT_SEEDS:-5}"

check() {   # what can be told before the queue as well as in the job
  [ -n "$from" ] || { echo "ZRT FAILED: ZRT_FROM names the run whose table is read (ZRT_FROM=e6s3 ZRT_TUNE=e6s35nb bash cluster/zero_retune.sh --submit)"; return 2; }
  [[ "$name" =~ ^[a-z0-9]+$ ]] || { echo "ZRT FAILED: '$name' is not a name for a run (lowercase letters and digits)"; return 2; }
  [ "$name" != "$from" ] || { echo "ZRT FAILED: the new run needs a name of its own, not $from"; return 2; }
  [ -n "$TJ" ] || { echo "ZRT FAILED: ZRT_TUNE names the search (ZRT_TUNE=e6s35nb reads zero/tune-e6s35nb/tune.json)"; return 2; }
  [ -s "$TJ" ] || { echo "ZRT FAILED: no $TJ: the search (cluster/zero_tune.sh) has not written it"; return 2; }
  case "$pick" in mrr|loss) ;; *) echo "ZRT FAILED: ZRT_PICK is mrr or loss, not '$pick'"; return 2 ;; esac
  [[ "$seeds" =~ ^[1-9][0-9]?$ ]] || { echo "ZRT FAILED: ZRT_SEEDS is a number of seeds from 1 to 99, not '$seeds'"; return 2; }
  [[ "$sets" =~ ^[KPD](,[KPD]){0,2}$ ]] || { echo "ZRT FAILED: ZRT_SETS names sets among K, P and D (ZRT_SETS=K,P,D), not '$sets'"; return 2; }
  [ -s "$R/table.parquet" ] && [ -s "$R/table.json" ] || { echo "ZRT FAILED: no table in $R (ZRT_FROM=$from)"; return 2; }
  [ -s "$B/bench.json" ] || { echo "ZRT FAILED: no bench of the run $from in $B"; return 2; }
  [ -e "$Z/enc-$from" ] || { echo "ZRT FAILED: no encoder of the run $from in $Z/enc-$from"; return 2; }
  if [ -e "$O" ] && [ ! -s "$O/retune.txt" ]; then echo "ZRT FAILED: $O is a run of its own, not one this script made: take another ZRT_NAME"; return 2; fi
  for l in "$Z/enc-$name" "$Z/bench-$name"; do
    if [ -e "$l" ] && [ ! -L "$l" ]; then echo "ZRT FAILED: $l is a run's own folder: take another ZRT_NAME"; return 2; fi
  done
  return 0
}

if [ "${1:-}" = "--submit" ]; then
  shift
  check || exit 2
  echo "the run $from with the settings of $TJ (by the $pick, sets $sets, $seeds seeds) becomes the run $name"
  keep=("ZRT_FROM=$from" "ZRT_NAME=$name" "ZRT_TUNE=$tune" "ZRT_PICK=$pick" "ZRT_SETS=$sets" "ZRT_SEEDS=$seeds")
  [ -n "${ZRANK_ARGS:-}" ] && keep+=("ZRANK_ARGS=$ZRANK_ARGS")
  exec bash "$here/submit.sh" --name zretune --cpus 28 --mem 64 --hours "${ZRT_HOURS:-10}" --no-stage "$@" -- \
    env "${keep[@]}" bash cluster/zero_retune.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] zero_retune on $(hostname): $P cores, the run $from with the settings of $TJ (by the $pick, sets $sets, $seeds seeds) becomes the run $name ($O)"
check || exit 2
[ -s "$F/molecules.parquet" ] || { echo "ZRT FAILED: no split in $F"; exit 2; }
zero_env || { echo "ZRT FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O" || { echo "ZRT FAILED: $O cannot be written"; exit 1; }
echo "$from with the settings of $TJ (by the $pick, sets $sets, $seeds seeds), started $(date '+%Y-%m-%d %H:%M:%S')" > "$O/retune.txt"

echo "== 1 the run's table"
for f in table.parquet table.json; do
  cp "$R/$f" "$O/$f.tmp" && mv "$O/$f.tmp" "$O/$f" || { rm -f "$O/$f.tmp"; echo "ZRT FAILED: $f could not be copied to $O (quota -s)"; exit 1; }
done
echo "== 2 the rankers"
rm -f "$O/rank.json"                                                   # an earlier run's must not stand for this one
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.rank --table "$O" --folds "$F" --lanes "$B" --out "$O" --procs "$P" --tune "$TJ" --tune-pick "$pick" \
  --tune-sets "$sets" --seeds "$seeds" ${ZRANK_ARGS:-} || { echo "ZRT FAILED: the rankers"; exit 1; }
E="$(readlink -f "$Z/enc-$from")"; BB="$(readlink -f "$B")"
ln -sfn "$E" "$Z/enc-$name" && ln -sfn "$BB" "$Z/bench-$name" || { echo "ZRT FAILED: the links enc-$name and bench-$name could not be made in $Z"; exit 1; }
echo "== 3 next to $from"
if [ -s "$R/rank.json" ]; then
  "$ZPY" - "$R/rank.json" "$O/rank.json" "$from" "$name" <<'PY'
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
for v in ("ranker K and P", "ranker K, encoder P", "lane 4 by its ranker", "lane 4 by the encoder"):
    a, b = (old.get("variants") or {}).get(v), (new.get("variants") or {}).get(v)
    if a and b:
        print(f"ZRT {v}: board gold {a['board']['gold']:.4f} -> {b['board']['gold']:.4f} ({b['board']['gold'] - a['board']['gold']:+.4f}), "
              f"every {a['board']['every']:.4f} -> {b['board']['every']:.4f} ({sys.argv[3]} -> {sys.argv[4]})")
for k in ("K", "P", "D"):
    a, b = (old.get("nll") or {}).get(k), (new.get("nll") or {}).get(k)
    if a is not None and b is not None:
        print(f"ZRT {k} loss out of fold: {a:.4f} -> {b:.4f}")
PY
fi
ls -lh "$O"
echo "ZRT results: $O (enc-$name and bench-$name are links to $(basename "$E") and $(basename "$BB")). Next: ZENC_RUN=$name bash cluster/zero_gate.sh --submit, then cluster/zero_pack.sh"
echo "[$(date -Is)] zero_retune done"
