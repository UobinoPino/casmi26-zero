#!/usr/bin/env bash
# What the pieces of a structure can and cannot explain (casmi26/zero/smeasure.py): the measures the next simulator is
# built on. For the panel's molecules, each one's own structure against its own spectra, and next to it two kinds of
# wrong structures (the isomers and the nearest structures of its PubChem window, from the judge's mining): how much
# more of the intensity is explained with more hydrogens moved, with a neutral loss after the cut, with a third
# cleavage; what a tolerance that follows the mass does to the light peaks; how many structures hold more pieces than
# the simulator reads. Nothing is trained and nothing the other jobs read is changed.
#   needs  the split (zero_prep.sh), the training file; the judge's mining (zero_judge.sh: zero/judge/mine/neg.parquet)
#          for the decoys, without it the answer's numbers only
#   gives  $CASMI_RESULTS/zero/smeasure/smeasure.json; the log ends with the lines to read (ZSM)
# It reads the training spectra from the library's cache on the node's scratch (the one of zero_rank.sh, built there
# once per split; built here when the node has none). About ten minutes on 28 cores.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_smeasure.sh --submit
# ZSM_LIMIT=2000 measures a part of the panel, drawn at random.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node="$(grep -h "zero_rank on " "$CASMI_RESULTS"/logs/zrank.*.log 2>/dev/null | tail -1 | sed -E 's/.*zero_rank on ([^ :]+):.*/\1/')"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "Phase 1 ran on $node: the measure is queued there, where the spectra's cache is"; }
  for v in ZSM_LIMIT ZSM_CACHE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zsmeasure --cpus 28 --mem 48 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_smeasure.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
F="$CASMI_RESULTS/zero/folds"; M="$CASMI_RESULTS/zero/judge/mine"; O="$CASMI_RESULTS/zero/smeasure"
C="${ZSM_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
mkdir -p "$O" "$C"
echo "[$(date -Is)] zero_smeasure on $(hostname): $P cores, results $O, spectra $C"
[ -s "$comp/train.parquet" ] || { echo "ZSM FAILED: no train.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZSM FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
zero_env || { echo "ZSM FAILED: the environment could not be built on $(hostname)"; exit 1; }
neg=()
if [ -s "$M/neg.parquet" ]; then neg=(--neg "$M"); echo "the decoys: $M/neg.parquet"
else echo "ZSM warning: no mined negatives in $M (cluster/zero_judge.sh makes them): the answer's numbers only, nothing to compare them with"; fi

echo "== 1 the training spectra"
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZSM FAILED: the spectra cache"; exit 1; }
echo "== 2 what the pieces reach"
"$ZPY" -m casmi26.zero.smeasure --cache "$C" --folds "$F" --out "$O" --procs "$P" ${neg[@]+"${neg[@]}"} ${ZSM_LIMIT:+--limit "$ZSM_LIMIT"} \
  || { echo "ZSM FAILED: the measure (above)"; exit 1; }
echo "[$(date -Is)] zero_smeasure done"
