#!/usr/bin/env bash
# Gate 2's offline half: the four class-2 cases of the calibration on the sealed holdout (splitK
# fold -1), every FPNet-type model of Engine 1 and the PubChem channel replaced by the full model
# (cluster/engine1_fp.sh, fold -1: trained on folds 0-4, never saw the holdout), Engine 1's ranker
# inputs dumped. Two cases at a time, one per L4: c2e + c2, then c2pe + c2p. The unified reranker,
# trained on folds 0-4 only (casmi26.rerank train), is then scored once on these runs.
#   bash cluster/submit.sh --name holdout --gpus 2 --cpus 48 --mem 200 --hours 14 --no-stage -- bash cluster/holdout_cases.sh
# Runs: $CASMI_RESULTS/runs/e1chk-full1ABDpc-gold-silver-<case>-f-1; dumps: $CASMI_RESULTS/e1dump/.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
M="$CASMI_RESULTS/engine1-fp/models"
[ -f "$M/full-360m.pt" ] || { echo "missing $M/full-360m.pt" >&2; exit 1; }
[ -e "$M/fold-1-360m.pt" ] || ln -s full-360m.pt "$M/fold-1-360m.pt"      # engine1_check's name for fold -1
bash cluster/kaggle_nb.sh                       # the notebook's environment, once, before the lanes start
# the holdout's offline competition, once: the two runs of a pair share it (same roles, c2, fold -1)
comp="$CASMI_NODE/evalcomp/gold-silver-c2-f-1"
if [ ! -f "$comp/truth.csv" ] || [ ! -f "$comp/e2_extra.csv" ]; then
  rm -rf "$comp"
  uv run python -m casmi26.kagglenb evalcomp --comp "$CASMI_MASTER/competition" \
    --splits "$CASMI_RESULTS/splits" --assignment "$CASMI_RESULTS/splits/splitk_assignment.parquet" \
    --out "$comp" --roles gold,silver --setting c2 --folds=-1
fi
check() {   # CASE GPU
  E1CHK_GPUS="$2" bash cluster/engine1_check.sh gold+silver "$1" 360 full1,A,B,D,pc -1 \
    "e1chk-full1ABDpc-gold-silver-$1-f-1" dump > "$CASMI_RESULTS/logs/holdout-$1.log" 2>&1 \
    && echo "[$(date -Is)] $1 done" || echo "[$(date -Is)] $1 FAILED: see $CASMI_RESULTS/logs/holdout-$1.log"
}
for pair in "c2e c2" "c2pe c2p"; do
  read -r a b <<< "$pair"
  echo "[$(date -Is)] holdout cases $a (GPU 0) and $b (GPU 1)"
  check "$a" 0 & check "$b" 1 & wait
done
ls -d "$CASMI_RESULTS"/runs/e1chk-full1ABDpc-gold-silver-*-f-1
