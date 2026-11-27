#!/usr/bin/env bash
# The honest offline cases on the new base (dmitriigluzdov V16), for its calibration and the PubChem
# tail stage: the four class-2 cases of cluster/honest_cases.sh, per splitK fold, with every FPNet-type
# model replaced by that fold's model (Engine 1's full1, fe_A/B/D; the PubChem channel's A+B pair and
# V16's fold-safe model), and the PubChem channel listing 100 candidates (CASMI_PC_K) so that its tail
# can be scored offline. One case after another, two folds at a time (one per L4, each lane waiting for
# its shared GPU to have 12 GB free; E1CHK_GPU_NEED=0 turns the wait off). Only folds without a finished
# run are (re)run, so after a time-out the same command continues.
#   c2e  in both engines' pools     c2  Engine 1's pool only      c2pe  Engine 2's only      c2p  neither
# (V16's Engine 2 pool also holds PubChemLite and a larger COCONUT: an answer listed there stays in it.)
#   bash cluster/submit.sh --name dg16cases --gpus 2 --cpus 48 --mem 200 --hours 16 --no-stage -- bash cluster/dg16_cases.sh [CASES]
# Runs: $CASMI_RESULTS/runs/dg16chk-full1ABDpc${E1CHK_SUFFIX}-gold-silver-<case>-f<k> (E1CHK_SUFFIX: a variant, e.g. -ext)
set -uo pipefail
cd "$(dirname "$0")/.."
export E1CHK_BASE=dg16 CASMI_PC_K=100
cases=("$@"); [ ${#cases[@]} -gt 0 ] || cases=(c2e c2 c2pe c2p)
# only the folds without a finished run (scores.csv): a rerun after a time-out picks up where it stopped.
# A fold that finished on this node but was never copied to /work (quota) is salvaged, not rerun.
source cluster/dg16_env.sh; source cluster/env.sh; source cluster/dg16_salvage.sh
R="$CASMI_RESULTS/runs"
echo "== /work: $(du -sh /work/"$USER" 2>/dev/null | cut -f1) used"
for c in "${cases[@]}"; do
  todo=(); for k in ${FOLDS:-0 1 2 3 4}; do      # FOLDS: a subset, e.g. "0" (a model held out of fold 0 only)
    r="dg16chk-full1ABDpc${E1CHK_SUFFIX:-}-gold-silver-$c-f$k"
    [ -f "$R/$r/scores.csv" ] && continue
    salvage "$r" "$r.log" && continue
    todo+=("$k")
  done
  if [ ${#todo[@]} -eq 0 ]; then echo "[$(date -Is)] case $c: all 5 folds done"; continue; fi
  folds="$(IFS=,; echo "${todo[*]}")"
  echo "[$(date -Is)] case $c: folds $folds"
  bash cluster/engine1_check.sh gold+silver "$c" 360 full1,A,B,D,pc "$folds" \
    || echo "[$(date -Is)] case $c: some folds failed (see the logs)"
done
echo "== finished runs per case"
for c in c2e c2 c2pe c2p; do echo "$c: $(ls -d "$R"/dg16chk-full1ABDpc${E1CHK_SUFFIX:-}-gold-silver-$c-f*/scores.csv 2>/dev/null | wc -l) of 5"; done
