#!/usr/bin/env bash
# The four class-2 offline cases of the calibration, rerun per splitK fold with honest fingerprint
# models: every FPNet-type model of Engine 1 (full1, fe_A, fe_B, fe_D) and the PubChem channel's
# pair replaced by that fold's model (cluster/engine1_fp.sh), the merge grid replayed (for the
# calibration's merge-rule points) and Engine 1's ranker inputs dumped (the unified reranker's
# training rows). Four jobs queued one after another:
#   c2e   in both engines' pools            (found by both)
#   c2    in Engine 1's pool only           (only Engine 1)
#   c2pe  in Engine 2's pool only           (only Engine 2; the PubChem channel can propose it)
#   c2p   in neither engine's pool          (PubChem-only)
#   bash cluster/honest_cases.sh            (from the login node: it only calls qsub)
# Runs: $CASMI_RESULTS/runs/e1chk-full1ABDpc-gold-silver-<case>-f<k>; dumps: $CASMI_RESULTS/e1dump/.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
prev=
for s in c2e c2 c2pe c2p; do
  out="$(bash cluster/submit.sh --name "hon-$s" --gpus 2 --cpus 48 --mem 200 --hours 10 --no-stage \
         ${prev:+--after "$prev"} -- bash cluster/engine1_check.sh gold+silver "$s" 360 full1,A,B,D,pc 0,1,2,3,4 "" dump,grid)"
  echo "$out"
  prev="$(echo "$out" | awk '{print $2}' | tr -d ,)"
done
echo "runs: $CASMI_RESULTS/runs/e1chk-full1ABDpc-gold-silver-<case>-f<k>"
