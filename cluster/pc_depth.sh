#!/usr/bin/env bash
# How deep the PubChem channel has to go: the PubChem-only offline case (c2p: the answer is in
# neither engine's pool), per splitK fold with every FPNet model from the fold, with the channel
# listing 200 candidates instead of 25 (CASMI_PC_K, kagglenb's pc-k patch). Then where the answers
# sit (ranks 1, 5, 25, 50, 100, 200), by role, and the offline value of the board's ranks-26-50 probe
# (pcdeep, board 0.009) for comparison.
#   bash cluster/submit.sh --name pcdepth --gpus 2 --cpus 48 --mem 200 --hours 8 --no-stage -- bash cluster/pc_depth.sh
# Runs: $CASMI_RESULTS/runs/e1chk-full1ABDpc-pc200-gold-silver-c2p-f<k>
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
export CASMI_PC_K=200 E1CHK_SUFFIX=-pc200
base=$(printf 'e1chk-full1ABDpc-gold-silver-c2p-f%s,' 0 1 2 3 4); base="${base%,}"
bash cluster/engine1_check.sh gold+silver c2p 360 full1,A,B,D,pc 0,1,2,3,4 "$base"
R="$CASMI_RESULTS/runs/e1chk-full1ABDpc-pc200-gold-silver-c2p"
runs=$(printf "$R-f%s+" 0 1 2 3 4); runs="${runs%+}"
rows="$CASMI_RESULTS/rerank_rows_pc200.parquet"
uv run python -m casmi26.rerank build --case pc="$runs" --out "$rows" --procs 32
echo "== where the answers sit (share of molecules), PubChem lists of 200"
uv run python -m casmi26.rerank recall --rows "$rows" --depths 1,5,25,50,100,200
echo "== the board probe offline: the PubChem channel's ranks 26-50 as the list (board: 0.009)"
uv run python -m casmi26.rerank rule --rows "$rows" --rule pcdeep --weights pc=1
