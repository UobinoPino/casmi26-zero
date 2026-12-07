#!/usr/bin/env bash
# DreaMS's column (src/casmi26/zero/dcol.py): a head of ours on DreaMS's embeddings (cluster/zero_dreams.sh), and what
# its fingerprint score adds after the K ranker of Phase 1, measured out of fold as the public column is. A measurement:
# no file of Phase 1 is written and no list for Kaggle changes. One job on a GPU of gpu01, where the embeddings' cache is:
#   1 head, fold copy  learnt on the molecules of role train only; the panel and its margin read as their queries
#   2 head, all copy   every molecule (the copy a kernel would read)
#   3 measure          on Phase 1 of ZENC_RUN (zero/rank-RUN, zero/bench-RUN)
#   needs  zero/dreams/emb-ssl (emb.json, emb.npy, ok.npy) and the cache it was made of (emb.json names it)
#   gives  zero/dcol[-RUN]: head_fold.pt, head_all.pt, panel_pred_fold.npz, dcol.json, dcol_rows.parquet
# From the login node: [ZENC_RUN=e6s3] bash cluster/zero_dcol.sh --submit
# ZDCOL_EPOCHS=40. The lines to read: grep -hE "ZDCOL|FAILED" $CASMI_RESULTS/logs/zdcol.*.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
Z="$CASMI_RESULTS/zero"; EMB="$Z/dreams/emb-ssl"

if [ "${1:-}" = "--submit" ]; then
  shift
  [ -s "$EMB/emb.json" ] || { echo "ZDCOL FAILED: no embeddings in $EMB (bash cluster/zero_dreams.sh --submit)"; exit 2; }
  keep=(); for v in ZENC_RUN ZDCOL_EPOCHS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zdcol --host "${ZDCOL_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours 2 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_dcol.sh run
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
[ "${1:-}" = run ] || { echo "zero_dcol.sh: from the login node: bash cluster/zero_dcol.sh --submit" >&2; exit 2; }
run="${ZENC_RUN:-}"
F="$Z/folds"; R="$Z/rank${run:+-$run}"; B="$Z/bench${run:+-$run}"; O="$Z/dcol${run:+-$run}"
P="${CASMI_CPUS:-12}"
echo "[$(date -Is)] zero_dcol on $(hostname): $P cores, embeddings $EMB, Phase 1 in $R, results $O"
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] || { echo "ZDCOL FAILED: Phase 1 did not finish in $R"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZDCOL FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZDCOL FAILED: the environment could not be built on $(hostname)"; exit 1; }
C="$("$ZPY" -c "import json, sys; print(json.load(open(sys.argv[1]))['cache'])" "$EMB/emb.json")" || { echo "ZDCOL FAILED: $EMB/emb.json"; exit 1; }
[ -s "$C/rows.parquet" ] && [ -s "$C/known_fp.npy" ] || { echo "ZDCOL FAILED: the cache the embeddings were made of ($C) is not on $(hostname): run on the node of zero_dreams.sh (ZDCOL_HOST=...)"; exit 2; }
mkdir -p "$O"
echo "== 1 head, fold copy"
"$ZPY" -m casmi26.zero.dcol train --emb "$EMB" --cache "$C" --out "$O" --copy fold --epochs "${ZDCOL_EPOCHS:-40}" --device cuda \
  || { echo "ZDCOL FAILED: the head's fold copy"; exit 1; }
echo "== 2 measure"
"$ZPY" -m casmi26.zero.dcol measure --rank "$R" --pred "$O/panel_pred_fold.npz" --folds "$F" --lanes "$B" --out "$O" --procs "$P" \
  || { echo "ZDCOL FAILED: the measure"; exit 1; }
echo "== 3 head, all copy"
"$ZPY" -m casmi26.zero.dcol train --emb "$EMB" --cache "$C" --out "$O" --copy all --epochs "${ZDCOL_EPOCHS:-40}" --device cuda \
  || echo "ZDCOL WARNING: the head's all copy failed (the measure above stands)"
ls -lh "$O"
echo "[$(date -Is)] zero_dcol done"
