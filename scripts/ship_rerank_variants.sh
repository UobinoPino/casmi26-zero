#!/usr/bin/env bash
# E006 + the unified reranker, one Kaggle kernel per model variant (the competition only takes a file
# named submission.csv, so each variant needs its own notebook version). The edits come from
# casmi26.rerank edits, the same ones cluster/rerank_repro.sh tests at the hidden test's scale:
# Engine 1 dumps its candidates (a failure only prints), and after the notebook's last line the
# reranker rewrites submission.csv (a failure prints and leaves E006's own list: on the board,
# exactly E006's score then means the reranker did not run).
# Variants (models in robertomanea/casmi26-rerank, cluster/rerank_ship.sh):
#   ranks  channel ranks and list memberships only      noe1   + the channels' scores
#   nolib  every feature but Engine 1's library ones    all    every feature
# Board probes (fixed rules, casmi26.rerank rule): e2first (E006's list, Engine 2's first pick put
# first when Engine 1 does not know it), pcdeep (the PubChem channel's ranks 26-50).
# pcdeep also makes the PubChem channel list 50 candidates instead of 25 (K = 25 -> 50 in its probe_core2.py).
#   bash scripts/ship_rerank_variants.sh VARIANT_OR_PROBE [...]      (two Kaggle runs at a time)
# Kaggle's batch queue can hold a run for hours: the notebook editor's Quick Save (with output) is
# the faster route; the code to paste comes from: uv run python -m casmi26.rerank edits --format plain --variant V
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: $0 VARIANT [VARIANT ...] (ranks, noe1, nolib, all)"; exit 2; }
mkdir -p kout-logs
for v in "$@"; do
  case "$v" in ranks|noe1|nolib|all) sel=(--variant "$v") ;; e2first|pcdeep) sel=(--rule "$v") ;;
    *) echo "unknown variant or probe $v"; exit 2 ;; esac
  mapfile -t edits < <(uv run python -m casmi26.rerank edits "${sel[@]}") || exit 1
  [ ${#edits[@]} -ge 2 ] || { echo "expected at least 2 edits, got ${#edits[@]}"; exit 1; }
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-e006-rerank2-$v"
  echo "==> $v: kernel robertomanea/$slug, log kout-logs/$slug.log"
  ADD_DATASETS="robertomanea/casmi26-rerank" bash "$(dirname "$0")/adopt_multi.sh" \
    canqiang/casmi26-e006-window-40-ice-fallback-true "$slug" "E006 + reranker/probe ($v)" "${edits[@]}" \
    > "kout-logs/$slug.log" 2>&1 &
  sleep 30
done
wait
for v in "$@"; do echo "$v: $(tail -n 1 "kout-logs/casmi26-e006-rerank2-$v.log")"; done
