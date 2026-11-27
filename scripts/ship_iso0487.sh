#!/usr/bin/env bash
# The 0.487 safe copy + our m4a same-formula isomer re-ranking (experiments/kaggle/nb/iso0487.ipynb): guhongbin's inputs,
# popwenman's v80 scorer, and our private robertomanea/casmi26-ms2mol (m4a). Commit run in smoke mode (12 molecules,
# every stage; the new cell dry-runs there). ALPHA = weight of z(m4a log-likelihood) against z(-log rank) (default 1.0).
#   [ALPHA=3.0] bash scripts/ship_iso0487.sh > kout-logs/casmi26-iso0487.log 2>&1; tail -n 40 kout-logs/casmi26-iso0487.log
set -uo pipefail
ALPHA="${ALPHA:-1.0}"
SLUG="${SLUG:-casmi26-iso0487}"; [ "$ALPHA" = "1.0" ] || [ "$SLUG" != "casmi26-iso0487" ] || SLUG="casmi26-iso0487-a${ALPHA//./}"
NO_RANK1="${NO_RANK1:-0}"   # 1: never touch rank 1 (only ranks 2-10 re-ordered)
extra=(); [ "$NO_RANK1" = 1 ] && extra=("enumerate(toks[:ISO_TOPK]) if facts(s)[0] == f0=>enumerate(toks[:ISO_TOPK]) if i >= 1 and facts(s)[0] == f0")
ADD_DATASETS="robertomanea/casmi26-ms2mol" ADD_KERNELS="popwenman/casmi26-scorer-train-v80" FORCE_GPU=1 \
  bash scripts/adopt_file.sh guhongbin/casmi26-v589-alex0484-extlib "$SLUG" \
  "0.487 safe copy + m4a isomer re-ranking (alpha $ALPHA, ranks $([ "$NO_RANK1" = 1 ] && echo 2-10 || echo 1-10), FREEZE)" experiments/kaggle/nb/iso0487.ipynb \
  "True, 1.0, 10, 0.9, 8.3, 1200=>True, $ALPHA, 10, 0.9, 8.3, 1200" "${extra[@]}"
grep -ho '\[iso\][^"\\]*\|ISO scored[^"\\]*\|OURS BUNDLE READY[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | head -6
