#!/usr/bin/env bash
# /work space: what uses it, and the removable leftovers of closed experiments. Without --do it only
# reports; with --do it deletes exactly the listed items (permanent: /work has no backup).
#   bash cluster/space.sh          (report)      bash cluster/space.sh --do      (delete)
# Removable, and why:
#   e1dump/                      Engine 1 ranker inputs for the unified reranker: closed on the board
#                                (its rows stay in rerank_rows*.parquet)
#   fpn2/ (but text files)       FPNet-2 study models: closed (summary.txt kept)
#   models/fpnet-v3-noeval/      the no-eval FPNet study (board 0.432): closed
#   engine1-fp/models/*.pt       except the 5 fold models and the full pair at 360 min (the honest harness)
#   runs/*/{gl_work,ice_work,eng}  simulator and engine work folders of finished runs (their lists,
#                                scores and truth stay)
# Kept: casmi-data (the old master: the new base's mirror reuses its files), splits, runs' lists and
# scores, logs, rerank rows, the honest fold models.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
R="$CASMI_RESULTS"
do_it=0; [ "${1:-}" = --do ] && do_it=1
echo "== /work/$USER by folder"
du -sh /work/"$USER"/* 2>/dev/null | sort -h
du -sh "$R"/* 2>/dev/null | sort -h | tail -12
items=()
[ -d "$R/e1dump" ] && items+=("$R/e1dump")
[ -d "$R/models/fpnet-v3-noeval" ] && items+=("$R/models/fpnet-v3-noeval")
while IFS= read -r f; do items+=("$f"); done < <(find "$R/fpn2" -type f ! -name '*.txt' ! -name '*.csv' ! -name '*.json' 2>/dev/null)
while IFS= read -r f; do
  case "$(basename "$f")" in fold[0-4]-360m.pt|full-360m.pt|full-360m-s1.pt) ;; *) items+=("$f") ;; esac
done < <(find "$R/engine1-fp/models" -maxdepth 1 -name '*.pt' 2>/dev/null)
while IFS= read -r d; do items+=("$d"); done < <(find "$R/runs" -mindepth 2 -maxdepth 2 -type d \( -name gl_work -o -name ice_work -o -name eng \) 2>/dev/null)
echo "== removable: ${#items[@]} items"
[ ${#items[@]} -gt 0 ] && du -sch "${items[@]}" 2>/dev/null | sort -h | tail -15
if [ $do_it = 1 ] && [ ${#items[@]} -gt 0 ]; then
  rm -rf -- "${items[@]}" && echo "deleted"
  du -sh /work/"$USER" 2>/dev/null
else
  echo "(report only: run with --do to delete these)"
fi
quota -s 2>/dev/null || true
