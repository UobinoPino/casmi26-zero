#!/usr/bin/env bash
# Way 2: test-time network variants on the 0.492 base (experiments/kaggle/nb/base_0492.ipynb = 0.487 safe copy + the
# public N-1c step). One kernel and one submission per variant, two Kaggle runs at a time. The commit run is the
# smoke run (12 molecules, every stage), so the new cells really run there: check their "[tt-net]" / "[tt-guide]"
# lines (printed at the end) before trusting a score; a line with FAILED means that submission equals the base.
#   anchor          N-1c with identified molecules (library similarity >= 0.9) as anchors: their lists are not touched,
#                   as neighbours they count with their first candidate only, lists with an anchor neighbour use LAM 0.6
#   n2              N-1c in two rounds (neighbours' candidates read from the lists of round 1)
#   guide3          N-1c as it is + PubChem structures that resemble the neighbours' candidates at ranks 3-5
#   guide2a         as guide3, a structure backed by an anchor neighbour (Tanimoto >= 0.75) goes to rank 2
#   anchor+guide3   both
#   bash scripts/ship_tt.sh                       (all five)      bash scripts/ship_tt.sh guide3 anchor
# Logs: kout-logs/casmi26-tt-<variant>.log; kernels robertomanea/casmi26-tt-<variant>.
set -uo pipefail
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
BASE=experiments/kaggle/nb/base_0492.ipynb
ms=("$@"); [ ${#ms[@]} -gt 0 ] || ms=(guide3 anchor anchor+guide3 guide2a n2)
mkdir -p kout-logs
for M in "${ms[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  net=n1c; guide=""
  case "$M" in
    anchor|n2) net="$M" ;;
    guide3|guide2a) guide="$M" ;;
    *+*) net="${M%%+*}"; guide="${M#*+}" ;;
    *) echo "unknown variant $M"; exit 1 ;;
  esac
  slug="casmi26-tt-${M//+/-}"; nb="$BASE"; cell=""
  hdr="TT = dict(net='$net', guide='$guide')"
  if [ "$net" != n1c ]; then            # the public N-1c cell is replaced by ours
    nb="/tmp/$slug.ipynb"
    uv run python - "$BASE" "$nb" "$hdr" scripts/cells/tt_lib.py scripts/cells/tt_net.py <<'PY' || exit 1
import json, sys
base, out, hdr, lib, net = sys.argv[1:6]
nb = json.load(open(base, encoding="utf-8"))
hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "def _n1c(" in "".join(c["source"])]
assert len(hits) == 1, hits
code = hdr + "\nN1C_LAM, N1C_TAU = 0.35, 0.6\n" + open(lib, encoding="utf-8").read() + open(net, encoding="utf-8").read()
compile(code, "tt_net", "exec")
nb["cells"][hits[0]]["source"] = code.splitlines(True)
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("N-1c cell", hits[0], "replaced:", hdr)
PY
  fi
  if [ -n "$guide" ]; then cell="/tmp/$slug-cell.py"; { echo "$hdr"; cat scripts/cells/tt_lib.py scripts/cells/tt_guide.py; } > "$cell"; fi
  echo "==> $M: kernel robertomanea/$slug, log kout-logs/$slug.log"
  NB="$nb" SLUG="$slug" MSG="0.492 base + test-time network: $M" APPEND_CELL="$cell" \
    bash scripts/ship_base0487.sh "COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'" > "kout-logs/$slug.log" 2>&1 &
  sleep 45
done
wait
for M in "${ms[@]}"; do
  slug="casmi26-tt-${M//+/-}"
  echo "== $M | $(tail -n 1 "kout-logs/$slug.log")"
  grep -ho '\[tt-[a-z]*\][^"\\]*' "kout-$slug"/*.log 2>/dev/null | head -3
done
