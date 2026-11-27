#!/usr/bin/env bash
# The decoder (BART) inside the 0.509 base, BEFORE the learned re-ranker of ranks 3-25: its structures join the
# pipeline's candidates after the P5 tail (scripts/nb_c3bart.py, cluster/c3_bart_kaggle.py), then the notebook goes on
# as published: FR 3-25 orders the whole block, then APRIOR, UNIQ, NPX, E180X and the virtual natural-product tier.
# Ranks 1 and 2 are the pipeline's. Our datasets robertomanea/casmi26-kp (fingerprint model and its code) and
# robertomanea/casmi26-bart (the decoder's checkpoints and the formula table) are attached; everything else as the base
# (scripts/ship_base0509.sh ships the copy this script makes, with the cell put before the cell that starts with BEFORE).
# The lists are full (25) at that point, so every structure of the decoder moves one of the pipeline's down. On the
# 0.500 base the decoder AFTER every re-ranker scored: alternating from rank 3, k 11: 0.498-0.499; first from rank 3,
# k 10: 0.494; k 23: 0.492. Default here: the pipeline's ranks 3-6 stay, then 8 structures alternate from rank 7.
# The commit run is a fast commit (the answer file is a placeholder): the cell decodes the test molecules on a copy,
# so its log must show "C3BART inserted N structures" with N > 0, and the file is not touched.
#   [MODE=inter] [K=8] [AT=6] [NF=4] [NCK=0] [E180X=11] bash scripts/ship_0509_c3bart.sh > kout-logs/casmi26-0509-c3bart.log 2>&1; tail -n 40 kout-logs/casmi26-0509-c3bart.log
set -uo pipefail
cd "$(dirname "$0")/.."
MODE="${MODE:-inter}"; K="${K:-8}"; AT="${AT:-6}"; NF="${NF:-4}"; NCK="${NCK:-0}"
BASE="${BASE:-experiments/kaggle/nb/base_0509s.ipynb}"; BEFORE="${BEFORE:-# ===== Arsokan fp5}"
SLUG="${SLUG:-casmi26-0509-c3bart-$MODE$AT}"
cell="/tmp/$SLUG-cell.py"; nb="/tmp/$SLUG-ins.ipynb"
# the cell starts only in the first 6 hours of the session and may decode for 12 minutes: the cells after it need the rest
uv run python scripts/nb_c3bart.py --cell-out "$cell" --mode "$MODE" --k "$K" --at "$AT" --formulas "$NF" --n-ckpt "$NCK" \
  --last-start-h 6.0 --deadline-h 6.5 --max-minutes 12 || exit 1
for d in robertomanea/casmi26-kp robertomanea/casmi26-bart; do
  st="$(uv run kaggle datasets status "$d" 2>&1)"
  grep -qiE '^[[:space:]]*ready[[:space:]]*$' <<< "$st" || { echo "$d is not ready (status: $st): cluster/kp6.sh / cluster/c3_bart_pack.sh upload them"; exit 1; }
done
uv run python - "$BASE" "$nb" "$cell" "$BEFORE" <<'PY' || exit 1
import json, os, sys
src, out, ins, bef = sys.argv[1:5]
nb = json.load(open(src, encoding="utf-8")); new = open(ins, encoding="utf-8").read()
compile(new, ins, "exec")
text = lambda c: "".join(c["source"])
hit = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and text(c).startswith(bef)]
assert len(hit) == 1, f"expected one cell starting with {bef!r}, found {hit}"
assert text(nb["cells"][-1]).startswith("# ===== VIRTUAL NATURAL-PRODUCT TIER"), "the tier cell is not the last one"
nb["cells"].insert(hit[0], {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": new.splitlines(True)})
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"the decoder cell ({len(new):,} chars) put before cell {hit[0]} ({bef!r}): {out}, {len(nb['cells'])} cells, {os.path.getsize(out):,} bytes")
assert os.path.getsize(out) < 1_000_000, "over Kaggle's 1 MB source limit"
PY
NB="$nb" SLUG="$SLUG" ADD_DATASETS="robertomanea/casmi26-kp robertomanea/casmi26-bart" \
  MSG="0.509 base + decoder (BART) before FR 3-25: mode $MODE, k $K from rank $AT, $NF formulas${E180X:+, E180X 1.1}" bash scripts/ship_base0509.sh "$@"
rc=$?
echo "== the decoder cell in the commit run"
grep -ho 'C3BART[^"\\]*\|\[c3bart[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-220 | tail -n 24
exit "$rc"
