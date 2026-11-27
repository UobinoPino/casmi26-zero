#!/usr/bin/env bash
# The 0.509 base (scripts/ship_base0509.sh) + a last cell, scripts/cells/reopen_synth.py: the molecules whose leader
# E180X moved to the end (an enveda-180 structure that is no natural product) although Engine 1's library match was
# >= 0.9 get what that match had switched off: the external-library overlay without the protection, and the first
# PubChem-only proposals at ranks 2, 4, 6. Every other molecule keeps its bytes. One submission answers whether such
# molecules exist on the board: an unchanged 0.509 means none, or none that these two sources solve.
# In the scoring run an error of the cell stops the notebook on purpose (no silent copy of the base).
#   bash scripts/ship_0509_reopen.sh > kout-logs/casmi26-0509-reopen.log 2>&1; tail -n 40 kout-logs/casmi26-0509-reopen.log
#   PROMOTE=1   the first PubChem proposal leads when the channel's own rule holds (S > 6, popularity >= 5): kernel ...-p
#   EXTLIB=0    PubChem proposals only: kernel ...-nx
#   LIB=0.9, SLOTS="2 4 6"; SLUG, E180X=11 and "OLD=>NEW" arguments as in scripts/ship_base0509.sh
set -uo pipefail
cd "$(dirname "$0")/.."
P="${PROMOTE:-0}"; X="${EXTLIB:-1}"; L="${LIB:-0.9}"; S="${SLOTS:-2 4 6}"
tag=""; [ "$P" = 1 ] && tag="$tag-p"; [ "$X" = 1 ] || tag="$tag-nx"
export SLUG="${SLUG:-casmi26-0509-reopen$tag}"
cell="/tmp/$SLUG-cell.py"
{
  echo "REOPEN_PROMOTE = $([ "$P" = 1 ] && echo True || echo False)"
  echo "REOPEN_EXTLIB = $([ "$X" = 1 ] && echo True || echo False)"
  echo "REOPEN_LIB = $L"
  echo "REOPEN_SLOTS = ($(echo $S | tr -s ' ' ','),)"
  cat scripts/cells/reopen_synth.py
} > "$cell"
uv run python - "$cell" "${NB:-experiments/kaggle/nb/base_0509s.ipynb}" <<'PY' || exit 1
import os, sys
src = open(sys.argv[1], encoding="utf-8").read()
compile(src, sys.argv[1], "exec")
g = {}
exec(src, g)                      # no ROOT here: definitions only
g["_reopen_selftest"]()
total = os.path.getsize(sys.argv[2]) + len(src.encode()) + 400
print("reopen cell:", " | ".join(src.splitlines()[:4]), f"| {len(src):,} chars, self-test ok, notebook with it about {total:,} bytes")
assert total < 1_000_000, "over Kaggle's 1 MB source limit"
PY
mkdir -p kout-logs
export MSG="${MSG:-0.509 base + reopen: lib >= $L and leader moved by E180X -> ext. libraries $([ "$X" = 1 ] && echo on || echo off), PubChem at $S$([ "$P" = 1 ] && echo ', promotion on')}"
APPEND_CELL="$cell" bash scripts/ship_base0509.sh "$@"
rc=$?
echo "== the reopen cell in the commit run"
grep -ho 'REOPEN[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-220 | tail -n 4
exit "$rc"
