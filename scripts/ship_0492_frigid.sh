#!/usr/bin/env bash
# Class-3 test 1: the 0.492 notebook + heliosli's FRIGID + E1 cells (scripts/nb_frigid.py), with his dataset
# heliosli/casmi26-frigid-e1 attached; everything else as the 0.492 (ship_base0492.sh: same inputs and v80 scorer).
# The commit run is the smoke run (12 visible molecules, FRIGID stops at 0.4 h) so frigid_e1.log shows it working;
# FAST=1 keeps the 0.492's fast commit. Pushes, waits, downloads the logs, submits (scripts/adopt_file.sh).
#   bash scripts/ship_0492_frigid.sh > kout-logs/casmi26-0492-frigid.log 2>&1; tail -n 30 kout-logs/casmi26-0492-frigid.log
set -uo pipefail
cd "$(dirname "$0")/.."
H=experiments/kaggle/pulled/heliosli/casmi26-0-495-public-demo/casmi26-0-495-public-demo.ipynb
OUT=experiments/kaggle/nb/base_0492_frigid.ipynb
SLUG="${SLUG:-casmi26-0492-frigid}"
uv run python scripts/nb_frigid.py --base experiments/kaggle/nb/base_0492.ipynb --helios "$H" --out "$OUT" \
  $([ "${FAST:-0}" = 1 ] && echo --fast) || exit 1
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
NB="$OUT" SLUG="$SLUG" MSG="0.492 + FRIGID/E1 at rank 2 (heliosli's cells, sim>=0.7, <=30 heavy atoms)" \
  ADD_DATASETS="heliosli/casmi26-frigid-e1" bash scripts/ship_base0487.sh
echo "== FRIGID in the commit run"
grep -ho '\[frigid\][^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | head -5
ls "kout-$SLUG"/frigid_e1.log >/dev/null 2>&1 && tail -n 15 "kout-$SLUG"/frigid_e1.log
