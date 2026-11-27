#!/usr/bin/env bash
# The baseline from 2026-11-22 (afternoon): the public 0.500 notebook = the 0.498 one with its FR 3-25 cell moved after
# the P5 tail (so the fragment re-ranker also orders the candidates P5 inserts; ranks 1-2 locked) and nothing else:
# same datasets, internet off. experiments/kaggle/nb/base_0500.ipynb is the notebook as published; base_0500s.ipynb is
# the copy that is shipped (figure cells out, outputs cleared, pinned sources compressed: under Kaggle's 1 MB).
#   bash scripts/ship_base0500.sh > kout-logs/casmi26-base0500.log 2>&1; tail -n 40 kout-logs/casmi26-base0500.log
# Probes on this base: S487=ozertuu/0-498-casmi26-dual-neural-physical-isomer BASE=experiments/kaggle/nb/base_0500s.ipynb
# in front of scripts/ship_tta.sh VARIANT or scripts/ship_0492_c3np67.sh (the dataset list is the 0.498 notebook's).
set -uo pipefail
cd "$(dirname "$0")/.."
export S487="${S498:-ozertuu/0-498-casmi26-dual-neural-physical-isomer}"
NB="${NB:-experiments/kaggle/nb/base_0500s.ipynb}" SLUG="${SLUG:-casmi26-base0500}" \
  MSG="${MSG:-public 0.500 notebook (0.498 + FR 3-25 after the P5 tail), slim copy: the new base}" bash scripts/ship_base0487.sh "$@"
