#!/usr/bin/env bash
# The baseline from 2026-11-22: the public 0.498 notebook (0.492's lineage + FR 3-25, P5 tail, APRIOR adduct prior and
# UNIQ 1.1), unchanged, as experiments/kaggle/nb/base_0498.ipynb, with the inputs its own public version has (pulled
# from Kaggle: the dataset list is printed before the push; read it once, every dataset must be public and NIST-free).
#   [S498=owner/slug] bash scripts/ship_base0498.sh > kout-logs/casmi26-base0498.log 2>&1; tail -n 40 kout-logs/casmi26-base0498.log
# Probes on this base: BASE=experiments/kaggle/nb/base_0498.ipynb S487=$S498 in front of scripts/ship_tta.sh VARIANT or
# scripts/ship_0492_c3np67.sh (both append their cell after the notebook's last one; ranks 1-2 stay the base's).
set -uo pipefail
cd "$(dirname "$0")/.."
export S487="${S498:-ozertuu/0-498-casmi26-dual-neural-physical-isomer}"
NB="${NB:-experiments/kaggle/nb/base_0498.ipynb}" SLUG="${SLUG:-casmi26-base0498}" \
  MSG="${MSG:-public 0.498 notebook (APRIOR + UNIQ 1.1), unchanged: the new base}" bash scripts/ship_base0487.sh "$@"
