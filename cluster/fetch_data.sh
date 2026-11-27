#!/usr/bin/env bash
# Download the competition files and the public datasets the E006 notebook attaches into the master
# copy on /work ($CASMI_MASTER), then report the space used. Run it as a job (it is network and
# unzip work), e.g.:  bash cluster/submit.sh --name fetch --cpus 4 --hours 6 --no-stage -- bash cluster/fetch_data.sh all
#   what = list        print the dataset list and each dataset's files and sizes, download nothing
#          competition only the competition files
#          datasets    only the datasets of E006 (already present ones are skipped)
#          all         both
# Stops before a dataset when /work/$USER would pass CASMI_WORK_LIMIT_GB (default 42 of the 50 GB quota):
# a dataset needs room for its zip and its unpacked files at the same time.
# Needs Kaggle credentials on the cluster (~/.kaggle, mode 600: cluster/send_kaggle_token.sh) and the competition rules
# accepted on the account. Downloaded files are data, never executed by this script.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
what="${1:-list}"
E006="${CASMI_E006:-canqiang/casmi26-e006-window-40-ice-fallback-true}"
COMP=enveda-CASMI26-molecule-id-mass-spectra
cd "$CASMI_REPO"
kg() { uv run --group dev kaggle "$@"; }
mkdir -p "$CASMI_MASTER/competition" "$CASMI_MASTER/datasets"
meta="$CASMI_NODE/e006-meta"; mkdir -p "$meta"
kg kernels pull "$E006" -p "$meta" -m >/dev/null
mapfile -t sets < <(uv run --group dev python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]+'/kernel-metadata.json'))['dataset_sources']))" "$meta")
# CASMI_DATASETS="owner/slug ...": exactly these datasets instead (e.g. the inputs of one notebook version)
if [ -n "${CASMI_DATASETS:-}" ]; then read -r -a sets <<< "$CASMI_DATASETS"; fi
echo "$E006 (or CASMI_DATASETS): ${#sets[@]} datasets"
if [ "$what" = list ]; then
  for d in "${sets[@]}"; do echo "== $d"; kg datasets files "$d" | head -40; done
  exit 0
fi
if [ "$what" != datasets ] && [ ! -f "$CASMI_MASTER/competition/train.parquet" ]; then
  kg competitions download "$COMP" -p "$CASMI_MASTER/competition"
  (cd "$CASMI_MASTER/competition" && unzip -oq ./*.zip && rm -f ./*.zip)
fi
limit="${CASMI_WORK_LIMIT_GB:-42}"
if [ "$what" = all ] || [ "$what" = datasets ]; then
  for d in "${sets[@]}"; do
    dest="$CASMI_MASTER/datasets/$d"
    if [ -f "$dest/.complete" ]; then echo "have $d"; continue; fi
    used="$(du -s --block-size=1G "/work/$USER" 2>/dev/null | cut -f1)"
    if [ "${used:-0}" -ge "$limit" ]; then echo "stop before $d: /work/$USER uses ${used} GB (limit $limit)"; break; fi
    mkdir -p "$dest"; echo "get $d"
    kg datasets download "$d" -p "$dest" --unzip && touch "$dest/.complete"
  done
fi
du -sh "$CASMI_MASTER"/competition "$CASMI_MASTER"/datasets/*/* 2>/dev/null | sort -h
quota -s 2>/dev/null || true
