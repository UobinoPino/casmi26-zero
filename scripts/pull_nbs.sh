#!/usr/bin/env bash
# Pulls public competition notebooks with their metadata (the inputs: datasets, notebooks, models) into
# experiments/kaggle/pulled/<owner>/<slug>/, and writes inputs.txt there: what each one reads.
#   bash scripts/pull_nbs.sh                 (the default list)      bash scripts/pull_nbs.sh owner/slug ...
set -uo pipefail
cd "$(dirname "$0")/.."
NBS=("$@")
[ ${#NBS[@]} -gt 0 ] || NBS=(
  heliosli/casmi26-0-495-public-demo
  haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline
  alexchilton/casmi26-lb-0-488-peaks-to-structures-network
  evgendvorkin/enveda-casmi-2026
  dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures
  prvsiyan/analog-propagation-casmi-2026-baseline
  dmitriigluzdov/casmi-26-from-spectra-to-structures
  flexonafft/casmi26-closing-the-evidence-gap
  canqiang/casmi26-e006-window-40-ice-fallback-true
  romantamrazov/casmi-2026-spectral-parallax
)
out=experiments/kaggle/pulled
for nb in "${NBS[@]}"; do
  d="$out/$nb"; mkdir -p "$d"
  if uv run kaggle kernels pull "$nb" -p "$d" -m >/dev/null 2>&1; then
    uv run python - "$d" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
m = json.loads((d / "kernel-metadata.json").read_text())
lines = [f"{k}: {m.get(k)}" for k in ("id", "title", "enable_gpu", "enable_internet", "competition_sources",
                                      "dataset_sources", "kernel_sources", "model_sources")]
(d / "inputs.txt").write_text("\n".join(lines) + "\n")
print("\n  ".join(lines))
PY
    echo "OK   $nb"
  else
    echo "FAIL $nb (private, renamed or deleted?)"
  fi
done
du -sh "$out"
