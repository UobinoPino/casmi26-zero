#!/usr/bin/env bash
# The baseline from 2026-11-24: the public 0.509 notebook ("47.7M virtual natural products") = the public 0.500 stack
# + NPX + E180X + a last cell that adds candidates from the one-step derivatives of the candidate pool (its author's
# datasets casmi26-vt0, casmi26-vtlp and casmi-scorer-x1full, and bgunshui's scorer v2). It also drops the 117
# external-library rows that come from GNPS-NIST14-MATCHES. experiments/kaggle/nb/base_0509s.ipynb is the copy that is
# shipped: the notebook as published, outputs cleared, the pinned-sources cell compressed (the compressed cell of
# base_0500s.ipynb, which decodes to the public cell byte for byte): under Kaggle's 1 MB.
# The inputs are the public notebook's own, read from its metadata; the run stops before the push if the tier's
# datasets are not among them (without them the last cell fails and the scoring run silently keeps the 0.505 lists).
#   [S509=owner/slug or the notebook's address] bash scripts/ship_base0509.sh > kout-logs/casmi26-base0509.log 2>&1; tail -n 40 kout-logs/casmi26-base0509.log
#   E180X=11  the E180X cell replaced by version 1.1 of the public 0.505 notebook (scripts/cells/e180x_11.py): the
#             common-compound exemption and the commercial screening libraries; kernel casmi26-base0509-e11
#   NB / SLUG / MSG, APPEND_CELL=FILE.py and ADD_DATASETS as in scripts/adopt_file.sh; "OLD=>NEW" arguments edit the notebook.
set -uo pipefail
cd "$(dirname "$0")/.."
SRC="${S509:-ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products}"
SRC="${SRC#*kaggle.com/code/}"; SRC="${SRC%%\?*}"; SRC="${SRC%/}"
NB="${NB:-experiments/kaggle/nb/base_0509s.ipynb}"; EX="${E180X:-}"
SLUG="${SLUG:-casmi26-base0509${EX:+-e$EX}}"
MSG="${MSG:-public 0.509 notebook (0.500 stack + NPX + E180X + virtual natural-product tier), slim copy${EX:+, E180X 1.1 in place of 1.0}}"
[ -s "$NB" ] || { echo "no notebook file $NB"; exit 1; }
d="/tmp/ship-$SLUG-meta"; rm -rf "$d"; mkdir -p "$d"
uv run kaggle kernels pull "$SRC" -p "$d" -m >/dev/null || { echo "could not pull $SRC: give the public notebook's address with S509=..."; exit 1; }
uv run python - "$d/kernel-metadata.json" <<'PY' || exit 1
import json, sys
m = json.load(open(sys.argv[1])); ds = [x for x in m.get("dataset_sources", []) if x.strip()]
print("source", m.get("id"), "|", len(ds), "datasets |", "kernels", m.get("kernel_sources"))
need = ["casmi26-vt0", "casmi26-vtlp", "casmi-scorer-x1full", "scorer-v2"]
miss = [n for n in need if not any(n in x for x in ds)]
if miss:
    print("the source's metadata does not list:", ", ".join(miss), "(private, deleted, or another notebook): not shipped"); print("datasets:", " ".join(ds)); sys.exit(1)
PY
if [ -n "$EX" ]; then
  [ "$EX" = 11 ] || { echo "E180X=$EX: only 11 is known"; exit 1; }
  tmp="/tmp/$SLUG.ipynb"
  uv run python - "$NB" scripts/cells/e180x_11.py "$tmp" <<'PY' || exit 1
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8")); new = open(sys.argv[2], encoding="utf-8").read()
hit = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Ours: E180X ")]
assert len(hit) == 1, f"expected one E180X cell, found {hit}"
assert "".join(nb["cells"][-1]["source"]).startswith("# ===== VIRTUAL NATURAL-PRODUCT TIER"), "the tier cell is not the last one"
assert new.startswith("# ===== Ours: E180X 1.1 "), "scripts/cells/e180x_11.py is not the 1.1 cell"
nb["cells"][hit[0]]["source"] = new.splitlines(True)
json.dump(nb, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"E180X cell (cell {hit[0]}) replaced by version 1.1 -> {sys.argv[3]}")
PY
  NB="$tmp"
fi
FORCE_GPU=1 ADD_KERNELS="popwenman/casmi26-scorer-train-v80" bash scripts/adopt_file.sh "$SRC" "$SLUG" "$MSG" "$NB" "$@"   # "$@": notebook edits "OLD=>NEW"
rc=$?
echo "== the tier cell, NPX and E180X in the commit run"
grep -ho '\[vt\][^"\\]*\|NPX[^"\\]*\|E180X[^"\\]*\|dropped [0-9]* NIST[^"\\]*' "kout-$SLUG"/*.log 2>/dev/null | cut -c1-220 | tail -n 24
exit "$rc"
