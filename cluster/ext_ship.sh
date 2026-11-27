#!/usr/bin/env bash
# Step 4 of extending Engine 1's pool: the merged pool's changed files (cluster/pool_ext_cases.sh builds it on a GPU
# node's scratch) as the PRIVATE Kaggle dataset robertomanea/casmi26-pool-ext, flat and prefixed ext_ (so V16's
# find() never picks them up instead of the shipped files), with EXT_MANIFEST.json (hashes, which file replaces
# which) and scripts/ext_apply.py, which the notebook runs (scripts/ship_ext_dg16.sh). A GPU job only because V16's
# data sits on the GPU nodes' scratch.
#   bash cluster/submit.sh --name extship --gpus 1 --cpus 8 --mem 64 --hours 3 --no-stage -- bash cluster/ext_ship.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
new="$CASMI_RESULTS/pool_ext/new"
grep -q '"passed": true' "$new/report.json" || { echo "pool_ext self-test did not pass" >&2; exit 3; }
echo "== external reference spectra in the extended c2e/c2 runs (must say 'added', as on the shipped pool):"
grep -h "external reference spectra" "$CASMI_RESULTS"/logs/dg16chk-full1ABDpc-ext-gold-silver-c2e-f0.log \
  "$CASMI_RESULTS"/logs/dg16chk-full1ABDpc-gold-silver-c2e-f0.log 2>/dev/null | sort | uniq -c || true
dg16_master > /dev/null
ext="$CASMI_NODE/pool_ext/coco-bio-pubchemlite"
if [ ! -f "$ext/overrides.txt" ] || [ "$new/new_meta.parquet" -nt "$ext/overrides.txt" ]; then
  rm -rf "$ext"
  uv run python -m casmi26.pool_ext merge --master "$CASMI_MASTER" --new "$new" --sources coco,bio,pubchemlite --out "$ext"
fi
d="$CASMI_NODE/pool-ext-dataset"; rm -rf "$d"; mkdir -p "$d"
uv run python - "$ext" "$d" "$(git rev-parse HEAD)" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
ext, d, commit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
m = json.loads((ext / "merge.json").read_text())
man = {"rows": m["rows"], "new": m["new"], "commit": commit, "pool": {}, "res": {}, "pop": {}, "sha256": {}}
for line in (ext / "overrides.txt").read_text().split():
    rel, path = line.split("=", 1)
    name = rel.rsplit("/", 1)[-1]
    if "/casmi26-v2-pool/" in rel:
        kind, key, flat = "pool", name, "ext_" + name
    elif "/fe_v4/res/" in rel:
        sub = rel.split("/fe_v4/res/", 1)[1]
        kind, key, flat = "res", sub, "ext_" + sub.replace("/", "__")
    elif name in ("pool_lsid.npy", "pool_lpmid.npy"):
        kind, key, flat = "pop", name, "ext_" + name
    else:
        raise SystemExit(f"unexpected override {rel}")
    os.link(path, d / flat) if os.stat(path).st_dev == os.stat(d).st_dev else __import__("shutil").copy(path, d / flat)
    h = hashlib.sha256()
    with open(d / flat, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    man[kind][key] = flat
    man["sha256"][flat] = h.hexdigest()
assert len(man["pool"]) == 4 and len(man["res"]) == 15 and len(man["pop"]) == 2, {k: len(man[k]) for k in ("pool", "res", "pop")}
assert man["sha256"][man["pool"]["pool_meta.parquet"]] == m["pool_meta_sha256"]
(d / "EXT_MANIFEST.json").write_text(json.dumps(man, indent=1))
print(json.dumps({k: man[k] for k in ("rows", "new", "pool", "pop")}, indent=1))
PY
cp scripts/ext_apply.py "$d/ext_apply.py"
du -sh "$d"
bash cluster/upload_models.sh robertomanea/casmi26-pool-ext "casmi26 pool extension" "$d"
