#!/usr/bin/env bash
# How V16's popularity prior aligns its pool_lsid / pool_lpmid with Engine 1's pool rows (for casmi26.pool_ext):
# the dataset's descriptions and join notes, its files, and PubChem rows next to a few pool structures.
#   bash cluster/submit.sh --name popprobe --gpus 1 --cpus 4 --mem 32 --hours 1 --no-stage --wait -- bash cluster/pop_probe.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null
uv run python - "$CASMI_MASTER" <<'PY'
import json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
M = Path(sys.argv[1]) / "datasets"
def find(name):
    return [Path(d) / name for d, _, fs in os.walk(M, followlinks=True) if name in fs]
for n in ["pool_lsid.npy", "pool_lpmid.npy", "pc_lsid.npy", "pc_smiles.npy", "pc_mass.npy", "aligned_public_priors.py"]:
    print("WHERE", n, [str(p.relative_to(M)) for p in find(n)])
pop = find("pool_lsid.npy")[0].parent
print("== files in", pop.relative_to(M))
for p in sorted(pop.iterdir()):
    s = f"{p.name} {p.stat().st_size:,}"
    if p.suffix == ".npy":
        try:
            a = np.load(p, mmap_mode="r"); s += f" {a.dtype} {a.shape}"
        except Exception as e:
            s += f" ({type(e).__name__})"
    print(" ", s)
for n in ["FILE_DESCRIPTIONS.json", "JOIN_NOTES.json", "FORMULA_JOINS.json", "MANIFEST.json", "MANIFEST_ANNOTATIONS.json", "COVERAGE_SOURCES.json"]:
    for p in find(n):
        if pop not in p.parents and p.parent != pop:
            continue
        t = p.read_text(errors="replace")
        print(f"== {p.name} ({len(t)} chars)")
        try:
            j = json.loads(t)
            items = j.items() if isinstance(j, dict) else enumerate(j)
            for k, v in items:
                sv = json.dumps(v)
                if n in ("JOIN_NOTES.json", "FORMULA_JOINS.json", "MANIFEST.json") or re.search(r"pool|lsid|lpmid|join|key|align|ik14|inchi", str(k) + sv, re.I):
                    print(f"  {k}: {sv[:700]}")
        except ValueError:
            print(t[:3000])
for p in find("aligned_public_priors.py"):
    lines = p.read_text(errors="replace").splitlines()
    print(f"== {p.name}: lines with pool / key / join / align")
    for i, l in enumerate(lines):
        if re.search(r"def |pool|ik14|inchi|key|join|align|searchsorted|smiles", l, re.I):
            print(f"  {i+1}: {l[:160]}")
# PubChem rows around a few pool structures that have a shipped popularity value
pm_path = [p for p in find("pool_meta.parquet") if "casmi26-v2-pool" in str(p)][0]
pm = pd.read_parquet(pm_path, columns=["key", "smiles", "mass", "src"])
ls = np.load(pop / "pool_lsid.npy"); lp = np.load(pop / "pool_lpmid.npy")
print("== pool_lsid > 0:", float((ls > 0).mean()), "pool_lpmid > 0:", float((lp > 0).mean()), "dtypes", ls.dtype, lp.dtype)
pcd = find("pc_smiles.npy")[0].parent
pm_mass = np.load(pcd / "pc_mass.npy", mmap_mode="r"); off = np.load(pcd / "pc_off.npy", mmap_mode="r")
buf = np.load(pcd / "pc_smiles.npy", mmap_mode="r")
pcl = np.load(find("pc_lsid.npy")[0], mmap_mode="r")
print("pc rows", len(pm_mass), pm_mass.dtype, "off", off.dtype, off.shape, "buf", buf.dtype, buf.shape, "pc_lsid", pcl.dtype, pcl.shape)
print("pc_mass sorted (sampled):", bool(np.all(np.diff(np.asarray(pm_mass[::max(1, len(pm_mass)//200000)], np.float64)) >= 0)))
def pcs(j):
    return bytes(buf[off[j]:off[j+1]]).decode(errors="replace") if buf.dtype.kind != "S" else buf[j].decode()
for j in np.random.default_rng(0).choice(len(pm_mass), 5, replace=False):
    print("  pc row", j, float(pm_mass[j]), pcs(j)[:120], "lsid", float(pcl[j]))
rng = np.random.default_rng(1)
for i in rng.choice(np.flatnonzero(ls > 0), 6, replace=False):
    m = float(pm.mass.iat[i])
    a, b = np.searchsorted(pm_mass, m - 2e-3), np.searchsorted(pm_mass, m + 2e-3)
    print(f"== pool row {i} key {pm.key.iat[i]} src {pm.src.iat[i]} mass {m:.6f} lsid {float(ls[i])} lpmid {float(lp[i])}")
    print("   smiles", pm.smiles.iat[i][:150])
    print(f"   pc window ±2 mDa: {b-a} rows; same lsid value in window: {int(np.sum(np.asarray(pcl[a:b]) == ls[i]))}")
    for j in range(a, min(b, a + 400)):
        if pcl[j] == ls[i]:
            print(f"     row {j} mass {float(pm_mass[j]):.6f} {pcs(j)[:150]}")
PY
