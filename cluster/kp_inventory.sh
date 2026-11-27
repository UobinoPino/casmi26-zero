#!/usr/bin/env bash
# What the KP repair will read, as it is on the cluster: the 0.492's natural-product pool (COCONUT, ChEBI + LIPID MAPS,
# PubChemLite), the external spectral libraries (MassBank harmonised, Takumu Hata extlib, the knowledge table's external
# spectra) and every copy of the popularity dataset (arrays, lengths: which copy trained the rankers). Prints only.
#   bash cluster/submit.sh --name kpinv --host gpu01 --gpus 1 --cpus 4 --mem 32 --hours 1 --no-stage -- bash cluster/kp_inventory.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
kenv="$CASMI_NODE/kenv"
roots=(/scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets /work/"$USER"/casmi-data/datasets)
for r in "${roots[@]}"; do echo "== $r"; ls "$r" 2>/dev/null | tr '\n' ' '; echo; for o in "$r"/*; do [ -d "$o" ] && echo "  $(basename "$o"): $(ls "$o" | tr '\n' ' ')"; done; done
"$kenv/bin/python" - "${roots[@]}" <<'PY'
import glob, os, pickle, sys
import numpy as np, pyarrow.parquet as pq
roots = sys.argv[1:]
def hits(*pats):
    out = []
    for r in roots:
        for p in pats:
            out += glob.glob(os.path.join(r, "**", p), recursive=True)
    return sorted(set(out))
def show(p):
    try:
        if p.endswith(".parquet"):
            f = pq.ParquetFile(p)
            print(f"  {p}\n    rows {f.metadata.num_rows:,} | columns {f.schema_arrow.names[:40]}")
        elif p.endswith(".npy"):
            a = np.load(p, mmap_mode="r"); print(f"  {p}\n    shape {a.shape} dtype {a.dtype}")
        elif p.endswith(".npz"):
            z = np.load(p, allow_pickle=True); print(f"  {p}\n    arrays {[(k, z[k].shape) for k in z.files][:20]}")
        elif p.endswith(".pkl"):
            o = pickle.load(open(p, "rb"))
            print(f"  {p}\n    " + (str({k: (type(v).__name__, len(v) if hasattr(v, '__len__') else v) for k, v in o.items()}) if isinstance(o, dict) else type(o).__name__))
        else:
            print(f"  {p} ({os.path.getsize(p):,} bytes)")
    except Exception as e:
        print(f"  {p}: {e!r}")
print("\n#### natural-product pool (COCONUT, ChEBI + LIPID MAPS, PubChemLite)")
for p in hits("coco_*.npy", "coco_*.pkl", "coco*.parquet", "bio_*", "pool_712k*", "*pubchemlite*", "*PubChemLite*"):
    show(p)
for d in hits("*pubchemlite*"):
    if os.path.isdir(d):
        for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True))[:20]:
            if os.path.isfile(p): show(p)
print("\n#### external spectral libraries")
for p in hits("ext_meta.parquet", "ext_mz.npy", "ext_in.npy", "ext_mass.parquet", "*massbank*harmon*.parquet", "*MassBank*.parquet"):
    show(p)
for d in hits("*massbank*"):
    if os.path.isdir(d):
        for p in sorted(glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True))[:6]: show(p)
for d in hits("external_reference_spectra"):
    print("  knowledge table:", d)
    for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True))[:30]:
        if os.path.isfile(p): show(p)
print("\n#### popularity copies (which arrays, which lengths)")
for p in hits("pc_lsid.npy"):
    d = os.path.dirname(p)
    arrs = sorted(os.path.basename(x) for x in glob.glob(os.path.join(d, "pc_*.npy")))
    n = np.load(p, mmap_mode="r").shape
    print(f"  {d}\n    pc_lsid {n} | {len(arrs)} arrays: {arrs}")
print("\n#### PubChem tier copies")
for p in hits("pc_mass.npy"):
    print(f"  {p} {np.load(p, mmap_mode='r').shape}")
PY
