#!/usr/bin/env bash
# Isomer-ranking gate (casmi26.isomer_gate): V16's own ICEBERG / GLACIER runners score the fold-0 held-out Enveda
# molecules' true structure + same-formula decoys from Engine 1's pool, once per model:
#   ice        shipped ICEBERG                    ice_ft   ICEBERG intensity fine-tune (enveda/ice-i-f0-best)
#   gl         shipped GLACIER                    gl_ft    GLACIER fine-tune (enveda/gl-f0)
#   gl_ctr     GLACIER contrastive fine-tune (enveda/glc-f0)
# exactly as V16 calls them (fuse.build_ice_input, run_ice / run_gl, --any-rdkit; GLACIER on [M+H]+ only), then MRR of
# the true structure overall and by how close each molecule is to the fine-tuning set. On a GPU node holding V16's data
# and the ms-pred data (gpu01).
#   bash cluster/submit.sh --name gate --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 4 --no-stage -- bash cluster/isomer_gate.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
source "$here/mspred_env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null
bash cluster/kaggle_nb.sh > /dev/null           # the notebook's environment (its python runs the runners, as on Kaggle)
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
G="$CASMI_RESULTS/isomer_gate${GATE_SUFFIX:-}"; mkdir -p "$G"     # GATE_LIBS=enveda-np-examples GATE_SUFFIX=_np: query those spectra only
M="/work/$USER/mspred-models/enveda"
if [ ! -f "$G/build.json" ]; then
  uv run python -m casmi26.isomer_gate build --train "/work/$USER/casmi-data/competition/train.parquet" \
    --data "$MSPRED_DATA/enveda" --pool "$(find "$B" -name pool_meta.parquet | head -1)" --out "$G" --decoys "${DECOYS:-30}" --libs "${GATE_LIBS:-enveda-180,enveda-np-examples}"
fi
cat "$G/build.json"
# ICEBERG package copy with the fine-tuned weights (as scripts/ice_ft_apply.py does on Kaggle)
ICE="$(dirname "$(find "$B" -name ice_runner.py | head -1)")"; GL="$(dirname "$(find "$B" -name gl_runner.py | head -1)")"
FT="$CASMI_NODE/gate_ice_ft"; rm -rf "$FT"; mkdir -p "$FT"
(cd "$ICE" && find . \( -type f -o -type l \) | while read -r f; do mkdir -p "$FT/$(dirname "$f")"; ln -sfn "$ICE/$f" "$FT/$f"; done)
ln -sfn "$M/ice-i-f0-best/gen.pt" "$FT/ckpt/gen.pt"; ln -sfn "$M/ice-i-f0-best/inten.pt" "$FT/ckpt/inten.pt"
"$CASMI_NODE/kenv/bin/python" - "$G" "$ICE" "$FT" "$GL" "$M" "$CASMI_NODE/gate_site" <<'PY'
import json, os, sys, time
import pandas as pd
G, ICE, FT, GL, M, SITE = sys.argv[1:7]
sys.path.insert(0, ICE); sys.path.insert(0, GL)
import fuse, gl_fuse
te = pd.read_parquet(os.path.join(G, "test.parquet"))
cands = json.load(open(os.path.join(G, "cands.json")))
items = fuse.build_ice_input(te, cands)
gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
gl_items = [it for it in gl_items if it["spectra"]]
print("items", len(items), "GLACIER items", len(gl_items), "candidates", sum(len(it["cands"]) for it in items), flush=True)
runs = {
    "ice": lambda w: fuse.run_ice(ICE, items, workdir=w, device="cuda", budget_s=0, site=SITE, extra_args=["--any-rdkit"]),
    "ice_ft": lambda w: fuse.run_ice(FT, items, workdir=w, device="cuda", budget_s=0, site=SITE, extra_args=["--any-rdkit"]),
    "gl": lambda w: gl_fuse.run_gl(GL, gl_items, workdir=w, device="cuda", budget_s=0, site=SITE,
                                   wheels=os.path.join(ICE, "wheels"), extra_args=["--any-rdkit"]),
    "gl_ft": lambda w: gl_fuse.run_gl(GL, gl_items, workdir=w, device="cuda", budget_s=0, site=SITE, wheels=os.path.join(ICE, "wheels"),
                                      extra_args=["--any-rdkit", "--ckpt", os.path.join(M, "gl-f0", "glacier.pt")]),
    "gl_ctr": lambda w: gl_fuse.run_gl(GL, gl_items, workdir=w, device="cuda", budget_s=0, site=SITE, wheels=os.path.join(ICE, "wheels"),
                                       extra_args=["--any-rdkit", "--ckpt", os.path.join(M, "glc-f0", "glacier.pt")]),
}
for name, f in runs.items():
    out = os.path.join(G, f"{name}.json")
    if os.path.exists(out):
        continue
    t0 = time.time()
    sc = f(os.path.join(G, f"work_{name}"))
    json.dump(sc, open(out, "w"))
    n = sum(v is not None for m in sc.values() for v in m.values())
    print(f"{name}: {len(sc)} molecules, {n} scores, {time.time() - t0:.0f}s", flush=True)
PY
args=(); for n in ice ice_ft gl gl_ft gl_ctr; do [ -s "$G/$n.json" ] && args+=(--run "$n=$G/$n.json"); done
uv run python -m casmi26.isomer_gate score --dir "$G" "${args[@]}" --eval "$CASMI_RESULTS/splits/splitk_eval.csv"
