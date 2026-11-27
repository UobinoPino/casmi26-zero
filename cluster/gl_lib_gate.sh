#!/usr/bin/env bash
# Does ICEBERG add to GLACIER on the library's candidates? (cluster/gl_lib_gate.py) The gold structures with an [M+H]+
# spectrum, candidates from the packed library by mass, judged three ways on the same candidates: the library search
# of the probe cell, the pipeline's GLACIER and the pipeline's ICEBERG (run exactly as cluster/isomer_gate.sh runs
# them: fuse.build_ice_input, run_gl / run_ice, --any-rdkit), and their fusions. The answer decides whether ICEBERG is
# worth any GPU time on this lane; it needs the packed library on this node (cluster/gl_lib_pack.sh).
#   bash cluster/submit.sh --name glgate --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 8 --no-stage -- bash cluster/gl_lib_gate.sh
#   GATE_CAP=100 candidates per molecule | GATE_ICE_S=21600 seconds ICEBERG may use (what it scored by then is kept)
#   GATE_TAG=v1 the folder under $CASMI_RESULTS/gl_lib_gate | GATE_RUNS="gl ice"
# Queued again as it is, it keeps what is done (build, gl.json, ice.json) and only runs what is missing: the tables
# again and the margin table of the decision cell (no GPU needed then: --cpus 4 --mem 16 --hours 1).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null || { echo "V16's data is not on this node (dg16_master failed)"; exit 2; }
bash cluster/kaggle_nb.sh > /dev/null || { echo "the notebook's environment could not be built"; exit 2; }
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
ICE="$(dirname "$(find "$B" -name ice_runner.py 2>/dev/null | head -1)")"; GL="$(dirname "$(find "$B" -name gl_runner.py 2>/dev/null | head -1)")"
[ -f "$GL/gl_runner.py" ] && [ -f "$ICE/ice_runner.py" ] || { echo "gl_runner.py or ice_runner.py not found under $B"; exit 2; }
D="/scratch_local/$USER/glsim-ds"
[ -s "$D/gl_lib_mass.npy" ] || { echo "no packed library at $D on $(hostname): run cluster/gl_lib_pack.sh first (PACK_UPLOAD=0 is enough)"; exit 2; }
G="$CASMI_RESULTS/gl_lib_gate/${GATE_TAG:-v1}"; mkdir -p "$G"
P="${CASMI_CPUS:-16}"
if [ ! -s "$G/build.json" ]; then
  uv run python "$here/gl_lib_gate.py" build --lib "$D" --cell scripts/cells/gl_lib_probe.py \
    --train "/work/$USER/casmi-data/competition/train.parquet" --out "$G" --cap "${GATE_CAP:-100}" \
    --procs "$((P > 4 ? P - 2 : 2))" || { echo "BUILD FAILED"; exit 1; }
fi
cat "$G/build.json"; echo
"$CASMI_NODE/kenv/bin/python" - "$G" "$ICE" "$GL" "$CASMI_NODE/gate_site" "${GATE_ICE_S:-21600}" ${GATE_RUNS:-gl ice} <<'PY'
import json, os, sys, time, traceback
import pandas as pd
G, ICE, GL, SITE, ICE_S = sys.argv[1:6]
want = sys.argv[6:]
sys.path.insert(0, ICE); sys.path.insert(0, GL)
import fuse, gl_fuse
te = pd.read_parquet(os.path.join(G, "test.parquet"))
cands = json.load(open(os.path.join(G, "cands.json")))
items = fuse.build_ice_input(te, cands)
gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
gl_items = [it for it in gl_items if it["spectra"]]
print("items", len(items), "GLACIER items", len(gl_items), "candidates", sum(len(it["cands"]) for it in items), flush=True)
runs = {
    "gl": lambda w: gl_fuse.run_gl(GL, gl_items, workdir=w, device="cuda", budget_s=0, site=SITE,
                                   wheels=os.path.join(ICE, "wheels"), extra_args=["--any-rdkit"]),
    "ice": lambda w: fuse.run_ice(ICE, items, workdir=w, device="cuda", budget_s=int(float(ICE_S)), site=SITE, extra_args=["--any-rdkit"]),
}
for name in want:
    out = os.path.join(G, f"{name}.json")
    if name not in runs or os.path.exists(out):
        continue
    t0 = time.time()
    try:
        sc = runs[name](os.path.join(G, f"work_{name}"))
    except Exception:
        print(f"{name} FAILED after {time.time() - t0:.0f}s:\n{traceback.format_exc()[-3000:]}", flush=True)
        continue
    json.dump(sc, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    n = sum(v is not None for m in sc.values() for v in m.values())
    print(f"{name}: {len(sc)} molecules, {n} scores, {time.time() - t0:.0f}s", flush=True)
PY
uv run python "$here/gl_lib_gate.py" score --dir "$G" --run "lib=$G/lib.json" --run "gl=$G/gl.json" --run "ice=$G/ice.json"
# the gate's first calibration from the pipeline's GLACIER scores: the margin a new candidate needs for rank 1 or 2
# GATE_JUDGES="gl gl+lib" prints the full table for each of them (a+b = the mean of the judges' scores)
for j in ${GATE_JUDGES:-gl}; do
  uv run python "$here/gl_lib_gate.py" margins --dir "$G" --judge "$j"
done
# which judge, or mean of judges, makes the best gate at equal false alarms
uv run python "$here/gl_lib_gate.py" compare --dir "$G"
