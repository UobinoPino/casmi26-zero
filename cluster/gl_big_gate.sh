#!/usr/bin/env bash
# The first measurement of the PubChem lane (plan, step 3b), before anything is trained for it: does the pipeline's
# GLACIER still find the answer when the window holds hundreds of structures of the SAME formula? The gold molecules
# and spectra of cluster/gl_lib_gate.sh (its folder must exist: job glgate); decoys = the same-formula structures of the
# 67M natural-product-like library (np67_index.parquet from cluster/c3_np67idx.sh), up to BIG_CAP per molecule, plus the
# COCONUT candidates already judged there. GLACIER runs exactly as in gl_lib_gate.sh (gl_fuse.run_gl, --any-rdkit),
# 100 candidates per item as there, in batches; every batch is saved, a job queued again continues.
#   bash cluster/submit.sh --name glbig --host gpu01 --gpus 1 --cpus 16 --mem 64 --hours 5 --no-stage -- bash cluster/gl_big_gate.sh
#   BIG_CAP=1000 candidates per molecule | BIG_HOURS=4.2 GLACIER's time; what is scored by then is kept and the table
#   is printed on it (molecules in random order: a part of them is an unbiased sample) | BIG_TAG=v1 | GATE_TAG=v1
# Reading (plan, 3b: first from 14% to at least 30%, top 25 at least 80%):
#   'all isomers' first >= 0.30 and top25 >= 0.80   the simulator can judge a formula window: the lane is engineering
#                                                   (formula, prefilter, time), no new model
#   first < 0.15                                    it cannot: a judge of another family has to be trained first
# The gold structures may have been in GLACIER's training: read the numbers as the best case.
# Result: the log (BUILD, GLBIG lines, a table) and $CASMI_RESULTS/gl_big_gate/<tag>/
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
S="$CASMI_RESULTS/gl_lib_gate/${GATE_TAG:-v1}"
[ -s "$S/truth.json" ] && [ -s "$S/test.parquet" ] && [ -s "$S/cands.json" ] || { echo "no finished gate folder at $S: run cluster/gl_lib_gate.sh first"; exit 2; }
X="/scratch_local/$USER/c3/np67idx"; I="$X/np67_index.parquet"
if [ ! -s "$I" ]; then                       # the index is also the private Kaggle dataset: fetch it from there
  echo "[$(date -Is)] no $I on $(hostname): downloading robertomanea/casmi26-np67"
  mkdir -p "$X"; uv run --group dev kaggle datasets download robertomanea/casmi26-np67 -p "$X" --unzip || true
fi
[ -s "$I" ] || { echo "no 67M index at $I and the download failed: bash cluster/c3_np67idx.sh builds it (4 h)"; exit 2; }
G="$CASMI_RESULTS/gl_big_gate/${BIG_TAG:-v1}"; mkdir -p "$G"
P="${CASMI_CPUS:-16}"
if [ ! -s "$G/build.json" ]; then
  uv run python "$here/gl_lib_gate.py" build-big --src "$S" --index "$I" --out "$G" --cap "${BIG_CAP:-1000}" \
    --procs "$((P > 4 ? P - 2 : 2))" || { echo "BUILD FAILED"; exit 1; }
fi
cat "$G/build.json"; echo
"$CASMI_NODE/kenv/bin/python" - "$G" "$ICE" "$GL" "$CASMI_NODE/gate_site" "${BIG_HOURS:-4.2}" "${BIG_BATCH:-12000}" <<'PY'
import json, os, shutil, sys, time, traceback
import numpy as np
import pandas as pd
G, ICE, GL, SITE = sys.argv[1:5]
budget = float(sys.argv[5]) * 3600; batch_n = int(sys.argv[6]); t_start = time.time()
sys.path.insert(0, ICE); sys.path.insert(0, GL)
import fuse, gl_fuse
te = pd.read_parquet(os.path.join(G, "test.parquet"))
cands = json.load(open(os.path.join(G, "cands.json")))
out = os.path.join(G, "gl.json")
done = json.load(open(out)) if os.path.exists(out) else {}
te["molecule_id"] = te.molecule_id.astype(str)
rows_of = {m: g for m, g in te[te.adduct == "[M+H]+"].groupby("molecule_id", sort=True)}
todo = [m for m in sorted(cands) if m in rows_of and m not in done]
order = [todo[i] for i in np.random.default_rng(0).permutation(len(todo))]
print("molecules to judge", len(todo), "| already done", len(done), "| candidates", sum(len(cands[m]) for m in todo), flush=True)
batches, cur, n = [], [], 0
for m in order:                                   # whole molecules per batch
    cur.append(m); n += len(cands[m])
    if n >= batch_n:
        batches.append(cur); cur, n = [], 0
if cur:
    batches.append(cur)
fails, scored = 0, 0
for b, mols in enumerate(batches):
    used = time.time() - t_start
    if b and used + used / b > budget:            # the next batch would end after the budget
        print(f"time budget: stopping before batch {b + 1} of {len(batches)}", flush=True); break
    # 100 candidates per item, as in the gate that ran: each slice is a molecule of its own (id 'key#k') with the
    # molecule's spectra, so the items are built by the pipeline's own build_ice_input
    parts, sub_c = [], {}
    for m in mols:
        for k in range(0, len(cands[m]), 100):
            g = rows_of[m].copy(); mid = f"{m}#{k // 100}"
            g["molecule_id"] = mid; g["spectrum_id"] = g.spectrum_id.astype(str) + f"#{k // 100}"
            parts.append(g); sub_c[mid] = cands[m][k:k + 100]
    items = fuse.build_ice_input(pd.concat(parts, ignore_index=True), sub_c)
    items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
    items = [it for it in items if it["spectra"]]
    w = os.path.join(G, "work_gl", f"b{b:03d}"); t0 = time.time(); n_c = sum(len(cands[m]) for m in mols)
    try:
        sc = gl_fuse.run_gl(GL, items, workdir=w, device="cuda", budget_s=0, site=SITE,
                            wheels=os.path.join(ICE, "wheels"), extra_args=["--any-rdkit"])
    except Exception:
        fails += 1
        print(f"batch {b + 1} FAILED after {time.time() - t0:.0f}s:\n{traceback.format_exc()[-2500:]}", flush=True)
        if fails >= 3:
            print("three batches failed: stopping", flush=True); break
        continue
    part = {}
    for mid, d in (sc or {}).items():
        part.setdefault(str(mid).rsplit("#", 1)[0], {}).update(d or {})
    k = 0
    for m in mols:
        if m in part:
            done[m] = part[m]; k += sum(v is not None for v in part[m].values())
    if k == 0:                                    # nothing usable came back: do not spend the night on it
        fails += 1
        print(f"batch {b + 1}: NO score for its {len(mols)} molecules; items {len(items)}, returned ids {list(sc or {})[:3]}", flush=True)
        if fails >= 2:
            print("two batches without scores: stopping", flush=True); break
        continue
    json.dump(done, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    scored += k
    print(f"batch {b + 1}/{len(batches)}: {len(mols)} molecules, {n_c} candidates, {k} scores, {time.time() - t0:.0f}s "
          f"({n_c / max(1.0, time.time() - t0):.1f} structures/s) | molecules done {len(done)}", flush=True)
    shutil.rmtree(w, ignore_errors=True)
print(f"GLACIER: {len(done)} molecules in gl.json, {scored} new scores, {time.time() - t_start:.0f}s", flush=True)
PY
[ -s "$G/gl.json" ] || { echo "GLACIER left no scores"; exit 1; }
uv run python "$here/gl_lib_gate.py" score-big --dir "$G" --judge gl
