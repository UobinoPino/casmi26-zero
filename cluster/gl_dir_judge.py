"""The pipeline's GLACIER on the candidates of a folder: G/cands.json {molecule: [SMILES]} and G/test.parquet (the
molecules' [M+H]+ spectra) -> G/gl.json {molecule: {SMILES: score}}. The stage of cluster/gl_big_gate.sh as a file of
its own (cluster/gl_pc_gate.sh uses it): gl_fuse.run_gl exactly as the pinned notebook, --any-rdkit, 100 candidates per
item (each slice a molecule 'key#k' built by the pipeline's own build_ice_input), batches of whole molecules, gl.json
saved after every batch, a job queued again continues. Run with the notebook's environment (kenv).
    python gl_dir_judge.py G ICE_DIR GL_DIR SITE HOURS BATCH
"""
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
sys.exit(0 if done else 1)
