# casmi26 probe cell, appended after the 0.509 base's last cell, the virtual tier (scripts/ship_0509_vtgl_probes.sh
# writes PROBE_MODE above this line): GLACIER as the judge of the tier's candidates.
# Why. Board, 2026-11-26: the tier's candidates that the list given to the tier did not hold score 0.020 on their own
# (probe vtnew) and the tier's merge rule adds 0.004 of that to the 0.505 list. The tier orders its candidates by the
# fingerprint model alone; GLACIER, the pipeline's strongest judge (without it 0.406 instead of 0.464), never sees them.
# On the cluster GLACIER simulates 29 structures a second on one L4, so all the candidates the tier keeps (50 a
# molecule) cost minutes.
# What. For every molecule the tier's new candidates (vt_lists.json; key not in the list the tier was given, tier
# order) are scored by GLACIER exactly as the pinned pipeline scores its own lists (fuse.build_ice_input, [M+H]+
# spectra only, gl_fuse.run_gl in a process of its own, the pipeline's simulator site), then submission.csv is
# rewritten as a probe, comparable with vtnew (0.020) and vtnew1:
#   vtgl   the new candidates in GLACIER's order (no GLACIER score for the molecule: the tier's order), top 25
#   vtgl1  only the first of that order
#   vtglf  the two orders fused: rank in the tier + rank by GLACIER, top 25
# A probe of the wrong thing must never be scored as if it were the right one:
#   commit run    any problem raises (no submission). GLACIER must score every molecule that has an [M+H]+ spectrum.
#   scoring run   the tier's lists must be there (else the notebook stops, like vtnew). If GLACIER does not score at
#                 least 80% of the molecules that have an [M+H]+ spectrum (crash, time), EVERY answer is the
#                 placeholder: the board shows 0.000, which reads "GLACIER did not run", not a result.
# In a fast commit the pipeline is skipped and its simulator site does not exist: the worker then builds it as the
# pinned pipeline does (its _claw_preseed_site, copied below). The tier's 12 commit molecules carry 50 candidates each.
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PLACEHOLDER = "C"
VTGL_MODES = ("vtgl", "vtgl1", "vtglf")

VG_WORKER_SRC = r'''
import glob, json, math, os, shutil, subprocess, sys, time


def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def simulator_rdkit_wheel(pkg):                      # the pinned pipeline's own function
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*")))
    external = sorted(glob.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl", recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix(".ice")
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == "2025.3.6" and compatible.intersection(tags):
            return path
    raise FileNotFoundError(f"no RDKit 2025.3.6 wheel for this Python among {bundled + external}")


def preseed_site(pkg, site):                         # the pinned pipeline's _claw_preseed_site
    srcs = sorted(glob.glob(os.path.join(pkg, "wheels", "*.whl.ice")) + glob.glob(os.path.join(pkg, "wheels", "*.whl")))
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
    keep = keep + [simulator_rdkit_wheel(pkg)]
    os.makedirs(site, exist_ok=True)
    wdir = os.path.join(site, ".wheels")
    os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w)[:-4] if w.endswith(".ice") else os.path.basename(w))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
                        "--disable-pip-version-check", "--upgrade", "--target", site] + whl,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise RuntimeError("site preseed: pip failed: " + (r.stdout or "")[-600:])
    shutil.rmtree(wdir, ignore_errors=True)
    with open(os.path.join(site, ".ice_site_ok"), "w") as f:
        f.write("\n".join(os.path.basename(w) for w in srcs))


def main(task_file, out_file):
    t0 = time.time()
    task = json.load(open(task_file))
    rep = dict(status="start", scores={}, mh=[])

    def write():
        rep["seconds"] = round(time.time() - t0, 1)
        with open(out_file + ".tmp", "w") as f:
            json.dump(rep, f)
        os.replace(out_file + ".tmp", out_file)

    write()
    import pandas as pd
    os.makedirs("/kaggle/working/numba_cache", exist_ok=True) if os.path.isdir("/kaggle/working") else None
    os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/working/numba_cache")
    ice = os.environ.get("VTGL_ICE_PKG") or os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
    gl = os.environ.get("VTGL_GL_PKG") or os.path.dirname(find("casmi26-glacier/**/gl_runner.py"))
    sys.path.insert(0, ice); sys.path.insert(0, gl)
    import fuse as ice_fuse
    import gl_fuse
    te = pd.read_parquet(task["test"])
    by = {str(m): m for m in te.molecule_id.unique()}
    cands = {by[m]: list(c) for m, c in task["cands"].items() if m in by and c}
    items = ice_fuse.build_ice_input(te, cands)
    gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
    gl_items = [it for it in gl_items if it["spectra"]]              # as the pipeline: GLACIER on [M+H]+ only
    rep.update(status="items", molecules=len(cands), items=len(items), mh=[str(it["mid"]) for it in gl_items],
               structures=sum(len(it["cands"]) for it in gl_items), spectra=sum(len(it["spectra"]) for it in gl_items))
    site = task["site"]
    if os.path.exists(os.path.join(site, ".ice_site_ok")):
        rep["site"] = "the pipeline's"
    else:
        preseed_site(ice, site); rep["site"] = "built here"
    write()
    scores = {}
    if gl_items:
        t1 = time.time()
        scores = gl_fuse.run_gl(gl, gl_items, workdir=task["work"], device=task["device"], budget_s=task["budget"],
                                site=site, wheels=os.path.join(ice, "wheels"), extra_args=["--any-rdkit"])
        rep["gl_seconds"] = round(time.time() - t1, 1)
        mf = os.path.join(task["work"], "gl_out.json.meta.json")
        rep["meta"] = open(mf).read()[:1500] if os.path.exists(mf) else "missing"
    out = {}
    for m, d in (scores or {}).items():
        out[str(m)] = {str(s): (float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None) for s, v in (d or {}).items()}
    rep.update(status="ok", scores=out)
    write()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''


def vg_new(d, top=50):
    """The tier's candidates whose key is not in the list the tier was given (its own rule 'vnew'), tier order."""
    have = {k for k in (d.get("tower_keys") or []) if k}
    out = [s for s, k in zip(d["smiles"], d["keys"]) if k not in have and s and " " not in s and ";" not in s]
    return list(dict.fromkeys(out))[:top]


def vg_order(new, sc, mode):
    """new: SMILES in the tier's order; sc: {SMILES: GLACIER similarity or None}. Returns (answers, judged)."""
    val = [(sc or {}).get(s) for s in new]
    if not new:
        return [PLACEHOLDER], False
    if all(v is None for v in val):                    # GLACIER has nothing on this molecule: the tier's order
        return (new[:1] if mode == "vtgl1" else new[:25]), False
    by_gl = sorted(range(len(new)), key=lambda i: (val[i] is None, -(val[i] or 0.0), i))
    if mode == "vtglf":
        n_scored = sum(v is not None for v in val)
        gl_rank = {i: (r if val[i] is not None else n_scored) for r, i in enumerate(by_gl)}   # unscored: all last
        order = sorted(range(len(new)), key=lambda i: (i + gl_rank[i], gl_rank[i], i))
    else:
        order = by_gl
    out = [new[i] for i in order]
    return (out[:1] if mode == "vtgl1" else out[:25]), True


def vg_self_test():
    d = dict(smiles=["A", "B", "C1", "D", "B"], keys=["ka", "kb", "kc", "kd", "kb"], tower_keys=["kd", None, "kx"])
    assert vg_new(d) == ["A", "B", "C1"] and vg_new(d, 2) == ["A", "B"]
    new = ["A", "B", "C1", "D"]
    assert vg_order(new, {"A": 0.1, "B": 0.9, "C1": None, "D": 0.5}, "vtgl") == (["B", "D", "A", "C1"], True)
    assert vg_order(new, {"A": 0.1, "B": 0.9, "C1": None, "D": 0.5}, "vtgl1") == (["B"], True)
    # fused: tier ranks 0 1 2 3, GLACIER ranks A 2, B 0, C1 3 (unscored: last), D 1 -> sums 2 1 5 4
    assert vg_order(new, {"A": 0.1, "B": 0.9, "C1": None, "D": 0.5}, "vtglf") == (["B", "A", "D", "C1"], True)
    assert vg_order(new, {}, "vtgl") == (new, False) and vg_order(new, None, "vtgl1") == (["A"], False)
    assert vg_order(new, {"A": None}, "vtglf") == (new, False) and vg_order([], {"A": 1.0}, "vtgl") == ([PLACEHOLDER], False)
    assert vg_order(["A", "B"], {"A": 0.5, "B": 0.5}, "vtgl") == (["A", "B"], True)       # ties: the tier's order


def vg_budget(t_start, limit_h=8.75, cap=5400.0, reserve=600.0):
    """Seconds GLACIER may use: the cap, or less when the session is close to Kaggle's 9 hours."""
    if not t_start:
        return cap
    return max(0.0, min(cap, limit_h * 3600 - (time.time() - float(t_start)) - reserve))


def vg_glacier(root, cands, test_path, budget, strict):
    """cands: {molecule: [SMILES]}. Returns the worker's report ({} when it left none); never raises unless strict."""
    root = Path(root)
    task, out, script = root / "vtgl_task.json", root / "vtgl_scores.json", root / "vtgl_worker.py"
    if out.exists():
        out.unlink()
    if budget < 300:
        assert not strict, f"no time left for GLACIER ({budget:.0f} s)"
        print(f"[vtgl] no time left for GLACIER ({budget:.0f} s)", flush=True)
        return {}
    task.write_text(json.dumps(dict(test=str(test_path), cands=cands, budget=float(budget), device="cuda",
                                    site=os.environ.get("VTGL_SITE", "/kaggle/working/ice_site"), work=str(root / "vtgl_work"))))
    script.write_text(VG_WORKER_SRC)
    try:
        if "torch" in sys.modules:                     # free what this kernel still holds on the GPU
            import gc
            import torch
            gc.collect(); torch.cuda.empty_cache()
    except Exception:
        pass
    tail = ""
    try:
        r = subprocess.run([sys.executable, str(script), str(task), str(out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=budget + 900)
        tail = (r.stdout or "")[-2500:]
        if r.returncode != 0:
            raise RuntimeError(f"worker exit {r.returncode}")
    except Exception as e:
        print("[vtgl] worker output:", tail, flush=True)
        if strict:
            raise
        print("[vtgl] GLACIER worker failed:", repr(e)[:300], flush=True)
    try:
        rep = json.load(open(out))
    except Exception as e:
        assert not strict, f"no worker report: {e!r}"
        return {}
    if strict:
        print("[vtgl] worker output:", tail[-1200:], flush=True)
    return rep


def vtgl_main(root, mode, rerun, t_start=None, test_path=None):
    assert mode in VTGL_MODES, f"PROBE_MODE {mode!r}: one of {VTGL_MODES}"
    root = Path(root); strict = not rerun
    vg_self_test()
    sp = root / "submission.csv"
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    assert sub.molecule_id.is_unique and len(sub) > 0
    ids = sub.molecule_id.astype(str).tolist()
    tier_file, before_file = root / "vt_lists.json", root / "submission_before_vt.csv"
    assert tier_file.is_file() and before_file.is_file(), "the virtual tier did not run: this is not the 0.509 list"
    records = json.load(open(tier_file))
    new = {}
    for m in ids:
        d = records.get(m)
        if d is not None:
            assert len(d["smiles"]) == len(d["keys"]), (m, len(d["smiles"]), len(d["keys"]))
            new[m] = vg_new(d)
    assert len(new) >= (0.9 * len(ids) if rerun else 1), f"tier lists for {len(new)} of {len(ids)} molecules"
    cands = {m: c for m, c in new.items() if c}
    if test_path is None:
        test_path = globals().get("TEST_PATH") or "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
        if not os.path.exists(str(test_path)):
            import glob
            hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=len)
            assert hits, "test.parquet not found"
            test_path = hits[0]
    budget = vg_budget(t_start)
    t0 = time.time()
    w = vg_glacier(root, cands, test_path, budget, strict)
    sc = w.get("scores") or {}
    mh = [m for m in (w.get("mh") or []) if m in cands]
    scored = [m for m in mh if any(v is not None for v in (sc.get(m) or {}).values())]
    rep = dict(mode=mode, run="scoring" if rerun else "commit", molecules=len(ids), tier_records=len(new),
               with_new=len(cands), new_mean=round(sum(len(c) for c in cands.values()) / max(1, len(cands)), 1),
               mh=len(mh), scored=len(scored), worker=w.get("status"), site=w.get("site"), budget=round(budget),
               gl_seconds=w.get("gl_seconds"), structures=w.get("structures"), seconds=round(time.time() - t0))
    valid = len(mh) >= 1 and len(scored) >= 0.8 * len(mh) and w.get("status") == "ok"
    if strict:
        print("[vtgl] GLACIER meta:", str(w.get("meta"))[:1200], flush=True)
        assert w.get("status") == "ok", f"worker status {w.get('status')}"
        assert len(mh) >= 1, "none of the commit molecules has an [M+H]+ spectrum: GLACIER was not exercised"
        assert valid, f"GLACIER scored {len(scored)} of {len(mh)} molecules with an [M+H]+ spectrum"
        share = [sum(sc[m].get(s) is not None for s in cands[m]) / len(cands[m]) for m in scored]
        assert sum(share) / len(share) >= 0.5, f"GLACIER scored only {sum(share) / len(share):.2f} of the candidates"
        vals = [v for m in scored for v in sc[m].values() if v is not None]
        assert all(0.0 <= v <= 1.0001 for v in vals) and max(vals) > min(vals), (min(vals), max(vals))
        # time for the hidden test: from the runner's own prediction time when its meta gives it (the wall time of this
        # small run is mostly start-up); 400 molecules with 50 new candidates each is the most the scoring run can ask
        n_struct = max(1, w.get("structures") or 1); pure = None
        try:
            mt = json.loads(w.get("meta") or "")
            pure = float(mt["t_pred"]) if "t_pred" in mt else (float(mt["n_pred"]) / float(mt["pred_per_s"]) if mt.get("pred_per_s") else None)
        except Exception:
            pure = None
        gross = (w.get("gl_seconds") or 0.0)
        rep.update(candidates_scored=round(sum(share) / len(share), 3), score_mean=round(sum(vals) / len(vals), 4),
                   score_max=round(max(vals), 4), gl_wall_s_per_structure=round(gross / n_struct, 4),
                   projected_s_wall=round(gross / n_struct * 400 * 50),
                   projected_s_predictions=None if pure is None else round(pure / n_struct * 400 * 50))
        assert pure is None or pure / n_struct * 400 * 50 <= 0.8 * 5400, \
            f"GLACIER on 400 molecules x 50 candidates would need {pure / n_struct * 400 * 50:.0f} s: over the budget"
    out_lists, judged, moved, first = {}, 0, 0, []
    for m in ids:
        c = new.get(m)
        if c is None or not valid:
            out_lists[m] = [PLACEHOLDER]; continue
        out_lists[m], j = vg_order(c, sc.get(m) if m in scored else None, mode)
        judged += j
        if j:
            moved += out_lists[m][0] != c[0]; first.append(c.index(out_lists[m][0]) + 1)
    rep.update(valid=bool(valid), judged=judged, first_changed=moved,
               first_from_tier_rank_mean=round(sum(first) / max(1, len(first)), 1))
    if strict:
        assert valid and judged == len(scored), (valid, judged, len(scored))
    out = sub.copy()
    out["smiles"] = [";".join(out_lists[m]) for m in ids]
    n = out.smiles.str.count(";") + 1
    assert len(out) == len(sub) and (out.molecule_id == sub.molecule_id).all() and int(n.max()) <= 25 and (out.smiles != "").all()
    assert all(x and " " not in x for s in out.smiles for x in s.split(";"))
    rep.update(blank=int((out.smiles == PLACEHOLDER).sum()), mean_len=round(float(n.mean()), 2), max_len=int(n.max()))
    sub.to_csv(root / "submission_full.csv", index=False)
    out.to_csv(str(sp) + ".vg_tmp", index=False); os.replace(str(sp) + ".vg_tmp", sp)
    (root / "probe_vtgl.json").write_text(json.dumps(rep))
    print("VTGL PROBE", json.dumps(rep), flush=True)
    return rep


if __name__ == "__main__" and "PROBE_MODE" in globals():
    vtgl_main(globals().get("ROOT", Path("/kaggle/working")), str(PROBE_MODE),
              bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False)),
              globals().get("NB_T0"), globals().get("TEST_PATH"))
