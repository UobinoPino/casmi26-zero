"""KP on Kaggle: the offline pipeline's own steps (cluster/kp.py, kp_fwd.py, kp_rank.features) on the hidden test, and
the four versions of the board test, all written in one run:

    variants/submission_pop_nott.csv      popularity features,     no test-time step
    variants/submission_pop_tt.csv        popularity features,     + the 0.492 notebook's N-1c (test-time network)
    variants/submission_nopop_nott.csv    no popularity features,  no test-time step
    variants/submission_nopop_tt.csv      no popularity features,  + N-1c
    submission.csv                        a copy of the version named by --variant

Steps (each skipped when its file exists, so a rerun continues):
  queries   test.parquet -> queries.parquet (the commit run, not the scoring rerun, keeps 40 molecules: a quick check)
  fp        fingerprint logits of every test molecule, exactly as cluster/engine1_fp.sh predicted them offline
            (fpnet2.Bench.logits: cleaned spectra, one item per polarity, merged when several, first 6 spectra)
  pool2     the 0.492 second engine's pool (COCONUT + ChEBI / LIPID MAPS + PubChemLite; cluster/kp_c1.py pool2)
  hits, stagea, lib, frag, fx, scorer      cluster/kp.py with the offline arguments (PubChem: the 0.492 channel's
            shortlist, the whole window by the ECFP4 pass plus the 200 most documented)
  ent       the 0.492 engine's library search (entropy similarity, adduct-shifted matches; cluster/kp_c1.py entropy)
  ext       the external libraries (extlib, MassBank, the knowledge table's spectra) and every molecule's best matches
  s1        stage-1 boosters (with / without popularity) over every candidate
  fwd       ICEBERG and GLACIER on the first 15 of either stage-1 list (the notebook's own packages)
  s2        stage-2 boosters on those 15; below them the stage-1 order; 25 per molecule
  tt        N-1c (the public function, unchanged, lambda 0.35) on the final lists
  apex      last, on every version: the 0.492 APEX rule, an external match at cosine >= TAU with >= K peaks goes to
            rank 1 unless the library already matched at >= LIB_TAU (values chosen offline: the dataset's apex.json)
A molecule the pipeline cannot list gets the placeholder 'C'. The log ends with an agreement check: among test
molecules whose candidate has its own library spectra at similarity >= 0.9, how often each version ranks it first.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T0 = time.time()
VERSIONS = ("pop", "nopop")
QCOLS = ["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode",
         "collision_energy_ev", "instrument_type", "collision_energy_orig", "collision_energy_orig_units"]


def log(*a):
    print(f"[kp {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


ROOTS = ["/kaggle/input"]


def find(pattern, prefer=""):
    hits = [h for r in ROOTS for h in glob.glob(os.path.join(r, "**", pattern), recursive=True)]
    hits = sorted(hits, key=lambda p: (prefer not in p, len(p)))
    return hits[0] if hits else None


# ------------------------------------------------------------------------------------------ fingerprint logits
def fp_logits(queries, code, models, out, max_spectra=6):
    import torch
    sys.path.insert(0, str(code))
    from casmi import chem, fpnet
    from casmi.spectra import clean_peaks, merge_spectra
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ms = [fpnet.load_model(p, dev) for p in models]
    q = pd.read_parquet(queries)
    mids, Z = [], []
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()      # offline: bfloat16 autocast on the cluster's L4
    for mid, g in q.groupby("molecule_id", sort=False):
        groups = {}
        for r in g.head(max_spectra).itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            m2, i2 = clean_peaks(mz, it, float(r.precursor_mz), 0.001, 512, 2.0)        # casmi.build.build_spec_cache
            ce = np.asarray(r.collision_energy_ev, np.float64) if r.collision_energy_ev is not None else np.zeros(0)
            mode = 1 if str(r.ionization_mode) == "positive" else -1
            groups.setdefault(int(mode > 0), []).append(dict(
                mz=np.asarray(m2, np.float32), it=np.asarray(i2, np.float32), prec=float(r.precursor_mz),
                ad=chem.adduct_index(r.adduct), ce=float(ce.mean()) if len(ce) else np.nan, ce_n=len(ce), mode=mode))
        items = []
        for sp in groups.values():                                 # fpnet2.Bench.logits, line by line
            s0 = sp[0]
            if len(sp) == 1:
                mz, it, ce, nm = s0["mz"], s0["it"], s0["ce"], max(1, s0["ce_n"])
            else:
                mz, it = merge_spectra([(s["mz"], s["it"]) for s in sp])
                ces = np.array([s["ce"] for s in sp]); ces = ces[~np.isnan(ces)]
                ce = ces.mean() if len(ces) else np.nan
                nm = int(sum(max(1, s["ce_n"]) for s in sp))
            pm, pi = fpnet.prep_peaks(mz, it, s0["prec"])
            items.append({"mz": pm, "it": pi, "prec": s0["prec"], "adduct_ix": int(s0["ad"]),
                          "ce": 0.0 if np.isnan(ce) else float(ce), "ce_known": 0.0 if np.isnan(ce) else 1.0,
                          "n_merged": min(nm, 8), "mode": float(s0["mode"])})
        if not items:
            continue
        inp = fpnet.collate(items, dev)
        with torch.no_grad(), torch.autocast("cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=bf16):
            z = torch.stack([m(*inp)[0].float() for m in ms]).mean(0).mean(0)
        mids.append(mid); Z.append(z.cpu().numpy().astype(np.float16))
    np.savez_compressed(f"{out}.npz", logits=np.stack(Z))
    pd.DataFrame({"molecule_id": mids}).to_csv(f"{out}.csv", index=False)
    log(f"FP logits for {len(mids)} of {q.molecule_id.nunique()} molecules ({Z[0].shape[0] if Z else 0} bits, "
        f"{'bfloat16' if bf16 else 'float32'})")


# ------------------------------------------------------------------------------------------ ranking
def assemble(K, feats, s1=None):
    import kp_rank
    d = pd.read_parquet(K / "cands.parquet")
    smi = d[["mol", "key", "smiles"]].copy()
    d = d.drop(columns=["smiles", "cmass", "exact_mass", "ans_ik", "added"], errors="ignore")
    for f in feats:
        if not Path(f).is_file():
            log(f"feature file {f} missing: its columns are NaN"); continue
        x = pd.read_parquet(f)
        new = [c for c in x.columns if c not in d.columns or c in ("mol", "key")]
        d = d.merge(x[new].drop_duplicates(["mol", "key"]), on=["mol", "key"], how="left")
    d = d[d.gen_pool.astype(bool) | (d.gen_pc.astype(bool) & d.in_pc.astype(bool))].copy()   # as kp_rank.world()
    d["qid"], d["world"], d["role"], d["fold"] = d.mol, "test", "test", -9
    if s1 is not None:
        d = d.merge(s1[["mol", "key", "s1"]], on=["mol", "key"], how="left")
    X, _ = kp_rank.features(d)
    return X, smi


def predict(X, model):
    import xgboost as xgb
    B = xgb.Booster()
    B.load_model(str(model))
    names = B.feature_names
    miss = [c for c in names if c not in X.columns]
    if miss:
        log(f"{Path(model).name}: {len(miss)} features absent, NaN: {miss[:12]}")
    M = X.reindex(columns=names).to_numpy(np.float32)
    return B.predict(xgb.DMatrix(M, feature_names=names))


def final_lists(K, f2, s1df, model):
    """Stage 2 on the first 15 by stage 1, the stage-1 order below them: (X sorted, {mol: [smiles x 25]}, {mol: first key})."""
    X, smi = assemble(K, f2, s1df)
    top = (X.s1_rank <= 15).to_numpy()
    X["s2"] = np.nan
    if top.any():
        X.loc[top, "s2"] = predict(X[top], model)
    X["final"] = np.where(top, X.s2.astype(np.float64) + 1e6, X.s1.astype(np.float64) - 1e6)
    X = X.sort_values(["mol", "final"], ascending=[True, False], kind="stable").merge(smi, on=["mol", "key"], how="left")
    lists = {m: g.smiles.dropna().drop_duplicates().head(25).tolist() for m, g in X.groupby("mol", sort=False)}
    first = {m: g.key.iloc[0] for m, g in X.groupby("mol", sort=False)}
    return X, lists, first


def _keys_of(lists, known):
    """metric keys of every listed SMILES (known: SMILES -> key from the candidates; the rest computed)."""
    from casmi26.metric import metric_key
    out = {}
    for m, smis in lists.items():
        ks = []
        for s_ in smis:
            if s_ not in known:
                try:
                    known[s_] = metric_key(s_)
                except Exception:  # noqa: BLE001
                    known[s_] = None
            ks.append(known[s_])
        out[m] = ks
    return out


def stage1(K, f1, model):
    X, _ = assemble(K, f1)
    X["s1"] = predict(X, model)
    return X[["mol", "key", "s1"]].copy()


def run(a):
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    K = W
    py = sys.executable
    env = dict(os.environ, PYTHONPATH=f"{a.code}:{os.environ.get('PYTHONPATH', '')}", PYTHONUNBUFFERED="1")

    def sh(*args, out=None):
        if out and Path(out).is_file():
            return True
        t = time.time()
        r = subprocess.run([py, *map(str, args)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        keep = [l for l in r.stdout.splitlines() if any(k in l for k in ("CANDS", "LIB ", "HITS", "FRAG", "FORMULA", "SCORER",
                "FWD", "status", "molecules", "Traceback", "Error", "error", "library:", "popularity", "logits", "TIME", "POOL2", "ENT ",
                "EXT ", "MATCH", "shortlist", "second pool", "POPULARITY", "MassBank", "extlib", "table"))]
        print("\n".join(keep[-14:]), flush=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], flush=True)
        log(f"{Path(args[0]).name} {args[1]}: exit {r.returncode}, {time.time() - t:.0f} s")
        return r.returncode == 0
    ROOTS[:] = [r for r in a.input.split(":") if r]
    test = a.test or find("test.parquet", "enveda")
    train = os.path.join(os.path.dirname(test), "train.parquet")
    sample = os.path.join(os.path.dirname(test), "sample_submission.csv")
    ds = Path(a.dataset)
    pool = os.path.dirname(find("pool_meta.parquet", "casmi26-v2-pool"))
    # the PubChem tier: a copy whose stored masses belong to its SMILES (the popularity dataset's copy does not;
    # Ahmed's ahmedberatozer/casmi26-pubchem-tier does). The popularity arrays are aligned to the same rows in both.
    sys.path.insert(0, str(HERE))
    import kp as _kp
    from casmi26.fpnet2 import Tier as _Tier
    tier = None
    for f in sorted({h for r in ROOTS for h in glob.glob(os.path.join(r, "**", "pc_smiles.npy"), recursive=True)},
                    key=lambda p: ("popularity" in p, len(p))):
        d = os.path.dirname(f)
        if not os.path.isfile(os.path.join(d, "pc_mass.npy")):
            continue
        agree = _kp.tier_check(_Tier(d), n=200)         # every copy is tested and logged (the 0.492 reads the
        log(f"PubChem tier candidate {d}: masses match the SMILES for {agree:.1%} of 200 rows")   # popularity one)
        if agree >= 0.9 and tier is None:
            tier = d
    if tier is None:
        raise RuntimeError("no PubChem tier whose masses match its SMILES: attach ahmedberatozer/casmi26-pubchem-tier")
    popd = os.path.dirname(find("pc_lsynonyms.npy", "popularity")) if find("pc_lsynonyms.npy", "popularity") else ""
    man = json.loads((Path(a.dataset) / "kp_manifest.json").read_text()) if (Path(a.dataset) / "kp_manifest.json").is_file() else {}
    need = man.get("pop_need", "lsid,lpmid,lsynonyms")
    if not popd:                                 # the rankers and the PubChem shortlist were built on the 14-array copy
        raise RuntimeError("the popularity dataset with pc_lsynonyms.npy is not attached (dmitriigluzdov/casmi26-pubchem-popularity-prior)")
    coco = find("coco_meta.pkl", "coconut-casmi26-candidates"); bio = find(os.path.join("casmi-chebi-lmsd-structures", "bio_meta.pkl"))
    pcl = find("pubchemlite_meta.pkl", "pubchemlite")
    extlib = find("ext_meta.parquet"); mb = find("spectra.parquet", "massbank"); kt = find("external_delta.parquet")
    mb = mb if mb and "massbank" in mb.lower() else None
    log(f"second pool: coco {coco} | bio {bio} | PubChemLite {pcl}\n  extlib {extlib} | MassBank {mb} | knowledge table {kt}")
    ice = find("ice_runner.py", "casmi26-iceberg"); ice = os.path.dirname(ice) if ice else ""
    gl = find("gl_runner.py", "casmi26-glacier"); gl = os.path.dirname(gl) if gl else ""
    log(f"test {test}\n  pool {pool}\n  tier {tier}\n  popularity {popd}\n  iceberg {ice}\n  glacier {gl}")
    P = str(max(1, (os.cpu_count() or 4)))
    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))

    q = W / "queries.parquet"
    if not q.is_file():
        te = pd.read_parquet(test)
        te["molecule_id"] = te.molecule_id.astype(str)
        if not rerun:
            keep = sorted(te.molecule_id.unique())[:a.commit_limit]
            te = te[te.molecule_id.isin(keep)]
        te[[c for c in QCOLS if c in te.columns]].to_parquet(q, index=False)
        log(f"queries: {te.molecule_id.nunique()} molecules, {len(te)} spectra ({'scoring rerun' if rerun else 'commit run: a subset'})")
    if not (W / "fp.npz").is_file():
        fp_logits(q, a.fpcode, [ds / "fp_full-360m.pt"], W / "fp")
    tts = ",".join(f"{m}={ds / (m + '_best.pt')}" for m in ("tta", "tta2", "ttb2") if (ds / f"{m}_best.pt").is_file())
    kp, c1 = HERE / "kp.py", HERE / "kp_c1.py"
    keys = ds / "train_keys.parquet"            # train inchikey14 -> metric key: library structures keyed as offline
    sh(c1, "pool2", *(["--coco", os.path.dirname(coco)] if coco else []), *(["--bio", os.path.dirname(bio)] if bio else []),
       *(["--pclite", os.path.dirname(pcl)] if pcl else []), "--v2pool", pool, "--out", W / "pool2.parquet", out=W / "pool2.parquet")
    sh(kp, "library", "--train", train, "--queries", q, "--hits-out", W / "hits.parquet", "--assignment", keys, "--procs", P,
       out=W / "hits.parquet")
    sh(kp, "stagea", "--queries", q, "--out", K / "cands.parquet", "--code", a.fpcode, "--pool", pool, "--pc", tier,
       "--fp-npz", W / "fp.npz", "--fp-csv", W / "fp.csv", "--tt", tts, "--hits", W / "hits.parquet",
       "--pop", popd, "--pop-need", need, *(["--pool2", W / "pool2.parquet"] if (W / "pool2.parquet").is_file() else []),
       "--pc-pass1", str(man.get("pc_pass1", 5000)), "--pc-pop", str(man.get("pc_pop", 200)), "--pool2-cap", str(man.get("pool2_cap", 1000)),
       "--topn", str(man.get("topn", 300)), "--procs", P, "--no-truth", out=K / "cands.parquet")
    if not (K / "cands.parquet").is_file():
        raise RuntimeError("stage A failed: no candidates")
    sh(kp, "library", "--train", train, "--queries", q, "--cands", K / "cands.parquet", "--out", K / "lib.parquet",
       "--assignment", keys, "--procs", P, "--no-truth", out=K / "lib.parquet")
    sh(kp, "frag", "--queries", q, "--cands", K / "cands.parquet", "--code", a.fpcode, "--out", K / "frag.parquet", "--procs", P,
       "--minutes", "60", out=K / "frag.parquet")
    sh(kp, "formula", "--queries", q, "--cands", K / "cands.parquet", "--out", K / "fx.parquet", "--procs", P, out=K / "fx.parquet")
    sc = Path(a.scorer)
    sh(kp, "scorer", "--bundle", sc, "--ckpt", sc / "final_model.pt", "--queries", q, "--cands", K / "cands.parquet",
       "--out", K / "scorer_k3.parquet", "--procs", P, out=K / "scorer_k3.parquet")
    sh(c1, "entropy", "--train", train, "--queries", q, "--cands", K / "cands.parquet", "--out", K / "ent.parquet",
       "--assignment", keys, "--procs", P, out=K / "ent.parquet")
    if extlib or mb or kt:
        sh(c1, "ext", *(["--extlib", os.path.dirname(extlib)] if extlib else []), *(["--massbank", mb] if mb else []),
           *(["--table", str(Path(kt).parent.parent)] if kt else []), "--out", W / "ext", out=W / "ext" / "meta.parquet")
        sh(c1, "match", "--store", W / "ext", "--queries", q, "--out", W / "match.parquet", "--procs", P, out=W / "match.parquet")
    f1 = [K / f"{n}.parquet" for n in ("lib", "frag", "fx", "scorer_k3", "ent")]

    # ---- stage 1, both versions
    s1 = {}
    for v in VERSIONS:
        s1[v] = stage1(K, f1, ds / f"rank_s1_{v}.json")
        log(f"stage 1 ({v}): {len(s1[v])} candidates of {s1[v].mol.nunique()} molecules")
    # ---- ICEBERG and GLACIER on the first 15 of either list
    u = pd.concat([s.assign(qid=v + "|" + s.mol, world=v, role="test", score=s.s1) for v, s in s1.items()], ignore_index=True)
    u[["qid", "world", "mol", "role", "key", "score"]].to_parquet(W / "s1_union.parquet", index=False)
    budget = max(0.25, min(a.fwd_hours, (8.0 * 3600 - (time.time() - a.nb_t0)) / 3600 - 1.5))
    fw = HERE / "kp_fwd.py"
    for which in ("ice", "gl"):
        if not ice or (which == "gl" and not gl):
            log(f"{which}: package not found, its features stay NaN"); continue
        sh(fw, "fwd", "--which", which, "--scores", W / "s1_union.parquet", "--cands", K / "cands.parquet", "--queries", q,
           "--train", test, "--ice-pkg", ice, "--gl-pkg", gl or ice, "--work", W / "fw", "--site", W / "ice_site",
           "--out", K / f"fwd_{which}.parquet", "--topk", "15", "--budget", f"{budget / 2:.2f}", out=K / f"fwd_{which}.parquet")
    f2 = f1 + [K / "fwd_ice.parquet", K / "fwd_gl.parquet"]

    # ---- stage 2 and the final lists
    ids = pd.read_csv(sample, dtype=str).molecule_id.astype(str).tolist()
    ent = pd.read_parquet(K / "ent.parquet", columns=["mol", "key", "ent_max"]) if (K / "ent.parquet").is_file() else \
        pd.DataFrame(columns=["mol", "key", "ent_max"])
    best = ent.sort_values("ent_max", ascending=False).drop_duplicates("mol")
    idkey = dict(zip(best.mol[best.ent_max >= 0.9], best.key[best.ent_max >= 0.9]))
    lib_max = dict(zip(best.mol, best.ent_max))
    sys.path.insert(0, str(HERE))
    import kp_c1
    def apex_cfg(v):                             # chosen offline per version (cluster/kp_c1.py apex-eval)
        c = dict(kp_c1.APEX_DEFAULT)
        for f in (ds / f"apex_{v}.json", ds / "apex.json"):
            if f.is_file():
                c.update({k: x for k, x in json.loads(f.read_text()).items() if k in c}); break
        return c
    M = pd.read_parquet(W / "match.parquet") if (W / "match.parquet").is_file() else pd.DataFrame(columns=["mol", "key", "smiles", "cos", "n"])
    log(f"APEX rule {dict((v, apex_cfg(v)) for v in VERSIONS)}; molecules with an external match: {M.mol.nunique()}")
    cs = pd.read_parquet(K / "cands.parquet", columns=["smiles", "key"])
    known = dict(zip(cs.smiles, cs.key))
    outd = Path(a.out)
    vdir = outd / "variants"; vdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for v in VERSIONS:
        X, lists, firstkey = final_lists(K, f2, s1[v], ds / f"rank_s2_{v}.json")
        agree = [firstkey.get(m) == k for m, k in idkey.items() if m in firstkey]
        log(f"version {v}: {len(lists)} molecules listed of {len(ids)}; molecules with a library-identified candidate "
            f"(own spectra, similarity >= 0.9): {len(agree)}, ranked first {np.mean(agree) if agree else float('nan'):.3f}")
        sub = pd.DataFrame({"molecule_id": ids, "smiles": [";".join(lists.get(m) or ["C"]) for m in ids]})
        pre = W / f"pre_{v}_nott.csv"
        sub.to_csv(pre, index=False)
        # ---- the test-time step: N-1c on a copy of the list
        tw = W / f"tt_{v}"; tw.mkdir(exist_ok=True)
        shutil.copy(pre, tw / "submission.csv")
        try:
            src = (HERE / "n1c_public.py").read_text()
            g = {"__name__": "n1c"}
            exec(src.split("\ntry:\n    _n1c(")[0], g)
            g["_n1c"](work=str(tw), inp=os.path.dirname(test), LAM=0.35, TAU=0.6)
        except Exception as e:  # noqa: BLE001
            log(f"N-1c FAILED for {v} ({e!r}): the tt file is the nott file")
            shutil.copy(pre, tw / "submission.csv")
        # ---- last, as in the 0.492 notebook: the external-library rank-1 rule on both
        for tag, f in (("nott", pre), ("tt", tw / "submission.csv")):
            t = pd.read_csv(f, dtype=str, keep_default_na=False)
            L0 = {m: [x for x in s_.split(";") if x and x != "C"] for m, s_ in zip(t.molecule_id, t.smiles)}
            L0 = {m: l for m, l in L0.items() if l or m in set(M.mol)}
            L1, nch = kp_c1.apex_lists(L0, _keys_of(L0, known), M, lib_max, apex_cfg(v))
            t["smiles"] = [";".join(L1.get(m) or ["C"]) for m in t.molecule_id]
            p = vdir / f"submission_{v}_{tag}.csv"
            t.to_csv(p, index=False)
            out[f"{v}_{tag}"] = p
            log(f"version {v}_{tag}: APEX changed the first structure of {nch} molecules")
    shutil.copy(out[a.variant], outd / "submission.csv")
    chk = pd.read_csv(outd / "submission.csv", dtype=str)
    assert list(chk.molecule_id) == ids and chk.smiles.str.split(";").map(len).between(1, 25).all()
    log(f"SUBMITTED version {a.variant}: {(chk.smiles != 'C').sum()} of {len(chk)} molecules with a list; "
        f"versions written: {sorted(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["pop_nott", "pop_tt", "nopop_nott", "nopop_tt"])
    ap.add_argument("--dataset", required=True, help="the casmi26-kp dataset folder (models, rankers)")
    ap.add_argument("--code", required=True, help="the folder holding the casmi26 package")
    ap.add_argument("--fpcode", required=True, help="the folder holding the fingerprint model's casmi package")
    ap.add_argument("--scorer", required=True, help="the retrained scorer's folder (final_model.pt, model.py, features.py, config.json)")
    ap.add_argument("--work", default="/kaggle/working/kp")
    ap.add_argument("--out", default="/kaggle/working", help="where variants/ and submission.csv go")
    ap.add_argument("--test", default="", help="the test.parquet to use (default: found under --input)")
    ap.add_argument("--input", default="/kaggle/input", help="folders searched for the inputs (several: a:b:c)")
    ap.add_argument("--commit-limit", type=int, default=40)
    ap.add_argument("--fwd-hours", type=float, default=2.5)
    ap.add_argument("--nb-t0", type=float, default=time.time())
    run(ap.parse_args())


if __name__ == "__main__":
    main()
