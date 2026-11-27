# casmi26 probe cell "gll": a library search in simulated spectra, and nothing else (scripts/ship_gll_probe.sh writes
# PROBE_MODE above this line and ships it as a notebook of its own: no pipeline, no GPU work, minutes).
# The library (cluster/gl_lib_pack.sh, Kaggle dataset casmi26-glsim) holds one simulated [M+H]+ spectrum, the merge of
# CE 20/40/60 from the pipeline's own GLACIER, for every usable COCONUT structure. For each test molecule the
# structures within GLL_PPM of its neutral mass are the candidates, ordered by the similarity of their simulated
# spectrum to the molecule's measured ones (mean over its spectra).
#   gll    the 25 best candidates                    gll1   only the best one
# On the gold structures of the training file (99.5% of them are in COCONUT) this search gives MRR@25 0.75 and the
# true structure first for 65% (cluster/gl_sim_check.py, 2026-11-26), but GLACIER may have seen those structures in
# its own training, and the hidden answers need not be in COCONUT. The board score of this probe is the honest
# number: (share of hidden answers COCONUT holds) x (how well the simulated spectra rank them).
#   around 0.02 or less   the lane holds nothing the pipeline needs: closed
#   0.10 or more          a lane of its own; next probe: its candidates that the 0.509 list does not hold
# A molecule without a spectrum of an adduct in GLL_USE, or without a candidate, answers the placeholder.
# Commit run: the same code on the visible test file; any problem raises there, so a broken probe is never submitted.
# Scoring run: a failure writes the placeholder for every molecule (board 0.000 = "did not run", not a result).
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

PLACEHOLDER = "C"
GLL_MODES = ("gll", "gll1")
GLL_PROTON = 1.007276
# precursor m/z minus neutral mass
GLL_ADDUCTS = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033826, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
               "[M-H2O+H]+": -17.003289}
# The adducts searched, in order of preference: a molecule is searched with the first one it has spectra of. The
# simulation is [M+H]+; MRR@25 on the gold structures with the packed library (cluster/gl_lib_pack.sh, 2026-11-26):
# [M+H]+ 0.74 (204 molecules), [M-H2O+H]+ 0.47 (22), [M+NH4]+ 0.38 (35), [M+Na]+ 0.28 (60), [M+K]+ 0.16 (16), a
# random order of the candidates about 0.14. A molecule not searched answers the placeholder, so the weak ones stay in.
GLL_USE = ("[M+H]+", "[M-H2O+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+")
GLL_PPM = 10.0
GLL_SCORE = "ent"
GLL_FILES = ("gl_lib_mass.npy", "gl_lib_off.npy", "gl_lib_mz.npy", "gl_lib_it.npy", "gl_lib_smiles.txt")


def gll_load(d):
    """The packed library: structures sorted by mass; spectrum i = mz[off[i]:off[i+1]], it[...] (largest peak 1)."""
    d = Path(d)
    lib = dict(mass=np.load(d / "gl_lib_mass.npy"), off=np.load(d / "gl_lib_off.npy"),
               mz=np.load(d / "gl_lib_mz.npy", mmap_mode="r"), it=np.load(d / "gl_lib_it.npy", mmap_mode="r"))
    with open(d / "gl_lib_smiles.txt", encoding="utf-8") as f:
        lib["smiles"] = f.read().split("\n")
    if lib["smiles"] and lib["smiles"][-1] == "":
        lib["smiles"].pop()
    n = lib["mass"].size
    assert len(lib["smiles"]) == n and lib["off"].size == n + 1, (n, len(lib["smiles"]), lib["off"].size)
    assert int(lib["off"][-1]) == lib["mz"].size == lib["it"].size and bool(np.all(np.diff(lib["mass"]) >= 0))
    if (d / "gl_lib_ik14.npy").is_file():
        lib["ik14"] = np.load(d / "gl_lib_ik14.npy")
    return lib


def gll_query(mz, it, prec, topk=100):
    """Measured peaks below the precursor region, the strongest topk, sorted by m/z, intensities summing to 1."""
    mz = np.asarray(mz, np.float64).ravel(); it = np.asarray(it, np.float64).ravel()
    n = min(mz.size, it.size); mz, it = mz[:n], it[:n]
    k = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 1.5) & (mz > 0)
    mz, it = mz[k], it[k]
    if mz.size > topk:
        k = np.argsort(-it, kind="stable")[:topk]; mz, it = mz[k], it[k]
    if mz.size == 0:
        return None
    o = np.argsort(mz, kind="stable")
    return mz[o], it[o] / it[o].sum()


def _gll_xlx(x):
    return np.where(x > 0, x * np.log(np.where(x > 0, x, 1.0)), 0.0)


def gll_sims(lib, qmz, qa, lo, hi, cut, tol=0.01, tol_ppm=20.0):
    """One measured spectrum (gll_query) against the simulated spectra of structures lo..hi-1 -> (ent, bc).
    Simulated peaks from `cut` up are dropped; a simulated peak matches the nearest measured peak within
    max(tol Da, tol_ppm). ent: spectral entropy similarity; bc: cosine on square-root intensities."""
    off = lib["off"]; C, m = hi - lo, qmz.size
    a0, a1 = int(off[lo]), int(off[hi])
    mz = np.asarray(lib["mz"][a0:a1], np.float64); it = np.asarray(lib["it"][a0:a1], np.float64)
    cid = np.repeat(np.arange(C), np.diff(off[lo:hi + 1]).astype(np.int64))
    k = (mz < cut) & (it > 0)
    mz, it, cid = mz[k], it[k], cid[k]
    tot = np.bincount(cid, it, C)
    B = np.zeros((C, m))
    if mz.size:
        j = np.searchsorted(qmz, mz)
        j0 = np.clip(j - 1, 0, m - 1); j1 = np.clip(j, 0, m - 1)
        d0 = np.abs(mz - qmz[j0]); d1 = np.abs(mz - qmz[j1])
        jn = np.where(d1 < d0, j1, j0)
        hit = np.minimum(d0, d1) <= np.maximum(tol, tol_ppm * 1e-6 * mz)
        np.add.at(B, (cid[hit], jn[hit]), it[hit] / tot[cid[hit]])
    a = qa[None, :]
    f = _gll_xlx(a) + _gll_xlx(B) - _gll_xlx(a + B) + (a + B) * math.log(2.0)
    ent = 1.0 - (f.sum(1) + (1.0 - B.sum(1)) * math.log(2.0)) / math.log(4.0)
    bc = np.sqrt(a * B).sum(1)
    ent[tot <= 0] = 0.0; bc[tot <= 0] = 0.0
    return np.clip(ent, 0.0, 1.0), np.clip(bc, 0.0, 1.0)


def gll_search(lib, spectra, ppm=GLL_PPM, top=25, score=GLL_SCORE, max_spec=30, max_cand=20000):
    """spectra: [(mz, it, precursor m/z, adduct shift)] of ONE molecule and ONE adduct.
    -> (library rows best first, their scores, candidates in the mass window, spectra used)."""
    sp = [s for s in spectra if s[2] is not None and np.isfinite(float(s[2])) and float(s[2]) > 0]
    if not sp:
        return [], [], 0, 0
    if len(sp) > max_spec:
        sp = [sp[i] for i in np.linspace(0, len(sp) - 1, max_spec).round().astype(int)]
    nm = float(np.median([float(s[2]) - float(s[3]) for s in sp]))
    lo, hi = (int(x) for x in np.searchsorted(lib["mass"], [nm * (1 - ppm * 1e-6), nm * (1 + ppm * 1e-6)]))
    if hi - lo > max_cand:                                   # never met with COCONUT; keeps memory bounded
        mid = (lo + hi) // 2; lo, hi = mid - max_cand // 2, mid + max_cand // 2
    if hi <= lo:
        return [], [], 0, 0
    acc = np.zeros(hi - lo); used = 0
    for mz, it, prec, shift in sp:
        prec = float(prec)
        q = gll_query(mz, it, prec)
        if q is None:
            continue
        e, b = gll_sims(lib, q[0], q[1], lo, hi, min(prec, nm + GLL_PROTON) - 1.5)
        acc += e if score == "ent" else b
        used += 1
    if not used:
        return [], [], hi - lo, 0
    acc /= used
    o = np.argsort(-acc, kind="stable")[:top]
    return [int(lo + i) for i in o], [float(acc[i]) for i in o], hi - lo, used


def gll_molecule(lib, rows, use=GLL_USE, top=25, score=GLL_SCORE):
    """rows: [(mz, it, precursor m/z, adduct)] of one molecule -> (answers, report). The first adduct of `use` the
    molecule has spectra of is the one searched."""
    for ad in use:
        sp = [(r[0], r[1], r[2], GLL_ADDUCTS[ad]) for r in rows if r[3] == ad]
        if sp:
            idx, sc, n, used = gll_search(lib, sp, top=top, score=score)
            ans = list(dict.fromkeys(lib["smiles"][i] for i in idx))
            return ans, dict(adduct=ad, cand=n, used=used, best=sc[0] if sc else None)
    return [], dict(adduct=None, cand=0, used=0, best=None)


def gll_self_test():
    rng = np.random.default_rng(0)
    mass = np.array([300.0, 300.001, 300.002, 300.5]); spec = []
    for _ in mass:
        spec.append((np.sort(rng.uniform(50, 290, 30)).astype(np.float32), rng.uniform(0.1, 1, 30).astype(np.float32)))
    off = np.zeros(5, np.int64); off[1:] = np.cumsum([s[0].size for s in spec])
    lib = dict(mass=mass, off=off, mz=np.concatenate([s[0] for s in spec]), it=np.concatenate([s[1] for s in spec]),
               smiles=["A", "B", "C1", "D"])
    mz, it = spec[1][0][::2].astype(np.float64) * (1 + 3e-6), spec[1][1][::2].astype(np.float64)
    for ad in ("[M+H]+", "[M+Na]+", "[M-H2O+H]+"):
        prec = 300.001 + GLL_ADDUCTS[ad]
        ans, rep = gll_molecule(lib, [(mz, it, prec, ad), (np.array([prec]), np.array([1.0]), prec, ad)], use=(ad,))
        assert ans[0] == "B" and rep["cand"] == 3 and rep["used"] == 1 and len(ans) == 3, (ad, ans, rep)
    assert gll_molecule(lib, [(mz, it, 299.0, "[M-H]-")])[0] == []                          # adduct not searched
    both = [(mz, it, 300.001 + GLL_ADDUCTS["[M+Na]+"], "[M+Na]+"), (mz, it, 300.5 + GLL_PROTON, "[M+H]+")]
    assert gll_molecule(lib, both)[1]["adduct"] == "[M+H]+" and gll_molecule(lib, both[:1])[1]["adduct"] == "[M+Na]+"
    assert gll_molecule(lib, [(mz, it, 500.0, "[M+H]+")])[0] == []                          # no candidate
    assert gll_molecule(lib, [(mz, it, 301.008, "[M+H]+")], top=1)[0] == ["B"]
    e, b = gll_sims(lib, *gll_query(spec[0][0], spec[0][1], 301.0), 0, 1, 299.5)
    assert e[0] > 0.999 and b[0] > 0.999, (e, b)                                             # a spectrum against itself


def gll_find(pattern, prefer=""):
    hits = sorted(glob.glob(pattern, recursive=True))
    best = [h for h in hits if prefer and prefer in h.lower()]
    return (best or hits or [None])[0]


def gll_ids(test, test_path):
    """The molecules to answer, in the sample submission's order when there is one next to the test file."""
    ids = list(dict.fromkeys(test.molecule_id.astype(str)))
    ss = Path(test_path).parent / "sample_submission.csv"
    if ss.is_file():
        try:
            s = pd.read_csv(ss, dtype=str, keep_default_na=False)
            if list(s.columns)[:1] == ["molecule_id"] and set(s.molecule_id) == set(ids):
                return s.molecule_id.tolist()
        except Exception:
            pass
    return ids


def gll_main(root, mode, rerun, test_path=None, lib_dir=None):
    assert mode in GLL_MODES, f"PROBE_MODE {mode!r}: one of {GLL_MODES}"
    root = Path(root); t0 = time.time(); strict = not rerun
    test_path = test_path or gll_find("/kaggle/input/**/test.parquet", "casmi")
    assert test_path and os.path.isfile(str(test_path)), "test.parquet not found under /kaggle/input"
    te = pd.read_parquet(test_path)
    need = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]
    assert all(c in te.columns for c in need), f"test.parquet columns: {list(te.columns)}"
    ids = gll_ids(te, test_path)
    rep = dict(mode=mode, run="scoring" if rerun else "commit", molecules=len(ids), use=list(GLL_USE), ppm=GLL_PPM,
               score=GLL_SCORE)
    new = {}
    try:
        gll_self_test()
        if lib_dir is None:
            f = gll_find("/kaggle/input/**/gl_lib_mass.npy")
            assert f, "the library (gl_lib_mass.npy) is not under /kaggle/input: is the dataset attached?"
            lib_dir = os.path.dirname(f)
        lib = gll_load(lib_dir)
        rep.update(library=int(lib["mass"].size), peaks=int(lib["mz"].size), load_s=round(time.time() - t0, 1))
        rows = {}
        for r in te[need].itertuples(index=False):
            rows.setdefault(str(r.molecule_id), []).append((r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct))
        top = 1 if mode == "gll1" else 25
        info = []
        for m in ids:
            ans, d = gll_molecule(lib, rows.get(m, []), top=top)
            new[m] = ans; info.append(d)
        has = [d for d in info if d["adduct"] is not None]
        ok = [d for d in has if d["best"] is not None]
        rep.update(with_adduct=len(has), answered=sum(bool(new[m]) for m in ids),
                   no_candidate=sum(d["cand"] == 0 for d in has), no_peaks=sum(d["cand"] > 0 and d["used"] == 0 for d in has),
                   candidates_median=float(np.median([d["cand"] for d in ok])) if ok else 0.0,
                   candidates_max=int(max([d["cand"] for d in ok], default=0)),
                   best_score_median=round(float(np.median([d["best"] for d in ok])), 3) if ok else None,
                   adducts=te.groupby("molecule_id").adduct.first().value_counts().head(8).to_dict(),
                   search_s=round(time.time() - t0, 1))
        if strict:
            assert rep["library"] >= 100000, f"the library holds {rep['library']} structures"
            assert not has or rep["answered"] >= 1, f"no answer for any of the {len(has)} molecules with a searched adduct"
    except Exception as e:
        if strict:
            raise
        print("[gll] FAILED in the scoring run, every answer is the placeholder:", repr(e)[:500], flush=True)
        new = {}; rep.update(failed=repr(e)[:300])
    out = pd.DataFrame({"molecule_id": ids, "smiles": [";".join(new.get(m) or [PLACEHOLDER]) for m in ids]})
    n = out.smiles.str.count(";") + 1
    assert int(n.max()) <= 25 and (out.smiles != "").all() and out.molecule_id.is_unique
    rep.update(blank=int((out.smiles == PLACEHOLDER).sum()), mean_len=round(float(n.mean()), 2), seconds=round(time.time() - t0, 1))
    root.mkdir(parents=True, exist_ok=True)
    out.to_csv(str(root / "submission.csv") + ".gll_tmp", index=False)
    os.replace(str(root / "submission.csv") + ".gll_tmp", root / "submission.csv")
    (root / "probe_gll.json").write_text(json.dumps(rep))
    print("GLL PROBE", json.dumps(rep), flush=True)
    return rep


if __name__ == "__main__" and "PROBE_MODE" in globals():
    gll_main(globals().get("ROOT", Path("/kaggle/working")), str(PROBE_MODE),
             bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False)),
             globals().get("TEST_PATH"), globals().get("GLL_LIB_DIR"))
