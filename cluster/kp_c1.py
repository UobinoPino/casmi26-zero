"""KP repair: the 0.492 notebook's class-1 identification and second pool, the same code offline and on Kaggle.

  pool2     the 0.492 second engine's curated pool: COCONUT (prvsiyan) + ChEBI / LIPID MAPS + PubChemLite, without the
            structures the first pool (train + COCONUT, casmi26-v2-pool) already holds          -> pool2.parquet
  entropy   library search as the 0.492 second engine does it (prvsiyan's entropy similarity, cleaned spectra, 10 ppm
            on the neutral mass, and the adduct-shifted match: each reference moved by the precursor difference, so
            the same molecule measured as another adduct keeps its losses); per candidate:
            ent_max, ent_mean (over the query spectra), ent_shift, ent_n                       -> ent.parquet
  ext       the external libraries of the 0.492 APEX overlay (Takumu Hata's extlib, MassBank harmonised without the
            competition's own spectra) and the knowledge table's external spectra (mass check passed). Offline, an
            external record that is the same measurement as a query spectrum is dropped        -> ext/
  match     every query molecule against them: square-root cosine, one-to-one peaks at 0.015, precursor 10 ppm +
            0.002, same ion mode; per (molecule, structure) the best cosine and its matched peaks -> match.parquet
  apex-eval the rank-1 rule on honest (out-of-fold) lists, per world: promote the best external match to rank 1 when
            cosine >= TAU with >= K peaks, unless the library already matched at >= LIB_TAU. Grid; chosen on folds
            0-4, reported on the sealed fold too                                                -> apex.json
The rule itself (apex_lists) is the one kp_kaggle.py applies.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_W: dict = {}


def log(*a):
    print(f"[c1 {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------------------------------ prvsiyan's kernels
# Copied from the 0.492 notebook's engine (pv.py: _clean, entropy_sim, entropy_sim_shift), unchanged except that
# they run serially (one molecule per process).
try:
    from numba import njit
    NUMBA = True
except ImportError:                                  # works, but far too slowly for the offline run
    NUMBA = False

    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]

INT_FLOOR, MAX_PEAKS, INT_POWER, ENT_WEIGHT, MZ_TOL, PPM_WIN = 0.002, 256, 1.0, True, 0.01, 10.0


@njit(cache=True, fastmath=True)
def _clean(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx; c = 0
    for i in range(n):
        if it[i] >= thr: c += 1
    idx = np.empty(c, np.int64); j = 0
    for i in range(n):
        if it[i] >= thr: idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float32)
        for i in range(c): v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk): k2[i] = idx[o[i]]
        k2.sort(); idx = k2; c = topk
    om = np.empty(c, np.float32); oi = np.empty(c, np.float32)
    s = 0.0
    for i in range(c):
        om[i] = mz[idx[i]]; v = it[idx[i]] ** power; oi[i] = v; s += v
    if s > 0:
        for i in range(c): oi[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(c):
            if oi[i] > 0: S -= oi[i] * np.log(oi[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S; s2 = 0.0
            for i in range(c): oi[i] = oi[i] ** w; s2 += oi[i]
            if s2 > 0:
                for i in range(c): oi[i] /= s2
    return om, oi


@njit(cache=True, fastmath=True)
def _entropy_sim(qmz, qp, cmz, cp, tol):
    i = 0; j = 0; n = len(qmz); m = len(cmz)
    SA = 0.0
    for x in range(n):
        if qp[x] > 0: SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0: SB -= cp[x] * np.log(cp[x])
    SAB = 0.0; tot = 0.0
    buf = np.empty(n + m, np.float64); b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol: buf[b] = qp[i]; i += 1; b += 1
        elif d > tol: buf[b] = cp[j]; j += 1; b += 1
        else: buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1
    while i < n: buf[b] = qp[i]; i += 1; b += 1
    while j < m: buf[b] = cp[j]; j += 1; b += 1
    for x in range(b): tot += buf[x]
    if tot <= 0: return 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0: SAB -= v * np.log(v)
    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)


@njit(cache=True, fastmath=True)
def _search_rows(qmz, qp, rows, roff, rmz, rit, rprec, qprec, tol):
    """Entropy similarity of one cleaned query against cleaned library rows: (direct, adduct-shifted)."""
    out = np.zeros(len(rows), np.float32); sh = np.zeros(len(rows), np.float32)
    for k in range(len(rows)):
        r = rows[k]; a = roff[r]; b = roff[r + 1]
        if b <= a: continue
        cm = rmz[a:b]; cp = rit[a:b]
        s = _entropy_sim(qmz, qp, cm, cp, tol)
        out[k] = s
        shift = qprec - rprec[r]
        if shift > -0.001 and shift < 0.001:
            sh[k] = s
        else:
            sm = np.empty(len(cm), np.float32)
            for i in range(len(cm)): sm[i] = cm[i] + shift
            s2 = _entropy_sim(qmz, qp, sm, cp, tol)
            sh[k] = s if s > s2 else s2
    return out, sh


@njit(cache=True)
def _clean_store(off, allmz, allin, floor, topk, power, ent_weight):
    n = len(off) - 1
    lens = np.zeros(n + 1, np.int64)
    for k in range(n):
        cm, _ = _clean(allmz[off[k]:off[k + 1]], allin[off[k]:off[k + 1]], floor, topk, power, ent_weight)
        lens[k + 1] = lens[k] + len(cm)
    om = np.empty(lens[n], np.float32); oi = np.empty(lens[n], np.float32)
    for k in range(n):
        cm, ci = _clean(allmz[off[k]:off[k + 1]], allin[off[k]:off[k + 1]], floor, topk, power, ent_weight)
        om[lens[k]:lens[k + 1]] = cm; oi[lens[k]:lens[k + 1]] = ci
    return lens, om, oi


# ------------------------------------------------------------------------------------------ masses (pv.py)
_EL = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163,
           Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473, Si=27.9769265325, Se=79.9165213,
           Na=22.9897692809, K=38.96370668, B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778)
E_ = 0.00054857990; PROTON = _EL["H"] - E_; H2O = 2 * _EL["H"] + _EL["O"]
NH4 = _EL["N"] + 4 * _EL["H"]; FORMATE = _EL["C"] + 2 * _EL["H"] + 2 * _EL["O"]
ACETATE = 2 * _EL["C"] + 4 * _EL["H"] + 2 * _EL["O"]
ADDUCTS = {
    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4 - E_), "[M+Na]+": (1, 1, _EL["Na"] - E_),
    "[M+K]+": (1, 1, _EL["K"] - E_), "[M-H2O+H]+": (1, 1, PROTON - H2O), "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+2H]2+": (1, 2, 2 * PROTON), "[M]+": (1, 1, -E_), "[M-H2O]+": (1, 1, -E_ - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + _EL["C"] + 4 * _EL["H"] + _EL["O"]),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * _EL["C"] + 3 * _EL["H"] + _EL["N"]),
    "[M-H]-": (1, 1, -PROTON), "[M-H2O-H]-": (1, 1, -PROTON - H2O), "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON), "[M+Cl]-": (1, 1, _EL["Cl"] + E_), "[M]-": (1, 1, E_),
    "[M-2H]-": (1, 2, -2 * PROTON), "[M+Na-2H]-": (1, 1, _EL["Na"] - 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON), "[2M+Na]+": (2, 1, _EL["Na"] - E_), "[2M+NH4]+": (2, 1, NH4 - E_),
    "[2M+K]+": (2, 1, _EL["K"] - E_), "[2M-H]-": (2, 1, -PROTON), "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON), "[2M+Na-2H]-": (2, 1, _EL["Na"] - 2 * PROTON),
    "[3M+H]+": (3, 1, PROTON), "[3M-H]-": (3, 1, -PROTON),
}


def neutral_mass(mz, adduct):
    mz = np.asarray(mz, np.float64)
    out = np.full(len(mz), np.nan); ad = np.asarray(adduct, dtype=object)
    for a, (n, z, d) in ADDUCTS.items():
        m = ad == a
        if m.any():
            out[m] = (mz[m] * z - d) / n
    return out


def formula_mass(f):
    import re
    if not isinstance(f, str) or not f:
        return np.nan
    m = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el not in _EL:
            return np.nan
        m += _EL[el] * (int(n) if n else 1)
    return m


def is_pos(adduct, mode):
    a = str(adduct).strip()
    if a.endswith("+"):
        return True
    if a.endswith("-"):
        return False
    return not str(mode).lower().startswith("n")


def mol_targets(q):
    """One neutral mass per molecule: median over its spectra with a tabulated adduct, else the proton guess."""
    m = neutral_mass(q.precursor_mz.to_numpy(np.float64), q.adduct.astype(str).to_numpy(object))
    guess = np.array([p - PROTON if is_pos(a, mo) else p + PROTON for p, a, mo in zip(q.precursor_mz, q.adduct, q.ionization_mode)])
    t = pd.DataFrame({"mol": q.molecule_id.astype(str).to_numpy(), "m": m, "g": guess})
    known = t.dropna(subset=["m"]).groupby("mol").m.median()
    out = t.groupby("mol").g.median()
    out.loc[known.index] = known
    return out.to_dict()


# ------------------------------------------------------------------------------------------ pool2
def _load_fp_meta(d, stem):
    import pickle
    d = Path(d)
    m = pickle.load(open(d / f"{stem}_meta.pkl", "rb"))
    keys = np.asarray(m["keys"], dtype=object); smi = np.asarray(m["smiles"], dtype=object)
    mass = np.load(d / f"{stem}_mass.npy").astype(np.float64)
    assert len(keys) == len(smi) == len(mass), (d, len(keys), len(smi), len(mass))
    return pd.DataFrame({"key14": keys.astype(str), "smiles": smi.astype(str), "mass": mass})


def pool2(a):
    parts = []
    for name, d, stem in (("coco", a.coco, "coco"), ("bio", a.bio, "bio"), ("pcl", a.pclite, "pubchemlite")):
        if not d:
            log(f"pool2: {name} not given"); continue
        t = _load_fp_meta(d, stem); t["src2"] = name
        parts.append(t); log(f"pool2: {name} {len(t):,} structures from {d}")
    if not parts:
        raise SystemExit("pool2: no source")
    p = pd.concat(parts, ignore_index=True)
    p = p[np.isfinite(p.mass) & (p.mass > 0)].drop_duplicates("key14")        # first source wins (COCONUT, then ChEBI ...)
    n0 = len(p)
    if a.v2pool:
        pm = pd.read_parquet(Path(a.v2pool) / "pool_meta.parquet")
        kc = "key" if "key" in pm else ("inchikey14" if "inchikey14" in pm else None)
        if kc:
            p = p[~p.key14.isin(set(pm[kc].astype(str)))]
        log(f"pool2: {n0 - len(p):,} already in the first pool ({kc}) dropped")
    p = p.sort_values("mass", kind="mergesort").reset_index(drop=True)
    p.to_parquet(a.out, index=False)
    log(f"POOL2 {len(p):,} structures {p.src2.value_counts().to_dict()} -> {a.out}")


# ------------------------------------------------------------------------------------------ entropy library search
def _load_library(train, qrows, key_of):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train)
    cols = ["inchikey14", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities", "molecular_formula"]
    cols = [c for c in cols if c in pf.schema_arrow.names]
    offs, mzs, its, prec, add, ik, form = [np.zeros(1, np.int64)], [], [], [], [], [], []
    start, base = 0, 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols).to_pandas()
        rows = np.arange(start, start + len(t)); start += len(t)
        keep = ~np.isin(rows, qrows)
        t = t[keep]
        for mz, it in zip(t.ms2_mzs, t.ms2_normalized_intensities):
            mz = np.asarray(mz, np.float32); it = np.asarray(it, np.float32)
            n = min(len(mz), len(it))
            mzs.append(mz[:n]); its.append(it[:n]); base += n; offs.append(np.array([base], np.int64))
        prec.append(t.precursor_mz.to_numpy(np.float64)); add += t.adduct.astype(str).tolist(); ik += t.inchikey14.astype(str).tolist()
        form += (t.molecular_formula.tolist() if "molecular_formula" in t else [None] * len(t))
    off = np.concatenate(offs); mz = np.concatenate(mzs) if mzs else np.zeros(0, np.float32)
    it = np.concatenate(its) if its else np.zeros(0, np.float32)
    prec = np.concatenate(prec); add = np.asarray(add, object)
    fm = {f: formula_mass(f) for f in set(x for x in form if isinstance(x, str))}
    nmf = np.array([fm.get(f, np.nan) if isinstance(f, str) else np.nan for f in form])
    nm = np.where(np.isfinite(nmf), nmf, neutral_mass(prec, add))
    keys = np.array([key_of.get(k, k) for k in ik], object)
    roff, rmz, rit = _clean_store(off, mz, it, INT_FLOOR, MAX_PEAKS, INT_POWER, ENT_WEIGHT)
    ok = np.isfinite(nm) & (np.diff(roff) > 0)
    rows = np.flatnonzero(ok)
    rows = rows[np.argsort(nm[rows], kind="mergesort")]
    log(f"entropy library: {len(prec):,} spectra ({len(qrows):,} query spectra left out), {len(rows):,} usable; "
        f"neutral mass from the formula for {np.isfinite(nmf).mean():.1%}")
    return dict(roff=roff, rmz=rmz, rit=rit, prec=prec.astype(np.float32), nm_sorted=nm[rows], rows=rows, keys=keys)


def _ent_task(mol):
    L = _W["L"]; specs, target = _W["q"][mol]
    tol = target * PPM_WIN / 1e6
    lo, hi = np.searchsorted(L["nm_sorted"], target - tol, "left"), np.searchsorted(L["nm_sorted"], target + tol, "right")
    rows = L["rows"][lo:hi]
    if not len(rows) or not specs:
        return mol, None
    u, inv = np.unique(L["keys"][rows].astype(str), return_inverse=True)
    M = np.zeros((len(specs), len(u)), np.float32); MS = np.zeros_like(M)
    for j, (qm, qp, qprec) in enumerate(specs):
        s, s2 = _search_rows(qm, qp, rows, L["roff"], L["rmz"], L["rit"], L["prec"], np.float32(qprec), MZ_TOL)
        np.maximum.at(M[j], inv, s); np.maximum.at(MS[j], inv, s2)
    cnt = np.bincount(inv, minlength=len(u))
    return mol, pd.DataFrame({"mol": mol, "key": u, "ent_max": M.max(0), "ent_mean": M.mean(0), "ent_shift": MS.max(0),
                              "ent_n": cnt.astype(np.float32)})


def entropy(a):
    if not NUMBA:
        log("WARNING: numba is missing; the search runs in plain Python (very slow)")
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    key_of = {}
    if a.assignment:
        asg = pd.read_parquet(a.assignment, columns=["inchikey14", "metric_key"])
        key_of = dict(zip(asg.inchikey14.astype(str), asg.metric_key.astype(str)))
    qrows = np.load(a.query_rows) if a.query_rows else np.zeros(0, np.int64)
    L = _load_library(a.train, qrows, key_of)
    tg = mol_targets(q)
    qs = {}
    for mol, g in q.groupby("molecule_id"):
        sp = []
        for mz, it, prec in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz):
            mz = np.asarray(mz, np.float32); it = np.asarray(it, np.float32)
            n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
            k = mz <= float(prec) + 2.0                       # as the 0.492 engine: peaks to the precursor + 2
            mz, it = mz[k], it[k]
            if len(it) and it.max() > 0:
                it = it / it.max()
            cm, ci = _clean(mz, it, INT_FLOOR, MAX_PEAKS, INT_POWER, ENT_WEIGHT)
            if len(cm):
                sp.append((cm, ci, float(prec)))
        qs[mol] = (sp, float(tg[mol]))
    _W.update(L=L, q=qs)
    mols = list(qs)
    if mols:                                                  # compile once before the fork
        _ent_task(mols[0])
    parts, t0 = [], time.time()
    with Pool(a.procs) as p:
        for n, (mol, f) in enumerate(p.imap_unordered(_ent_task, mols, chunksize=8), 1):
            if f is not None:
                parts.append(f)
            if n % 500 == 0 or n == len(mols):
                log(f"entropy {n}/{len(mols)} molecules, {time.time() - t0:.0f} s")
    E = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["mol", "key", "ent_max", "ent_mean", "ent_shift", "ent_n"])
    if a.cands:
        c = pd.read_parquet(a.cands, columns=["mol", "key"]).drop_duplicates()
        c["mol"] = c.mol.astype(str); c["key"] = c.key.astype(str)
        E = c.merge(E, on=["mol", "key"], how="left")     # offline the answer is a candidate (added by hand): its row stays
        for col in ("ent_max", "ent_mean", "ent_shift", "ent_n"):
            E[col] = E[col].fillna(0.0).astype(np.float32)
    E.to_parquet(a.out, index=False)
    best = E.groupby("mol").ent_max.max() if len(E) else pd.Series(dtype=float)
    qt = lambda v: "/".join(f"{x:.2f}" for x in np.quantile(v, [0.1, 0.5, 0.9])) if len(v) else "none"
    log(f"ENT {len(E)} rows of {E.mol.nunique()} molecules -> {a.out}; best match per molecule 10/50/90 %: {qt(best.to_numpy())}; "
        f"molecules with a match >= 0.9: {int((best >= 0.9).sum())}")


# ------------------------------------------------------------------------------------------ external libraries
def _peaks(mz, it):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
    k = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[k], it[k]
    o = np.argsort(mz, kind="stable")
    return mz[o], it[o]


def apex_cos(qm, qi, rm, ri, tol=0.015):
    """The APEX overlay's similarity: sqrt intensities, unit length, one-to-one peaks greedily by product."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa = np.sqrt(qi); qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = np.sqrt(ri); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left"); j1 = np.searchsorted(rm, qm + tol, "right")
    cnt = j1 - j0
    if cnt.sum() == 0:
        return 0.0, 0
    ii = np.repeat(np.arange(len(qm)), cnt)
    jj = np.concatenate([np.arange(a, b) for a, b in zip(j0, j1) if b > a])
    pr = qa[ii] * ra[jj]
    o = np.lexsort((jj, ii, -pr))                        # largest product first; ties as the original's tuple sort
    ui, uj, s, n = set(), set(), 0.0, 0
    for k in o:
        i, j = int(ii[k]), int(jj[k])
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += float(pr[k]); n += 1
    return s, n


def _same_record(qm, qi, rm, ri):
    """The same measurement deposited twice: the cosine at 0.001 m/z (re-measurements rarely agree that closely)."""
    s, n = apex_cos(qm, qi, rm, ri, tol=0.001)
    return s >= 0.98 and n >= 3


def ext(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    smi, mode, prec, src, MZ, IT = [], [], [], [], [], []

    def add(s, m, p, sr, mz, it):
        mz, it = _peaks(mz, it)
        if len(mz) < 3 or not np.isfinite(p) or not isinstance(s, str) or not s:
            return
        smi.append(s); mode.append(m); prec.append(float(p)); src.append(sr); MZ.append(mz.astype(np.float32)); IT.append(it.astype(np.float32))
    if a.extlib:
        d = Path(a.extlib)
        meta = pd.read_parquet(d / "ext_meta.parquet")
        mz_all = np.load(d / "ext_mz.npy", mmap_mode="r"); in_all = np.load(d / "ext_in.npy", mmap_mode="r")
        assert len(meta) == len(mz_all) == len(in_all), (len(meta), mz_all.shape, in_all.shape)
        for i, r in enumerate(meta.itertuples(index=False)):
            add(str(r.normalized_smiles), 1 if "pos" in str(r.ionization_mode).lower() else -1, float(r.precursor_mz), "extlib",
                mz_all[i], in_all[i])
        log(f"extlib: {len(smi):,} spectra")
    if a.massbank:
        n0 = len(smi)
        mb = pd.read_parquet(a.massbank, columns=["smiles", "exact_mass", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities", "is_casmi_subset"])
        n_sub = int(mb.is_casmi_subset.astype(bool).sum())
        mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
        for r in mb.itertuples(index=False):
            m = 1 if "pos" in str(r.ion_mode).lower() else -1
            p = float(r.precursor_mz) if r.precursor_mz is not None and np.isfinite(r.precursor_mz) and str(r.adduct) in ADDUCTS \
                else float(r.exact_mass) + PROTON * m     # the APEX overlay's own guess where the record has no usable adduct
            add(str(r.smiles), m, p, "massbank", r.mzs, r.intensities)
        log(f"MassBank: {len(smi) - n0:,} spectra ({n_sub:,} of the competition's own left out)")
    if a.table:
        n0 = len(smi)
        d = Path(a.table) / "external_reference_spectra"
        dl = pd.read_parquet(d / "external_delta.parquet", columns=["smiles", "precursor_mz", "ionization_mode", "ms2_mzs",
                                                                      "ms2_normalized_intensities", "record_id", "source"])
        qu = pd.read_parquet(d / "external_record_quality.parquet", columns=["delta_row", "mass_check_status"])
        ok = set(qu.delta_row[qu.mass_check_status == "within_diagnostic_threshold"].astype(int))
        for i, r in enumerate(dl.itertuples(index=False)):
            if i in ok:
                add(str(r.smiles), 1 if str(r.ionization_mode) == "positive" else -1, float(r.precursor_mz), "table",
                    r.ms2_mzs, r.ms2_normalized_intensities)
        log(f"knowledge table: {len(smi) - n0:,} spectra (mass check passed, of {len(dl):,})")
    if not smi:
        raise SystemExit("ext: no external spectra")
    prec = np.array(prec); mode = np.array(mode, np.int8)
    drop = np.zeros(len(smi), bool)
    if a.train and a.query_rows:                     # offline: a query spectrum deposited again elsewhere is no reference
        import pyarrow.parquet as pq
        qrows = np.sort(np.load(a.query_rows))
        pf = pq.ParquetFile(a.train); start = 0; Q = []
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            k = qrows[(qrows >= start) & (qrows < start + n)] - start
            if len(k):
                t = pf.read_row_group(g, columns=["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas().iloc[k]
                for r in t.itertuples(index=False):
                    qm, qi = _peaks(r.ms2_mzs, r.ms2_normalized_intensities)
                    Q.append((float(r.precursor_mz), 1 if is_pos(r.adduct, r.ionization_mode) else -1, qm, qi))
            start += n
        o = np.argsort(prec, kind="stable"); ps = prec[o]
        for qp, qmode, qm, qi in Q:
            lo, hi = np.searchsorted(ps, qp - 0.01), np.searchsorted(ps, qp + 0.01, "right")
            for j in o[lo:hi]:
                if not drop[j] and mode[j] == qmode and _same_record(qm, qi, MZ[j], IT[j]):
                    drop[j] = True
        log(f"external records that are a query spectrum again (dropped): {int(drop.sum()):,} "
            f"({pd.Series(np.array(src)[drop]).value_counts().to_dict()}) of {len(smi):,}; {len(Q):,} query spectra checked")
    keep = np.flatnonzero(~drop)
    keep = keep[np.argsort(prec[keep], kind="stable")]
    lens = np.array([len(MZ[i]) for i in keep], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    np.savez(out / "peaks.npz", off=off, mz=np.concatenate([MZ[i] for i in keep]), it=np.concatenate([IT[i] for i in keep]))
    pd.DataFrame({"smiles": np.array(smi, object)[keep], "mode": mode[keep], "prec": prec[keep],
                  "src": np.array(src, object)[keep]}).to_parquet(out / "meta.parquet", index=False)
    log(f"EXT {len(keep):,} reference spectra of {len(set(np.array(smi, object)[keep])):,} structures -> {out}")


def _match_task(mol):
    S = _W["S"]; best = {}
    for qp, qmode, qm, qi in _W["q"][mol]:
        tol = qp * 10e-6 + 0.002
        lo, hi = np.searchsorted(S["prec"], qp - tol, "left"), np.searchsorted(S["prec"], qp + tol, "right")
        for j in range(lo, hi):
            if S["mode"][j] != qmode:
                continue
            a, b = S["off"][j], S["off"][j + 1]
            c, n = apex_cos(qm, qi, S["mz"][a:b].astype(np.float64), S["it"][a:b].astype(np.float64))
            if n >= 3 and c >= _W["min_cos"]:
                s = S["smiles"][j]
                if c > best.get(s, (0.0, 0, ""))[0]:
                    best[s] = (c, n, S["src"][j])
    return mol, best


def _mkey(s):
    from casmi26.metric import metric_key
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def match(a):
    d = Path(a.store)
    z = np.load(d / "peaks.npz"); meta = pd.read_parquet(d / "meta.parquet")
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    qs = {}
    for r in q.itertuples(index=False):
        qm, qi = _peaks(r.ms2_mzs, r.ms2_normalized_intensities)
        k = qm <= float(r.precursor_mz) + 0.5
        qs.setdefault(r.molecule_id, []).append((float(r.precursor_mz), 1 if is_pos(r.adduct, r.ionization_mode) else -1, qm[k], qi[k]))
    _W.update(S=dict(off=z["off"], mz=z["mz"], it=z["it"], prec=meta.prec.to_numpy(np.float64), mode=meta["mode"].to_numpy(np.int8),
                     smiles=meta.smiles.to_numpy(object), src=meta.src.to_numpy(object)), q=qs, min_cos=a.min_cos)
    rows = []
    with Pool(a.procs) as p:
        for mol, best in p.imap_unordered(_match_task, list(qs), chunksize=8):
            rows += [(mol, s, c, n, sr) for s, (c, n, sr) in best.items()]
    M = pd.DataFrame(rows, columns=["mol", "smiles", "cos", "n", "src"])
    if len(M):
        us = M.smiles.drop_duplicates().tolist()
        with Pool(a.procs) as p:
            ks = p.map(_mkey, us, chunksize=64)
        M["key"] = M.smiles.map(dict(zip(us, ks)))
        M = M.dropna(subset=["key"]).sort_values(["mol", "cos"], ascending=[True, False]).drop_duplicates(["mol", "key"])
    else:
        M["key"] = []
    M.to_parquet(a.out, index=False)
    b = M.groupby("mol").cos.max() if len(M) else pd.Series(dtype=float)
    log(f"MATCH {len(M)} (molecule, structure) pairs of {M.mol.nunique()} molecules -> {a.out}; molecules with a match "
        f">= 0.80 (4 peaks): {int(((M.cos >= 0.8) & (M.n >= 4)).groupby(M.mol).any().sum()) if len(M) else 0} of {len(qs)}")


# ------------------------------------------------------------------------------------------ the rank-1 rule
APEX_DEFAULT = dict(TAU=0.80, K=4, LIB_TAU=0.90)      # the 0.492 notebook's values


def apex_pick(m, lib_max, TAU, K, LIB_TAU, exclude=None):
    """m: one molecule's match rows (key, smiles, cos, n). Returns (key, smiles) to put first, or None."""
    if m is None or not len(m) or lib_max >= LIB_TAU:
        return None
    m = m[(m.n >= K) & (m.cos >= TAU)]
    if exclude is not None:
        m = m[m.key != exclude]
    if not len(m):
        return None
    r = m.sort_values("cos", ascending=False, kind="stable").iloc[0]
    return r.key, r.smiles


def apex_lists(lists, keys, M, lib_max, cfg):
    """lists/keys: {mol: [smiles]}, {mol: [metric keys]} (same order). Returns new lists and the count changed."""
    by = {k: g for k, g in M.groupby("mol")} if len(M) else {}
    out, n = {}, 0
    for mol, smis in lists.items():
        p = apex_pick(by.get(mol), float(lib_max.get(mol, 0.0)), cfg["TAU"], cfg["K"], cfg["LIB_TAU"])
        if p is None:
            out[mol] = smis; continue
        ks = keys[mol]
        new = [p[1]] + [s for s, k in zip(smis, ks) if k != p[0]]
        out[mol] = new[:25]
        n += int(not ks or ks[0] != p[0])
    return out, n


def apex_eval(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kp_rank
    S = pd.read_parquet(a.scores)
    M = pd.read_parquet(a.match)
    E = pd.read_parquet(a.ent, columns=["mol", "key", "ent_max"])
    W = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    rr = lambda r: np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)
    S = S.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    by = {k: g for k, g in M.groupby("mol")}
    # the library's best match per molecule as each world sees it (pool / PubChem: the answer has no spectra)
    E_other = E[E.mol != E.key].groupby("mol").ent_max.max()
    E_all = E.groupby("mol").ent_max.max()
    recs = []
    for qid, g in S.groupby("qid", sort=False):
        w, mol = g.world.iloc[0], g.mol.iloc[0]
        ks = g.key.tolist(); pos = ks.index(mol) + 1 if mol in ks else 0
        lm = float((E_all if w == "c1" else E_other).get(mol, 0.0))
        recs.append((qid, w, mol, g.role.iloc[0], int(g.fold.iloc[0]), pos, ks[:pos - 1] if pos else ks[:25], lm))
    base = pd.DataFrame([r[:6] for r in recs], columns=["qid", "world", "mol", "role", "fold", "rank"])

    def run(TAU, K, LIB_TAU, keep_answer_ext=False):
        new = []
        for qid, w, mol, role, fold, pos, above, lm in recs:
            ex = None if (w == "c1" or keep_answer_ext) else mol
            p = apex_pick(by.get(mol), lm, TAU, K, LIB_TAU, exclude=ex)
            if p is None:
                new.append(pos)
            elif p[0] == mol:
                new.append(1)
            elif pos == 0:
                new.append(0)
            else:
                new.append(pos if p[0] in above else pos + 1)
        return np.array(new)

    def table(r, mask):
        t = base[mask].assign(m=rr(r[mask]), b=rr(base["rank"].to_numpy()[mask]))
        return t.groupby(["world", "role"]).agg(before=("b", "mean"), after=("m", "mean")).reset_index()

    def sel(t, col):
        return float(sum(W.get(w, 0) * kp_rank.ROLE_W.get(r, 0) * v for w, r, v in zip(t.world, t.role, t[col])))
    cv, se = (base.fold >= 0).to_numpy(), (base.fold == -1).to_numpy()
    rows = []
    for TAU in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01):
        for K in (3, 4, 6):
            for LT in (0.80, 0.90, 1.01):
                r = run(TAU, K, LT)
                t = table(r, cv)
                rows.append(dict(TAU=TAU, K=K, LIB_TAU=LT, before=round(sel(t, "before"), 5), after=round(sel(t, "after"), 5),
                                 changed_rank1=int(((r == 1) != (base["rank"].to_numpy() == 1))[cv].sum()),
                                 **{f"{w}": round(float(t[t.world == w].after.mean() - t[t.world == w].before.mean()), 4) for w in W}))
    G = pd.DataFrame(rows).sort_values(["after", "TAU", "LIB_TAU"], ascending=[False, False, True], kind="stable")   # ties: the stricter rule
    G.to_csv(Path(a.out).with_suffix(".grid.csv"), index=False)
    ch = G.iloc[0]
    cfg = dict(TAU=float(ch.TAU), K=int(ch.K), LIB_TAU=float(ch.LIB_TAU))
    print("\nAPEX RULE GRID (folds 0-4; selection before -> after; per world: change of mean MRR), best 12:")
    print(G.head(12).to_string(index=False))
    d0 = G[(G.TAU == 0.80) & (G.K == 4) & (G.LIB_TAU == 0.90)].iloc[0]
    print(f"\nthe 0.492's values (0.80, 4, 0.90): {d0.before:.4f} -> {d0.after:.4f}; chosen {cfg}: {ch.before:.4f} -> {ch.after:.4f}")
    for name, kw in (("chosen", cfg), ("0.492", APEX_DEFAULT)):
        r = run(kw["TAU"], kw["K"], kw["LIB_TAU"])
        t = table(r, se)
        print(f"SEALED fold, {name} {kw}: selection {sel(t, 'before'):.4f} -> {sel(t, 'after'):.4f}")
        print(t.round(4).to_string(index=False))
    r = run(cfg["TAU"], cfg["K"], cfg["LIB_TAU"], keep_answer_ext=True)
    t = table(r, cv)
    print("\nIF the pool / PubChem answers' own external spectra counted (class 1 through the external libraries only):")
    print(t.round(4).to_string(index=False))
    if cfg["TAU"] > 1.0:
        log("the rule never helps out of fold: it is OFF (TAU > 1)")
    Path(a.out).write_text(json.dumps(dict(cfg, grid_best=float(ch.after), before=float(ch.before),
                                            default_after=float(d0.after)), indent=1))
    log(f"APEX {cfg} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool2"); p.add_argument("--coco", default=""); p.add_argument("--bio", default="")
    p.add_argument("--pclite", default=""); p.add_argument("--v2pool", default=""); p.add_argument("--out", required=True)
    p = sub.add_parser("entropy"); p.add_argument("--train", required=True); p.add_argument("--queries", required=True)
    p.add_argument("--cands", default=""); p.add_argument("--out", required=True); p.add_argument("--assignment", default="")
    p.add_argument("--query-rows", default=""); p.add_argument("--procs", type=int, default=8)
    p = sub.add_parser("ext"); p.add_argument("--extlib", default=""); p.add_argument("--massbank", default="")
    p.add_argument("--table", default=""); p.add_argument("--out", required=True)
    p.add_argument("--train", default=""); p.add_argument("--query-rows", default="")
    p = sub.add_parser("match"); p.add_argument("--store", required=True); p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=8); p.add_argument("--min-cos", type=float, default=0.5)
    p = sub.add_parser("apex-eval"); p.add_argument("--scores", required=True); p.add_argument("--match", required=True)
    p.add_argument("--ent", required=True); p.add_argument("--out", required=True)
    p.add_argument("--weights", default="pool=0.51,pc=0.17,c1=0.15")
    a = ap.parse_args()
    {"pool2": pool2, "entropy": entropy, "ext": ext, "match": match, "apex-eval": apex_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
