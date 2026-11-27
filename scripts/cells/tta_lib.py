

# ======================================================================================================================
# casmi26 test-time variants, shared helpers (scripts/cells/tta_lib.py). scripts/ship_tta.sh writes TTA = dict(mode=...)
# above and appends this cell after the 0.492 notebook's last cell. Rules every variant follows:
#   - identified molecules (pipeline library similarity >= 0.9, or led by the external-library overlay) are never touched
#   - recall variants only INSERT new structures (by the metric's identity) at ranks 3-5: ranks 1 and 2 never move
#   - any failure, or a session past 8.45 h, leaves submission.csv as it is
#   - the commit run (not the scoring rerun) works on 30 molecules: a check that the cell runs, printed as [tta] lines
# ======================================================================================================================
import glob, importlib.util, json, os, re, shutil, sys, time, types, zlib
from pathlib import Path

import numpy as np
import pandas as pd

_XW, _XI = '/kaggle/working', '/kaggle/input'
_XT0 = time.time()


def _x_log(*a):
    print('[tta]', *a, flush=True)


def _x_cfg(**defaults):
    c = dict(defaults)
    c.update(globals().get('TTA', {}))
    return c


def _x_deadline(minutes):
    d = time.time() + minutes * 60
    t0 = globals().get('NB_T0')
    if t0 is not None:
        d = min(d, t0 + 8.45 * 3600)
    return d


def _x_limit():
    return 30 if globals().get('IS_RERUN') is False else None


def _x_find(name, prefer=''):
    hits = sorted(glob.glob(_XI + '/**/' + name, recursive=True), key=lambda p: (prefer not in p.lower(), len(p)))
    return hits[0] if hits else None


def _x_state():
    sp = os.path.join(_XW, 'submission.csv')
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    te = pd.read_parquet(_x_find('test.parquet', 'mass-spectra'))
    te['molecule_id'] = te.molecule_id.astype(str)
    return sp, sub, L, te


def _x_identified(L):
    ids = set()
    p = os.path.join(_XW, 'frozen_candidate_evidence.parquet')
    if os.path.exists(p):
        ev = pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        for m, v in ev.groupby(ev.molecule_id.astype(str), sort=False).library_max.max().items():
            if v == v and v >= 0.9:
                ids.add(m)
    pre = os.path.join(_XW, 'submission_pre_apex_extlib.csv')
    if os.path.exists(pre):
        b = pd.read_csv(pre, dtype=str, keep_default_na=False)
        for m, s in zip(b.molecule_id.astype(str), b.smiles):
            if m in L and L[m] and s.split(';')[0] != L[m][0]:
                ids.add(m)
    return ids


def _x_targets(L, te):
    """Neutral mass per molecule: the pipeline's own target where it wrote one, else precursor and adduct."""
    target = {}
    e4 = os.path.join(_XW, 'e004_candidate_inputs.json')
    if os.path.exists(e4):
        for m, p in json.load(open(e4)).get('pubchem', {}).items():
            try:
                if p.get('target') and np.isfinite(float(p['target'])):
                    target[str(m)] = float(p['target'])
            except (TypeError, ValueError, AttributeError):
                pass
    AD = {'[M+H]+': -1.007276, '[M-H]-': 1.007276, '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M+NH4]+': -18.033823,
          '[M+HCOO]-': -44.998201, '[M-H2O+H]+': 17.003288, '[M+Cl]-': -34.969402}
    for (m, ad), g in te.groupby(['molecule_id', 'adduct']):
        if m not in target and str(ad) in AD:
            target[m] = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce'))) + AD[str(ad)]
    return target


_XKC, _XTAUT = {}, []


def _x_key(s):
    """The metric's identity: stereo removed, tautomer canonical, InChIKey first block."""
    if s not in _XKC:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        if not _XTAUT:
            _XTAUT.append(rdMolStandardize.TautomerEnumerator())
        k = None
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                Chem.RemoveStereochemistry(mol)
                k = (Chem.MolToInchiKey(_XTAUT[0].Canonicalize(mol)) or '')[:14] or None
        except Exception:
            k = None
        _XKC[s] = k
    return _XKC[s]


def _x_insert(lst, new, at=3):
    """New structures at rank `at` and below; the first at-1 entries never move; at most 25."""
    head, rest = lst[:at - 1], lst[at - 1:]
    seen = set(lst)
    add = [s for s in new if s not in seen]
    return (head + add + rest)[:25]


def _x_blend(lst, score, lam, top):
    """N-1c's rule on the first `top` entries: order by z(-log rank) + lam * z(score); the rest stays."""
    n = min(top, len(lst))
    s = np.asarray(score[:n], np.float64)
    if n < 2 or not np.isfinite(s).any():
        return lst
    s = np.where(np.isfinite(s), s, np.nanmin(s))
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    base = -np.log(np.arange(1, n + 1))
    o = np.argsort(-(z(base) + lam * z(s)), kind='stable')
    return [lst[i] for i in o] + lst[n:]


def _x_save(sp, sub, L, new, tag):
    shutil.copy(sp, os.path.join(_XW, f'submission_pre_{tag}.csv'))
    out = []
    for m in sub.molecule_id.astype(str):
        v = new.get(m, L[m])
        assert 1 <= len(v) <= 25 and len(set(v)) == len(v) and all(v), m
        out.append(';'.join(v))
    sub = sub.copy()
    sub['smiles'] = out
    sub.to_csv(sp + '.tmp', index=False)
    os.replace(sp + '.tmp', sp)
    ch = sum(new[m] != L[m] for m in new)
    t1 = sum(new[m][:1] != L[m][:1] for m in new)
    t2 = sum(new[m][:2] != L[m][:2] for m in new)
    return dict(changed=ch, top1_changed=t1, top2_changed=t2)


# ---------------------------------------------------------------------------------------------- parallel structure work
def _x_pool():
    import multiprocessing as mp
    return mp.get_context('fork').Pool(max(1, min(4, os.cpu_count() or 1)))


def _x_parse_chunk(smis):
    """(packed Morgan r2 2048 bits or None, formula or None) per SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
        except Exception:
            m = None
        if m is None:
            out.append((None, None))
        else:
            out.append((np.packbits(g.GetFingerprintAsNumPy(m).astype(bool)), rdMolDescriptors.CalcMolFormula(m)))
    return out


def _x_tt_chunk(smis):
    """Packed Morgan r2 4096 bits, exactly as cluster/tt.py (_bits) computes them."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
            out.append(None if m is None else np.packbits(g.GetFingerprintAsNumPy(m).astype(bool)))
        except Exception:
            out.append(None)
    return out


def _x_map(pool, fn, items, chunk=400):
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    return [v for r in pool.map(fn, parts) for v in r] if parts else []


def _x_tani(A, B):
    """Tanimoto of packed rows A (n) against B (m)."""
    a = np.unpackbits(A, axis=1).astype(np.float32)
    b = np.unpackbits(B, axis=1).astype(np.float32)
    inter = a @ b.T
    return inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1.0)


# ---------------------------------------------------------------------------------------------- PubChem tier
class _XTier:
    def __init__(self):
        p = _x_find('pc_mass.npy')
        assert p, 'PubChem tier (pc_mass.npy) not mounted'
        d = os.path.dirname(p)
        self.mass = np.load(p, mmap_mode='r')
        self.off = np.load(os.path.join(d, 'pc_off.npy'), mmap_mode='r')
        self.buf = np.load(os.path.join(d, 'pc_smiles.npy'), mmap_mode='r')
        self.pop = None
        q = _x_find('pc_lsid.npy')
        if q:
            a = np.load(q, mmap_mode='r')
            if a.ndim == 1 and len(a) == len(self.mass):
                self.pop = a

    def window(self, m, ppm=10.0, cap=20000, popular=0, seed=0):
        """Row numbers within ppm of m; above cap: the `popular` most documented and a random rest."""
        tol = m * ppm * 1e-6
        a, b = int(np.searchsorted(self.mass, m - tol)), int(np.searchsorted(self.mass, m + tol, 'right'))
        idx = np.arange(a, b)
        if len(idx) > cap:
            rng = np.random.default_rng(seed)
            if popular and self.pop is not None:
                pv = np.asarray(self.pop[a:b], np.float64)
                top = idx[np.argsort(-pv, kind='stable')[:popular]]
                rest = np.setdiff1d(idx, top)
                idx = np.sort(np.concatenate([top, rng.choice(rest, min(cap - len(top), len(rest)), replace=False)]))
            else:
                idx = np.sort(rng.choice(idx, cap, replace=False))
        return idx

    def smiles(self, i):
        return bytes(self.buf[int(self.off[i]):int(self.off[i + 1])]).decode('ascii', 'replace')

    def popularity(self, idx):
        return np.zeros(len(idx)) if self.pop is None else np.asarray(self.pop[np.asarray(idx, np.int64)], np.float64)


# ---------------------------------------------------------------------------------------------- the notebook's scorers
_XKIT = {}


def _x_kit_chunk(args):
    """The kit's structure features (its own code, in a worker): fp vector or None per SMILES."""
    bundle, nbits, smis = args
    if bundle not in _XKIT:
        pkg = '_xw%d' % (zlib.crc32(bundle.encode()) % 100000)
        mod = types.ModuleType(pkg); mod.__path__ = [bundle]; sys.modules[pkg] = mod
        spec = importlib.util.spec_from_file_location(pkg + '.features', os.path.join(bundle, 'features.py'))
        f = importlib.util.module_from_spec(spec); sys.modules[spec.name] = f; spec.loader.exec_module(f)
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        _XKIT[bundle] = f
    feat = _XKIT[bundle]
    out = []
    for s in smis:
        try:
            out.append(np.asarray(feat.structure(s, nbits)[-1], np.float32))
        except Exception:
            out.append(None)
    return out


class _XScorer:
    """The notebook's two neural scorers (the public kit's model and our v80 model), as neural_scores.py runs them."""

    def __init__(self, pool):
        import torch
        self.torch, self.pool = torch, pool
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        paths = list(dict.fromkeys(str(x) for x in (globals().get('PUB_BUNDLE'), globals().get('OURS_BUNDLE')) if x))
        assert paths, 'no scorer bundle (PUB_BUNDLE / OURS_BUNDLE)'
        self.models = [self._load(p, i) for i, p in enumerate(paths)]
        caches = {}                    # scorers with the same structure code and size share their structure features
        self.fpc = [caches.setdefault((Path(M['bundle'], 'features.py').read_bytes(), M['cfg']['fp_bits']), {}) for M in self.models]

    def _load(self, bundle, i):
        torch = self.torch
        pkg = '_xk%d' % i
        mod = types.ModuleType(pkg); mod.__path__ = [bundle]; sys.modules[pkg] = mod
        mods = {}
        for name in ('features', 'model'):
            spec = importlib.util.spec_from_file_location(pkg + '.' + name, os.path.join(bundle, name + '.py'))
            m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m); mods[name] = m
        cfg = json.loads(Path(bundle, 'config.json').read_text())
        model = mods['model'].SpectrumCandidateModel(cfg).to(self.dev)
        ck = torch.load(os.path.join(bundle, 'final_model.pt'), map_location=self.dev, weights_only=True)
        model.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck)
        model.eval()
        return dict(feat=mods['features'], model=model, cfg=cfg, bundle=bundle)

    def fps(self, k, smis):
        M, c = self.models[k], self.fpc[k]
        todo = [s for s in dict.fromkeys(smis) if s not in c]
        if todo:
            step = max(50, len(todo) // 16 + 1)
            parts = [(M['bundle'], M['cfg']['fp_bits'], todo[i:i + step]) for i in range(0, len(todo), step)]
            res = [v for r in self.pool.map(_x_kit_chunk, parts) for v in r] if len(todo) > 60 else _x_kit_chunk((M['bundle'], M['cfg']['fp_bits'], todo))
            c.update(zip(todo, res))
        return [c[s] for s in smis]

    def records(self, k, g, rng=None):
        M = self.models[k]
        feat, cfg = M['feat'], M['cfg']
        out = []
        for r in g.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            if rng is not None:
                mz, it = _x_perturb(mz, it, rng)
            try:
                pk, n = feat.peaks(mz, it, r.precursor_mz, cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                m, a = feat.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)
                out.append((pk, n, m, a))
            except (ValueError, TypeError):
                continue
        return out

    def logits(self, k, recs, F, grad=False, model=None):
        """Per spectrum x candidate: cos / temperature + fp_score_weight * fp agreement (neural_scores.py)."""
        torch = self.torch
        M = self.models[k]
        model, cfg = model or M['model'], M['cfg']
        ctx = torch.enable_grad() if grad else torch.inference_mode()
        with ctx:
            Ft = F if torch.is_tensor(F) else torch.tensor(np.stack(F), device=self.dev, dtype=torch.float32)
            Mz = model.encode_molecules(Ft)
            outs = []
            for st in range(0, len(recs), 64):
                b = recs[st:st + 64]
                x = torch.tensor(np.stack([v[0] for v in b]), device=self.dev)
                ln = torch.tensor([v[1] for v in b], device=self.dev, dtype=torch.long)
                me = torch.tensor(np.stack([v[2] for v in b]), device=self.dev)
                ad = torch.tensor([v[3] for v in b], device=self.dev, dtype=torch.long)
                Z, P = model.encode_spectra(x, ln, me, ad)
                outs.append((Z @ Mz.T) / cfg['temperature'] + cfg['fp_score_weight'] * (P @ Ft.T) / cfg['fp_bits'])
            out = torch.cat(outs).float()
        return out if grad else out.cpu().numpy()

    def matrices(self, g, smis, rng=None):
        """Per model: (spectra x candidates) logits, NaN columns where the kit cannot read a structure."""
        res = []
        for k in range(len(self.models)):
            fp = self.fps(k, smis)
            good = np.array([v is not None for v in fp])
            recs = self.records(k, g, rng)
            if not recs or not good.any():
                res.append(None); continue
            C = np.full((len(recs), len(smis)), np.nan, np.float32)
            C[:, good] = self.logits(k, recs, [v for v in fp if v is not None])
            res.append(C)
        return res

    def score(self, g, smis, rng=None, copies=1):
        """One score per candidate: the mean over spectra (and perturbed copies), z-scored within the candidates,
        averaged over the two scorers (the notebook's 0.5 z(public) + 0.5 z(ours))."""
        zs = []
        acc = [None] * len(self.models)
        for c in range(copies):
            for k, C in enumerate(self.matrices(g, smis, rng if c else None)):
                if C is not None:
                    v = np.nanmean(C, 0) if np.isfinite(C).any() else None
                    if v is not None:
                        acc[k] = v if acc[k] is None else acc[k] + v
        for v in acc:
            if v is not None and np.isfinite(v).sum() >= 2:
                zs.append((v - np.nanmean(v)) / (np.nanstd(v) + 1e-9))
        return np.nanmean(np.stack(zs), 0) if zs else np.full(len(smis), np.nan)


def _x_perturb(mz, it, rng, drop=0.2, ppm=3.0, sigma=0.15):
    """Peak dropout (never the three strongest), intensity jitter, m/z jitter."""
    if len(mz) < 4:
        return mz, it
    keep = rng.random(len(mz)) >= drop
    keep[np.argsort(-it)[:3]] = True
    mz = mz[keep] * (1 + rng.normal(0, ppm * 1e-6, keep.sum()))
    it = it[keep] * np.exp(rng.normal(0, sigma, keep.sum()))
    o = np.argsort(mz)
    return mz[o], it[o] / it.max()


# ---------------------------------------------------------------------------------------------- spectral library (train)
_XNB, _XBIN = 200000, 0.01


def _x_vec(mz, it, prec, npk=32):
    """Centroided 0.01 Da bins (neighbours merged), the npk strongest peaks over 1 % of the base peak, sqrt weights,
    unit length; and the same peaks as neutral losses."""
    try:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64); prec = float(prec)
    except (TypeError, ValueError):
        return None
    if mz.ndim != 1 or len(mz) == 0 or len(mz) != len(it) or not np.isfinite(prec):
        return None
    k = (mz < prec - 1.5) & (mz > 10) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return None
    ub, inv = np.unique(np.floor(mz / _XBIN).astype(np.int64), return_inverse=True)
    sm = np.bincount(inv, weights=it)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ub) > 2) + 1])
    cid = np.repeat(np.arange(len(starts)), np.diff(np.concatenate([starts, [len(ub)]])))
    o = np.lexsort((-sm, cid))
    top = o[np.concatenate([[True], np.diff(cid[o]) > 0])]
    db, it = ub[top], np.add.reduceat(sm, starts)
    k = it >= 0.01 * it.max()
    db, it = db[k], it[k]
    o = np.argsort(-it, kind='stable')[:npk]
    db, w = db[o], np.sqrt(it[o])
    w = (w / np.linalg.norm(w)).astype(np.float32)
    nl = np.floor((prec - (db + 0.5) * _XBIN) / _XBIN).astype(np.int64)
    kd, kn = (db > 1) & (db < _XNB - 1), (nl > 1) & (nl < _XNB - 1)
    return db[kd].astype(np.int32), w[kd], nl[kn].astype(np.int32), w[kn]


def _x_lib_group(args):
    path, g, cols = args
    import pyarrow.parquet as pq
    t = pq.ParquetFile(path).read_row_group(g, columns=cols).to_pandas()
    sc = cols[1]
    keys, smis, pols, precs, D, N = [], [], [], [], [], []
    for ik, smi, prec, mz, it, ad, mo in zip(t.inchikey14.astype(str), t[sc], t.precursor_mz, t.ms2_mzs,
                                             t.ms2_normalized_intensities, t.adduct, t.ionization_mode):
        v = _x_vec(mz, it, prec)
        if v is None or not isinstance(smi, str):
            continue
        a = str(ad).strip()
        pol = 1 if a.endswith('+') else 0 if a.endswith('-') else (0 if str(mo).lower().startswith('n') else 1)
        keys.append(ik); smis.append(smi); pols.append(pol); precs.append(float(prec))
        D.append((v[0], v[1])); N.append((v[2], v[3]))
    return keys, smis, pols, precs, D, N


class _XLibrary:
    """Every train spectrum, for search by query spectra: same precursor -> fragments; another precursor (an analog)
    -> fragments + neutral losses. Peaks weighted by their rarity in the library. Per structure: its best spectrum."""

    def __init__(self, pool, min_match=4, min_match_analog=6):
        import pyarrow.parquet as pq
        from scipy import sparse
        self.sparse = sparse
        path = _x_find('train.parquet', 'mass-spectra')
        assert path, 'train.parquet not mounted'
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        sc = 'normalized_smiles' if 'normalized_smiles' in names else 'smiles'
        cols = ['inchikey14', sc, 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode']
        parts = pool.map(_x_lib_group, [(path, g, cols) for g in range(pf.num_row_groups)], chunksize=1)
        keys = np.array([k for r in parts for k in r[0]], object)
        smis = [s for r in parts for s in r[1]]
        pols = np.array([x for r in parts for x in r[2]], np.int8)
        precs = np.array([x for r in parts for x in r[3]], np.float32)
        D = [x for r in parts for x in r[4]]; N = [x for r in parts for x in r[5]]
        del parts
        ukeys, codes = np.unique(keys.astype(str), return_inverse=True)
        self.smi = {}
        for c, s in zip(codes, smis):
            self.smi.setdefault(int(c), s)
        self.min_match, self.min_match_analog = min_match, min_match_analog
        self.blk = {}
        for pol in (0, 1):
            idx = np.flatnonzero(pols == pol)
            idx = idx[np.argsort(codes[idx], kind='stable')]
            if not len(idx):
                continue
            cc = codes[idx]
            st = np.concatenate([[0], np.flatnonzero(np.diff(cc)) + 1])
            b = dict(starts=st, codes=cc[st], prec=precs[idx])
            for nm, src in (('D', D), ('N', N)):
                M = self._csr([src[i] for i in idx], len(idx))
                Mb = M.copy(); Mb.data[:] = 1.0
                b[nm + 'b'] = Mb
                b['idf' + nm] = self._idf(M)
                b[nm] = M
            self.blk[pol] = b
        self.n = len(keys)
        _x_log(f'library: {self.n} train spectra of {len(ukeys)} structures')

    def _csr(self, parts, n):
        b = np.concatenate([p[0] for p in parts]); w = np.concatenate([p[1] for p in parts])
        c = np.repeat(np.arange(n), [len(p[0]) for p in parts])
        return self.sparse.csr_matrix((w, (b, c)), shape=(_XNB, n), dtype=np.float32)

    @staticmethod
    def _idf(M):
        df = np.diff(M.indptr)
        idf = np.log1p(M.shape[1] / (1.0 + df)).astype(np.float32)
        M.data *= np.repeat(idf, df)
        norm = np.sqrt(np.bincount(M.indices, weights=M.data.astype(np.float64) ** 2, minlength=M.shape[1])).astype(np.float32)
        norm[norm == 0] = 1.0
        M.data /= norm[M.indices]
        return idf

    def _q(self, vs, which, idf):
        rows, bins, ws = [], [], []
        for r, v in enumerate(vs):
            b = v[which].astype(np.int64)
            w = v[which + 1] * idf[b]
            n = float(np.linalg.norm(w))
            w = w / n if n > 0 else w
            bins.append(np.concatenate([b - 1, b, b + 1])); ws.append(np.tile(w, 3)); rows.append(np.full(3 * len(b), r))
        return self.sparse.csr_matrix((np.concatenate(ws).astype(np.float32), (np.concatenate(rows), np.concatenate(bins))),
                                      shape=(len(vs), _XNB), dtype=np.float32)

    def search(self, g, n=20):
        """g: one molecule's spectra -> [(smiles, similarity, best library precursor)] of the n best structures."""
        best = {}
        for r in g.head(6).itertuples(index=False):
            v = _x_vec(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if v is None:
                continue
            a = str(r.adduct).strip()
            pol = 1 if a.endswith('+') else 0 if a.endswith('-') else (0 if str(r.ionization_mode).lower().startswith('n') else 1)
            b = self.blk.get(pol)
            if b is None:
                continue
            Qd, Qn = self._q([v], 0, b['idfD']), self._q([v], 2, b['idfN'])
            Dm, Nm = (Qd @ b['D']).toarray()[0], (Qn @ b['N']).toarray()[0]
            Qd.data[:] = 1.0; Qn.data[:] = 1.0
            Cd, Cn = (Qd @ b['Db']).toarray()[0], (Qn @ b['Nb']).toarray()[0]
            same = np.abs(b['prec'] - float(r.precursor_mz)) < 0.02
            sim = np.where(same, Dm, Dm + Nm)
            sim[np.where(same, Cd, Cd + Cn) < np.where(same, self.min_match, self.min_match_analog)] = 0.0
            sim = np.minimum(sim, 1.0)
            s = np.maximum.reduceat(sim, b['starts'])
            pbest = b['prec'][b['starts'] + 0]
            top = np.argpartition(-s, min(n, len(s) - 1))[:n]
            for i in top:
                if s[i] > 0 and s[i] > best.get(int(b['codes'][i]), (0, 0))[0]:
                    best[int(b['codes'][i])] = (float(s[i]), float(pbest[i]))
        out = sorted(best.items(), key=lambda kv: -kv[1][0])[:n]
        return [(self.smi[c], s, p) for c, (s, p) in out]
