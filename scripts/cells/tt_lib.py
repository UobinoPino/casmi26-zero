# casmi26 test-time network helpers (shared by scripts/cells/tt_net.py and scripts/cells/tt_guide.py; scripts/ship_tt.sh
# writes TT = {...} above). The network itself is the public N-1c one, unchanged: test molecules whose spectra match
# (modified cosine >= TAU, at least 6 matched peaks, same adduct, [M+H]+ / [M-H]- only) are linked.
import glob, json, os, shutil, time

import numpy as np
import pandas as pd


def _tt_load(work, inp):
    sp = os.path.join(work, 'submission.csv')
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0])
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    return sp, te, sub, L


def _tt_network(te, L, TAU):
    """K (molecules with usable spectra) and E (molecule -> [(neighbour, cosine)]): the public N-1c code."""
    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-') or m not in L:
            continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9)
                             for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5
        mz, it = mz[k], it[k]
        if not len(mz):
            continue
        kb = np.round(mz, 2)
        u, inv = np.unique(kb, return_inverse=True)
        w = np.zeros(len(u))
        np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]
        u, w = u[o], np.sqrt(w[o])
        oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)

    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b
        sh = pa - pb
        cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo = np.searchsorted(mb, ma[i] - off - 0.0101)
                hi = np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
                for j in range(lo, hi):
                    cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j)
            s += v; n += 1
        return s, n

    K = sorted(SP)
    E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= TAU and (best is None or s > best):
                    best = s
            if best is not None:
                E.setdefault(K[x], []).append((K[y], best))
                E.setdefault(K[y], []).append((K[x], best))
    return K, E


def _tt_fp_factory():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s)
            fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]
    return fp


def _tt_libmax(work):
    """molecule -> the pipeline's best library similarity (0.9 and above: an identified molecule, an anchor)."""
    p = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if not os.path.exists(p):
        return {}
    ev = pd.read_parquet(p, columns=['molecule_id', 'library_max'])
    return {str(m): float(v) for m, v in ev.groupby('molecule_id', sort=False).library_max.max().items() if v == v}


def _tt_rerank(L, Lnb, E, LAM, fp, anchors=frozenset(), boost=1.0, LAM_A=None):
    """N-1c's reordering of every list of L. Lnb: the lists the neighbours' candidates are read from (L itself in
    N-1c). anchors: identified molecules; as neighbours they count with their first candidate only, times boost, and a
    list with an anchor neighbour uses LAM_A; an anchor's own list is not touched. With no anchors: N-1c exactly."""
    from rdkit import DataStructs
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    out, nch, nt1 = {}, 0, 0
    for m, lst0 in L.items():
        lst = lst0[:25]
        nb_ = E.get(m, [])
        if nb_ and len(lst) > 1 and m not in anchors:
            base = -np.log(np.arange(1, len(lst) + 1))
            N = np.zeros(len(lst))
            has_anchor = False
            for b, w in nb_:
                isa = b in anchors
                lb = Lnb.get(b, [])[:1 if isa else 5]
                p = 1 / np.arange(1, len(lb) + 1)
                p = p / p.sum() if len(lb) else p
                if isa:
                    p = p * boost
                    has_anchor = has_anchor or len(lb) > 0
                jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                for i, c in enumerate(lst):
                    fi = fp(c)
                    if fi is None:
                        continue
                    N[i] += w ** 4 * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
            lam = LAM_A if (has_anchor and LAM_A is not None) else LAM
            o = np.argsort(-(z(base) + lam * z(N)), kind='stable')
            nl = [lst[i] for i in o]
            if nl != lst:
                nch += 1
                nt1 += nl[0] != lst[0]
            out[m] = nl
        else:
            out[m] = lst0
    return out, nch, nt1
