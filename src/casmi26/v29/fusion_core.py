"""casmi26.v29: the fusion module of the public notebook "CASMI26 | v4n Fusion + Popularity Prior + Library Gate [LB 0.409]" (Apache-2.0), copied verbatim
except the parts marked "casmi26:", which port two public notebooks built on it and are all off by default:
  ExtLib (V30 "ExtLib Provenance")  a candidate with an experimental reference spectrum in an external library, measured
      with one of the molecule's adducts within EXT_PPM of its precursor m/z, gets EXT_BONUS in the stage-C rank fusion;
      those structures also fill lists shorter than 25 (FILL_25). Differences from V30: every (precursor, adduct) pair of
      the molecule counts, not the last spectrum's alone; and where V30 compares the library's InChIKey14 with the
      candidate's metric key only, here the candidate's standard InChIKey14 (plain_key) and the metric key of the
      reference structure's SMILES are compared too.
  LIB_PROTECT (V30 "strict library protection")  for a library hit (lib_max >= LIB_TAU) the first candidate of the main
      list is first in the final list. V30 moves it to the front before the forward re-rank of the fused list, which can
      move it back; here it is done after that re-rank.
  FIORA (Forensics Lab V10)  a third forward model, FIORA_LAM z(FIORA) next to ICEBERG and GLACIER; it also scores
      negative-mode spectra. Where its weight is 0 (library hits with FIORA_LAM_LIB = 0) the code path is the original one.
  PC_PROMOTE_S ("V18 Sovereign Zenith", the rule its comments call CLAW b417)  in stage B the PubChem-only list is
      written into fixed slots, so the main list always keeps rank 1. When the best structure of the PubChem channel
      *with* the popularity prior (pc[mid]['promo']: S = z(f.z over the pass-2 set) + 0.25 popularity) is a strong
      outlier (S > PC_PROMOTE_S) and well documented (popularity >= PC_PROMOTE_POP), it leads the list instead; every
      other entry keeps its order. Never for a library hit (lib_max >= LIB_TAU: stage B leaves those lists alone).
      PC_PROMOTE_REL is V18's own second trigger (f.z gap to the best pool candidate); on our held-out runs the gap
      never reaches its 250, so it is ported but left off.
  FUSE_ALPHA_LOWLIB, CONSENSUS_LOCK, DIVERSIFY ("Apex v180 Sovereign Titan")  in stage C: the engine-2 weight is
      FUSE_ALPHA_LOWLIB instead of FUSE_ALPHA when lib_max < LOWLIB_TAU; when the main list and engine 2 agree on the
      first structure (metric key), it stays first after the re-ranks (CONSENSUS_LOCK, like LIB_PROTECT for library
      hits); and in ranks 8-25 a formula whose GLACIER scores do not single out one structure (z gap of the best two
      < 0.5) keeps at most 5 structures, the others move behind (DIVERSIFY; molecules with GLACIER scores only).

Final-stage fusion for casmi26-ours: ICE/GLACIER re-ranking -> gated PubChem merge -> engine-2 RRF fusion.

Pure function over the stage caches, so the Kaggle notebook and tools/refuse.py run the exact same code.
With the default CFG this reproduces the reference notebook v4n (seyitkaangunes, LB 0.399) step for step:
  stage A  z(ranker) + ICE_LAM z(ICEBERG) + GL_LAM z(GLACIER) inside same-formula groups (base + PubChem lists)
  stage B  gated PubChem merge: untouched if lib_max >= LIB_TAU, else PubChem-only structures into fixed slots
  stage C  weighted reciprocal-rank fusion with engine-2 lists, then the ICE/GL re-rank again on the fused list

Inputs (all JSON-able, as dumped to stage_cache/):
  base  {mid: [smis, keys, lib_max, scores, formulas]}      v1 engine + ranker, top TOPN
  pc    {mid: {pc, pc_fz, pc_keys, best_pool_fz, target}}  PubChem-only channel
  eng   {mid: {smiles, keys}}                               engine-2 lists
  ice / gl  {mid: {smiles: score | None}}                   re-scoring terms
"""
import copy

import numpy as np
import pandas as pd

DEFAULTS = dict(LIB_TAU=0.9, REL_TH=600.0, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], TOPN=60,
                ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, FUSE_ALPHA=0.6, FUSE_KRR=3.0, FUSE_N=40, FALLBACK='CCO',
                POP_MU=0.0, FUSE_ENG_K=40, FRAG_LAM=0.0, FRAG_MODE='all',
                POST_ICE_LAM=None, POST_GL_LAM=None,   # stage-C re-rank weights; None = ICE_LAM / GL_LAM
                FUSE_SKIP_LIB=None,                    # skip engine-2 fusion when lib_max >= this; None = never
                ICE_LAM_LIB=None, GL_LAM_LIB=None,     # ICE/GL weights for library hits (lib_max >= LIB_TAU); None = same
                FILL_25=False,                         # top up lists shorter than 25 from the other channels
                POP_LIB_OFF=False, FRAG_LIB_OFF=False, # no popularity / frag term for library hits (lib_max >= LIB_TAU)
                # casmi26: the stages of the V30 and Forensics Lab V10 notebooks (see the module text)
                USE_EXTLIB=False, EXT_BONUS=0.05, EXT_PPM=15.0, EXT_FILL=True, LIB_PROTECT=False,
                USE_FIORA=False, FIORA_LAM=0.5, FIORA_LAM_LIB=None, POST_FIORA_LAM=None,
                PC_PROMOTE_S=None, PC_PROMOTE_POP=5.0, PC_PROMOTE_REL=None,   # casmi26: V18's promotion rule; None = off
                FUSE_ALPHA_LOWLIB=None, LOWLIB_TAU=0.7, CONSENSUS_LOCK=False, DIVERSIFY=False)   # casmi26: Titan
EXT_KEYED = 60    # casmi26: reference structures per molecule whose metric key is computed


def popularity_reorder(smis, keys, scs, forms, pids, pool_pop, mu):
    """bobthebot369 v10 prior: f = z(ranker) + mu * pop[pid] for pool candidates; they are re-sorted among the pool
    slots, generated candidates (pid < 0) keep their slots and get a '|gen' formula tag (own same-formula group)."""
    s = np.asarray(scs, np.float64); z = (s - s.mean()) / (s.std() + 1e-9)
    pid = np.asarray(pids); isg = pid < 0
    f = z + mu * np.where(isg, 0.0, pool_pop[np.maximum(pid, 0)])
    pool_i = np.where(~isg)[0]; o = np.empty(len(pid), np.int64)
    o[isg] = np.where(isg)[0]; o[~isg] = pool_i[np.argsort(-f[pool_i], kind='stable')]
    return ([smis[i] for i in o], [keys[i] for i in o], [float(f[i]) for i in o],
            [forms[i] + ('|gen' if isg[i] else '') for i in o], [int(pid[i]) for i in o])


def merge(base, base_keys, pc, pc_keys, slots, n=25):
    """PubChem-only structures (not already in base) go into `slots` (1-based); base fills the rest."""
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def load_extlib(path):
    """casmi26: the index of an ext_meta.parquet (dataset takumuhata/casmi26-extlib): ({adduct: (precursor m/z
    ascending, SMILES, InChIKey14)}, number of reference spectra)."""
    df = pd.read_parquet(path, columns=['adduct', 'precursor_mz', 'normalized_smiles', 'inchikey14'])
    df = df[np.isfinite(pd.to_numeric(df.precursor_mz, errors='coerce'))]
    out = {}
    for add, g in df.groupby('adduct'):
        g = g.sort_values('precursor_mz', kind='stable')
        out[str(add)] = (g.precursor_mz.values.astype(np.float64), g.normalized_smiles.fillna('').values.astype(str),
                         g.inchikey14.fillna('').values.astype(str))
    return out, len(df)


def ext_window(ext_lib, pairs, ppm=15.0):
    """casmi26: (InChIKey14 set, SMILES without repeats) of the reference spectra measured with one of the molecule's
    (precursor m/z, adduct) pairs, within ppm of that precursor."""
    if pairs and not isinstance(pairs[0], (tuple, list)):
        pairs = [pairs]                            # V30's form: one (precursor m/z, adduct) per molecule
    iks, smis = set(), {}
    for pmz, add in pairs or ():
        arr = ext_lib.get(str(add))
        if arr is None or pmz is None or not np.isfinite(pmz) or pmz <= 0:
            continue
        tol = pmz * ppm * 1e-6
        i0 = int(np.searchsorted(arr[0], pmz - tol, 'left')); i1 = int(np.searchsorted(arr[0], pmz + tol, 'right'))
        iks.update(str(k) for k in arr[2][i0:i1] if k)
        for x in arr[1][i0:i1]:
            if x:
                smis.setdefault(str(x), None)
    return iks, list(smis)


def fuse_rrf(v_smis, e_smis, e_keys, score_key, alpha, krr, n, ext_keys=None, ext_bonus=0.0):
    """sum 1/(krr + r) over the v4 list plus alpha/(krr + r) over the engine list, keyed by the metric key.
    casmi26: + ext_bonus for a key in ext_keys (V30: a structure with an experimental reference spectrum)."""
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (krr + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + alpha / (krr + r); smi_of.setdefault(k, s)
    if ext_keys and ext_bonus > 0:                 # casmi26
        for k in sc:
            if k in ext_keys:
                sc[k] += ext_bonus
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]


def diversify(smis, forms, gl, start=7, cap=5, zgap=0.5):
    """casmi26 (Titan's _diversify): in ranks start+1..25 keep at most `cap` structures of a formula whose GLACIER
    scores do not single out one structure (fewer than 2 scores, no spread, or best-two z gap < zgap); the order of
    every other structure is kept. Returns the new order (indices)."""
    n = len(smis)
    if n <= start or not gl:
        return list(range(n))
    byf = {}
    for i, f in enumerate(forms):
        byf.setdefault(f, []).append(i)
    uncertain = set()
    for f, idx in byf.items():
        vals = []
        for i in idx:
            v = gl.get(smis[i])
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv:
                vals.append(fv)
        if len(vals) < 2:
            uncertain.add(f); continue
        a = np.asarray(vals, np.float64); sd = float(a.std(ddof=1))
        if sd < 1e-12:
            uncertain.add(f); continue
        z = np.sort((a - a.mean()) / sd)
        if float(z[-1] - z[-2]) < zgap:
            uncertain.add(f)
    cnt, kept, rest = {}, [], []
    for i in range(n):
        f = forms[i]
        if i >= start and f in uncertain and cnt.get(f, 0) >= cap:
            rest.append(i)
        else:
            kept.append(i); cnt[f] = cnt.get(f, 0) + 1
    return kept + rest


def build_submission(base, pc, eng, ice_scores, gl_scores, cfg, mol_order, sample_ids,
                     ice_fuse=None, gl_fuse=None, score_key=None, formula=None, log=print, pool_pop=None,
                     frag_scores=None, mol_info=None, ext_lib=None, fiora_scores=None, plain_key=None):
    """Returns (submission DataFrame in sample order, stats dict). Inputs are not mutated.
    casmi26: mol_info {str(mid): [(precursor m/z, adduct), ...]}, ext_lib (load_extlib) and plain_key (SMILES ->
    standard InChIKey14) feed the ExtLib stage, fiora_scores {mid: {smiles: score | None}} the FIORA term."""
    c = dict(DEFAULTS); c.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    base = copy.deepcopy(base); pc = copy.deepcopy(pc) if isinstance(pc, dict) else {}
    eng = eng or {}; ice_scores = ice_scores or {}; gl_scores = gl_scores or {}
    ICE_LAM, GL_LAM, TOPN, LIB_TAU = c['ICE_LAM'], c['GL_LAM'], c['TOPN'], c['LIB_TAU']
    stats = dict(ice=dict(molecules=0, changed_top25=0, changed_top1=0), gl=dict(molecules=0),
                 merge=dict(untouched=0, gentle=0, aggressive=0, no_pc=0), fuse=dict(top1_changed=0, ice_reordered=0))
    # casmi26: the ExtLib and FIORA stages ----------------------------------------------------------------------
    fiora_scores = fiora_scores if (c['USE_FIORA'] and isinstance(fiora_scores, dict)) else {}
    ext_on = bool(c['USE_EXTLIB'] and ext_lib and mol_info)
    _ext = {}
    if ext_on:
        stats['ext'] = dict(molecules=0, structures=0, bonus=0, top1_changed=0)
    if c['USE_FIORA']:
        stats['fiora'] = dict(molecules=0, changed_top1=0, pc=0, fused=0)

    def ext_of(mid):
        """(keys, SMILES, library keys) of the reference structures of a molecule; keys = the library's InChIKey14
        and the metric key of the first EXT_KEYED structures."""
        if not ext_on:
            return set(), [], set()
        if mid not in _ext:
            raw, smis = ext_window(ext_lib, mol_info.get(str(mid)), c['EXT_PPM'])
            keys = set(raw)
            for x in smis[:EXT_KEYED]:
                k = score_key(x) if score_key is not None else None
                if k:
                    keys.add(k)
            _ext[mid] = (keys, smis, raw)
            stats['ext']['molecules'] += int(bool(smis)); stats['ext']['structures'] += len(smis)
        return _ext[mid]

    def ext_match(mid, cands):
        """The keys of the candidates [(metric key, SMILES)] that have a reference spectrum."""
        keys, _, raw = ext_of(mid)
        if not keys:
            return set()
        return {k for k, x in cands if k in keys or (plain_key is not None and plain_key(x) in raw)}

    def lam_fio(lib_max):
        lib = lib_max >= LIB_TAU
        return c['FIORA_LAM_LIB'] if (lib and c['FIORA_LAM_LIB'] is not None) else c['FIORA_LAM']

    def fio_of(m, lam):
        """FIORA scores of a molecule; {} where the term has no weight, so that the original code runs there."""
        f = fiora_scores.get(str(m), {}) if lam and lam > 0 else {}
        return f if isinstance(f, dict) and any(v is not None for v in f.values()) else {}

    def fio_rerank(order0, smis, keys, scs, forms, ice, gl, fio, lams, top_n, tag=''):
        """z(ranker) + the covered ones of ICE / GLACIER / FIORA (one joint re-rank, as in Forensics Lab V10)."""
        if gl_fuse is None:
            return order0
        tl = [(d, l) for d, l in zip((ice, gl, fio), lams) if covered(d)]
        try:
            o = gl_fuse.rerank_multi(smis, keys, scs, forms, [d for d, _ in tl], [l for _, l in tl], top_n=top_n)
        except Exception as e:
            log('fiora rerank failed', tag, repr(e)); return order0
        return o
    # -----------------------------------------------------------------------------------------------------------

    def gl_of(m):
        g = gl_scores.get(str(m), {}) if isinstance(gl_scores, dict) else {}
        return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}

    def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=''):
        if not gl or gl_fuse is None:
            return order0
        try:
            o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], top_n=top_n)
        except Exception as e:
            log('gl rerank failed', tag, repr(e)); return order0
        g = stats['gl']
        for k, v in (('molecules', 1), ('changed_vs_ice_top25', int(o[:25] != order0[:25])),
                     ('changed_vs_ice_top1', int(o[:1] != order0[:1]))):
            g[tag + k] = g.get(tag + k, 0) + v
        return o

    def covered(d):
        return bool(d) and any(v is not None for v in d.values())

    def frag_rerank(m, smis, keys, scs, forms, ice, gl, top_n, fio=None):   # casmi26: + fio
        """MetFrag-parsimony term (frag_rescore.py). 'all': one joint z-sum with ICE/GL; 'gap': only molecules ICE
        does not cover (e.g. negative-mode or [M+NH4]+ only). None -> leave the current order."""
        fr = (frag_scores or {}).get(str(m), {})
        if c['FRAG_LAM'] <= 0 or not covered(fr) or gl_fuse is None:
            return None
        if c['FRAG_LIB_OFF'] and lib_of_m.get(m, lib_of_m.get(str(m), 0.0)) >= LIB_TAU:
            return None
        if c['FRAG_MODE'] == 'gap':
            if covered(ice) or covered(fio):       # casmi26: FIORA covers the molecule too
                return None
            terms, lams = [fr], [c['FRAG_LAM']]
        else:
            terms = [d for d in (ice, gl, fio) if covered(d)] + [fr]
            lams = [l for d, l in ((ice, ICE_LAM), (gl, GL_LAM), (fio, FIO_LAM)) if covered(d)] + [c['FRAG_LAM']]
        stats.setdefault('frag', {'molecules': 0})['molecules'] += 1
        return gl_fuse.rerank_multi(smis, keys, scs, forms, terms, lams, top_n=top_n)

    def lam_pair(lib_max):
        lib = lib_max >= LIB_TAU
        il = c['ICE_LAM_LIB'] if (lib and c['ICE_LAM_LIB'] is not None) else c['ICE_LAM']
        gll = c['GL_LAM_LIB'] if (lib and c['GL_LAM_LIB'] is not None) else c['GL_LAM']
        return il, gll

    extra = {}                                   # FILL_25: re-ranked base candidates beyond position 25
    lib_of_m = {m: v[2] for m, v in base.items()}

    # ---- stage A: ICE (+GL) re-rank of the base lists and of the PubChem lists of gated molecules
    for m in list(base):
        v = base[m]
        smis, keys, lib_max, scs, forms = list(v[0][:TOPN]), list(v[1][:TOPN]), v[2], list(v[3][:TOPN]), list(v[4][:TOPN])
        pids = list(v[5][:TOPN]) if len(v) > 5 else None
        ICE_LAM, GL_LAM = lam_pair(lib_max)       # closures (gl_rerank, frag_rerank) read these per molecule
        FIO_LAM = lam_fio(lib_max); fio = fio_of(m, FIO_LAM)   # casmi26
        pop_on = c['POP_MU'] > 0 and not (c['POP_LIB_OFF'] and lib_max >= LIB_TAU)
        if pop_on and pool_pop is not None and pids is not None and len(scs) > 1:
            try:
                smis, keys, scs, forms, pids = popularity_reorder(smis, keys, scs, forms, pids, pool_pop, c['POP_MU'])
                stats.setdefault('pop', {'molecules': 0})['molecules'] += 1
            except Exception as e:
                log('popularity prior failed', m, repr(e))
        ice = ice_scores.get(str(m), {}) if ice_scores else {}
        gl = gl_of(m)
        smis0, keys0, scs0, forms0 = smis, keys, scs, forms
        if fio and ice_fuse is not None:          # casmi26: the three forward models together
            try:
                order = fio_rerank(list(range(len(smis))), smis, keys, scs, forms, ice, gl, fio,
                                   (ICE_LAM, GL_LAM, FIO_LAM), TOPN)
                s2 = [smis[i] for i in order]; k2 = [keys[i] for i in order]
                stats['fiora']['molecules'] += 1; stats['fiora']['changed_top1'] += int(bool(s2) and s2[0] != smis[0])
                smis, keys = s2, k2
            except Exception as e:
                log('rerank failed', m, repr(e))
        elif ice_fuse is not None and ice and any(v is not None for v in ice.values()):
            try:
                order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
                order = gl_rerank(order, smis, keys, scs, forms, ice, gl, TOPN)
                s2 = [smis[i] for i in order]; k2 = [keys[i] for i in order]
                st = stats['ice']; st['molecules'] += 1
                st['changed_top25'] += int(s2[:25] != smis[:25]); st['changed_top1'] += int(bool(s2) and s2[0] != smis[0])
                smis, keys = s2, k2
            except Exception as e:
                log('rerank failed', m, repr(e))
        try:
            o = frag_rerank(m, smis0, keys0, scs0, forms0, ice, gl, TOPN, fio)
            if o is not None:
                smis, keys = [smis0[i] for i in o], [keys0[i] for i in o]
        except Exception as e:
            log('frag rerank failed', m, repr(e))
        base[m] = (smis[:25], keys[:25], lib_max)
        extra[m] = smis[25:]
        p = pc.get(m) if c['ICE_PC'] else None
        if ice_fuse is not None and p and p.get('pc') and lib_max < LIB_TAU and (ice or fio):
            try:
                if not p.get('pc_form'):
                    p['pc_form'] = [formula(x) for x in p['pc']]
                if fio:                           # casmi26
                    o = fio_rerank(list(range(len(p['pc']))), p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl,
                                   fio, (ICE_LAM, GL_LAM, FIO_LAM), 25, 'pc_')
                    stats['fiora']['pc'] += 1
                else:
                    o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
                    o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')
                fz0 = p['pc_fz'][0]          # the gate keeps the ORIGINAL top f.z, so gate decisions do not move
                p['pc'] = [p['pc'][i] for i in o]; p['pc_keys'] = [p['pc_keys'][i] for i in o]
                p['pc_fz'] = [fz0] + [p['pc_fz'][i] for i in o][1:]
                stats['ice']['pc_changed'] = stats['ice'].get('pc_changed', 0) + int(o[:1] != [0])
            except Exception as e:
                log('pc rerank failed', m, repr(e))

    # ---- stage B: gated PubChem merge
    rows = {}
    for mid in mol_order:
        smis, keys, lib_max = base.get(mid, ([], [], 0.0))
        p = pc.get(mid)
        ms = stats['merge']
        if p is None or not p.get('pc'):
            ms['no_pc'] += 1; final = smis
        elif lib_max >= LIB_TAU:
            ms['untouched'] += 1; final = smis
        else:
            bp = p.get('best_pool_fz')
            rel = p['pc_fz'][0] - bp if bp is not None and np.isfinite(bp) else 1e9
            aggressive = rel > c['REL_TH']
            ms['aggressive' if aggressive else 'gentle'] += 1
            final = merge(smis, keys, p['pc'], p['pc_keys'], c['SLOTS_AGG'] if aggressive else c['SLOTS_GENTLE'])
            pr = p.get('promo') or {}                 # casmi26: V18's promotion rule
            if pr.get('smiles') and (c['PC_PROMOTE_S'] is not None or c['PC_PROMOTE_REL'] is not None):
                by_pop = (c['PC_PROMOTE_S'] is not None and pr.get('S') is not None and float(pr['S']) > c['PC_PROMOTE_S']
                          and float(pr.get('pop') or 0.0) >= c['PC_PROMOTE_POP'])
                by_rel = c['PC_PROMOTE_REL'] is not None and rel > c['PC_PROMOTE_REL']
                if by_pop or by_rel:
                    k0 = pr.get('key') or score_key(pr['smiles']) or pr['smiles']
                    if not final or (score_key(final[0]) or final[0]) != k0:
                        final = [pr['smiles']] + [x for x in final if (score_key(x) or x) != k0]
                        ms['promoted'] = ms.get('promoted', 0) + 1
                    else:
                        ms['promoted_already_first'] = ms.get('promoted_already_first', 0) + 1
        if not final:
            final = [c['FALLBACK']]
        rows[mid] = ';'.join(final[:25])
    v4 = [(mid, rows.get(mid, c['FALLBACK'])) for mid in sample_ids]
    lib_of = {m: v[2] for m, v in base.items()}

    def fill(mid, lst):
        """FILL_25: append engine-2, PubChem and deeper base candidates (metric-key dedup) until 25."""
        if not c['FILL_25'] or len(lst) >= 25:
            return lst
        seen = {score_key(x) or x for x in lst}; out = list(lst)
        pool = list((eng.get(str(mid)) or {}).get('smiles', [])) + list((pc.get(mid) or {}).get('pc', [])) + \
            (list(ext_of(mid)[1]) if c['EXT_FILL'] else []) + list(extra.get(mid, []))   # casmi26: + ExtLib (V30)
        for x in pool:
            k = score_key(x) or x
            if k not in seen:
                seen.add(k); out.append(x)
                if len(out) >= 25:
                    break
        stats.setdefault('fill', {'molecules': 0, 'added': 0})
        stats['fill']['molecules'] += int(len(out) > len(lst)); stats['fill']['added'] += len(out) - len(lst)
        return out

    # ---- stage C: engine-2 fusion (+ ICE/GL on the fused list)
    if not eng:
        if c['FILL_25']:
            v4 = [(mid, ';'.join(fill(mid, [x for x in s.split(';') if x and x != c['FALLBACK']])) or c['FALLBACK'])
                  for mid, s in v4]
        return pd.DataFrame(v4, columns=['molecule_id', 'smiles']), stats
    out = []
    for mid, s in v4:
        vs = [x for x in s.split(';') if x and x != c['FALLBACK']]
        ICE_LAM, GL_LAM = lam_pair(lib_of.get(mid, 0.0))
        P_ICE = ICE_LAM if c['POST_ICE_LAM'] is None else c['POST_ICE_LAM']
        P_GL = GL_LAM if c['POST_GL_LAM'] is None else c['POST_GL_LAM']
        FIO_LAM = lam_fio(lib_of.get(mid, 0.0))   # casmi26
        P_FIO = FIO_LAM if c['POST_FIORA_LAM'] is None else c['POST_FIORA_LAM']
        e = eng.get(str(mid))
        if c['FUSE_SKIP_LIB'] is not None and lib_of.get(mid, 0.0) >= c['FUSE_SKIP_LIB']:
            e = None
            stats['fuse']['skipped_lib'] = stats['fuse'].get('skipped_lib', 0) + 1
        if e and e.get('smiles'):
            K = int(c['FUSE_ENG_K'])
            alpha = c['FUSE_ALPHA']               # casmi26 (Titan): more weight to engine 2 without a near library match
            if c['FUSE_ALPHA_LOWLIB'] is not None and lib_of.get(mid, 0.0) < c['LOWLIB_TAU']:
                alpha = c['FUSE_ALPHA_LOWLIB']; stats['fuse']['alpha_lowlib'] = stats['fuse'].get('alpha_lowlib', 0) + 1
            agree = bool(vs) and bool(e['keys']) and (score_key(vs[0]) or vs[0]) == e['keys'][0]   # casmi26 (Titan)
            fsm, fk, fsc = fuse_rrf(vs, e['smiles'][:K], e['keys'][:K], score_key, alpha, c['FUSE_KRR'], c['FUSE_N'])
            if ext_on and c['EXT_BONUS'] > 0:     # casmi26: the provenance bonus
                ek = ext_match(mid, [(score_key(x) or x, x) for x in vs] +
                               [(k, x) for x, k in zip(e['smiles'][:K], e['keys'][:K]) if k])
                if ek:
                    plain = fsm[:1]
                    fsm, fk, fsc = fuse_rrf(vs, e['smiles'][:K], e['keys'][:K], score_key, alpha, c['FUSE_KRR'],
                                            c['FUSE_N'], ext_keys=ek, ext_bonus=float(c['EXT_BONUS']))
                    stats['ext']['bonus'] += sum(k in ek for k in fk); stats['ext']['top1_changed'] += int(fsm[:1] != plain)
            ice = ice_scores.get(str(mid), {}) if isinstance(ice_scores, dict) else {}
            fio = fio_of(mid, P_FIO)              # casmi26
            fsm0, fk0, fsc0 = fsm, fk, fsc
            if fio and ice_fuse is not None:      # casmi26: the three forward models on the fused list
                try:
                    forms = [formula(x) for x in fsm]
                    o = fio_rerank(list(range(len(fsm))), fsm, fk, fsc, forms, ice, gl_of(mid), fio, (P_ICE, P_GL, P_FIO),
                                   len(fsm), 'fused_')
                    stats['fuse']['ice_reordered'] += int(o[:25] != list(range(min(25, len(o)))))
                    stats['fiora']['fused'] += 1
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    log('fused ICE rerank failed', mid, repr(ex))
            elif ice and ice_fuse is not None:
                try:
                    forms = [formula(x) for x in fsm]
                    o = ice_fuse.rerank(fsm, fk, fsc, forms, ice, lam=P_ICE, top_n=len(fsm))
                    g = gl_of(mid)
                    if g and gl_fuse is not None:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, forms, [ice, g], [P_ICE, P_GL], top_n=len(fsm))
                    stats['fuse']['ice_reordered'] += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    log('fused ICE rerank failed', mid, repr(ex))
            if c['FRAG_LAM'] > 0:
                try:
                    o = frag_rerank(mid, fsm0, fk0, fsc0, [formula(x) for x in fsm0], ice, gl_of(mid), len(fsm0), fio)
                    if o is not None:
                        fsm = [fsm0[i] for i in o]
                except Exception as ex:
                    log('fused frag rerank failed', mid, repr(ex))
            if c['DIVERSIFY'] and gl_of(mid) and len(fsm) > 7:   # casmi26 (Titan): formula diversity in ranks 8-25
                try:
                    o = diversify(fsm, [formula(x) for x in fsm], gl_of(mid))
                    if o != list(range(len(fsm))):
                        fsm = [fsm[i] for i in o]; stats['fuse']['diversified'] = stats['fuse'].get('diversified', 0) + 1
                except Exception as ex:
                    log('diversify failed', mid, repr(ex))
            if c['CONSENSUS_LOCK'] and agree and fsm and not (c['LIB_PROTECT'] and lib_of.get(mid, 0.0) >= LIB_TAU):
                k0 = score_key(vs[0]) or vs[0]    # casmi26 (Titan): main list and engine 2 agree -> it stays first
                if (score_key(fsm[0]) or fsm[0]) != k0:
                    fsm = [vs[0]] + [x for x in fsm if (score_key(x) or x) != k0]
                    stats['fuse']['consensus_locked'] = stats['fuse'].get('consensus_locked', 0) + 1
            if c['LIB_PROTECT'] and lib_of.get(mid, 0.0) >= LIB_TAU and vs and fsm:   # casmi26 (V30, made strict)
                k0 = score_key(vs[0]) or vs[0]
                if (score_key(fsm[0]) or fsm[0]) != k0:
                    fsm = [vs[0]] + [x for x in fsm if (score_key(x) or x) != k0]
                    stats['fuse']['protected'] = stats['fuse'].get('protected', 0) + 1
            stats['fuse']['top1_changed'] += int(bool(vs) and fsm[:1] != vs[:1])
            vs = fsm[:25]
        vs = fill(mid, vs[:25])
        out.append((mid, ';'.join(vs[:25]) if vs else c['FALLBACK']))
    return pd.DataFrame(out, columns=['molecule_id', 'smiles']), stats


def validate(sub, sample_ids, max_rank=25):
    assert len(sub) == len(sample_ids) and sub.molecule_id.is_unique and sub.smiles.notna().all()
    assert set(sub.molecule_id) == set(sample_ids)
    assert sub.smiles.map(lambda s: len([x for x in s.split(';') if x])).min() >= 1
    assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= max_rank
