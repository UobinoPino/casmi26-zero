

# ======================================================================================================================
# casmi26 test-time variants (scripts/cells/tta_variants.py), dispatched on TTA['mode']:
#   recall (new structures at ranks 3-5):  libana  pcdeep  transform  formula  tt2
#   reorder (no new structure):            spfuse  cohort  dropout  selftrain
# ======================================================================================================================


def _x_recall_common(cfg, tag, pick):
    """Shared loop of the recall variants: pick(m, lst, g, target) -> new SMILES (best first) or []."""
    sp, sub, L, te = _x_state()
    ids = _x_identified(L)
    target = _x_targets(L, te)
    by = {m: g for m, g in te.groupby('molecule_id')}
    mols = [m for m in sub.molecule_id.astype(str) if m not in ids and len(L[m]) >= 2 and m in by and m in target]
    lim = _x_limit()
    if lim:
        mols = sorted(mols, key=lambda m: -len(L[m]))[:lim]
    dl = _x_deadline(cfg['minutes'])
    new, st = {}, dict(eligible=len(mols), identified=len(ids), inserted=0, lists_with_new=0, out_of_time=0)
    for i, m in enumerate(mols):
        if time.time() > dl:
            st['out_of_time'] = len(mols) - i
            break
        have = {_x_key(s) for s in L[m]}
        got, seen = [], set()
        for s in pick(m, L[m], by[m], target[m]):
            k = _x_key(s)
            if k is None or k in have or k in seen:
                continue
            seen.add(k); got.append(s)
            if len(got) >= cfg['k']:
                break
        if got:
            new[m] = _x_insert(L[m], got, cfg['at'])
            st['inserted'] += len(got); st['lists_with_new'] += 1
        if (i + 1) % 50 == 0:
            _x_log(f'{tag}: {i + 1}/{len(mols)} molecules, {time.time() - _XT0:.0f} s')
    st.update(_x_save(sp, sub, L, new, tag))
    return st


def _x_window_parse(tier, pool, m, cap, popular=0):
    idx = tier.window(m, cap=cap, popular=popular, seed=int(m * 1000) % 100000)
    smis = [tier.smiles(i) for i in idx]
    parsed = _x_map(pool, _x_parse_chunk, smis)
    keep = [j for j, (fp, f) in enumerate(parsed) if fp is not None]
    return idx[keep], [smis[j] for j in keep], [parsed[j] for j in keep]


# ---------------------------------------------------------------------------------------------- 1 libana
def _x_libana():
    """Analogs from the 2.5 M train spectra: the molecule's best library hits (precursor may differ), then the PubChem
    structures of its mass window that most resemble those hits: max over hits of similarity^3 x Tanimoto."""
    cfg = _x_cfg(k=3, at=3, minutes=75, hits=20, min_sim=0.5, tmin=0.5, cap=20000)
    pool = _x_pool(); tier = _XTier(); lib = _XLibrary(pool)
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import Chem

    def pick(m, lst, g, target):
        hits = [(s, v) for s, v, _ in lib.search(g, cfg['hits']) if v >= cfg['min_sim']]
        if not hits:
            return []
        hb = [r[0] for r in _x_parse_chunk([s for s, _ in hits])]
        ok = [j for j, b in enumerate(hb) if b is not None]
        if not ok:
            return []
        H = np.stack([hb[j] for j in ok]); sims = np.array([hits[j][1] for j in ok], np.float32)
        _, smis, parsed = _x_window_parse(tier, pool, target, cfg['cap'])
        if not smis:
            return []
        T = _x_tani(np.stack([p[0] for p in parsed]), H)
        sc = (T * sims[None, :] ** 3).max(1)
        o = np.argsort(-sc)[:40]
        return [smis[i] for i in o if T[i].max() >= cfg['tmin']]
    pool_ = pool
    try:
        return _x_recall_common(cfg, 'libana', pick)
    finally:
        pool_.terminate()


# ---------------------------------------------------------------------------------------------- 2 pcdeep
def _x_pcdeep():
    """A deeper PubChem channel: the most documented structures of the mass window (plus a random share), scored by
    the notebook's two neural scorers, plus a popularity term: z(scorers) + POP_W x z(ln substance records)."""
    cfg = _x_cfg(k=3, at=3, minutes=90, popular=500, cap=700, pop_w=0.25)
    pool = _x_pool(); tier = _XTier(); sc = _XScorer(pool)

    def pick(m, lst, g, target):
        idx = tier.window(target, cap=cfg['cap'], popular=cfg['popular'], seed=int(target * 1000) % 100000)
        if not len(idx):
            return []
        smis = [tier.smiles(i) for i in idx]
        s = sc.score(g, smis)
        p = tier.popularity(idx)
        p = (p - p.mean()) / (p.std() + 1e-9)
        tot = np.where(np.isfinite(s), s + cfg['pop_w'] * p, -np.inf)
        o = np.argsort(-tot)[:30]
        return [smis[i] for i in o if np.isfinite(tot[i])]
    try:
        return _x_recall_common(cfg, 'pcdeep', pick)
    finally:
        pool.terminate()


# ---------------------------------------------------------------------------------------------- 3 transform
_XRX = [  # name, mass change, reaction SMARTS (unmapped reactant atoms are removed)
    ('+CH2 O-methyl', 14.01565, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C'),
    ('+CH2 N-methyl', 14.01565, '[NX3;H1,H2;!$(NC=O);!$(Na):1]>>[N:1]C'),
    ('-CH2 O-demethyl', -14.01565, '[#6:1][OX2:2][CH3]>>[#6:1][O:2]'),
    ('+O aromatic', 15.99491, '[cH:1]>>[c:1]O'),
    ('+O aliphatic', 15.99491, '[CX4;H1,H2;!$(C[O,N]):1]>>[C:1]O'),
    ('-O', -15.99491, '[#6:1][OX2H1]>>[#6:1]'),
    ('+H2', 2.01565, '[C:1]=[C:2]>>[C:1][C:2]'),
    ('-H2', -2.01565, '[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]'),
    ('+H2O', 18.01056, '[C:1]=[C:2]>>[C:1][C:2]O'),
    ('-H2O', -18.01056, '[CX4;!H0:1]-[CX4:2]-[OX2H1]>>[C:1]=[C:2]'),
    ('+hexose', 162.05282, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1O'),
    ('-hexose', -162.05282, '[#6:1][OX2:2][CX4R1]1[OX2R1][CX4R1]([CH2][OX2H1])[CX4R1]([OX2H1])[CX4R1]([OX2H1])[CX4R1]1[OX2H1]>>[#6:1][O:2]'),
    ('+pentose', 132.04226, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C1OCC(O)C(O)C1O'),
    ('+deoxyhexose', 146.05791, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C1OC(C)C(O)C(O)C1O'),
    ('-deoxyhexose', -146.05791, '[#6:1][OX2:2][CX4R1]1[OX2R1][CX4R1]([CH3])[CX4R1]([OX2H1])[CX4R1]([OX2H1])[CX4R1]1[OX2H1]>>[#6:1][O:2]'),
    ('+glucuronide', 176.03209, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O'),
    ('+acetyl', 42.01057, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(C)=O'),
    ('-acetyl', -42.01057, '[#6:1][OX2:2]C(=O)[CH3]>>[#6:1][O:2]'),
    ('+malonyl', 86.00039, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)CC(=O)O'),
    ('+sulfate', 79.95682, '[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]S(=O)(=O)O'),
    ('+prenyl', 68.06260, '[cH:1]>>[c:1]CC=C(C)C'),
]


def _x_apply(smiles, rx, cap):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    out = set()
    try:
        for prods in rx.RunReactants((m,), maxProducts=cap):
            p = prods[0]
            try:
                Chem.SanitizeMol(p)
                s = Chem.MolToSmiles(p)
                if Chem.MolFromSmiles(s) is not None:
                    out.add(s)
            except Exception:
                continue
    except Exception:
        return []
    return list(out)


def _x_transform():
    """Structures that are in no database: an identified analog (a test neighbour identified by the library, or the
    molecule's own best library hits) changed by one or two common steps (methyl, hydroxyl, sugar, acyl, sulfate,
    prenyl, water, H2), kept when the product has the molecule's mass, ordered by the notebook's neural scorers."""
    cfg = _x_cfg(k=3, at=3, minutes=75, hits=10, min_sim=0.6, cap=200)
    from rdkit.Chem import AllChem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit import Chem
    rxs = [(n, d, AllChem.ReactionFromSmarts(s)) for n, d, s in _XRX]
    pool = _x_pool(); lib = _XLibrary(pool); sc = _XScorer(pool)
    sp, sub, L, te = _x_state()
    ids = _x_identified(L)
    K, E = _tt_network(te, L, 0.6)
    used = {}

    def parents(m, g):
        out = [(L[b][0], w) for b, w in E.get(m, []) if b in ids and L.get(b)]
        out += [(s, v) for s, v, _ in lib.search(g, cfg['hits']) if v >= cfg['min_sim']]
        return out

    def pick(m, lst, g, target):
        tol = target * 10e-6 + 0.003
        prods = {}
        for ps, w in parents(m, g):
            pm = Chem.MolFromSmiles(ps)
            if pm is None:
                continue
            d = target - ExactMolWt(pm)
            if abs(d) < 0.5:
                continue
            steps = [[r] for r in rxs if abs(d - r[1]) <= tol]
            steps += [[r1, r2] for i, r1 in enumerate(rxs) for r2 in rxs[i:] if abs(d - r1[1] - r2[1]) <= tol]
            for path in steps:
                cur = [ps]
                for n, _, rx in path:
                    nxt = []
                    for s in cur[:cfg['cap']]:
                        nxt += _x_apply(s, rx, cfg['cap'])
                    cur = list(dict.fromkeys(nxt))
                for s in cur:
                    mm = Chem.MolFromSmiles(s)
                    if mm is not None and abs(ExactMolWt(mm) - target) <= tol:
                        prods.setdefault(s, (w, '+'.join(p[0] for p in path)))
        if not prods:
            return []
        smis = list(prods)[:400]
        s = sc.score(g, smis)
        s = np.where(np.isfinite(s), s, -9.0) + 0.1 * np.array([prods[x][0] for x in smis])
        o = np.argsort(-s)
        for i in o[:3]:
            used[prods[smis[i]][1]] = used.get(prods[smis[i]][1], 0) + 1
        return [smis[i] for i in o[:20]]
    try:
        st = _x_recall_common(cfg, 'transform', pick)
        st['steps_used'] = dict(sorted(used.items(), key=lambda kv: -kv[1])[:8])
        return st
    finally:
        pool.terminate()


# ---------------------------------------------------------------------------------------------- 4 formula
_XEL = ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
_XEM = np.array([12.0, 1.00782503207, 14.0030740048, 15.99491461956, 31.97207100, 30.97376163, 18.99840322, 34.96885268,
                 78.9183371, 126.904473])


def _x_formula_vec(f):
    if not f or '+' in f or '-' in f:
        return None
    v = np.zeros(len(_XEL), np.int32)
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if el not in _XEL:
            return None
        v[_XEL.index(el)] += int(n) if n else 1
    return v


def _x_formula():
    """Formula first: every formula of the PubChem mass window is scored by how much of the spectra its sub-formulas
    explain (each peak decomposed into C H N O S P F Cl Br I within 5 mDa / 10 ppm); the best formulas' structures,
    most documented first (natural-product likeness as tie-break), not in the list yet, go to ranks 3-5."""
    cfg = _x_cfg(k=3, at=3, minutes=75, cap=20000, npk=40, margin=0.02, max_formulas=400)
    pool = _x_pool(); tier = _XTier()
    npm = None
    try:
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
        import npscorer
        npm = (npscorer, npscorer.readNPModel())
    except Exception:
        npm = None
    from rdkit import Chem
    st_extra = dict(rank1_formula_best=0, scored=0)

    def decomps(mf, grid, hm, tol):
        h = np.round((mf - hm) / _XEM[1])
        ok = (h >= 0) & (np.abs(hm + h * _XEM[1] - mf) <= tol)
        if not ok.any():
            return None
        D = grid[ok].copy()
        D[:, 1] = h[ok].astype(np.int32)
        return D[:1500]

    def pick(m, lst, g, target):
        idx, smis, parsed = _x_window_parse(tier, pool, target, cfg['cap'])
        if not smis:
            return []
        fv = [_x_formula_vec(p[1]) for p in parsed]
        uf = {}
        for j, v in enumerate(fv):
            if v is not None:
                uf.setdefault(tuple(v), []).append(j)
        if not uf:
            return []
        if len(uf) > cfg['max_formulas']:                 # the formulas with the most structures
            uf = dict(sorted(uf.items(), key=lambda kv: -len(kv[1]))[:cfg['max_formulas']])
        U = np.array(list(uf), np.int32)
        mx = U.max(0)
        rng_ = [np.arange(mx[e] + 1) if e != 1 else np.array([0]) for e in range(len(_XEL))]
        size = np.prod([len(r) for r in rng_])
        if size > 3e6:
            return []
        grid = np.stack(np.meshgrid(*rng_, indexing='ij'), -1).reshape(-1, len(_XEL)).astype(np.int32)
        hm = grid @ _XEM
        pk = {}                                           # the molecule's peaks, merged over its spectra (0.01 Da bins)
        for r in g.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            k = (mz < float(r.precursor_mz) - 1.5) & (it > 0)
            mz, it = mz[k], it[k]
            if not len(mz):
                continue
            pos = not str(r.adduct).strip().endswith('-') and not str(r.ionization_mode).lower().startswith('n')
            for mzv, w in zip(mz, np.sqrt(it / it.max())):
                key = (int(round(mzv * 100)), pos)
                if w > pk.get(key, (0, 0))[0]:
                    pk[key] = (w, mzv)
        top = sorted(pk.items(), key=lambda kv: -kv[1][0])[:cfg['npk']]
        num, den = np.zeros(len(U)), 0.0
        for (b_, pos), (w, mzv) in top:
            mf = mzv - 1.007276 if pos else mzv + 1.007276
            D = decomps(mf, grid, hm, max(0.005, 10e-6 * mzv))
            den += w
            if D is not None:
                num += w * (D[None, :, :] <= U[:, None, :]).all(2).any(1)
        if den <= 0:
            return []
        score = num / den
        best = score.max()
        good = [tuple(U[i]) for i in np.flatnonzero(score >= best - cfg['margin'])]
        st_extra['scored'] += 1
        r1 = Chem.MolFromSmiles(lst[0])
        if r1 is not None:
            from rdkit.Chem import rdMolDescriptors
            v1 = _x_formula_vec(rdMolDescriptors.CalcMolFormula(r1))
            st_extra['rank1_formula_best'] += int(v1 is not None and tuple(v1) in good)
        js = [j for f in good for j in uf[f]]
        pop = tier.popularity(idx[js])
        nps = np.zeros(len(js))
        if npm is not None:
            for t, j in enumerate(js):
                try:
                    nps[t] = npm[0].scoreMol(Chem.MolFromSmiles(smis[j]), npm[1])
                except Exception:
                    pass
        o = np.lexsort((-nps, -pop))
        return [smis[js[t]] for t in o[:30]]
    try:
        st = _x_recall_common(cfg, 'formula', pick)
        st.update(st_extra)
        return st
    finally:
        pool.terminate()


# ---------------------------------------------------------------------------------------------- 5 tt2
def _x_tt2():
    """Our strongest single retrieval model of the offline pipeline (the two-tower tta2, trained on split K3) over the
    whole PubChem mass window; its first new structures go to ranks 3-5. Needs the dataset robertomanea/casmi26-tt."""
    cfg = _x_cfg(k=3, at=3, minutes=75, cap=20000, model='tta2')
    ck = _x_find(cfg['model'] + '_best.pt')
    assert ck, cfg['model'] + '_best.pt not mounted (dataset robertomanea/casmi26-tt)'
    spec = importlib.util.spec_from_file_location('_x_tt', os.path.join(os.path.dirname(ck), 'tt.py'))
    tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)
    pool = _x_pool()
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = tt.load(ck, dev)
    tier = _XTier()

    def pick(m, lst, g, target):
        idx = tier.window(target, cap=cfg['cap'], seed=int(target * 1000) % 100000)
        smis = [tier.smiles(i) for i in idx]
        bits = _x_map(pool, _x_tt_chunk, smis)
        ok = [j for j, b in enumerate(bits) if b is not None]
        if not ok:
            return []
        mz, it, prec = tt.spectra_arrays(g.head(16))
        _, cos = tt.molecule_scores(model, mz, it, prec, np.stack([bits[j] for j in ok]), dev)
        o = np.argsort(-cos)[:30]
        return [smis[ok[i]] for i in o]
    try:
        return _x_recall_common(cfg, 'tt2', pick)
    finally:
        pool.terminate()


# ---------------------------------------------------------------------------------------------- reorder variants
def _x_reorder_common(cfg, tag, score_list):
    """score_list(m, lst, g) -> scores for lst[:top] (NaN where unknown) or None; blended N-1c style."""
    sp, sub, L, te = _x_state()
    ids = _x_identified(L)
    by = {m: g for m, g in te.groupby('molecule_id')}
    mols = [m for m in sub.molecule_id.astype(str) if m not in ids and len(L[m]) >= 2 and m in by]
    lim = _x_limit()
    if lim:
        mols = sorted(mols, key=lambda m: -len(L[m]))[:lim]
    dl = _x_deadline(cfg['minutes'])
    new, st = {}, dict(eligible=len(mols), identified=len(ids), scored=0, out_of_time=0)
    for i, m in enumerate(mols):
        if time.time() > dl:
            st['out_of_time'] = len(mols) - i
            break
        s = score_list(m, L[m][:cfg['top']], by[m])
        if s is None:
            continue
        st['scored'] += 1
        nl = _x_blend(L[m], s, cfg['lam'], cfg['top'])
        if nl != L[m]:
            new[m] = nl
        if (i + 1) % 100 == 0:
            _x_log(f'{tag}: {i + 1}/{len(mols)} molecules, {time.time() - _XT0:.0f} s')
    st.update(_x_save(sp, sub, L, new, tag))
    return st


def _x_spfuse():
    """Per-spectrum rank fusion: every spectrum ranks the first 10 candidates on its own (each scorer), the ranks are
    fused (mean of 1 / (10 + rank)) instead of averaging the scores; blended with the list's order (lambda 0.6: strong
    enough to change rank 1 when the fused ranks clearly prefer another candidate)."""
    cfg = _x_cfg(top=10, lam=0.6, minutes=60, rrf_k=10)
    pool = _x_pool(); sc = _XScorer(pool)

    def score_list(m, lst, g):
        acc = []
        for C in sc.matrices(g, lst):
            if C is None or C.shape[0] < 2:
                continue
            Cf = np.where(np.isfinite(C), C, -np.inf)
            R = (-Cf).argsort(1).argsort(1) + 1
            acc.append((1.0 / (cfg['rrf_k'] + R)).mean(0))
        return np.mean(acc, 0) if acc else None
    try:
        return _x_reorder_common(cfg, 'spfuse', score_list)
    finally:
        pool.terminate()


def _x_dropout():
    """Test-time augmentation: the two scorers on the original spectra and 8 perturbed copies (20 % of the peaks
    dropped, never the three strongest; intensity and 3 ppm m/z jitter), averaged; blended into the first 5 (lambda 0.6)."""
    cfg = _x_cfg(top=5, lam=0.6, minutes=60, copies=9)
    pool = _x_pool(); sc = _XScorer(pool)

    def score_list(m, lst, g):
        rng = np.random.default_rng(zlib.crc32(m.encode()))
        s = sc.score(g, lst, rng=rng, copies=cfg['copies'])
        return s if np.isfinite(s).sum() >= 2 else None
    try:
        return _x_reorder_common(cfg, 'dropout', score_list)
    finally:
        pool.terminate()


def _x_cohort():
    """Cohort-calibrated rank-2 promotion: the scorers' margin for rank 2 over rank 1, robust-standardised among the
    test molecules of the same cohort (adduct, collision-energy band, instrument). Ranks 1 and 2 are swapped when the
    margin is positive for every scorer and its cohort z >= Z (an unusually strong preference for rank 2)."""
    cfg = _x_cfg(z=2.0, minutes=45, min_cohort=15)
    pool = _x_pool(); sc = _XScorer(pool)
    sp, sub, L, te = _x_state()
    ids = _x_identified(L)
    by = {m: g for m, g in te.groupby('molecule_id')}
    mols = [m for m in sub.molecule_id.astype(str) if m not in ids and len(L[m]) >= 2 and m in by]
    lim = _x_limit()
    if lim:
        mols = sorted(mols, key=lambda m: -len(L[m]))[:lim]
    dl = _x_deadline(cfg['minutes'])
    rows = []
    for m in mols:
        if time.time() > dl:
            break
        g = by[m]
        ds = []
        for C in sc.matrices(g, L[m][:2]):
            ds.append(np.nan if C is None or not np.isfinite(C).all() else float(np.mean(C[:, 1] - C[:, 0])))
        ce = np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in g.collision_energy_ev]) if len(g) else np.array([])
        ce = float(np.nanmedian(ce)) if len(ce) and np.isfinite(ce).any() else np.nan
        band = 'na' if ce != ce else ('low' if ce < 25 else 'mid' if ce < 45 else 'high')
        rows.append(dict(m=m, adduct=str(g.adduct.iloc[0]), band=band, inst=str(g.get('instrument_type', pd.Series(['?'])).iloc[0]),
                         pol=str(g.adduct.iloc[0]).strip()[-1:], **{f'd{k}': v for k, v in enumerate(ds)}))
    R = pd.DataFrame(rows)
    new, nz = {}, 0
    if len(R):
        dc = [c for c in R.columns if c.startswith('d')]
        R['cohort'] = R.adduct + '|' + R.band + '|' + R.inst
        small = R.groupby('cohort').m.transform('size') < cfg['min_cohort']
        R.loc[small, 'cohort'] = 'pol' + R.pol[small]
        zs = []
        for c in dc:
            med = R.groupby('cohort')[c].transform('median')
            mad = R.groupby('cohort')[c].transform(lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))) + 1e-6)
            zs.append((R[c] - med) / mad)
        R['z'] = np.nanmean(np.stack(zs, 1), 1)
        R['allpos'] = (R[dc] > 0).all(1)
        for r in R.itertuples():
            if r.allpos and r.z >= cfg['z']:
                lst = L[r.m]
                new[r.m] = [lst[1], lst[0]] + lst[2:]
        nz = int((R.z >= cfg['z']).sum())
    st = dict(eligible=len(mols), identified=len(ids), scored=len(R), z_over=nz, swapped=len(new),
              cohorts=int(R.cohort.nunique()) if len(R) else 0)
    st.update(_x_save(sp, sub, L, new, 'cohort'))
    pool.terminate()
    return st


def _x_selftrain():
    """Test-time adaptation: our v80 scorer is fine-tuned on the test molecules the pipeline identified (pseudo-label =
    their first structure, against their other 24 candidates), 3 epochs, learning rate 1e-5. 20 % of those molecules
    are held out: if the adapted model finds their first structure less often than before (or for under half of
    them), nothing changes.
    Otherwise it rescores the first 5 candidates of the other molecules, blended (lambda 0.6)."""
    cfg = _x_cfg(top=5, lam=0.6, minutes=75, epochs=3, lr=1e-5, max_train=400)
    import copy
    pool = _x_pool(); sc = _XScorer(pool)
    torch = sc.torch
    k = len(sc.models) - 1                                   # ours (the v80 scorer); the public one if there is only one
    sp, sub, L, te = _x_state()
    ids = _x_identified(L)
    by = {m: g for m, g in te.groupby('molecule_id')}

    def prep(m, n):
        smis = L[m][:n]
        fp = sc.fps(k, smis)
        if fp[0] is None:
            return None
        good = [j for j, v in enumerate(fp) if v is not None]
        recs = sc.records(k, by[m])
        if len(good) < 2 or not recs:
            return None
        return recs, torch.tensor(np.stack([fp[j] for j in good]), device=sc.dev, dtype=torch.float32), good
    P = [m for m in sorted(ids) if m in by and len(L.get(m, [])) >= 2][:cfg['max_train']]
    lim = _x_limit()
    if lim:
        P = P[:lim]
    data = {m: d for m in P for d in [prep(m, 25)] if d is not None}
    val = [m for m in data if zlib.crc32(m.encode()) % 5 == 0]
    trn = [m for m in data if m not in val]
    st = dict(identified=len(ids), pseudo_labelled=len(data), train=len(trn), held_out=len(val))
    base = sc.models[k]['model']
    model = copy.deepcopy(base)

    def acc(mdl):
        if not val:
            return float('nan')
        mdl.eval()
        hit = 0
        for m in val:
            recs, F, good = data[m]
            C = sc.logits(k, recs, F, model=mdl)
            hit += int(np.argmax(C.mean(0)) == 0)
        return hit / len(val)
    before = acc(base)
    if len(trn) >= 10:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0.0)
        rng = np.random.default_rng(0)
        for ep in range(cfg['epochs']):
            model.train()
            for m in rng.permutation(trn):
                recs, F, good = data[m]
                Cg = sc.logits(k, recs, F, grad=True, model=model)
                loss = torch.nn.functional.cross_entropy(Cg, torch.zeros(Cg.shape[0], dtype=torch.long, device=sc.dev))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    model.eval()
    after = acc(model)
    st.update(held_out_top1_before=round(before, 4), held_out_top1_after=round(after, 4))
    if not (len(trn) >= 10 and after >= before and after >= 0.5):
        st['adapted'] = False
        st.update(_x_save(sp, sub, L, {}, 'selftrain'))
        pool.terminate()
        return st
    st['adapted'] = True
    sc.models[k] = dict(sc.models[k], model=model)
    sc.models = [sc.models[k]]; sc.fpc = [sc.fpc[k]]

    def score_list(m, lst, g):
        s = sc.score(g, lst)
        return s if np.isfinite(s).sum() >= 2 else None
    try:
        st.update(_x_reorder_common(cfg, 'selftrain', score_list))
        return st
    finally:
        pool.terminate()


_XMODES = dict(libana=_x_libana, pcdeep=_x_pcdeep, transform=_x_transform, formula=_x_formula, tt2=_x_tt2,
               spfuse=_x_spfuse, dropout=_x_dropout, cohort=_x_cohort, selftrain=_x_selftrain)


def _x_run():
    mode = globals().get('TTA', {}).get('mode')
    t0 = time.time()
    if globals().get('NB_T0') is not None and time.time() - NB_T0 > 8.3 * 3600:
        _x_log(f'mode {mode}: SKIPPED, session past 8.3 h -> submission unchanged'); return
    st = _XMODES[mode]()
    _x_log(f'mode {mode}: ' + ', '.join(f'{k} {v}' for k, v in st.items()) + f', {time.time() - t0:.0f} s')


try:
    _x_run()
except Exception:
    import traceback
    traceback.print_exc()
    _x_log(f"mode {globals().get('TTA', {}).get('mode')}: FAILED -> submission unchanged")
