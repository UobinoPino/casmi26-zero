

# casmi26 cell appended after the notebook's last cell: network-guided candidates from PubChem (TT['guide']).
# A molecule with network neighbours is probably their analog. Every PubChem structure in its mass window (10 ppm,
# the PubChem tier the pipeline already mounts) is scored by how much it resembles the neighbours' candidates, with
# N-1c's own weights (cosine^4, 1/rank over a neighbour's first five; an identified neighbour = an anchor counts with
# its first candidate only, times ANCHOR_BOOST). The best GUIDE_K structures that the list does not hold yet (by the
# metric's identity) and that resemble some neighbour candidate at Tanimoto >= GUIDE_TMIN are put in:
#   guide3   at rank 3 and below: ranks 1 and 2 never move (the board: 0.448 + 0.078 of the score sits there, 0.004 deeper)
#   guide2a  as guide3, but a structure backed by an anchor neighbour (Tanimoto to its answer >= GUIDE_T2) goes to rank 2
# Never touched: identified molecules (library similarity >= ANCHOR_TAU, or led by the external-library overlay).
# Any failure, or a session past 8.5 h, leaves submission.csv as it is.
def _tt_guide(work='/kaggle/working', inp='/kaggle/input'):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    cfg = dict(guide='guide3', TAU=0.6, ANCHOR_TAU=0.9, ANCHOR_BOOST=2.0, GUIDE_K=3, GUIDE_TMIN=0.5, GUIDE_T2=0.75,
               PPM=10.0, CAP=20000)
    cfg.update(globals().get('TT', {}))
    nb_t0 = globals().get('NB_T0')
    deadline = (nb_t0 + 8.5 * 3600) if nb_t0 is not None else None
    if deadline is not None and time.time() > deadline:
        print('[tt-guide] skipped: session past 8.5 h'); return
    sp, te, sub, L = _tt_load(work, inp)
    shutil.copy(sp, os.path.join(work, 'submission_pre_guide.csv'))
    K, E = _tt_network(te, L, cfg['TAU'])
    fp = _tt_fp_factory()
    lib = _tt_libmax(work)
    anchors = {m for m in L if lib.get(m, 0.0) >= cfg['ANCHOR_TAU']}
    pre = os.path.join(work, 'submission_pre_apex_extlib.csv')       # led by an external-library hit: identified too
    if os.path.exists(pre):
        b = pd.read_csv(pre, dtype=str, keep_default_na=False)
        for m, s in zip(b.molecule_id.astype(str), b.smiles):
            if m in L and L[m] and s.split(';')[0] != L[m][0]:
                anchors.add(m)
    taut = rdMolStandardize.TautomerEnumerator()
    kc = {}

    def key(s):                                           # the metric's identity
        if s not in kc:
            k = None
            try:
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    Chem.RemoveStereochemistry(mol)
                    k = (Chem.MolToInchiKey(taut.Canonicalize(mol)) or '')[:14] or None
            except Exception:
                k = None
            kc[s] = k
        return kc[s]
    # neutral masses: the pipeline's own target where it has one, else from the precursor and the adduct
    target = {}
    e4 = os.path.join(work, 'e004_candidate_inputs.json')
    for f in ([e4] if os.path.exists(e4) else glob.glob(work + '/*/e004_candidate_inputs.json')[:1]):
        for m, p in json.load(open(f)).get('pubchem', {}).items():
            try:
                if p.get('target') and np.isfinite(float(p['target'])):
                    target[str(m)] = float(p['target'])
            except (TypeError, ValueError):
                pass
    n_own = len(target)
    AD = {'[M+H]+': -1.007276, '[M-H]-': 1.007276, '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M+NH4]+': -18.033823,
          '[M+HCOO]-': -44.998201, '[M-H2O+H]+': 17.003288, '[M+Cl]-': -34.969402}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if m not in target and str(ad) in AD:
            target[m] = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce'))) + AD[str(ad)]
    hits = sorted(glob.glob(inp + '/**/pc_mass.npy', recursive=True), key=len)
    assert hits, 'PubChem tier (pc_mass.npy) not mounted'
    d = os.path.dirname(hits[0])
    pmass = np.load(hits[0], mmap_mode='r'); poff = np.load(os.path.join(d, 'pc_off.npy'), mmap_mode='r')
    pbuf = np.load(os.path.join(d, 'pc_smiles.npy'), mmap_mode='r')
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    st = dict(scanned=0, guided=0, inserted=0, rank2=0, no_mass=0, weak=0, timeout=0)
    wins, new = [], {}
    for m in sub.molecule_id.astype(str):
        lst = L[m]
        nb_ = E.get(m, [])
        if not nb_ or len(lst) < 2 or m in anchors:
            continue
        if deadline is not None and time.time() > deadline:
            st['timeout'] += 1; continue
        if m not in target:
            st['no_mass'] += 1; continue
        tmpl, anchor_fp, anchor_keys = [], [], set()
        for b, w in nb_:
            isa = b in anchors
            lb = L.get(b, [])[:1 if isa else 5]
            p = 1 / np.arange(1, len(lb) + 1)
            p = p / p.sum() if len(lb) else p
            for j, pp in zip(lb, p):
                f = fp(j)
                if f is not None:
                    tmpl.append((f, w ** 4 * pp * (cfg['ANCHOR_BOOST'] if isa else 1.0)))
                    if isa:
                        anchor_fp.append(f); anchor_keys.add(key(j))
        if not tmpl:
            continue
        mass = target[m]
        tol = mass * cfg['PPM'] * 1e-6
        a, b2 = int(np.searchsorted(pmass, mass - tol)), int(np.searchsorted(pmass, mass + tol, 'right'))
        idx = np.arange(a, b2)
        wins.append(len(idx))
        if len(idx) > cfg['CAP']:
            idx = np.sort(np.random.default_rng(len(idx)).choice(idx, cfg['CAP'], replace=False))
        cs, cf = [], []
        for i in idx:
            s = bytes(pbuf[int(poff[i]):int(poff[i + 1])]).decode('ascii', 'replace')
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                cs.append(s); cf.append(gen.GetFingerprint(mol))
        st['scanned'] += 1
        if not cs:
            continue
        N = np.zeros(len(cs)); best = np.zeros(len(cs)); besta = np.zeros(len(cs))
        for f, wgt in tmpl:
            t = np.asarray(DataStructs.BulkTanimotoSimilarity(f, cf))
            N += wgt * t
            best = np.maximum(best, t)
        for f in anchor_fp:
            besta = np.maximum(besta, np.asarray(DataStructs.BulkTanimotoSimilarity(f, cf)))
        have = {key(s) for s in lst}
        picks = []
        for i in np.argsort(-N, kind='stable')[:60]:
            if len(picks) >= cfg['GUIDE_K']:
                break
            if best[i] < cfg['GUIDE_TMIN']:
                continue
            k = key(cs[i])
            if k is None or k in have or k in anchor_keys:      # an anchor's own structure is that molecule, not this one
                continue
            have.add(k); picks.append((cs[i], float(besta[i])))
        if not picks:
            st['weak'] += 1; continue
        st['guided'] += 1; st['inserted'] += len(picks)
        head, rest = lst[:2], lst[2:]
        if cfg['guide'] == 'guide2a' and picks[0][1] >= cfg['GUIDE_T2']:
            nl = [lst[0], picks[0][0], lst[1]] + [s for s, _ in picks[1:]] + rest
            st['rank2'] += 1
        else:
            nl = head + [s for s, _ in picks] + rest
        new[m] = nl[:25]
    assert all(len(v) <= 25 and len(set(v)) == len(v) and v[0] == L[m][0] for m, v in new.items()), 'list check'
    sub['smiles'] = [';'.join(new.get(m, L[m])) for m in sub.molecule_id.astype(str)]
    assert sub.smiles.map(lambda s: 1 <= len(s.split(';')) <= 25).all()
    sub.to_csv(sp, index=False)
    print(f"[tt-guide] mode {cfg['guide']}, molecules {len(L)}, with neighbors {len(E)}, anchors {len(anchors)}, "
          f"scanned {st['scanned']} (median window {int(np.median(wins)) if wins else 0}), lists with new candidates {st['guided']}, "
          f"structures inserted {st['inserted']}, at rank 2 {st['rank2']}, nothing similar enough {st['weak']}, no mass {st['no_mass']}, "
          f"out of time {st['timeout']}, masses from the pipeline {n_own}, {time.time() - t0:.0f}s", flush=True)


try:
    _tt_guide()
except Exception:
    import traceback
    traceback.print_exc()
    print('[tt-guide] FAILED -> submission unchanged')
