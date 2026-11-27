# ===== Ours: FP4 - our fingerprint model (the `all` pair, dataset casmi26-fpall) as a fourth voice of the PubChem channel
# (FP4_CHANNEL) and / or of the virtual tier (FP4_TIER)
# Source: scripts/cells/fp4_voice.py, put before the run cell by scripts/nb_fp4.py, which also adds the matching lines
# to the pinned pipeline's PubChem cell (they act only when CASMI_FP4_Z is set, i.e. only through this cell) and to the
# virtual-tier cell's vt_core.py / vt_runner.py (they act only when CASMI_FP4_TZ is set).
#   before the pipeline  our two models predict the fingerprint of every test molecule in their own process (their own
#                        copy of the casmi package with our fpnet.py, from the dataset's fpall_code.tar or the folder
#                        Kaggle extracts it into), one vector per molecule -> ROOT/fp4/fp4_z.npz
#   in the channel       the PubChem-only candidates are ordered by z(public three models) + FP4_W * z(ours), put back
#                        on the public score's scale, + the popularity term as before. The gate quantities (fz_top,
#                        best_pool_fz, raw_fz: the 600 / 150 thresholds) stay the public models' alone. FP4_N1 > 0 adds
#                        our own first FP4_N1 structures of the mass window to the 5000 the public models shortlist.
#   after the pipeline   fp4_audit.json says for how many molecules the voice entered the order.
#   in the tier          every derivative of the mass window is scored by our model too; the tier's fingerprint score
#                        becomes z(public three models) + FP4_TW * z(ours), both z over the window, for the candidates
#                        and for the pipeline's own answers alike (the merge rule compares the two). The route prior,
#                        the two spectrum scorers and the merge rule are the published ones. The tier cell's last line
#                        calls _fp4_tier_audit: how many windows carried the voice.
# Nothing here is silent: a missing dataset, a fingerprint-bit mismatch, a failed prediction, a channel or a tier that
# ran without the voice stops the notebook, in the commit run and in the scoring run alike. In a commit run the
# prediction runs on the molecules of the two smoke subsets (the pipeline's 12 and the tier's 12), so a commit that
# completes has loaded both models on Kaggle's GPU and, with FP4_TIER, has run the edited tier on real windows.
import json as _f4json, os as _f4os, shutil as _f4sh, subprocess as _f4sp, sys as _f4sys, tarfile as _f4tar, time as _f4time
from pathlib import Path as _F4Path

import numpy as _f4np
import pandas as _f4pd

FP4_W = float(globals().get('FP4_W', 0.5))
FP4_N1 = int(globals().get('FP4_N1', 1000))
FP4_CHANNEL = bool(globals().get('FP4_CHANNEL', True))
FP4_TIER = bool(globals().get('FP4_TIER', False))
FP4_TW = float(globals().get('FP4_TW', 0.5))
FP4_MIN_APPLIED = 0.9          # share of the molecules with PubChem candidates (tier: with a window) that must carry the voice

_FP4_RUN = r'''"""Fingerprint logits of our models for the molecules of a test file: the recipe the models were measured with on the
cluster (cluster/kp_kaggle.py fp_logits = casmi26.fpnet2 Bench.logits): at most 6 spectra per molecule, cleaned, merged
per polarity; mean over the polarity groups and over the models. float32, no autocast.
usage: python fp4_run.py <code dir with casmi/> <test.parquet> <out.npz> <model.pt> [<model.pt> ...]"""
import sys, time
import numpy as np, pandas as pd, torch

if __name__ == '__main__':
    code, test, out = sys.argv[1:4]; models = sys.argv[4:]
    sys.path.insert(0, code)
    from casmi import chem, fpnet
    from casmi.spectra import clean_peaks, merge_spectra
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ms = [fpnet.load_model(p, dev) for p in models]
    print('fp4 models', len(ms), 'bits', ms[0].nbits, 'ext', [getattr(m, 'ext', None) for m in ms], dev, flush=True)
    q = pd.read_parquet(test)
    mids, Z, bad = [], [], 0
    for mid, g in q.groupby('molecule_id', sort=False):
        groups = {}
        for r in g.head(6).itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            m2, i2 = clean_peaks(mz, it, float(r.precursor_mz), 0.001, 512, 2.0)
            ce = np.asarray(r.collision_energy_ev, np.float64) if r.collision_energy_ev is not None else np.zeros(0)
            ce = np.atleast_1d(ce)
            mode = 1 if str(r.ionization_mode) == 'positive' else -1
            groups.setdefault(int(mode > 0), []).append(dict(
                mz=np.asarray(m2, np.float32), it=np.asarray(i2, np.float32), prec=float(r.precursor_mz),
                ad=chem.adduct_index(r.adduct), ce=float(ce.mean()) if len(ce) else np.nan, ce_n=len(ce), mode=mode))
        items = []
        for sp in groups.values():
            s0 = sp[0]
            if len(sp) == 1:
                mz, it, ce, nm = s0['mz'], s0['it'], s0['ce'], max(1, s0['ce_n'])
            else:
                mz, it = merge_spectra([(s['mz'], s['it']) for s in sp])
                ces = np.array([s['ce'] for s in sp]); ces = ces[~np.isnan(ces)]
                ce = ces.mean() if len(ces) else np.nan
                nm = int(sum(max(1, s['ce_n']) for s in sp))
            pm, pi = fpnet.prep_peaks(mz, it, s0['prec'])
            items.append({'mz': pm, 'it': pi, 'prec': s0['prec'], 'adduct_ix': int(s0['ad']),
                          'ce': 0.0 if np.isnan(ce) else float(ce), 'ce_known': 0.0 if np.isnan(ce) else 1.0,
                          'n_merged': min(nm, 8), 'mode': float(s0['mode'])})
        if not items:
            bad += 1; continue
        try:
            inp = fpnet.collate(items, dev)
            with torch.no_grad():
                z = torch.stack([m(*inp)[0].float() for m in ms]).mean(0).mean(0).cpu().numpy().astype(np.float32)
        except Exception as e:                       # one molecule: the channel orders it with the public models alone
            print('fp4 ERROR', mid, repr(e), flush=True); bad += 1; continue
        if not np.isfinite(z).all():
            bad += 1; continue
        mids.append(str(mid)); Z.append(z)
    assert Z, 'no molecule got a prediction'
    np.savez(out, mids=np.array(mids, dtype=str), Z=np.stack(Z))
    print(f'fp4 logits for {len(mids)} of {q.molecule_id.nunique()} molecules ({len(Z[0])} bits), {bad} without, {time.time() - t0:.0f}s', flush=True)
'''


def _fp4_predict(root, comp, is_rerun, input_dir='/kaggle/input'):
    """Our models' logits for the test molecules -> root/fp4/fp4_z.npz; the environment variables the channel reads."""
    t0 = _f4time.time()
    hits = sorted(_F4Path(input_dir).rglob('fpall_0.pt'))
    assert hits, 'FP4: the dataset casmi26-fpall (fpall_0.pt) is not attached'
    d = hits[0].parent
    models = sorted(d.glob('fpall_[0-9].pt'))
    assert len(models) == 2, f'FP4: expected two models in {d}, found {[m.name for m in models]}'
    bits = _f4np.load(d / 'fpall_bits.npy')
    # the pool the pinned pipeline takes (its find(): the shortest path), and any other pool that is attached
    pools = sorted((p.parent for p in _F4Path(input_dir).rglob('pool_meta.parquet') if (p.parent / 'fp_bits.npy').is_file()),
                   key=lambda p: len(str(p / 'pool_meta.parquet')))
    assert pools, 'FP4: no candidate pool (pool_meta.parquet with fp_bits.npy) under the inputs'
    assert _f4np.array_equal(_f4np.load(pools[0] / 'fp_bits.npy'), bits), f'FP4: our models use other fingerprint bits than {pools[0]}'
    other = [str(p) for p in pools[1:] if not _f4np.array_equal(_f4np.load(p / 'fp_bits.npy'), bits)]
    if other:
        print('FP4 note: pools with other fingerprint bits are attached (not the pipeline\'s):', other)
    w = _F4Path(root) / 'fp4'; w.mkdir(parents=True, exist_ok=True)
    code = _F4Path('/tmp/fp4code')                     # not under the working folder: its files would go to the output
    if not (code / 'casmi' / 'fpnet_base.py').is_file():
        arc = d / 'fpall_code.tar'
        if arc.is_file():
            with _f4tar.open(arc) as t:
                t.extractall(code, filter='data') if _f4sys.version_info >= (3, 12) else t.extractall(code)
        else:                                          # Kaggle extracts an uploaded archive into a folder of its name
            src = sorted(d.rglob('fpnet_base.py'), key=lambda p: len(str(p)))
            assert src, f'FP4: no fpall_code.tar and no extracted package in {d}: {sorted(p.name for p in d.iterdir())}'
            _f4sh.copytree(src[0].parent, code / 'casmi', dirs_exist_ok=True)
    assert (code / 'casmi' / 'fpnet.py').is_file() and (code / 'casmi' / 'fpnet_base.py').is_file(), 'FP4: the package in the dataset is not ours'
    test = _F4Path(comp) / 'test.parquet'
    te = _f4pd.read_parquet(test)
    if not is_rerun:                                   # commit run: the smoke subsets of the pinned pipeline and of the tier
        keep = sorted(te.molecule_id.unique())[:12] + list(te.molecule_id.drop_duplicates()[:12])
        te = te[te.molecule_id.isin(keep)]
        test = w / 'test_subset.parquet'
        te.to_parquet(test)
    n_mol = int(te.molecule_id.nunique())
    (w / 'fp4_run.py').write_text(_FP4_RUN)
    out = w / 'fp4_z.npz'
    out.unlink(missing_ok=True)
    rr = _f4sp.run([_f4sys.executable, str(w / 'fp4_run.py'), str(code), str(test), str(out)] + [str(m) for m in models],
                   capture_output=True, text=True, timeout=1800, env={**_f4os.environ, 'PYTHONHASHSEED': '0'})
    print(rr.stdout[-1500:]); print(rr.stderr[-1500:])
    assert rr.returncode == 0 and out.is_file(), f'FP4: the prediction failed (exit {rr.returncode})'
    z = _f4np.load(out, allow_pickle=False)
    n, nb = z['Z'].shape
    assert nb == len(bits), f'FP4: {nb} logits for {len(bits)} fingerprint bits'
    assert _f4np.isfinite(z['Z']).all() and len(set(z['mids'].tolist())) == n
    assert n >= 0.95 * n_mol, f'FP4: predictions for {n} of {n_mol} molecules only'
    for k in ('CASMI_FP4_Z', 'CASMI_FP4_W', 'CASMI_FP4_N1', 'CASMI_FP4_TZ', 'CASMI_FP4_TW'):
        _f4os.environ.pop(k, None)
    info = dict(molecules=n, of=n_mol, bits=int(nb), models=[m.name for m in models], pool=str(pools[0]))
    if FP4_CHANNEL:                                    # the pinned PubChem cell reads these
        _f4os.environ.update(CASMI_FP4_Z=str(out), CASMI_FP4_W=repr(FP4_W), CASMI_FP4_N1=str(FP4_N1))
        info.update(weight=FP4_W, extra_shortlist=FP4_N1)
    if FP4_TIER:                                       # the tier's runner and its workers read these
        _f4os.environ.update(CASMI_FP4_TZ=str(out), CASMI_FP4_TW=repr(FP4_TW))
        info.update(tier_weight=FP4_TW)
    info.update(channel=FP4_CHANNEL, tier=FP4_TIER, seconds=round(_f4time.time() - t0))
    print('FP4 logits', info, flush=True)
    return info


def _fp4_audit(root, min_applied=FP4_MIN_APPLIED, quiet=False):
    """After the pipeline: how many of the channel's lists were ordered with the voice. Raises when it did not enter."""
    root = _F4Path(root)
    a, lists = root / 'fp4_audit.json', root / 'pc_lists.json'
    assert lists.is_file(), 'FP4: the PubChem channel wrote no lists (it failed, the pipeline went on without it)'
    assert a.is_file(), 'FP4: the PubChem channel ran without the voice (no fp4_audit.json)'
    pc, au = _f4json.loads(lists.read_text()), _f4json.loads(a.read_text())
    with_pc = [m for m, v in pc.items() if v.get('pc')]
    ok = [m for m in with_pc if isinstance(au.get(str(m)), dict) and 'corr' in au[str(m)]]
    err = [au[str(m)].get('error') for m in with_pc if isinstance(au.get(str(m)), dict) and 'error' in au[str(m)]]
    d = [au[str(m)] for m in ok]
    info = dict(lists=len(pc), with_candidates=len(with_pc), applied=len(ok), errors=len(err),
                same_top=int(sum(bool(x.get('same_top')) for x in d)), added=int(sum(int(x.get('added', 0)) for x in d)),
                new_in_list=int(sum(int(x.get('new_in_list', 0)) for x in d)),
                corr_median=round(float(_f4np.median([x['corr'] for x in d])), 3) if d else None, first_error=(err or [None])[0])
    if not quiet:
        print('FP4 audit', info, flush=True)
    assert len(ok) >= min_applied * max(1, len(with_pc)), f'FP4: the voice entered {len(ok)} of {len(with_pc)} lists'
    return info


def _fp4_tier_audit(root, min_applied=FP4_MIN_APPLIED, quiet=False):
    """After the tier cell: how many windows were scored with the voice. Raises when the tier failed or ran without it."""
    root = _F4Path(root)
    lists, before = root / 'vt_lists.json', root / 'submission_before_vt.csv'
    assert lists.is_file(), 'FP4: the virtual tier wrote no lists (it failed)'
    assert before.is_file(), 'FP4: the virtual tier did not merge its lists (it failed after scoring)'
    R = _f4json.loads(lists.read_text())
    scored = [m for m, d in R.items() if d.get('n_window', 0) >= 5]
    ok = [m for m in scored if 'corr' in (R[m].get('fp4') or {})]
    err = [R[m]['fp4'].get('error') for m in R if 'error' in (R[m].get('fp4') or {})]
    d = [R[m]['fp4'] for m in ok]
    info = dict(molecules=len(R), with_window=len(scored), applied=len(ok), errors=len(err),
                same_top=int(sum(bool(x.get('same_top')) for x in d)),
                top25_kept_median=float(_f4np.median([x.get('top25_kept', 0) for x in d])) if d else None,
                corr_median=round(float(_f4np.median([x['corr'] for x in d])), 3) if d else None,
                weight=(d[0].get('w') if d else None), first_error=(err or [None])[0])
    if not quiet:
        print('FP4 tier audit', info, flush=True)
    assert len(ok) >= min_applied * max(1, len(scored)), f'FP4: the voice entered {len(ok)} of {len(scored)} tier windows'
    return info


def _fp4_selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        t = _F4Path(t)
        pc = {'a': {'pc': ['C']}, 'b': {'pc': ['CC']}, 'c': {'pc': []}}
        (t / 'pc_lists.json').write_text(_f4json.dumps(pc))
        (t / 'fp4_audit.json').write_text(_f4json.dumps({'a': {'corr': 0.8, 'same_top': True, 'added': 3, 'new_in_list': 1},
                                                         'b': {'corr': 0.6, 'same_top': False, 'added': 0, 'new_in_list': 0}, 'c': None}))
        r = _fp4_audit(t, quiet=True)
        assert (r['applied'], r['with_candidates'], r['same_top'], r['added']) == (2, 2, 1, 3), r
        (t / 'fp4_audit.json').write_text(_f4json.dumps({'a': {'error': 'x'}, 'b': None}))
        try:
            _fp4_audit(t, quiet=True); raise SystemExit('FP4 self-test: a channel without the voice passed')
        except AssertionError:
            pass
        R = {'a': {'n_window': 900, 'fp4': {'w': 0.5, 'corr': 0.7, 'same_top': True, 'top25_kept': 20}},
             'b': {'n_window': 40, 'fp4': {'w': 0.5, 'corr': 0.5, 'same_top': False, 'top25_kept': 11}}, 'c': {'n_window': 0}}
        (t / 'vt_lists.json').write_text(_f4json.dumps(R)); (t / 'submission_before_vt.csv').write_text('molecule_id,smiles\n')
        r = _fp4_tier_audit(t, quiet=True)
        assert (r['applied'], r['with_window'], r['same_top'], r['molecules']) == (2, 2, 1, 3), r
        R['a'].pop('fp4'); R['b']['fp4'] = {'error': 'x'}
        (t / 'vt_lists.json').write_text(_f4json.dumps(R))
        try:
            _fp4_tier_audit(t, quiet=True); raise SystemExit('FP4 self-test: a tier without the voice passed')
        except AssertionError:
            pass
    compile(_FP4_RUN, 'fp4_run.py', 'exec')


_fp4_selftest()
if 'run_public_pipeline' in globals() and not globals().get('_FP4_WRAPPED'):
    _fp4_pipeline0 = run_public_pipeline

    def run_public_pipeline():
        """The stage as defined above, with our prediction before it (RDKit is installed by then) and the audit after it."""
        globals()['FP4_INFO'] = _fp4_predict(ROOT, COMP, IS_RERUN, str(INPUT))
        done = _fp4_pipeline0()
        if done and FP4_CHANNEL:
            globals()['FP4_AUDIT'] = _fp4_audit(ROOT)
        return done

    _FP4_WRAPPED = True
    print('FP4 ready:', f'PubChem channel weight {FP4_W}, extra shortlist {FP4_N1}' if FP4_CHANNEL else 'PubChem channel as published',
          '|', f'virtual tier weight {FP4_TW}' if FP4_TIER else 'virtual tier as published',
          '| the prediction runs at the start of the pipeline stage')
