# ===== S3 next to the six models: same-formula candidates of ranks 2-25 (rank 1 never moves) =====
# Paste as a new code cell right BEFORE "19. Neural rank-1 swap" (after the STRAT cell). Inputs next to the notebook's
# own: casmi26-code, casmi26-wheels and casmi26-zero-e6s35 (its sim_all.pt is our simulator S3). Nothing else of ours.
# What it does: our S3 scores every structure of the final top 25 against the molecule's own spectra (the column `s` of
# our pipeline, computed exactly as there), in its own process and libraries, on every CPU. Then, list by list (the weak
# group left as STRAT made it), the candidates of ranks 2-25 that share a formula are ordered again by
#     (1 - S3_W) x the six models' fused score (the e160 weights, z over the top 25, as the C2 cell reads them) + S3_W x z(S3)
# and put back into the places they held. A group is touched only when S3 changes the six models' own order of it.
# In the commit (visible test) it is a dry run: s3_dryrun.csv, submission.csv untouched. Any error, a missing input, no
# state of the e160 cell or the session past S3_START_MAX_H: submission.csv stays byte for byte as it was.
import json as _s3_json, math as _s3_m, os as _s3_os, shutil as _s3_shutil, subprocess as _s3_sp, sys as _s3_sys, time as _s3_time
from pathlib import Path as _S3Path

S3_W = 0.25                 # S3's weight next to the six models' fused score (ICEBERG and GLACIER each weigh 0.25 there)
S3_START_MAX_H = 8.0        # session hours: later -> nothing done
S3_ABORT_H = 8.6            # session hours: S3 stops scoring; the molecules scored by then are used, the others keep their list
S3_IN, S3_LIB, S3_OUT = _S3Path('/kaggle/input'), _S3Path(str(globals().get('ZG_LIB', '/kaggle/tmp/zg_lib'))), _S3Path('/kaggle/working/s3')
_S3_LAMS_A = (0.48, 0.22, 0.16, 0.14)                     # the e160 weights without ICE/GL: V10, V9, CP, V11
_S3_LAMS_6 = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)         # ICE, GL, V10, V9, CP, V11
_S3_LAMS_5 = (0.34, 0.26, 0.14, 0.14, 0.12)               # ICE or GL, V10, V9, CP, V11
_S3_NEURAL = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')
_s3_job = r'''
# S3 alone, in its own process and libraries: the cosine of every structure of the top 25 with the molecule's spectra
import json, os, sys, time, traceback
a = json.loads(sys.argv[1])
info, t0 = {'status': 'started'}, time.time()
try:
    import multiprocessing as mp
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    from casmi26.zero import frag, libev, sim
    from casmi26.zero.infer import Store
    store = Store(a['test'])
    at = {str(m): i for i, m in enumerate(store.molecules)}
    sub = pd.read_csv(a['sub'], dtype=str, keep_default_na=False)
    jobs = [(at[m], m, list(dict.fromkeys(x for x in s.split(';') if x))[:25]) for m, s in zip(sub['molecule_id'], sub['smiles']) if m in at]
    if a.get('limit'):
        jobs = jobs[:int(a['limit'])]
    scorer = sim.Scorer(a['ckpt'])

    def one(job):
        i, m, L = job
        rows = store.query_rows(i, libev.MAX_SPEC)              # the spectra our pipeline scores a candidate with
        if not len(rows) or not L:
            return m, L, [float('nan')] * len(L)
        frs = [frag.pieces(x, True) for x in L]
        v = scorer.score(frs, frag.spectra_of(store, rows), store.row_energy[rows], store.row_inst[rows], smiles=L)
        return m, L, [float(x) for x in v]

    out, done = [], 0
    with mp.get_context('fork').Pool(max(1, int(a['procs']))) as pool:
        for m, L, v in pool.imap_unordered(one, jobs, chunksize=1):
            out += [(m, s, x) for s, x in zip(L, v)]
            done += 1
            if time.time() > a['deadline']:
                pool.terminate()
                break
    pd.DataFrame(out, columns=['molecule_id', 'smiles', 's3']).to_parquet(a['out'], index=False)
    info = {'status': 'done', 'molecules': len(jobs), 'scored': done, 'rows': len(out), 'note': scorer.note,
            'with_value': float(np.isfinite([x for *_, x in out]).mean()) if out else 0.0, 'seconds': round(time.time() - t0, 1)}
except Exception as err:  # the notebook never stops for this
    info = {'status': 'failed', 'error': f'{type(err).__name__}: {err}', 'trace': traceback.format_exc()[-4000:], 'seconds': round(time.time() - t0, 1)}
json.dump(info, open(a['report'], 'w'), default=str)
print('[s3] ' + json.dumps({k: info.get(k) for k in ('status', 'molecules', 'scored', 'rows', 'with_value', 'note', 'seconds', 'error')}, default=str), flush=True)
'''


def _s3_inputs():
    """Our wheels and the pack's simulator, found under /kaggle/input (mount paths change)."""
    def dirs(name):
        return [p for depth in range(4) for p in S3_IN.glob('*/' * depth + name) if p.is_dir()]
    wheels = sorted({str(w) for n in ('casmi26-code', 'casmi26-wheels') for d in dirs(n) for w in d.rglob('*.whl')})
    ckpt = sorted({p for d in dirs('casmi26-zero-e6s35') for p in d.rglob('sim_all.pt')})
    if 'COMP' in globals() and (_S3Path(str(globals()['COMP'])) / 'test.parquet').exists():
        test = [_S3Path(str(globals()['COMP'])) / 'test.parquet']
    else:
        test = sorted((p for p in S3_IN.glob('**/test.parquet') if 'sample_submission' not in p.parts),
                      key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (wheels and ckpt and test):
        raise RuntimeError(f'inputs missing: wheels {len(wheels)}, sim_all.pt {len(ckpt)}, test.parquet {len(test)} '
                           '(Add Input: casmi26-code, casmi26-wheels, casmi26-zero-e6s35 and the competition)')
    return wheels, ckpt[0], test[0]


def _s3_install(wheels):
    """Our wheel in its own folder (the notebook's libraries are not touched) and an RDKit this Python imports, as the G6
    cell does; nothing to do when the G6 cell already put them there."""
    tag = f'cp{_s3_sys.version_info.major}{_s3_sys.version_info.minor}'

    def can():
        r = _s3_sp.run([_s3_sys.executable, '-c', 'import casmi26.zero.sim, rdkit.Chem.MolStandardize'], capture_output=True, text=True,
                       env={**_s3_os.environ, 'PYTHONPATH': str(S3_LIB)})
        return r.returncode == 0
    if can():
        return
    ours = [w for w in wheels if not _S3Path(w).name.lower().startswith('rdkit')]
    _s3_sp.run([_s3_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(S3_LIB), *ours], check=True)
    if can():
        return
    for w in sorted({str(p) for depth in range(6) for p in S3_IN.glob('*/' * depth + 'rdkit*.whl') if f'-{tag}-' in p.name}):
        _s3_sp.run([_s3_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(S3_LIB), w], capture_output=True)
        if can():
            return
    raise RuntimeError(f'our wheel does not import in {S3_LIB} (Python {tag})')


def _s3_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _s3_m.nan
    return v if _s3_m.isfinite(v) else _s3_m.nan


def _s3_z(L, d):
    """z of a score over the list (ddof 0, finite scores only); a structure without a finite score: nan."""
    a = [_s3_f(d.get(s)) if d else _s3_m.nan for s in L]
    ok = [x for x in a if _s3_m.isfinite(x)]
    if len(ok) < 2:
        return {s: _s3_m.nan for s in L}
    mu = sum(ok) / len(ok)
    sd = (sum((x - mu) ** 2 for x in ok) / len(ok)) ** 0.5
    return {s: ((x - mu) / sd if sd > 1e-9 else 0.0) if _s3_m.isfinite(x) else _s3_m.nan for s, x in zip(L, a)}


def _s3_fuse(final, S, s3, skip, formula, w):
    """{molecule: new list} and the counts. final: {molecule: list}; S: the e160 cell's state; s3: {molecule: {smiles: cos}};
    skip: molecules left as they are. Only the candidates of ranks 2-25 that share a formula move, among their own places."""
    N = [S.get(n) or {} for n in _S3_NEURAL]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    out, st = {}, {'lists': 0, 'skipped': 0, 'without_s3': 0, 'without_models': 0, 'groups': 0, 'groups_changed': 0, 'lists_changed': 0,
                   'rank2_changed': 0, 'moved': 0}
    for mid, L0 in final.items():
        L = list(L0)
        st['lists'] += 1
        if mid in skip:
            st['skipped'] += 1
            continue
        d3 = s3.get(mid) or {}
        if sum(_s3_m.isfinite(_s3_f(d3.get(s))) for s in L[1:25]) < 2:
            st['without_s3'] += 1
            continue
        top = list(dict.fromkeys(L[:25]))
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        has_i, has_g = any(v is not None for v in di.values()), any(v is not None for v in dg.values())
        N4 = [d.get(mid) or {} for d in N]
        if has_i and has_g:
            M, lams = [di, dg] + N4, _S3_LAMS_6
        elif has_i or has_g:
            M, lams = [di if has_i else dg] + N4, _S3_LAMS_5
        else:
            M, lams = N4, _S3_LAMS_A
        M, lams = zip(*[(d, l) for d, l in zip(M, lams) if d]) if any(M) else ((), ())
        if not M:
            st['without_models'] += 1
            continue
        tot = sum(lams)
        Z = [_s3_z(top, d) for d in M]
        z3 = _s3_z(top, d3)
        old = {s: sum(l * (z[s] if _s3_m.isfinite(z[s]) else 0.0) for l, z in zip(lams, Z)) / tot for s in top}
        new = {s: (1 - w) * old[s] + w * (z3[s] if _s3_m.isfinite(z3[s]) else 0.0) for s in top}
        groups = {}
        for p in range(1, min(25, len(L))):
            f = formula(L[p])
            if f:
                groups.setdefault(f, []).append(p)
        changed = False
        for f, places in groups.items():
            if len(places) < 2 or sum(_s3_m.isfinite(_s3_f(d3.get(L[p]))) for p in places) < 2:
                continue
            st['groups'] += 1
            mem = [L[p] for p in places]
            by_old = sorted(mem, key=lambda s: (-old[s], mem.index(s)))
            by_new = sorted(mem, key=lambda s: (-new[s], mem.index(s)))
            if by_new == by_old:
                continue                                    # S3 does not change the six models' order of this group
            st['groups_changed'] += 1
            for p, s in zip(places, by_new):
                st['moved'] += int(L[p] != s)
                L[p] = s
            changed = True
        if changed:
            st['lists_changed'] += 1
            st['rank2_changed'] += int(len(L) > 1 and L[1] != L0[1])
            out[mid] = L
    return out, st


def _s3_formula():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    fc = {}

    def formula(s):
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]
    return formula


def _s3_run(work='/kaggle/working', g=None):
    import pandas as pd
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = float(g.get('NB_T0', _s3_time.time()))
    el = (_s3_time.time() - t0) / 3600
    sub_path, keep = _S3Path(work) / 'submission.csv', _S3Path(work) / 'submission_before_s3.csv'
    if rerun and el > S3_START_MAX_H:
        print(f'[s3] session {el:.2f} h > {S3_START_MAX_H} h: nothing done', flush=True)
        return
    S = g.get('_C2_E160_STATE')
    if not isinstance(S, dict):
        raise RuntimeError('the e160 cell exported no state (_C2_E160_STATE)')
    wheels, ckpt, test = _s3_inputs()
    _s3_install(wheels)
    S3_OUT.mkdir(parents=True, exist_ok=True)
    _s3_shutil.copy2(sub_path, keep)
    (S3_OUT / 's3_job.py').write_text(_s3_job)
    args = {'test': str(test), 'ckpt': str(ckpt), 'sub': str(keep), 'out': str(S3_OUT / 's3.parquet'), 'report': str(S3_OUT / 's3.json'),
            'procs': _s3_os.cpu_count() or 4, 'deadline': (t0 + S3_ABORT_H * 3600) if rerun else _s3_time.time() + 1800,
            'limit': 0 if rerun else 0}
    env = {**_s3_os.environ, 'PYTHONPATH': str(S3_LIB), 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1'}
    r = _s3_sp.run([_s3_sys.executable, '-u', str(S3_OUT / 's3_job.py'), _s3_json.dumps(args)], env=env, capture_output=True, text=True,
                   timeout=max(600, int(args['deadline'] - _s3_time.time()) + 600))
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    info = _s3_json.loads((S3_OUT / 's3.json').read_text())
    if info.get('status') != 'done':
        raise RuntimeError(f"S3 {info.get('status')}: {info.get('error')}")
    t = pd.read_parquet(S3_OUT / 's3.parquet')
    s3 = {}
    for m, s, v in zip(t['molecule_id'].astype(str), t['smiles'], t['s3']):
        s3.setdefault(m, {})[s] = v
    sub = pd.read_csv(keep, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    final = {str(m): [x for x in s.split(';') if x] for m, s in zip(sub['molecule_id'], sub['smiles'])}
    wk = g.get('_weak_group')
    skip = set(str(m) for m in wk(work)) if callable(wk) else set()
    new, st = _s3_fuse(final, S, s3, skip, _s3_formula(), S3_W)
    st.update(weak=len(skip), s3_molecules=info.get('scored'), s3_with_value=info.get('with_value'), s3_seconds=info.get('seconds'), weight=S3_W)
    print('[s3] ' + _s3_json.dumps(st), flush=True)
    out = sub.copy()
    out['smiles'] = [';'.join(new.get(str(m), final[str(m)])) for m in out['molecule_id']]
    assert all(a.split(';')[0] == b.split(';')[0] for a, b in zip(out['smiles'], sub['smiles']))           # rank 1 never moves
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(out['smiles'], sub['smiles']))  # only the order changes
    if not rerun:
        out.to_csv(_S3Path(work) / 's3_dryrun.csv', index=False)
        print(f'[s3] commit: dry run written to s3_dryrun.csv ({st["lists_changed"]} lists would change); submission.csv untouched', flush=True)
        return
    out.to_csv(sub_path, index=False)
    print(f'[s3] submission.csv written: {st["lists_changed"]} lists changed, {st["rank2_changed"]} at rank 2', flush=True)


try:
    _s3_run()
except Exception as _s3_err:
    _s3_k = _S3Path('/kaggle/working/submission_before_s3.csv')
    if _s3_k.exists():
        _s3_shutil.copy2(_s3_k, '/kaggle/working/submission.csv')
    print(f'[s3] NOT applied ({type(_s3_err).__name__}: {_s3_err}): submission.csv is as the cells before left it', flush=True)
