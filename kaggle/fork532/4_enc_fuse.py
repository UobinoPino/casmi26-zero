# ===== Our encoder as one more voice on ranks 2-25 (rank 1 never moves) =====
# Paste as a new code cell right BEFORE the last one ("21. Final checks"), after the twelve-model fusion.
# Inputs next to the notebook's own: casmi26-code, casmi26-wheels and casmi26-zero-e6s3x (its enc_all.pt: our six
# encoders read as one). Nothing else of ours.
# What it does: our encoders read each molecule's spectra (as our kernel does, on the CPU, about a minute) and score every
# structure of the final top 25 with the encoder's logit (fingerprint match + embedding match, the score our lists start
# from). Then, list by list (the weak group left alone: there the answer is first or missing), ranks ENC_FIX+1..25 are the
# reciprocal-rank fusion of the list's own order (position p = 1, 2, ..) and the encoder's order of the same structures (r):
#     score = 1 / (ENC_K + p)  +  ENC_W / (ENC_K + r)        (no encoder term for a structure it could not read)
# ENC_W 0.5 with ENC_K 10: a structure moves up one or two places when the encoder likes it much more than its neighbours.
# In the commit (visible test) it is a dry run: enc_dryrun.csv, submission.csv untouched. Any error, a missing input or the
# session past ENC_START_MAX_H: submission.csv stays byte for byte as it was.
import json as _en_json, math as _en_m, os as _en_os, shutil as _en_shutil, subprocess as _en_sp, sys as _en_sys, time as _en_time
from pathlib import Path as _EnPath

ENC_W = 0.5                 # the encoder's weight in the fusion (0.25 careful, 1.0 bold)
ENC_K = 10.0                # the fusion's constant
ENC_FIX = 1                 # the first ranks that never move (2: ranks 1 and 2 stay)
ENC_PACKS = ('casmi26-zero-e6s3x', 'casmi26-zero-e6s35')   # where enc_all.pt is looked for, in this order
ENC_START_MAX_H = 8.3       # session hours: later -> nothing done
EN_IN, EN_LIB, EN_OUT = _EnPath('/kaggle/input'), _EnPath(str(globals().get('ZG_LIB', '/kaggle/tmp/zg_lib'))), _EnPath('/kaggle/working/enc')
_en_job = r'''
# our encoders alone, in their own process and libraries: the logit of every structure of the top 25 for its molecule
import json, sys, time, traceback
a = json.loads(sys.argv[1])
info, t0 = {'status': 'started'}, time.time()
try:
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(max(1, int(a['procs'])))
    from casmi26.zero import fp as zfp
    from casmi26.zero import lanes
    from casmi26.zero.infer import Store, encode_queries, load_encoders
    store = Store(a['test'])
    at = {str(m): i for i, m in enumerate(store.molecules)}
    members, dev, note, ab = load_encoders(a['ckpt'], 'cpu')
    cfg = members[0][1]
    queries = [store.query_rows(i, cfg.max_spec) for i in range(len(store.molecules))]
    z, e, qmass, todo = encode_queries(store, queries, members, dev, ab, [])
    tower = lanes.Tower(a['ckpt'], 'cpu')
    del members
    ok_q = set(int(i) for i in todo)
    sub = pd.read_csv(a['sub'], dtype=str, keep_default_na=False)
    out = []
    for m, s in zip(sub['molecule_id'], sub['smiles']):
        L = list(dict.fromkeys(x for x in s.split(';') if x))[:25]
        i = at.get(str(m))
        if i is None or i not in ok_q or not L:
            continue
        fps, ok = zfp.packed_many(L)
        sc = lanes.window_scores(fps, tower(fps), z[i], e[i], tower)
        for j, x in enumerate(L):
            out.append((str(m), x, float(sc['logit'][j]) if ok[j] else float('nan')))
    pd.DataFrame(out, columns=['molecule_id', 'smiles', 'enc']).to_parquet(a['out'], index=False)
    info = {'status': 'done', 'molecules': len(sub), 'encoded': len(ok_q), 'rows': len(out), 'encoders': note.get('encoders') or 1,
            'with_value': float(np.isfinite([x for *_, x in out]).mean()) if out else 0.0, 'seconds': round(time.time() - t0, 1)}
except Exception as err:  # the notebook never stops for this
    info = {'status': 'failed', 'error': f'{type(err).__name__}: {err}', 'trace': traceback.format_exc()[-4000:], 'seconds': round(time.time() - t0, 1)}
json.dump(info, open(a['report'], 'w'), default=str)
print('[enc] ' + json.dumps({k: info.get(k) for k in ('status', 'molecules', 'encoded', 'rows', 'encoders', 'with_value', 'seconds', 'error')},
                            default=str), flush=True)
'''


def _en_inputs():
    """Our wheels and the pack's encoders, found under /kaggle/input (mount paths change)."""
    def dirs(name):
        return [p for depth in range(4) for p in EN_IN.glob('*/' * depth + name) if p.is_dir()]
    wheels = sorted({str(w) for n in ('casmi26-code', 'casmi26-wheels') for d in dirs(n) for w in d.rglob('*.whl')})
    ckpt = [p for name in ENC_PACKS for d in dirs(name) for p in sorted(d.rglob('enc_all.pt'))]
    if 'COMP' in globals() and (_EnPath(str(globals()['COMP'])) / 'test.parquet').exists():
        test = [_EnPath(str(globals()['COMP'])) / 'test.parquet']
    else:
        test = sorted((p for p in EN_IN.glob('**/test.parquet') if 'sample_submission' not in p.parts),
                      key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (wheels and ckpt and test):
        raise RuntimeError(f'inputs missing: wheels {len(wheels)}, enc_all.pt {len(ckpt)}, test.parquet {len(test)} '
                           '(Add Input: casmi26-code, casmi26-wheels, casmi26-zero-e6s3x and the competition)')
    return wheels, ckpt[0], test[0]


def _en_install(wheels):
    """Our wheel in its own folder (the notebook's libraries are not touched) and an RDKit this Python imports; nothing to
    do when the G6 or S3 cell already put them there."""
    tag = f'cp{_en_sys.version_info.major}{_en_sys.version_info.minor}'

    def can():
        r = _en_sp.run([_en_sys.executable, '-c', 'import casmi26.zero.infer, casmi26.zero.lanes, rdkit.Chem'], capture_output=True, text=True,
                       env={**_en_os.environ, 'PYTHONPATH': str(EN_LIB)})
        return r.returncode == 0
    if can():
        return
    ours = [w for w in wheels if not _EnPath(w).name.lower().startswith('rdkit')]
    _en_sp.run([_en_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(EN_LIB), *ours], check=True)
    if can():
        return
    for w in sorted({str(p) for depth in range(6) for p in EN_IN.glob('*/' * depth + 'rdkit*.whl') if f'-{tag}-' in p.name}):
        _en_sp.run([_en_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(EN_LIB), w], capture_output=True)
        if can():
            return
    raise RuntimeError(f'our wheel does not import in {EN_LIB} (Python {tag})')


def _en_fuse(final, enc, skip, w=ENC_W, k=ENC_K, fix=ENC_FIX):
    """{molecule: new list} and the counts. final: {molecule: list}; enc: {molecule: {smiles: logit}}; skip: molecules left
    as they are. Ranks 1..fix never move; the others are the fusion of their own order and the encoder's."""
    out, st = {}, {'lists': 0, 'skipped': 0, 'without_enc': 0, 'lists_changed': 0, 'rank2_changed': 0, 'moved': 0}
    for mid, L0 in final.items():
        L = list(L0)
        st['lists'] += 1
        if mid in skip:
            st['skipped'] += 1
            continue
        d = enc.get(mid) or {}
        head, tail = L[:fix], L[fix:25]
        vals = [d.get(s, _en_m.nan) for s in tail]
        vals = [v if isinstance(v, float) and _en_m.isfinite(v) else _en_m.nan for v in vals]
        if sum(_en_m.isfinite(v) for v in vals) < 2:
            st['without_enc'] += 1
            continue
        order = sorted((j for j, v in enumerate(vals) if _en_m.isfinite(v)), key=lambda j: (-vals[j], j))
        r = {j: q + 1 for q, j in enumerate(order)}
        score = [1.0 / (k + j + 1) + (w / (k + r[j]) if j in r else 0.0) for j in range(len(tail))]
        new_tail = [tail[j] for j in sorted(range(len(tail)), key=lambda j: (-score[j], j))]
        new = head + new_tail + L[25:]
        if new != L:
            st['lists_changed'] += 1
            st['rank2_changed'] += int(len(new) > 1 and new[1] != L[1])
            st['moved'] += sum(a != b for a, b in zip(new, L))
            out[mid] = new
    return out, st


def _en_run(work='/kaggle/working', g=None):
    import pandas as pd
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = float(g.get('NB_T0', _en_time.time()))
    el = (_en_time.time() - t0) / 3600
    sub_path, keep = _EnPath(work) / 'submission.csv', _EnPath(work) / 'submission_before_enc.csv'
    if rerun and el > ENC_START_MAX_H:
        print(f'[enc] session {el:.2f} h > {ENC_START_MAX_H} h: nothing done', flush=True)
        return
    wheels, ckpt, test = _en_inputs()
    _en_install(wheels)
    EN_OUT.mkdir(parents=True, exist_ok=True)
    _en_shutil.copy2(sub_path, keep)
    (EN_OUT / 'enc_job.py').write_text(_en_job)
    args = {'test': str(test), 'ckpt': str(ckpt), 'sub': str(keep), 'out': str(EN_OUT / 'enc.parquet'), 'report': str(EN_OUT / 'enc.json'),
            'procs': _en_os.cpu_count() or 4}
    env = {**_en_os.environ, 'PYTHONPATH': str(EN_LIB), 'CUDA_VISIBLE_DEVICES': ''}
    r = _en_sp.run([_en_sys.executable, '-u', str(EN_OUT / 'enc_job.py'), _en_json.dumps(args)], env=env, capture_output=True, text=True,
                   timeout=1800)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    info = _en_json.loads((EN_OUT / 'enc.json').read_text())
    if info.get('status') != 'done':
        raise RuntimeError(f"the encoders {info.get('status')}: {info.get('error')}")
    t = pd.read_parquet(EN_OUT / 'enc.parquet')
    enc = {}
    for m, s, v in zip(t['molecule_id'].astype(str), t['smiles'], t['enc']):
        enc.setdefault(m, {})[s] = float(v)
    sub = pd.read_csv(keep, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    final = {str(m): [x for x in s.split(';') if x] for m, s in zip(sub['molecule_id'], sub['smiles'])}
    wk = g.get('_weak_group')
    skip = set(str(m) for m in wk(work)) if callable(wk) else set()
    new, st = _en_fuse(final, enc, skip)
    st.update(weak=len(skip), weight=ENC_W, k=ENC_K, fix=ENC_FIX, encoded=info.get('encoded'), with_value=info.get('with_value'),
              seconds=info.get('seconds'), pack=str(ckpt.parent.name))
    print('[enc] ' + _en_json.dumps(st), flush=True)
    out = sub.copy()
    out['smiles'] = [';'.join(new.get(str(m), final[str(m)])) for m in out['molecule_id']]
    assert all(a.split(';')[:ENC_FIX] == b.split(';')[:ENC_FIX] for a, b in zip(out['smiles'], sub['smiles']))   # the fixed ranks never move
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(out['smiles'], sub['smiles']))       # only the order changes
    if not rerun:
        out.to_csv(_EnPath(work) / 'enc_dryrun.csv', index=False)
        print(f'[enc] commit: dry run written to enc_dryrun.csv ({st["lists_changed"]} lists would change); submission.csv untouched', flush=True)
        return
    out.to_csv(sub_path, index=False)
    print(f'[enc] submission.csv written: {st["lists_changed"]} lists changed, {st["rank2_changed"]} at rank 2', flush=True)


try:
    _en_run()
except Exception as _en_err:
    _en_k = _EnPath('/kaggle/working/submission_before_enc.csv')
    if _en_k.exists():
        _en_shutil.copy2(_en_k, '/kaggle/working/submission.csv')
    print(f'[enc] NOT applied ({type(_en_err).__name__}: {_en_err}): submission.csv is as the cells before left it', flush=True)
