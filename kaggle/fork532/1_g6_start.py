# ===== G6 (casmi26 zero, lane 5) in the background on the second T4 =====
# Paste as a new code cell right AFTER "2. Session setup" (so COMP is known). Needs the accelerator "GPU T4 x2" and four
# inputs next to the notebook's own: casmi26-code, casmi26-wheels, casmi26-zero-e6s35 (the encoders G6 writes from) and
# casmi26-zero-gen (gen.pt). Our wheel goes into its own folder (pip --target) and runs in its own process on GPU 1;
# the notebook's models stay on GPU 0 and its libraries are not touched. G6 runs at a lower CPU priority with one thread.
# It writes /kaggle/working/zg/zgen_writings.parquet and g6.json; the cell "G6 into the weak group" reads them at the end.
# If anything here fails, the notebook goes on exactly as the original.
import json as _zg_json, os as _zg_os, subprocess as _zg_sp, sys as _zg_sys, time as _zg_time
from pathlib import Path as _ZgPath

ZG = {'hours': 5.0,          # G6 starts no molecule after this many hours (the ones left keep the notebook's list)
      'width': 256, 'conds': 6, 'hold': True,   # G6 as on the board: the six conditions together, beam 256, held to the mass
      'rerank': 2.0,         # as the 0.105 kernel: ordered by the encoder's match + 2 x the generator's log-probability
      'gpu': '1',            # the second T4: the notebook's own models run on the first
      'nice': 0,             # CPU priority as the notebook: the probe gave 32 s a molecule under full load at nice 0, 223 at 10, none at 19
      'limit': 0 if _zg_os.getenv('KAGGLE_IS_COMPETITION_RERUN') else 20}   # scoring run: every molecule; Save Version: 20, to keep it short
ZG_T0 = _zg_time.time()
ZG_IN, ZG_LIB, ZG_OUT = _ZgPath('/kaggle/input'), _ZgPath('/kaggle/tmp/zg_lib'), _ZgPath('/kaggle/working/zg')
ZG_PROC = None
_zg_job = r'''
# G6 alone, in its own process and its own libraries: the writings of the query file, the first ones with their metric key
import json, sys, time, traceback
from pathlib import Path
a = json.loads(sys.argv[1])
out = Path(a['out'])
info = {'status': 'started', 'args': a}
t0 = time.time()
try:
    import torch
    torch.set_num_threads(1)
    import rdkit
    import casmi26
    from casmi26.zero import lane5
    from casmi26.metric import metric_key
    print(f'[g6] casmi26 {casmi26.__file__} | rdkit {rdkit.__version__} | torch {torch.__version__} | '
          f'{torch.cuda.device_count()} GPU seen: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}', flush=True)
    w = out / 'zgen_writings.parquet'
    info = lane5.write(a['test'], a['pack'], a['gen'], w, hours=a['hours'], width=a['width'], limit=a['limit'], device='cuda',
                       hold=a['hold'], conds=a['conds'], rerank=a.get('rerank'))
    import pandas as pd
    t = pd.read_parquet(w)
    t = t[t['place'] <= a.get('keep', 100)].copy()              # the fusion takes the first few: only those need a key
    t['key'] = [metric_key(s) for s in t['smiles']]
    t.to_parquet(w, index=False)
    info = {k: v for k, v in info.items() if k not in ('names',)}
    info.update(status='done', seconds_total=round(time.time() - t0, 1), rows=int(len(t)))
except Exception as err:  # the main notebook never stops for this
    info = {'status': 'failed', 'error': f'{type(err).__name__}: {err}', 'trace': traceback.format_exc()[-4000:],
            'seconds_total': round(time.time() - t0, 1)}
(out / 'g6.json').write_text(json.dumps(info, default=str, indent=1))
print('[g6] ' + json.dumps({k: info.get(k) for k in ('status', 'molecules', 'written', 'seconds', 'each', 'left', 'seconds_total', 'error')},
                           default=str), flush=True)
'''


def _zg_inputs():
    """Our wheels, the pack, gen.pt and the competition's test.parquet, found under /kaggle/input (mount paths change)."""
    def dirs(name):
        return [p for depth in range(4) for p in ZG_IN.glob('*/' * depth + name) if p.is_dir()]   # not the whole tree: 23+ inputs
    wheels = sorted({str(w) for n in ('casmi26-code', 'casmi26-wheels') for d in dirs(n) for w in d.rglob('*.whl')})
    pack = sorted({p.parent for d in dirs('casmi26-zero-e6s35') for p in d.rglob('enc_all.pt')})
    gen = sorted({p for d in dirs('casmi26-zero-gen') for p in d.rglob('gen.pt')})
    if 'COMP' in globals() and (_ZgPath(str(globals()['COMP'])) / 'test.parquet').exists():
        test = [_ZgPath(str(globals()['COMP'])) / 'test.parquet']
    else:   # as the notebook finds it: the competition's folder first
        test = sorted((p for p in ZG_IN.glob('**/test.parquet') if 'sample_submission' not in p.parts),
                      key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (wheels and pack and gen and test):
        raise RuntimeError(f'inputs missing: wheels {len(wheels)}, pack {len(pack)}, gen.pt {len(gen)}, test.parquet {len(test)} '
                           '(Add Input: casmi26-code, casmi26-wheels, casmi26-zero-e6s35, casmi26-zero-gen and the competition)')
    return wheels, pack[0], gen[0], test[0]


def _zg_install(wheels):
    """Our wheel in its own folder (the notebook's libraries are not touched), and an RDKit this Python can import:
    the image's own if it has one, else a wheel of the inputs built for this Python (ours is for 3.12)."""
    tag = f'cp{_zg_sys.version_info.major}{_zg_sys.version_info.minor}'
    ours = [w for w in wheels if not _ZgPath(w).name.lower().startswith('rdkit')]
    if not (ZG_LIB / 'casmi26').exists():
        _zg_sp.run([_zg_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(ZG_LIB), *ours], check=True)
    def can(env_lib):
        env = {**_zg_os.environ, **({'PYTHONPATH': str(env_lib)} if env_lib else {})}
        r = _zg_sp.run([_zg_sys.executable, '-c', 'import rdkit, rdkit.Chem.MolStandardize; print(rdkit.__version__)'], env=env,
                       capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    got = can(ZG_LIB)
    if got:
        print(f'[zg] RDKit {got} (the image\'s or already installed), Python {tag}', flush=True)
        return
    found = sorted({str(p) for depth in range(6) for p in ZG_IN.glob('*/' * depth + 'rdkit*.whl') if f'-{tag}-' in p.name},
                   key=lambda p: ('casmi26' not in p, p))
    for w in found:
        r = _zg_sp.run([_zg_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', '--target', str(ZG_LIB), w],
                       capture_output=True, text=True)
        got = can(ZG_LIB) if r.returncode == 0 else None
        if got:
            print(f'[zg] RDKit {got} from {w}, Python {tag}', flush=True)
            return
    raise RuntimeError(f'no RDKit for Python {tag}: the image has none and no input holds an rdkit wheel for {tag} '
                       f'(found: {[_ZgPath(w).name for w in wheels if _ZgPath(w).name.lower().startswith("rdkit")]})')


def _zg_start(out, gpu, nice, **job):
    """G6 in the background on GPU `gpu`, at CPU priority `nice`, one thread: (process, log file)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / 'g6_job.py').write_text(_zg_job)
    env = {**_zg_os.environ, 'PYTHONPATH': str(ZG_LIB), 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    log = out / 'g6.log'
    proc = _zg_sp.Popen(['nice', '-n', str(nice), _zg_sys.executable, '-u', str(out / 'g6_job.py'), _zg_json.dumps({'out': str(out), **job})],
                        env=env, stdout=open(log, 'w'), stderr=_zg_sp.STDOUT, start_new_session=True)
    return proc, log


try:
    _zg_ngpu = _zg_sp.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ')
    if _zg_ngpu < 2:
        raise RuntimeError(f'{_zg_ngpu} GPU: G6 would share the GPU of the notebook, so it is not started (accelerator: GPU T4 x2)')
    _zg_wheels, _zg_pack, _zg_gen, _zg_test = _zg_inputs()
    _zg_install(_zg_wheels)
    ZG_PROC, _zg_log = _zg_start(ZG_OUT, ZG['gpu'], ZG['nice'], test=str(_zg_test), pack=str(_zg_pack), gen=str(_zg_gen),
                                 hours=ZG['hours'], width=ZG['width'], conds=ZG['conds'], hold=ZG['hold'], limit=ZG['limit'], rerank=ZG['rerank'])
    print(f'[zg] G6 started on GPU {ZG["gpu"]} (pid {ZG_PROC.pid}, nice {ZG["nice"]}, {_zg_ngpu} GPU, test {_zg_test}, '
          f'{len(_zg_wheels)} wheels in {ZG_LIB}); log {_zg_log}', flush=True)
except Exception as _zg_err:
    ZG_PROC = None
    print(f'[zg] G6 NOT started ({type(_zg_err).__name__}: {_zg_err}): the notebook runs as the original', flush=True)
