# Engine 1's pool extended with the structures only V16's Engine 2 holds (casmi26.pool_ext, private dataset
# robertomanea/casmi26-pool-ext). Executed by the notebook right after V16 builds its v4b work tree
# (V4CODE = /kaggle/working/v43_v4code, every file a symlink into the mounted dataset): the shipped files
# stay untouched; Engine 1's pool folder and its row-aligned feature tables are re-pointed to the extended ones.
import json as _ej, hashlib as _eh
_EXT = os.path.dirname(find('ext_apply.py'))
_EM = _ej.load(open(os.path.join(_EXT, 'EXT_MANIFEST.json')))


def _esha(p):
    h = _eh.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


for _n, _h in _EM['sha256'].items():
    assert _esha(os.path.join(_EXT, _n)) == _h, f'pool extension file differs: {_n}'
_PD = '/kaggle/working/pool_ext'
os.makedirs(_PD, exist_ok=True)
for _f in sorted(os.listdir(POOL_DIR)):
    _dst = os.path.join(_PD, _f)
    if not os.path.lexists(_dst):
        os.symlink(os.path.join(_EXT, _EM['pool'][_f]) if _f in _EM['pool'] else os.path.join(POOL_DIR, _f), _dst)
assert all(os.path.realpath(os.path.join(_PD, f)) == os.path.realpath(os.path.join(_EXT, n)) for f, n in _EM['pool'].items())
POOL_DIR = _PD
for _rel, _n in _EM['res'].items():
    _p = os.path.join(V4CODE, 'fe_v4', 'res', _rel)
    assert os.path.islink(_p), f'not a work-tree link: {_p}'
    os.unlink(_p)
    os.symlink(os.path.join(_EXT, _n), _p)
EXT_LSID = os.path.join(_EXT, _EM['pop']['pool_lsid.npy'])
EXT_LPMID = os.path.join(_EXT, _EM['pop']['pool_lpmid.npy'])
EXT_POOL_META_SHA = _EM['sha256'][_EM['pool']['pool_meta.parquet']]
print('POOL EXTENSION:', _EM['rows'], 'structures', _EM['new'], '| pool', POOL_DIR, '| tables', len(_EM['res']), flush=True)
