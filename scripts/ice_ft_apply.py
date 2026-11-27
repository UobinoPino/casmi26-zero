# V16's ICEBERG re-scorer with fine-tuned weights (ms-pred ICEBERG 2.1 intensity model fine-tuned on the competition's
# Enveda timsTOF spectra; private dataset robertomanea/casmi26-iceberg-ft). Executed by the notebook right after it
# finds its casmi26-iceberg package: a working copy of that package (every file a symlink into the mounted dataset)
# whose ckpt/gen.pt and ckpt/inten.pt are the fine-tuned ones; ICE_PKG then points at the copy. Same runner, same
# inputs, same fusion: only the weights differ.
import json as _ij, hashlib as _ih
_FT = os.path.dirname(find('ice_ft_apply.py'))
_FM = _ij.load(open(os.path.join(_FT, 'ICE_FT_MANIFEST.json')))


def _isha(p):
    h = _ih.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


for _n, _h in _FM['sha256'].items():
    assert _isha(os.path.join(_FT, _n)) == _h, f'fine-tuned ICEBERG file differs: {_n}'
_NP = '/kaggle/working/ice_pkg_ft'
for _root, _dirs, _files in os.walk(ICE_PKG):
    for _f in _files:
        _rel = os.path.relpath(os.path.join(_root, _f), ICE_PKG)
        _dst = os.path.join(_NP, _rel)
        os.makedirs(os.path.dirname(_dst), exist_ok=True)
        if not os.path.lexists(_dst):
            os.symlink(os.path.join(_FT, _FM['ckpt'][_rel]) if _rel in _FM['ckpt'] else os.path.join(_root, _f), _dst)
assert all(os.path.realpath(os.path.join(_NP, r)) == os.path.realpath(os.path.join(_FT, n)) for r, n in _FM['ckpt'].items())
ICE_PKG = _NP
print('ICEBERG FINE-TUNED:', _FM['model'], '| weights', _FM['ckpt'], flush=True)
