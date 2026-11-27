# V16's GLACIER re-scorer with fine-tuned weights (ms-pred GLACIER fine-tuned on the competition's
# Enveda timsTOF spectra; private dataset robertomanea/casmi26-glacier-ft). Executed by the notebook right after it
# finds its casmi26-glacier package: a working copy of that package (every file a symlink into the mounted dataset)
# whose ckpt/glacier.pt is the fine-tuned one; GL_PKG then points at the copy. Same runner, same
# inputs, same fusion: only the weights differ.
import json as _ij, hashlib as _ih
_FT = os.path.dirname(find('gl_ft_apply.py'))
_FM = _ij.load(open(os.path.join(_FT, 'GL_FT_MANIFEST.json')))


def _isha(p):
    h = _ih.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


for _n, _h in _FM['sha256'].items():
    assert _isha(os.path.join(_FT, _n)) == _h, f'fine-tuned GLACIER file differs: {_n}'
_NP = '/kaggle/working/gl_pkg_ft'
for _root, _dirs, _files in os.walk(GL_PKG):
    for _f in _files:
        _rel = os.path.relpath(os.path.join(_root, _f), GL_PKG)
        _dst = os.path.join(_NP, _rel)
        os.makedirs(os.path.dirname(_dst), exist_ok=True)
        if not os.path.lexists(_dst):
            os.symlink(os.path.join(_FT, _FM['ckpt'][_rel]) if _rel in _FM['ckpt'] else os.path.join(_root, _f), _dst)
assert all(os.path.realpath(os.path.join(_NP, r)) == os.path.realpath(os.path.join(_FT, n)) for r, n in _FM['ckpt'].items())
GL_PKG = _NP
print('GLACIER FINE-TUNED:', _FM['model'], '| weights', _FM['ckpt'], flush=True)
