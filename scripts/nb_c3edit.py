"""The 0.492 notebook + the class-3 editing probe, nothing else changed: one cell right after the notebook's last
answer-changing cell (APEX). It runs cluster/c3_kaggle.py: our fingerprint model's logits and the library analogs of
every test molecule, the analogs edited to the query's mass, and each molecule's first K products inserted at ranks
AT .. AT+K-1 (default 3..7). Ranks 1 and 2 are never touched, and a failure leaves the 0.492's submission as it is.

The cell carries its own code (c3.py, c3_kaggle.py and the kp files they call, compressed), written over the copy in
robertomanea/casmi26-kp's code.tar, so the dataset needs no new upload; the dataset gives the fingerprint model
(fp_full-360m.pt), its code (fpcode.tar), train_keys.parquet and the casmi26 package.
Every anchor must occur exactly once, so a changed notebook fails here instead of on Kaggle.
    python scripts/nb_c3edit.py --base experiments/kaggle/nb/base_0492.ipynb --out NB [--k 5] [--at 3] [--min-lead X]
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MARK = "# ===== class-3 probe: structure editing"
APEX = "_apex_extlib_overlay()\nexcept"
FILES = ["c3.py", "c3_kaggle.py", "kp.py", "kp_c1.py", "kp_kaggle.py"]
NOTE = ("# CASMI26 · the 0.492 notebook + class-3 structure editing from rank 3\n\n"
        "Only change against the 0.492: after its last step, each test molecule's best library analogs are edited to the "
        "query's mass by common natural-product modifications, the products are ranked by our fingerprint model, and the "
        "first few go in from rank 3 down. Ranks 1 and 2 never change.")

CELL = '''%(mark)s, the first products from rank %(at)d down (scripts/nb_c3edit.py)
# Our fingerprint model + the training library's analogs -> edited structures -> ranks %(at)d..%(last)d. Ranks above %(at)d never
# change; any failure, or no time left, leaves submission.csv exactly as the steps above wrote it.
C3_K, C3_AT, C3_MIN_LEAD, C3_LAST_START_H = %(k)d, %(at)d, %(lead)r, 8.0
_C3_CODE = %(blob)r


def _c3edit():
    import base64, glob, json, os, shutil, subprocess, sys, tarfile, time, zlib
    t0 = float(globals().get('NB_T0', 0.0))
    if t0 and (time.time() - t0) > C3_LAST_START_H * 3600:
        print(f'[c3edit] {(time.time() - t0) / 3600:.2f} h used: not started, submission unchanged'); return
    m = sorted(glob.glob('/kaggle/input/**/kp_manifest.json', recursive=True), key=len)
    assert m, 'robertomanea/casmi26-kp is not among the inputs'
    ds = os.path.dirname(m[0])
    dst = {'code': '/kaggle/working/c3code', 'fpcode': '/kaggle/working/c3fp'}
    for f, d in dst.items():
        os.makedirs(d, exist_ok=True)
        arc, src = os.path.join(ds, f + '.tar'), os.path.join(ds, f)
        if os.path.isfile(arc):
            with tarfile.open(arc) as t:
                t.extractall(d, filter='data') if sys.version_info >= (3, 12) else t.extractall(d)
        elif os.path.isdir(src):                  # Kaggle may extract uploaded archives into named folders
            shutil.copytree(src, d, dirs_exist_ok=True)
        else:
            raise FileNotFoundError(f'{arc} / {src}')
    for name, text in json.loads(zlib.decompress(base64.b64decode(_C3_CODE)).decode()).items():
        with open(os.path.join(dst['code'], name), 'w', encoding='utf-8') as fo:
            fo.write(text)
    env = dict(os.environ, PYTHONPATH=dst['code'] + ':' + os.environ.get('PYTHONPATH', ''), PYTHONUNBUFFERED='1')
    r = subprocess.run([sys.executable, os.path.join(dst['code'], 'c3_kaggle.py'), '--dataset', ds, '--fpcode', dst['fpcode'],
                        '--k', str(C3_K), '--at', str(C3_AT), '--min-lead', str(C3_MIN_LEAD), '--nb-t0', str(t0)],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('\\n'.join(r.stdout.splitlines()[-60:]), flush=True)
    if r.returncode != 0:
        raise RuntimeError(f'c3_kaggle.py exit {r.returncode}')


try:
    _c3edit()
except Exception:
    import traceback
    traceback.print_exc()
    print('[c3edit] FAILED -> submission unchanged')
'''


def src(c):
    return "".join(c["source"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--at", type=int, default=3)
    ap.add_argument("--min-lead", type=float, default=-1e9)
    a = ap.parse_args()
    assert a.at >= 3 and 1 <= a.k <= 23, "ranks 1 and 2 are never touched"
    nb = json.loads(Path(a.base).read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert not any(MARK in src(c) for c in cells), "the base already has the class-3 cell"
    idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and APEX in src(c)]
    assert len(idx) == 1, f"APEX cell: {len(idx)} cells match"
    code = {f: (REPO / "cluster" / f).read_text(encoding="utf-8") for f in FILES}
    blob = base64.b64encode(zlib.compress(json.dumps(code).encode(), 9)).decode()
    text = CELL % dict(mark=MARK, k=a.k, at=a.at, last=a.at + a.k - 1, lead=a.min_lead, blob=blob)
    compile(text, "c3edit_cell", "exec")
    cells.insert(idx[0] + 1, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": text.splitlines(True)})
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": NOTE.splitlines(True)})
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: class-3 cell after cell {idx[0]} (APEX); k {a.k} from rank {a.at}; code {len(blob):,} characters; {len(cells)} cells")


if __name__ == "__main__":
    main()
