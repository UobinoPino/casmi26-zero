"""The 0.492 notebook + the 67M-library probe for class 3, nothing else changed: one cell right after the notebook's
last answer-changing cell (APEX). It runs cluster/c3_np67_kaggle.py: our fingerprint model's logits of every test
molecule, the 67M natural-product-like library's structures with the formula of the molecule's first candidate
(dataset robertomanea/casmi26-np67, built by cluster/c3_np67idx.sh), ranked by the fingerprint score; the first K that
are not listed yet go to ranks AT .. AT+K-1 (default: one structure at rank 3). Ranks 1 and 2 are never touched, and
a failure leaves the 0.492's submission as it is.

The cell carries its own code (compressed), written over the copy in robertomanea/casmi26-kp's code.tar; that dataset
gives the fingerprint model (fp_full-360m.pt), its code (fpcode.tar) and the casmi26 package.
Every anchor must occur exactly once, so a changed notebook fails here instead of on Kaggle.
    python scripts/nb_c3np67.py --base experiments/kaggle/nb/base_0492.ipynb --out NB [--k 1] [--at 3] [--max-n N] [--min-lead X]
    python scripts/nb_c3np67.py --cell-out CELL.py ...     the cell alone, to append after another probe's cell
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MARK = "# ===== class-3 probe: the 67M library"
APEX = "_apex_extlib_overlay()\nexcept"
FILES = ["c3.py", "c3_kaggle.py", "c3_np67_kaggle.py", "kp_kaggle.py"]
NOTE = ("# CASMI26 · the 0.492 notebook + the 67M natural-product-like library from rank 3\n\n"
        "Only change against the 0.492: after its last step, the structures of a public library of 67M natural-product-like "
        "molecules (Tay et al. 2023) that have the formula of each molecule's first candidate are ranked by our fingerprint "
        "model, and the first few not yet listed go in from rank 3 down. Ranks 1 and 2 never change.")

CELL = '''%(mark)s, its best same-formula structures from rank %(at)d down (scripts/nb_c3np67.py)
# Our fingerprint model + the library's structures of the first candidate's formula -> ranks %(at)d..%(last)d. Ranks above
# %(at)d never change; any failure, or no time left, leaves submission.csv exactly as the steps above wrote it.
N67_K, N67_AT, N67_MAX_N, N67_MIN_LEAD, N67_COMMIT_LIMIT, N67_LAST_START_H = %(k)d, %(at)d, %(max_n)d, %(lead)r, %(climit)d, 7.5
_N67_CODE = %(blob)r


def _c3np67():
    import base64, glob, json, os, shutil, subprocess, sys, tarfile, time, zlib
    t0 = float(globals().get('NB_T0', 0.0))
    if t0 and (time.time() - t0) > N67_LAST_START_H * 3600:
        print(f'[c3np67] {(time.time() - t0) / 3600:.2f} h used: not started, submission unchanged'); return
    m = sorted(glob.glob('/kaggle/input/**/kp_manifest.json', recursive=True), key=len)
    assert m, 'robertomanea/casmi26-kp is not among the inputs'
    ix = sorted(glob.glob('/kaggle/input/**/np67_index.parquet', recursive=True), key=len)
    assert ix, 'robertomanea/casmi26-np67 is not among the inputs'
    ds = os.path.dirname(m[0])
    dst = {'code': '/kaggle/working/n67code', 'fpcode': '/kaggle/working/n67fp'}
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
    for name, text in json.loads(zlib.decompress(base64.b64decode(_N67_CODE)).decode()).items():
        with open(os.path.join(dst['code'], name), 'w', encoding='utf-8') as fo:
            fo.write(text)
    env = dict(os.environ, PYTHONPATH=dst['code'] + ':' + os.environ.get('PYTHONPATH', ''), PYTHONUNBUFFERED='1')
    r = subprocess.run([sys.executable, os.path.join(dst['code'], 'c3_np67_kaggle.py'), '--dataset', ds, '--fpcode', dst['fpcode'],
                        '--index', ix[0], '--k', str(N67_K), '--at', str(N67_AT), '--max-n', str(N67_MAX_N),
                        '--min-lead', str(N67_MIN_LEAD), '--commit-limit', str(N67_COMMIT_LIMIT), '--nb-t0', str(t0)],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('\\n'.join(r.stdout.splitlines()[-60:]), flush=True)
    if r.returncode != 0:
        raise RuntimeError(f'c3_np67_kaggle.py exit {r.returncode}')


try:
    _c3np67()
except Exception:
    import traceback
    traceback.print_exc()
    print('[c3np67] FAILED -> submission unchanged')
'''


def src(c):
    return "".join(c["source"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--cell-out", default="", help="write the cell alone (a .py file for APPEND_CELL), no notebook")
    ap.add_argument("--commit-limit", type=int, default=40, help="molecules of the commit run (0: all; the smoke commit has 12 real lists)")
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--at", type=int, default=3)
    ap.add_argument("--min-lead", type=float, default=-1e9); ap.add_argument("--max-n", type=int, default=0)
    a = ap.parse_args()
    assert a.at >= 3 and 1 <= a.k <= 23, "ranks 1 and 2 are never touched"
    code = {f: (REPO / "cluster" / f).read_text(encoding="utf-8") for f in FILES}
    blob = base64.b64encode(zlib.compress(json.dumps(code).encode(), 9)).decode()
    text = CELL % dict(mark=MARK, k=a.k, at=a.at, last=a.at + a.k - 1, lead=a.min_lead, max_n=a.max_n, climit=a.commit_limit, blob=blob)
    compile(text, "c3np67_cell", "exec")
    if a.cell_out:
        Path(a.cell_out).write_text(text, encoding="utf-8")
        print(f"{a.cell_out}: the 67M-library cell alone; k {a.k} from rank {a.at}; code {len(blob):,} characters")
        return
    assert a.base and a.out, "--base and --out, or --cell-out"
    nb = json.loads(Path(a.base).read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert not any(MARK in src(c) for c in cells), "the base already has the 67M cell"
    idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and APEX in src(c)]
    assert len(idx) == 1, f"APEX cell: {len(idx)} cells match"
    cells.insert(idx[0] + 1, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": text.splitlines(True)})
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": NOTE.splitlines(True)})
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: 67M-library cell after cell {idx[0]} (APEX); k {a.k} from rank {a.at}; code {len(blob):,} characters; {len(cells)} cells")


if __name__ == "__main__":
    main()
