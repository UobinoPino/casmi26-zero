"""The cell that brings the fine-tuned decoder (BART) to a notebook: appended after the notebook's last cell
(APPEND_CELL of scripts/adopt_file.sh) or put before one of its cells (INSERT_CELL of scripts/ship_base0509.sh: before
the learned re-ranker of ranks 3-25, which then orders the decoder's structures with the pipeline's own). It works on
the submission.csv it finds when it runs. In a fast commit (the notebook defines PIPELINE_DONE and it is false: the
answer file is a placeholder that the other cells leave alone) it runs on a copy and the file is not touched.
It runs cluster/c3_bart_kaggle.py: our fingerprint model's logits of every test
molecule, candidate formulas from the precursor mass, beam search with the checkpoints of robertomanea/casmi26-bart
(cluster/c3_bart_pack.sh), and the decoder's structures from rank AT down. Ranks 1 and 2 are never touched, and a
failure, or no time left, leaves the submission as it is.

The cell carries its own code (compressed), written over the copy in robertomanea/casmi26-kp's code.tar; that dataset
gives the fingerprint model (fp_full-360m.pt) and its code (fpcode.tar).
    python scripts/nb_c3bart.py --cell-out CELL.py [--mode inter|dec|push] [--k 11] [--at 3] [--formulas 4] [--n-ckpt 0]
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MARK = "# ===== class-3 probe: the decoder (BART)"
FILES = ["c3_bart.py", "c3_bart_kaggle.py", "c3_kaggle.py", "kp_kaggle.py"]

CELL = '''%(mark)s, its structures from rank %(at)d down (scripts/nb_c3bart.py)
# Our fingerprint model -> a BART decoder fine-tuned on predicted fingerprints -> structures with the precursor's mass,
# ordered by the decoder's score; mode %(mode)s, up to %(k)d per molecule. Ranks above %(at)d never change; any failure, or no
# time left, leaves submission.csv exactly as the steps above wrote it.
B3_AT, B3_K, B3_MODE, B3_FORMULAS, B3_NCKPT, B3_COMMIT_LIMIT = %(at)d, %(k)d, %(mode)r, %(formulas)d, %(nckpt)d, %(climit)d
B3_LAST_START_H, B3_DEADLINE_H, B3_MAX_MIN = %(last)r, %(deadline)r, %(maxmin)r
_B3_CODE = %(blob)r


def _c3bart():
    import base64, glob, json, os, shutil, subprocess, sys, tarfile, time, zlib
    t0 = float(globals().get('NB_T0', 0.0))
    if t0 and (time.time() - t0) > B3_LAST_START_H * 3600:
        print(f'[c3bart] {(time.time() - t0) / 3600:.2f} h used: not started, submission unchanged'); return
    m = sorted(glob.glob('/kaggle/input/**/kp_manifest.json', recursive=True), key=len)
    assert m, 'robertomanea/casmi26-kp is not among the inputs'
    b = sorted(glob.glob('/kaggle/input/**/bart_manifest.json', recursive=True), key=len)
    assert b, 'robertomanea/casmi26-bart is not among the inputs'
    ds, bart = os.path.dirname(m[0]), os.path.dirname(b[0])
    dst = {'code': '/tmp/b3code', 'fpcode': '/tmp/b3fp'}      # not in /kaggle/working: hundreds of files there cut the output download short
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
    for name, text in json.loads(zlib.decompress(base64.b64decode(_B3_CODE)).decode()).items():
        with open(os.path.join(dst['code'], name), 'w', encoding='utf-8') as fo:
            fo.write(text)
    env = dict(os.environ, PYTHONPATH=dst['code'] + ':' + os.environ.get('PYTHONPATH', ''), PYTHONUNBUFFERED='1')
    sub = '/kaggle/working/submission.csv'
    if 'PIPELINE_DONE' in globals() and not globals()['PIPELINE_DONE'] and not os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
        os.makedirs('/tmp/c3bart_dry', exist_ok=True)          # fast commit: the placeholder file stays as the notebook wrote it
        sub = shutil.copy(sub, '/tmp/c3bart_dry/submission.csv')
        print('[c3bart] fast commit (no pipeline answer): dry run on a copy, submission.csv unchanged', flush=True)
    r = subprocess.run([sys.executable, os.path.join(dst['code'], 'c3_bart_kaggle.py'), '--dataset', ds, '--fpcode', dst['fpcode'],
                        '--bart', bart, '--at', str(B3_AT), '--k', str(B3_K), '--mode', B3_MODE, '--formulas', str(B3_FORMULAS),
                        '--n-ckpt', str(B3_NCKPT), '--commit-limit', str(B3_COMMIT_LIMIT), '--nb-t0', str(t0),
                        '--deadline-h', str(B3_DEADLINE_H), '--max-minutes', str(B3_MAX_MIN), '--work', '/tmp/c3bart', '--sub', sub],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('\\n'.join(r.stdout.splitlines()[-80:]), flush=True)
    try:                                           # two small files among the outputs: what the cell did, also when the kernel's log is not downloaded
        with open('/kaggle/working/c3bart.log', 'w', encoding='utf-8') as fo:
            fo.write(r.stdout[-200000:])
        if os.path.isfile('/tmp/c3bart/c3bart_audit.parquet'):
            shutil.copy('/tmp/c3bart/c3bart_audit.parquet', '/kaggle/working/c3bart_audit.parquet')
    except Exception as e:
        print('[c3bart] log copy failed:', e)
    if r.returncode != 0:
        raise RuntimeError(f'c3_bart_kaggle.py exit {r.returncode}')


try:
    _c3bart()
except Exception:
    import traceback
    traceback.print_exc()
    print('[c3bart] FAILED -> submission unchanged')
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-out", required=True, help="the cell as a .py file, for APPEND_CELL")
    ap.add_argument("--mode", default="inter", choices=["inter", "dec", "push"])
    ap.add_argument("--k", type=int, default=11); ap.add_argument("--at", type=int, default=3)
    ap.add_argument("--formulas", type=int, default=4); ap.add_argument("--n-ckpt", type=int, default=0, help="0: every checkpoint of the dataset")
    ap.add_argument("--commit-limit", type=int, default=0, help="molecules of the commit run (0: all)")
    ap.add_argument("--last-start-h", type=float, default=8.0); ap.add_argument("--deadline-h", type=float, default=8.6)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    a = ap.parse_args()
    assert a.at >= 3 and 1 <= a.k <= 23, "ranks 1 and 2 are never touched"
    code = {f: (REPO / "cluster" / f).read_text(encoding="utf-8") for f in FILES}
    blob = base64.b64encode(zlib.compress(json.dumps(code).encode(), 9)).decode()
    text = CELL % dict(mark=MARK, k=a.k, at=a.at, mode=a.mode, formulas=a.formulas, nckpt=a.n_ckpt, climit=a.commit_limit,
                       last=a.last_start_h, deadline=a.deadline_h, maxmin=a.max_minutes, blob=blob)
    compile(text, "c3bart_cell", "exec")
    Path(a.cell_out).write_text(text, encoding="utf-8")
    print(f"{a.cell_out}: the decoder cell; mode {a.mode}, k {a.k} from rank {a.at}, {a.formulas} formulas; code {len(blob):,} characters")


if __name__ == "__main__":
    main()
