"""casmi26.v29: fiora_fuse.py of the public notebook "Forensics Lab V10: Tri-Forward In-Silico Apex" (Apache-2.0), copied verbatim.

Notebook-side glue for FIORA OS v1.0.0 re-scorer (pure python; no torch / rdkit import).

Usage:
    from fiora_fuse import run_fiora
    fio = run_fiora(FIORA_PKG, query_parquet, cands_dict, workdir='/kaggle/working/fiora_work', budget_s=1800)
"""
import os, sys, json, math, time, subprocess, glob

__all__ = ['run_fiora']

def run_fiora(pkg_dir, query_parquet, cands_dict, workdir='/tmp/fiora_work',
              budget_s=1800.0, python=None, grace_s=180.0, log=print):
    """Run fiora_runner.py as a subprocess; returns {mid: {smiles: score | None}} ({} on failure).
    Never raises."""
    t0 = time.time()
    try:
        os.makedirs(workdir, exist_ok=True)
        fcands = os.path.join(workdir, 'fiora_cands.json')
        fout = os.path.join(workdir, 'fiora_out.json')
        for f in (fout, fout + '.meta.json', fout + '.details.json', fout + '.failure.json'):
            if os.path.exists(f):
                try: os.remove(f)
                except Exception: pass
        with open(fcands, 'w') as f:
            json.dump({str(k): list(v) for k, v in cands_dict.items()}, f)

        runner = glob.glob(os.path.join(pkg_dir, '**', 'fiora_runner.py'), recursive=True)
        if not runner:
            runner = glob.glob('/kaggle/input/**/casmi26-fiora-os-v1/**/fiora_runner.py', recursive=True)
        if not runner:
            if log: log('FIORA runner not found in', pkg_dir)
            return {}
        runner_path = runner[0]
        scorer_dir = os.path.dirname(runner_path)
        
        env = os.environ.copy()
        cur_pp = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = scorer_dir + (':' + cur_pp if cur_pp else '')

        cmd = [python or sys.executable, runner_path, query_parquet, fcands, fout, str(float(budget_s))]
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                               timeout=budget_s + grace_s if budget_s > 0 else None)
            tail = r.stdout[-3000:]
        except subprocess.TimeoutExpired as e:
            tail = f'TIMEOUT after {time.time() - t0:.0f}s ' + str(e.stdout or '')[-2000:]
        if log:
            log(tail)
        out = json.load(open(fout)) if os.path.exists(fout) else {}
        if log and os.path.exists(fout + '.meta.json'):
            m = json.load(open(fout + '.meta.json'))
            log('FIORA stats:', {k: m.get(k) for k in ('finished_molecules', 'predictions', 'valid_scores', 'seconds')})
        return out
    except Exception as e:
        if log:
            log(f'run_fiora failed: {e!r}')
        return {}
