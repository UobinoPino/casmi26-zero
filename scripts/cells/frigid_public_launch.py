# FRIGID_PUBLIC: trained public MIST + FRIGID, isolated on the second GPU.
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _frigid_public_wheels(folder):
    """Select one compatible wheel per distribution; never pass a wrong ABI to pip."""
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    ranks = {tag: i for i, tag in enumerate(sys_tags())}
    chosen = {}
    for path in sorted(Path(folder).glob("*.whl")):
        name, version, _, tags = parse_wheel_filename(path.name)
        matching = [ranks[tag] for tag in tags if tag in ranks]
        if not matching:
            continue
        score = (version, -min(matching))
        if name not in chosen or score > chosen[name][0]:
            chosen[name] = (score, path)
    if not chosen:
        raise RuntimeError(f"No compatible wheels for Python {sys.version.split()[0]} in {folder}")
    return [str(chosen[name][1]) for name in sorted(chosen)]


_FRIGID_PUBLIC_WATCHER = r'''
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
for key in ('root', 'assets', 'test', 'out', 'deadline', 'status'):
    ap.add_argument('--' + key, required=True)
a = ap.parse_args()
root, ds, status_path = Path(a.root), Path(a.assets), Path(a.status)
deadline = float(a.deadline)

def status(phase, **fields):
    entry = dict(phase=phase, time=time.time(), **fields)
    tmp = status_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(entry, indent=1))
    tmp.replace(status_path)
    print('FRIGID_PUBLIC_WATCH', json.dumps(entry), flush=True)

status('waiting_for_pipeline')
while not ((root / 'execution_receipt.json').is_file() and (root / 'submission.csv').is_file()):
    if time.time() >= deadline:
        status('failed', error='No pipeline export before FRIGID deadline')
        raise RuntimeError('No pipeline export before FRIGID deadline')
    time.sleep(10)
if time.time() >= deadline:
    raise RuntimeError('FRIGID deadline passed before formula preparation')
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from frigid_features import formula_budget

sub = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
te = pd.read_parquet(a.test, columns=['molecule_id', 'adduct', 'ionization_mode'])
positive = set()
supported = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+H3N+H]+',
             '[M+NH4]+', '[M]+', '[M-H4O2+H]+', '[M-2H2O+H]+'}
for r in te.itertuples(index=False):
    if str(r.adduct).replace(' ', '') in supported and not str(r.ionization_mode).lower().startswith('neg'):
        positive.add(str(r.molecule_id))
rows = []
excluded = {}
for mid, joined in zip(sub.molecule_id.astype(str), sub.smiles):
    candidates = [s for s in joined.split(';') if s]
    if len(candidates) < 2 or mid not in positive:
        excluded['no_candidates_or_positive_spectra'] = excluded.get('no_candidates_or_positive_spectra', 0) + 1
        continue
    mol = Chem.MolFromSmiles(candidates[0])
    formula = CalcMolFormula(mol) if mol is not None else ''
    reason = formula_budget(formula)['reason']
    if reason:
        excluded[reason] = excluded.get(reason, 0) + 1
        continue
    rows.append((mid, formula))
formulas = root / 'frigid_public_formulas.tsv'
pd.DataFrame(rows, columns=['molecule_id', 'formula']).to_csv(formulas, sep='\t', index=False)
if not rows:
    status('no_eligible', eligible_molecules=0, child_returncode=0, excluded=excluded)
    sys.exit(0)
status('running', eligible_molecules=len(rows), excluded=excluded)
cmd = [sys.executable, str(ds / 'frigid_public_runner.py'), '--assets', str(ds), '--test', a.test,
       '--formulas', str(formulas), '--out', a.out, '--deadline', str(deadline)]
rc = subprocess.run(cmd).returncode
status('finished', eligible_molecules=len(rows), child_returncode=rc, excluded=excluded)
sys.exit(rc)
'''


def launch_frigid_public(root, nb_t0, is_rerun, competition):
    root = Path(root)
    devices = subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True, text=True)
    if sum(line.startswith("GPU ") for line in devices.stdout.splitlines()) < 2:
        raise RuntimeError("Trained-public FRIGID requires the second GPU; two GPUs are required")
    manifests = sorted(Path("/kaggle/input").rglob("frigid_public_manifest.json"), key=lambda p: (len(str(p)), str(p)))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one trained-public FRIGID manifest, found {len(manifests)}")
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("kind") != "trained-public":
        raise RuntimeError("Refusing FRIGID assets without kind='trained-public' (demo assets are not trained models)")
    ds = manifest_path.parent
    for name in ("DLM.ckpt", "mist_canopus_aug.ckpt", "frigid_public_runner.py", "frigid_features.py"):
        if not (ds / name).is_file() or not (ds / name).stat().st_size:
            raise FileNotFoundError(f"Missing/nonempty trained-public FRIGID input: {ds / name}")
    for name in ("frigid_src/dlm", "frigid_src/mist", "hf_cache", "wheels312"):
        if not (ds / name).is_dir():
            raise FileNotFoundError(f"Missing trained-public FRIGID directory: {ds / name}")
    site, cache = root / "frigid_public_site", root / "frigid_public_hf_cache"
    wheels = _frigid_public_wheels(ds / "wheels312")
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", "--upgrade",
           "--target", str(site), *wheels]
    installed = subprocess.run(cmd, capture_output=True, text=True)
    if installed.returncode:
        print(installed.stdout, installed.stderr, flush=True)
        raise RuntimeError(f"FRIGID isolated dependency installation failed ({installed.returncode})")
    # FRIGID's own env/fix_safe_imports.sh: safe-mol's package init imports its trainer, which needs names that
    # transformers 4.56 no longer has; FRIGID only uses the converter (and safe.tokenizer, imported directly).
    safe_init = site / "safe" / "__init__.py"
    if not safe_init.is_file():
        raise FileNotFoundError(f"safe-mol was not installed into {site}")
    safe_init.write_text("from .converter import SAFEConverter, decode, encode\nfrom . import utils\n", encoding="utf-8")
    shutil.copytree(ds / "hf_cache", cache, dirs_exist_ok=True)
    test = Path(competition) / "test.parquet"
    if not test.is_file():
        raise FileNotFoundError(f"Competition spectra not found: {test}")
    out, log = root / "frigid_public.jsonl", root / "frigid_public.log"
    status = root / "frigid_public_watch_status.json"
    if out.exists() or status.exists():
        raise RuntimeError("Stale FRIGID outputs found; use a fresh notebook session")
    watcher = root / "frigid_public_watch.py"
    watcher.write_text(_FRIGID_PUBLIC_WATCHER, encoding="utf-8")
    deadline = float(nb_t0) + (8.2 if is_rerun else 0.75) * 3600
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
               HF_HUB_CACHE=str(cache), HF_HOME=str(cache.parent),
               PYTHONPATH=os.pathsep.join((str(site), str(ds / "frigid_src"), str(ds))))
    with log.open("w") as handle:
        proc = subprocess.Popen([sys.executable, str(watcher), "--root", str(root), "--assets", str(ds),
                                 "--test", str(test), "--out", str(out), "--deadline", str(deadline),
                                 "--status", str(status)], env=env, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print("FRIGID_PUBLIC_STARTED", json.dumps(dict(pid=proc.pid, assets=str(ds), kind=manifest["kind"],
          wheels=len(wheels), deadline=deadline, smoke=not is_rerun)), flush=True)
    return dict(proc=proc, out=out, log=log, status=status, deadline=deadline, root=root)


if __name__ == "__main__":
    FRIGID_PUBLIC = launch_frigid_public(ROOT, NB_T0, IS_RERUN, COMP)
