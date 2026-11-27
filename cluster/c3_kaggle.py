"""Class-3 board probe: structure editing on the hidden test, its first products inserted from rank 3 down.

Runs after everything else in a notebook, on the submission.csv that notebook wrote:
  queries  test.parquet -> queries.parquet (the commit run keeps --commit-limit molecules: a check of the log)
  fp       fingerprint logits of every test molecule: our retrained model (casmi26-kp's fp_full-360m.pt), exactly
           as offline (kp_kaggle.fp_logits)
  hits     each molecule's best library analogs among the training spectra (kp.py library --hits-out)
  insert   c3.py edit-insert: the analogs edited to the query's mass, the products ranked by fingerprint + site, the
           first --k of each molecule put at ranks --at .. --at+k-1; what stood there moves down
Ranks above --at are never touched (checked here again, on the files), and any failure leaves submission.csv as it
was: the probe can only add what the insertion adds.
    python c3_kaggle.py --dataset <casmi26-kp> --fpcode <dir with the casmi package> [--sub /kaggle/working/submission.csv]
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
T0 = time.time()
QCOLS = ["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode",
         "collision_energy_ev", "instrument_type", "collision_energy_orig", "collision_energy_orig_units"]


def log(*a):
    print(f"[c3edit {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def find(roots, pattern, prefer=""):
    hits = [h for r in roots for h in glob.glob(os.path.join(r, "**", pattern), recursive=True)]
    hits = sorted(hits, key=lambda p: (prefer not in p, len(p)))
    return hits[0] if hits else None


def check(before, after, at):
    """the contract, on the two files: same molecules and order, 1..25 structures, nothing above rank `at` changed."""
    b = pd.read_csv(before, dtype=str, keep_default_na=False); n = pd.read_csv(after, dtype=str, keep_default_na=False)
    assert list(b.molecule_id) == list(n.molecule_id), "molecules or their order changed"
    changed = 0
    for m, s0, s1 in zip(b.molecule_id, b.smiles, n.smiles):
        if s0 == s1:
            continue
        changed += 1
        l0, l1 = [x for x in s0.split(";") if x and x != "C"], [x for x in s1.split(";") if x]
        assert 1 <= len(l1) <= 25, f"{m}: {len(l1)} structures"
        assert l1[: min(len(l0), at - 1)] == l0[: at - 1], f"{m}: a rank above {at} changed"
        assert len(set(l1)) == len(l1), f"{m}: a structure listed twice"
    return changed, len(b)


def run(a):
    roots = [r for r in a.input.split(":") if r]
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    sub = Path(a.sub)
    assert sub.is_file(), f"no {sub}"
    ds = Path(a.dataset)
    test = a.test or find(roots, "test.parquet", "enveda")
    train = os.path.join(os.path.dirname(test), "train.parquet")
    pool = find(roots, "pool_meta.parquet", "casmi26-v2-pool")
    bits = os.path.join(os.path.dirname(pool), "fp_bits.npy") if pool else None
    assert bits and os.path.isfile(bits), "fp_bits.npy (the first pool's folder) not found among the inputs"
    assert (ds / "fp_full-360m.pt").is_file() and (ds / "train_keys.parquet").is_file(), f"{ds}: fp_full-360m.pt / train_keys.parquet missing"
    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    log(f"test {test} | pool bits {bits} | dataset {ds} | {'scoring rerun' if rerun else 'commit run'}")
    env = dict(os.environ, PYTHONPATH=f"{HERE}:{os.environ.get('PYTHONPATH', '')}", PYTHONUNBUFFERED="1")
    P = str(max(1, os.cpu_count() or 4))

    q = W / "queries.parquet"
    if not q.is_file():
        te = pd.read_parquet(test)
        te["molecule_id"] = te.molecule_id.astype(str)
        ids = pd.read_csv(sub, dtype=str).molecule_id.astype(str)
        te = te[te.molecule_id.isin(set(ids))]
        if not rerun and a.commit_limit:
            te = te[te.molecule_id.isin(sorted(te.molecule_id.unique())[: a.commit_limit])]
        te[[c for c in QCOLS if c in te.columns]].to_parquet(q, index=False)
        log(f"queries: {te.molecule_id.nunique()} molecules, {len(te)} spectra")
    if not (W / "fp.npz").is_file():
        sys.path.insert(0, str(HERE))
        import kp_kaggle
        kp_kaggle.fp_logits(q, a.fpcode, [ds / "fp_full-360m.pt"], W / "fp")

    def sh(*args):
        t = time.time()
        r = subprocess.run([sys.executable, *map(str, args)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print("\n".join(r.stdout.splitlines()[-12:]), flush=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], flush=True)
            raise RuntimeError(f"{Path(args[0]).name} {args[1]} failed")
        log(f"{Path(args[0]).name} {args[1]}: {time.time() - t:.0f} s")
    if not (W / "hits.parquet").is_file():
        sh(HERE / "kp.py", "library", "--train", train, "--queries", q, "--hits-out", W / "hits.parquet",
           "--assignment", ds / "train_keys.parquet", "--procs", P)
    out = W / "submission_c3edit.csv"
    left = max(5.0, (a.deadline_h * 3600 - (time.time() - a.nb_t0)) / 60 - 5) if a.nb_t0 else 0.0
    sh(HERE / "c3.py", "edit-insert", "--queries", q, "--hits", W / "hits.parquet", "--fp-npz", W / "fp.npz", "--fp-csv", W / "fp.csv",
       "--code", a.fpcode, "--bits", bits, "--sub-in", sub, "--sub-out", out, "--k", a.k, "--at", a.at, "--w-site", a.w_site,
       "--w-sim", a.w_sim, "--min-lead", a.min_lead, "--procs", P, "--minutes", f"{left:.1f}")
    changed, n = check(sub, out, a.at)
    shutil.copy(sub, sub.with_name("submission_pre_c3edit.csv"))
    tmp = sub.with_name("submission.c3edit.tmp.csv")
    shutil.copy(out, tmp)
    os.replace(tmp, sub)
    log(f"C3EDIT DONE: {changed} of {n} lists changed from rank {a.at} down (k {a.k}); ranks 1..{a.at - 1} identical in all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="the casmi26-kp dataset folder (fp_full-360m.pt, train_keys.parquet)")
    ap.add_argument("--fpcode", required=True, help="the folder holding the fingerprint model's casmi package")
    ap.add_argument("--sub", default="/kaggle/working/submission.csv")
    ap.add_argument("--work", default="/kaggle/working/c3edit")
    ap.add_argument("--input", default="/kaggle/input"); ap.add_argument("--test", default="")
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--at", type=int, default=3)
    ap.add_argument("--w-site", type=float, default=0.5); ap.add_argument("--w-sim", type=float, default=0.0)
    ap.add_argument("--min-lead", type=float, default=-1e9)
    ap.add_argument("--commit-limit", type=int, default=40)
    ap.add_argument("--nb-t0", type=float, default=0.0, help="the notebook's start (unix time): the editing stops before --deadline-h")
    ap.add_argument("--deadline-h", type=float, default=8.6)
    a = ap.parse_args()
    assert a.at >= 3, "the probe never touches ranks 1 and 2"
    run(a)


if __name__ == "__main__":
    main()
