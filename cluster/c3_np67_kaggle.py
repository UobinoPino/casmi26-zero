"""Class-3 board probe: the 67M natural-product-like library as a candidate source on the hidden test.

Runs after everything else in a notebook, on the submission.csv that notebook wrote:
  queries  test.parquet -> queries.parquet (the commit run keeps --commit-limit molecules: a check of the log)
  fp       fingerprint logits of every test molecule: our retrained model (casmi26-kp's fp_full-360m.pt), exactly
           as offline (kp_kaggle.fp_logits)
  insert   c3.py np67-insert: the library's structures with the formula of the molecule's first listed structure
           (np67_index.parquet, built by cluster/c3_np67idx.sh), ranked by the fingerprint score; the first --k that
           are neither listed nor training structures go to ranks --at .. --at+k-1; what stood there moves down
Offline (cluster/c3_np67rank.sh, K3): the library holds 14 % of the class-3 answers and ranks 3 of those 5 first.
Ranks above --at are never touched (checked here again, on the files), and any failure leaves submission.csv as it
was.
    python c3_np67_kaggle.py --dataset <casmi26-kp> --fpcode <dir with the casmi package> --index np67_index.parquet
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c3_kaggle import QCOLS, check, find  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[c3np67 {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def run(a):
    roots = [r for r in a.input.split(":") if r]
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    sub = Path(a.sub)
    assert sub.is_file(), f"no {sub}"
    ds = Path(a.dataset)
    index = a.index or find(roots, "np67_index.parquet")
    assert index and os.path.isfile(index), "np67_index.parquet (robertomanea/casmi26-np67) not found among the inputs"
    test = a.test or find(roots, "test.parquet", "enveda")
    train = os.path.join(os.path.dirname(test), "train.parquet")
    pool = find(roots, "pool_meta.parquet", "casmi26-v2-pool")
    bits = os.path.join(os.path.dirname(pool), "fp_bits.npy") if pool else None
    assert bits and os.path.isfile(bits), "fp_bits.npy (the first pool's folder) not found among the inputs"
    assert (ds / "fp_full-360m.pt").is_file(), f"{ds}: fp_full-360m.pt missing"
    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    log(f"test {test} | index {index} ({os.path.getsize(index) / 1e9:.2f} GB) | dataset {ds} | {'scoring rerun' if rerun else 'commit run'}")
    try:                                        # the index answers on this machine: three common formulas
        import c3
        ix = c3._Idx(index)
        log("index check: " + ", ".join(f"{f} {len(ix.get(m, f, 0.003))}" for f, m in
                                        [("C6H12O6", 180.063388), ("C15H10O5", 270.052823), ("C16H18O9", 354.095082)]))
    except Exception as e:
        log(f"index check failed: {e!r}")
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
        import kp_kaggle
        kp_kaggle.fp_logits(q, a.fpcode, [ds / "fp_full-360m.pt"], W / "fp")
    out = W / "submission_c3np67.csv"
    left = max(5.0, (a.deadline_h * 3600 - (time.time() - a.nb_t0)) / 60 - 5) if a.nb_t0 else 0.0
    left = min(left, a.max_minutes) if left else a.max_minutes
    t = time.time()
    cmd = [sys.executable, HERE / "c3.py", "np67-insert", "--index", index, "--fp-npz", W / "fp.npz", "--fp-csv", W / "fp.csv",
           "--code", a.fpcode, "--bits", bits, "--sub-in", sub, "--sub-out", out, "--k", a.k, "--at", a.at, "--max-cands", a.max_cands,
           "--max-n", a.max_n, "--min-lead", a.min_lead, "--procs", P, "--minutes", f"{left:.1f}"]
    if os.path.isfile(train):
        cmd += ["--train", train]
    r = subprocess.run(list(map(str, cmd)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("\n".join(r.stdout.splitlines()[-12:]), flush=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], flush=True)
        raise RuntimeError("c3.py np67-insert failed")
    log(f"np67-insert: {time.time() - t:.0f} s")
    changed, n = check(sub, out, a.at)
    shutil.copy(sub, sub.with_name("submission_pre_c3np67.csv"))
    tmp = sub.with_name("submission.c3np67.tmp.csv")
    shutil.copy(out, tmp)
    os.replace(tmp, sub)
    log(f"C3NP67 DONE: {changed} of {n} lists changed from rank {a.at} down (k {a.k}); ranks 1..{a.at - 1} identical in all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="the casmi26-kp dataset folder (fp_full-360m.pt)")
    ap.add_argument("--fpcode", required=True, help="the folder holding the fingerprint model's casmi package")
    ap.add_argument("--index", default="", help="np67_index.parquet (default: found among the inputs)")
    ap.add_argument("--sub", default="/kaggle/working/submission.csv")
    ap.add_argument("--work", default="/kaggle/working/c3np67")
    ap.add_argument("--input", default="/kaggle/input"); ap.add_argument("--test", default="")
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--at", type=int, default=3)
    ap.add_argument("--max-cands", type=int, default=20000); ap.add_argument("--max-n", type=int, default=0)
    ap.add_argument("--min-lead", type=float, default=-1e9)
    ap.add_argument("--commit-limit", type=int, default=40)
    ap.add_argument("--nb-t0", type=float, default=0.0, help="the notebook's start (unix time): the scoring stops before --deadline-h")
    ap.add_argument("--deadline-h", type=float, default=8.6); ap.add_argument("--max-minutes", type=float, default=90.0)
    a = ap.parse_args()
    assert a.at >= 3, "the probe never touches ranks 1 and 2"
    run(a)


if __name__ == "__main__":
    main()
