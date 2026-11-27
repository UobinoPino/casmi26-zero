"""ModiFinder (Wang lab, JASMS 2024; pip modifinder) on the (query, analog) pairs of cluster/c3.py mfpairs: per atom of
the analog, the probability that the query's modification sits there. Runs in its own environment (modifinder 1.5
imports `from rdkit.Chem import *`, which RDKit >= 2025.9 breaks: rdkit 2025.3.6 there). One process per pair, 60 s
each at most.
    python c3_mf.py --pairs mfpairs.parquet --out mf.parquet [--procs 16]
"""
import argparse
import signal
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ARGS = {"mz_tolerance": 0.01, "ppm_tolerance": 40, "ratio_to_base_peak": 0.01, "normalize_peaks": True}


def _adduct(a):
    a = str(a).strip()
    if a.startswith("[") and "]" in a:
        a = a[1:a.index("]")]
    return a or "M+H"


def _alarm(*_):
    raise TimeoutError("ModiFinder took more than the limit")


def _one(r):
    from modifinder import Compound, ModiFinder
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(60)
    try:
        known = Compound({"id": f"a_{r['akey']}", "Smiles": r["asmiles"], "Precursor_MZ": str(r["a_prec"]), "Charge": "1",
                          "Adduct": _adduct(r["a_adduct"]), "ms_level": "2",
                          "peaks": [[float(m), float(i)] for m, i in zip(r["a_mz"], r["a_int"])]}, **ARGS)
        unk = Compound({"id": f"q_{r['mol']}", "Precursor_MZ": str(r["q_prec"]), "Charge": "1", "Adduct": _adduct(r["q_adduct"]),
                        "ms_level": "2", "peaks": [[float(m), float(i)] for m, i in zip(r["q_mz"], r["q_int"])]}, **ARGS)
        p = np.asarray(ModiFinder(known, unk, **ARGS).generate_probabilities(), float)
        ok = bool(len(p) and np.isfinite(p).all() and p.sum() > 0)
        return dict(mol=r["mol"], akey=r["akey"], ok=ok, probs=p.tolist(), err="", sec=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return dict(mol=r["mol"], akey=r["akey"], ok=False, probs=[], err=repr(e)[:300], sec=time.time() - t0)
    finally:
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    d = pd.read_parquet(a.pairs)
    rows = d.to_dict("records")
    t0 = time.time()
    with Pool(a.procs, maxtasksperchild=50) as p:
        out = p.map(_one, rows, chunksize=1)
    o = pd.DataFrame(out)
    o.to_parquet(a.out, index=False)
    print(f"[mf] {len(o)} pairs in {time.time() - t0:.0f} s: ok {int(o.ok.sum())}, median {o.sec.median():.1f} s per pair; "
          f"errors {o[~o.ok].err.str[:80].value_counts().head(5).to_dict()}", flush=True)


if __name__ == "__main__":
    main()
