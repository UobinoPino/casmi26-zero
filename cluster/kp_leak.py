"""Shortcuts the offline worlds may hand the KP ranker (signals true for the offline query molecules, absent on Kaggle).

  1  pool cap bypass: offline every answer is a training structure, and v4 keeps every training structure of the
     window; in the pool world the answer is then listed even when the fingerprint model ranks it past the cap of 400,
     where on Kaggle a non-training pool structure would be cut
  2  the answer in disguise: the best library analog is (almost) the answer itself under another key (salt, isotope
     label, mixture, registry duplicate), so the pool / PubChem worlds still carry a class-1 match
  3  "known molecule" sources: is the answer in PubChem / the second pool more often than the other candidates?
  python cluster/kp_leak.py --k K4 --queries Q
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", required=True); ap.add_argument("--queries", required=True)
    ap.add_argument("--pool-cap", type=int, default=400)
    a = ap.parse_args()
    K = Path(a.k)
    q = pd.read_parquet(a.queries, columns=["molecule_id", "role"]).drop_duplicates("molecule_id")
    role = dict(zip(q.molecule_id.astype(str), q.role))
    c = pd.read_parquet(K / "cands.parquet", columns=["mol", "key", "in_pool", "in_pool2", "in_pc", "src_train", "fp_score", "gen_pool"])
    c["mol"] = c.mol.astype(str); c["y"] = c.key == c.mol; c["role"] = c.mol.map(role)
    v2 = c[c.in_pool & ~c.in_pool2].copy()
    v2["prank"] = v2.groupby("mol").fp_score.rank(ascending=False, method="min")
    ans = v2[v2.y]
    print("== 1  the answer in the first pool, ranked by the fingerprint model among that pool's listed structures")
    t = ans.groupby("role").agg(molecules=("mol", "size"), past_cap=("prank", lambda r: float((r > a.pool_cap).mean())),
                                median_rank=("prank", "median"))
    print(t.round(3).to_string())
    print(f"(past_cap: listed in the pool world only because training structures skip the cap of {a.pool_cap})")
    dec = v2[~v2.y]
    print(f"other listed pool structures past the cap: training {float((dec.prank > a.pool_cap)[dec.src_train].mean()):.3f}, "
          f"not training {float((dec.prank > a.pool_cap)[~dec.src_train].mean()):.3f} (0 = only training structures and "
          f"the answer pass the cap)")

    print("\n== 2  the best library analog = the answer itself?")
    L = pd.read_parquet(K / "lib.parquet", columns=["mol", "key", "q_top", "ana_t1", "ana_tmax", "s_own"])
    L["mol"] = L.mol.astype(str)
    A = L[L.key == L.mol].drop_duplicates("mol").copy(); A["role"] = A.mol.map(role)
    for thr in (0.8, 0.9, 0.95, 0.99):
        s = A.assign(d=(A.ana_t1 >= thr) & (A.q_top >= 0.9)).groupby("role").d.mean()
        print(f"top analog Tanimoto to the answer >= {thr} and analog similarity >= 0.9: {s.round(3).to_dict()}")
    s = A.assign(d=(A.ana_t1 >= 0.95) & (A.q_top >= 0.9) & (A.s_own == 0)).groupby("role").d.mean()
    print(f"... among molecules WITHOUT own reference spectra (the pool / PubChem worlds' class 2): {s.round(3).to_dict()}")
    print(f"answer's top-analog Tanimoto 10/50/90 %: {np.quantile(A.ana_t1.fillna(0), [0.1, 0.5, 0.9]).round(2).tolist()} | "
          f"a random other candidate's: {np.quantile((lambda o: o.sample(min(200000, len(o)), random_state=0))(L[L.key != L.mol]).ana_t1.fillna(0), [0.1, 0.5, 0.9]).round(2).tolist()}")

    print("\n== 3  sources: share in PubChem and in the second pool, answer vs the other candidates (pool rows)")
    p = c[c.in_pool]
    print(p.groupby(["role", "y"])[["in_pc", "in_pool2", "src_train"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
