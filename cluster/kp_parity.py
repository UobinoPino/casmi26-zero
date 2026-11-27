"""Parity test: the Kaggle code path (cluster/kp_kaggle.py, run on an offline competition folder built from split-K3
query molecules) against the offline path the rankers were trained on (kp-v3 files), on the SAME molecules with the
SAME rankers. Three answers:
  1 MRR@25 of each Kaggle-path version on molecules whose answers we know (no submission needed)
  2 MRR@25 of the offline path on those molecules (the answer as found: no world manipulation)
  3 feature by feature: do the two paths list the same candidates and give them the same values?
If 1 is far below 2, the Kaggle path differs from what the rankers learned (a bug); 3 says where. If 1 = 2 and both are
high, the board gap comes from the hidden molecules being unlike the offline ones.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kp_kaggle  # noqa: E402
from casmi26.metric import metric_key  # noqa: E402

FEATS = {"cands": ["fp_score", "tta_cos", "tta2_cos", "ttb2_cos", "ana_g", "pop_lsid", "pop_lsynonyms", "np_score", "ppm",
                   "pc_window", "pool_window", "qmass"],
         "lib": ["lib_self", "ana1", "q_top", "n_hits"], "frag": ["fr_int", "fr_strict"], "fx": ["fx_frac"],
         "scorer_k3": ["sc_score", "sc_cos"]}


def rr(lst, ans):
    for i, s in enumerate(lst[:25], 1):
        if metric_key(s) == ans:
            return 1.0 / i
    return 0.0


def table(name, per):
    d = pd.DataFrame(per)
    t = d.groupby("role").agg(molecules=("rr", "size"), mrr=("rr", "mean"), first=("rr", lambda v: float((v == 1).mean())),
                              listed=("rr", lambda v: float((v > 0).mean())))
    print(f"\n{name}\n{t.round(4).to_string()}\n  all: MRR {d.rr.mean():.4f}, first {float((d.rr == 1).mean()):.4f}", flush=True)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True); ap.add_argument("--kaggle", required=True, help="kp_kaggle.py --work folder")
    ap.add_argument("--variants", required=True); ap.add_argument("--offline", required=True, help="the kp-v3 folder")
    ap.add_argument("--dataset", required=True, help="the casmi26-kp dataset folder (rankers)")
    a = ap.parse_args()
    t = pd.read_csv(a.truth, dtype=str)
    key_of, role_of = dict(zip(t.molecule_id, t.metric_key)), dict(zip(t.molecule_id, t.role))
    D, Kk, Ko = Path(a.dataset), Path(a.kaggle), Path(a.offline)

    # 1 the Kaggle path's four files
    for f in sorted(Path(a.variants).glob("submission_*.csv")):
        s = pd.read_csv(f, dtype=str)
        s = s[s.molecule_id.isin(key_of)]
        table(f"KAGGLE PATH {f.stem}", [dict(role=role_of[m], rr=rr(x.split(";"), key_of[m])) for m, x in zip(s.molecule_id, s.smiles)])

    # 2 the offline path, same rankers, the same molecules (mol = the answer's metric key)
    keys = set(key_of.values())
    tmp = Kk.parent / "offline_subset"; tmp.mkdir(exist_ok=True)
    names = {"cands": "cands", "lib": "lib", "frag": "frag", "fx": "fx", "scorer_k3": "scorer_k3", "fwd_ice": "fwd_ice2", "fwd_gl": "fwd_gl2"}
    for new, old in names.items():
        p = Ko / f"{old}.parquet"
        if p.is_file():
            x = pd.read_parquet(p)
            x[x.mol.isin(keys)].to_parquet(tmp / f"{new}.parquet", index=False)
    f1 = [tmp / f"{n}.parquet" for n in ("lib", "frag", "fx", "scorer_k3")]
    f2 = f1 + [tmp / "fwd_ice.parquet", tmp / "fwd_gl.parquet"]
    role_k = {key_of[m]: role_of[m] for m in key_of}
    for v in ("pop", "nopop"):
        s1 = kp_kaggle.stage1(tmp, f1, D / f"rank_s1_{v}.json")
        X, lists, first = kp_kaggle.final_lists(tmp, f2, s1, D / f"rank_s2_{v}.json")
        table(f"OFFLINE PATH {v} (same rankers; as found, no world forcing)",
              [dict(role=role_k[k], rr=rr(lists.get(k, []), k)) for k in keys])

    # 3 the candidates and their features, path by path
    kc = pd.read_parquet(Kk / "cands.parquet")
    kc["mol"] = kc.mol.map(key_of)
    oc = pd.read_parquet(tmp / "cands.parquet")
    oc = oc[oc.gen_pool.astype(bool) | (oc.gen_pc.astype(bool) & oc.in_pc.astype(bool))]
    kc = kc[kc.gen_pool.astype(bool) | (kc.gen_pc.astype(bool) & kc.in_pc.astype(bool))]
    print("\nCANDIDATES per molecule: kaggle path median", int(kc.groupby("mol").size().median()), "| offline median",
          int(oc.groupby("mol").size().median()))
    m = kc.merge(oc, on=["mol", "key"], suffixes=("_k", "_o"))
    print(f"shared candidates: {len(m)} = {len(m) / len(oc):.3f} of offline, {len(m) / len(kc):.3f} of kaggle")
    print(f"answer listed: kaggle {kc[kc.key == kc.mol].mol.nunique() / len(keys):.3f}, offline {oc[oc.key == oc.mol].mol.nunique() / len(keys):.3f}")
    rows = []
    for src, cols in FEATS.items():
        if src == "cands":
            mm = m
        else:
            pk, po = Kk / f"{src}.parquet", tmp / f"{src}.parquet"
            if not (pk.is_file() and po.is_file()):
                continue
            xk = pd.read_parquet(pk); xk["mol"] = xk.mol.map(key_of)
            mm = xk.merge(pd.read_parquet(po), on=["mol", "key"], suffixes=("_k", "_o"))
        for c in cols:
            if f"{c}_k" not in mm or f"{c}_o" not in mm:
                rows.append(dict(feature=c, n=0, note="missing in " + ("kaggle" if f"{c}_k" not in mm else "offline")))
                continue
            u, w = mm[f"{c}_k"].astype(float), mm[f"{c}_o"].astype(float)
            ok = u.notna() & w.notna()
            rows.append(dict(feature=c, n=int(ok.sum()), nan_kaggle=round(float(u.isna().mean()), 3), nan_offline=round(float(w.isna().mean()), 3),
                             corr=round(float(np.corrcoef(u[ok], w[ok])[0, 1]), 4) if ok.sum() > 2 and u[ok].std() > 0 and w[ok].std() > 0 else np.nan,
                             mean_kaggle=round(float(u[ok].mean()), 4), mean_offline=round(float(w[ok].mean()), 4)))
    print("\nFEATURE PARITY (shared candidates; corr = Pearson between the two paths; 1.0 = identical up to scale)")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
