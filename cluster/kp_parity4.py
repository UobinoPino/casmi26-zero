"""KP v4 parity: is the board gap (offline 0.72 / 0.57, board 0.32) a bug in the Kaggle path, or molecules unlike ours?

The Kaggle code path (kp_kaggle.py from the casmi26-kp dataset, exactly as Kaggle runs it) is run on an offline
competition folder of SEALED split-K3 molecules with every spectrum of theirs removed from train (setting c2: the
answer is a training structure no more, as on the board). The rankers in the dataset are the folds 0-4 models, so the
offline reference is their own sealed scores (rank2_*/kp_scores.parquet), in the world each molecule really is in
(cluster/c3.py set: the answer's membership without its training-structure role):
  pool  its answer is in the first or second pool    pc  only in PubChem    none  in neither (class 3: rr 0 offline)
Three answers:
  1 MRR of the Kaggle path's variants against the offline sealed MRR of the same molecules: far below = a bug
  2 the answer's own row on both paths, molecule by molecule, the largest drops first: where it goes missing
  3 every feature both paths have, on the candidates both list: correlation, missing shares, means
    python kp_parity4.py --truth truth.csv --kaggle WORK --variants OUT/variants --offline kp-v4 --set c3/c3_set.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi26.metric import metric_key  # noqa: E402

ANS_COLS = ["gen_pool", "gen_pc", "in_pool", "in_pc", "src_train", "fp_score", "tta2_cos", "ana1", "ana_tmax", "q_top",
            "lib_self", "ent_max", "pop_lsid", "pop_doc", "n_src"]


def rr_of(lst, ans):
    for i, s in enumerate(lst[:25], 1):
        if metric_key(s) == ans:
            return 1.0 / i
    return 0.0


def offline_rr(path, keys):
    """per (molecule, world): the answer's reciprocal rank in the sealed / out-of-fold scores of a KP stage."""
    s = pd.read_parquet(path)
    s = s[s.mol.astype(str).isin(keys)]
    s = s.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    s["r"] = s.groupby("qid").cumcount() + 1
    a = s[s.y == 1].groupby(["mol", "world"]).r.min()
    return a.map(lambda r: 1.0 / r if r <= 25 else 0.0)


def _ik14(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(str(smi))
        return Chem.MolToInchiKey(m)[:14] if m is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def hide_pool(argv):
    """A copy of the v2 pool without the evaluation molecules' answers. The pool lists every competition training
    structure (train_sid >= 0), so on the Kaggle path an evaluation molecule's answer stays a candidate even with all its
    spectra removed: a training structure without its own spectra, which no board molecule is. pool2 (built from the
    raw sources at run time) puts it back when COCONUT / ChEBI / LIPID MAPS / PubChemLite hold it, as on the board."""
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--set", required=True); ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args(argv)
    src, out = Path(a.pool), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = set(pd.read_csv(a.truth, dtype=str).metric_key)
    st = pd.read_parquet(a.set); st = st[st.molecule_id.astype(str).isin(keys)]
    pm = pd.read_parquet(src / "pool_meta.parquet")
    mass = pm.mass.to_numpy(np.float64)
    rows, own = [], []
    for mm, t in zip(st.mass, st.taut):
        lo, hi = int(np.searchsorted(mass, mm - 0.003)), int(np.searchsorted(mass, mm + 0.003, "right"))
        rows += list(range(lo, hi)); own += [set(t.split(";"))] * (hi - lo)
    u = sorted(set(rows))
    with Pool(a.procs) as p:
        ks = dict(zip(u, p.map(_ik14, pm.smiles.iloc[u].tolist(), chunksize=200)))
    drop = np.zeros(len(pm), bool)
    for r, ts in zip(rows, own):
        drop[r] |= ks[r] in ts
    tr = pd.to_numeric(pm.train_sid, errors="coerce").fillna(-1).to_numpy() >= 0
    pm[~drop].reset_index(drop=True).to_parquet(out / "pool_meta.parquet", index=False)
    fp = np.load(src / "pool_fp.npy", mmap_mode="r")
    assert len(fp) == len(pm), (len(fp), len(pm))
    np.save(out / "pool_fp.npy", np.ascontiguousarray(fp[~drop]))
    for f in src.iterdir():
        if f.name not in ("pool_meta.parquet", "pool_fp.npy") and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    print(f"HIDDEN {int(drop.sum())} pool rows ({int((drop & tr).sum())} training structures, {int((drop & ~tr).sum())} others) "
          f"of {len(st)} answers; {int((~drop).sum()):,} rows left -> {out}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "hide-pool":
        return hide_pool(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True); ap.add_argument("--kaggle", required=True)
    ap.add_argument("--variants", required=True); ap.add_argument("--offline", required=True)
    ap.add_argument("--set", required=True, help="c3_set.parquet (cluster/c3.py set)")
    a = ap.parse_args()
    t = pd.read_csv(a.truth, dtype=str)
    key_of, role_of = dict(zip(t.molecule_id, t.metric_key)), dict(zip(t.metric_key, t.role))
    keys = set(key_of.values())
    K, Kk = Path(a.offline), Path(a.kaggle)

    # the world each molecule is in: where its answer sits among the offline candidates
    oc = pd.read_parquet(K / "cands.parquet")
    oc["mol"] = oc.mol.astype(str)
    oc = oc[oc.mol.isin(keys)]
    ans_o = oc[oc.key.astype(str) == oc.mol].drop_duplicates("mol").set_index("mol")
    st = pd.read_parquet(a.set)                 # c3.py set: where each answer really is (training structures aside)
    st["molecule_id"] = st.molecule_id.astype(str); st = st.set_index("molecule_id")
    pool_col = "in_pool_src" if "in_pool_src" in st else "in_pool2"      # the pools' raw sources (training structures aside)
    world = {m: ("pool" if m in st.index and bool(st[pool_col][m]) else
                 "pc" if m in st.index and bool(st.in_pc[m]) else "none") for m in keys}
    print("molecules by role:", pd.Series(role_of).value_counts().to_dict(), "| by world:", pd.Series(world).value_counts().to_dict())

    per = pd.DataFrame({"mol": sorted(keys)})
    per["role"] = per.mol.map(role_of); per["world"] = per.mol.map(world)
    for v in ("pop", "nopop"):
        p = K / f"rank2_{v}" / "kp_scores.parquet"
        if not p.is_file():
            print(f"no {p}"); continue
        o = offline_rr(p, keys)
        per[f"off_{v}"] = [float(o.get((m, w), 0.0)) if w != "none" else 0.0 for m, w in zip(per.mol, per.world)]
    for f in sorted(Path(a.variants).glob("submission_*.csv")):
        s = pd.read_csv(f, dtype=str)
        s = s[s.molecule_id.isin(key_of)]
        d = {key_of[m]: rr_of(str(x).split(";"), key_of[m]) for m, x in zip(s.molecule_id, s.smiles)}
        per["kg_" + f.stem.replace("submission_", "")] = per.mol.map(d).fillna(0.0)
    cols = [c for c in per.columns if c.startswith(("off_", "kg_"))]
    print("\n1  MRR@25 on the same molecules: offline sealed (the world each is in) vs the Kaggle path")
    g = per.groupby(["world", "role"])
    tab = g[cols].mean().round(4); tab.insert(0, "molecules", g.size())
    print(tab.to_string())
    tot = per[cols].mean().round(4).to_dict()
    print("ALL", len(per), tot)
    for v in ("pop", "nopop"):
        kc_ = f"kg_{v}_nott"
        if f"off_{v}" in per and kc_ in per:
            d = per[f"off_{v}"] - per[kc_]
            print(f"PARITY {v}: offline {per[f'off_{v}'].mean():.4f} vs Kaggle path {per[kc_].mean():.4f} "
                  f"(molecules worse on Kaggle {int((d > 0.05).sum())}, better {int((d < -0.05).sum())})")

    # 2 the answer's row on both paths
    kc = pd.read_parquet(Kk / "cands.parquet")
    kc["mol"] = kc.mol.astype(str).map(key_of)
    kc = kc[kc.mol.notna()]
    ans_k = kc[kc.key.astype(str) == kc.mol].drop_duplicates("mol").set_index("mol")
    per["listed_kg"] = per.mol.isin(ans_k.index); per["listed_off"] = per.mol.isin(ans_o.index)
    print(f"\n2  answer among the candidates: Kaggle path {per.listed_kg.mean():.3f}, offline {per.listed_off.mean():.3f}; "
          f"candidates per molecule median: Kaggle {int(kc.groupby('mol').size().median())}, offline {int(oc.groupby('mol').size().median())}")
    for c in ANS_COLS:
        if c in ans_k and c in ans_o:
            u = pd.to_numeric(ans_k[c], errors="coerce"); w = pd.to_numeric(ans_o[c], errors="coerce")
            j = u.index.intersection(w.index)
            print(f"   answer {c:10s} mean Kaggle {u.reindex(j).mean():8.4f} | offline {w.reindex(j).mean():8.4f} | "
                  f"missing Kaggle {u.reindex(j).isna().mean():.2f} offline {w.reindex(j).isna().mean():.2f}")
    if "fp_score" in ans_k and "fp_score" in ans_o:
        j = ans_k.index.intersection(ans_o.index)
        g = pd.DataFrame({"role": [role_of[m] for m in j], "d": ans_k.fp_score.reindex(j).astype(float) - ans_o.fp_score.reindex(j).astype(float)})
        print("   answer fp_score, Kaggle minus offline, by role (median / mean):",
              {r: (round(float(x.d.median()), 2), round(float(x.d.mean()), 2)) for r, x in g.groupby("role")})
    vv = "nopop" if "kg_nopop_nott" in per else "pop"
    if f"off_{vv}" in per and f"kg_{vv}_nott" in per:
        per["drop"] = per[f"off_{vv}"] - per[f"kg_{vv}_nott"]
        show = [c for c in ("fp_score", "tta2_cos", "ana1", "q_top", "in_pool", "in_pc", "src_train", "gen_pool", "gen_pc") if c in ans_k and c in ans_o]
        rows = []
        for m in per.sort_values("drop", ascending=False).mol.head(15):
            r = dict(mol=m, role=role_of[m], world=world[m], off=round(per.set_index("mol").loc[m, f"off_{vv}"], 3),
                     kg=round(per.set_index("mol").loc[m, f"kg_{vv}_nott"], 3))
            for c in show:
                r[c] = f"{ans_k[c].get(m, np.nan)!s:.6}/{ans_o[c].get(m, np.nan)!s:.6}"
            rows.append(r)
        print(f"\n   largest drops ({vv}; answer's value Kaggle/offline):")
        print(pd.DataFrame(rows).to_string(index=False))

    # 3 feature parity on the candidates both list (the answer rows excluded: offline worlds change them)
    m = kc.merge(oc, on=["mol", "key"], suffixes=("_k", "_o"))
    m = m[m.key.astype(str) != m.mol]
    print(f"\n3  shared candidates: {len(m):,} = {len(m) / max(len(oc), 1):.3f} of offline, {len(m) / max(len(kc), 1):.3f} of Kaggle")
    feats = {"cands": m}
    for src in ("lib", "ent", "frag", "fx", "scorer_k3", "fwd_ice", "fwd_gl"):
        pk, po = Kk / f"{src}.parquet", K / f"{src}.parquet"
        if pk.is_file() and po.is_file():
            xk = pd.read_parquet(pk); xk["mol"] = xk.mol.astype(str).map(key_of)
            xo = pd.read_parquet(po); xo["mol"] = xo.mol.astype(str); xo = xo[xo.mol.isin(keys)]
            mm = xk.merge(xo, on=["mol", "key"], suffixes=("_k", "_o"))
            feats[src] = mm[mm.key.astype(str) != mm.mol]
        else:
            print(f"   {src}: {'missing on the Kaggle path' if not pk.is_file() else 'missing offline'}")
    rows = []
    for src, mm in feats.items():
        for c in sorted({c[:-2] for c in mm.columns if c.endswith("_k")} & {c[:-2] for c in mm.columns if c.endswith("_o")}):
            u = pd.to_numeric(mm[c + "_k"], errors="coerce"); w = pd.to_numeric(mm[c + "_o"], errors="coerce")
            ok = u.notna() & w.notna()
            if not ok.any() and u.isna().all() and w.isna().all():
                continue
            if ok.sum() > 2 and u[ok].std() > 0 and w[ok].std() > 0:
                cr = float(np.corrcoef(u[ok], w[ok])[0, 1])
            else:                                        # constant on one side: equal constants agree
                cr = 1.0 if ok.any() and np.allclose(u[ok], w[ok]) else np.nan
            rows.append(dict(source=src, feature=c, n=int(ok.sum()), corr=round(cr, 4), nan_k=round(float(u.isna().mean()), 3),
                             nan_o=round(float(w.isna().mean()), 3), mean_k=round(float(u[ok].mean()), 4) if ok.any() else np.nan,
                             mean_o=round(float(w[ok].mean()), 4) if ok.any() else np.nan))
    f = pd.DataFrame(rows)
    if len(f):
        f["bad"] = (f["corr"].fillna(0) < 0.95) | ((f.nan_k - f.nan_o).abs() > 0.05) \
            | ((f.mean_k - f.mean_o).abs() > 0.05 * (f.mean_o.abs() + 1e-3))    # trees see the scale, not only the order
        print("FEATURE PARITY: features that differ (corr < 0.95, missing shares 5 points apart, or means 5 % apart), worst first")
        print(f[f.bad].sort_values("corr", na_position="first").drop(columns="bad").to_string(index=False))
        print(f"   {int((~f.bad).sum())} of {len(f)} features agree")
    per.to_csv(Kk.parent / "parity4_per_molecule.csv", index=False)


if __name__ == "__main__":
    main()
