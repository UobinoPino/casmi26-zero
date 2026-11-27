"""KP second-stage features, from the first stage's honest scores (kp_rank.py writes kp_scores.parquet: out of fold for
folds 0-4, the sealed fold by the folds 0-4 model).

  fwd   ICEBERG or GLACIER (the shipped packages the notebook runs: casmi26-iceberg / casmi26-glacier, MassSpecGym
        weights) on each molecule's first --topk candidates (union over the worlds): the predicted spectrum's
        similarity to the observed one. Same glue as the notebook (fuse.build_ice_input, run_ice / run_gl; GLACIER on
        [M+H]+ spectra only, as v29). ICEBERG covers positive [M+H]+ / [M+Na]+ spectra only.     -> fwd_<model>.parquet
  net   the test-time molecular network (N-1c) among the query molecules: two molecules are linked when their spectra
        match (cosine of fragments + neutral losses >= 0.6, >= 6 matched peaks, same adduct); a candidate scores
        net_n = sum over neighbours of cosine^4 x (1/rank-weighted Tanimoto to the neighbour's first 5 by stage 1).
        Per world (a neighbour's list is the one the first stage gave it in the same world).       -> net.parquet
Run with the notebook environment's python (cluster/kp4.sh does).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(*a):
    print(f"[fwd {time.strftime('%H:%M:%S')}]", *a, flush=True)


ROLE_ORDER = {"gold": 0, "silver": 1, "bronze": 2}


def top_candidates(scores, cands, topk):
    s = pd.read_parquet(scores, columns=["qid", "world", "mol", "role", "key", "score"])
    s["r"] = s.groupby("qid").score.rank(ascending=False, method="first")
    s = s[s.r <= topk]
    c = pd.read_parquet(cands, columns=["mol", "key", "smiles"])
    u = s[["mol", "role", "key"]].drop_duplicates(["mol", "key"]).merge(c, on=["mol", "key"], how="inner")
    u["o"] = u.role.map(ROLE_ORDER).fillna(3)
    u = u.sort_values(["o", "mol"], kind="stable")
    return u


def spectra(queries, train):
    """The queries' spectra with the columns the runners read (instrument and the original collision-energy fields come
    from train.parquet by row)."""
    import pyarrow.parquet as pq
    q = pd.read_parquet(queries)
    q["molecule_id"] = q.molecule_id.astype(str)
    want = [c for c in ("instrument_type", "collision_energy_orig", "collision_energy_orig_units")
            if c in pq.read_schema(train).names and c not in q.columns]
    if want and "row" in q.columns:
        pf = pq.ParquetFile(train)
        starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])])
        rows = q.row.to_numpy(np.int64)
        got = {c: [None] * len(q) for c in want}
        for g in range(pf.num_row_groups):
            k = np.flatnonzero((rows >= starts[g]) & (rows < starts[g + 1]))
            if not len(k):
                continue
            t = pf.read_row_group(g, columns=want).to_pandas()
            for c in want:
                v = t[c].to_numpy(object)[rows[k] - starts[g]]
                for i, x in zip(k, v):
                    got[c][i] = x
        for c in want:
            q[c] = got[c]
    return q


def fwd(a):
    u = top_candidates(a.scores, a.cands, a.topk)
    have = None
    if a.have and Path(a.have).is_file():           # only the candidates an earlier run did not score
        have = pd.read_parquet(a.have)
        n0 = len(u)
        u = u.merge(have[["mol", "key"]].assign(_h=1), on=["mol", "key"], how="left")
        u = u[u._h.isna()].drop(columns="_h")
        log(f"{a.which}: {n0 - len(u)} of {n0} candidates already scored in {a.have}")
    q = spectra(a.queries, a.train)
    if a.which == "gl":
        q = q[q.adduct.astype(str) == "[M+H]+"]            # v29: GLACIER on [M+H]+ only
    by = {m: g.smiles.tolist() for m, g in u.groupby("mol", sort=False)}
    order = list(dict.fromkeys(u.mol))
    sys.path.insert(0, a.ice_pkg)
    import fuse
    items = fuse.build_ice_input(q, {m: by[m] for m in order})
    items = [it for it in items if it["spectra"] and it["cands"]]
    n_c = sum(len(it["cands"]) for it in items)
    log(f"{a.which}: {len(items)} molecules with usable spectra, {n_c} candidates (first {a.topk} by stage 1, union over worlds)")
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    if a.which == "ice":
        res = fuse.run_ice(a.ice_pkg, items, workdir=str(work / "ice"), device=a.device, budget_s=a.budget * 3600,
                           site=a.site, log=log)
    else:
        sys.path.insert(0, a.gl_pkg)
        import gl_fuse
        res = gl_fuse.run_gl(a.gl_pkg, items, workdir=str(work / "gl"), device=a.device, budget_s=a.budget * 3600,
                             site=a.site, wheels=os.path.join(a.ice_pkg, "wheels"), extra_args=["--any-rdkit"], log=log)
    key_of = {(m, s): k for m, s, k in zip(u.mol, u.smiles, u.key)}
    rows = [(m, key_of[(m, s)], v) for m, d in res.items() for s, v in d.items()
            if (m, s) in key_of and v is not None and np.isfinite(v)]
    r = pd.DataFrame(rows, columns=["mol", "key", a.which]).drop_duplicates(["mol", "key"])
    if have is not None:
        r = pd.concat([have[["mol", "key", a.which]], r], ignore_index=True).drop_duplicates(["mol", "key"])
    r.to_parquet(a.out, index=False)
    cov = r.merge(u[["mol", "role"]].drop_duplicates(), on="mol").groupby("role").mol.nunique().to_dict()
    log(f"FWD {a.which}: {len(r)} candidates scored of {len(u)}; molecules scored by role {cov} -> {a.out}")


# ------------------------------------------------------------------------------------------ network
NB, BIN = 200000, 0.01


def _vec(mz, it, prec, npk=120):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    k = (mz < prec - 1.5) & (mz > 10) & (it > 0)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return None
    b = np.round(mz / BIN).astype(np.int64)
    ub, inv = np.unique(b, return_inverse=True)
    w = np.zeros(len(ub)); np.maximum.at(w, inv, it / it.max())
    o = np.argsort(-w)[:npk]
    ub, w = ub[o], np.sqrt(w[o])
    w = w / np.linalg.norm(w)
    nl = np.round((prec - ub * BIN) / BIN).astype(np.int64)
    kd, kn = (ub > 1) & (ub < NB - 1), (nl > 1) & (nl < NB - 1)
    return ub[kd], w[kd], nl[kn], w[kn]


def net(a):
    from scipy import sparse
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    q = pd.read_parquet(a.queries)
    q["molecule_id"] = q.molecule_id.astype(str)
    q = q[q.adduct.astype(str).isin(["[M+H]+", "[M-H]-"])]
    edges = {}
    for ad, ga in q.groupby("adduct"):
        mols, V = [], []
        for m, g in ga.groupby("molecule_id"):
            pr = float(np.median(g.precursor_mz))
            v = _vec(np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]),
                     np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9)
                                     for x in g.ms2_normalized_intensities]), pr)
            if v is not None:
                mols.append(m); V.append(v)
        if len(mols) < 2:
            continue
        def mat(which, smear):
            rows, cols, ws = [], [], []
            for i, v in enumerate(V):
                b, w = v[which], v[which + 1]
                if smear:
                    b, w = np.concatenate([b - 1, b, b + 1]), np.tile(w, 3)
                rows.append(np.full(len(b), i)); cols.append(b); ws.append(w)
            return sparse.csr_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(len(V), NB))
        Dq, Dl = mat(0, True), mat(0, False)
        Nq, Nl = mat(2, True), mat(2, False)
        S = (Dq @ Dl.T).toarray() + (Nq @ Nl.T).toarray()
        B = lambda M: (M > 0).astype(np.float32)
        C = (B(Dq) @ B(Dl).T).toarray() + (B(Nq) @ B(Nl).T).toarray()
        S = np.minimum(np.maximum(S, S.T), 1.0); C = np.maximum(C, C.T)
        np.fill_diagonal(S, 0)
        ii, jj = np.nonzero((S >= a.tau) & (C >= 6))
        for i, j in zip(ii, jj):
            if i < j:
                e = edges.setdefault(mols[i], {}); e[mols[j]] = max(e.get(mols[j], 0), float(S[i, j]))
                e = edges.setdefault(mols[j], {}); e[mols[i]] = max(e.get(mols[i], 0), float(S[i, j]))
    n_e = sum(len(v) for v in edges.values()) // 2
    log(f"network: {len(edges)} molecules with a neighbour, {n_e} edges (cosine >= {a.tau}, >= 6 matched peaks)")
    s = pd.read_parquet(a.scores, columns=["qid", "world", "mol", "key", "score"])
    c = pd.read_parquet(a.cands, columns=["mol", "key", "smiles"])
    s = s.merge(c, on=["mol", "key"], how="left")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(x):
        if x not in fpc:
            m = Chem.MolFromSmiles(x) if isinstance(x, str) else None
            fpc[x] = None if m is None else np.packbits(gen.GetFingerprintAsNumPy(m).astype(bool))
        return fpc[x]
    from rdkit import DataStructs  # noqa: F401
    s["r"] = s.groupby("qid").score.rank(ascending=False, method="first")
    top5 = {(w, m): g.sort_values("r").smiles.head(5).tolist() for (w, m), g in s[s.r <= 5].groupby(["world", "mol"])}
    out = []
    linked = s[s.mol.isin(edges.keys())]
    for (w, m), g in linked.groupby(["world", "mol"]):
        g = g[g.r <= a.topn]
        F = [fp(x) for x in g.smiles]
        ok = np.array([f is not None for f in F])
        if not ok.any():
            continue
        A = np.unpackbits(np.stack([f for f in F if f is not None]), axis=1).astype(np.float32)
        N = np.zeros(ok.sum()); Mx = np.zeros(ok.sum())
        for b, cw in edges[m].items():
            lb = [x for x in top5.get((w, b), []) if fp(x) is not None]
            if not lb:
                continue
            p = 1.0 / np.arange(1, len(lb) + 1); p /= p.sum()
            Bm = np.unpackbits(np.stack([fp(x) for x in lb]), axis=1).astype(np.float32)
            inter = A @ Bm.T
            T = inter / np.maximum(A.sum(1)[:, None] + Bm.sum(1)[None, :] - inter, 1.0)
            N += cw ** 4 * (T * p[None, :]).sum(1)
            Mx = np.maximum(Mx, cw * T.max(1))
        o = pd.DataFrame({"world": w, "mol": m, "key": g.key.to_numpy()[ok], "net_n": N.astype(np.float32),
                          "net_max": Mx.astype(np.float32)})
        out.append(o)
    r = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["world", "mol", "key", "net_n", "net_max"])
    r.to_parquet(a.out, index=False)
    log(f"NET {len(r)} rows of {r.mol.nunique() if len(r) else 0} molecules -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fwd"); p.add_argument("--which", choices=["ice", "gl"], required=True)
    p.add_argument("--scores", required=True); p.add_argument("--cands", required=True); p.add_argument("--queries", required=True)
    p.add_argument("--train", required=True); p.add_argument("--ice-pkg", required=True); p.add_argument("--gl-pkg", default="")
    p.add_argument("--work", required=True); p.add_argument("--site", required=True); p.add_argument("--out", required=True)
    p.add_argument("--topk", type=int, default=15); p.add_argument("--budget", type=float, default=4.0, help="hours")
    p.add_argument("--device", default="cuda")
    p.add_argument("--have", default="", help="an earlier output: its candidates are kept, not scored again")
    p = sub.add_parser("net"); p.add_argument("--scores", required=True); p.add_argument("--cands", required=True)
    p.add_argument("--queries", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tau", type=float, default=0.6); p.add_argument("--topn", type=int, default=50)
    a = ap.parse_args()
    {"fwd": fwd, "net": net}[a.cmd](a)


if __name__ == "__main__":
    main()
