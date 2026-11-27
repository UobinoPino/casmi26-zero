"""Can m4a rank same-formula isomers? (the job heliosli's rr3 does on the board, +0.009 on the 0.477 base)

For each test molecule: its true structure and up to GROUP-1 other structures with the SAME molecular formula, drawn
at random (seed 0) from the database structures (ms2mol_db.py's db.parquet: proxy and held-out structures already
left out) and the training structures. Every member is scored by
  ll        m4a's teacher-forced log-probability of the candidate's SMILES given the spectrum (peak tokens built under
            the formula, as at decoding), divided by length^0.6 like the beam score
  ll_sum    the same, not length-normalised
  fp        soft Tanimoto of the candidate's Morgan bits to m4a's predicted fingerprint (m4a onwards)
  frag      the untrained fragment score: explained share of the spectrum by the candidate's 1-2-cut fragments
            (casmi26.fragments.explained_weighted; the public fragment check's idea)
  ll+frag   z(ll) + z(frag) within the group
Reported: MRR and top-1 of the true structure inside its group, per scorer, overall and for groups of >= 5.
The bar for deploying ll on the board as an rr3-style overlay: clearly above frag.
    python ms2mol_isoscore.py --data DATA --db DATA/db.parquet --ckpt m4a/best.pt --out OUT [--split test]
        [--limit 500] [--group 50] [--libs enveda-180,enveda-np-examples]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import ms2mol as mm


def soft_tanimoto(p, b):
    i = float((p * b).sum())
    return i / max(float(p.sum() + b.sum()) - i, 1e-6)


@torch.no_grad()
def ll_scores(model, vocab, x, smiles, dev, alpha=0.6, chunk=64):
    """(normalised, raw) log-probabilities of each SMILES given one molecule's peak tokens x (n_peaks, n_feat)."""
    xb = x[None].to(dev)
    mask = torch.zeros(1, x.shape[0], dtype=torch.bool, device=dev)
    mem = model.encode(xb, mask)
    norm, raw = [], []
    for st in range(0, len(smiles), chunk):
        part = smiles[st:st + chunk]
        ids = [vocab.encode(s, strict=False) for s in part]
        ok = [i for i in ids if i is not None]
        if not ok:
            norm += [np.nan] * len(part); raw += [np.nan] * len(part); continue
        n = max(len(i) for i in ok)
        y = torch.full((len(ok), n), mm.PAD, dtype=torch.long)
        for k, i in enumerate(ok):
            y[k, :len(i)] = torch.tensor(i)
        y = y.to(dev)
        logits = model.decode(y[:, :-1], mem.expand(len(ok), -1, -1), mask.expand(len(ok), -1))
        lp = F.log_softmax(logits.float(), -1).gather(-1, y[:, 1:, None])[..., 0]
        valid = (y[:, 1:] != mm.PAD).float()
        s = (lp * valid).sum(1).cpu().numpy()
        L = valid.sum(1).cpu().numpy()
        it = iter(zip(s, L))
        for i in ids:
            if i is None:
                norm.append(np.nan); raw.append(np.nan)
            else:
                a, b = next(it)
                norm.append(float(a / (b ** alpha))); raw.append(float(a))
    return np.asarray(norm), np.asarray(raw)


def tanimoto_to(query, smiles):
    """Morgan (r=2, 2048 bits) Tanimoto of each SMILES to the query; -1 when unparseable."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q = gen.GetFingerprint(Chem.MolFromSmiles(query))
    fps, idx = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(gen.GetFingerprint(m)); idx.append(i)
    out = np.full(len(smiles), -1.0)
    if fps:
        out[idx] = DataStructs.BulkTanimotoSimilarity(q, fps)
    return out


def rank_of_true(scores, true_idx=0):
    s = np.asarray(scores, float)
    if not np.isfinite(s[true_idx]):
        return len(s)
    s = np.where(np.isfinite(s), s, -np.inf)
    return float((s > s[true_idx]).sum() + 1 + 0.5 * ((s == s[true_idx]).sum() - 1))   # ties: half


def z(v):
    v = np.asarray(v, float)
    m = np.isfinite(v)
    out = np.zeros_like(v)
    if m.sum() > 1 and v[m].std() > 1e-12:
        out[m] = (v[m] - v[m].mean()) / v[m].std()
    out[~m] = -3.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--db", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--group", type=int, default=50); ap.add_argument("--libs", default="")
    ap.add_argument("--hard", action="store_true", help="decoys: the most similar same-formula structures, not random ones")
    a = ap.parse_args()
    from casmi26.fragments import explained_weighted, fragment_masses
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, vocab = mm.load_model(a.ckpt, dev)
    adducts = mm.model_adducts(model) if mm.uses_meta(model) else mm.ADDUCTS2
    d = mm.load_entries(a.data, meta=mm.uses_meta(model), adducts=adducts)
    mol = pd.read_csv(Path(a.data) / "molecules.tsv", sep="\t", usecols=lambda c: c in ("spec", "lib"))
    if "lib" in mol:
        d = d.merge(mol, on="spec", how="left")
    pool = pd.read_parquet(a.db, columns=["plain", "formula", "ik14"])
    tr = d[d.split == "train"][["plain", "formula", "ik14"]]
    pool = pd.concat([pool, tr]).drop_duplicates("ik14")
    by_formula = {f: g for f, g in pool.groupby("formula")}
    q = d[d.split == a.split]
    if a.libs and "lib" in q:
        q = q[q.lib.isin(a.libs.split(","))]
    q = q.drop_duplicates("ik14").sample(frac=1.0, random_state=0)
    if a.limit:
        q = q.head(a.limit)
    pk = pd.read_parquet(Path(a.data) / "peaks.parquet").set_index("spec")
    rng = np.random.default_rng(0)
    fcache, rows, t0 = {}, [], time.time()
    nb = model.cfg.get("fp_bits", 0)
    for n, r in enumerate(q.itertuples(index=False), 1):
        g = by_formula.get(r.formula)
        others = g[g.ik14 != r.ik14] if g is not None else pool.iloc[:0]
        if a.hard and len(others) > a.group - 1:     # the most similar isomers: what a real candidate list holds
            if len(others) > 3000:
                others = others.iloc[rng.choice(len(others), 3000, replace=False)]
            sims = tanimoto_to(r.plain, others.plain.tolist())
            others = others.iloc[np.argsort(-sims, kind="stable")[:a.group - 1]]
        elif len(others) > a.group - 1:
            others = others.iloc[rng.choice(len(others), a.group - 1, replace=False)]
        cands = [r.plain] + others.plain.tolist()
        if len(cands) < 2:
            continue
        x = torch.as_tensor(r.feat)
        ll, ll_sum = ll_scores(model, vocab, x, cands, dev)
        fp = np.full(len(cands), np.nan)
        if nb and getattr(model, "fp", None) is not None:
            with torch.no_grad():
                xb = x[None].to(dev); m_ = torch.zeros(1, x.shape[0], dtype=torch.bool, device=dev)
                p = torch.sigmoid(model.fp_logits(model.encode(xb, m_), m_).float())[0].cpu().numpy()
            fp = np.asarray([soft_tanimoto(p, mm.morgan_bits(s, nb)) for s in cands])
        sp = pk.loc[r.spec]
        mz, it = np.asarray(sp.mz, float), np.asarray(sp.inten, float)
        keep = mz < float(sp.precursor_mz) - 0.5
        pol = -1 if str(sp.ionization).endswith("-") else 1
        fr = []
        for s in cands:
            if s not in fcache:
                try:
                    fcache[s] = fragment_masses(s)
                except Exception:
                    fcache[s] = np.zeros(0)
            fr.append(explained_weighted(fcache[s], mz[keep], it[keep], pol, tol=0.01))
        fr = np.asarray(fr, float)
        scores = dict(ll=ll, ll_sum=ll_sum, fp=fp, frag=fr, ll_frag=z(ll) + z(fr), ll_fp=z(ll) + z(fp))
        row = dict(spec=r.spec, ik14=r.ik14, lib=getattr(r, "lib", ""), formula=r.formula, group=len(cands))
        row.update({f"rank_{k}": rank_of_true(v) for k, v in scores.items()})
        rows.append(row)
        if n % 50 == 0:
            print(f"{n}/{len(q)} molecules, {time.time() - t0:.0f} s", flush=True)
        if len(fcache) > 50000:
            fcache.clear()
    res = pd.DataFrame(rows)
    res.to_csv(out / "isomer_ranks.tsv", sep="\t", index=False)
    rep = dict(decoys="most similar" if a.hard else "random", n=len(res), group_median=float(res.group.median()) if len(res) else 0,
               random_mrr=round(float((1.0 / ((res.group + 1) / 2)).mean()), 4) if len(res) else 0)
    for name, sub in (("all", res), ("group_ge_5", res[res.group >= 5])):
        rep[name] = {k[5:]: dict(mrr=round(float((1.0 / sub[k]).mean()), 4), top1=round(float((sub[k] == 1).mean()), 4))
                     for k in res.columns if k.startswith("rank_")} if len(sub) else {}
        rep[name + "_n"] = int(len(sub))
    (out / "isoscore.json").write_text(json.dumps(rep, indent=1))
    print("ISOSCORE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
