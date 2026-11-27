"""Molecular formula from a spectrum alone (the hidden test gives none; MS2Mol-style decoding needs one).

  candidates  every formula over C, H, N, O, P, S, F, Cl whose [M+H]+ / [M+Na]+ ion is within PPM of the precursor
              m/z, with an integer, non-negative ring-plus-double-bond count and heteroatom-to-carbon ratios inside the
              "seven golden rules" ranges (Kind & Fiehn 2007); formulas written as RDKit writes them (Hill order)
  score       share of the spectrum's intensity (peaks below the precursor) that sub-formulas of the candidate
              explain (DiffMS's own assignment, src.mist.utils.spectra_utils.get_output_dict, FRAG_PPM), minus a
              small cost per rare element kind (P, S, F, Cl) and for the precursor mass error
Run with DiffMS's python and PYTHONPATH=<DiffMS>:<DiffMS>/src.
    python formula_find.py --data DATA [--split test] --out DATA/formulas_test.tsv [--fit 3000 --model DATA/ranker.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ELEM = ["C", "H", "N", "O", "P", "S", "F", "Cl"]
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.99491461956, P=30.97376163, S=31.97207100,
            F=18.99840322, Cl=34.96885268)
ELECTRON = 0.000548579909
ADDUCT = {"[M+H]+": MASS["H"] - ELECTRON, "[M+Na]+": 22.9897692809 - ELECTRON,
          "[M+NH4]+": MASS["N"] + 4 * MASS["H"] - ELECTRON, "[M+K]+": 38.9637064864 - ELECTRON,
          "[M-H2O+H]+": -MASS["O"] - MASS["H"] - ELECTRON}
MIST_ION = {"[M+NH4]+": "[M+H3N+H]+"}          # DiffMS's name for it
MAXN = dict(N=10, O=20, P=2, S=4, F=6, Cl=4)
PPM, FRAG_PPM, KEEP = 10.0, 15.0, 300
RARE_COST, ERR_COST = 0.03, 0.05

_grid = None


def _hetero_grid():
    global _grid
    if _grid is None:
        ks = ["N", "O", "P", "S", "F", "Cl"]
        g = np.array(list(itertools.product(*[range(MAXN[k] + 1) for k in ks])), dtype=np.int64)
        m = g @ np.array([MASS[k] for k in ks])
        _grid = (ks, g, m)
    return _grid


HILL = ["C", "H", "Cl", "F", "N", "O", "P", "S"]     # RDKit's CalcMolFormula order: C, H, then alphabetical


def formula_str(c):
    return "".join(f"{e}{'' if c[e] == 1 else c[e]}" for e in HILL if c.get(e, 0) > 0)


def candidates(prec_mz: float, adduct: str = "[M+H]+", ppm: float = PPM, keep: int = KEEP):
    """Formulas whose ion matches prec_mz within ppm, passing valence and ratio rules; smallest error first."""
    ks, g, gm = _hetero_grid()
    M = prec_mz - ADDUCT.get(adduct, ADDUCT["[M+H]+"])
    tol = prec_mz * ppm * 1e-6
    out = []
    for c in range(1, int(M // 12) + 1):
        rest = M - 12.0 * c - gm
        h = np.rint(rest / MASS["H"]).astype(np.int64)
        err = np.abs(rest - h * MASS["H"])
        ok = (h >= 0) & (err <= tol)
        if not ok.any():
            continue
        n, o, p, s, f, cl = (g[:, i] for i in range(6))
        rdbe2 = 2 * c - h - f - cl + n + p + 2            # twice the ring + double bond count
        ok &= (rdbe2 >= 0) & (rdbe2 % 2 == 0)
        ok &= (h >= 0.2 * c) & (n <= 1.3 * c) & (o <= 1.2 * c) & (p <= 0.3 * c) & (s <= 0.8 * c)
        ok &= (f <= 1.5 * c) & (cl <= 0.8 * c)
        for i in np.flatnonzero(ok):
            cnt = dict(C=c, H=int(h[i]), **{k: int(g[i, j]) for j, k in enumerate(ks)})
            out.append((float(err[i] / prec_mz * 1e6), formula_str(cnt), cnt))
    out.sort(key=lambda t: t[0])
    return out[:keep]


FEATURES = ["explained", "peaks_explained", "top5_explained", "err", "has_P", "has_S", "has_F", "has_Cl", "N", "O_C",
            "H_C", "rdbe_C", "logC", "bias_rare"]


def candidate_features(prec_mz, adduct, mz, inten, ppm=PPM, keep=KEEP):
    """[(formula, err_ppm, explained, feature vector)] for every candidate formula."""
    from src.mist.utils.spectra_utils import get_output_dict
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    sel = mz < prec_mz - 0.5
    total, npk = inten[sel].sum(), int(sel.sum())
    top5 = set(np.round(mz[sel][np.argsort(-inten[sel])[:5]], 4))
    spec = np.stack([mz, inten], 1)
    out = []
    for err, form, cnt in candidates(prec_mz, adduct, ppm, keep):
        ion = adduct if adduct in ADDUCT else "[M+H]+"
        d = get_output_dict("q", spec, form, "ppm", FRAG_PPM, MIST_ION.get(ion, ion))
        tbl = d["output_tbl"]
        expl = pexp = t5 = 0.0
        if tbl and total > 0:
            m_, i_ = np.asarray(tbl["mz"]), np.asarray(tbl["ms2_inten"])
            below = m_ < prec_mz - 0.5
            expl = float(i_[below].sum() / total)
            pexp = float(below.sum() / max(npk, 1))
            t5 = len(top5 & set(np.round(m_[below], 4))) / max(len(top5), 1)
        c = cnt["C"]
        rdbe = (2 * c - cnt["H"] - cnt["F"] - cnt["Cl"] + cnt["N"] + cnt["P"] + 2) / 2
        rare = sum(cnt[e] > 0 for e in ("P", "S", "F", "Cl"))
        v = [expl, pexp, t5, err / ppm, cnt["P"] > 0, cnt["S"] > 0, cnt["F"] > 0, cnt["Cl"] > 0, cnt["N"] / 10,
             cnt["O"] / c, cnt["H"] / c, rdbe / c, np.log(c), rare]
        out.append((form, err, expl, np.asarray(v, float)))
    return out


def rank_formulas(prec_mz, adduct, mz, inten, ppm=PPM, keep=KEEP, model=None):
    """[(score, formula, err_ppm, explained)] best first. model: the learned ranker (fit_ranker), else the
    hand-set score (explained intensity minus costs for rare elements and mass error)."""
    res = []
    for form, err, expl, v in candidate_features(prec_mz, adduct, mz, inten, ppm, keep):
        if model is not None:
            sc = float(((v - model["mean"]) / model["std"]) @ model["w"])
        else:
            sc = expl - RARE_COST * v[-1] - ERR_COST * err / ppm
        res.append((sc, form, err, expl))
    res.sort(key=lambda t: -t[0])
    return res


def fit_ranker(groups, l2=1e-3, steps=3000, lr=0.1):
    """groups: [(X candidates x features, index of the true formula)]. A linear score trained with a softmax over each
    molecule's candidates (the true formula should get the highest). Plain NumPy gradient descent."""
    allx = np.concatenate([g[0] for g in groups])
    mean, std = allx.mean(0), allx.std(0) + 1e-6
    gs = [((x - mean) / std, y) for x, y in groups]
    w = np.zeros(allx.shape[1])
    for _ in range(steps):
        grad = l2 * w
        for x, y in gs:
            s = x @ w
            p = np.exp(s - s.max()); p /= p.sum()
            grad += (x.T @ p - x[y]) / len(gs)
        w -= lr * grad
    return dict(mean=mean, std=std, w=w)


def true_error_ppm(formula, prec_mz, adduct):
    m = sum(MASS[e] * n for e, n in zip(ELEM, [int(x) for x in _counts(formula)])) + ADDUCT.get(adduct, ADDUCT["[M+H]+"])
    return (prec_mz - m) / prec_mz * 1e6


def _counts(formula):
    import re
    c = dict.fromkeys(ELEM, 0)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el in c:
            c[el] += int(n) if n else 1
    return [c[e] for e in ELEM]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--keep", type=int, default=KEEP, help="candidates per spectrum, smallest mass error first")
    ap.add_argument("--fit", type=int, default=0, help="first fit the learned ranker on N training spectra")
    ap.add_argument("--model", default="", help="ranker file (JSON): written by --fit, read otherwise if it exists")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N spectra of the split (0: all; a full "
                    "five-adduct test split takes hours)")
    ap.add_argument("--split-file", default="", help="another split (name, split), e.g. splits/split_novel.tsv")
    a = ap.parse_args()
    D = Path(a.data)
    pk = pd.read_parquet(D / "peaks.parquet")
    mol = pd.read_csv(D / "molecules.tsv", sep="\t", usecols=["spec", "formula", "split"])
    if a.split_file:                                  # the novelty split (ms2mol_novel_split.py) instead of the export's
        sf = pd.read_csv(a.split_file, sep="\t")
        mol["split"] = mol.spec.map(dict(zip(sf.name, sf.split))).fillna("none")
    pk = pk.merge(mol, on="spec")
    model = None
    if a.fit:
        tr = pk[pk.split == "train"].sample(a.fit, random_state=0)
        groups, miss = [], 0
        for r in tr.itertuples(index=False):
            cf = candidate_features(r.precursor_mz, r.ionization, r.mz, r.inten, keep=a.keep)
            forms = [x[0] for x in cf]
            if r.formula not in forms:
                miss += 1
                continue
            groups.append((np.stack([x[3] for x in cf]), forms.index(r.formula)))
        model = fit_ranker(groups)
        print("RANKER fitted on", len(groups), "training spectra (true formula not among candidates:", miss, ")",
              dict(zip(FEATURES, np.round(model["w"], 2))), flush=True)
        if a.model:
            Path(a.model).write_text(json.dumps({k: v.tolist() for k, v in model.items()}))
    elif a.model and Path(a.model).is_file():
        model = {k: np.asarray(v) for k, v in json.loads(Path(a.model).read_text()).items()}
    pk = pk[pk.split == a.split] if a.split != "all" else pk
    if a.limit:
        pk = pk.head(a.limit)
    rows, ranks, miss_err = [], [], []
    for r in pk.itertuples(index=False):
        res = rank_formulas(r.precursor_mz, r.ionization, r.mz, r.inten, keep=a.keep, model=model)
        forms = [x[1] for x in res]
        ranks.append(forms.index(r.formula) + 1 if r.formula in forms else 0)
        if r.formula not in forms:
            miss_err.append(true_error_ppm(r.formula, r.precursor_mz, r.ionization))
        s = np.array([x[0] for x in res]) if res else np.zeros(0)
        lse = float(np.log(np.exp(s - s.max()).sum()) + s.max()) if len(s) else 0.0
        for k, (sc, fo, err, ex) in enumerate(res[:a.top], 1):
            rows.append(dict(spec=r.spec, rank=k, formula=fo, score=round(sc, 4), logp=round(sc - lse, 4),
                             err_ppm=round(err, 2), explained=round(ex, 3)))
    pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
    rk = np.array(ranks)
    rep = dict(n=int(len(rk)), top1=round(float((rk == 1).mean()), 3), top2=round(float(((rk > 0) & (rk <= 2)).mean()), 3),
               top5=round(float(((rk > 0) & (rk <= 5)).mean()), 3), not_in_candidates=round(float((rk == 0).mean()), 3),
               ranker="learned" if model is not None else "hand-set",
               missing_true_error_ppm=[round(float(x), 1) for x in sorted(miss_err, key=abs)[:20]])
    print("FORMULA", json.dumps(rep), flush=True)
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
