"""Score a DiffMS test run the way the competition does: per molecule, the generated structures (100 samples) are
reduced to unique InChIKey first blocks ordered by how often they were sampled (DiffMS's own ranking), and the true
structure's rank in that list gives top-1 / top-10 and MRR@25. Reported overall and for structures the public
checkpoints may have trained on (seen_public, from diffms_export.py) vs not.
    python diffms_score.py --preds RUN/preds --molecules DATA/molecules.tsv --out RUN/score
"""
import argparse, glob, io, json, os, pickle, re
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ALLOW = {("rdkit.Chem.rdchem", "Mol"), ("copyreg", "_reconstructor"), ("builtins", "object"), ("builtins", "list")}


class _Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOW:
            raise pickle.UnpicklingError(f"not allowed: {module}.{name}")
        return super().find_class(module, name)


def load(p):
    with open(p, "rb") as f:
        return _Safe(f).load()


def ik14(m):
    if m is None:
        return None
    try:
        m = Chem.Mol(m); Chem.SanitizeMol(m)
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", required=True); ap.add_argument("--molecules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="1,5,10,20,50,100", help="also score each molecule's first N samples only")
    a = ap.parse_args()
    mols = pd.read_csv(a.molecules, sep="\t")
    seen = dict(zip(mols.ik14, mols.seen_public))
    curve = [int(x) for x in a.samples.split(",") if x]
    rows = []
    for pp in sorted(glob.glob(os.path.join(a.preds, "*_pred_*.pkl"))):
        tp = pp.replace("_pred_", "_true_")
        preds, trues = load(pp), load(tp)
        for gen, true in zip(preds, trues):
            t = ik14(true)
            keys = [ik14(m) for m in gen]
            valid = [k for k in keys if k]
            order = [k for k, _ in Counter(valid).most_common()]
            r = order.index(t) + 1 if t in order else 0
            row = dict(ik14=t, samples=len(gen), valid=len(valid), unique=len(order), rank=r,
                       seen_public=bool(seen.get(t, False)), top25=";".join(order[:25]))
            for n in curve:                     # the same molecule with only its first n samples
                o = [k for k, _ in Counter([k for k in keys[:n] if k]).most_common()]
                row[f"rank_at_{n}"] = o.index(t) + 1 if t in o else 0
            rows.append(row)
    d = pd.DataFrame(rows)
    rr = np.where((d["rank"] > 0) & (d["rank"] <= 25), 1.0 / d["rank"].clip(lower=1), 0.0)
    d["rr25"] = rr

    def summ(x):
        return dict(n=int(len(x)), top1=round(float((x["rank"] == 1).mean()), 4),
                    top10=round(float(((x["rank"] > 0) & (x["rank"] <= 10)).mean()), 4),
                    mrr25=round(float(x.rr25.mean()), 4), valid=round(float((x.valid / x.samples.clip(lower=1)).mean()), 3),
                    unique_median=float(x.unique.median()))
    rep = {"all": summ(d), "unseen_public": summ(d[~d.seen_public]), "seen_public": summ(d[d.seen_public])}
    rep["by_samples"] = {}
    for n in curve:                             # accuracy if only n samples were drawn (time ~ n)
        rk = d[f"rank_at_{n}"]
        rep["by_samples"][n] = dict(top1=round(float((rk == 1).mean()), 4),
                                    top10=round(float(((rk > 0) & (rk <= 10)).mean()), 4),
                                    mrr25=round(float(np.where((rk > 0) & (rk <= 25), 1.0 / rk.clip(lower=1), 0).mean()), 4))
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, "per_molecule.csv"), index=False)
    json.dump(rep, open(os.path.join(a.out, "score.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
