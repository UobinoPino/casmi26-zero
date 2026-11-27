"""Re-rank an MS2Mol-style model's candidates by how much of the spectrum their bond cleavages explain, without
decoding again: reads the candidates an eval saved (ms2mol.py eval -> candidates.parquet), adds each unique
structure's fragment-explanation score (casmi26.fragments: one- and two-cut fragments, +-2 H, MetFrag peak weights),
ranks by  beam score + w * explained  for each w, and reports top-1 / top-10 / MRR@25 per w (w = 0 is the eval).
    python ms2mol_rescore.py --cands RUN/EVAL/candidates.parquet --data DATA [--weights 0,0.5,1,2,4,8]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.fragments import explained_weighted, fragment_masses
from ms2mol import ik14, plain_smiles


def frag_score(smiles, mz, inten, prec, tol=0.01):
    mz, inten = np.asarray(mz, float), np.asarray(inten, float)
    keep = mz < prec - 0.5
    return explained_weighted(fragment_masses(smiles), mz[keep], inten[keep], +1, tol=tol)


def rank_scores(c, w):
    """c: one molecule's unique candidates (ik14, beam, frag). Keys best first."""
    s = c.beam + w * c.frag
    return list(c.ik14.values[np.argsort(-s.values, kind="stable")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="0,0.5,1,2,4,8"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    D = Path(a.data)
    c = pd.read_parquet(a.cands)
    pk = pd.read_parquet(D / "peaks.parquet").set_index("spec")
    lab = pd.read_csv(D / "labels.tsv", sep="\t", usecols=["spec", "smiles"])
    pm = Path(a.cands).with_name("per_molecule.csv")          # every molecule the eval tested, candidates or not
    tested = set(pd.read_csv(pm).spec) if pm.is_file() else set(c.spec)
    truth = {s: ik14(plain_smiles(x) or x) for s, x in zip(lab.spec, lab.smiles) if s in tested}
    c = c[c.ik14.notna()].sort_values("beam_score", ascending=False).drop_duplicates(["spec", "ik14"])
    c = c.rename(columns={"beam_score": "beam"})
    c["frag"] = [frag_score(s, pk.at[sp, "mz"], pk.at[sp, "inten"], pk.at[sp, "precursor_mz"])
                 for sp, s in zip(c.spec, c.smiles)]
    specs = sorted(truth)
    groups = dict(tuple(c.groupby("spec")))
    rep = {"molecules": len(specs), "candidates_per_molecule": round(len(c) / max(len(specs), 1), 1),
           "frag_true_vs_other": None, "by_weight": {}}
    tf = c[c.ik14 == c.spec.map(truth)].frag
    of = c[c.ik14 != c.spec.map(truth)].frag
    rep["frag_true_vs_other"] = [round(float(tf.mean()), 3) if len(tf) else None, round(float(of.mean()), 3)]
    for w in [float(x) for x in a.weights.split(",")]:
        ranks = []
        for sp in specs:
            keys = rank_scores(groups[sp], w) if sp in groups else []
            ranks.append(keys.index(truth[sp]) + 1 if truth[sp] in keys else 0)
        rk = np.array(ranks)
        rep["by_weight"][w] = dict(top1=round(float((rk == 1).mean()), 4),
                                   top10=round(float(((rk > 0) & (rk <= 10)).mean()), 4),
                                   mrr25=round(float(np.where((rk > 0) & (rk <= 25), 1 / np.clip(rk, 1, None), 0).mean()), 4))
    print("RESCORE", json.dumps(rep), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
