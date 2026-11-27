"""Where an MS2Mol-style test score comes from: per held-out molecule, its Tanimoto similarity (Morgan r=2, 2048 bits)
to the most similar training structure, whether it has rings, its size; hit rates (rank 1, top 10, MRR@25) by band.
If the hits sit among molecules with near-identical training relatives, the score says little about truly new ones.
    python ms2mol_analyze.py --data DATA --eval RUN/eval-b25 --out RUN/eval-b25/analysis.json
"""
import argparse, json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-data", default="", help="the model's training export, when --data is another set")
    a = ap.parse_args()
    mol = pd.read_csv(f"{a.data}/molecules.tsv", sep="\t")
    ev = pd.read_csv(f"{a.eval}/per_molecule.csv")
    trm = pd.read_csv(f"{a.train_data}/molecules.tsv", sep="\t") if a.train_data else mol
    tr = trm[trm.split == "train"]
    tr_fps = [f for f in map(fp, tr.smiles) if f is not None]
    te = ev.merge(mol[["ik14", "smiles", "scaffold"]], on="ik14", how="left")
    sims, heavy = [], []
    for s in te.smiles:
        f = fp(s)
        sims.append(max(DataStructs.BulkTanimotoSimilarity(f, tr_fps)) if f is not None else np.nan)
        m = Chem.MolFromSmiles(s); heavy.append(m.GetNumHeavyAtoms() if m is not None else np.nan)
    te["nn_sim"], te["heavy"] = sims, heavy
    te["acyclic"] = te.scaffold.astype(str).str.startswith("acyclic:")
    te["rr"] = np.where((te["rank"] > 0) & (te["rank"] <= 25), 1.0 / te["rank"].clip(lower=1), 0.0)

    def summ(g):
        return dict(n=int(len(g)), top1=round(float((g["rank"] == 1).mean()), 3),
                    top10=round(float(((g["rank"] > 0) & (g["rank"] <= 10)).mean()), 3), mrr25=round(float(g.rr.mean()), 3))
    te["in_training"] = te.ik14.isin(set(tr.ik14))
    rep = {"all": summ(te)}
    rep["by_in_training"] = {("structure in training" if k else "new structure"): summ(g) for k, g in te.groupby("in_training")}
    rep["by_nearest_train_similarity"] = {
        str(k): summ(g) for k, g in te.groupby(pd.cut(te.nn_sim, [0, 0.4, 0.55, 0.7, 0.85, 1.0001]), observed=True)}
    rep["by_rings"] = {("acyclic" if k else "has rings"): summ(g) for k, g in te.groupby("acyclic")}
    rep["by_heavy_atoms"] = {str(k): summ(g) for k, g in te.groupby(pd.cut(te.heavy, [0, 15, 25, 35, 50, 200]), observed=True)}
    rep["nearest_train_similarity_quantiles"] = {str(q): round(float(te.nn_sim.quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    hits = te[te["rank"] == 1].sort_values("nn_sim")
    rep["rank1_hits_least_similar"] = [dict(smiles=s, nn_sim=round(float(x), 3), heavy=int(h))
                                       for s, x, h in zip(hits.smiles.head(8), hits.nn_sim.head(8), hits.heavy.head(8))]
    te.drop(columns=["top25"]).to_csv(a.out.replace(".json", ".csv"), index=False)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
