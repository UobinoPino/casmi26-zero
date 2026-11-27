"""A split that tests the de novo model the way the board does: on natural products that are in no database and have
no close relative in training.

The Murcko split's held-out score (m4a 0.229) did not predict the board (m4a alone, no training-set and no pool
structure: 0.003): held-out molecules keep near-identical relatives in training, and the model answers by recalling
them. Here the test structures are the real absent ones (src/casmi26/c3r_keys.txt: NP-like Enveda structures in
neither PubChem nor COCONUT, measured on the test's instrument), in two halves (crc32 of the key):
  test       hard: every other structure with Morgan (r=2, 2048 bits) Tanimoto >= --margin (0.6) to one of them is
             taken out of training too (split "margin"): no relative to recall
  test_easy  nothing else removed: what the Murcko split measured
All entries (adducts) of a test structure leave training. Everything else keeps its split (old test -> train).
Writes DATA/splits/split_novel.tsv (name, split) and DATA/splits/split_novel.json (sizes; each half's similarity to
its nearest training structure before and after). The pair (test, test_easy) of one model shows how much of a score
is recall; the board is the hard half.
    python ms2mol_novel_split.py --data DATA --keys c3r_keys.txt [--margin 0.6]
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


def fingerprints(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def nearest(q_fps, t_fps):
    """For each query fingerprint, its highest Tanimoto to the targets; and per target, its highest to the queries."""
    from rdkit import DataStructs
    best_q, best_t = np.zeros(len(q_fps)), np.zeros(len(t_fps))
    for i, q in enumerate(q_fps):
        if q is None or not t_fps:
            continue
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(q, t_fps))
        best_q[i] = s.max()
        np.maximum(best_t, s, out=best_t)
    return best_q, best_t


def novel_split(d: pd.DataFrame, keys: set, margin: float) -> tuple[pd.DataFrame, dict]:
    """d: name, split, ik14, smiles (one row per entry). Returns (name, split) and the report."""
    d = d.copy()
    is_test = d.ik14.isin(keys)
    hard = is_test & d.ik14.map(lambda k: zlib.crc32(str(k).encode()) % 2 == 0)
    easy = is_test & ~hard
    st = d.drop_duplicates("ik14").set_index("ik14").smiles
    hard_keys, easy_keys = sorted(set(d.ik14[hard])), sorted(set(d.ik14[easy]))
    rest_keys = sorted(set(d.ik14[~is_test]))
    rest_fp = fingerprints(st.loc[rest_keys])
    ok = [i for i, f in enumerate(rest_fp) if f is not None]
    rest_keys, rest_fp = [rest_keys[i] for i in ok], [rest_fp[i] for i in ok]
    hq, ht = nearest(fingerprints(st.loc[hard_keys]), rest_fp)
    eq, _ = nearest(fingerprints(st.loc[easy_keys]), rest_fp)
    drop = {k for k, s in zip(rest_keys, ht) if s >= margin}
    keep_fp = [f for k, f in zip(rest_keys, rest_fp) if k not in drop]
    hq2, _ = nearest(fingerprints(st.loc[hard_keys]), keep_fp)
    new = np.where(d.split.eq("val"), "val", "train")
    new = np.where(d.ik14.isin(drop), "margin", new)
    new = np.where(easy, "test_easy", np.where(hard, "test", new))
    q = lambda v: {str(p): round(float(np.quantile(v, p)), 3) for p in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(v) else {}
    rep = dict(margin=margin, entries=pd.Series(new).value_counts().to_dict(),
               structures=dict(test=len(hard_keys), test_easy=len(easy_keys), margin=len(drop),
                               train=int(d.ik14[new == "train"].nunique())),
               nearest_training_similarity=dict(test_before=q(hq), test_after=q(hq2), test_easy=q(eq)),
               keys_given=len(keys), keys_found=len(hard_keys) + len(easy_keys))
    return pd.DataFrame({"name": d.name, "split": new}), rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--keys", required=True)
    ap.add_argument("--margin", type=float, default=0.6)
    a = ap.parse_args()
    data = Path(a.data)
    keys = {x.strip() for x in Path(a.keys).read_text().split("\n") if x.strip() and not x.startswith("#")}
    lab = pd.read_csv(data / "labels.tsv", sep="\t")
    sp = pd.read_csv(data / "splits" / "split.tsv", sep="\t")
    mol = pd.read_csv(data / "molecules.tsv", sep="\t", usecols=["spec", "ik14"])
    d = lab[["spec", "smiles"]].merge(sp, left_on="spec", right_on="name").merge(mol, on="spec")
    out, rep = novel_split(d, keys, a.margin)
    assert rep["structures"]["test"] >= 50, f"only {rep['structures']['test']} hard test structures: wrong keys file?"
    out.to_csv(data / "splits" / "split_novel.tsv", sep="\t", index=False)
    (data / "splits" / "split_novel.json").write_text(json.dumps(rep, indent=1))
    print("NOVEL SPLIT", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
