"""Why kp-v4's PubChem world lost its answers (stage A: the answer in the PubChem shortlist for 1.5 % of molecules).

  1  kp-v3 against kp-v4: per role, the share of answers with a PubChem row, and PubChem rows per molecule
  2  the two PubChem tiers (Ahmed's, used by kp-v3; the popularity dataset's, used by kp-v4): same rows?
  3  for some gold and silver molecules: is the answer in its 10 ppm window in each tier, how big is the window,
     where does it rank by documentation, does RDKit read its SMILES
  python cluster/kp_diag.py --v3 K3 --v4 K4 --queries Q --tier-a DIR --tier-b DIR --pop DIR
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kp_c1 import mol_targets  # noqa: E402


class Tier:
    def __init__(self, d):
        d = Path(d)
        self.mass = np.load(d / "pc_mass.npy", mmap_mode="r")
        self.off = np.load(d / "pc_off.npy", mmap_mode="r")
        self.buf = np.load(d / "pc_smiles.npy", mmap_mode="r")

    def window(self, m, ppm=10.0):
        t = m * ppm * 1e-6
        return int(np.searchsorted(self.mass, m - t)), int(np.searchsorted(self.mass, m + t, "right"))

    def smiles(self, i):
        return bytes(self.buf[int(self.off[i]):int(self.off[i + 1])]).decode("ascii", "replace")


def main():
    ap = argparse.ArgumentParser()
    for k in ("v3", "v4", "queries", "tier_a", "tier_b", "pop"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    q = pd.read_parquet(a.queries, columns=["molecule_id", "role", "inchikey14", "smiles", "precursor_mz", "adduct", "ionization_mode"])
    q["molecule_id"] = q.molecule_id.astype(str)
    role = q.drop_duplicates("molecule_id").set_index("molecule_id").role

    print("== 1  the answer's PubChem row in the candidate table")
    for name, k in (("kp-v3", a.v3), ("kp-v4", a.v4)):
        c = pd.read_parquet(Path(k) / "cands.parquet", columns=["mol", "key", "in_pc", "in_pool", "gen_pc"])
        c["mol"] = c.mol.astype(str)
        ans = c[c.key == c.mol].drop_duplicates("mol").set_index("mol")
        ans["role"] = role.reindex(ans.index).to_numpy()
        npc = c.groupby("mol").in_pc.sum()
        print(f"{name}: answer with a PubChem row {ans.groupby('role').in_pc.mean().round(3).to_dict()} | generated "
              f"{ans.groupby('role').gen_pc.mean().round(3).to_dict()} | PubChem rows per molecule median {int(npc.median())}, "
              f"90 % {int(npc.quantile(0.9))} | rows per molecule median {int(c.groupby('mol').size().median())}")

    print("\n== 2  the two tiers")
    A, B = Tier(a.tier_a), Tier(a.tier_b)
    print("rows", len(A.mass), len(B.mass))
    same_m = all(np.array_equal(A.mass[i:i + 5_000_000], B.mass[i:i + 5_000_000]) for i in range(0, min(len(A.mass), len(B.mass)), 5_000_000))
    same_o = len(A.off) == len(B.off) and all(np.array_equal(A.off[i:i + 5_000_000], B.off[i:i + 5_000_000]) for i in range(0, len(A.off), 5_000_000))
    rng = np.random.default_rng(0)
    pick = rng.integers(0, min(len(A.mass), len(B.mass)), 2000)
    same_s = np.mean([A.smiles(i) == B.smiles(i) for i in pick])
    print(f"same masses {same_m} | same offsets {same_o} | same SMILES at 2000 random rows {same_s:.3f}")
    for i in pick[:3]:
        print(f"  row {i}: A {A.smiles(i)[:70]} | B {B.smiles(i)[:70]} | mass {A.mass[i]:.4f} / {B.mass[i]:.4f}")
    ls = np.load(Path(a.pop) / "pc_lsid.npy", mmap_mode="r"); lp = np.load(Path(a.pop) / "pc_lpmid.npy", mmap_mode="r")
    sy = np.load(Path(a.pop) / "pc_lsynonyms.npy", mmap_mode="r")
    print(f"popularity arrays: {len(ls)} rows, dtypes {ls.dtype} {lp.dtype} {sy.dtype}")

    print("\n== 3  the answer in its window (ik14 of every window row computed here)")
    tg = mol_targets(q)
    c4 = pd.read_parquet(Path(a.v4) / "cands.parquet", columns=["mol", "key", "in_pc"])
    c4["mol"] = c4.mol.astype(str)
    v4pc = c4[c4.key == c4.mol].drop_duplicates("mol").set_index("mol").in_pc
    for r in ("gold", "silver", "bronze"):
        mols = [m for m in role.index[role == r]][: a.n]
        for m in mols:
            ik = set(q.inchikey14[q.molecule_id == m].astype(str))
            smi = q.smiles[q.molecule_id == m].iloc[0]
            mass = float(tg[m])
            out = []
            for name, T in (("A", A), ("B", B)):
                ta, tb = T.window(mass)
                hit = []
                for i in range(ta, min(tb, ta + 60000)):
                    mo = Chem.MolFromSmiles(T.smiles(i))
                    if mo is not None and Chem.MolToInchiKey(mo)[:14] in ik:
                        hit.append(i)
                out.append(f"{name}: window {tb - ta} found {len(hit)}")
                if name == "B" and hit:
                    dv = ls[ta:tb].astype(np.float32) + lp[ta:tb].astype(np.float32) + 0.5 * sy[ta:tb].astype(np.float32)
                    rk = (dv > dv[hit[0] - ta]).sum() + 1
                    out.append(f"doc rank {rk} (doc {dv[hit[0] - ta]:.2f})")
            m_ok = Chem.MolFromSmiles(smi) is not None
            print(f"{r:6s} {m}  mass {mass:.4f}  " + " | ".join(out) + f" | answer SMILES readable {m_ok} | kp-v4 in_pc {bool(v4pc.get(m, False))}")


if __name__ == "__main__":
    main()
