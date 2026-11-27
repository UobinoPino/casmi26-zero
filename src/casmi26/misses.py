"""The miss panel: every local class-2 miss, what beat the answer, and how the two structures relate.

    uv run casmi26-misses experiments/validate/<run>.csv [--out misses.csv]

For each C2 / C2h molecule whose answer is not first (validate records the winner and the top 5),
the answer and the winner are compared: same formula or not; ECFP4 Tanimoto; the maximum common
substructure as a share of the answer; whether they are built from the same pieces (ring systems and
chains left after cutting every acyclic bond at a ring) joined differently (a regio-isomer: a substituent or
a sugar moved), share only the ring systems, or differ in rings; and the compound family
(glycoside, flavonoid, terpenoid, alkaloid, peptide, ...). The table says which kind of isomer error dominates, which is what the
next feature has to separate; the CSV lists every miss for inspection.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = {  # first match wins
    "glycoside": "[OX2;R]1[CX4;R][CX4;R][CX4;R][CX4;R][CX4;R]1",
    "flavonoid": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "flavonoid*": "c1ccc(cc1)C1CC(=O)c2ccccc2O1",
    "coumarin": "O=c1ccc2ccccc2o1",
    "indole alkaloid": "c1ccc2[nH]ccc2c1",
    "alkaloid": "[NX3;!$(N-C=O);!$(N-S(=O)=O)]",
    "peptide": "[NX3][CX4][CX3](=O)[NX3][CX4][CX3]=O",
    "fatty acyl": "[CH2][CH2][CH2][CH2][CH2][CX3](=O)[OX2]",
    "phenylpropanoid": "c1ccccc1C=CC(=O)",
    "terpenoid": "[CX4;R](C)(C)[CX4;R]",
}


@lru_cache(maxsize=1)
def _patterns():
    from rdkit import Chem

    return {k: Chem.MolFromSmarts(v) for k, v in FAMILIES.items()}


def family(mol) -> str:
    for name, patt in _patterns().items():
        if patt is not None and mol.HasSubstructMatch(patt):
            return name
    return "other"


def pieces(mol) -> tuple[list[str], list[str]]:
    """(ring systems, chains): canonical SMILES of the parts left after cutting every acyclic bond
    that touches a ring (ring-substituent and ring-ring links), sorted. Same pieces joined differently = a regio-isomer (a substituent or a sugar
    moved)."""
    from rdkit import Chem

    bonds = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing()
             and (b.GetBeginAtom().IsInRing() or b.GetEndAtom().IsInRing())]  # chains stay whole
    frag = Chem.FragmentOnBonds(mol, bonds, addDummies=False) if bonds else mol
    rings, chains = [], []
    for part in Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False):
        try:
            smi = Chem.MolToSmiles(part)
        except Exception:  # noqa: BLE001
            smi = "?"
        Chem.FastFindRings(part)
        (rings if part.GetRingInfo().NumRings() else chains).append(smi)
    return sorted(rings), sorted(chains)


def relation(truth: str, winner: str, mcs_timeout: int = 2) -> dict:
    """How the winner relates to the answer."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, rdFMCS
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    a, b = Chem.MolFromSmiles(truth), Chem.MolFromSmiles(winner)
    if a is None or b is None:
        return {"relation": "unreadable"}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tan = DataStructs.TanimotoSimilarity(gen.GetFingerprint(a), gen.GetFingerprint(b))
    mcs = rdFMCS.FindMCS([a, b], timeout=mcs_timeout, ringMatchesRingOnly=True,
                         completeRingsOnly=True)  # fmt: skip
    share = mcs.numAtoms / max(a.GetNumHeavyAtoms(), 1)
    (ra, ca), (rb, cb) = pieces(a), pieces(b)
    if CalcMolFormula(a) != CalcMolFormula(b):
        rel = "different formula"
    elif ra == rb and ca == cb:
        rel = "same pieces, other attachment"  # regio-isomer: a substituent / sugar moved
    elif ra == rb:
        rel = "same rings, other side chains"
    elif len(ra) == len(rb):
        rel = "other ring systems"
    else:
        rel = "ring count differs"
    return {"relation": rel, "tanimoto": tan, "mcs_share": share, "family": family(a),
            "winner_family": family(b), "same_family": family(a) == family(b)}  # fmt: skip


def panel(frame: pd.DataFrame, classes=("C2", "C2h")) -> pd.DataFrame:
    rows = []
    for r in frame.itertuples(index=False):
        if r[frame.columns.get_loc("class")] not in classes:
            continue
        rank = r.rank if hasattr(r, "rank") else np.nan
        winner = getattr(r, "winner_smiles", None)
        if (isinstance(rank, float) and rank == 1.0) or not isinstance(winner, str):
            continue
        rows.append({"class": r[frame.columns.get_loc("class")], "molecule": r.molecule,
                     "rank": rank, "smiles": r.smiles, "winner": winner,
                     **relation(r.smiles, winner)})  # fmt: skip
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Classify the local class-2 misses")
    parser.add_argument("run", type=Path, help="casmi26-validate CSV (v0.16 or later)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.run)
    if "winner_smiles" not in frame:
        raise SystemExit("this run has no winner_smiles: rerun casmi26-validate with v0.16+")
    out = panel(frame)
    n2 = int(frame["class"].isin(["C2", "C2h"]).sum())
    print(f"{len(out)} misses among {n2} class-2 molecules")
    if len(out):
        summary = out.groupby("relation").agg(n=("molecule", "size"), tanimoto=("tanimoto", "mean"),
                                              mcs=("mcs_share", "mean"),
                                              rank=("rank", "median"))  # fmt: skip
        print(summary.sort_values("n", ascending=False).round(3).to_string())
        fam = out.groupby("family").agg(n=("molecule", "size"),
                                        same_family=("same_family", "mean"))  # fmt: skip
        print("\nanswer's family (misses):")
        print(fam.sort_values("n", ascending=False).round(3).to_string())
    path = args.out or args.run.with_name(args.run.stem + "_misses.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path}")
    return out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
