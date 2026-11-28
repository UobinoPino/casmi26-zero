"""Lane 4 of the new pipeline: the derivatives of a known compound.

Many answers of the test are in no database and still are close relatives of a compound that is: the same skeleton
with a hydroxyl more, a methyl less, a sugar or an acid attached. This module writes those relatives down. A rule is
one such modification of natural products (the list below, with the change in formula each one makes); every rule has
the rule that undoes it. `neighbours` applies every rule once at every site of a structure; `derive` gives the
structures one or two rules away from a parent whose mass is the query's. Which parents a query gets, and what the
lane is worth on the bench, is casmi26.zero.lane4.

Identity here is the first block of the InChIKey of the structure as generated (stereo ignored: the first block does
not hold it). The metric also canonicalises the tautomer, which costs from milliseconds to a fifth of a second per
structure: the lists that reach a submission get the metric's key there, the thousands of derivatives do not.

    python -m casmi26.zero.derive rules
    python -m casmi26.zero.derive show "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12" [--mass 464.0955]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from casmi26.chem import MONOISOTOPIC
from casmi26.chem import H as H_MASS

ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
EL_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
EL_MASS = np.array([H_MASS if e == "H" else MONOISOTOPIC[e] for e in ELEMENTS])
MAX_HEAVY = 120                           # larger structures are left alone (seconds each, and never an answer here)
MAX_STEP = 400                            # products kept of one rule on one structure
_S: dict = {}

# ---- the rules ------------------------------------------------------------------------------------------------
# Where a group can sit: (what the site looks like before, the same atom after). O: a hydroxyl; Oa: a hydroxyl that is
# not an acid's; N: an amine with a hydrogen; c: an aromatic carbon with a hydrogen; A: a carboxylic acid, whose
# hydroxyl the group replaces (an amide).
SITES = {
    "O": ("[OX2H1;!$(O[S,P]):1]", "[O:1]"),
    "Oa": ("[OX2H1;!$(OC=[O,S,N]);!$(O[S,P]):1]", "[O:1]"),
    "N": ("[NX3;!H0;!$(N[C,S,P]=[O,S,N]);!$(N-[O,N]):1]", "[N:1]"),
    "c": ("[cH:1]", "[c:1]"),
    "A": ("[CX3;$(C[#6]):1](=[OX1:2])[OX2H1]", "[C:1](=[O:2])"),
}
PROBE = {"O": "OCC", "Oa": "OCC", "N": "NCC", "c": "c1ccccc1", "A": "CC(=O)O"}

# name: (the group from its first atom on, the sites it sits on). Sugars are written without stereo: glucose, galactose
# and mannose are one group here, as they are one answer for the metric.
GROUPS = {
    # sugars
    "hexose": ("C1OC(CO)C(O)C(O)C1O", ("O", "c")),
    "deoxyhexose": ("C1OC(C)C(O)C(O)C1O", ("O",)),
    "pentose": ("C1OCC(O)C(O)C1O", ("O",)),
    "pentofuranose": ("C1OC(CO)C(O)C1O", ("O",)),
    "apiose": ("C1OCC(O)(CO)C1O", ("O",)),
    "hexuronic": ("C1OC(C(=O)O)C(O)C(O)C1O", ("O",)),
    "dideoxyhexose": ("C1CC(O)C(O)C(C)O1", ("O",)),
    "acetylhexosamine": ("C1OC(CO)C(O)C(O)C1NC(C)=O", ("O",)),
    # acids, as esters and some as amides
    "formyl": ("C=O", ("Oa", "N")),
    "acetyl": ("C(C)=O", ("Oa", "N")),
    "propionyl": ("C(=O)CC", ("Oa",)),
    "butyryl": ("C(=O)CCC", ("Oa",)),
    "isobutyryl": ("C(=O)C(C)C", ("Oa",)),
    "isovaleryl": ("C(=O)CC(C)C", ("Oa",)),
    "methylbutyryl": ("C(=O)C(C)CC", ("Oa",)),
    "tigloyl": ("C(=O)C(C)=CC", ("Oa",)),
    "senecioyl": ("C(=O)C=C(C)C", ("Oa",)),
    "malonyl": ("C(=O)CC(=O)O", ("Oa",)),
    "succinyl": ("C(=O)CCC(=O)O", ("Oa",)),
    "hmg": ("C(=O)CC(C)(O)CC(=O)O", ("Oa",)),
    "benzoyl": ("C(=O)c1ccccc1", ("Oa", "N")),
    "hydroxybenzoyl": ("C(=O)c1ccc(O)cc1", ("Oa",)),
    "protocatechuoyl": ("C(=O)c1ccc(O)c(O)c1", ("Oa",)),
    "vanilloyl": ("C(=O)c1ccc(O)c(OC)c1", ("Oa",)),
    "syringoyl": ("C(=O)c1cc(OC)c(O)c(OC)c1", ("Oa",)),
    "galloyl": ("C(=O)c1cc(O)c(O)c(O)c1", ("Oa",)),
    "cinnamoyl": ("C(=O)C=Cc1ccccc1", ("Oa", "N")),
    "coumaroyl": ("C(=O)C=Cc1ccc(O)cc1", ("Oa", "N")),
    "caffeoyl": ("C(=O)C=Cc1ccc(O)c(O)c1", ("Oa", "N")),
    "feruloyl": ("C(=O)C=Cc1ccc(O)c(OC)c1", ("Oa", "N")),
    "sinapoyl": ("C(=O)C=Cc1cc(OC)c(O)c(OC)c1", ("Oa", "N")),
    # the rest
    "sulfate": ("S(=O)(=O)O", ("Oa",)),
    "phosphate": ("P(=O)(O)O", ("Oa",)),
    "ethyl": ("CC", ("O",)),
    "prenyl": ("CC=C(C)C", ("Oa", "c")),
    "geranyl": ("CC=C(C)CCC=C(C)C", ("Oa", "c")),
    # amines an acid makes an amide with
    "glycine": ("NCC(=O)O", ("A",)),
    "alanine": ("NC(C)C(=O)O", ("A",)),
    "valine": ("NC(C(C)C)C(=O)O", ("A",)),
    "leucine": ("NC(CC(C)C)C(=O)O", ("A",)),
    "isoleucine": ("NC(C(C)CC)C(=O)O", ("A",)),
    "proline": ("N1CCCC1C(=O)O", ("A",)),
    "phenylalanine": ("NC(Cc1ccccc1)C(=O)O", ("A",)),
    "tyrosine": ("NC(Cc1ccc(O)cc1)C(=O)O", ("A",)),
    "tryptophan": ("NC(Cc1c[nH]c2ccccc12)C(=O)O", ("A",)),
    "aspartate": ("NC(CC(=O)O)C(=O)O", ("A",)),
    "glutamate": ("NC(CCC(=O)O)C(=O)O", ("A",)),
    "glutamine": ("NC(CCC(N)=O)C(=O)O", ("A",)),
    "taurine": ("NCCS(=O)(=O)O", ("A",)),
    "tyramine": ("NCCc1ccc(O)cc1", ("A",)),
    "dopamine": ("NCCc1ccc(O)c(O)c1", ("A",)),
    "tryptamine": ("NCCc1c[nH]c2ccccc12", ("A",)),
    "putrescine": ("NCCCCN", ("A",)),
    "isobutylamine": ("NCC(C)C", ("A",)),
    "piperidine": ("N1CCCCC1", ("A",)),
    "pyrrolidine": ("N1CCCC1", ("A",)),
}

# name: (the name of the rule that undoes it, reaction SMARTS, a small molecule the first reaction applies to). A
# reaction keeps the molecule in one piece; all the reactions of a rule change the formula in the same way.
_PRENYL = "[c:1]([OX2H1:2]):[c:3][CH2:4][CH:5]=[C:6]([CH3:7])[CH3:8]"
SIMPLE = {
    "hydroxy": ("dehydroxy", ("[cH:1]>>[c:1]O", "[C;X4;!H0;!$(C[OX2H1]):1]>>[C:1]O"), "c1ccccc1"),
    "dehydroxy": ("hydroxy", ("[c:1][OX2H1]>>[c:1]", "[C;X4:1][OX2H1]>>[C:1]"), "Oc1ccccc1"),
    "epoxy": ("deepoxy", ("[C;X3:1]=[C;X3:2]>>[C:1]1O[C:2]1",), "CC=CC"),
    "deepoxy": ("epoxy", ("[C;X4:1]1[OX2][C;X4:2]1>>[C:1]=[C:2]",), "CC1OC1C"),
    "oxide": ("deoxide", ("[NX3;H0;!$(N[C,S,P]=[O,S,N]);!$(N-[O,N]):1]>>[N+:1][O-]", "[SX2;$(S([#6])[#6]):1]>>[S:1]=O"), "CN(C)C"),
    "deoxide": ("oxide", ("[NX4+:1][OX1-]>>[N+0:1]", "[SX3;$(S([#6])[#6]):1]=[OX1]>>[S:1]"), "C[N+](C)(C)[O-]"),
    "aldox": ("dealdox", ("[CH1;X3;$(C[#6]):1]=[OX1:2]>>[C:1](=[O:2])O",), "CC=O"),                  # an aldehyde to its acid
    "dealdox": ("aldox", ("[CH0;X3;$(C[#6]):1](=[OX1:2])[OX2H1]>>[CH1:1]=[O:2]",), "CC(=O)O"),
    "oxo": ("deoxo", ("[CH2;X4:1]>>[CH0:1]=O", "[CH3;X4:1]>>[CH1:1]=O"), "CCC"),
    "deoxo": ("oxo", ("[CH0;X3;$(C([#6])[#6]):1]=[OX1]>>[CH2:1]", "[CH1;X3;$(C[#6]):1]=[OX1]>>[CH3:1]"), "CC(=O)C"),
    "methyl": ("demethyl", ("[OX2H1;!$(O[S,P]):1]>>[O:1]C", "[NX3;!H0;!$(N[C,S,P]=[O,S,N]);!$(N-[O,N]):1]>>[N:1]C", "[nH:1]>>[nH0:1]C",
                            "[cH:1]>>[c:1]C", "[C;X4;!H0:1]>>[C:1]C", "[C;X3;!H0;$(C=C):1]>>[C:1]C"), "OCC"),
    "demethyl": ("methyl", ("[OX2:1][CH3]>>[O:1]", "[NX3:1][CH3]>>[N:1]", "[n:1][CH3]>>[nH:1]", "[c:1][CH3]>>[c:1]", "[C:1][CH3]>>[C:1]"), "COCC"),
    "methoxy": ("demethoxy", ("[cH:1]>>[c:1]OC",), "c1ccccc1"),
    "demethoxy": ("methoxy", ("[c:1][OX2][CH3]>>[c:1]",), "COc1ccccc1"),
    # a CH2 more or less in an open chain (homologues), and two at once (the chains fatty acids build)
    "homolog": ("dehomolog", ("[*:1]!@[CH2;X4:2]>>[*:1]C[C:2]",), "CCCC"),
    "dehomolog": ("homolog", ("[*:1]!@[CH2;X4;!R]!@[CH2;X4:2]>>[*:1][C:2]",), "CCCCC"),
    "elongate": ("shorten", ("[*:1]!@[CH2;X4:2]>>[*:1]CC[C:2]",), "CCCC"),
    "shorten": ("elongate", ("[*:1]!@[CH2;X4;!R]!@[CH2;X4;!R]!@[CH2;X4:2]>>[*:1][C:2]",), "CCCCCC"),
    "hydrogen": ("dehydrogen", ("[C;X3:1]=[C;X3:2]>>[C:1][C:2]", "[CH0;X3;$(C([#6])[#6]):1]=[OX1:2]>>[CH1:1][O:2]",
                                "[CH1;X3;$(C[#6]):1]=[OX1:2]>>[CH2:1][O:2]"), "CC=CC"),
    "dehydrogen": ("hydrogen", ("[C;X4;!H0:1][C;X4;!H0:2]>>[C:1]=[C:2]", "[CH1;X4:1][OX2H1:2]>>[CH0:1]=[O:2]", "[CH2;X4:1][OX2H1:2]>>[CH1:1]=[O:2]"),
                   "CCCC"),
    "water": ("dewater", ("[C;X3:1]=[C;X3:2]>>[C:1][C:2]O", "[C:1](=[O:2])[OX2;R:3][C:4]>>([C:1](=[O:2])O.[O:3][C:4])",
                          "[C;X4:1]1[OX2:2][C;X4:3]1>>[C:1]([O:2])[C:3]O"), "CC=CC"),
    "dewater": ("water", ("[C;X4;!H0:1][C;X4:2][OX2H1]>>[C:1]=[C:2]", "([C;X3:1](=[O:2])[OX2H1].[OX2H1:3][C:4])>>[C:1](=[O:2])[O:3][C:4]"), "CCC(O)C"),
    "carboxy": ("decarboxy", ("[cH:1]>>[c:1]C(=O)O", "[C;X4;!H0:1]>>[C:1]C(=O)O"), "c1ccccc1"),
    "decarboxy": ("carboxy", ("[#6:1][CX3](=O)[OX2H1]>>[#6:1]",), "OC(=O)c1ccccc1"),
    "acid": ("deacid", ("[CH2;X4:1][OX2H1:2]>>[CH0:1](=O)[O:2]",), "OCCC"),                        # CH2OH to COOH
    "deacid": ("acid", ("[CH0;X3;$(C[#6]):1](=[OX1])[OX2H1:2]>>[CH2:1][O:2]",), "OC(=O)CC"),
    "amide": ("deamide", ("[CX3;$(C[#6]):1](=[OX1:2])[OX2H1]>>[C:1](=[O:2])N",), "CC(=O)O"),         # an acid to its primary amide
    "deamide": ("amide", ("[CX3;$(C[#6]):1](=[OX1:2])[NX3H2]>>[C:1](=[O:2])O",), "CC(N)=O"),
    "chloro": ("dechloro", ("[cH:1]>>[c:1]Cl",), "c1ccccc1"),
    "dechloro": ("chloro", ("[c:1]Cl>>[c:1]",), "Clc1ccccc1"),
    "bromo": ("debromo", ("[cH:1]>>[c:1]Br",), "c1ccccc1"),
    "debromo": ("bromo", ("[c:1]Br>>[c:1]",), "Brc1ccccc1"),
    # two neighbouring oxygens of an aromatic ring closed into a methylenedioxy bridge: from two hydroxyls (a carbon
    # more), or from a hydroxyl and a methoxyl (two hydrogens less, the way plants make it)
    "bridge": ("unbridge", ("[c:1]([OX2H1:2]):[c:3][OX2H1:4]>>[c:1]1:[c:3][O:4]C[O:2]1",), "Oc1ccccc1O"),
    "unbridge": ("bridge", ("[c:1]1:[c:3][OX2:4][CH2][OX2:2]1>>[c:1]([O:2]):[c:3][O:4]",), "c1ccc2OCOc2c1"),
    "close": ("open", ("[c:1]([OX2H1:2]):[c:3][OX2:4][CH3:5]>>[c:1]1:[c:3][O:4][C:5][O:2]1",), "COc1ccccc1O"),
    "open": ("close", ("[c:1]1:[c:3][OX2:4][CH2:5][OX2:2]1>>[c:1]([O:2]):[c:3][O:4][C:5]",), "c1ccc2OCOc2c1"),
    # a prenyl next to a hydroxyl closed into a ring (a dimethylchromene, two hydrogens less; a dimethylchroman, an
    # isomer), and a chalcone closed into its flavanone (an isomer)
    "pyran": ("unpyran", (_PRENYL + ">>[c:1]1:[c:3][C:4]=[C:5][C:6]([C:7])([C:8])[O:2]1",), "CC(C)=CCc1ccccc1O"),
    "unpyran": ("pyran", ("[c:1]1:[c:3][CH:4]=[CH:5][C:6]([CH3:7])([CH3:8])[OX2:2]1>>[c:1]([O:2]):[c:3][C:4][C:5]=[C:6]([C:7])[C:8]",),
                "CC1(C)C=Cc2ccccc2O1"),
    "chroman": ("unchroman", (_PRENYL + ">>[c:1]1:[c:3][C:4][C:5][C:6]([C:7])([C:8])[O:2]1",), "CC(C)=CCc1ccccc1O"),
    "unchroman": ("chroman", ("[c:1]1:[c:3][CH2:4][CH2:5][C:6]([CH3:7])([CH3:8])[OX2:2]1>>[c:1]([O:2]):[c:3][C:4][C:5]=[C:6]([C:7])[C:8]",),
                  "CC1(C)CCc2ccccc2O1"),
    "flavanone": ("chalcone", ("[c:1]([OX2H1:2]):[c:3][C:4](=[O:5])[CH:6]=[CH:7][c:8]>>[c:1]1:[c:3][C:4](=[O:5])[C:6][C:7]([c:8])[O:2]1",),
                  "O=C(C=Cc1ccccc1)c1ccccc1O"),
    "chalcone": ("flavanone", ("[c:1]1:[c:3][C:4](=[O:5])[CH2:6][CH:7]([c:8])[OX2:2]1>>[c:1]([O:2]):[c:3][C:4](=[O:5])[C:6]=[C:7][c:8]",),
                 "O=C1CC(c2ccccc2)Oc2ccccc21"),
}
LACTONE = (5, 6, 7)                       # ring sizes a hydroxy acid closes into


@dataclass(frozen=True)
class Rule:
    name: str
    inverse: str
    kind: str                 # "simple": reactions; "add": a group put on a site; "cut": a group taken off
    delta: tuple              # the change in the formula, over ELEMENTS
    mass: float


def _vector(mol) -> np.ndarray:
    v = np.zeros(len(ELEMENTS), np.int64)
    for a in mol.GetAtoms():
        i = EL_INDEX.get(a.GetSymbol())
        if i is None:
            return np.full(len(ELEMENTS), -1, np.int64)
        v[i] += 1
        v[1] += a.GetTotalNumHs()
    return v


@lru_cache(maxsize=1)
def _book() -> dict:
    """Everything compiled once per process: the rules, their reactions, the groups by their own SMILES."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rules, rxns, groups = {}, {}, {}
    for name, (frag, sites) in GROUPS.items():
        made = {site: AllChem.ReactionFromSmarts(f"{SITES[site][0]}>>{SITES[site][1]}{frag}") for site in sites}
        # the group's change in formula: what one application adds to a small molecule
        base = Chem.MolFromSmiles(PROBE[sites[0]])
        prod = made[sites[0]].RunReactants((base,))[0][0]
        Chem.SanitizeMol(prod)
        delta = _vector(prod) - _vector(base)
        dummy = Chem.MolFromSmiles("*" + frag)
        groups[name] = {"sites": sites, "rxns": made, "heavy": dummy.GetNumHeavyAtoms(), "smiles": Chem.MolToSmiles(dummy), "first": frag[0]}
        mass = float(delta @ EL_MASS)
        rules["+" + name] = Rule("+" + name, "-" + name, "add", tuple(int(x) for x in delta), mass)
        rules["-" + name] = Rule("-" + name, "+" + name, "cut", tuple(int(-x) for x in delta), -mass)
    for name, (inverse, smarts, probe) in SIMPLE.items():
        made = [AllChem.ReactionFromSmarts(x) for x in smarts]
        base = Chem.MolFromSmiles(probe)
        prod = made[0].RunReactants((base,))[0][0]
        Chem.SanitizeMol(prod)
        delta = _vector(prod) - _vector(base)
        rxns[name] = made
        rules[name] = Rule(name, inverse, "simple", tuple(int(x) for x in delta), float(delta @ EL_MASS))
    for r in rules.values():                                         # every rule is undone by a rule of the list
        back = rules[r.inverse]
        assert back.inverse == r.name and tuple(-x for x in back.delta) == r.delta, (r.name, r.inverse)
    return {"rules": rules, "rxns": rxns, "groups": groups}


def rules() -> dict:
    """{name: Rule}. A group gives two rules, "+name" (put on) and "-name" (taken off)."""
    return _book()["rules"]


def read(smiles):
    """The structure as the rules read it: stereo dropped (it is not part of an answer's identity); None when RDKit
    cannot read it, when it is more than one piece, or holds an element the rules do not count."""
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumHeavyAtoms() < 2 or mol.GetNumHeavyAtoms() > MAX_HEAVY or len(Chem.GetMolFrags(mol)) > 1:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    return mol if mol is not None and (_vector(mol) >= 0).all() else None


def mass_of(mol) -> float:
    return float(_vector(mol) @ EL_MASS)


def key_of(smiles) -> str | None:
    """The first block of the InChIKey of a structure as written (stereo is not in it)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return None
    return key[:14] if key else None


def _clean(prod, want: np.ndarray):
    """A product as a SMILES, or None when it is not a molecule or not the formula the rule promises."""
    from rdkit import Chem

    try:
        Chem.SanitizeMol(prod)
        smiles = Chem.MolToSmiles(prod)
        mol = Chem.MolFromSmiles(smiles)
    except Exception:  # noqa: BLE001
        return None
    if mol is None or not np.array_equal(_vector(mol), want) or len(Chem.GetMolFrags(mol)) > 1:
        return None
    return Chem.MolToSmiles(mol)


def _lactones(mol) -> list:
    """The sizes of the rings closed by an ester (the smallest ring around each ester bond)."""
    from rdkit import Chem

    patt = _S.get("lactone")
    if patt is None:
        patt = _S["lactone"] = Chem.MolFromSmarts("[CX3;R](=O)[OX2;R]")
    rings = mol.GetRingInfo().AtomRings()
    return sorted(min(len(r) for r in rings if c in r and o in r) for c, _, o in mol.GetSubstructMatches(patt)
                  if any(c in r and o in r for r in rings))


def _closes_lactone(mol, smiles: str) -> bool:
    """The product of an acid and a hydroxyl of one molecule closing into an ester: the new ring is one of LACTONE."""
    from collections import Counter

    from rdkit import Chem

    new = Counter(_lactones(Chem.MolFromSmiles(smiles))) - Counter(_lactones(mol))
    return bool(new) and all(size in LACTONE for size in new)


@lru_cache(maxsize=4096)
def _canon_frag(smiles: str) -> str | None:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _freed(site, first_idx: int, kind: str) -> bool:
    """Whether the atom a group leaves is a site of `kind` again (SITES): judged on its other neighbours."""
    others = [nb for nb in site.GetNeighbors() if nb.GetIdx() != first_idx]
    if kind == "c":
        return site.GetIsAromatic() and site.GetSymbol() == "C"
    if site.GetIsAromatic() or site.GetFormalCharge():
        return False

    def acyl(nb) -> bool:
        return any(b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(nb).GetSymbol() in ("O", "S", "N") for b in nb.GetBonds())

    if kind in ("O", "Oa"):
        if site.GetSymbol() != "O" or len(others) != 1 or others[0].GetSymbol() in ("S", "P"):
            return False
        return kind == "O" or not (others[0].GetSymbol() == "C" and acyl(others[0]))
    if kind == "N":
        return site.GetSymbol() == "N" and site.GetDegree() <= 3 and not any(nb.GetSymbol() in ("O", "N") or (nb.GetSymbol() in ("C", "S", "P") and acyl(nb))
                                                                             for nb in others)
    if kind == "A":                                                  # the carbon of an amide of a carboxylic acid: C(=O) on a carbon
        if site.GetSymbol() != "C" or len(others) != 2:
            return False
        oxo = [nb for nb in others if nb.GetSymbol() == "O" and nb.GetDegree() == 1
               and site.GetOwningMol().GetBondBetweenAtoms(site.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 2.0]
        return len(oxo) == 1 and any(nb.GetSymbol() == "C" for nb in others)
    return False


def _cut(mol, name: str, want: np.ndarray) -> set:
    """The structures left when one group `name` is taken off: a single bond outside any ring between a site and a
    piece that is exactly the group."""
    from rdkit import Chem

    book = _book()
    group = book["groups"][name]
    out = set()
    n_atoms = mol.GetNumAtoms()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondTypeAsDouble() != 1.0:
            continue
        for site, first in ((bond.GetBeginAtom(), bond.GetEndAtom()), (bond.GetEndAtom(), bond.GetBeginAtom())):
            kinds = [k for k in group["sites"] if _freed(site, first.GetIdx(), k)]
            if not kinds or first.GetSymbol() != group["first"]:
                continue
            frags = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            pieces = Chem.GetMolFrags(frags, asMols=False)
            if len(pieces) != 2:
                continue
            side = next(p for p in pieces if first.GetIdx() in p)
            if len(side) - 1 != group["heavy"]:                       # the dummy counts among the piece's atoms
                continue
            if _canon_frag(Chem.MolFragmentToSmiles(frags, atomsToUse=list(side))) != group["smiles"]:
                continue
            rw = Chem.RWMol(mol)
            if kinds == ["A"]:                                        # an acid again: the hydroxyl the amine had replaced
                rw.AddBond(site.GetIdx(), rw.AddAtom(Chem.Atom(8)), Chem.BondType.SINGLE)
            for i in sorted((a for a in side if a < n_atoms), reverse=True):
                rw.RemoveAtom(i)
            got = _clean(rw.GetMol(), want)
            if got is not None:
                out.add(got)
    return out


def _dearomatised(mol, want: np.ndarray) -> set:
    """Two hydrogens on a double bond of an aromatic ring that is not a benzene nor a pyridine: the 2,3 bond of a
    flavone or a chromone, the 3,4 bond of a coumarin, the 2,3 bond of a benzofuran or an indole. RDKit calls these
    rings aromatic, so the rule for C=C does not see them."""
    from rdkit import Chem

    info = mol.GetRingInfo()
    rings = [set(r) for r in info.AtomRings()]
    kek = None
    out = set()
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if not bond.GetIsAromatic() or a.GetSymbol() != "C" or b.GetSymbol() != "C":
            continue
        if info.NumAtomRings(a.GetIdx()) != 1 or info.NumAtomRings(b.GetIdx()) != 1:
            continue
        ring = next((r for r in rings if a.GetIdx() in r and b.GetIdx() in r), None)
        if ring is None:
            continue
        gives = False                                                 # an atom that gives the ring two electrons, or one outside double bond
        for i in ring:
            atom = mol.GetAtomWithIdx(i)
            if atom.GetSymbol() in ("O", "S") or (atom.GetSymbol() == "N" and atom.GetTotalDegree() == 3):
                gives = True
            elif any(bd.GetBondTypeAsDouble() == 2.0 and bd.GetOtherAtomIdx(i) not in ring for bd in atom.GetBonds()):
                gives = True
        if not gives:
            continue
        if kek is None:
            kek = Chem.Mol(mol)
            Chem.Kekulize(kek, clearAromaticFlags=True)
        if kek.GetBondWithIdx(bond.GetIdx()).GetBondTypeAsDouble() != 2.0:
            continue
        rw = Chem.RWMol(kek)
        rw.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        got = _clean(rw.GetMol(), want)
        if got is not None:
            out.add(got)
    return out


def step(mol, name: str) -> set:
    """Every structure one application of the rule `name` away from `mol` (SMILES, stereo-free, each once)."""
    book = _book()
    rule = book["rules"][name]
    want = _vector(mol) + np.array(rule.delta)
    if (want < 0).any():
        return set()
    if rule.kind == "cut":
        return _cut(mol, name[1:], want)
    out = set()
    rxns = book["rxns"][name] if rule.kind == "simple" else list(book["groups"][name[1:]]["rxns"].values())
    for j, rxn in enumerate(rxns):
        for prods in rxn.RunReactants((mol,), maxProducts=MAX_STEP):
            got = _clean(prods[0], want)
            if got is not None and got not in out and (name != "dewater" or j != 1 or _closes_lactone(mol, got)):
                out.add(got)
    if name == "hydrogen":
        out |= _dearomatised(mol, want)
    return out


def neighbours(smiles, names=None) -> dict:
    """{structure: rule} for every structure one rule away from `smiles` (the first rule that gives it)."""
    mol = read(smiles)
    out: dict = {}
    if mol is None:
        return out
    for name in names or rules():
        for s in step(mol, name):
            out.setdefault(s, name)
    return out


# ---- one or two rules to a mass -------------------------------------------------------------------------------
# The rules a sequence is tried by, the likeliest first (a rule stands with the one that undoes it); the others follow
# by name. A guess from the chemistry of natural products until the bench has counted them (ZLANE4, the rules that
# gave the answer).
LIKELY = ("methyl", "hydroxy", "+hexose", "hydrogen", "+acetyl", "+deoxyhexose", "methoxy", "oxo", "water", "+pentose", "homolog", "elongate",
          "+hexuronic", "acid", "aldox", "epoxy", "carboxy", "+prenyl", "+malonyl", "+caffeoyl", "+coumaroyl", "+feruloyl", "+galloyl",
          "+sulfate", "bridge", "close", "oxide", "amide")


@lru_cache(maxsize=1)
def _likely() -> dict:
    rs = rules()
    out = {}
    for i, name in enumerate(LIKELY):
        out[name] = out[rs[name].inverse] = i
    return out


def likelihood(seq: tuple) -> tuple:
    """What a sequence is sorted by: one rule before two, then the likelier rules first."""
    rank = _likely()
    return (len(seq), sum(rank.get(name, len(LIKELY)) for name in seq), seq)


def path_rank(path) -> float:
    """Where the rules of a path ("hydroxy>methyl") stand in LIKELY, summed: the lower, the more usual the change."""
    if not isinstance(path, str) or not path:
        return float("nan")
    rank = _likely()
    return float(sum(rank.get(name, len(LIKELY)) for name in path.split(">")))


@lru_cache(maxsize=1)
def combos() -> dict:
    """The sequences of one or two rules by the change in formula they make together, sorted by mass. A rule and the
    one that undoes it move a group (the change is no change: an isomer): only the order that takes the group off
    first is kept, the other gives the same structures through many more intermediates. steps: the shortest sequence
    of each change."""
    rs = rules()
    by: dict = {}
    for a in rs.values():
        by.setdefault(a.delta, []).append((a.name,))
    for a in rs.values():
        for b in rs.values():
            if b.name == a.inverse and not (a.mass < 0 or (a.mass == 0 and a.name < b.name)):
                continue
            by.setdefault(tuple(x + y for x, y in zip(a.delta, b.delta)), []).append((a.name, b.name))
    deltas = sorted(by, key=lambda d: (float(np.array(d) @ EL_MASS), d))
    seqs = [sorted(by[d], key=likelihood) for d in deltas]
    return {"delta": np.array(deltas, np.int64), "mass": np.array([float(np.array(d) @ EL_MASS) for d in deltas]), "seqs": seqs,
            "steps": np.array([len(q[0]) for q in seqs], np.int8), "zero": np.array([not any(d) for d in deltas], bool)}


class Walk:
    """The rules applied from one structure, each (structure, rule) once however many sequences ask for it."""

    def __init__(self, smiles):
        self.mol = read(smiles)
        self.smiles = None
        self._one: dict = {}
        self._mol: dict = {}
        self.calls = 0
        if self.mol is not None:
            from rdkit import Chem

            self.smiles = Chem.MolToSmiles(self.mol)
            self.vector = _vector(self.mol)
            self.mass = float(self.vector @ EL_MASS)

    def one(self, smiles: str | None, name: str) -> set:
        key = (smiles, name)
        got = self._one.get(key)
        if got is None:
            from rdkit import Chem

            mol = self.mol if smiles is None else self._mol.get(smiles)
            if mol is None:
                mol = self._mol[smiles] = Chem.MolFromSmiles(smiles)
            got = self._one[key] = step(mol, name) if mol is not None else set()
            self.calls += 1
        return got

    def run(self, seq: tuple, limit: int = 0, calls: int = 0) -> set:
        """The structures at the end of a sequence of one or two rules (the start itself left out)."""
        first = self.one(None, seq[0])
        if len(seq) == 1:
            return first - {self.smiles}
        out: set = set()
        for mid in sorted(first):
            out |= self.one(mid, seq[1])
            if (limit and len(out) >= limit) or (calls and self.calls >= calls):
                break
        out.discard(self.smiles)
        return out


def derive(smiles, target: float, ppm: float = 10.0, steps: int = 2, limit: int = 300, calls: int = 3000) -> dict:
    """{structure: path}: the structures one rule (or two, with steps=2) away from `smiles` whose mass is `target`
    within `ppm`. path: the rules in order, "hydroxy" or "hydroxy>methyl". One rule comes before two; at most `limit`
    structures, and at most `calls` applications of a rule to a structure (work, not time: the same everywhere)."""
    walk = Walk(smiles)
    out: dict = {}
    if walk.mol is None or not np.isfinite(target):
        return out
    c = combos()
    tol = target * ppm * 1e-6
    lo, hi = np.searchsorted(c["mass"], [target - walk.mass - tol, target - walk.mass + tol])
    seqs = sorted((q for i in range(lo, hi) for q in c["seqs"][i] if len(q) <= steps), key=likelihood)
    for seq in seqs:
        for s in sorted(walk.run(seq, limit, calls)):
            out.setdefault(s, ">".join(seq))
            if len(out) >= limit:
                return out
        if walk.calls >= calls:
            break
    return out


ONE, TWO, SAME = 1, 2, 3                  # what a parent is to a query: one rule away, two rules away, an isomer


def changes(mass: float, ppm: float = 10.0) -> dict:
    """The masses a parent of a structure of mass `mass` can have: one interval (low, high) per change in formula, and
    what a parent in it is to the structure (ONE, TWO or SAME)."""
    c = combos()
    tol = mass * ppm * 1e-6
    t = mass - c["mass"]
    return {"low": t - tol, "high": t + tol, "kind": np.where(c["zero"], SAME, c["steps"]).astype(np.int8)}


# ---- command line ---------------------------------------------------------------------------------------------
def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("show", help="the structures one or two rules away from a structure")
    a.add_argument("smiles")
    a.add_argument("--mass", type=float, default=None, help="only the derivatives of this mass (else every structure one rule away)")
    a.add_argument("--ppm", type=float, default=10.0)
    a.add_argument("--steps", type=int, default=2)
    sub.add_parser("rules", help="the rules and the change in formula of each")
    args = ap.parse_args(argv)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    if args.cmd == "rules":
        for r in sorted(rules().values(), key=lambda r: (r.mass, r.name)):
            formula = " ".join(f"{e}{x:+d}" for e, x in zip(ELEMENTS, r.delta) if x) or "an isomer"
            print(f"{r.name:22s} {r.kind:6s} {r.mass:+11.5f}  {formula:28s} undone by {r.inverse}")
        c = combos()
        print(f"{len(rules())} rules, {sum(len(q) for q in c['seqs']):,} sequences of one or two, {len(c['mass']):,} different changes in formula")
        return
    got = neighbours(args.smiles) if args.mass is None else derive(args.smiles, args.mass, args.ppm, args.steps)
    for smi, path in got.items():
        print(f"{path:32s} {smi}")
    print(f"{len(got)} structures")


if __name__ == "__main__":
    cli()
