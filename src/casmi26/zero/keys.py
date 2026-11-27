"""The two identities of a molecule in the new pipeline.

metric key  the competition's identity (casmi26.metric.metric_key): stereo removed, canonical tautomer, first block of
            the InChIKey. Two candidates with the same metric key are one answer for the score, so lists are
            deduplicated on it.
wide key    the metric key of the molecule's parent: the largest fragment (counter-ions and solvent dropped), isotope
            labels removed, charges neutralised where a proton does it. Folds, duplicates and the leak checks use it:
            the salt, the labelled standard or the charged drawing of a panel molecule must never train a model that
            is then judged on that molecule. For an ordinary neutral molecule the two keys are equal.

    uv run python -m casmi26.zero.keys "CC(=O)[O-].[Na+]" "[2H]C([2H])([2H])C(=O)O" "CC(=O)O"
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from casmi26.metric import metric_key

COLUMNS = ["metric_key", "wide_key", "parent", "canon", "formula", "mass", "np_score"]


@lru_cache(maxsize=1)
def _tools():
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return rdMolStandardize.LargestFragmentChooser(preferOrganic=True), rdMolStandardize.Uncharger()


def parent_mol(mol):
    """The molecule the spectrum is about: largest fragment, no isotope labels, neutral where a proton does it."""
    from rdkit import Chem

    chooser, uncharger = _tools()
    if len(Chem.GetMolFrags(mol)) > 1:
        mol = chooser.choose(mol)
    else:
        mol = Chem.Mol(mol)
    labelled = False
    for atom in mol.GetAtoms():
        if atom.GetIsotope():
            atom.SetIsotope(0)
            labelled = True
    if labelled:  # a deuterium that became a plain hydrogen goes back into its neighbour's count
        mol = Chem.RemoveHs(mol)
    return uncharger.uncharge(mol)


def parent_smiles(smiles: str) -> str | None:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) and smiles.strip() else None
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(parent_mol(mol))
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None


def wide_key(smiles: str) -> str | None:
    parent = parent_smiles(smiles)
    return metric_key(parent) if parent else None


def _canonical(smiles: str) -> tuple[str | None, str | None]:
    """(metric key, SMILES of the stereo-free canonical tautomer) with the metric's own steps (casmi26.metric)."""
    from rdkit import Chem

    from casmi26.metric import _tautomer_enumerator

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, None
    try:
        Chem.RemoveStereochemistry(mol)
        mol = _tautomer_enumerator().Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)
        return (key[:14] if key else None), Chem.MolToSmiles(mol)
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None, None


@lru_cache(maxsize=1)
def _np_model():
    import contextlib
    import io

    from rdkit.Contrib.NP_Score import npscorer

    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        model = npscorer.readNPModel()  # prints two lines per process otherwise
    return npscorer, model


def np_score(mol) -> float:
    """RDKit's natural-product likeness (Ertl 2008): above 0 the structure looks like a natural product."""
    scorer, model = _np_model()
    return float(scorer.scoreMol(mol, model))


def describe(smiles: str, with_np: bool = True) -> tuple:
    """(metric key, wide key, parent SMILES, canon = the parent's stereo-free canonical tautomer, parent formula,
    parent monoisotopic mass, NP-likeness of canon); None / NaN for a SMILES RDKit cannot read. The canonical tautomer
    is the form the metric compares, so one molecule has one canon whatever drawing it came from."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    bad = (None, None, None, None, None, np.nan, np.nan)
    if not isinstance(smiles, str) or not smiles.strip():
        return bad
    smiles = smiles.strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return bad
    try:
        par = parent_mol(mol)
        psmi = Chem.MolToSmiles(par)
        formula, mass = CalcMolFormula(par), float(Descriptors.ExactMolWt(par))
    except Exception:  # noqa: BLE001
        return metric_key(smiles), None, None, None, None, np.nan, np.nan
    if psmi == Chem.MolToSmiles(mol):  # nothing to strip: one canonicalisation gives both keys
        mk, canon = _canonical(smiles)
        wk = mk
    else:
        mk = metric_key(smiles)
        wk, canon = _canonical(psmi)
    score = np.nan
    if with_np and canon:
        try:
            score = np_score(Chem.MolFromSmiles(canon))
        except Exception:  # noqa: BLE001
            score = np.nan
    return mk, wk, psmi, canon, formula, mass, score


def _describe_many(args) -> list[tuple]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    smiles, with_np = args
    return [describe(s, with_np) for s in smiles]


def key_table(smiles: list, procs: int = 1, chunk: int = 1000, with_np: bool = True) -> pd.DataFrame:
    """One row per SMILES, in order, with COLUMNS (RDKit in `procs` processes)."""
    smiles = list(smiles)
    if procs <= 1 or len(smiles) <= chunk:
        rows = _describe_many((smiles, with_np))
    else:
        parts = [(smiles[i : i + chunk], with_np) for i in range(0, len(smiles), chunk)]
        with ProcessPoolExecutor(procs) as ex:
            rows = [r for part in ex.map(_describe_many, parts) for r in part]
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        mk, wk, par, canon, formula, mass, score = describe(s)
        print(f"{s}\n  metric {mk}  wide {wk}  parent {par}  canon {canon}  {formula}  {mass:.4f}  np {score:+.2f}")
