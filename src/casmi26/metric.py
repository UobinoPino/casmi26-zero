"""Local copy of the competition metric: MRR@25 on the tautomer-canonical InChIKey first block.

Compare `metric_key` with the official metric notebook and paste its exact code here if it
differs: every key in the pipeline (training labels, databases, generated molecules) should be
computed with the same function the scorer uses.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

MAX_GUESSES = 25
_enumerator = None


def _tautomer_enumerator():
    global _enumerator
    if _enumerator is None:
        _enumerator = rdMolStandardize.TautomerEnumerator()
    return _enumerator


@lru_cache(maxsize=1_000_000)
def metric_key(smiles: str) -> str | None:
    """First 14 characters of the InChIKey after RDKit tautomer canonicalisation; None if invalid.

    As the official metric since its version 14: stereochemistry is removed *before* the tautomer
    canonicalisation (a stereocentre can pin a double bond, so the same skeleton drawn with and
    without it could otherwise land on two tautomers and two keys)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        mol = _tautomer_enumerator().Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None
    return key[:14] if key else None


def split_guesses(field: str) -> list[str]:
    return [s.strip() for s in str(field).split(";") if s.strip()]


def reciprocal_rank(guesses: list[str], true_key: str, k: int = MAX_GUESSES) -> float:
    for rank, smiles in enumerate(guesses[:k], start=1):
        if metric_key(smiles) == true_key:
            return 1.0 / rank
    return 0.0


def mrr_at_25(solution: pd.DataFrame, submission: pd.DataFrame) -> float:
    """solution: molecule_id + smiles (truth). submission: molecule_id + smiles ('a;b;c')."""
    if submission["molecule_id"].duplicated().any():
        raise ValueError("submission repeats a molecule_id")
    guesses = dict(zip(submission["molecule_id"], submission["smiles"]))
    total = 0.0
    for molecule_id, true_smiles in zip(solution["molecule_id"], solution["smiles"]):
        field = guesses.get(molecule_id)
        if field is None:
            raise ValueError(f"missing molecule_id {molecule_id}")
        items = split_guesses(field)
        if len(items) > MAX_GUESSES:
            raise ValueError(f"{molecule_id}: more than {MAX_GUESSES} guesses")
        total += reciprocal_rank(items, metric_key(true_smiles))
    return total / len(solution)
