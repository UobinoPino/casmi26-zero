"""Build and check submission files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from casmi26.metric import MAX_GUESSES, metric_key


def rank_list(
    candidates: list[str], k: int = MAX_GUESSES, dedupe: bool = True, keys: list | None = None
) -> list[str]:
    """Keep valid SMILES, one per metric key, at most k.

    With `keys` (e.g. InChIKey first blocks already known for every candidate), duplicates are
    judged by those instead of the slow tautomer-canonical metric key; SMILES are still parsed.
    """
    if keys is not None:
        from rdkit import Chem

        out, seen = [], set()
        for smiles, key in zip(candidates, keys):
            key = key if isinstance(key, str) and key else smiles
            if (dedupe and key in seen) or Chem.MolFromSmiles(str(smiles)) is None:
                continue
            seen.add(key)
            out.append(smiles)
            if len(out) == k:
                break
        return out
    out, seen = [], set()
    for smiles in candidates:
        key = metric_key(smiles)
        if key is None or (dedupe and key in seen):
            continue
        seen.add(key)
        out.append(smiles)
        if len(out) == k:
            break
    return out


def build(
    candidates: dict[str, list[str]],
    molecule_ids: list[str],
    fallback: str = "C",
    keys: dict[str, list] | None = None,
) -> pd.DataFrame:
    rows = []
    for molecule_id in molecule_ids:
        mol_keys = keys.get(molecule_id) if keys is not None else None
        ranked = rank_list(candidates.get(molecule_id, []), keys=mol_keys) or [fallback]
        rows.append({"molecule_id": molecule_id, "smiles": ";".join(ranked)})
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def validate(sub: pd.DataFrame, molecule_ids: list[str]) -> None:
    if list(sub.columns) != ["molecule_id", "smiles"]:
        raise ValueError("columns must be exactly molecule_id, smiles")
    if sub.isna().any().any() or (sub["smiles"].str.strip() == "").any():
        raise ValueError("empty or null predictions")
    if sub["molecule_id"].duplicated().any():
        raise ValueError("duplicated molecule_id")
    if set(sub["molecule_id"]) != set(molecule_ids):
        raise ValueError("molecule_id set differs from the test set")
    if (sub["smiles"].str.count(";") + 1 > MAX_GUESSES).any():
        raise ValueError(f"more than {MAX_GUESSES} guesses for some molecule")


def write(sub: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return path
