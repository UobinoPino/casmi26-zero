"""The evaluation pool and its K folds (playbook sections 4 and 11).

The class simulations query two sets of training structures measured on the test instrument:
  * gold: every structure with spectra in enveda-np-examples (250 natural products, the same
    instrument and processing as the hidden test);
  * silver: silver_keys.txt, Enveda-only natural-product-like structures from enveda-180 that
    PubChem lists (no public spectra, like a hidden class-2 molecule); `casmi26-db silver-keys`.
Together they are the evaluation pool, split into FOLDS folds by a stable hash of the InChIKey
first block. Fingerprint encoder k (`casmi26-train-fp --fold k`) never sees fold k, so validation
with `--oof` scores every molecule with the encoder that did not train on it, and the submission
averages all K (the playbook's "fold models double as the test ensemble"). The other learned
models (fragmodel, cleavage, isorank, fwdmodel) never see any of the pool.
"""

from __future__ import annotations

import hashlib
import zlib
from pathlib import Path

import numpy as np

FOLDS = 4
GOLD_LIB = "enveda-np-examples"
SILVER_LIB = "enveda-180"
SILVER_KEYS = Path(__file__).with_name("silver_keys.txt")


def fold_of(key: str, folds: int = FOLDS) -> int:
    """Stable fold of a structure (InChIKey first block)."""
    return zlib.crc32(str(key).encode()) % folds


def silver_keys(path: str | Path | None = None) -> set[str]:
    """The silver set's keys (empty when the file has not been built)."""
    from casmi26.databases import read_keys

    path = Path(path or SILVER_KEYS)
    return read_keys(path) if path.exists() else set()


def pool_structures(s, lib: np.ndarray | None, silver: set[str] | None = None) -> np.ndarray:
    """Structure ids of the evaluation pool: spectra in the gold library, or a silver key."""
    silver = silver_keys() if silver is None else silver
    pool = np.zeros(len(s), bool)
    if lib is not None:
        valid = s.row_struct >= 0
        pool[s.row_struct[valid & (lib == GOLD_LIB)]] = True
    if silver:
        pool |= np.isin(s.key14.astype(str), list(silver))
    return np.flatnonzero(pool)


def silver_structures(s) -> np.ndarray:
    """Structure ids of the silver set (none when silver_keys.txt does not exist)."""
    silver = silver_keys()
    if not silver:
        return np.zeros(0, np.int64)
    return np.flatnonzero(np.isin(s.key14.astype(str), list(silver)))


def pool_hash(keys) -> str:
    """Short fingerprint of a pool, stored with each fold encoder to catch a changed pool."""
    return hashlib.sha1("\n".join(sorted(map(str, keys))).encode()).hexdigest()[:10]
