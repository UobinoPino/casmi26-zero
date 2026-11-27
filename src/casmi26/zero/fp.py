"""The structure fingerprint of the new pipeline, defined here and nowhere else.

Morgan radius 2 (ECFP4), 4096 bits, presence only, no chirality (the metric ignores stereo), from the SMILES as drawn:
no tautomer canonicalisation, so a whole PubChem mass window (thousands of structures per molecule) costs a fraction of
a millisecond per structure on Kaggle's CPUs. Stored packed: 512 bytes per structure (np.packbits order).
"""

from __future__ import annotations

import numpy as np

NBITS = 4096
NBYTES = NBITS // 8
RADIUS = 2
_GEN = None


def _generator():
    global _GEN
    if _GEN is None:
        from rdkit.Chem import rdFingerprintGenerator

        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)
    return _GEN


def packed(smiles) -> np.ndarray | None:
    """512 bytes for one SMILES, None if RDKit cannot read it."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    try:
        return np.packbits(_generator().GetFingerprintAsNumPy(mol).astype(bool))
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None


def _packed_chunk(smiles: list) -> tuple[bytes, bytes]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = np.zeros((len(smiles), NBYTES), np.uint8)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        v = packed(s)
        if v is not None:
            out[i], ok[i] = v, True
    return out.tobytes(), ok.tobytes()


def packed_many(smiles: list, procs: int = 1, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """(uint8 [n, 512], readable [n]) for many SMILES, in order; an unreadable one has an all-zero row."""
    smiles = list(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    if procs > 1 and len(parts) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs) as pool:
            res = pool.map(_packed_chunk, parts)
    else:
        res = [_packed_chunk(p) for p in parts]
    if not res:
        return np.zeros((0, NBYTES), np.uint8), np.zeros(0, bool)
    fps = np.concatenate([np.frombuffer(a, np.uint8).reshape(-1, NBYTES) for a, _ in res])
    ok = np.concatenate([np.frombuffer(b, bool) for _, b in res])
    return fps, ok


def unpack(x):
    """Packed fingerprints (numpy uint8 [..., 512] or a torch tensor of the same shape) -> 0/1 floats [..., 4096]."""
    if isinstance(x, np.ndarray):
        return np.unpackbits(x, axis=-1).astype(np.float32)
    import torch

    shifts = torch.arange(7, -1, -1, device=x.device, dtype=torch.uint8)
    return ((x.unsqueeze(-1) >> shifts) & 1).flatten(-2).float()
