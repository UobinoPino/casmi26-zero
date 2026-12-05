"""How much a candidate looks like a natural product, as evidence no ranker reads.

The test is made of natural products. The rankers judge a candidate by the query's spectra; no column of theirs says
what kind of molecule a candidate is, and a mass window of PubChem is mostly synthetic compounds. RDKit's NP-likeness
(Ertl, Roggo and Schuffenhauer 2008; the scorer and its table of fragments come with RDKit) gives every structure a
number, above zero when its fragments are those of natural products and below when they are those of synthetic
molecules. Here it is read as evidence inside a set, the way the documentation is (casmi26.zero.evid):

    score of the candidate inside its set += weight x NP-likeness, cut at -CLIP and +CLIP

so a candidate two units more natural than another takes exp(2 x weight) times its odds. The split already uses the
same number for the molecules of the training file (np_score: the encoder's draws, the step synth after the gate); this
module gives it to candidates.

What it is worth is measured on the bench by the evidence lab (cluster/zero_evid.sh: the lines ZEVID np). The role to
read is gold, the molecules Enveda measured as natural products. Among the bronze molecules of the public libraries
many answers are synthetic, and there the evidence can only cost; the silver molecules were chosen by this very number
(NP-likeness above 0: casmi26.zero.folds), and there it gains by construction.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

CLIP = 3.0          # no structure is believed more or less natural than this
CHUNK = 5_000       # structures a process takes at a time
_MODEL: list = []


def _model():
    """RDKit's table of fragments, read once per process (it prints while it is read)."""
    if not _MODEL:
        from rdkit.Contrib.NP_Score import npscorer

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _MODEL.append(npscorer.readNPModel())
    return _MODEL[0]


def _chunk(smiles: list) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Contrib.NP_Score import npscorer

    RDLogger.DisableLog("rdApp.*")
    model = _model()
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        try:
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            if mol is not None and mol.GetNumAtoms():
                out[i] = npscorer.scoreMol(mol, model)
        except Exception:  # noqa: BLE001  (a structure the scorer cannot read says nothing)
            pass
    return out


def scores(smiles, procs: int = 1) -> np.ndarray:
    """NP-likeness of every SMILES, each structure scored once; NaN where RDKit cannot read it."""
    s = pd.Series(np.asarray(smiles, dtype=object))
    uniq = [x for x in pd.unique(s) if isinstance(x, str) and x]
    if not uniq:
        return np.full(len(s), np.nan)
    parts = [uniq[i : i + CHUNK] for i in range(0, len(uniq), CHUNK)]
    if procs > 1 and len(parts) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(procs, len(parts))) as pool:
            got = pool.map(_chunk, parts)
    else:
        got = [_chunk(p) for p in parts]
    return s.map(dict(zip(uniq, np.concatenate(got)))).to_numpy(np.float64)


def evidence(score, group, clip: float = CLIP) -> np.ndarray:
    """The score as evidence: cut at -clip and +clip; a candidate without one takes the mean of its group's (it is
    neither preferred nor put last), and a group where none has one takes 0."""
    v = np.clip(np.asarray(score, np.float64), -clip, clip)
    mean = pd.Series(v).groupby(np.asarray(group), sort=False).transform("mean").to_numpy(np.float64)      # (NaN skipped)
    return np.where(np.isfinite(v), v, np.nan_to_num(mean, nan=0.0))
