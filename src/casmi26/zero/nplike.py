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

A list for Kaggle takes it with the weights of --np (casmi26.zero.infer; scripts/ship_zero.sh --np): '0.5' is that
weight inside every set, 'P:1,K:0.5' each set's own. It is weighed in where the documentation is, before the lists are
cut, and the two add up inside a set.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

CLIP = 3.0          # no structure is believed more or less natural than this
CHUNK = 5_000       # structures a process takes at a time
KINDS = ("K", "P", "D")
_MODEL: list = []


def parse(text) -> dict:
    """'0.5' -> that weight inside every set; 'P:1,K:0.5' -> each set's; '' or 0 -> {} (not read)."""
    if isinstance(text, dict):
        got = {str(k): float(v) for k, v in text.items()}
    elif text is None or str(text).strip() == "":
        return {}
    else:
        text = str(text).strip()
        try:
            got = {k: float(text) for k in KINDS} if ":" not in text else {
                part.split(":")[0].strip().upper(): float(part.split(":")[1]) for part in text.split(",") if part.strip()}
        except (ValueError, IndexError):
            raise ValueError(f"--np is a number (0.5) or P:1,K:0.5, not {text!r}") from None
    bad = [k for k in got if k not in KINDS]
    if bad or any(not np.isfinite(v) or v < 0 for v in got.values()):
        raise ValueError(f"--np names the sets {', '.join(KINDS)} with weights of 0 or more, not {text!r}")
    return {k: got[k] for k in KINDS if got.get(k, 0) > 0}


def line(d: dict) -> str:
    """What the evidence did to a file's lists, for the log."""
    if d.get("error"):
        return f"ZINFER np: FAILED ({d['error']}): the lists are without it"
    f = d["firsts"]
    return ("ZINFER np: " + ", ".join(f"{k} weight {w:g}" for k, w in d["weights"].items()) + f"; {d['structures']:,} structures scored in "
            f"{d['seconds']:.0f} s; " + ", ".join(f"{v['natural']:.1%} of {k}'s {v['candidates']:,} candidates look like a natural product "
                                                  f"({v['scored']:.1%} have a number)" for k, v in d["sets"].items())
            + f" | another first structure for {f['other']:,} of {f['of']:,} molecules")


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
