"""What the true molecule's own pieces say about every peak of its spectra: the targets of the substructure head.

Why   the encoder reads a peak as a number, and a peak is a piece of the molecule. MIST hands its model the
      subformula of every peak, assigned by SIRIUS, and supervises substructures on top (MAGMa); we cannot run SIRIUS
      on the test, where the formula is unknown, so we do the other half: at training time the answer IS known, so
      every peak can be labelled with the piece that explains it, and the model is asked to say, for each peak, which
      piece of the precursor it is. What SIRIUS gives MIST as input, the model here has to learn to infer.
How   every molecule of the cache (casmi26.zero.encdata) is cut as casmi26.zero.frag cuts a candidate
      (casmi26.fragtree, at most 2 cleavages, one entry per composition), and every peak of every one of its spectra
      is matched against the pieces as an ion of the spectrum's polarity, with -2 to +3 hydrogens moved, within
      0.005 Da: the same reading the ranker's evidence uses, so a peak is explained here exactly when it is there.
Gives per peak of the cache, in the order of its spec_mz.npy, two things:
        code  0 the peak is not explained, 1 the whole molecule, 2 one cleavage, 3 two
        comp  the explaining piece's composition over casmi26.fragtree.ELEMENTS, as counts (the piece's formula)
      The compositions are kept once per piece that explains something, in a table of their own, and a peak holds the
      row it points at (0: the zero row, for a peak with no explanation).
Not   a candidate's pieces, which is casmi26.zero.frag: nothing here reads a candidate, a decoy or a database. These
      are the labels of the answer, so they may only be read while training, and the encoder reads them for the
      molecules it trains on alone (a fold copy never for the panel or its margin).

    python -m casmi26.zero.subs --cache CACHE --folds SPLIT --out OUT [--procs 28] [--limit N]
Writes OUT/sub_code.npy (uint8 per peak), OUT/sub_frag.npy (int32 per peak, the row of the table), OUT/sub_comp.npy
(int8, the table, its first row zeros) and OUT/subs.json. The log ends with the lines to read (ZSUBS).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.zero import frag as zfrag
from casmi26.zero.encdata import ADDUCTS

ELEMENTS = fragtree.ELEMENTS
N_CODES = zfrag.N_CODES
CODE_NAMES = ("not explained", "the whole molecule", "one cleavage", "two cleavages")
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def label(fr: fragtree.Fragments, spectra: list[tuple]) -> tuple[list, list, dict]:
    """For every spectrum of one molecule, (code per peak, the piece per peak as a number of its own) and the pieces
    those numbers stand for, {the row of fr: 1, 2, ...}. 0 is a peak no piece explains."""
    codes, picks, used = [], [], {}
    for mz, _, adduct, _ in spectra:
        mz = np.asarray(mz, np.float64)
        code, pick = np.zeros(len(mz), np.uint8), np.zeros(len(mz), np.int64)
        if len(fr) and len(mz):
            ex = fragtree.explain([fr], mz, zfrag.polarity_of(adduct), ADDUCTS[int(adduct)], zfrag.TOL_DA, 0.0,
                                  zfrag.SHIFTS, max_depth=zfrag.DEPTH)
            hit = np.isfinite(ex.depth[0])
            if hit.any():
                code[hit] = ex.depth[0][hit].astype(np.uint8) + 1
                for j, f in zip(np.flatnonzero(hit), ex.frag[0][hit]):
                    pick[j] = used.setdefault(int(f), len(used) + 1)
        codes.append(code)
        picks.append(pick)
    return codes, picks, used


def table_of(fr: fragtree.Fragments, used: dict) -> np.ndarray:
    """The compositions the numbers of `label` stand for, in their order (counts, at most 127)."""
    out = np.zeros((len(used), len(ELEMENTS)), np.int8)
    for f, k in used.items():
        out[k - 1] = np.clip(np.rint(fr.comp[f]), 0, 127).astype(np.int8)
    return out


def _start(cache) -> None:
    from casmi26.zero.encoder import Data

    _STATE["data"] = Data(cache)


def _one(job) -> tuple:
    mol, smiles = job
    data = _STATE["data"]
    rows = data.rows_of(mol)
    fr = zfrag.pieces(smiles)
    codes, picks, used = label(fr, zfrag.spectra_of(data, rows))
    empty = np.zeros(0, np.uint8), np.zeros(0, np.int64)
    return (rows, np.concatenate(codes) if codes else empty[0], np.concatenate(picks) if picks else empty[1],
            table_of(fr, used), int(len(fr)))


def describe(data, code: np.ndarray, frag: np.ndarray, pieces: int, molecules: dict) -> dict:
    """The shares to read: how the peaks are explained, by count and by intensity, and how large the table is."""
    peaks = int(len(code))
    by_code, by_it = {}, {}
    weight = np.zeros(N_CODES)
    total = 0.0
    step = 1 << 22
    for a in range(0, peaks, step):                           # the intensities are a memory map: read them in pieces
        c = code[a : a + step]
        it = np.asarray(data.it[a : a + step], np.float64)
        it = np.maximum(it, 0.0)
        weight += np.bincount(c, weights=it, minlength=N_CODES)
        total += float(it.sum())
    counts = np.bincount(code, minlength=N_CODES)
    for k in range(N_CODES):
        by_code[CODE_NAMES[k]] = round(float(counts[k]) / max(peaks, 1), 4)
        by_it[CODE_NAMES[k]] = round(float(weight[k]) / max(total, 1e-9), 4)
    return {"peaks": peaks, "rows": int(len(data.off) - 1), "pieces": pieces, "by_count": by_code, "by_intensity": by_it,
            "explained_by_count": round(float(counts[1:].sum()) / max(peaks, 1), 4),
            "explained_by_intensity": round(float(weight[1:].sum()) / max(total, 1e-9), 4),
            "pieces_per_molecule": round(pieces / max(molecules["labelled"], 1), 2), **molecules}


def lines(info: dict) -> list[str]:
    out = [f"ZSUBS {info['peaks']:,} peaks of {info['rows']:,} spectra, {info['molecules']:,} molecules "
           f"({info['unreadable']:,} the fragmenter could not cut, {info['without_pieces']:,} with no piece that explains anything); "
           f"{info['pieces']:,} pieces kept, {info['pieces_per_molecule']:.2f} per molecule"]
    out.append("ZSUBS a peak, by count | by intensity: "
               + ", ".join(f"{name} {info['by_count'][name]:.1%} | {info['by_intensity'][name]:.1%}" for name in CODE_NAMES))
    out.append(f"ZSUBS explained: {info['explained_by_count']:.1%} of the peaks, {info['explained_by_intensity']:.1%} of the intensity"
               + (f"; {info['minutes']:.1f} minutes" if info.get("minutes") is not None else ""))
    return out


def run(cache, folds, out, procs: int = 1, limit: int = 0) -> dict:
    from casmi26.zero.encoder import Data

    start = time.time()
    data = Data(cache)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "canon"]).drop_duplicates("mol")
    smiles_of = dict(zip(t["mol"], t["canon"]))
    names = data.mols["mol"].to_numpy(dtype=object)
    jobs = [(i, smiles_of.get(names[i])) for i in range(len(names)) if data.mol_off[i + 1] > data.mol_off[i]]
    if limit:
        jobs = jobs[:limit]
    peaks = int(data.off[-1])
    _log(f"{len(jobs):,} molecules with a spectrum of {len(names):,}, {peaks:,} peaks, {procs} processes", start)
    code = np.zeros(peaks, np.uint8)
    frag = np.zeros(peaks, np.int32)
    comp = [np.zeros((1, len(ELEMENTS)), np.int8)]                # row 0: a peak no piece explains
    base, unreadable, without, done = 1, 0, 0, 0

    def take(result) -> None:
        nonlocal base, unreadable, without
        rows, code_cat, pick_cat, piece, readable = result
        if not readable:
            unreadable += 1
        elif not len(piece):
            without += 1
        if len(piece):
            comp.append(piece)
        if len(rows):
            lens = (data.off[np.asarray(rows) + 1] - data.off[np.asarray(rows)]).astype(np.int64)
            cuts = np.cumsum(lens)[:-1]
            for r, c, p in zip(rows, np.split(code_cat, cuts), np.split(pick_cat, cuts)):
                a = int(data.off[r])
                code[a : a + len(c)] = c
                frag[a : a + len(p)] = np.where(p > 0, p + base - 1, 0)
        base += len(piece)

    if procs > 1 and len(jobs) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs, initializer=_start, initargs=(str(cache),)) as pool:
            for done, result in enumerate(pool.imap_unordered(_one, jobs, chunksize=16), 1):
                take(result)
                if done % 20000 == 0:
                    _log(f"{done:,} of {len(jobs):,} molecules, {base - 1:,} pieces kept", start)
    else:
        _start(str(cache))
        for done, job in enumerate(jobs, 1):
            take(_one(job))
            if done % 2000 == 0:
                _log(f"{done:,} of {len(jobs):,} molecules", start)

    comp_all = np.concatenate(comp) if len(comp) > 1 else comp[0]
    info = describe(data, code, frag, len(comp_all) - 1,
                    {"molecules": len(jobs), "labelled": len(jobs) - unreadable, "unreadable": unreadable,
                     "without_pieces": without})
    info["signature"] = {"rows": int(len(data.off) - 1), "peaks": peaks, "cache": data.meta.get("signature"),
                         "molecules": int(len(names))}
    info["elements"] = list(ELEMENTS)
    info["minutes"] = round((time.time() - start) / 60.0, 2)
    np.save(out / "sub_code.npy", code)
    np.save(out / "sub_frag.npy", frag)
    np.save(out / "sub_comp.npy", comp_all)
    (out / "subs.json").write_text(json.dumps(info, indent=1))   # last: a folder with it is a folder that is whole
    for line in lines(info):
        print(line, flush=True)
    return info


def read(folder, data) -> tuple:
    """(code per peak, the piece per peak, the table of compositions) for the cache `data`; it must be the cache the
    folder was written for. The arrays are memory maps: the peaks of the whole file are gigabytes."""
    folder = Path(folder)
    if not (folder / "subs.json").exists():
        raise FileNotFoundError(f"no substructure targets in {folder} (python -m casmi26.zero.subs writes them; subs.json comes last)")
    info = json.loads((folder / "subs.json").read_text())
    want = {"rows": int(len(data.off) - 1), "peaks": int(data.off[-1]), "cache": data.meta.get("signature"),
            "molecules": int(len(data.mols))}
    if info.get("signature") != want:
        raise ValueError(f"{folder} was written for another cache than {data.cache}: python -m casmi26.zero.subs again")
    if info.get("elements") != list(ELEMENTS):
        raise ValueError(f"{folder} was written for the elements {info.get('elements')}, not {list(ELEMENTS)}")
    return (np.load(folder / "sub_code.npy", mmap_mode="r"), np.load(folder / "sub_frag.npy", mmap_mode="r"),
            np.load(folder / "sub_comp.npy"))


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="the encoder's data (casmi26.zero.encdata)")
    ap.add_argument("--folds", required=True, help="the split, for every molecule's structure")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="the first N molecules only (a rehearsal)")
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.out, a.procs, a.limit)


if __name__ == "__main__":
    cli()
