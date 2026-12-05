"""The query's neighbours in the library: the molecules of the training file whose spectra look like the query's when a
group may have changed.

Two molecules that differ by a group share most of their fragments: some at the same m/z, the ones that carry the group
moved by the difference of the two precursors (the same neutral loss). So a query spectrum is compared with a reference
of the same adduct by an entropy similarity (casmi26.spectra, 0.02 Da) in which a reference peak may pair with a query
peak at its own m/z or at its m/z plus the precursors' difference; each peak pairs once. The precursor's region is cut
from both spectra first, or every pair of spectra would match there. A neighbour needs MATCHES paired peaks.

The library's side is a bank: at most PER_MOL spectra of a molecule with one adduct, the ones with the most peaks, the
test's adducts only, sorted by precursor; a query spectrum meets the references whose precursor is within FAR Da of
its own. A molecule's place among the neighbours is its best pair. A neighbour is never the answer's proof (that is the
library's evidence, casmi26.zero.libev): it says what the answer is like. Three things read the table:
  the parents of the derivatives (casmi26.zero.lane4, the choices spec and mix3): a known structure one or two rules
      away whose spectrum looks like the query's is a better parent than one the encoder guesses;
  the candidates' columns (casmi26.zero.table: a_best, a_mean, a_z): how alike a candidate and the query's neighbours are;
  the derivatives' column (d_pspec): the spectrum of the parent a derivative comes from.
A query file's neighbours (of_queries) are made by the same functions: the kernel's rows are the bench's, without the
row of a molecule's own spectra, which only the bench can tell apart.

On the bench the panel molecule itself is no neighbour of its own query: its spectra the library would still hold in
world A (casmi26.zero.libev.Library.own) give one row marked own, which a reader drops in the other worlds. The
relatives a world hides are hidden by the reader (casmi26.zero.bench).

    python -m casmi26.zero.specnb --cache CACHE --folds SPLIT --out OUT [--procs 28] [--top 200] [--limit N] [--minutes M]
CACHE is the encoder's data (casmi26.zero.encdata). Writes OUT/specnb_rows.parquet: mol (the panel molecule), nb (the
neighbour, a molecule of the training file), own, sim (the similarity with moved peaks), direct (without), n (paired
peaks), shift (the query's precursor minus the reference's, of the best pair); and OUT/specnb.json. The log ends with
the lines to read (ZSPECNB): how alike the answer and its neighbours by spectrum are (Tanimoto of their fingerprints).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.spectra import Spectra, _offsets, _ranges, _xlog2x, clean

TOL = 0.02          # Da, the matching tolerance of the similarity
PER_MOL = 2         # reference spectra of a molecule with one adduct
PER_ADDUCT = 3      # query spectra compared per adduct (the ones with the most peaks)
MIN_PEAKS = 4       # a spectrum with fewer peaks under its precursor is not compared
MATCHES = 4         # paired peaks a neighbour needs
FLOOR = 0.15        # ... and this similarity
FAR = 250.0         # Da between two precursors beyond which they are not compared
TOP = 200           # neighbours kept per query
CHUNK = 40000       # references compared at once
N_TEST_ADDUCTS = 10  # the test's adducts come first in casmi26.zero.encdata.ADDUCTS
MAX_SPEC = 8        # the query's spectra, as the encoder reads them
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def ready(source, rows, tol: float = TOL) -> Spectra:
    """Spectra of `source` (casmi26.zero.encoder.Data, or a file of queries: both hold their spectra alike) as the
    similarity wants them: without the precursor's region, peaks at least 2 x tol apart, entropy weighting, sum 1."""
    rows = np.asarray(rows, np.int64)
    lens = source.off[rows + 1] - source.off[rows]
    gather = _ranges(source.off[rows], lens)
    raw = Spectra(_offsets(lens), np.asarray(source.mz[gather], np.float32), np.asarray(source.it[gather], np.float32))
    return clean(raw, np.asarray(source.row_prec[rows], np.float64), tol_da=tol, noise=0.01, max_peaks=64, weighting=True, centroid="merge")


def shifted_similarity(q_mz, q_int, q_prec: float, refs: Spectra, r_prec, tol: float = TOL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(similarity, direct similarity, paired peaks) of one cleaned query spectrum against every cleaned reference.

    A reference peak pairs with the query peak nearest to its own m/z (direct) or to its m/z plus q_prec - r_prec
    (moved), whichever gives more; a query peak several reference peaks ask for goes to the best of them. Each pair
    gives f(a + b) - f(a) - f(b), f(x) = x log2 x, and the similarity is half their sum, as casmi26.spectra's: with
    equal precursors it is that one."""
    n_ref = len(refs)
    q_mz = np.asarray(q_mz, np.float64)
    if n_ref == 0 or len(q_mz) == 0 or len(refs.mz) == 0:
        return np.zeros(n_ref), np.zeros(n_ref), np.zeros(n_ref, np.int64)
    q_int = np.asarray(q_int, np.float64)
    nq = len(q_mz)
    owner = np.repeat(np.arange(n_ref), refs.lengths())
    r_mz = refs.mz.astype(np.float64)
    r_it = refs.intensity.astype(np.float64)
    move = (float(q_prec) - np.asarray(r_prec, np.float64))[owner]

    def nearest(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.searchsorted(q_mz, x)
        left, right = np.clip(pos - 1, 0, nq - 1), np.clip(pos, 0, nq - 1)
        d_left, d_right = np.abs(x - q_mz[left]), np.abs(x - q_mz[right])
        return np.where(d_left <= d_right, left, right), np.minimum(d_left, d_right) <= tol

    def gain(at: np.ndarray, ok: np.ndarray) -> np.ndarray:
        a = q_int[at]
        return np.where(ok, _xlog2x(a + r_it) - _xlog2x(a) - _xlog2x(r_it), 0.0)

    at_d, ok_d = nearest(r_mz)
    g_d = gain(at_d, ok_d)
    direct = np.clip(0.5 * np.bincount(owner, weights=g_d, minlength=n_ref), 0.0, 1.0)
    at_m, ok_m = nearest(r_mz + move)
    g_m = gain(at_m, ok_m & (np.abs(move) > tol))
    moved = g_m > g_d
    g, at = np.where(moved, g_m, g_d), np.where(moved, at_m, at_d)
    hit = g > 0
    best = np.zeros(n_ref * nq)
    np.maximum.at(best, owner[hit] * nq + at[hit], g[hit])              # a query peak pairs once with a reference
    best = best.reshape(n_ref, nq)
    return np.clip(0.5 * best.sum(1), 0.0, 1.0), direct, (best > 0).sum(1)


class Bank:
    """The references: at most per_mol spectra of a molecule with one adduct, per adduct in the order of their precursor."""

    def __init__(self, data, per_mol: int = PER_MOL, tol: float = TOL):
        d = data
        self.tol = tol
        lens = np.asarray(d.off[1:] - d.off[:-1], np.int64)
        rows = np.flatnonzero((d.row_adduct < N_TEST_ADDUCTS) & (d.row_prec > 0) & (lens >= MIN_PEAKS))
        rows = rows[np.lexsort((rows, -lens[rows], d.row_adduct[rows], d.row_mol[rows]))]      # per molecule and adduct, the richest first
        key = d.row_mol[rows] * 64 + d.row_adduct[rows]
        new = np.r_[True, key[1:] != key[:-1]] if len(rows) else np.zeros(0, bool)
        first = np.maximum.accumulate(np.where(new, np.arange(len(rows)), 0)) if len(rows) else np.zeros(0, np.int64)
        rows = rows[np.arange(len(rows)) - first < per_mol]
        sp = ready(d, rows, tol)
        keep = np.flatnonzero(sp.lengths() >= MIN_PEAKS)
        keep = keep[np.lexsort((d.row_prec[rows[keep]], d.row_adduct[rows[keep]]))]
        self.rows = rows[keep]
        self.spectra = sp.subset(keep)
        self.adduct = np.asarray(d.row_adduct[self.rows], np.int64)
        self.prec = np.asarray(d.row_prec[self.rows], np.float64)
        self.mol = np.asarray(d.row_mol[self.rows], np.int64)
        self.start = np.searchsorted(self.adduct, np.arange(N_TEST_ADDUCTS + 1))

    def __len__(self) -> int:
        return len(self.rows)

    def window(self, adduct: int, precursor: float, far: float = FAR) -> tuple[int, int]:
        """The references of one adduct whose precursor is within `far` of `precursor`: [lo, hi)."""
        a, b = int(self.start[adduct]), int(self.start[adduct + 1])
        lo, hi = np.searchsorted(self.prec[a:b], [precursor - far, precursor + far])
        return a + int(lo), a + int(hi)

    def view(self, lo: int, hi: int) -> Spectra:
        off = self.spectra.offsets
        return Spectra(off[lo : hi + 1] - off[lo], self.spectra.mz[off[lo] : off[hi]], self.spectra.intensity[off[lo] : off[hi]])


def pick_query(source, rows, per_adduct: int = PER_ADDUCT) -> np.ndarray:
    """The query's spectra that are compared: with one of the test's adducts, at most per_adduct of an adduct (the ones
    with the most peaks)."""
    rows = np.asarray(rows, np.int64)
    rows = rows[(source.row_adduct[rows] < N_TEST_ADDUCTS) & (source.row_prec[rows] > 0)] if len(rows) else rows
    if not len(rows):
        return rows
    lens = source.off[rows + 1] - source.off[rows]
    rows = rows[np.lexsort((rows, -lens, source.row_adduct[rows]))]
    a = source.row_adduct[rows]
    new = np.r_[True, a[1:] != a[:-1]]
    first = np.maximum.accumulate(np.where(new, np.arange(len(rows)), 0))
    return rows[np.arange(len(rows)) - first < per_adduct]


def compare(q: Spectra, q_adduct, q_prec, refs: Spectra, r_adduct, r_prec, tol: float = TOL) -> tuple[float, float, int, float]:
    """The best pair of some query spectra and some references (the same adduct only): (similarity, direct, paired
    peaks, shift), zeros when no pair has MATCHES peaks."""
    best = (0.0, 0.0, 0, 0.0)
    r_adduct, r_prec = np.asarray(r_adduct), np.asarray(r_prec, np.float64)
    for j in range(len(q)):
        mz, it = q.peaks(j)
        sel = np.flatnonzero((r_adduct == q_adduct[j]) & (refs.lengths() >= MIN_PEAKS))
        if len(mz) < MIN_PEAKS or not len(sel):
            continue
        sim, direct, n = shifted_similarity(mz, it, float(q_prec[j]), refs.subset(sel), r_prec[sel], tol)
        sim = np.where(n >= MATCHES, sim, 0.0)
        k = int(np.argmax(sim))
        if sim[k] > best[0]:
            best = (float(sim[k]), float(direct[k]), int(n[k]), float(q_prec[j] - r_prec[sel][k]))
    return best


def neighbours(bank: Bank, q: Spectra, q_adduct, q_prec, exclude=None, top: int = TOP, far: float = FAR) -> dict:
    """The library's molecules nearest to a query by spectrum, best first: {mol (the bank's molecules), sim, direct, n,
    shift}. exclude: molecules that are no neighbours (the answer itself on the bench)."""
    parts = []
    for j in range(len(q)):
        mz, it = q.peaks(j)
        a = int(q_adduct[j])
        if len(mz) < MIN_PEAKS or a >= N_TEST_ADDUCTS:
            continue
        lo, hi = bank.window(a, float(q_prec[j]), far)
        for c in range(lo, hi, CHUNK):
            e = min(hi, c + CHUNK)
            sim, direct, n = shifted_similarity(mz, it, float(q_prec[j]), bank.view(c, e), bank.prec[c:e], bank.tol)
            ok = (n >= MATCHES) & (sim >= FLOOR)
            if exclude is not None and len(exclude):
                ok &= ~np.isin(bank.mol[c:e], exclude)
            at = np.flatnonzero(ok)
            if len(at):
                parts.append((bank.mol[c + at], sim[at], direct[at], n[at], float(q_prec[j]) - bank.prec[c + at]))
    if not parts:
        return {"mol": np.zeros(0, np.int64), "sim": np.zeros(0, np.float32), "direct": np.zeros(0, np.float32), "n": np.zeros(0, np.int32),
                "shift": np.zeros(0, np.float32)}
    mol, sim, direct, n, shift = (np.concatenate(x) for x in zip(*parts))
    order = np.lexsort((mol, -sim))                                       # best first; a molecule's first place is its best pair
    _, first = np.unique(mol[order], return_index=True)
    keep = order[np.sort(first)][:top]
    return {"mol": mol[keep], "sim": sim[keep].astype(np.float32), "direct": direct[keep].astype(np.float32), "n": n[keep].astype(np.int32),
            "shift": shift[keep].astype(np.float32)}


# ---- a file of queries --------------------------------------------------------------------------------------------
def _query(i: int) -> tuple:
    """One query of a file: its neighbours in the bank, or the error that stopped it."""
    bank, store, asked = _STATE["bank"], _STATE["store"], _STATE["asked"]
    try:
        q_rows = pick_query(store, asked[i])
        if not len(q_rows):
            return i, None, None
        q = ready(store, q_rows, bank.tol)
        return i, neighbours(bank, q, store.row_adduct[q_rows], store.row_prec[q_rows], None, _STATE["top"], _STATE["far"]), None
    except Exception as err:  # noqa: BLE001  (one query's failure is that query's alone)
        return i, None, f"{type(err).__name__}: {err}"


def of_queries(data, store, asked: list, procs: int = 1, top: int = TOP, far: float = FAR, per_mol: int = PER_MOL,
               seconds: float | None = None) -> tuple[pd.DataFrame, dict]:
    """The neighbours of every query of a file. data: the library (casmi26.zero.encoder.Data); store: the file's spectra,
    held as the library's are (casmi26.zero.infer.Store); asked: per query, the rows of its spectra (as the bench asks
    them: query_rows(i, MAX_SPEC)). seconds: the time the comparisons may take; the queries not reached by then have no
    neighbours and are named. -> rows (mol: the query's number; nb: the neighbour, a molecule of the library by its
    name; own: False; sim, direct, n, shift), and what was done (queries, with a neighbour, left, failed, seconds)."""
    began = time.time()
    bank = Bank(data, per_mol)
    names = data.mols["mol"].to_numpy(dtype=object)
    todo = [i for i, rows in enumerate(asked) if len(rows)]
    _STATE.update(bank=bank, store=store, asked=asked, top=top, far=far)
    got, failed = {}, []
    try:
        if procs > 1 and len(todo) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(min(procs, len(todo))) as pool:
                for i, g, err in pool.imap_unordered(_query, todo, chunksize=1):
                    got[i] = g
                    if err:
                        failed.append((i, err))
                    if seconds is not None and time.time() - began > seconds:
                        pool.terminate()
                        break
        else:
            for i in todo:
                i, g, err = _query(i)
                got[i] = g
                if err:
                    failed.append((i, err))
                if seconds is not None and time.time() - began > seconds:
                    break
    finally:
        for k in ("bank", "store", "asked"):
            _STATE.pop(k, None)
    left = sorted(set(todo) - set(got))
    parts = [pd.DataFrame({"mol": np.full(len(g["mol"]), i, np.int64), "nb": names[g["mol"]], "own": False, "sim": g["sim"], "direct": g["direct"],
                           "n": g["n"], "shift": g["shift"]}) for i, g in sorted(got.items()) if g is not None and len(g["mol"])]
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        {"mol": np.zeros(0, np.int64), "nb": np.zeros(0, object), "own": np.zeros(0, bool), "sim": np.zeros(0, np.float32),
         "direct": np.zeros(0, np.float32), "n": np.zeros(0, np.int32), "shift": np.zeros(0, np.float32)})
    return rows, {"references": int(len(bank)), "molecules": int(len(np.unique(bank.mol))), "queries": int(len(todo)),
                  "with_a_neighbour": int(rows["mol"].nunique()), "rows": int(len(rows)), "left": left, "failed": failed,
                  "top": int(top), "seconds": round(time.time() - began, 1)}


# ---- the panel ----------------------------------------------------------------------------------------------------
def _one(mol: int) -> tuple:
    """One panel molecule: its neighbours, and what its own spectra in the library would give in world A."""
    bank, data, lib = _STATE["bank"], _STATE["data"], _STATE["lib"]
    asked = data.query_rows(mol, MAX_SPEC)
    q_rows = pick_query(data, asked)
    if not len(q_rows):
        return mol, None, None
    q = ready(data, q_rows, bank.tol)
    q_adduct, q_prec = data.row_adduct[q_rows], data.row_prec[q_rows]
    got = neighbours(bank, q, q_adduct, q_prec, np.array([mol], np.int64), _STATE["top"], _STATE["far"])
    own = None
    mine = lib.own(mol, asked)
    mine = pick_query(data, mine[np.isin(data.row_adduct[mine], q_adduct)], PER_MOL) if len(mine) else mine
    if len(mine):
        best = compare(q, q_adduct, q_prec, ready(data, mine, bank.tol), data.row_adduct[mine], data.row_prec[mine], bank.tol)
        own = best if best[0] >= FLOOR else None
    return mol, got, own


def run(cache, folds, out, procs: int = 1, top: int = TOP, far: float = FAR, per_mol: int = PER_MOL, limit: int = 0, minutes: float = 0.0,
        seed: int = 0) -> dict:
    from casmi26.zero import libev
    from casmi26.zero.encoder import Data

    start = time.time()
    folds, out = Path(folds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(cache)
    names = data.mols["mol"].to_numpy(dtype=object)
    index = {m: i for i, m in enumerate(names)}
    panel = pd.read_csv(folds / "panel.csv")
    panel = panel[(panel["fold"] != -1) & panel["mol"].isin(index)]
    todo = np.array([index[m] for m in panel["mol"]], np.int64)
    if limit and limit < len(todo):
        todo = np.sort(np.random.default_rng(seed).choice(todo, limit, replace=False))
    bank = Bank(data, per_mol)
    _log(f"bank: {len(bank):,} reference spectra of {len(np.unique(bank.mol)):,} molecules (at most {per_mol} of a molecule with one adduct, "
         f"{len(bank.spectra.mz):,} peaks); {len(todo):,} panel molecules", start)
    _STATE.update(bank=bank, data=data, lib=libev.Library(data), top=top, far=far)
    jobs = [int(i) for i in (np.random.default_rng(seed).permutation(todo) if minutes else todo)]
    res = []

    def over() -> bool:
        return bool(minutes) and len(res) < len(jobs) and time.time() - start > 60.0 * minutes

    if procs > 1 and len(jobs) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs) as pool:
            for r in pool.imap(_one, jobs, chunksize=1):
                res.append(r)
                if len(res) % max(1, len(jobs) // 10) == 0:
                    _log(f"{len(res):,} of {len(jobs):,} molecules", start)
                if over():
                    break                                                  # leaving the pool stops its workers
    else:
        for i in jobs:
            res.append(_one(i))
            if over():
                break
    if len(res) < len(jobs):
        _log(f"the {minutes:g} minutes given are over: {len(res):,} of {len(jobs):,} molecules are done, a random draw of them", start)
    res.sort(key=lambda r: r[0])
    cols: dict = {k: [] for k in ("mol", "nb", "own", "sim", "direct", "n", "shift")}
    for mol, got, own in res:
        if got is None:
            continue
        k = len(got["mol"])
        cols["mol"].append(np.full(k + (own is not None), mol, np.int64))
        cols["nb"].append(np.r_[got["mol"], [mol] if own is not None else []].astype(np.int64))
        cols["own"].append(np.r_[np.zeros(k, bool), [True] if own is not None else []].astype(bool))
        for j, c in enumerate(("sim", "direct", "n", "shift")):
            cols[c].append(np.r_[got[c], [own[j]] if own is not None else []])
    flat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
    frame = pd.DataFrame({"mol": names[flat["mol"].astype(np.int64)], "nb": names[flat["nb"].astype(np.int64)], "own": flat["own"].astype(bool),
                          "sim": flat["sim"].astype(np.float32), "direct": flat["direct"].astype(np.float32), "n": flat["n"].astype(np.int32),
                          "shift": flat["shift"].astype(np.float32)})
    frame.to_parquet(out / "specnb_rows.parquet", index=False)
    info = summary(frame, folds, procs)
    info.update(asked=int(len(todo)), done=int(len(res)), with_spectra=int(sum(1 for r in res if r[1] is not None)), bank_spectra=int(len(bank)),
                bank_molecules=int(len(np.unique(bank.mol))), per_mol=per_mol, top=top, far=far, tol=TOL, matches=MATCHES, floor=FLOOR,
                minutes=minutes, cache=str(cache), out=str(out), procs=procs, seconds=round(time.time() - start, 1))
    (out / "specnb.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


STEPS = (1, 5, 20)                       # the answer against the best of its first 1, 5, 20 neighbours
ALIKE = 0.6                              # the Tanimoto from which two structures are called alike
BANDS = ((0.8, 1.01), (0.6, 0.8), (0.4, 0.6), (0.0, 0.4))


def summary(frame: pd.DataFrame, folds, procs: int = 1) -> dict:
    """By role: how alike the answer and its neighbours by spectrum are (Tanimoto of the fingerprints the encoder is
    taught), and by the similarity of the nearest neighbour: what a similarity is worth."""
    from casmi26.zero import fp as zfp

    folds = Path(folds)
    st = pd.read_parquet(folds / "molecules.parquet", columns=["mol", "smiles", "parent"])
    smiles = {m: (p if isinstance(p, str) and p else s) for m, s, p in zip(st["mol"], st["smiles"], st["parent"])}
    role = dict(zip(*(pd.read_csv(folds / "panel.csv")[c] for c in ("mol", "role"))))
    f = frame[~frame["own"]]
    f = f[f.groupby("mol", sort=False).cumcount() < max(STEPS)]
    wanted = sorted(set(f["mol"]) | set(f["nb"]))
    fps, ok = zfp.packed_many([smiles.get(m, "") for m in wanted], procs)
    bits = {m: np.unpackbits(fps[j]).astype(bool) for j, m in enumerate(wanted) if ok[j]}
    rows = []
    for mol, g in f.groupby("mol", sort=False):
        a = bits.get(mol)
        if a is None:
            continue
        t = np.array([float((a & bits[x]).sum()) / max(float((a | bits[x]).sum()), 1.0) if x in bits else 0.0 for x in g["nb"]])
        moved = np.abs(g["shift"].to_numpy(np.float64)) > 0.5                 # not an isomer: a group changed
        rows.append({"mol": mol, "role": role.get(mol, "?"), "sim1": float(g["sim"].iloc[0]),
                     **{f"t{k}": float(t[:k].max()) for k in STEPS}, "moved20": float(t[moved].max()) if moved.any() else 0.0})
    per = pd.DataFrame(rows)
    out: dict = {"molecules_with_neighbours": int(len(per)), "own_rows": int(frame["own"].sum()), "rows": int(len(frame)), "roles": {}, "bands": {}}
    if not len(per):
        return out
    for r in ("gold", "silver", "bronze"):
        p = per[per["role"] == r]
        if len(p):
            out["roles"][r] = {"n": int(len(p)), **{f"t{k}_median": round(float(p[f"t{k}"].median()), 3) for k in STEPS},
                               **{f"t{k}_alike": round(float((p[f"t{k}"] >= ALIKE).mean()), 4) for k in STEPS},
                               "moved20_alike": round(float((p["moved20"] >= ALIKE).mean()), 4)}
    for lo, hi in BANDS:
        p = per[(per["sim1"] >= lo) & (per["sim1"] < hi)]
        out["bands"][f"{lo:g}"] = {"n": int(len(p)), "t1_median": round(float(p["t1"].median()), 3) if len(p) else None,
                                  "t1_alike": round(float((p["t1"] >= ALIKE).mean()), 4) if len(p) else None}
    return out


def lines(info: dict) -> list[str]:
    out = [f"ZSPECNB bank: {info['bank_spectra']:,} reference spectra of {info['bank_molecules']:,} molecules; {info['done']:,} panel molecules"
           + (f" of the {info['asked']:,} asked (the {info['minutes']:g} minutes given were over: a random draw)" if info["done"] < info["asked"] else "")
           + f", {info['with_spectra']:,} with a spectrum to compare, {info['molecules_with_neighbours']:,} with a neighbour; "
           f"{info['rows']:,} rows, {info['own_rows']:,} of them the molecule's own spectra (world A)"]
    for r, d in info["roles"].items():
        out.append(f"ZSPECNB {r}: {d['n']:,} molecules | Tanimoto of the answer to the best of its first neighbours by spectrum, median and "
                   f"the share at {ALIKE:g} or more: " + ", ".join(f"first {k}: {d[f't{k}_median']:.2f}, {100 * d[f't{k}_alike']:.1f}%" for k in STEPS)
                   + f" | with a neighbour of another mass among the first {max(STEPS)}: {100 * d['moved20_alike']:.1f}%")
    parts = []
    for lo, d in info["bands"].items():
        if d["n"]:
            parts.append(f"from {lo}: {d['n']:,} molecules, Tanimoto median {d['t1_median']:.2f}, {100 * d['t1_alike']:.1f}% at {ALIKE:g} or more")
    if parts:
        out.append("ZSPECNB the nearest neighbour by its similarity: " + " | ".join(parts))
    out.append(f"ZSPECNB done in {info['seconds'] / 60:.1f} minutes ({info['procs']} cores): {info['out']}")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--top", type=int, default=TOP)
    ap.add_argument("--far", type=float, default=FAR)
    ap.add_argument("--per-mol", type=int, default=PER_MOL)
    ap.add_argument("--limit", type=int, default=0, help="only this many panel molecules, drawn at random")
    ap.add_argument("--minutes", type=float, default=0.0, help="the time the run may take: when it is over, the molecules done are written")
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.out, a.procs, a.top, a.far, a.per_mol, a.limit, a.minutes)


if __name__ == "__main__":
    cli()
