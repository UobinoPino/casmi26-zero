"""The subformula of every peak: what the encoder reads of a peak besides its m/z (the plan's idea 4, MIST's input).

Why   MIST hands its model every peak as the subformula SIRIUS assigns it, inside the precursor's formula. We do not know
      the query's formula, only its mass; so the formula is chosen here from the spectra themselves, the same way on a
      training molecule and on the test (the answer's own formula is never read: it only says, in the log, how often
      the choice is right), and every peak gets the piece of that formula that explains it.
How   for a molecule (all its spectra):
        1. the formulas of its neutral mass within PPM (CHNOPS and the halogens, inside the bounds of GRID), that
           pass the rules: RDBE an integer of 0 or more, H/C from 0.1 to 3.2, N/C at most 1.3, O/C 1.2, P/C 0.3,
           S/C 0.8, a halogen at most 0.8 of the carbons (Kind and Fiehn's seven rules, the ones a mass can check)
        2. each formula is read against the strongest TOP peaks of up to ROWS of its spectra: a peak is explained
           when a subformula (every element at most the formula's count, H free up to the formula's, RDBE of -0.5 or
           more: radical ions count) carried by the spectrum's charge (a proton, or the adduct's sodium or
           potassium) lies within TOL_DA of it. The formula chosen is the one that explains the most intensity, less
           PPM_COST per ppm of the mass error and HETERO_COST per atom of P, S or halogen (what a mass alone would
           allow and chemistry rarely does); ties go to the smaller error
        3. every peak of every spectrum of the molecule is labelled with the subformula of that formula that explains
           it best (the smallest error): its counts, and whether one does
Gives per peak (in the order of the spectra's peaks): the subformula's counts over ELEMENTS (int8) and 1 when one
      explains it (uint8); per spectrum: the formula chosen for its molecule (int16, zeros when none passed).
      The encoder (casmi26.zero.encoder --pform DIR) reads the counts, the neutral loss (the formula less the counts)
      and the flag on every peak, and the formula on the first token. A query file (casmi26.zero.infer.Store) is
      labelled by `label` itself when an encoder asks for it: the test is read as the training spectra were.

    python -m casmi26.zero.pform --cache CACHE --out OUT [--sim SIMDIR] [--procs 28] [--limit N]
Writes OUT/cache/ (pf_peak.npy, pf_hit.npy, pf_row.npy, pform.json) and with --sim OUT/sim-fold/ and OUT/sim-all/ for
the simulator's two copies. pform.json comes last; the log ends with the lines to read (ZPFORM).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from casmi26.chem import ELECTRON, H, MONOISOTOPIC, PROTON

ELEMENTS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]       # casmi26.zero.encdata.ELEMENTS
MASS = np.array([MONOISOTOPIC[e] for e in ELEMENTS], np.float64)
HEAVY = [0, 2, 3, 4, 5, 6, 7, 8, 9]                                  # every element but H
GRID = {"N": 10, "O": 25, "P": 1, "S": 2, "F": 3, "Cl": 3, "Br": 2, "I": 1}   # the most of each, besides C and H
HALOGENS_MAX = 4
C_MAX = 100
PPM, FLOOR_DA = 10.0, 0.002        # the precursor: the formula's mass within this of the neutral mass
TOL_DA, TOL_PPM = 0.002, 10.0     # a peak: a subformula's ion within the larger of the two
TOP, ROWS = 20, 8                  # the peaks and the spectra the choice reads
PPM_COST, HETERO_COST = 0.01, 0.05
MAX_FORMULAS = 150                 # the formulas a molecule's choice reads at most (the likeliest first: HETERO_COST, PPM_COST)
DECOYS = np.random.default_rng(20261208).uniform(0.0, 1.0, 64)   # where a formula's chance of explaining a peak is read
NA_ION, K_ION = MONOISOTOPIC["Na"] - ELECTRON, MONOISOTOPIC["K"] - ELECTRON
SCHEMA = "zero-pform-1"
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the precursor's formulas -------------------------------------------------------------------------------------------
_GRID: dict = {}


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Every count of N, O, P, S and the halogens inside GRID (C and H apart), and the mass of each."""
    if "g" not in _GRID:
        names = list(GRID)
        ranges = [range(GRID[n] + 1) for n in names]
        g = np.array(list(itertools.product(*ranges)), np.int16)
        hal = g[:, [names.index(x) for x in ("F", "Cl", "Br", "I")]].sum(1)
        g = g[hal <= HALOGENS_MAX]
        full = np.zeros((len(g), len(ELEMENTS)), np.int16)
        for j, n in enumerate(names):
            full[:, ELEMENTS.index(n)] = g[:, j]
        _GRID["g"], _GRID["m"] = full, full.astype(np.float64) @ MASS
    return _GRID["g"], _GRID["m"]


def rules(f: np.ndarray) -> np.ndarray:
    """True for the formulas (rows of counts over ELEMENTS) a neutral molecule can have, by the rules a mass can check."""
    f = np.asarray(f, np.int64)
    c, h, n, o, p, s = f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4], f[:, 5]
    x = f[:, 6:].sum(1)
    twice = 2 * c + 2 + n + p - h - x                                 # twice the rings plus double bonds
    cc = np.maximum(c, 1)
    return ((c >= 1) & (h >= 1) & (twice >= 0) & (twice % 2 == 0) & (h <= 3.2 * cc) & (h >= 0.1 * cc) & (n <= 1.3 * cc)
            & (o <= 1.2 * cc) & (p <= 0.3 * cc) & (s <= 0.8 * cc) & (f[:, 6:] <= 0.8 * cc[:, None]).all(1))


def formulas(mass: float, ppm: float = PPM, floor: float = FLOOR_DA) -> tuple[np.ndarray, np.ndarray]:
    """(counts [k, 10], error in ppm [k]) of the formulas within ppm of the neutral mass that pass the rules, the
    smallest errors first."""
    if not np.isfinite(mass) or mass <= 12.0:
        return np.zeros((0, len(ELEMENTS)), np.int16), np.zeros(0)
    tol = max(floor, mass * ppm * 1e-6)
    g, gm = _grid()
    out, err = [], []
    for c in range(1, min(C_MAX, int(mass // 12)) + 1):
        rem = mass - 12.0 * c - gm
        ok = rem >= -tol
        if not ok.any():
            continue
        h = np.rint(rem[ok] / H)
        e = rem[ok] - h * H
        near = (np.abs(e) <= tol) & (h >= 1)
        if not near.any():
            continue
        f = g[ok][near].copy()
        f[:, 0] = c
        f[:, 1] = h[near].astype(np.int16)
        keep = rules(f)
        out.append(f[keep])
        err.append(e[near][keep] / mass * 1e6)
    if not out:
        return np.zeros((0, len(ELEMENTS)), np.int16), np.zeros(0)
    f, e = np.concatenate(out), np.concatenate(err)
    order = np.argsort(np.abs(e), kind="stable")
    return f[order], e[order]


# ---- the peaks against one formula ----------------------------------------------------------------------------------------
def _subgrid(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every count of the heavy elements at most the formula's (H apart), and their masses."""
    ranges = [np.arange(int(f[j]) + 1) for j in HEAVY]
    mesh = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, len(HEAVY))
    sub = np.zeros((len(mesh), len(ELEMENTS)), np.int16)
    sub[:, HEAVY] = mesh
    sm = sub.astype(np.float64) @ MASS
    order = np.argsort(sm, kind="stable")                             # by mass: a peak reads only the window it can fall in
    return sub[order], sm[order]


def explain(f: np.ndarray, neutral: np.ndarray, tol: float | None = None, sub=None) -> tuple[np.ndarray, np.ndarray]:
    """(hit [p], counts [p, 10]) of peaks given as neutral masses [p, carriers] (every way the peak may be carried: a
    NaN where it may not): the subformula of f within tol, H free from 0 to f's, RDBE of -0.5 or more; the smallest
    error wins. tol: in Da; None, the larger of TOL_DA and TOL_PPM of the peak's mass."""
    neutral = np.asarray(neutral, np.float64)
    if neutral.ndim == 1:
        neutral = neutral[:, None]
    p = len(neutral)
    hit = np.zeros(p, bool)
    best = np.zeros((p, len(ELEMENTS)), np.int16)
    if not p:
        return hit, best
    sub, sm = _subgrid(f) if sub is None else sub                    # sm sorted (_subgrid)
    hmax = int(f[1])
    c, n, ph = sub[:, 0].astype(np.int64), sub[:, 2].astype(np.int64), sub[:, 4].astype(np.int64)
    x = sub[:, 6:].sum(1).astype(np.int64)
    best_err = np.full(p, np.inf)
    for k in range(neutral.shape[1]):
        m = neutral[:, k]
        live = np.isfinite(m)
        if not live.any():
            continue
        idx = np.flatnonzero(live)
        mm = m[live]
        lim = np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.abs(mm)) if tol is None else np.full(len(mm), float(tol))
        # a piece explains the peak with h hydrogens, 0 <= h <= hmax: its heavy atoms weigh between m - hmax H and m
        lo = np.searchsorted(sm, mm - hmax * H - lim, "left")
        hi = np.searchsorted(sm, mm + lim, "right")
        cnt = np.maximum(hi - lo, 0)
        total = int(cnt.sum())
        if not total:
            continue
        pi = np.repeat(np.arange(len(mm)), cnt)                        # every (peak, piece) pair of the windows
        si = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
        rem = mm[pi] - sm[si]
        h = np.rint(rem / H)
        e = np.abs(rem - h * H)
        twice = 2 * c[si] + 2 + n[si] + ph[si] - h - x[si]
        ok = (e <= lim[pi]) & (h >= 0) & (h <= hmax) & (twice >= -1)
        if not ok.any():
            continue
        pi, si, h, e = pi[ok], si[ok], h[ok], e[ok]
        order = np.lexsort((si, e, pi))                                # each peak's smallest error first
        pi, si, h, e = pi[order], si[order], h[order], e[order]
        first = np.r_[True, pi[1:] != pi[:-1]]
        pi, si, h, e = pi[first], si[first], h[first], e[first]
        rows = idx[pi]
        better = e < best_err[rows]
        if better.any():
            rows = rows[better]
            best_err[rows] = e[better]
            hit[rows] = True
            got = sub[si[better]].copy()
            got[:, 1] = h[better].astype(np.int16)
            best[rows] = got
    return hit, best


def carriers(mz: np.ndarray, adduct: str) -> np.ndarray:
    """The peaks' neutral masses [p, 3]: carried by a proton (either polarity), and by the adduct's sodium or potassium
    when it has one (NaN otherwise)."""
    mz = np.asarray(mz, np.float64)
    out = np.full((len(mz), 3), np.nan)
    negative = str(adduct).endswith("-")
    out[:, 0] = mz + PROTON if negative else mz - PROTON
    if "Na" in str(adduct) and not negative:
        out[:, 1] = mz - NA_ION
    if "+K]" in str(adduct) and not negative:
        out[:, 2] = mz - K_ION
    return out


def choose(mass: float, spectra: list) -> tuple[np.ndarray | None, dict]:
    """The formula of a molecule from its spectra [(m/z, intensity, adduct name)] (the strongest TOP peaks of each):
    (counts or None, what was read)."""
    f, err = formulas(mass)
    said = {"formulas": int(len(f))}
    if not len(f):
        return None, said
    hetero = f[:, 4:].sum(1)
    prior = HETERO_COST * hetero + PPM_COST * np.abs(err)
    keep = np.argsort(prior, kind="stable")[:MAX_FORMULAS]
    f, err, hetero = f[keep], err[keep], hetero[keep]
    peaks, weights = [], []
    for mz, it, adduct in spectra:
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        if len(mz) > TOP:
            top = np.argpartition(-it, TOP - 1)[:TOP]
            mz, it = mz[top], it[top]
        peaks.append(carriers(mz, adduct))
        weights.append(np.maximum(it, 0.0) / max(float(np.maximum(it, 0.0).sum()), 1e-12))
    if not peaks:
        k = int(np.argmin(np.abs(err)))
        return f[k], said
    allp = np.concatenate(peaks)
    w = np.concatenate(weights) / len(peaks)
    decoys = (40.0 + DECOYS * max(mass - 40.0, 1.0))[:, None]        # neutral masses anywhere under the molecule's
    score, seen = np.empty(len(f)), np.empty(len(f))
    for k in range(len(f)):
        sub = _subgrid(f[k])
        hit, _ = explain(f[k], allp, sub=sub)
        chance = float(explain(f[k], decoys, sub=sub)[0].mean())    # a richer formula explains more by chance
        seen[k] = float(w[hit].sum())
        score[k] = seen[k] - chance - PPM_COST * abs(err[k]) - HETERO_COST * hetero[k]
    order = np.lexsort((np.abs(err), -np.round(score, 9)))
    said["explained"] = round(float(seen[order[0]]), 4)
    return f[order[0]], said


def molecule(src, rows: np.ndarray, adduct_names: list) -> tuple[np.ndarray | None, list, dict]:
    """(the formula, [(hit, counts) per row], what was read) for the spectra `rows` of one molecule of src (a cache of
    casmi26.zero.encdata read by casmi26.zero.encoder.Data, simulated spectra, or a query file of casmi26.zero.infer)."""
    rows = np.asarray(rows, np.int64)
    if not len(rows):
        return None, [], {"formulas": 0}
    known = np.asarray(src.row_known[rows], bool)
    mass = float(np.median(src.row_mass[rows][known] if known.any() else src.row_mass[rows]))
    lens = np.array([int(src.off[r + 1] - src.off[r]) for r in rows])
    read = rows[known] if known.any() else rows
    read = read[np.argsort(-np.array([int(src.off[r + 1] - src.off[r]) for r in read]), kind="stable")][:ROWS]
    spectra = [(np.asarray(src.mz[src.off[r] : src.off[r + 1]]), np.asarray(src.it[src.off[r] : src.off[r + 1]], np.float64),
                adduct_names[int(src.row_adduct[r])]) for r in read]
    f, said = choose(mass, spectra)
    out = []
    if f is None:
        for n in lens:
            out.append((np.zeros(n, bool), np.zeros((n, len(ELEMENTS)), np.int16)))
        return None, out, said
    sub = _subgrid(f)
    for r in rows:
        mz = np.asarray(src.mz[src.off[r] : src.off[r + 1]], np.float64)
        out.append(explain(f, carriers(mz, adduct_names[int(src.row_adduct[r])]), sub=sub))
    return f, out, said


def groups_of(src) -> list:
    """Every molecule's spectra: the rows of each (Data and Simulated: by molecule; a query file: by molecule too)."""
    if hasattr(src, "molecules") and hasattr(src, "_off"):           # casmi26.zero.infer.Store
        return [src.rows_of(i) for i in range(len(src.molecules))]
    return [src.rows_of(m) for m in range(len(src.mol_off) - 1)]


def label(src, procs: int = 1, limit: int = 0, start: float | None = None, groups: list | None = None) -> tuple:
    """(pf_peak int8 [peaks, 10], pf_hit uint8 [peaks], pf_row int16 [rows, 10], info) for every spectrum of src."""
    from casmi26.zero.encdata import ADDUCTS

    start = time.time() if start is None else start
    groups = groups_of(src) if groups is None else groups
    jobs = [i for i, g in enumerate(groups) if len(g)]
    if limit:
        jobs = jobs[:limit]
    peaks, rows_n = int(src.off[-1]), int(len(src.off) - 1)
    pf_peak = np.zeros((peaks, len(ELEMENTS)), np.int8)
    pf_hit = np.zeros(peaks, np.uint8)
    pf_row = np.zeros((rows_n, len(ELEMENTS)), np.int16)
    chosen = np.full((len(groups), len(ELEMENTS)), -1, np.int16)
    n_form = np.zeros(len(groups), np.int64)

    def take(i: int, f, per_row, said) -> None:
        n_form[i] = said.get("formulas", 0)
        if f is None:
            return
        chosen[i] = f
        for r, (hit, counts) in zip(groups[i], per_row):
            a = int(src.off[r])
            pf_hit[a : a + len(hit)] = hit
            pf_peak[a : a + len(hit)] = np.clip(counts, 0, 127)
            pf_row[r] = f

    _STATE["src"], _STATE["groups"], _STATE["adducts"] = src, groups, list(ADDUCTS)
    if procs > 1 and len(jobs) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs) as pool:
            for done, (i, f, per_row, said) in enumerate(pool.imap_unordered(_one, jobs, chunksize=32), 1):
                take(i, f, per_row, said)
                if done % 20000 == 0:
                    _log(f"{done:,} of {len(jobs):,} molecules", start)
    else:
        for done, i in enumerate(jobs, 1):
            take(*_one(i))
            if done % 5000 == 0:
                _log(f"{done:,} of {len(jobs):,} molecules", start)
    info = describe(src, groups, jobs, chosen, n_form, pf_hit)
    return pf_peak, pf_hit, pf_row, info


def _one(i: int):
    src, groups, adducts = _STATE["src"], _STATE["groups"], _STATE["adducts"]
    f, per_row, said = molecule(src, groups[i], adducts)
    return i, f, per_row, said


def describe(src, groups, jobs, chosen, n_form, pf_hit) -> dict:
    """What to read: how many molecules got a formula, how many formulas a mass allows, how much of the intensity the
    labels explain, and (when src knows its molecules' formulas) how often the one chosen is the answer's."""
    jobs = np.asarray(jobs, np.int64)
    got = chosen[jobs, 0] >= 0 if len(jobs) else np.zeros(0, bool)
    peaks = [np.arange(src.off[r], src.off[r + 1]) for i in jobs for r in groups[i]]
    idx = np.concatenate(peaks) if peaks else np.zeros(0, np.int64)
    it = np.maximum(np.asarray(src.it[idx], np.float64), 0.0) if len(idx) else np.zeros(0)
    hit = pf_hit[idx].astype(bool) if len(idx) else np.zeros(0, bool)
    info = {"molecules": int(len(jobs)), "with_a_formula": int(got.sum()),
            "formulas_median": float(np.median(n_form[jobs])) if len(jobs) else 0.0,
            "formulas_p90": float(np.percentile(n_form[jobs], 90)) if len(jobs) else 0.0,
            "peaks": int(len(idx)), "explained_by_count": round(float(hit.mean()), 4) if len(idx) else 0.0,
            "explained_by_intensity": round(float(it[hit].sum() / max(it.sum(), 1e-12)), 4) if len(idx) else 0.0}
    truth = getattr(src, "mol_elem", None)
    if truth is not None and len(jobs) and len(truth) == len(groups):
        from casmi26.zero.encdata import ELEMENT_SCALE

        true = np.rint(np.asarray(truth)[jobs] * ELEMENT_SCALE).astype(np.int64)
        right = (chosen[jobs].astype(np.int64) == true).all(1)
        allowed = np.array([_allowed(t) for t in true])
        info["right"] = round(float(right.mean()), 4)
        info["right_when_allowed"] = round(float(right[allowed].mean()), 4) if allowed.any() else 0.0
        info["allowed"] = round(float(allowed.mean()), 4)
        mass = np.asarray(getattr(src, "mol_mass", np.full(len(groups), np.nan)))[jobs]
        bins = [(0, 300), (300, 500), (500, 800), (800, 5000)]
        info["right_by_mass"] = {f"{a}-{b}": round(float(right[(mass >= a) & (mass < b)].mean()), 4)
                                 for a, b in bins if ((mass >= a) & (mass < b)).any()}
    return info


def _allowed(true: np.ndarray) -> bool:
    """True when the formula is one the search can find (inside GRID and the rules)."""
    g = dict(zip(ELEMENTS, true))
    if any(g[e] > GRID[e] for e in GRID) or sum(g[e] for e in ("F", "Cl", "Br", "I")) > HALOGENS_MAX or g["C"] > C_MAX:
        return False
    return bool(rules(np.asarray(true)[None, :])[0])


def lines(info: dict, what: str) -> list[str]:
    out = [f"ZPFORM {what}: {info['molecules']:,} molecules, {info['with_a_formula']:,} with a formula (formulas a mass allows: "
           f"median {info['formulas_median']:.0f}, 90th percentile {info['formulas_p90']:.0f}); {info['peaks']:,} peaks, explained "
           f"{info['explained_by_count']:.1%} by count, {info['explained_by_intensity']:.1%} by intensity"
           + (f"; {info['minutes']:.1f} minutes" if info.get("minutes") is not None else "")]
    if "right" in info:
        out.append(f"ZPFORM {what}: the formula chosen is the answer's for {info['right']:.1%} of the molecules "
                   f"({info['right_when_allowed']:.1%} of the {info['allowed']:.1%} whose formula the search allows); by mass "
                   + ", ".join(f"{k} {v:.1%}" for k, v in info["right_by_mass"].items()))
    return out


# ---- files ------------------------------------------------------------------------------------------------------------------
def signature(src) -> dict:
    return {"rows": int(len(src.off) - 1), "peaks": int(src.off[-1]), "cache": (getattr(src, "meta", None) or {}).get("signature"),
            "molecules": int(len(src.mol_off) - 1) if hasattr(src, "mol_off") else None}


def write(src, out, procs: int = 1, limit: int = 0, what: str = "cache") -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"{what}: {int(len(src.off) - 1):,} spectra, {int(src.off[-1]):,} peaks, {procs} processes", start)
    pf_peak, pf_hit, pf_row, info = label(src, procs, limit, start)
    info["minutes"] = round((time.time() - start) / 60.0, 2)
    info.update(schema=SCHEMA, signature=signature(src), elements=ELEMENTS, limit=int(limit),
                settings={"ppm": PPM, "floor_da": FLOOR_DA, "tol_da": TOL_DA, "top": TOP, "rows": ROWS, "ppm_cost": PPM_COST,
                          "hetero_cost": HETERO_COST, "grid": GRID, "halogens_max": HALOGENS_MAX, "max_formulas": MAX_FORMULAS})
    np.save(out / "pf_peak.npy", pf_peak)
    np.save(out / "pf_hit.npy", pf_hit)
    np.save(out / "pf_row.npy", pf_row)
    (out / "pform.json").write_text(json.dumps(info, indent=1))      # last: a folder with it is whole
    for line in lines(info, what):
        print(line, flush=True)
    return info


def read(folder, src) -> tuple:
    """(pf_peak, pf_hit, pf_row) of `folder` for src, which must be what the folder was written for (memory maps)."""
    folder = Path(folder)
    if not (folder / "pform.json").exists():
        raise FileNotFoundError(f"no subformula labels in {folder} (python -m casmi26.zero.pform writes them; pform.json comes last)")
    info = json.loads((folder / "pform.json").read_text())
    if info.get("signature") != signature(src):
        raise ValueError(f"{folder} was written for other spectra than {getattr(src, 'cache', src)}: python -m casmi26.zero.pform again")
    if info.get("elements") != ELEMENTS:
        raise ValueError(f"{folder} was written for the elements {info.get('elements')}, not {ELEMENTS}")
    if info.get("limit"):
        raise ValueError(f"{folder} labels only the first {info['limit']:,} molecules (a rehearsal): python -m casmi26.zero.pform without --limit")
    return (np.load(folder / "pf_peak.npy", mmap_mode="r"), np.load(folder / "pf_hit.npy", mmap_mode="r"),
            np.load(folder / "pf_row.npy", mmap_mode="r"))


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="the encoder's data (casmi26.zero.encdata)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim", default="", help="the simulator's spectra (casmi26.zero.simspec): its fold and all copies are labelled too")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="the first N molecules only (a rehearsal: the encoder refuses it)")
    a = ap.parse_args(argv)
    from casmi26.zero.encoder import Data, Simulated

    data = Data(a.cache)
    out = Path(a.out)
    write(data, out / "cache", a.procs, a.limit, "cache")
    if a.sim:
        for copy in ("fold", "all"):
            if (Path(a.sim) / copy / "rows.parquet").exists():
                write(Simulated(a.sim, data, copy), out / f"sim-{copy}", a.procs, a.limit, f"simulated ({copy})")


if __name__ == "__main__":
    cli()
