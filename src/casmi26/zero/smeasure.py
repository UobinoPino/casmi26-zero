"""What the pieces of a structure can and cannot explain: the measures the next simulator is built on.

The simulator S (casmi26.zero.sim) shares the intensity of a spectrum among the pieces of a structure, cut as
casmi26.zero.frag cuts it: at most two cleavages, -2 to +3 hydrogens moved, a peak matched within 0.005 Da, the 256
shallowest pieces kept. Whatever those pieces cannot reach, no training can predict. This module measures, on the
panel's molecules (each one's own structure against its own spectra, as the bench reads them), how much each way of
reaching further would add, and what it would add to a wrong structure as well: an extension is worth its cost when
it explains more of the answer than of the decoys (the molecule's hard negatives of casmi26.zero.mine: `iso`, isomers
at random, and `near`, the structures of its PubChem window most like it).

  today        2 cleavages, -2..+3 hydrogens, 0.005 Da
  + hydrogens  -4..+5 hydrogens moved
  + a loss     a small neutral molecule lost by a piece after the cut (LOSSES)
  + third cut  the pieces that need three cleavages
  ppm          the same pieces with a tolerance that follows the mass under 500 m/z (PPM): a light peak is matched
               within less than 0.005 Da, so fewer by chance
  by m/z       where in the spectrum the pieces explain, and where a decoy explains as much
  by adduct    the same shares by the adduct of the spectrum, and by its instrument
  the cap      how many pieces a structure has, and what the first 256 or 384 explain of what all explain
  what is left the intensity that no piece of today's kind explains (two or three cleavages, with or without one loss:
               the most the simulator's cut reaches), shared out in this order: an isotope peak of an explained peak
               (13C, or two mass units up), two losses in a row, one loss of a longer list (MORE), more hydrogens
               moved, any other subformula of the structure (a fragment no cut of ours makes), nothing at all. Next
               to the answer and its decoys, what chance gives: the answer's own peaks all moved by SHIFTED Da (half
               a CH2: the peaks keep the mass defect of an organic ion, and no fragment is there for a reason)

    python -m casmi26.zero.smeasure --cache CACHE --folds SPLIT --out OUT [--neg MINE] [--procs 28] [--limit N]
Writes OUT/smeasure.json; the log ends with the lines to read (ZSM). Nothing is trained and nothing is changed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.chem import formula_mass
from casmi26.zero import frag
from casmi26.zero.encdata import ADDUCTS, INSTRUMENTS

LOSSES = {"H2O": 18.010565, "NH3": 17.026549, "CO": 27.994915, "CO2": 43.989829, "CH2O": 30.010565, "CH4O": 32.026215,
          "C2H2O": 42.010565, "CH2O2": 46.005479}
WIDE = np.array([-4, -3, 4, 5])             # the hydrogens moved beyond frag.SHIFTS
PPM = 10.0                                  # the tolerance that follows the mass: PPM of the peak's m/z, 0.005 Da at most
BINS = (0.0, 100.0, 150.0, 200.0, 300.0, 500.0, np.inf)
CAPS = (256, 384, 512)
ROLES = ("gold", "silver", "bronze")
WHO = ("answer", "iso", "near")
STEPS = ("today", "hydrogens", "loss", "third")
PER_KIND = 2                                # decoys of each kind looked at, per molecule
GROUP_MIN = 30                              # spectra a group (an adduct, an instrument) needs to get a line
ISO1 = 1.0033548                            # a 13C in the place of a 12C
ISO2 = (1.9957959, 1.9970499, 1.9979535, 2.0067097)   # 34S, 37Cl, 81Br, two 13C
# losses the simulator does not have, one for each set of heavy atoms (the hydrogens moved make CH3 and CH4 one loss, HCN and CH5N another)
MORE = {f: formula_mass(f) for f in ("CH4", "C2H4", "C3H6", "C4H8", "CH3N", "C2H3N", "CHNO", "C2H4O2", "C3H6O", "HF", "HCl", "HBr", "SO2",
                                     "SO3", "HPO3", "H3PO4")}
TWO = {f"{a}+{b}": LOSSES[a] + LOSSES[b] for i, a in enumerate(LOSSES) for b in list(LOSSES)[i:]}
LEFT = ("iso", "two", "more", "wide", "formula", "none", "big")
SHIFTED = 7.00783                           # half a CH2: a spectrum moved by this is explained by chance alone
FORMULA_MAX = 4_000_000                     # subformulae of a structure enumerated; beyond, its rest is counted as `big`
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def nearest(ions: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """For every peak, the distance to the nearest of the sorted ions (inf when there is none)."""
    if not len(ions):
        return np.full(len(mz), np.inf)
    j = np.searchsorted(ions, mz)
    lo, hi = np.clip(j - 1, 0, len(ions) - 1), np.clip(j, 0, len(ions) - 1)
    return np.minimum(np.abs(ions[lo] - mz), np.abs(ions[hi] - mz))


def ions_of(mass: np.ndarray, shifts: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The m/z of the ions of pieces of the masses given, sorted."""
    if not len(mass):
        return np.zeros(0)
    return np.sort((mass[:, None, None] + shifts[None, :, None] * fragtree.H + offsets[None, None, :]).ravel())


def reach(fr, mz: np.ndarray, adduct: int) -> np.ndarray:
    """[len(STEPS), peaks]: for every peak, the distance to the nearest ion of each way of cutting (STEPS): today's
    pieces, the same with more hydrogens moved, the same after a neutral loss, the pieces of a third cleavage. fr: the
    structure cut with three cleavages (fragtree.fragments(smiles, 3))."""
    out = np.full((len(STEPS), len(mz)), np.inf)
    if not len(fr) or not len(mz):
        return out
    offsets = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])
    two, three = fr.mass[fr.depth <= frag.DEPTH], fr.mass[fr.depth == frag.DEPTH + 1]
    out[0] = nearest(ions_of(two, frag.SHIFTS, offsets), mz)
    out[1] = nearest(ions_of(two, WIDE, offsets), mz)
    lost = (two[:, None] - np.array(list(LOSSES.values()))[None, :]).ravel()
    out[2] = nearest(ions_of(lost[lost >= fragtree.MIN_FRAGMENT_MASS], frag.SHIFTS, offsets), mz)
    out[3] = nearest(ions_of(three, frag.SHIFTS, offsets), mz)
    return out


def subformulae(whole: np.ndarray) -> np.ndarray | None:
    """The sorted masses of the subformulae of a composition (fragtree.ELEMENTS) that a fragment could have: every
    count of every element up to the molecule's, with no more hydrogens than 2 C + N + P + 3. None when there are
    more than FORMULA_MAX of them."""
    whole = np.asarray(whole).round().astype(np.int64)
    h = fragtree.EL_INDEX["H"]
    if int(np.prod(whole + 1)) > FORMULA_MAX:
        return None
    mass, rule = np.zeros(1), np.full(1, 3.0)
    for e, n in enumerate(whole):
        if e == h or n <= 0:
            continue
        k = np.arange(n + 1)
        mass = (mass[:, None] + k[None, :] * fragtree.EL_MASS[e]).ravel()
        rule = (rule[:, None] + k[None, :] * {"C": 2.0, "N": 1.0, "P": 1.0}.get(fragtree.ELEMENTS[e], 0.0)).ravel()
    k = np.arange(int(whole[h]) + 1)
    full = mass[:, None] + k[None, :] * fragtree.H
    out = full[(k[None, :] <= rule[:, None]) & (full >= fragtree.MIN_FRAGMENT_MASS)]
    return np.sort(out)


def left_over(fr, mz: np.ndarray, w: np.ndarray, adduct: int, hit: np.ndarray, memo: dict | None = None) -> dict:
    """What the peaks no piece of today's kind explains are made of. hit [STEPS, peaks] as one_spectrum has it; w the
    peaks' shares of the intensity. `have`: the share today's pieces, one loss and a third cleavage explain together;
    left_*: the rest shared out in the order of LEFT (each peak counted once, by the first that explains it);
    more:LOSS and two:LOSS+LOSS: the rows `more` and `two` by the loss whose ion is nearest. memo: kept between the
    spectra of one structure."""
    memo = {} if memo is None else memo
    offsets = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])
    key = tuple(np.round(offsets, 6))
    if key not in memo:
        sub = subformulae(fr.whole) if len(fr) else None
        memo[key] = (ions_of(fr.mass[fr.depth <= frag.DEPTH], frag.SHIFTS, offsets),
                     None if sub is None else np.sort((sub[:, None] + offsets[None, :]).ravel()))
    base, sub = memo[key]
    have = hit[0] | hit[2] | hit[3]
    rest = ~have
    out = {"have": float(w[have].sum()), **{f"left_{k}": 0.0 for k in LEFT},
           **{f"more:{k}": 0.0 for k in MORE}, **{f"two:{k}": 0.0 for k in TWO}}
    if not rest.any():
        return out
    heavy = mz >= fragtree.MIN_FRAGMENT_MASS                # a piece that lost something is still a piece
    seen = np.sort(mz[have])
    iso = nearest(np.sort(np.concatenate([seen + d for d in (ISO1, *ISO2)])), mz) <= frag.TOL_DA if len(seen) else np.zeros(len(mz), bool)
    d_two = np.stack([nearest(base, mz + m) for m in TWO.values()])
    d_more = np.stack([nearest(base, mz + m) for m in MORE.values()])
    steps = {"iso": iso, "two": heavy & (d_two.min(0) <= frag.TOL_DA), "more": heavy & (d_more.min(0) <= frag.TOL_DA), "wide": hit[1]}
    for name, mask in steps.items():
        take = rest & mask
        out[f"left_{name}"] = float(w[take].sum())
        for table, d, tag in ((TWO, d_two, "two"), (MORE, d_more, "more")):
            if name == tag and take.any():
                for j, share in zip(d[:, take].argmin(0), w[take]):
                    out[f"{tag}:{list(table)[int(j)]}"] += float(share)
        rest = rest & ~mask
    if sub is None:
        out["left_big"] = float(w[rest].sum())
        return out
    on = nearest(sub, mz) <= frag.TOL_DA
    out["left_formula"], out["left_none"] = float(w[rest & on].sum()), float(w[rest & ~on].sum())
    return out


def tolerance(mz: np.ndarray) -> np.ndarray:
    """The tolerance that follows the mass: PPM of the m/z, never more than frag.TOL_DA."""
    return np.minimum(frag.TOL_DA, mz * PPM * 1e-6)


def one_spectrum(fr, mz, it, adduct, prec, memo: dict | None = None) -> dict | None:
    """The shares of one spectrum's intensity (below the precursor) that each way of cutting explains, and what the
    rest is made of (left_over); None for a spectrum with no such peak. memo: left_over's, for one structure."""
    mz, it = np.asarray(mz, np.float64), np.maximum(np.asarray(it, np.float64), 0.0)
    keep = (mz < prec - frag.BELOW) if np.isfinite(prec) else np.ones(len(mz), bool)
    mz, it = mz[keep], it[keep]
    if not len(mz) or it.sum() <= 0:
        return None
    w = it / it.sum()
    d = reach(fr, mz, adduct)
    hit = d <= frag.TOL_DA                                  # [steps, peaks], today's tolerance
    tight = d <= tolerance(mz)[None, :]
    first = hit[0]
    out = {"today": float(w[first].sum()), "hydrogens": float(w[~first & hit[1]].sum()), "loss": float(w[~first & hit[2]].sum()),
           "third": float(w[~first & hit[3]].sum()), "all": float(w[hit.any(0)].sum()), "ppm": float(w[tight[0]].sum()),
           "ppm_all": float(w[tight.any(0)].sum())}
    b = np.digitize(mz, BINS[1:-1])
    out["bin_w"] = np.bincount(b, w, len(BINS) - 1)
    out["bin_hit"] = np.bincount(b, w * first, len(BINS) - 1)
    out["bin_tight"] = np.bincount(b, w * tight[0], len(BINS) - 1)
    out.update(left_over(fr, mz, w, adduct, hit, memo))
    return out


def capped(smiles, spectra) -> dict:
    """The pieces the simulator reads of a structure (two cleavages), and what the first CAPS of them explain of the
    spectra, next to all of them."""
    fr = frag.pieces(smiles)
    out = {"pieces": len(fr), "caps": {}}
    if not len(fr):
        return out
    order = np.lexsort((fr.cost, fr.depth))                 # as casmi26.zero.sim.struct keeps them
    for cap in (*CAPS, 0):
        mass = fr.mass[order[:cap]] if cap else fr.mass
        got, used = 0.0, 0
        for mz, it, adduct, prec in spectra:
            mz, it = np.asarray(mz, np.float64), np.maximum(np.asarray(it, np.float64), 0.0)
            keep = (mz < prec - frag.BELOW) if np.isfinite(prec) else np.ones(len(mz), bool)
            if not keep.any() or it[keep].sum() <= 0:
                continue
            offsets = fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])
            hit = nearest(ions_of(mass, frag.SHIFTS, offsets), mz[keep]) <= frag.TOL_DA
            got += float((it[keep] * hit).sum() / it[keep].sum())
            used += 1
        out["caps"][cap] = got / used if used else float("nan")
    return out


def _start(cache) -> None:
    from casmi26.zero.encoder import Data

    _STATE["data"] = Data(cache)
    _STATE["index"] = {m: i for i, m in enumerate(_STATE["data"].mols["mol"])}


def _one(job) -> dict | None:
    mol, role, truth, decoys = job
    try:
        data = _STATE["data"]
        i = _STATE["index"].get(mol)
        rows = data.query_rows(i, frag.MAX_SPEC) if i is not None else np.zeros(0, np.int64)
        spectra = frag.spectra_of(data, rows)
        if not spectra:
            return None
        inst = [INSTRUMENTS[int(x)] if 0 <= int(x) < len(INSTRUMENTS) else "other" for x in data.row_inst[rows]]
        out = {"mol": mol, "role": role, "spectra": 0, "who": {}, "groups": {}}
        for who, structures in (("answer", [truth]), *decoys.items()):
            acc, n = {}, 0
            groups = out["groups"].setdefault(who, {})
            for smiles in structures:
                try:
                    fr = fragtree.fragments(smiles, frag.DEPTH + 1) if isinstance(smiles, str) else fragtree.EMPTY
                except Exception:  # noqa: BLE001 - a structure the fragmenter cannot cut says nothing
                    fr = fragtree.EMPTY
                if not len(fr):
                    continue
                memo: dict = {}
                for (mz, it, adduct, prec), ins in zip(spectra, inst):
                    got = one_spectrum(fr, mz, it, adduct, prec, memo)
                    if got is None:
                        continue
                    for k, v in got.items():
                        acc[k] = acc.get(k, 0.0) + v
                    n += 1
                    for key in (f"adduct {ADDUCTS[int(adduct)]}", f"instrument {ins}"):
                        g = groups.setdefault(key, [0, 0.0, 0.0])
                        g[0] += 1; g[1] += got["today"]; g[2] += got["all"]
            if n:
                out["who"][who] = {"n": n, **acc}
            if who == "answer" and n:                               # what chance gives: the answer against its own spectra, moved
                fr, memo, acc, n = fragtree.fragments(truth, frag.DEPTH + 1), {}, {}, 0
                for mz, it, adduct, prec in spectra:
                    got = one_spectrum(fr, np.asarray(mz, np.float64) + SHIFTED, it, adduct, prec + SHIFTED, memo)
                    if got is not None:
                        for k, v in got.items():
                            acc[k] = acc.get(k, 0.0) + v
                        n += 1
                if n:
                    out["who"]["moved"] = {"n": n, **acc}
        if "answer" not in out["who"]:
            return None
        out["cap"] = capped(truth, spectra)
        return out
    except Exception as err:  # noqa: BLE001 - a molecule that breaks loses its own numbers, not the measure
        return {"mol": mol, "error": f"{type(err).__name__}: {err}"}


def run(cache, folds, out, neg=None, procs: int = 1, limit: int = 0, seed: int = 0) -> dict:
    from casmi26.zero import sim as zsim
    from casmi26.zero.encoder import Data

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(cache)
    truth = zsim.truths(folds)
    names = data.mols["mol"].to_numpy(dtype=object)
    panel = [(m, r) for m, r in zip(names, data.mol_role) if r in ROLES and m in truth.index]
    if limit:
        panel = [panel[i] for i in np.sort(np.random.default_rng(seed).choice(len(panel), min(limit, len(panel)), replace=False))]
    decoys: dict = {}
    if neg and (Path(neg) / "neg.parquet").exists():
        t = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles"])
        t = t[t["mol"].isin({m for m, _ in panel}) & t["kind"].isin((1, 3))]
        t = t.groupby(["mol", "kind"], sort=False).head(PER_KIND)
        for m, kind, smiles in zip(t["mol"], t["kind"], t["smiles"]):
            decoys.setdefault(m, {}).setdefault("near" if kind == 1 else "iso", []).append(smiles)
    _log(f"{len(panel):,} panel molecules; decoys for {len(decoys):,} of them" + ("" if neg else " (no --neg: the answer's numbers only)"), start)
    jobs = [(m, r, truth[m], decoys.get(m, {})) for m, r in panel]
    got = []
    if procs > 1 and len(jobs) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs, initializer=_start, initargs=(str(cache),)) as pool:
            for n, res in enumerate(pool.imap_unordered(_one, jobs, chunksize=4), 1):
                got.append(res)
                if n % 1000 == 0:
                    _log(f"{n:,} of {len(jobs):,} molecules", start)
    else:
        _start(str(cache))
        got = [_one(job) for job in jobs]
        _STATE.clear()
    broken = [g for g in got if g and "error" in g]
    info = summarise([g for g in got if g and "error" not in g])
    info.update(molecules_asked=len(jobs), broken=len(broken), broken_first=[f"{g['mol']}: {g['error']}" for g in broken[:3]],
                losses=list(LOSSES), more=list(MORE), ppm=PPM, seconds=round(time.time() - start, 1))
    (out / "smeasure.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def summarise(got: list) -> dict:
    """The means by role (and `every`): each spectrum counts once."""
    out = {"molecules": len(got), "roles": {}, "cap": {}}
    for role in (*ROLES, "every"):
        mine = [g for g in got if role == "every" or g["role"] == role]
        if not mine:
            continue
        cell = {"molecules": len(mine), "who": {}}
        for who in (*WHO, "moved"):
            parts = [g["who"][who] for g in mine if who in g["who"]]
            n = sum(p["n"] for p in parts)
            if not n:
                continue
            d = {k: round(sum(p[k] for p in parts) / n, 4) for k in ("today", "hydrogens", "loss", "third", "all", "ppm", "ppm_all", "have",
                                                                     *(f"left_{x}" for x in LEFT))}
            for tag, table in (("more", MORE), ("two", TWO)):
                by = {x: round(sum(p[f"{tag}:{x}"] for p in parts) / n, 4) for x in table}
                d[f"{tag}_by"] = dict(sorted(((x, v) for x, v in by.items() if v > 0), key=lambda kv: -kv[1]))
            w = np.sum([p["bin_w"] for p in parts], 0)
            d["bins"] = {"share": [round(float(x), 4) for x in w / max(w.sum(), 1e-12)],
                         "explained": [round(float(x), 4) for x in np.sum([p["bin_hit"] for p in parts], 0) / np.maximum(w, 1e-12)],
                         "explained_ppm": [round(float(x), 4) for x in np.sum([p["bin_tight"] for p in parts], 0) / np.maximum(w, 1e-12)]}
            cell["who"][who] = {"spectra": int(n), **d}
            tot: dict = {}
            for g in mine:
                for key, (k, today, every) in g.get("groups", {}).get(who, {}).items():
                    t = tot.setdefault(key, [0, 0.0, 0.0])
                    t[0] += k; t[1] += today; t[2] += every
            cell["who"][who]["groups"] = {key: {"spectra": int(k), "today": round(today / k, 4), "all": round(every / k, 4)}
                                          for key, (k, today, every) in sorted(tot.items(), key=lambda kv: -kv[1][0])}
        out["roles"][role] = cell
        pcs = np.array([g["cap"]["pieces"] for g in mine if g["cap"]["pieces"]])
        if len(pcs):
            c = {"structures": int(len(pcs)), "median": float(np.median(pcs)), "p90": float(np.percentile(pcs, 90)), "max": int(pcs.max()),
                 "over": {str(cap): round(float((pcs > cap).mean()), 4) for cap in CAPS}}
            full = np.array([g["cap"]["caps"].get(0, np.nan) for g in mine if g["cap"]["pieces"]])
            c["explained_all"] = round(float(np.nanmean(full)), 4)
            for cap in CAPS:
                part = np.array([g["cap"]["caps"].get(cap, np.nan) for g in mine if g["cap"]["pieces"]])
                big = pcs > cap
                c[f"explained_{cap}"] = round(float(np.nanmean(part)), 4)
                # among the structures the cap cuts: what they keep of what all their pieces explain
                c[f"kept_{cap}_where_cut"] = round(float(np.nansum(part[big]) / max(np.nansum(full[big]), 1e-12)), 4) if big.any() else None
            out["cap"][role] = c
    return out


def lines(info: dict) -> list[str]:
    roles = [r for r in ("gold", "silver", "bronze", "every") if r in info["roles"]]
    if not roles:
        return ["ZSM no panel molecule with spectra and a structure that can be cut"]
    names = {"today": f"today: {frag.DEPTH} cleavages, {frag.SHIFTS[0]}..+{frag.SHIFTS[-1]} hydrogens, {frag.TOL_DA} Da",
             "hydrogens": f"+ hydrogens {WIDE[0]}..+{WIDE[-1]}", "loss": "+ a neutral loss after the cut", "third": "+ a third cleavage",
             "all": "all three together", "ppm": f"today's pieces within {PPM:g} ppm (0.005 Da at most)", "ppm_all": f"all three within {PPM:g} ppm"}
    out = [f"ZSM {info['molecules']:,} panel molecules, each one's own structure against its own spectra; the share of the intensity below the "
           f"precursor that the pieces explain, as answer | isomer decoys | near decoys, and in brackets answer minus isomer (what tells them apart)",
           "ZSM the rows with + say what that way of cutting ADDS to today's; worth it when it adds more to the answer than to the decoys"]
    for key in ("today", "hydrogens", "loss", "third", "all", "ppm", "ppm_all"):
        cells = []
        for role in roles:
            who = info["roles"][role]["who"]
            a = who.get("answer", {}).get(key)
            i, n = who.get("iso", {}).get(key), who.get("near", {}).get(key)
            add = key in ("hydrogens", "loss", "third")
            fmt = (lambda v: "  -  " if v is None else f"{v:+.3f}") if add else (lambda v: "  -  " if v is None else f"{v:.3f}")
            cells.append(f"{role} {fmt(a)} | {fmt(i)} | {fmt(n)}" + ("" if a is None or i is None else f" ({a - i:+.3f})"))
        out.append(f"ZSM {names[key]:44} | " + " | ".join(cells))
    left = {"have": "explained by today's kind of pieces", "left_iso": "+ an isotope peak of an explained peak",
            "left_two": "+ two losses in a row", "left_more": "+ one loss of the longer list", "left_wide": f"+ hydrogens {WIDE[0]}..+{WIDE[-1]}",
            "left_formula": "+ another subformula of the structure", "left_none": "left with no explanation",
            "left_big": "left, the structure too large to ask"}
    chance = [f"{role} today {m['today']:.3f}, all three {m['all']:.3f}" for role in roles if (m := info["roles"][role]["who"].get("moved"))]
    if chance:
        out.append(f"ZSM chance: the answer against its own peaks all moved by {SHIFTED:g} Da (half a CH2, where no fragment is for a reason): "
                   + " | ".join(chance))
    out.append("ZSM what is left: the intensity no piece of today's kind explains (two or three cleavages, with or without one loss, the most "
               "the simulator's cut reaches), shared out in this order, each peak counted once; as answer | isomer decoys | near decoys | the "
               "answer with its peaks moved (chance), and in brackets answer minus chance. A row worth adding to the simulator gives the "
               "answer more than chance and more than the decoys")
    for key, name in left.items():
        cells = []
        for role in roles:
            who = info["roles"][role]["who"]
            a, i, n, m = (who.get(x, {}).get(key) for x in (*WHO, "moved"))
            fmt = (lambda v: "  -  " if v is None else f"{v:.3f}") if key == "have" else (lambda v: "  -  " if v is None else f"{v:+.3f}")
            cells.append(f"{role} {fmt(a)} | {fmt(i)} | {fmt(n)} | {fmt(m)}" + ("" if a is None or m is None else f" ({a - m:+.3f})"))
        if key != "left_big" or any(info["roles"][r]["who"].get("answer", {}).get(key) for r in roles):
            out.append(f"ZSM   {name:42} | " + " | ".join(cells))
    for role in [r for r in ("gold", "every") if r in roles]:
        who = info["roles"][role]["who"]
        for tag, title in (("two", "two losses in a row"), ("more", "one loss of the longer list")):
            a, i = who.get("answer", {}).get(f"{tag}_by", {}), who.get("moved", {}).get(f"{tag}_by", {})
            if a:
                out.append(f"ZSM   {title}, {role}, by the loss, answer (chance): "
                           + ", ".join(f"{x} {v:+.3f} ({i.get(x, 0.0):+.3f})" for x, v in list(a.items())[:12]))
    edges = [f"under {BINS[1]:g}", *(f"{BINS[k]:g}-{BINS[k + 1]:g}" for k in range(1, len(BINS) - 2)), f"over {BINS[-2]:g}"]
    for role in [r for r in ("gold", "every") if r in roles]:
        who = info["roles"][role]["who"]
        a, i = who.get("answer"), who.get("iso")
        if not a:
            continue
        out.append(f"ZSM by the m/z of the peak, {role}: share of the intensity | explained for the answer | for an isomer decoy, at 0.005 Da "
                   f"and in brackets within {PPM:g} ppm")
        for k, name in enumerate(edges):
            out.append(f"ZSM   {name:10} {a['bins']['share'][k]:6.1%} | {a['bins']['explained'][k]:.3f} ({a['bins']['explained_ppm'][k]:.3f})"
                       + (f" | {i['bins']['explained'][k]:.3f} ({i['bins']['explained_ppm'][k]:.3f})" if i else ""))
    for role in [r for r in ("gold", "every") if r in roles]:
        who = info["roles"][role]["who"]
        a, i = who.get("answer", {}).get("groups", {}), who.get("iso", {}).get("groups", {})
        shown = [key for key, d in a.items() if d["spectra"] >= GROUP_MIN]
        if not shown:
            continue
        out.append(f"ZSM by the spectrum's adduct and instrument, {role} (groups of {GROUP_MIN} spectra or more): spectra | explained today, answer | "
                   f"isomer decoy (difference) | with all three, answer | isomer decoy (difference)")
        for key in shown:
            d, e = a[key], i.get(key)
            out.append(f"ZSM   {key:24} {d['spectra']:7,} | {d['today']:.3f} | " + ("  -  " if not e else f"{e['today']:.3f} ({d['today'] - e['today']:+.3f})")
                       + f" | {d['all']:.3f} | " + ("  -  " if not e else f"{e['all']:.3f} ({d['all'] - e['all']:+.3f})"))
    for role in roles:
        c = info["cap"].get(role)
        if not c:
            continue
        out.append(f"ZSM pieces of the answer's structure, {role} ({c['structures']:,}): median {c['median']:.0f}, 90% under {c['p90']:.0f}, most "
                   f"{c['max']:,}; more than " + ", ".join(f"{cap}: {v:.1%}" for cap, v in c["over"].items())
                   + f" | explained by all {c['explained_all']:.3f}, by the first "
                   + ", ".join(f"{cap}: {c[f'explained_{cap}']:.3f}" for cap in CAPS)
                   + " | where the cap cuts, kept of what all explain: "
                   + ", ".join(f"{cap}: " + ("-" if c[f"kept_{cap}_where_cut"] is None else f"{c[f'kept_{cap}_where_cut']:.1%}") for cap in CAPS))
    if info.get("broken"):
        out.append(f"ZSM warning: {info['broken']:,} molecules broke and are left out; the first: " + " | ".join(info["broken_first"]))
    out.append(f"ZSM {info.get('seconds', 0):.0f} s")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--neg", default=None, help="the folder of casmi26.zero.mine (neg.parquet): the decoys the answer is compared with")
    ap.add_argument("--procs", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.out, a.neg, a.procs, a.limit)


if __name__ == "__main__":
    cli()
