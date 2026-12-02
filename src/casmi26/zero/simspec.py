"""The spectra the simulator predicts for the natural products no library measured (the plan's E2).

COCONUT lists hundreds of thousands of natural products the training file has no spectrum of. The encoder's cache
holds them already as known structures (casmi26.zero.encdata: their fingerprints, among the decoys of every answer).
Here the simulator S (casmi26.zero.sim) writes the spectra each would give on the test's platform, so that the encoder
can train on them as on measured molecules. They carry an instrument value of their own, SIMULATED, which no measured
spectrum has: at the test the encoder never meets it, so it cannot take a measured spectrum for a simulated one.

  which       the COCONUT structures of the cache's known table whose mass lies where the test's platform measured
              molecules (between the 0.5th and the 99.5th percentile of them); --limit of them, drawn at random
  asked as    a query of the test's platform. Each structure borrows the query of a training molecule that platform
              measured, drawn at random: so many spectra, their adducts, their collision energies, and how many peaks
              each was left with
  a spectrum  the ions the structure's pieces can give, each with the share the simulator predicts; ions closer than
              0.005 Da are one peak (their shares add, as in the simulator's loss); intensities relative to the
              highest; under 0.5% dropped; as many of the highest kept as the borrowed spectrum had. No peak at the
              precursor: the cache drops it from the measured spectra as well
  two copies  OUT/fold from the simulator's fold copy and OUT/all from its all copy, of the same structures asked
              the same way. The encoder's fold copy reads the first: nothing of the panel reaches it through the
              simulator's weights. `blocked` marks a structure with the fingerprint of a panel or margin molecule: the
              encoder's fold copy never draws it

  wider       three options widen the set (the plan's E3); without them it is the set above, written as it was.
              --mass LOWEST MEDIAN HIGHEST (the hidden test as the competition describes it: 157 348 1159; the test
              file a participant sees is made of training examples and says nothing): the mass range goes on to
              those ends, and every structure gets a weight (mols.parquet, `w`) so that the encoder draws them with
              masses spread as such a test's would be (casmi26.zero.simextra.mass_prior). --extra TABLE
              (casmi26.zero.simextra: structures of PubChem that look like natural products): they are simulated too,
              though no row of the known table is theirs (known_row -1; their fingerprints are in extra_fp.npy, in the
              order of those rows; none has the fingerprint of a known structure); one at the split's margin or
              closer to a panel molecule is `blocked`. --minutes M: what is not simulated after M minutes is left
              without spectra (the order: COCONUT where the platform's training molecules are, which is the set of
              before; then everything else up to 700 Da; then the heavier structures; each at random)

    python -m casmi26.zero.simspec --cache CACHE --folds SPLIT --sim SIMDIR --out OUT [--coconut coconut.parquet]
        [--limit 200000] [--procs 28] [--device cuda] [--seed 0]
        [--mass 157 348 1159] [--extra extra.parquet [--limit-extra 300000]] [--minutes 150]
SIMDIR holds sim_fold.pt and sim_all.pt. --coconut: the table the cache was built from, when it has moved. Writes in
OUT/fold and OUT/all: spec_off.npy, spec_mz.npy, spec_it.npy, rows.parquet, mols.parquet; then OUT/meta.json, last (a
folder without it is made again; with the same cache, checkpoints and options it is kept). Lines to read: ZSIMSPEC.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.chem import ADDUCT_DELTA
from casmi26.zero import folds as zfolds
from casmi26.zero import fp as zfp
from casmi26.zero import frag
from casmi26.zero import sim as zsim
from casmi26.zero.encdata import ADDUCTS, CLEAN, ELEMENTS, INSTRUMENTS, _file_id
from casmi26.zero.encoder import N_TEST_ADDUCTS, Data
from casmi26.zero.simextra import mass_prior, mass_weights

SCHEMA = "zero-simspec-1"
SIMULATED = len(INSTRUMENTS)               # the instrument value of a simulated spectrum: one more than the measured ones have
HEAVY = 700.0                               # the structures above this mass are simulated last (the wider set)
TIMSTOF = INSTRUMENTS.index("timstof")     # the platform the simulator is asked for
COPIES = ("fold", "all")
_EL = np.array([fragtree.EL_INDEX[e] for e in ELEMENTS])   # the encoder's elements, among the fragmenter's
_W: dict = {}                              # what the workers that cut read (set before the pool forks)


def log(message: str) -> None:
    print(f"[zsimspec {time.strftime('%H:%M:%S')}] {message}", flush=True)


def coconut_rows(cache, folds, coconut, procs: int = 1) -> pd.DataFrame:
    """The COCONUT structures of the cache's known table, in its order: known_row, smiles, key14, mass, blocked. The
    table keeps fingerprints, not structures: they are read again from the file the cache was built from, exactly as
    casmi26.zero.encdata read them, and checked fingerprint by fingerprint against the table."""
    cache = Path(cache)
    k = pd.read_parquet(cache / "known.parquet")
    rows = np.flatnonzero(k["src"].to_numpy() == 1)
    keys = set(pd.read_parquet(Path(folds) / "molecules.parquet", columns=["inchikey14"])["inchikey14"])
    co = pd.read_parquet(coconut, columns=["smiles", "key14", "mass"])
    co = co[~co["key14"].isin(keys) & co["mass"].notna()]
    fps, ok = zfp.packed_many(co["smiles"].tolist(), procs)
    co, fps = co[ok].reset_index(drop=True), fps[ok]
    order = np.argsort(co["mass"].to_numpy(np.float64), kind="stable")      # the known table is sorted so, the same way
    same = len(order) == len(rows)
    if same:
        known_fp = np.load(cache / "known_fp.npy", mmap_mode="r")
        same = all(np.array_equal(np.asarray(known_fp[rows[a : a + 65536]]), fps[order[a : a + 65536]]) for a in range(0, len(rows), 65536))
    if not same:
        raise ValueError(f"{coconut} is not the COCONUT table {cache} was built from ({len(order):,} structures here, {len(rows):,} in the "
                         "cache's known table, or other fingerprints): give the table of that build (--coconut)")
    out = co.iloc[order].reset_index(drop=True)
    out["mass"] = out["mass"].astype(np.float64)
    out["known_row"] = rows
    out["blocked"] = k["blocked"].to_numpy(bool)[rows]
    return out


def templates(data: Data, max_spec: int = frag.MAX_SPEC) -> tuple[list, np.ndarray]:
    """What a query of the test's platform looks like: for every training molecule that platform measured with the
    test's adducts, (adduct codes, collision energies, peaks left in each spectrum) of the query the bench would ask.
    With them, the masses of those molecules. Only molecules of the role `train`: the panel lends nothing, not even
    this."""
    out, mass = [], []
    lens = np.diff(data.off)
    for m in np.flatnonzero((np.diff(data.mol_off) > 0) & (data.mol_role == "train")):
        q = data.query_rows(int(m), max_spec)
        if len(q) and (data.row_inst[q] == TIMSTOF).all() and (data.row_adduct[q] < N_TEST_ADDUCTS).all():
            out.append((data.row_adduct[q].astype(np.int64), data.row_energy[q].astype(np.float32), lens[q].astype(np.int64)))
            mass.append(data.mol_mass[m])
    return out, np.asarray(mass, np.float64)


def spectrum(mz: np.ndarray, share: np.ndarray, keep: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One predicted spectrum, cleaned as the cache cleans a measured one. mz, share: the ions and the share the
    simulator gives each (the square root of an intensity, up to a factor; 0: an ion the spectrum does not show).
    Ions closer than CLEAN's min_diff_da are one peak: their shares add, the place is their mean weighted by the
    shares. Returns (m/z ascending, intensity relative to the highest): the peaks at or above CLEAN's noise, the
    `keep` highest of them (CLEAN's max_peaks at most)."""
    on = share > 0
    mz, share = np.asarray(mz, np.float64)[on], np.asarray(share, np.float64)[on]
    if not len(mz):
        return np.zeros(0), np.zeros(0, np.float32)
    order = np.argsort(mz, kind="stable")
    mz, share = mz[order], share[order]
    peak = np.cumsum(np.r_[True, np.diff(mz) >= CLEAN["min_diff_da"]]) - 1
    s = np.bincount(peak, share)
    at = np.bincount(peak, share * mz) / s
    it = s * s
    it = it / it.max()
    sel = np.flatnonzero(it >= CLEAN["noise"])
    top = min(int(keep) if keep and keep > 0 else CLEAN["max_peaks"], CLEAN["max_peaks"])
    if len(sel) > top:
        sel = np.sort(sel[np.argsort(-it[sel], kind="stable")[:top]])
    return at[sel], it[sel].astype(np.float32)


def element_counts(st: zsim.Struct) -> np.ndarray:
    """A structure's atoms of the encoder's elements, as casmi26.zero.encdata counts them from a formula."""
    comp = np.bincount(st.atom[:, 0].astype(np.int64), minlength=len(fragtree.ELEMENTS)).astype(np.float32)
    comp[fragtree.EL_INDEX["H"]] += float(st.hyd.sum())
    return comp[_EL]


def predict(models: list, structs: list, conds: list, dev, amp: bool = False) -> list:
    """What each model predicts for structures asked on the test's platform. conds: for every structure, (adduct codes,
    collision energies, the structure's mass). Returns, for every structure, a list over its conditions of
    (m/z of its ions, [models, ions] their shares): all the structure's ions, the ones the adduct does not give or
    the precursor's region hides with share 0."""
    import torch

    cfg = getattr(models[0], "cfg", None)
    exs = [zsim.expand(s, cfg) for s in structs]
    sb, um = zsim.collate_structs(exs)
    none = np.zeros(0)
    pairs, ions = [], []
    for j, (adducts, energies, mass) in enumerate(conds):
        for a, e in zip(adducts, energies):
            prec = float(mass) + ADDUCT_DELTA[ADDUCTS[int(a)]]
            pairs.append((j, none, none.astype(np.float32), int(a), prec, float(e), TIMSTOF))
            off = fragtree.ion_offsets(frag.polarity_of(int(a)), ADDUCTS[int(a)])[: zsim.N_TYPE]
            mz = np.full((zsim.N_TYPE, len(exs[j]["sp_mass"])), np.nan)
            mz[: len(off)] = exs[j]["sp_mass"][None, :] + off[:, None]
            ions.append(mz.ravel())
    if not pairs:
        return [[] for _ in structs]
    b = zsim.to_torch({**sb, **zsim.collate_pairs(exs, pairs, um, cfg)}, dev)
    shares = []
    with torch.no_grad():
        for model in models:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                h = model.pieces(b)
            shares.append(model.shares(h.float(), b).float().cpu().numpy())
    out, k = [[] for _ in structs], 0
    for j, (adducts, _, _) in enumerate(conds):
        u = len(exs[j]["sp_mass"])
        for _ in adducts:
            p = np.stack([np.concatenate([s[k, t * um : t * um + u] for t in range(zsim.N_TYPE)]) for s in shares])
            out[j].append((ions[k], np.where(np.isfinite(ions[k])[None, :], p, 0.0)))
            k += 1
    return out


def _cut(smiles: str):
    return zsim.wrong_struct(smiles, _W.get("cfg"))


def sim_name(sim_dir) -> str:
    """The simulator's name from its results folder, as the recipes call it: zero/sim is base, zero/sim-s2 is s2."""
    name = Path(sim_dir).name
    return "base" if name == "sim" else name[4:] if name.startswith("sim-") else name


def signature(cache, coconut, sim_dir, limit: int, seed: int, extra=None, limit_extra: int = 0, mass=None, minutes: float = 0.0) -> dict:
    meta = json.loads((Path(cache) / "meta.json").read_text())
    sig = {"schema": SCHEMA, "cache": [meta["signature"].get("split_md5"), meta.get("known"), meta.get("coconut_extra")], "coconut": _file_id(coconut),
           "sim": [_file_id(Path(sim_dir) / f"sim_{c}.pt") for c in COPIES], "limit": int(limit), "seed": int(seed), "clean": CLEAN}
    if extra or mass or minutes:                                # the wider set: without it the signature is what it was
        sig["wider"] = {"extra": _file_id(extra), "limit_extra": int(limit_extra), "mass": [float(x) for x in mass] if mass else None,
                        "minutes": float(minutes)}
    return sig


def extra_rows(extra, cache, folds, coconut, lo: float, hi: float, limit: int = 0, procs: int = 1, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """The structures of a table of casmi26.zero.simextra that are simulated next to COCONUT's: in the mass range,
    not of the training file nor of COCONUT (by key), one per fingerprint and none with the fingerprint of a known
    structure (as a query its answer would be among its own decoys); at most `limit`, the lower `rank` first and at
    random within one. Returns the rows as coconut_rows gives them (known_row -1: no row of the known table is theirs;
    blocked: at the split's margin or closer to a panel molecule, as the split marks the training molecules) and their
    packed fingerprints, both sorted by mass."""
    t = pd.read_parquet(extra)
    for need in ("smiles", "mass"):
        if need not in t:
            raise KeyError(f"no column {need} in {extra}: {list(t.columns)}")
    t = t[t["mass"].notna() & (t["mass"] >= lo) & (t["mass"] <= hi)]
    if "key14" in t:
        keys = set(pd.read_parquet(Path(folds) / "molecules.parquet", columns=["inchikey14"])["inchikey14"].dropna().astype(str))
        keys |= set(pd.read_parquet(coconut, columns=["key14"])["key14"].dropna().astype(str))
        t = t[t["key14"].isna() | ~t["key14"].isin(keys)]
    else:
        t = t.assign(key14=None)
    t = t.drop_duplicates("smiles").reset_index(drop=True)
    rank = t["rank"].to_numpy() if "rank" in t else np.zeros(len(t))
    if limit and len(t) > limit:
        keep = np.sort(np.lexsort((np.random.default_rng([seed, 7]).random(len(t)), rank))[: int(limit)])
        t, rank = t.iloc[keep].reset_index(drop=True), rank[keep]
    fps, ok = zfp.packed_many(t["smiles"].tolist(), procs)
    t, fps, rank = t[ok].reset_index(drop=True), fps[ok], rank[ok]
    if len(t):                                                  # the answer of a query is its fingerprint: one structure per fingerprint,
        taken = {r.tobytes() for r in np.load(Path(cache) / "known_fp.npy")}     # and none that a known structure has
        keep = np.zeros(len(t), bool)
        for i, r in enumerate(fps):
            b = r.tobytes()
            if b not in taken:
                taken.add(b)
                keep[i] = True
        t, fps, rank = t[keep].reset_index(drop=True), fps[keep], rank[keep]
    order = np.argsort(t["mass"].to_numpy(np.float64), kind="stable")
    t, fps, rank = t.iloc[order].reset_index(drop=True), fps[order], rank[order]
    blocked = np.zeros(len(t), bool)                            # the split's margin, for these structures too
    panel = pd.read_csv(Path(folds) / "panel.csv")
    if len(t) and len(panel):
        margin = float(json.loads((Path(folds) / "manifest.json").read_text())["params"]["margin"])
        near, _ = zfolds.nearest_panel(zfolds.fingerprints(panel["canon"].tolist(), procs), zfolds.fingerprints(t["smiles"].tolist(), procs), margin, procs)
        blocked[near] = True
    out = pd.DataFrame({"smiles": t["smiles"].to_numpy(dtype=object), "key14": t["key14"].to_numpy(dtype=object), "mass": t["mass"].to_numpy(np.float64),
                        "known_row": np.full(len(t), -1, np.int64), "blocked": blocked, "rank": rank.astype(np.int8)})
    return out, fps


def lines(info: dict) -> list:
    out = [f"ZSIMSPEC {info['structures']:,} natural products of COCONUT without a measured spectrum, {info['spectra']['fold']:,} spectra as the test's "
           f"platform would ask them (mass {info['mass_window'][0]:.0f} to {info['mass_window'][1]:.0f} Da; {info['blocked']:,} structures have the "
           f"fingerprint of a panel or margin molecule and are never drawn by a fold copy); {info['uncut']:,} structures could not be cut"]
    out.append(f"ZSIMSPEC the simulator {info['sim']['name']}: fold copy at step {info['sim']['fold'].get('step')}, all copy at step "
               f"{info['sim']['all'].get('step')}" + (f"; {info['sim']['fold']['options']}" if info["sim"]["fold"].get("options") else ""))
    out.append("ZSIMSPEC adducts of the simulated spectra: " + ", ".join(f"{a} {v:.1%}" for a, v in info["adducts"].items()))
    out.append(f"ZSIMSPEC peaks in a spectrum, median: simulated {info['peaks_median']['fold']:.0f} (fold copy) and {info['peaks_median']['all']:.0f} "
               f"(all copy), the measured ones they borrow their conditions from {info['peaks_median']['measured']:.0f}; simulated spectra that had "
               f"fewer peaks to give than the borrowed one: {info['short']:.1%}")
    out.append(f"ZSIMSPEC the two copies on the same structure and conditions: cosine {info['agree']:.3f} between their predictions (1: the same "
               "spectrum; what the all copy learnt from the panel moves it this far)")
    out.append(f"ZSIMSPEC written to {info['out']} in {info['seconds'] / 60:.1f} minutes: fold for the encoder's fold copy, all for its all copy")
    w = info.get("wider")
    if w:
        said = (f"{w['prior_outside_platform']:.0%} of a test whose masses go from {w['mass'][0]:g} to {w['mass'][2]:g} Da with the median at "
                f"{w['mass'][1]:g} is expected outside it") if w["mass"] else "no mass range was given"
        out.append(f"ZSIMSPEC wider: masses from {w['mass_window'][0]:.0f} to {w['mass_window'][1]:.0f} Da; the platform's training molecules lie "
                   f"between {w['platform_window'][0]:.0f} and {w['platform_window'][1]:.0f} ({said}): {w['coconut_outside_platform']:,} of COCONUT's "
                   f"structures are outside that band, {w['coconut_outside_with_spectra']:,} of them have spectra; a structure is drawn by the weight of its mass")
        out.append(f"ZSIMSPEC wider: {w['extra']:,} structures outside the known ones ({w['extra_table'] or 'no table'}): {w['extra_with_spectra']:,} "
                   f"have spectra, {w['extra_blocked']:,} are at the split's margin or closer to a panel molecule (never drawn by a fold copy)"
                   + (f"; THE TABLE COULD NOT BE READ ({w['extra_error']})" if w.get("extra_error") else ""))
        out.append((f"ZSIMSPEC wider: {w['left_out']:,} structures were not reached in the {w['minutes']:g} minutes given and have no spectrum "
                    f"(the ones above {w['heavy']:g} Da come last)" if w["left_out"] else "ZSIMSPEC wider: every structure was reached in the time given")
                   + (f"; {w['broke']:,} structures were in a batch that could not be simulated" if w.get("broke") else ""))
    return out


def run(cache, folds, sim_dir, out, coconut=None, limit: int = 200_000, procs: int = 1, device: str | None = None, seed: int = 0,
        batch: int = 48, extra=None, limit_extra: int = 0, mass=None, minutes: float = 0.0) -> dict:
    import torch

    start = time.time()
    cache, sim_dir, out = Path(cache), Path(sim_dir), Path(out)
    meta = json.loads((cache / "meta.json").read_text())
    coconut = Path(coconut) if coconut else Path((meta["signature"].get("coconut") or [""])[0])
    if not str(coconut) or not coconut.is_file():
        raise FileNotFoundError(f"the COCONUT table {cache} was built from is not at {coconut}: give it with --coconut")
    for c in COPIES:
        if not (sim_dir / f"sim_{c}.pt").is_file():
            raise FileNotFoundError(f"no sim_{c}.pt in {sim_dir}: the simulated spectra need both copies of the simulator")
    wider = bool(extra or mass or minutes)
    if extra and not Path(extra).is_file():
        raise FileNotFoundError(f"no table of extra structures at {extra} (python -m casmi26.zero.simextra writes it)")
    sig = signature(cache, coconut, sim_dir, limit, seed, extra, limit_extra, mass, minutes)
    if (out / "meta.json").exists():
        old = json.loads((out / "meta.json").read_text())
        if old.get("signature") == sig:
            log(f"{out} was made from the same cache, simulator and options: kept")
            return old
        (out / "meta.json").unlink()
    data = Data(cache)
    tmpl, t_mass = templates(data)
    if not tmpl:
        raise RuntimeError(f"no training molecule of {cache} was measured on the test's platform with the test's adducts: nothing to borrow a query from")
    lo, hi = (float(x) for x in np.percentile(t_mass, [0.5, 99.5]))
    plo, phi = lo, hi                                           # where the platform's training molecules are
    centres = mass_prior(*mass) if mass else np.zeros(0)        # masses spread as the hidden test's are described
    if mass:
        lo, hi = min(lo, float(mass[0])), max(hi, float(mass[2]))
    co = coconut_rows(cache, folds, coconut, procs)
    within = np.flatnonzero((co["mass"].to_numpy() >= lo) & (co["mass"].to_numpy() <= hi))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(within, min(int(limit), len(within)), replace=False)) if limit and len(within) > limit else within
    log(f"{len(co):,} COCONUT structures in the known table, {len(within):,} between {lo:.0f} and {hi:.0f} Da, {len(chosen):,} to simulate; "
        f"{len(tmpl):,} queries of the test's platform to borrow conditions from")
    co = co.iloc[chosen].reset_index(drop=True)
    n_co, x_fp = len(co), np.zeros((0, zfp.NBYTES), np.uint8)
    extra_error = None
    if extra:
        try:
            ex, x_fp = extra_rows(extra, cache, folds, coconut, lo, hi, limit_extra, procs, seed)
        except Exception as exc:  # noqa: BLE001 - the natural products are the larger part of the set: it is written without the extra ones
            extra_error, x_fp = f"{type(exc).__name__}: {exc}", np.zeros((0, zfp.NBYTES), np.uint8)
            print(f"ZSIMSPEC warning: the structures of {extra} could not be read ({extra_error}): the set is written without them", flush=True)
        else:
            log(f"{len(ex):,} structures outside the known ones to simulate as well ({extra})")
            co = pd.concat([co.assign(rank=np.int8(0)), ex[["known_row", "smiles", "key14", "mass", "blocked", "rank"]]], ignore_index=True)
    borrowed = rng.integers(0, len(tmpl), len(co))
    todo = np.arange(len(co))                                   # the order the structures are simulated in
    if wider:
        m_all = co["mass"].to_numpy(np.float64)
        band = (m_all >= plo) & (m_all <= phi)
        # the natural products of the platform's band first (the set of before); the heaviest structures last: they
        # take the longest to cut, and the fewest of the test are expected there
        first = np.where((np.arange(len(co)) < n_co) & band, 0, np.where(m_all <= HEAVY, 1, 2))
        todo = np.lexsort((np.random.default_rng([seed, 11]).random(len(co)), first))
    scorers = [zsim.Scorer(sim_dir / f"sim_{c}.pt", "cpu") for c in COPIES]     # read on the CPU: the pool forks before any GPU is touched
    if scorers[0].cut != scorers[1].cut:
        raise ValueError(f"the two copies in {sim_dir} cut their structures differently: they are not copies of one simulator")
    for c, sc in zip(COPIES, scorers):
        if sc.note.get("copy") != c:
            raise ValueError(f"sim_{c}.pt in {sim_dir} is the simulator's {sc.note.get('copy')} copy: the encoder's {c} copy must not read its spectra")
    cfg = scorers[0].cfg
    smiles = co["smiles"].tolist()
    _W.update(cfg=cfg)
    pool = None
    if procs > 1 and len(smiles) > 64:
        import multiprocessing as mp

        pool = mp.get_context("fork").Pool(procs)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda"
    models = [sc.model.to(dev).eval() for sc in scorers]
    got = {c: {"mz": [], "it": [], "n": [], "mol": [], "adduct": [], "energy": [], "prec": []} for c in COPIES}
    elem = np.zeros((len(co), len(ELEMENTS)), np.float32)
    cut_ok = np.zeros(len(co), bool)
    agree, pairs_seen, short, want_peaks, left_out, broke = 0.0, 0, 0, [], 0, 0
    block = 1024
    try:
        for a in range(0, len(smiles), block):
            if minutes and (time.time() - start) / 60 > minutes:
                left_out = len(smiles) - a
                log(f"{minutes:g} minutes have passed: the {left_out:,} structures not reached yet are left without spectra")
                break
            at = todo[a : a + block]
            part = [smiles[j] for j in at]
            structs = pool.map(_cut, part, chunksize=16) if pool is not None else [_cut(s) for s in part]
            order = sorted((i for i, s in enumerate(structs) if s is not None), key=lambda i: len(structs[i].mask))
            for b0 in range(0, len(order), batch):
                idx = order[b0 : b0 + batch]
                conds = [(tmpl[borrowed[at[i]]][0], tmpl[borrowed[at[i]]][1], co["mass"].iat[int(at[i])]) for i in idx]
                try:
                    res = predict(models, [structs[i] for i in idx], conds, dev, amp)
                except Exception as exc:  # noqa: BLE001
                    if not wider:
                        raise
                    broke += len(idx)       # the wider set meets structures no run has met: one batch that breaks must not cost the set
                    log(f"a batch of {len(idx)} structures could not be simulated ({type(exc).__name__}: {str(exc)[:200]}): they are left without spectra")
                    continue
                for i, per in zip(idx, res):
                    j = int(at[i])
                    cut_ok[j] = True
                    elem[j] = element_counts(structs[i])
                    adducts, energies, peaks = tmpl[borrowed[j]]
                    for (mz, p), ad, en, n in zip(per, adducts, energies, peaks):
                        norm = np.linalg.norm(p[0]) * np.linalg.norm(p[1])
                        if norm > 0:
                            agree, pairs_seen = agree + float(p[0] @ p[1]) / float(norm), pairs_seen + 1
                        want_peaks.append(int(n))
                        for c, share in zip(COPIES, p):
                            pmz, pit = spectrum(mz, share, int(n))
                            if not len(pmz):
                                continue
                            g = got[c]
                            g["mz"].append(pmz); g["it"].append(pit); g["n"].append(len(pmz)); g["mol"].append(j)
                            g["adduct"].append(int(ad)); g["energy"].append(float(en))
                            g["prec"].append(float(co["mass"].iat[j]) + ADDUCT_DELTA[ADDUCTS[int(ad)]])
                            short += int(c == "fold" and len(pmz) < min(int(n), CLEAN["max_peaks"]))
            if (a // block) % 20 == 0:
                log(f"{min(a + block, len(smiles)):,} of {len(smiles):,} structures | {len(got['fold']['n']):,} spectra | {(time.time() - start) / 60:.1f} min")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _W.clear()
    out.mkdir(parents=True, exist_ok=True)
    own = np.arange(len(co)) < n_co                             # COCONUT's rows of the known table; the others are the extra ones
    seen = np.ones(len(co), bool)
    if left_out:
        seen[todo[len(co) - left_out :]] = False
    info = {"schema": SCHEMA, "structures": int((cut_ok & own).sum()), "uncut": int((~cut_ok & own & seen).sum()),
            "blocked": int(co["blocked"].to_numpy(bool)[cut_ok & own].sum()),
            "mass_window": [lo, hi], "limit": int(limit), "seed": int(seed), "spectra": {}, "peaks": {}, "peaks_median": {},
            "sim": {"name": sim_name(sim_dir), "dir": str(sim_dir), **{c: dict(sc.note) for c, sc in zip(COPIES, scorers)}},
            "instrument": SIMULATED, "agree": agree / max(1, pairs_seen), "short": short / max(1, len(got["fold"]["n"])), "out": str(out)}
    info["peaks_median"]["measured"] = float(np.median(np.minimum(want_peaks, CLEAN["max_peaks"]))) if want_peaks else 0.0
    counts = np.bincount(np.asarray(got["fold"]["adduct"], np.int64), minlength=len(ADDUCTS)) if got["fold"]["adduct"] else np.zeros(len(ADDUCTS))
    info["adducts"] = {ADDUCTS[i]: float(counts[i] / max(1, counts.sum())) for i in np.argsort(-counts) if counts[i]}
    for c in COPIES:
        g, d = got[c], out / c
        d.mkdir(parents=True, exist_ok=True)
        n = np.asarray(g["n"], np.int64)
        mol = np.asarray(g["mol"], np.int64)
        np.save(d / "spec_off.npy", zsim._offsets(n))
        np.save(d / "spec_mz.npy", np.concatenate(g["mz"]) if len(n) else np.zeros(0))
        np.save(d / "spec_it.npy", (np.concatenate(g["it"]) if len(n) else np.zeros(0)).astype(np.float16))
        pd.DataFrame({"mol": mol.astype(np.int32), "adduct": np.asarray(g["adduct"], np.int8), "precursor": np.asarray(g["prec"], np.float64),
                      "mass": co["mass"].to_numpy(np.float64)[mol] if len(mol) else np.zeros(0), "energy": np.asarray(g["energy"], np.float32),
                      "n_peaks": n.astype(np.int16)}).to_parquet(d / "rows.parquet", index=False)
        m = co[["known_row", "key14", "smiles", "mass", "blocked"]].copy()
        for k, el in enumerate(ELEMENTS):
            m[f"n_{el}"] = elem[:, k]
        m["n_rows"] = np.bincount(mol, minlength=len(co)) if len(mol) else 0
        if wider:                                               # how often the encoder draws each, against the others of its pool
            w = np.ones(len(co))
            if len(centres):                                    # among the structures that have spectra: the pool the encoder draws from
                has_c = m["n_rows"].to_numpy() > 0
                w[:] = 0.0
                for part in (own & has_c, ~own & has_c):
                    if part.any():
                        w[part] = mass_weights(m_all[part], centres, lo, hi)
                        w[part] /= w[part].mean()
            m.insert(len(m.columns) - 1, "w", w.astype(np.float32))
        m.to_parquet(d / "mols.parquet", index=False)
        if len(x_fp):
            np.save(d / "extra_fp.npy", x_fp)
        else:
            (d / "extra_fp.npy").unlink(missing_ok=True)
        info["spectra"][c], info["peaks"][c] = int(len(n)), int(n.sum())
        info["peaks_median"][c] = float(np.median(n)) if len(n) else 0.0
    if wider:
        has = np.bincount(np.asarray(got["fold"]["mol"], np.int64), minlength=len(co)) > 0 if got["fold"]["mol"] else np.zeros(len(co), bool)
        info["wider"] = {"mass": [float(x) for x in mass] if mass else None, "mass_window": [lo, hi], "platform_window": [plo, phi],
                         "prior_outside_platform": float(((centres < plo) | (centres > phi)).mean()) if len(centres) else 0.0,
                         "coconut_outside_platform": int((own & ~band).sum()), "coconut_outside_with_spectra": int((own & ~band & has).sum()),
                         "extra_table": str(extra) if extra else None, "extra": int((~own).sum()),
                         "extra_with_spectra": int((has & ~own).sum()), "extra_blocked": int((co["blocked"].to_numpy(bool) & ~own).sum()),
                         "limit_extra": int(limit_extra), "left_out": int(left_out), "heavy": HEAVY, "minutes": float(minutes),
                         "broke": int(broke), "extra_error": extra_error}
    info["seconds"] = round(time.time() - start, 1)
    info["signature"] = sig
    (out / "meta.json").write_text(json.dumps(info, indent=1, default=float) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--sim", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--coconut", default=None)
    ap.add_argument("--limit", type=int, default=200_000); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--device", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default=None, help="a table of casmi26.zero.simextra: structures outside the known ones, simulated as well")
    ap.add_argument("--limit-extra", type=int, default=0, help="at most so many of them (0: all)")
    ap.add_argument("--mass", type=float, nargs=3, default=None, metavar=("LOWEST", "MEDIAN", "HIGHEST"),
                    help="the masses of the hidden test as the competition describes them (157 348 1159): the range goes on to those ends, the weights follow them")
    ap.add_argument("--minutes", type=float, default=0.0, help="what is not simulated after so many minutes is left without spectra (0: no limit)")
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.sim, a.out, a.coconut, a.limit, a.procs, a.device, a.seed, extra=a.extra, limit_extra=a.limit_extra, mass=a.mass,
        minutes=a.minutes)


if __name__ == "__main__":
    cli()
