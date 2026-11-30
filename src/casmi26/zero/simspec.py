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

    python -m casmi26.zero.simspec --cache CACHE --folds SPLIT --sim SIMDIR --out OUT [--coconut coconut.parquet]
        [--limit 200000] [--procs 28] [--device cuda] [--seed 0]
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
from casmi26.zero import fp as zfp
from casmi26.zero import frag
from casmi26.zero import sim as zsim
from casmi26.zero.encdata import ADDUCTS, CLEAN, ELEMENTS, INSTRUMENTS, _file_id
from casmi26.zero.encoder import N_TEST_ADDUCTS, Data

SCHEMA = "zero-simspec-1"
SIMULATED = len(INSTRUMENTS)               # the instrument value of a simulated spectrum: one more than the measured ones have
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


def signature(cache, coconut, sim_dir, limit: int, seed: int) -> dict:
    meta = json.loads((Path(cache) / "meta.json").read_text())
    return {"schema": SCHEMA, "cache": [meta["signature"].get("split_md5"), meta.get("known"), meta.get("coconut_extra")], "coconut": _file_id(coconut),
            "sim": [_file_id(Path(sim_dir) / f"sim_{c}.pt") for c in COPIES], "limit": int(limit), "seed": int(seed), "clean": CLEAN}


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
    return out


def run(cache, folds, sim_dir, out, coconut=None, limit: int = 200_000, procs: int = 1, device: str | None = None, seed: int = 0,
        batch: int = 48) -> dict:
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
    sig = signature(cache, coconut, sim_dir, limit, seed)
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
    co = coconut_rows(cache, folds, coconut, procs)
    inside = np.flatnonzero((co["mass"].to_numpy() >= lo) & (co["mass"].to_numpy() <= hi))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(inside, min(int(limit), len(inside)), replace=False)) if limit and len(inside) > limit else inside
    log(f"{len(co):,} COCONUT structures in the known table, {len(inside):,} between {lo:.0f} and {hi:.0f} Da, {len(chosen):,} to simulate; "
        f"{len(tmpl):,} queries of the test's platform to borrow conditions from")
    co = co.iloc[chosen].reset_index(drop=True)
    borrowed = rng.integers(0, len(tmpl), len(co))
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
    agree, pairs_seen, short, want_peaks = 0.0, 0, 0, []
    block = 1024
    try:
        for a in range(0, len(smiles), block):
            part = smiles[a : a + block]
            structs = pool.map(_cut, part, chunksize=16) if pool is not None else [_cut(s) for s in part]
            order = sorted((i for i, s in enumerate(structs) if s is not None), key=lambda i: len(structs[i].mask))
            for b0 in range(0, len(order), batch):
                idx = order[b0 : b0 + batch]
                conds = [(tmpl[borrowed[a + i]][0], tmpl[borrowed[a + i]][1], co["mass"].iat[a + i]) for i in idx]
                res = predict(models, [structs[i] for i in idx], conds, dev, amp)
                for i, per in zip(idx, res):
                    j = a + i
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
    info = {"schema": SCHEMA, "structures": int(cut_ok.sum()), "uncut": int((~cut_ok).sum()), "blocked": int(co["blocked"].to_numpy(bool)[cut_ok].sum()),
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
        m.to_parquet(d / "mols.parquet", index=False)
        info["spectra"][c], info["peaks"][c] = int(len(n)), int(n.sum())
        info["peaks_median"][c] = float(np.median(n)) if len(n) else 0.0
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
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.sim, a.out, a.coconut, a.limit, a.procs, a.device, a.seed)


if __name__ == "__main__":
    cli()
