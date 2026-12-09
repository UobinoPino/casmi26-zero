"""ISDB-LOTUS: spectra CFM-ID predicted for the natural products of LOTUS, as evidence no ranker reads.

The test is natural products, and most candidates of a list were never measured: the library (casmi26.zero.libev)
knows nothing of them. The in-silico database of LOTUS (Allard et al.; Zenodo record 14887271, the files
isdb_lotus_pos_energySum.mgf and isdb_lotus_neg_energySum.mgf, CFM-ID 4.4.7, the three energies summed, [M+H]+ and
[M-H]-) gives a predicted spectrum to about 220,000 of them. A candidate whose structure LOTUS holds gets

  isdb_best  the best entropy similarity (0.02 Da, as lib_best) between one of the query's spectra and the predicted
             spectrum of the same polarity
  lotus      True: LOTUS holds the structure (a natural product somebody reported from an organism)

A predicted spectrum is not a measurement: the column stays apart from lib_best, and a candidate LOTUS does not hold has
no value (NaN), which is not a low value.

build  reads the two MGF files into a bank: the peaks cleaned as the training file's (casmi26.zero.encdata.CLEAN,
       so the precursor and what lies above it go), at most one spectrum per structure and polarity (stereoisomers share
       their InChIKey14 and CFM-ID does not read stereochemistry), and only spectra with MIN_PEAKS peaks or more after
       cleaning (CFM-ID gives some structures their precursor alone).
score  the panel's queries (the encoder's cache, as casmi26.zero.libev reads them) against the bank's spectra of every
       candidate of the table of Phase 1: isdb_rows.parquet (mol, key14, isdb_best).
lab    what it is worth on the bench, on the files of Phase 1 (out of fold), on top of the evidence the lists for
       Kaggle already take (mass 1, docs 0.2, np 1): inside every set, a candidate's score takes
         lotus W       W if LOTUS holds it
         isdb W        W x isdb_best (0 without one)
         isdb-c W      W x (isdb_best - the mean of its list's), 0 without one: the spectrum alone, without LOTUS's
                       membership
       Gold is the role to read (Enveda's natural products). On the bench the PubChem set never holds a structure of
       LOTUS but a world-C answer (COCONUT holds LOTUS and is among the known structures), so a weight on every set
       reads its world-C gain from the bench itself: the lines to read are those on the set K alone ("K only"), whose
       cost in world C (other known structures of LOTUS pushed above a PubChem answer) is real.

A list for Kaggle takes it with --isdb W (casmi26.zero.infer --isdb BANK --isdb-weight W; scripts/ship_zero.sh --isdb W,
the dataset casmi26-zero-isdb that ZISDB_UPLOAD=1 bash cluster/zero_isdb.sh uploads): inside the set K, W x isdb_best.

  python -m casmi26.zero.isdb build --raw RAW --out BANK
  python -m casmi26.zero.isdb score --bank BANK --cache CACHE --rank RANK --out OUT [--procs N]
  python -m casmi26.zero.isdb lab --rows OUT/isdb_rows.parquet --rank RANK --folds FOLDS --lanes BENCH --out OUT
                                  [--docs docs.parquet] [--procs N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.spectra import Spectra, _offsets, _ranges, clean, entropy_similarity

MIN_PEAKS = 3                 # a predicted spectrum keeps this many peaks after cleaning, or it is left out
TOL = 0.02                    # Da, as lib_best
MAX_SPEC = 8                  # the query's spectra, as libev reads them
FILES = ("isdb_lotus_pos_energySum.mgf", "isdb_lotus_neg_energySum.mgf")
LOTUS_W = (0.25, 0.5, 1.0)
ISDB_W = (1.0, 2.0, 4.0)
K_LOTUS_W = (0.5, 1.0, 2.0)     # the same, on the set K alone (the lines to read: see lab)
K_ISDB_W = (2.0, 4.0, 8.0)
SHIPPED = {"mass": 1.0, "docs": 0.2, "np": 1.0}   # what the list of 0.478 weighs in (scripts/ship_zero.sh --mass 1 --docs 0.2 --np 1)
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the bank --------------------------------------------------------------------------------------------------------
def read_mgf(path):
    """(fields in lower case, m/z, intensities) of every spectrum of an MGF file."""
    fields, mz, it, inside = {}, [], [], False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                fields, mz, it, inside = {}, [], [], True
            elif line == "END IONS":
                if inside:
                    yield fields, np.asarray(mz, np.float64), np.asarray(it, np.float64)
                inside = False
            elif inside:
                c = line[0]
                if c.isdigit():
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            mz.append(float(parts[0])); it.append(float(parts[1]))
                        except ValueError:
                            pass
                elif "=" in line:
                    k, v = line.split("=", 1)
                    fields[k.strip().lower()] = v.strip()


def polarity(fields: dict) -> int:
    mode = fields.get("ionmode", "").lower()
    if mode.startswith("pos") or fields.get("charge", "").endswith("+"):
        return 1
    if mode.startswith("neg") or fields.get("charge", "").endswith("-"):
        return -1
    return 0


def build(raw, out, files=FILES) -> dict:
    """The bank of the MGF files in raw: isdb_meta.parquet (key14, pol, smiles, precursor), isdb_off.npy, isdb_mz.npy,
    isdb_it.npy (the cleaned peaks), isdb.json."""
    from casmi26.zero.encdata import CLEAN

    start = time.time()
    raw, out = Path(raw), Path(out)
    paths = [raw / f for f in files if (raw / f).exists()]
    if not paths:
        raise FileNotFoundError(f"none of {', '.join(files)} in {raw}")
    out.mkdir(parents=True, exist_ok=True)
    keys, pols, smiles, precs, mzs, its = [], [], [], [], [], []
    seen, info = set(), {"files": {}, "min_peaks": MIN_PEAKS, "clean": CLEAN}
    for p in paths:
        n = dup = nokey = 0
        for f, mz, it in read_mgf(p):
            n += 1
            key = f.get("inchikey", "")[:14].upper()
            pol = polarity(f)
            try:
                prec = float(f.get("precursor_mz") or f.get("pepmass", "").split()[0])
            except (ValueError, IndexError):
                prec = np.nan
            if len(key) != 14 or not pol or not np.isfinite(prec):
                nokey += 1
                continue
            if (key, pol) in seen:
                dup += 1
                continue
            seen.add((key, pol))
            keys.append(key); pols.append(pol); smiles.append(f.get("smiles", "")); precs.append(prec); mzs.append(mz); its.append(it)
        info["files"][p.name] = {"spectra": n, "same_structure_again": dup, "without_key_polarity_or_precursor": nokey}
        _log(f"{p.name}: {n:,} spectra, {dup:,} of a structure already read, {nokey:,} without key, polarity or precursor", start)
    sp = clean(Spectra.from_lists(mzs, its), np.asarray(precs, np.float64), **CLEAN)
    keep = sp.lengths() >= MIN_PEAKS
    meta = pd.DataFrame({"key14": keys, "pol": np.asarray(pols, np.int8), "smiles": smiles, "precursor": np.asarray(precs, np.float64)})[keep]
    sp = sp.subset(np.flatnonzero(keep))
    meta.reset_index(drop=True).to_parquet(out / "isdb_meta.parquet", index=False)
    np.save(out / "isdb_off.npy", sp.offsets.astype(np.int64))
    np.save(out / "isdb_mz.npy", sp.mz.astype(np.float32))
    np.save(out / "isdb_it.npy", sp.intensity.astype(np.float32))
    info.update(read=len(keys), few_peaks=int((~keep).sum()), spectra=int(keep.sum()), structures=int(meta["key14"].nunique()),
                positive=int((meta["pol"] > 0).sum()), negative=int((meta["pol"] < 0).sum()),
                peaks_median=float(np.median(sp.lengths())) if len(sp) else 0.0, seconds=round(time.time() - start, 1))
    (out / "isdb.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"ZISDB bank: {info['spectra']:,} predicted spectra of {info['structures']:,} structures ({info['positive']:,} positive, "
          f"{info['negative']:,} negative; median {info['peaks_median']:.0f} peaks); {info['few_peaks']:,} left out with fewer than "
          f"{MIN_PEAKS} peaks after cleaning", flush=True)
    return info


def ready(sp: Spectra) -> Spectra:
    """Spectra as the entropy similarity wants them (casmi26.zero.libev.Library.ready)."""
    return clean(sp, None, tol_da=TOL, noise=0.01, max_peaks=64, weighting=True, centroid="merge")


class Bank:
    """The bank of build: a structure's predicted spectra by InChIKey14 and polarity."""

    def __init__(self, path):
        path = Path(path)
        self.meta = pd.read_parquet(path / "isdb_meta.parquet")
        self.off = np.load(path / "isdb_off.npy")
        self.mz = np.load(path / "isdb_mz.npy")
        self.it = np.load(path / "isdb_it.npy")
        self.pol = self.meta["pol"].to_numpy(np.int8)
        self.rows = {}
        for i, k in enumerate(self.meta["key14"].to_numpy(dtype=object)):
            self.rows.setdefault(k, []).append(i)
        self.keys = set(self.rows)

    def spectra(self, rows) -> Spectra:
        rows = np.asarray(rows, np.int64)
        lens = self.off[rows + 1] - self.off[rows]
        g = _ranges(self.off[rows], lens)
        return Spectra(_offsets(lens), self.mz[g], self.it[g])

    def best(self, q: Spectra, q_pol: np.ndarray, keys) -> np.ndarray:
        """isdb_best of every key: the best entropy similarity between a query spectrum (ready) and the key's predicted
        spectrum of the same polarity (a query spectrum of unknown polarity meets both); NaN without one."""
        keys = list(keys)
        out = np.full(len(keys), np.nan)
        who, rows = [], []
        for j, k in enumerate(keys):
            for r in self.rows.get(k, ()):
                who.append(j); rows.append(r)
        if not rows or not len(q):
            return out
        who, rows = np.asarray(who, np.int64), np.asarray(rows, np.int64)
        refs = ready(self.spectra(rows))
        r_pol = self.pol[rows]
        filled = refs.lengths() > 0
        for i in range(len(q)):
            mz, it = q.peaks(i)
            ok = filled & ((r_pol == q_pol[i]) | (q_pol[i] == 0))
            if not len(mz) or not ok.any():
                continue
            sim = entropy_similarity(mz, it, refs, TOL)
            np.fmax.at(out, who[ok], sim[ok])
        return out


def line(d: dict) -> str:
    """What the evidence did to a file's lists, for the log (casmi26.zero.infer)."""
    if d.get("error"):
        return f"ZINFER isdb: FAILED ({d['error'][:200]}): the lists are without it"
    f = d["firsts"]
    return (f"ZINFER isdb: weight {d['weight']:g} inside K, a bank of {d['bank']:,} predicted spectra: of {d['candidates']:,} known candidates "
            f"{d['in_lotus']:,} are in LOTUS, {d['with_a_spectrum']:,} with a spectrum of their query's polarity (median similarity "
            + (f"{d['median']:.3f}" if d.get("median") is not None else "-") + f"), in {d['seconds']:.0f} s | another first structure for "
            f"{f['other']:,} of {f['of']:,} molecules")


# ---- the panel -------------------------------------------------------------------------------------------------------
def _one(task):
    mol, keys = task
    data, bank, pol = _STATE["data"], _STATE["bank"], _STATE["pol"]
    rows = data.query_rows(mol, MAX_SPEC)
    if not len(rows):
        return mol, [], np.zeros(0)
    lens = data.off[rows + 1] - data.off[rows]
    g = _ranges(data.off[rows], lens)
    q = ready(Spectra(_offsets(lens), np.asarray(data.mz[g], np.float32), np.asarray(data.it[g], np.float32)))
    return mol, keys, bank.best(q, pol[rows], keys)


def score(bank, cache, rank_dir, out, procs: int = 1) -> dict:
    """isdb_best of every candidate of the table of Phase 1 that LOTUS holds: OUT/isdb_rows.parquet (mol, key14, isdb_best)."""
    from casmi26.zero.encoder import Data

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b = Bank(bank)
    data = Data(cache)
    pol = pd.read_parquet(Path(cache) / "rows.parquet", columns=["pol"])["pol"].to_numpy(np.int8)
    _STATE.update(data=data, bank=b, pol=pol)
    t = pd.read_parquet(Path(rank_dir) / "table.parquet", columns=["mol", "key14"]).drop_duplicates()
    index = {m: i for i, m in enumerate(data.mols["mol"].to_numpy(dtype=object))}
    t = t[t["key14"].isin(b.keys) & t["mol"].isin(index)]
    tasks = [(index[m], g["key14"].tolist()) for m, g in t.groupby("mol", sort=True)]
    names = data.mols["mol"].to_numpy(dtype=object)
    _log(f"bank: {len(b.meta):,} predicted spectra; table: {len(t):,} candidates LOTUS holds, of {len(tasks):,} panel molecules", start)
    if procs > 1 and len(tasks) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs) as pool:
            res = pool.map(_one, tasks, chunksize=max(1, len(tasks) // (procs * 8)))
    else:
        res = [_one(x) for x in tasks]
    frame = pd.DataFrame({"mol": np.concatenate([np.repeat(names[m], len(k)) for m, k, _ in res]) if res else [],
                          "key14": np.concatenate([np.asarray(k, dtype=object) for _, k, _ in res]) if res else [],
                          "isdb_best": np.concatenate([v for _, _, v in res]).astype(np.float32) if res else np.zeros(0, np.float32)})
    frame.to_parquet(out / "isdb_rows.parquet", index=False)
    v = frame["isdb_best"].to_numpy(np.float64)
    info = {"candidates": int(len(frame)), "molecules": int(frame["mol"].nunique()), "with_a_spectrum_of_their_polarity": int(np.isfinite(v).sum()),
            "median": float(np.nanmedian(v)) if np.isfinite(v).any() else None, "seconds": round(time.time() - start, 1)}
    (out / "isdb_score.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"ZISDB score: {info['candidates']:,} candidates of {info['molecules']:,} panel molecules are in LOTUS, "
          f"{info['with_a_spectrum_of_their_polarity']:,} with a predicted spectrum of the query's polarity (median similarity "
          f"{info['median'] if info['median'] is not None else float('nan'):.3f}), in {info['seconds']:.0f} s", flush=True)
    return info


# ---- the lab ---------------------------------------------------------------------------------------------------------
def centred(v, group) -> np.ndarray:
    """v minus the mean of its group's known values; 0 where v is not known."""
    v = np.asarray(v, np.float64)
    mean = pd.Series(v).groupby(np.asarray(group), sort=False).transform("mean").to_numpy(np.float64)
    return np.where(np.isfinite(v), v - np.nan_to_num(mean, nan=0.0), 0.0)


def lab(rows, rank_dir, folds, lanes, out, docs=None, procs: int = 1, lotus_w=LOTUS_W, isdb_w=ISDB_W, k_lotus_w=K_LOTUS_W,
        k_isdb_w=K_ISDB_W) -> dict:
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid, gate, nplike, rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    judge = rank.Judge(folds, lanes, t, procs)
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    temp = {k: float(kag[k]["temperature"] or 1.0) for k in kinds}
    prior = {k: float(kag["priors"][k]) for k in kinds}
    base = {k: np.asarray(scores[k][kag[k]["by"]], np.float64) / temp[k] for k in kinds}
    cut = np.r_[0, np.cumsum([len(sets[k].t) for k in kinds])]
    ev = pd.read_parquet(rows)
    ev = ev.drop_duplicates(["mol", "key14"]).set_index(["mol", "key14"])["isdb_best"]
    isdb, lotus, groups, ys, roles = {}, {}, {}, {}, {}
    for k in kinds:
        s = sets[k]
        idx = pd.MultiIndex.from_arrays([s.t["mol"].to_numpy(dtype=object), s.t["key14"].to_numpy(dtype=object)])
        got = ev.reindex(idx)
        lotus[k] = idx.isin(ev.index)
        isdb[k] = got.to_numpy(np.float64)
        groups[k] = np.repeat(np.arange(len(s.sizes)), s.sizes)
        ys[k], roles[k] = s.y > 0, np.repeat(s.role, s.sizes)

    def listed(inside=None, across=None) -> pd.DataFrame:
        parts = []
        for j, k in enumerate(kinds):
            s = sets[k]
            x = base[k] + (inside[k] if inside and k in inside else 0.0)
            lp = np.log(prior[k]) + np.log(np.maximum(rank.softmax(x, s.starts, s.sizes), 1e-300))
            parts.append((s, lp if across is None else lp + across[cut[j]:cut[j + 1]]))
        return rank.shortlist(parts)

    res = {"rank": str(rank_dir), "kinds": kinds, "variants": {}, "stats": {}}
    plain = judge(listed())

    def said(name, r, ref) -> None:
        res["variants"][name] = {"worlds": {w: {role: v["mrr"] for role, v in d.items()} for w, d in r["worlds"].items()}, "board": r["board"]}
        print(evid.line(name, r, None if r is ref else ref).replace("ZEVID", "ZISDB", 1), flush=True)

    print("ZISDB MRR@25 out of fold by role and world, then (>) the board; at the end of a line, what it changes on the board "
          "against the line it is read against (the list of Phase 1, or the shipped evidence)", flush=True)
    said("the list of Phase 1", plain, plain)

    # how often the answers and the others are in LOTUS, and how alike their predicted spectra are
    for k in kinds:
        res["stats"][k] = {}
        for r in ("gold", "silver", "bronze"):
            a, o = ys[k] & (roles[k] == r), ~ys[k] & (roles[k] == r)
            if not a.any() or not o.any():
                continue
            va, vo = isdb[k][a], isdb[k][o]
            g = {"answers": int(a.sum()), "answers_in_lotus": round(float(lotus[k][a].mean()), 4), "others_in_lotus": round(float(lotus[k][o].mean()), 4),
                 "answers_isdb_median": round(float(np.nanmedian(va)), 3) if np.isfinite(va).any() else None,
                 "others_isdb_median": round(float(np.nanmedian(vo)), 3) if np.isfinite(vo).any() else None}
            # among the lists whose answer LOTUS holds with a spectrum: how often the answer has the best isdb of its list
            gi = groups[k]
            best = pd.Series(np.where(np.isfinite(isdb[k]), isdb[k], -1.0)).groupby(gi).transform("max").to_numpy()
            hit = a & np.isfinite(isdb[k])
            g["answer_best_isdb_of_its_list"] = round(float((isdb[k][hit] >= best[hit]).mean()), 4) if hit.any() else None
            res["stats"][k][r] = g
            print(f"ZISDB {k} {r}: of {g['answers']:,} answers {g['answers_in_lotus']:.1%} are in LOTUS, of the other candidates "
                  f"{g['others_in_lotus']:.1%}; median similarity to the predicted spectrum: answers {g['answers_isdb_median']}, others "
                  f"{g['others_isdb_median']}; the answer has its list's best similarity in "
                  + (f"{g['answer_best_isdb_of_its_list']:.1%}" if g["answer_best_isdb_of_its_list"] is not None else "-") + " of its lists", flush=True)
    _log("statistics done", start)

    # what the lists for Kaggle already take: mass, docs, np
    whole = pd.concat([sets[k].t[["mol", "world"]].assign(ppm=evid.ppm_of(sets[k].t)) for k in kinds], ignore_index=True)
    group = (whole["mol"].astype(str) + whole["world"].astype(str)).to_numpy()
    mass = SHIPPED["mass"] * evid.evidence(group, whole["ppm"].to_numpy(np.float64), evid.MU, evid.SIGMA, evid.EPS)
    nat = {k: nplike.evidence(nplike.scores(sets[k].t["smiles"].to_numpy(dtype=object), procs), groups[k]) for k in kinds}
    pops = {}
    if docs:
        q = t["q_mass"].to_numpy(np.float64)
        d = zdocs.read(docs, np.unique(q[np.isfinite(q)]), evid.DOCS_PPM)
        pops = {k: zdocs.of(d, sets[k].t["key14"].to_numpy(dtype=object)) for k in kinds if k in evid.DOCS_KINDS}
    shipped = {k: SHIPPED["np"] * nat[k] + (SHIPPED["docs"] * pops[k] if k in pops else 0.0) for k in kinds}
    ship = judge(listed(inside=shipped, across=mass))
    said("shipped evidence (mass 1, np 1" + (", docs 0.2)" if pops else ", no docs table)"), ship, plain)
    _log("the shipped evidence done", start)

    for w in lotus_w:
        said(f"shipped + lotus {w:g}", judge(listed(inside={k: shipped[k] + w * lotus[k] for k in kinds}, across=mass)), ship)
    for w in isdb_w:
        said(f"shipped + isdb {w:g}", judge(listed(inside={k: shipped[k] + w * np.nan_to_num(isdb[k], nan=0.0) for k in kinds}, across=mass)), ship)
    for w in isdb_w:
        said(f"shipped + isdb-c {w:g}", judge(listed(inside={k: shipped[k] + w * centred(isdb[k], groups[k]) for k in kinds}, across=mass)), ship)
    mid_l, mid_i = sorted(lotus_w)[len(lotus_w) // 2], sorted(isdb_w)[len(isdb_w) // 2]
    said(f"shipped + lotus {mid_l:g} + isdb-c {mid_i:g}",
         judge(listed(inside={k: shipped[k] + mid_l * lotus[k] + mid_i * centred(isdb[k], groups[k]) for k in kinds}, across=mass)), ship)
    # the set K alone: on the bench the PubChem set never holds a structure of LOTUS but the answer (COCONUT, which holds
    # LOTUS, is in the known structures, and a world-C answer is moved to PubChem), so every line above is read in worlds
    # A and B only; these are what a list for Kaggle would take (a structure of LOTUS is a known structure there too)
    if "K" in kinds:
        for w in k_lotus_w:
            said(f"shipped + lotus {w:g}, K only", judge(listed(inside={**shipped, "K": shipped["K"] + w * lotus["K"]}, across=mass)), ship)
        for w in k_isdb_w:
            said(f"shipped + isdb {w:g}, K only", judge(listed(inside={**shipped, "K": shipped["K"] + w * np.nan_to_num(isdb["K"], nan=0.0)},
                                                                across=mass)), ship)
        for w in k_isdb_w:
            said(f"shipped + isdb-c {w:g}, K only", judge(listed(inside={**shipped, "K": shipped["K"] + w * centred(isdb["K"], groups["K"])},
                                                                  across=mass)), ship)
    res["seconds"] = round(time.time() - start, 1)
    (out / "isdb_lab.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"ZISDB done: {out / 'isdb_lab.json'}", flush=True)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--bank", required=True)
    s.add_argument("--cache", required=True)
    s.add_argument("--rank", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--procs", type=int, default=1)
    lb = sub.add_parser("lab")
    lb.add_argument("--rows", required=True)
    lb.add_argument("--rank", required=True)
    lb.add_argument("--folds", required=True)
    lb.add_argument("--lanes", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--docs", default=None)
    lb.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.what == "build":
        build(a.raw, a.out)
    elif a.what == "score":
        score(a.bank, a.cache, a.rank, a.out, a.procs)
    else:
        lab(a.rows, a.rank, a.folds, a.lanes, a.out, a.docs, a.procs)


if __name__ == "__main__":
    main()
