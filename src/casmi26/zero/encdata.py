"""The encoder's data, built once per split and cached on the node (casmi26.zero.encoder reads it).

  spectra  every training spectrum with a readable molecule, minus the exact copies (dup_rows.npy of casmi26.zero.dups),
           cleaned for a model: peaks above precursor - 1.6 Da dropped, peaks closer than 0.005 Da merged, peaks under
           0.5% of the base peak dropped, the 64 strongest kept, intensities relative to the base peak
  rows     per spectrum: molecule, library, adduct, polarity, precursor m/z, neutral mass, collision energy, instrument
  mols     per molecule (wide key): role, fold, trainable, mass, element counts, its row in `known`
  known    the known structures sorted by mass: every training molecule (its parent) and the COCONUT structures the
           training file does not hold, with packed fingerprints (casmi26.zero.fp); `blocked` marks what the fold copy
           must never see, as an answer or as a decoy: the panel and its margin
  bank     a mass-stratified sample of PubChem (--bank-share of every row group, structures of the training file left
           out): the decoys that teach the encoder the population of the PubChem lane. --pubchem takes the whole
           database or a sample written by --bank (small enough for /work, so every node can read it)
Files in OUT: spec_off.npy, spec_mz.npy, spec_it.npy, rows.parquet, mols.parquet, known_fp.npy, known.parquet,
bank_fp.npy, bank_mass.npy, meta.json (written last: a folder without it is rebuilt; with the same inputs it is kept).

    python -m casmi26.zero.encdata --data data --folds SPLIT --out CACHE [--coconut coconut.parquet]
        [--pubchem pubchem_smiles.parquet] [--bank-share 0.03] [--procs 28]
    python -m casmi26.zero.encdata --pubchem pubchem_smiles.parquet --bank pubchem_bank.parquet [--bank-share 0.03]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi26.chem import ADDUCT_DELTA
from casmi26.data import TRAIN, collision_energy, load_meta, load_peaks, neutral_masses, normalise_adduct, polarity
from casmi26.zero import fp as zfp

ADDUCTS = [*ADDUCT_DELTA, "other+", "other-"]
INSTRUMENTS = ["timstof", "orbitrap", "qtof", "other"]   # timstof: the test's platform, and every Enveda library
ELEMENTS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
ELEMENT_SCALE = np.array([40, 60, 6, 15, 2, 2, 4, 3, 2, 2], np.float32)
CLEAN = {"min_diff_da": 0.005, "noise": 0.005, "max_peaks": 64, "weighting": False, "centroid": "merge"}
_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")
SCHEMA = "zero-encdata-1"
BANK_KEY = b"casmi26_bank_share"                    # in the metadata of a sample written by write_bank


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def instrument_family(name) -> int:
    t = str(name).lower() if name is not None else ""
    if "tims" in t:
        return 0
    if any(k in t for k in ("orbitrap", "exactive", "lumos", "fusion", "velos", "ft", "hcd", "exploris", "astral")):
        return 1
    if "tof" in t or "impact" in t or "maxis" in t or "synapt" in t or "xevo" in t:
        return 2
    return 3


def adduct_code(adduct, pol: int) -> int:
    """The adduct's token: one of the test's ten adducts, else "other" of its polarity."""
    a = normalise_adduct(adduct)
    if a in ADDUCT_DELTA:
        return ADDUCTS.index(a)
    return len(ADDUCTS) - (2 if pol >= 0 else 1)


def element_counts(formula) -> np.ndarray:
    out = np.zeros(len(ELEMENTS), np.float32)
    if isinstance(formula, str):
        for el, n in _FORMULA.findall(formula.split("+")[0].split("-")[0]):
            if el in ELEMENTS:
                out[ELEMENTS.index(el)] += int(n) if n else 1
    return out


def bank_share_of(pubchem) -> float | None:
    """The share a PubChem sample was drawn with; None for the whole database."""
    meta = pq.read_schema(pubchem).metadata or {}
    return float(meta[BANK_KEY]) if BANK_KEY in meta else None


def _sample(pubchem: Path, share: float, seed: int, start: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(smiles, key14, mass) of `share` of every row group of a mass-sorted PubChem parquet: the sample keeps its
    density along the mass axis. A file that is already a sample is read whole."""
    pf = pq.ParquetFile(pubchem)
    if bank_share_of(pubchem) is not None:
        share = 1.0
    rng = np.random.default_rng(seed)
    smiles, key, mass = [], [], []
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        t = pf.read_row_group(g, columns=["smiles", "key14", "mass"])
        if share < 1:
            t = t.take(np.sort(rng.choice(n, max(1, int(round(share * n))), replace=False)))
        smiles.append(t.column("smiles").to_numpy(zero_copy_only=False))
        key.append(t.column("key14").to_numpy(zero_copy_only=False))
        mass.append(t.column("mass").to_numpy(zero_copy_only=False).astype(np.float64))
        if g and g % 400 == 0:
            _log(f"PubChem sample: row group {g:,} of {pf.metadata.num_row_groups:,}", start)
    return np.concatenate(smiles), np.concatenate(key), np.concatenate(mass)


def write_bank(pubchem, out, share: float = 0.03, seed: int = 0) -> int:
    """A mass-stratified sample of the PubChem database as a parquet of its own (smiles, key14, mass, sorted by mass)."""
    start = time.time()
    smiles, key, mass = _sample(Path(pubchem), share, seed, start)
    order = np.argsort(mass, kind="stable")
    table = pa.table({"smiles": smiles[order], "key14": key[order], "mass": mass[order].astype(np.float32)})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table.replace_schema_metadata({BANK_KEY: repr(float(share)).encode()}), tmp, compression="zstd", row_group_size=65_536)
    tmp.replace(out)
    _log(f"wrote {out}: {len(order):,} structures, {share:.1%} of {pubchem} ({out.stat().st_size / 1e6:.0f} MB)", start)
    return len(order)


def _bank(pubchem: Path, share: float, skip_keys: set, procs: int, seed: int, start: float):
    """The PubChem decoys: (packed fingerprints, masses) sorted by mass, without the structures of the training file."""
    smiles, key, mass = _sample(pubchem, share, seed, start)
    keep = np.fromiter((k not in skip_keys for k in key), bool, len(key))
    fps, ok = zfp.packed_many(smiles[keep].tolist(), procs)
    mass = mass[keep]
    order = np.argsort(mass[ok], kind="stable")
    return fps[ok][order], mass[ok][order]


def _file_id(path) -> list | None:
    p = Path(path) if path else None
    return [str(p), p.stat().st_size, int(p.stat().st_mtime)] if p and p.exists() else None


def signature(data, folds, coconut, pubchem, bank_share: float, seed: int) -> dict:
    """What a cache was built from: the same signature means the same cache."""
    md5 = hashlib.md5((Path(folds) / "molecules.parquet").read_bytes()).hexdigest()
    dup = Path(folds) / "dup_rows.npy"
    train = Path(data) / TRAIN if Path(data).is_dir() else Path(data)
    return {"schema": SCHEMA, "split_md5": md5, "dup_rows": _file_id(dup), "train": _file_id(train), "coconut": _file_id(coconut),
            "pubchem": _file_id(pubchem), "bank_share": bank_share, "seed": seed, "clean": CLEAN, "nbits": zfp.NBITS}


def build(data, folds, out, coconut=None, pubchem=None, bank_share: float = 0.03, procs: int = 1, seed: int = 0) -> dict:
    start = time.time()
    folds, out = Path(folds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sig = signature(data, folds, coconut, pubchem, bank_share, seed)
    if (out / "meta.json").exists():
        old = json.loads((out / "meta.json").read_text())
        if old.get("signature") == sig:
            _log(f"{out} was built from the same split and sources: kept", start)
            return old
    (out / "meta.json").unlink(missing_ok=True)
    train = Path(data) / TRAIN if Path(data).is_dir() else Path(data)
    st = pd.read_parquet(folds / "molecules.parquet")

    # ---- molecules: the structure with the most spectra stands for the molecule
    rep = st.sort_values(["mol", "n_spec", "inchikey14"], ascending=[True, False, True]).drop_duplicates("mol")
    mols = rep[["mol", "role", "fold", "trainable", "parent", "formula", "mass", "np_score"]].reset_index(drop=True)
    fps, ok = zfp.packed_many(mols["parent"].tolist(), procs)
    ok &= np.isfinite(mols["mass"].to_numpy(np.float64))
    mols["has_fp"] = ok
    _log(f"{len(mols):,} molecules, {int(ok.sum()):,} with a fingerprint", start)

    # ---- known structures: the training molecules and the rest of COCONUT, sorted by mass
    k_fp, k_mass = [fps[ok]], [mols["mass"].to_numpy(np.float64)[ok]]
    k_mol, k_src = [np.flatnonzero(ok).astype(np.int32)], [np.zeros(int(ok.sum()), np.uint8)]
    blocked = mols["role"].to_numpy()[ok] != "train"
    k_blk = [blocked]
    train_keys = set(st["inchikey14"])
    n_coconut = n_twins = 0
    if coconut and Path(coconut).exists():
        co = pd.read_parquet(coconut, columns=["smiles", "key14", "mass"])
        co = co[~co["key14"].isin(train_keys) & co["mass"].notna()]
        c_fp, c_ok = zfp.packed_many(co["smiles"].tolist(), procs)
        c_fp = c_fp[c_ok]
        n_coconut = len(c_fp)
        hidden = {r.tobytes() for r in fps[ok][blocked]}                 # another drawing of a panel or margin molecule
        c_blk = np.fromiter((r.tobytes() in hidden for r in c_fp), bool, n_coconut)
        n_twins = int(c_blk.sum())
        k_fp.append(c_fp); k_mass.append(co["mass"].to_numpy(np.float64)[c_ok])
        k_mol.append(np.full(n_coconut, -1, np.int32)); k_src.append(np.ones(n_coconut, np.uint8)); k_blk.append(c_blk)
        _log(f"COCONUT adds {n_coconut:,} structures the training file does not hold ({n_twins:,} with the fingerprint of a "
             f"panel or margin molecule: blocked like them)", start)
    k_mass = np.concatenate(k_mass)
    order = np.argsort(k_mass, kind="stable")
    k_mol = np.concatenate(k_mol)[order]
    np.save(out / "known_fp.npy", np.concatenate(k_fp)[order])
    pd.DataFrame({"mass": k_mass[order], "mol": k_mol, "src": np.concatenate(k_src)[order], "blocked": np.concatenate(k_blk)[order]}
                 ).to_parquet(out / "known.parquet", index=False)
    known_row = np.full(len(mols), -1, np.int64)
    known_row[k_mol[k_mol >= 0]] = np.flatnonzero(k_mol >= 0)
    mols["known_row"] = known_row
    elem = np.stack([element_counts(f) for f in mols["formula"]]) if len(mols) else np.zeros((0, len(ELEMENTS)), np.float32)
    for j, el in enumerate(ELEMENTS):
        mols[f"n_{el}"] = elem[:, j]

    # ---- PubChem bank
    n_bank = 0
    if pubchem and Path(pubchem).exists():
        b_fp, b_mass = _bank(Path(pubchem), bank_share, train_keys, procs, seed, start)
        n_bank = len(b_mass)
        bank_share = bank_share_of(pubchem) or bank_share
        _log(f"PubChem bank: {n_bank:,} structures ({bank_share:.1%} of PubChem)", start)
    else:
        b_fp, b_mass = np.zeros((0, zfp.NBYTES), np.uint8), np.zeros(0)
    np.save(out / "bank_fp.npy", b_fp)
    np.save(out / "bank_mass.npy", b_mass)

    # ---- spectra
    meta = load_meta(train, ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "instrument_type"])
    key = meta["inchikey14"].astype(object)
    mol_idx = dict(zip(mols["mol"], range(len(mols))))
    row_mol = key.map(dict(zip(st["inchikey14"], st["mol"].map(mol_idx)))).to_numpy(np.float64)
    keep = np.isfinite(row_mol)
    keep[keep] &= ok[row_mol[keep].astype(np.int64)]
    dup = folds / "dup_rows.npy"
    n_dup = 0
    if dup.exists():
        d = np.load(dup)
        n_dup = int(keep[d].sum())
        keep[d] = False
    prec = meta["precursor_mz"].to_numpy(np.float64)
    keep &= np.isfinite(prec) & (prec > 0)
    rows = np.flatnonzero(keep)
    _log(f"{len(rows):,} of {len(meta):,} spectra kept ({n_dup:,} exact copies dropped); reading and cleaning the peaks", start)
    sp = load_peaks(train, rows, precursor_mz=prec[rows], clean_kwargs=CLEAN)
    lens = sp.lengths()
    base = np.zeros(len(lens), np.float32)
    filled = lens > 0
    base[filled] = np.maximum.reduceat(sp.intensity, sp.offsets[:-1][filled])
    rel = (sp.intensity / np.repeat(np.where(base > 0, base, 1), lens)).astype(np.float16)
    full = np.flatnonzero(filled)                                        # spectra left with no peak are dropped
    from casmi26.spectra import _offsets, _ranges

    gather = _ranges(sp.offsets[:-1][full], lens[full])
    np.save(out / "spec_off.npy", _offsets(lens[full]))
    np.save(out / "spec_mz.npy", sp.mz[gather])
    np.save(out / "spec_it.npy", rel[gather])
    rows = rows[full]
    m = meta.iloc[rows]
    pol = polarity(m)
    mass, known = neutral_masses(m)
    libs, lib_names = pd.factorize(m["ingest_lib"].astype(object))
    energy = collision_energy(train, rows).astype(np.float32)
    inst = m["instrument_type"].astype(object) if "instrument_type" in m else pd.Series([None] * len(m))
    i_codes, i_names = pd.factorize(inst)                                # code -1 (no instrument) -> "other"
    family = np.array([instrument_family(v) for v in i_names] + [3], np.int8)[i_codes]
    from casmi26.zero.folds import ENVEDA_LIBS                           # here: the trainer imports this module without RDKit

    enveda = np.isin(np.asarray(lib_names, dtype=object)[libs], ENVEDA_LIBS)
    family[enveda] = 0                                                   # Enveda's platform is the test's, whatever its label says
    a_codes, a_names = pd.factorize(m["adduct"].astype(object))
    a_table = np.array([ADDUCTS.index(normalise_adduct(a)) if normalise_adduct(a) in ADDUCT_DELTA else -1 for a in a_names] + [-1])
    adduct = a_table[a_codes]
    adduct = np.where(adduct >= 0, adduct, np.where(pol >= 0, len(ADDUCTS) - 2, len(ADDUCTS) - 1))
    rt = pd.DataFrame({
        "file_row": rows, "mol": row_mol[rows].astype(np.int32), "lib": libs.astype(np.int16),
        "adduct": adduct.astype(np.int8), "pol": pol.astype(np.int8),
        "precursor": prec[rows], "mass": mass, "adduct_known": known, "energy": energy,
        "inst": family, "n_peaks": lens[full].astype(np.int16),
    })
    rt.to_parquet(out / "rows.parquet", index=False)
    mols["n_rows"] = np.bincount(rt["mol"].to_numpy(), minlength=len(mols))
    mols.to_parquet(out / "mols.parquet", index=False)
    info = {
        "schema": SCHEMA, "spectra": int(len(rt)), "peaks": int(lens[full].sum()), "molecules": int(len(mols)),
        "molecules_with_spectra": int((mols["n_rows"] > 0).sum()), "known": int(len(k_mass)), "coconut_extra": n_coconut,
        "coconut_blocked": n_twins, "bank": n_bank, "bank_share": bank_share, "exact_copies_dropped": n_dup,
        "libs": [str(x) for x in lib_names],
        "adducts": ADDUCTS, "instruments": INSTRUMENTS, "elements": ELEMENTS, "clean": CLEAN, "nbits": zfp.NBITS,
        "spectra_by_instrument": {INSTRUMENTS[int(k)]: int(v) for k, v in pd.Series(family).value_counts().items()},
        "spectra_by_instrument_string": {str(k): int(v) for k, v in inst.value_counts().head(12).items()},
        "enveda_instrument_strings": {str(k): int(v) for k, v in inst[enveda].value_counts().head(5).items()},
        "energy_known": round(float(np.isfinite(energy).mean()), 4), "folds": str(folds), "seconds": round(time.time() - start, 1),
        "signature": sig,
    }
    (out / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    _log(f"wrote {out}: {info['spectra']:,} spectra, {info['peaks']:,} peaks, {info['known']:,} known structures, bank {n_bank:,}", start)
    return info


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data"); ap.add_argument("--folds"); ap.add_argument("--out")
    ap.add_argument("--coconut", default=None); ap.add_argument("--pubchem", default=None)
    ap.add_argument("--bank", default=None, help="only write a PubChem sample to this parquet")
    ap.add_argument("--bank-share", type=float, default=0.03); ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.bank:
        if not a.pubchem:
            ap.error("--bank needs --pubchem")
        print("ZBANK", write_bank(a.pubchem, a.bank, a.bank_share))
        return
    if not a.folds or not a.out:
        ap.error("--folds and --out are needed")
    info = build(a.data, a.folds, a.out, a.coconut, a.pubchem, a.bank_share, a.procs)
    print("ZENCDATA", json.dumps({k: v for k, v in info.items() if k not in ("libs", "adducts", "clean", "signature")}))


if __name__ == "__main__":
    cli()
