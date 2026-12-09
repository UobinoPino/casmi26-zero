"""Public spectral libraries outside the training file, as a second library for the kernel (no ranker is trained on them).

The bench and Phase 1 never see these files: their panel, their candidates and their rankers stay what they were, so
nothing of the measures can leak. Only the kernel reads them, in two ways (casmi26.zero.infer --extlib):
  structures  every structure of these libraries that the training file does not hold joins the known structures (lane
              2, and lane 4's parents), as COCONUT's do
  spectra     a candidate of the set K with no reference spectrum in the training file takes lib_best, lib_mean and
              lib_same from these spectra, by the same similarity, the same cap and the same rule for copies
              (casmi26.zero.libev): on the bench a candidate with references was "a molecule somebody measured", and so
              it is here
A structure is left out when the training file holds it under any of its keys (its InChIKey first block, its metric
key, its wide key: casmi26.zero.keys), so the training file's references are never doubled and a training molecule's
evidence is the one the rankers were taught with.

Formats read: MGF and MSP (NIST and RIKEN/MS-DIAL keys, any case), plain, gzipped, or inside a zip. GNPS's own MGF
(ALL_GNPS_NO_PROPOGATED.mgf) is read too: its adduct is the last word of NAME, its library is named in ORGANISM (the
NIST-derived ones, GNPS-NIST14-MATCHES and the like, are left out like any NIST record), N/A stands for a missing field. A spectrum is kept
when it is MS2 (or says nothing), singly charged, has a precursor m/z, a structure RDKit reads (SMILES, else InChI), and,
when its adduct is one of the test's, a precursor within 0.02 Da + 20 ppm of what the structure and the adduct give.
Peaks are cleaned like the training file's (casmi26.zero.encdata.CLEAN); a molecule keeps at most MAX_PER_MOL spectra
(the test's adducts first), and the exact copies of a spectrum of the same molecule are dropped.

    python -m casmi26.zero.extlib build --raw RAW_DIR --folds SPLIT --out OUT [--procs 28]
Writes in OUT (flat: a Kaggle dataset of its own, casmi26-zero-extlib): ext_spec_off.npy, ext_spec_mz.npy,
ext_spec_it.npy, ext_rows.parquet (mol, lib, adduct, pol, precursor, energy, inst), ext_mols.parquet (mol, smiles,
key14, mass, n_rows), ext_keys.parquet (key, mol: every key of a molecule), ext_known.parquet (smiles, key14, mass) and
ext_meta.json, written last. The log ends with the lines to read (ZEXT).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "zero-extlib-1"
MAX_PER_MOL = 48
PPM, DA = 20.0, 0.02
FILES = ("ext_spec_off.npy", "ext_spec_mz.npy", "ext_spec_it.npy", "ext_rows.parquet", "ext_mols.parquet", "ext_keys.parquet",
         "ext_known.parquet", "ext_meta.json")
NOT_PUBLIC = re.compile(r"nist|wiley|mzcloud", re.I)       # libraries under a licence of their own are never read
_FIELDS = {                                                # field -> the keys that may hold it, the first found wins
    "smiles": ("smiles", "computedsmiles", "smiles2d"),
    "inchi": ("inchi", "computedinchi"),
    "inchikey": ("inchikey", "computedinchikey"),
    "precursor": ("precursormz", "pepmass", "precursor", "precursormass", "exactmz"),
    "adduct": ("adduct", "precursortype", "iontype", "ionmodeadduct"),
    "ionmode": ("ionmode", "polarity", "ionization", "ionmodus"),
    "charge": ("charge",),
    "instrument_type": ("instrumenttype", "sourceinstrument"),
    "instrument": ("instrument", "instrumentname", "instrumentmodel"),
    "energy": ("collisionenergy", "ce", "energy", "fragmentationenergy"),
    "mslevel": ("mslevel", "spectrumtype"),
    "library": ("library", "librarysource", "sourcelibrary", "datacollector", "authors", "comment", "comments"),
    "name": ("name", "compoundname", "title"),
}
LIBRARY_KEYS = _FIELDS["library"] + ("organism", "spectrumid", "filename")   # every field that may name a library (GNPS: ORGANISM)
MISSING = ("", "n/a", "nan", "none", "null")                      # what some libraries write for a field they lack
_NAME_ADDUCT = re.compile(r"\[?\d*M[+-][A-Za-z0-9+\-()]*\]?\d*[+-]?")
_SYNONYM = {"M+H-H2O": "M-H2O+H", "M+H-2H2O": "M-2H2O+H", "M-H-H2O": "M-H2O-H", "M-H2O-H": "M-H2O-H",
            "M+HCOO": "M+CH2O2-H", "M+FA-H": "M+CH2O2-H", "M+HCOOH-H": "M+CH2O2-H", "M+CHO2": "M+CH2O2-H",
            "M+COOH": "M+CH2O2-H", "M+FA": "M+CH2O2-H", "M-H+HCOOH": "M+CH2O2-H", "M+NH3+H": "M+NH4"}
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.lower())


def _first_number(v) -> float:
    m = _NUM.search(str(v)) if v is not None else None
    return float(m.group()) if m else float("nan")


def norm_adduct(adduct, pol: int) -> tuple[str, int] | None:
    """(the adduct as the training file writes it, its charge) or None when it is not readable; '' when it is not said."""
    s = str(adduct or "").strip().replace(" ", "")
    if not s or s.lower() in ("nan", "none", "null", "na"):
        return "", 1
    m = re.fullmatch(r"\[(.+)\](\d*)([+-]?)", s)
    if m:
        inner, n, sign = m.group(1), m.group(2), m.group(3)
    elif s.startswith("M"):
        inner, n, sign = s, "", ""
        mm = re.fullmatch(r"(M.*?[A-Za-z0-9)])(\d*)([+-])", s)
        if mm and re.search(r"[+-]", mm.group(1)[1:]):           # "M+H+": the last sign is the charge; "M+H": no charge said
            inner, n, sign = mm.group(1), mm.group(2), mm.group(3)
        elif s in ("M+", "M-"):
            inner, sign = "M", s[1]
    else:
        return None
    charge = int(n) if n else 1
    if not sign:
        sign = "+" if pol >= 0 else "-"
    inner = _SYNONYM.get(inner, inner)
    return f"[{inner}]{sign}", charge


def _polarity(ionmode, adduct: str, charge) -> int:
    t = str(ionmode or "").strip().lower()
    if t.startswith("p") or t == "+" or t == "1":
        return 1
    if t.startswith("n") or t == "-" or t == "-1":
        return -1
    c = str(charge or "").strip()
    if c.endswith("-"):
        return -1
    if c.endswith("+"):
        return 1
    a = str(adduct or "").strip()
    return 1 if a.endswith("+") else -1 if a.endswith("-") else 0


# ---- reading ----------------------------------------------------------------------------------------
def _texts(path: Path):
    """(member name, text stream) of a file: plain, gzipped, or every .mgf / .msp inside a zip."""
    name = path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                low = info.filename.lower()
                if info.is_dir() or not low.endswith((".mgf", ".msp")) or "__macosx" in low:
                    continue
                with z.open(info) as raw:
                    yield info.filename, io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    elif name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield path.name[:-3], f
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            yield path.name, f


def _peak_pairs(line: str):
    for part in line.replace(";", "\n").split("\n"):
        nums = part.replace(",", " ").replace("\t", " ").split()
        if len(nums) >= 2:
            try:
                yield float(nums[0]), float(nums[1])
            except ValueError:
                continue


def read_mgf(stream):
    """Records of an MGF: (fields with normalised keys, m/z list, intensity list)."""
    fields, mz, it, inside = {}, [], [], False
    for line in stream:
        line = line.strip()
        if not line or line[0] in "#;":
            continue
        up = line.upper()
        if up == "BEGIN IONS":
            fields, mz, it, inside = {}, [], [], True
        elif up == "END IONS":
            if inside:
                yield fields, mz, it
            inside = False
        elif inside:
            if line[0].isalpha() and "=" in line:
                k, v = line.split("=", 1)
                fields.setdefault(_key(k), v.strip())
            else:
                for a, b in _peak_pairs(line):
                    mz.append(a); it.append(b)


def read_msp(stream):
    """Records of an MSP (NIST or RIKEN keys): (fields with normalised keys, m/z list, intensity list)."""
    fields, mz, it, peaks = {}, [], [], False
    for line in stream:
        s = line.strip()
        if not s:
            if fields and mz:
                yield fields, mz, it
            fields, mz, it, peaks = {}, [], [], False
            continue
        if not peaks and ":" in s and s[0].isalpha():
            k, v = s.split(":", 1)
            k = _key(k)
            if k == "numpeaks":
                peaks = True
            else:
                fields.setdefault(k, v.strip())
        elif peaks or s[0].isdigit():
            for a, b in _peak_pairs(s.split('"')[0] if '"' in s else s):
                mz.append(a); it.append(b)
    if fields and mz:
        yield fields, mz, it


def _pick(fields: dict, name: str):
    for k in _FIELDS[name]:
        v = fields.get(k)
        if v is not None and str(v).strip().lower() not in MISSING:
            return v
    return None


def not_public(fields: dict) -> bool:
    """A record of a library under a licence of its own (NIST, Wiley, mzCloud), whichever field names the library: GNPS
    writes it in ORGANISM (GNPS-NIST14-MATCHES), next to a DATACOLLECTOR that says nothing of it."""
    return any(NOT_PUBLIC.search(str(fields.get(k) or "")) for k in LIBRARY_KEYS)


def name_adduct(fields: dict) -> str | None:
    """The adduct a record names at the end of its name when no field says it (GNPS: NAME=Caffeine M+H), or None."""
    name = str(_pick(fields, "name") or "").strip()
    last = name.split()[-1] if name.split() else ""
    return last if last and _NAME_ADDUCT.fullmatch(last) else None


def read_file(task) -> dict:
    """Every usable record of one file, as arrays (a worker's task: (path, library name))."""
    from casmi26.zero.encdata import instrument_family

    path, lib = Path(task[0]), task[1]
    out = {"smiles": [], "inchi": [], "inchikey": [], "adduct": [], "pol": [], "precursor": [], "energy": [], "inst": [], "lens": [],
           "mz": [], "it": [], "lib": lib, "file": path.name}
    seen = {"records": 0, "not_ms2": 0, "charge": 0, "no_precursor": 0, "no_structure": 0, "not_public": 0, "no_peaks": 0, "adduct": 0}
    for member, stream in _texts(path):
        reader = read_msp if member.lower().endswith(".msp") else read_mgf
        for fields, mz, it in reader(stream):
            seen["records"] += 1
            level = _pick(fields, "mslevel")
            if level is not None:
                digits = re.findall(r"\d+", str(level))
                if digits and int(digits[0]) != 2:
                    seen["not_ms2"] += 1
                    continue
            if not_public(fields):
                seen["not_public"] += 1
                continue
            charge = _pick(fields, "charge")
            ch = _first_number(charge)
            if np.isfinite(ch) and abs(ch) > 1:
                seen["charge"] += 1
                continue
            prec = _first_number(_pick(fields, "precursor"))
            if not np.isfinite(prec) or prec <= 0:
                seen["no_precursor"] += 1
                continue
            smiles, inchi = _pick(fields, "smiles"), _pick(fields, "inchi")
            if not smiles and not (inchi and str(inchi).startswith("InChI=")):
                seen["no_structure"] += 1
                continue
            if not mz:
                seen["no_peaks"] += 1
                continue
            a_raw = _pick(fields, "adduct") or name_adduct(fields)
            pol = _polarity(_pick(fields, "ionmode"), a_raw, charge)
            got = norm_adduct(a_raw, pol)
            if got is None or got[1] != 1:
                seen["adduct"] += 1
                continue
            adduct = got[0]
            if pol == 0 and adduct:
                pol = 1 if adduct.endswith("+") else -1
            inst = " ".join(str(v) for v in (_pick(fields, "instrument_type"), _pick(fields, "instrument")) if v)
            out["smiles"].append(str(smiles).strip() if smiles else "")
            out["inchi"].append(str(inchi).strip() if inchi else "")
            out["inchikey"].append(str(_pick(fields, "inchikey") or "").strip())
            out["adduct"].append(adduct); out["pol"].append(pol); out["precursor"].append(prec)
            out["energy"].append(abs(_first_number(_pick(fields, "energy"))))
            out["inst"].append(0 if lib == "ext-enveda180" else instrument_family(inst) if inst else (1 if lib == "ext-msnlib" else 3))
            out["lens"].append(len(mz)); out["mz"].append(np.asarray(mz, np.float32)); out["it"].append(np.asarray(it, np.float32))
    for k in ("adduct", "smiles", "inchi", "inchikey"):
        out[k] = np.asarray(out[k], dtype=object)
    for k, t in (("pol", np.int8), ("precursor", np.float64), ("energy", np.float32), ("inst", np.int8), ("lens", np.int64)):
        out[k] = np.asarray(out[k], t)
    out["mz"] = np.concatenate(out["mz"]) if out["mz"] else np.zeros(0, np.float32)
    out["it"] = np.concatenate(out["it"]) if out["it"] else np.zeros(0, np.float32)
    out["seen"] = seen
    return out


def library_of(name: str) -> str:
    """The library a downloaded file belongs to, from the name the fetch gave it."""
    n = name.lower()
    if "massbank" in n:
        return "ext-massbank"
    if "enveda" in n:
        return "ext-enveda180"
    if "multims2" in n or n.endswith(".zip"):
        return "ext-multims2"
    if "msnlib" in n or n.startswith("z21105617") or n.startswith("z16984129"):
        return "ext-msnlib"
    if "gnps" in n:
        return "ext-gnps"
    return "ext-" + re.sub(r"[^a-z0-9]+", "", n.split("__")[0])[:20]


# ---- structures -------------------------------------------------------------------------------------
def describe(task) -> tuple:
    """(raw key14, metric key, wide key, parent SMILES, parent key14, parent mass) of a SMILES or an InChI."""
    from rdkit import Chem, RDLogger

    from casmi26.zero import keys

    RDLogger.DisableLog("rdApp.*")
    smiles, inchi = task
    bad = (None, None, None, None, None, float("nan"))
    try:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None and inchi:
            mol = Chem.MolFromInchi(inchi)
        if mol is None:
            return bad
        smi = Chem.MolToSmiles(mol)
        raw = Chem.MolToInchiKey(mol)[:14] or None
        mk, wk, psmi, _canon, _formula, mass, _np = keys.describe(smi, with_np=False)
        pk = None
        if psmi:
            pm = Chem.MolFromSmiles(psmi)
            pk = (Chem.MolToInchiKey(pm)[:14] or None) if pm is not None else None
        return raw, mk, wk, psmi, pk, float(mass)
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return bad


def _describe_many(pairs: list, procs: int) -> list:
    if procs > 1 and len(pairs) > 1000:
        from multiprocessing import get_context

        with get_context("spawn").Pool(procs) as pool:
            return pool.map(describe, pairs, chunksize=500)
    return [describe(p) for p in pairs]


# ---- the bank ---------------------------------------------------------------------------------------
def build(raw, folds, out, procs: int = 1, max_per_mol: int = MAX_PER_MOL) -> dict:
    from casmi26.chem import ADDUCT_DELTA
    from casmi26.spectra import Spectra, _offsets, _ranges, clean
    from casmi26.zero.encdata import ADDUCTS, CLEAN, INSTRUMENTS

    start = time.time()
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ext_meta.json").unlink(missing_ok=True)
    files = sorted(p for p in raw.iterdir() if p.is_file() and not p.name.endswith(".part")
                   and re.search(r"\.(mgf|msp|zip)(\.gz)?$", p.name.lower()))
    if not files:
        raise FileNotFoundError(f"no .mgf, .msp or .zip file in {raw}")
    tasks = [(str(p), library_of(p.name)) for p in files]
    _log(f"{len(files)} files in {raw}: " + ", ".join(f"{p.name} ({p.stat().st_size / 1e6:,.0f} MB)" for p in files), start)
    parts, seen, per_file = [], {}, {}
    big_first = sorted(tasks, key=lambda t: -Path(t[0]).stat().st_size)
    with ProcessPoolExecutor(max(1, min(procs, len(tasks)))) as ex:
        for got in ex.map(read_file, big_first):
            parts.append(got)
            per_file[got["file"]] = {"library": got["lib"], "kept": int(len(got["lens"])), **got["seen"]}
            for k, v in got["seen"].items():
                seen[k] = seen.get(k, 0) + v
            _log(f"read {got['file']} ({got['lib']}): {got['seen']['records']:,} records, {len(got['lens']):,} usable", start)
    parts = [p for p in parts if len(p["lens"])]
    if not parts:
        raise RuntimeError(f"no usable spectrum in {raw}: {seen}")
    libs = sorted({p["lib"] for p in parts})
    col = {k: np.concatenate([p[k] for p in parts]) for k in ("smiles", "inchi", "inchikey", "adduct", "pol", "precursor", "energy", "inst", "lens", "mz", "it")}
    col["lib"] = np.concatenate([np.full(len(p["lens"]), libs.index(p["lib"]), np.int16) for p in parts])
    n = len(col["lens"])
    _log(f"{n:,} usable spectra of {seen.get('records', 0):,} records; left out: " + ", ".join(f"{k} {v:,}" for k, v in seen.items() if k != "records"), start)

    # ---- the structures, once each
    pairs = pd.Series(list(zip(col["smiles"], col["inchi"])))
    codes, uniq = pd.factorize(pairs)
    desc = _describe_many(list(uniq), procs)
    d = pd.DataFrame(desc, columns=["raw14", "mk", "wk", "psmi", "pk14", "mass"])
    _log(f"{len(uniq):,} structures written down, {int(d['wk'].notna().sum()):,} read by RDKit", start)

    # ---- the training file's, under any of its keys
    st = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["inchikey14", "metric_key", "wide_key", "mol"])
    train = set(st["inchikey14"].dropna()) | set(st["metric_key"].dropna()) | set(st["wide_key"].dropna()) | set(st["mol"].dropna().astype(str))
    in_train = d[["raw14", "mk", "wk", "pk14"]].apply(lambda c: c.isin(train)).any(axis=1).to_numpy()
    good = d["wk"].notna().to_numpy() & np.isfinite(d["mass"].to_numpy(np.float64)) & ~in_train
    s_ok = good[codes]
    s_train = in_train[codes]
    _log(f"spectra of a structure the training file holds: {int(s_train.sum()):,} (left out); of an unreadable structure: "
         f"{int((~d['wk'].notna().to_numpy())[codes].sum()):,}", start)

    # ---- the precursor against the structure, when the adduct is one of the test's
    mass = d["mass"].to_numpy(np.float64)[codes]
    delta = np.array([ADDUCT_DELTA.get(a, np.nan) for a in col["adduct"]], np.float64)
    want = mass + delta
    known = np.isfinite(delta)
    off_mass = known & (np.abs(col["precursor"] - want) > DA + PPM * 1e-6 * np.abs(want))
    s_ok &= ~off_mass
    _log(f"spectra whose precursor is not the structure's with its adduct: {int((off_mass & good[codes]).sum()):,} (left out)", start)

    # ---- peaks, cleaned as the training file's
    offs = _offsets(col["lens"])
    keep_rows = np.flatnonzero(s_ok)
    sp = Spectra(_offsets(col["lens"][keep_rows]), col["mz"][_ranges(offs[:-1][keep_rows], col["lens"][keep_rows])],
                 col["it"][_ranges(offs[:-1][keep_rows], col["lens"][keep_rows])])
    sp = clean(sp, col["precursor"][keep_rows], **CLEAN)
    lens = sp.lengths()
    base = np.zeros(len(lens), np.float32)
    filled = lens > 0
    base[filled] = np.maximum.reduceat(sp.intensity, sp.offsets[:-1][filled])
    rel = (sp.intensity / np.repeat(np.where(base > 0, base, 1), lens)).astype(np.float16)
    mol_of = pd.Series(d["wk"].to_numpy(dtype=object)[codes[keep_rows]])
    # exact copies of a spectrum of the same molecule (one library copies another)
    digest = np.array([hashlib.md5(np.round(sp.mz[sp.offsets[i]:sp.offsets[i + 1]], 3).tobytes()).hexdigest() if lens[i] else ""
                       for i in range(len(lens))], dtype=object)
    copy = pd.DataFrame({"m": mol_of, "h": digest}).duplicated().to_numpy() & filled
    sel = filled & ~copy
    # at most max_per_mol per molecule: the test's adducts first, then Enveda's platform, spread over libraries and energies
    adduct = col["adduct"][keep_rows]
    test_adduct = np.isin(adduct, list(ADDUCT_DELTA))
    inst = col["inst"][keep_rows]
    frame = pd.DataFrame({"i": np.arange(len(lens)), "m": mol_of, "a": ~test_adduct, "t": inst != 0, "l": col["lib"][keep_rows],
                          "e": col["energy"][keep_rows]})[sel]
    frame = frame.sort_values(["m", "a", "t", "l", "e", "i"])
    frame["k"] = frame.groupby("m").cumcount()
    capped = int((frame["k"] >= max_per_mol).sum())
    frame = frame[frame["k"] < max_per_mol]
    pick = np.sort(frame["i"].to_numpy())
    _log(f"spectra left with no peak: {int((~filled).sum()):,}; exact copies: {int(copy.sum()):,}; over {max_per_mol} for a "
         f"molecule: {capped:,}; kept {len(pick):,}", start)

    # ---- molecules: by wide key, the structure with the most spectra stands for it
    mols = sorted(set(mol_of.iloc[pick]))
    mol_index = {m: i for i, m in enumerate(mols)}
    row_mol = mol_of.iloc[pick].map(mol_index).to_numpy(np.int64)
    struct = codes[keep_rows][pick]
    rep = (pd.DataFrame({"mol": row_mol, "s": struct}).groupby(["mol", "s"]).size().rename("n").reset_index()
           .sort_values(["mol", "n", "s"], ascending=[True, False, True]).drop_duplicates("mol"))
    rs = rep["s"].to_numpy()
    mtab = pd.DataFrame({"mol": rep["mol"].to_numpy(np.int64), "smiles": d["psmi"].to_numpy(dtype=object)[rs],
                         "key14": d["pk14"].to_numpy(dtype=object)[rs], "mass": d["mass"].to_numpy(np.float64)[rs],
                         "wide_key": np.asarray(mols, dtype=object)[rep["mol"].to_numpy()]})
    mtab["key14"] = mtab["key14"].fillna(mtab["wide_key"])
    mtab["n_rows"] = np.bincount(row_mol, minlength=len(mols))[mtab["mol"].to_numpy()]
    used = np.unique(struct)
    ks = []
    for c in ("raw14", "mk", "wk", "pk14"):
        ks.append(pd.DataFrame({"key": d[c].to_numpy(dtype=object)[used], "mol": d["wk"].to_numpy(dtype=object)[used]}))
    keys_t = pd.concat(ks).dropna()
    keys_t["mol"] = keys_t["mol"].map(mol_index)
    keys_t = keys_t.dropna().drop_duplicates("key").astype({"mol": np.int64}).reset_index(drop=True)

    # ---- write
    full = pick
    gather = _ranges(sp.offsets[:-1][full], lens[full])
    np.save(out / "ext_spec_off.npy", _offsets(lens[full]))
    np.save(out / "ext_spec_mz.npy", sp.mz[gather].astype(np.float32))
    np.save(out / "ext_spec_it.npy", rel[gather])
    a_code = np.array([ADDUCTS.index(a) if a in ADDUCT_DELTA else -1 for a in adduct[full]], np.int64)
    pol = col["pol"][keep_rows][full]
    a_code = np.where(a_code >= 0, a_code, np.where(pol >= 0, len(ADDUCTS) - 2, len(ADDUCTS) - 1))
    energy = col["energy"][keep_rows][full].astype(np.float32)
    rows = pd.DataFrame({"mol": row_mol.astype(np.int32), "lib": col["lib"][keep_rows][full].astype(np.int16),
                         "adduct": a_code.astype(np.int8), "pol": pol.astype(np.int8), "precursor": col["precursor"][keep_rows][full],
                         "energy": energy, "inst": inst[full].astype(np.int8), "n_peaks": lens[full].astype(np.int16)})
    rows.to_parquet(out / "ext_rows.parquet", index=False)
    mtab.to_parquet(out / "ext_mols.parquet", index=False)
    keys_t.to_parquet(out / "ext_keys.parquet", index=False)
    mtab.sort_values("mass")[["smiles", "key14", "mass"]].to_parquet(out / "ext_known.parquet", index=False)
    by_lib = {libs[k]: int(v) for k, v in rows["lib"].value_counts().sort_index().items()}
    mols_by_lib = {libs[k]: int(v) for k, v in rows.groupby("lib")["mol"].nunique().items()}
    info = {"schema": SCHEMA, "spectra": int(len(rows)), "molecules": int(len(mtab)), "keys": int(len(keys_t)), "libs": libs,
            "spectra_by_library": by_lib, "molecules_by_library": mols_by_lib, "peaks": int(lens[full].sum()),
            "spectra_by_instrument": {INSTRUMENTS[int(k)]: int(v) for k, v in rows["inst"].value_counts().items()},
            "spectra_by_adduct": {ADDUCTS[int(k)]: int(v) for k, v in rows["adduct"].value_counts().items()},
            "positive": int((rows["pol"] > 0).sum()), "left_out": seen, "structures_in_training": int(in_train.sum()),
            "spectra_in_training": int(s_train.sum()), "files": per_file, "clean": CLEAN, "max_per_mol": max_per_mol,
            "folds": str(folds), "seconds": round(time.time() - start, 1)}
    (out / "ext_meta.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def lines(info: dict) -> list[str]:
    return [f"ZEXT bank: {info['spectra']:,} spectra of {info['molecules']:,} molecules the training file does not hold "
            f"({info['positive']:,} positive), {info['peaks']:,} peaks",
            "ZEXT by library (spectra / molecules): " + ", ".join(f"{k} {v:,} / {info['molecules_by_library'].get(k, 0):,}"
                                                                  for k, v in info["spectra_by_library"].items()),
            "ZEXT by instrument: " + ", ".join(f"{k} {v:,}" for k, v in info["spectra_by_instrument"].items()),
            f"ZEXT left out as the training file's: {info['spectra_in_training']:,} spectra of {info['structures_in_training']:,} "
            "structures; other reasons: " + ", ".join(f"{k} {v:,}" for k, v in info["left_out"].items() if k != "records")]


# ---- the kernel's side ------------------------------------------------------------------------------
def found(folder) -> bool:
    return folder is not None and (Path(folder) / "ext_meta.json").exists()


class ExtData:
    """The bank as casmi26.zero.libev.Library reads a cache: spectra, rows, molecules (index = mol)."""

    def __init__(self, folder):
        from casmi26.spectra import _offsets

        folder = Path(folder)
        self.cache = folder
        self.meta = json.loads((folder / "ext_meta.json").read_text())
        if self.meta.get("schema") != SCHEMA:
            raise ValueError(f"{folder} is not a bank of {SCHEMA} ({self.meta.get('schema')})")
        self.off = np.load(folder / "ext_spec_off.npy")
        self.mz = np.load(folder / "ext_spec_mz.npy", mmap_mode="r")
        self.it = np.load(folder / "ext_spec_it.npy", mmap_mode="r")
        r = pd.read_parquet(folder / "ext_rows.parquet")
        self.row_mol = r["mol"].to_numpy(np.int64)
        self.row_lib = r["lib"].to_numpy(np.int64)
        self.row_adduct = r["adduct"].to_numpy(np.int64)
        self.row_pol = r["pol"].to_numpy(np.int8)
        self.row_energy = np.nan_to_num(r["energy"].to_numpy(np.float32), nan=-1.0)
        self.row_inst = r["inst"].to_numpy(np.int64)
        self.mols = pd.read_parquet(folder / "ext_mols.parquet").sort_values("mol").reset_index(drop=True)
        order = np.lexsort((self.row_lib, self.row_mol))
        self.mol_rows = order
        self.mol_off = _offsets(np.bincount(self.row_mol, minlength=len(self.mols)))
        k = pd.read_parquet(folder / "ext_keys.parquet")
        self.of_key = dict(zip(k["key"], k["mol"].astype(int)))

    def rows_of(self, mol: int) -> np.ndarray:
        return self.mol_rows[self.mol_off[mol] : self.mol_off[mol + 1]]


def library(folder, cap: int | None = None, tol: float | None = None):
    """casmi26.zero.libev.Library on the bank: the same similarity, cap and rule for copies."""
    from casmi26.zero import libev

    class _Lib(libev.Library):
        def __init__(self, data):
            self.data, self.cap, self.tol = data, cap or libev.CAP, tol or libev.TOL
            self.row_pol = data.row_pol
            self.enveda = np.zeros(max(len(data.meta["libs"]), 1), bool)

    return _Lib(ExtData(folder))


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", required=True); b.add_argument("--folds", required=True); b.add_argument("--out", required=True)
    b.add_argument("--procs", type=int, default=1); b.add_argument("--max-per-mol", type=int, default=MAX_PER_MOL)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        info = build(a.raw, a.folds, a.out, a.procs, a.max_per_mol)
        print("\n".join(lines(info)), flush=True)


if __name__ == "__main__":
    cli()
