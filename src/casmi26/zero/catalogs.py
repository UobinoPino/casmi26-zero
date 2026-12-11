"""Structure catalogs (ChEBI, LIPID MAPS, PubChemLite, ...) as more known structures for the kernel.

The kernel already joins the structures of the public spectral libraries to the known ones (casmi26.zero.extlib:
ext_known.parquet, read by casmi26.zero.lanes.known_table as `extra`, like COCONUT's). This adds the catalogs' structures
to that table, in a bank of its own: every file of the bank is copied, ext_known.parquet holds the libraries' structures
and then the catalogs' ones that neither the training file nor the libraries hold, and ext_meta.json says what each
catalog brought. The bench and Phase 1 never read it, as for the libraries.

Formats read: SDF (plain, gzipped or in a zip) and CSV/TSV (plain, gzipped or in a zip) with a SMILES column (an InChIKey
and a formula column are used when there, as PubChemLite's). A structure is kept when it is one neutral component that
RDKit reads (or whose formula has no charge) with a mass of 100-1600 Da, as COCONUT's table. The catalog is named after
its file: chebi, lipidmaps (LMSD, lipid), pubchemlite, else the file's stem.

What the log says (ZCAT): by catalog, the structures read and added; for the panel's roles, the share of the molecules a
catalog lists, and the share among the ones of world C's kind (in PubChem, not in COCONUT: panel_sources.csv of
casmi26.zero.sources), the ones a catalog would move from P to K on the test; and how many structures a catalog adds to
the median window of a panel mass (+-10 ppm), the crowding of K it costs.

    python -m casmi26.zero.catalogs --bank EXTLIB_BANK --raw CATALOG_DIR --folds SPLIT --out NEW_BANK [--skip pubchemlite]
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import extlib

MIN_MASS, MAX_MASS = 100.0, 1600.0
PPM = 10.0
ROLES = ("gold", "silver", "bronze")


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def name_of(path) -> str:
    s = Path(path).name.lower()
    for key, name in (("chebi", "chebi"), ("lmsd", "lipidmaps"), ("lipid", "lipidmaps"), ("pubchemlite", "pubchemlite")):
        if key in s:
            return name
    return s.split(".")[0]


def _is_table(n: str) -> bool:
    n = n.lower().removesuffix(".gz")
    return n.endswith((".csv", ".tsv", ".txt"))


def _is_sdf(n: str) -> bool:
    return n.lower().removesuffix(".gz").endswith((".sdf", ".sd"))


def readable(path) -> bool:
    n = Path(path).name
    return _is_sdf(n) or _is_table(n) or n.lower().endswith(".zip")


def _streams(path: Path):
    """(member name, binary stream) of a file, a gzipped one, or every SDF/CSV/TSV inside a zip."""
    if path.name.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for m in zf.namelist():
                if _is_sdf(m) or _is_table(m):
                    with zf.open(m) as fh:
                        yield m, (gzip.GzipFile(fileobj=fh) if m.lower().endswith(".gz") else fh)
        return
    with open(path, "rb") as fh:
        yield path.name, (gzip.GzipFile(fileobj=fh) if path.name.lower().endswith(".gz") else fh)


def _one(smiles: str | None, mol=None) -> tuple | None:
    """(smiles, key14, mass) of one structure, None when it is not one neutral component in the mass range."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi26.chem import formula_mass

    if mol is None:
        if not isinstance(smiles, str) or not smiles or "." in smiles:
            return None
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None
    smi = Chem.MolToSmiles(mol)
    if "." in smi:
        return None
    key = Chem.MolToInchiKey(mol)
    mass = formula_mass(CalcMolFormula(mol))
    if not key or len(key) < 14 or not np.isfinite(mass) or not MIN_MASS <= mass <= MAX_MASS:
        return None
    return smi, key[:14], float(mass)


def _from_sdf(stream) -> list:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for m in Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=True):
        if m is not None:
            r = _one(None, m)
            if r is not None:
                out.append(r)
    return out


def _from_table(stream, member: str) -> list:
    from rdkit import RDLogger

    from casmi26.chem import formula_mass

    RDLogger.DisableLog("rdApp.*")
    sep = "\t" if member.lower().removesuffix(".gz").endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(stream, sep=sep, low_memory=False, dtype=str)
    lower = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    smi = next((lower[c] for c in ("smiles", "canonicalsmiles", "isomericsmiles", "smilesisomeric") if c in lower), None)
    if smi is None:
        smi = next((c for k, c in lower.items() if "smiles" in k), None)
    if smi is None:
        raise ValueError(f"{member}: no SMILES column among {list(df.columns)[:20]}")
    key = next((lower[c] for c in ("inchikey", "standardinchikey") if c in lower), None)
    form = next((lower[c] for c in ("molecularformula", "formula") if c in lower), None)
    out = []
    if key is not None and form is not None:                         # PubChemLite's form: no RDKit but for the SMILES
        f = df[form].astype(str)
        ok = df[smi].notna() & df[key].notna() & ~df[smi].astype(str).str.contains(".", regex=False) & ~f.str.contains(r"[+\-]", regex=True)
        d = df.loc[ok, [smi, key, form]]
        codes, uniq = pd.factorize(d[form])
        mass = np.array([formula_mass(x) for x in uniq] + [np.nan])[codes]
        k14 = d[key].astype(str).str[:14].to_numpy(dtype=object)
        good = np.isfinite(mass) & (mass >= MIN_MASS) & (mass <= MAX_MASS) & (pd.Series(k14).str.len().to_numpy() == 14)
        out = list(zip(d[smi].to_numpy(dtype=object)[good], k14[good], mass[good].astype(float)))
    else:
        for s in df[smi]:
            r = _one(s)
            if r is not None:
                out.append(r)
    return out


def read_catalog(path) -> pd.DataFrame:
    """smiles, key14, mass of every structure kept, one per key14 (the first)."""
    path = Path(path)
    rows = []
    for member, stream in _streams(path):
        rows += _from_sdf(stream) if _is_sdf(member) else _from_table(io.TextIOWrapper(stream, encoding="utf-8", errors="replace"), member)
    t = pd.DataFrame(rows, columns=["smiles", "key14", "mass"])
    return t.drop_duplicates("key14").reset_index(drop=True)


def _panel(folds: Path) -> pd.DataFrame:
    """The panel (mol, role, mass, in_coconut and in_pubchem where panel_sources.csv is) with the InChIKey first blocks of
    each molecule's structures (from its SMILES by RDKit where the file has no key)."""
    s = pd.read_parquet(folds / "molecules.parquet")
    s["mol"] = s["mol"].astype(str)
    p = pd.read_csv(folds / "panel.csv", dtype={"mol": str})[["mol", "role", "mass"]]
    src = folds / "panel_sources.csv"
    if src.exists():
        ps = pd.read_csv(src, dtype={"mol": str})
        p = p.merge(ps[[c for c in ("mol", "in_coconut", "in_pubchem") if c in ps.columns]], on="mol", how="left")
    s = s[s["mol"].isin(set(p["mol"]))].copy()
    k = s["inchikey14"].astype(object) if "inchikey14" in s.columns else pd.Series(None, index=s.index, dtype=object)
    miss = k.isna() | (k.astype(str).str.len() != 14)
    if miss.any() and "smiles" in s.columns:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")

        def key(smi):
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            return Chem.MolToInchiKey(m)[:14] if m is not None else None

        k[miss] = [key(x) for x in s.loc[miss, "smiles"]]
    s["k14"] = k
    keys = s.dropna(subset=["k14"]).groupby("mol")["k14"].agg(set)
    p["keys"] = p["mol"].map(keys).apply(lambda x: x if isinstance(x, set) else set())
    return p


def measure(p: pd.DataFrame, cats: dict, added: dict) -> dict:
    """By catalog (and every one): by role, the share of the panel listed, of world C's kind listed, and the median of
    the structures it adds within +-PPM of a panel mass."""
    out = {}
    names = [*cats, "every"]
    every = set().union(*(set(t["key14"]) for t in cats.values())) if cats else set()
    every_added = np.sort(np.concatenate([a for a in added.values()])) if added else np.zeros(0)
    ckind = (p["in_pubchem"].fillna(False).astype(bool) & ~p["in_coconut"].fillna(False).astype(bool)).to_numpy() \
        if {"in_pubchem", "in_coconut"} <= set(p.columns) else None
    mass = p["mass"].to_numpy(np.float64)
    for name in names:
        ks = every if name == "every" else set(cats[name]["key14"])
        am = every_added if name == "every" else np.sort(added[name])
        listed = np.array([bool(k & ks) for k in p["keys"]], bool)
        lo = np.searchsorted(am, mass * (1 - PPM * 1e-6))
        hi = np.searchsorted(am, mass * (1 + PPM * 1e-6))
        crowd = (hi - lo).astype(np.float64)
        d = {}
        for role in ROLES:
            r = (p["role"] == role).to_numpy()
            if not r.any():
                continue
            v = {"n": int(r.sum()), "with_key": int(sum(bool(x) for x in p.loc[r, "keys"])), "listed": round(float(listed[r].mean()), 4), "window_median": float(np.median(crowd[r]))}
            if ckind is not None:
                c = r & ckind
                v["c_kind"] = int(c.sum())
                v["c_listed"] = round(float(listed[c].mean()), 4) if c.any() else None
            d[role] = v
        out[name] = d
    return out


def add(bank, raw, folds, out, skip=()) -> dict:
    start = time.time()
    bank, raw, folds, out = Path(bank), Path(raw), Path(folds), Path(out)
    if not extlib.found(bank):
        raise SystemExit(f"ZCAT FAILED: {bank} is no bank of casmi26.zero.extlib (no ext_meta.json)")
    files = sorted(f for f in raw.iterdir() if f.is_file() and readable(f) and name_of(f) not in set(skip))
    if not files:
        raise SystemExit(f"ZCAT FAILED: no catalog (SDF, CSV, TSV, plain, gzipped or zipped) in {raw}")
    cats: dict = {}
    for f in files:
        t = read_catalog(f)
        n = name_of(f)
        cats[n] = pd.concat([cats[n], t]).drop_duplicates("key14").reset_index(drop=True) if n in cats else t
        _log(f"{f.name}: {len(t):,} structures kept ({n})", start)
    known = pd.read_parquet(bank / "ext_known.parquet")
    train = set(pd.read_parquet(folds / "molecules.parquet", columns=["inchikey14"])["inchikey14"].dropna())
    taken = set(known["key14"].dropna()) | train
    parts, added, info = [known], {}, {}
    for name, t in cats.items():
        new = t[~t["key14"].isin(taken)]
        taken |= set(new["key14"])
        parts.append(new)
        added[name] = new["mass"].to_numpy(np.float64)
        info[name] = {"read": len(t), "added": len(new)}
        _log(f"{name}: {len(new):,} of {len(t):,} structures added (the others are the training file's, the libraries' or "
             "an earlier catalog's)", start)
    merged = pd.concat(parts, ignore_index=True)[["smiles", "key14", "mass"]].sort_values("mass", kind="stable").reset_index(drop=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in bank.iterdir():
        if f.is_file() and f.name not in ("ext_known.parquet", "ext_meta.json"):
            shutil.copy2(f, tmp / f.name)
    merged.to_parquet(tmp / "ext_known.parquet", index=False)
    res = {"catalogs": info, "known_before": len(known), "known_after": len(merged),
           "panel": measure(_panel(folds), cats, added), "seconds": round(time.time() - start, 1)}
    meta = json.loads((bank / "ext_meta.json").read_text())
    meta["catalogs"] = {k: res[k] for k in ("catalogs", "known_before", "known_after")}
    (tmp / "catalogs.json").write_text(json.dumps(res, indent=1) + "\n")
    (tmp / "ext_meta.json").write_text(json.dumps(meta, indent=1) + "\n")      # last: the bank is whole
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    for line in lines(res):
        print(line, flush=True)
    return res


def lines(res: dict) -> list[str]:
    out = [f"ZCAT known structures of the kernel's extra table: {res['known_before']:,} before, {res['known_after']:,} with the catalogs ("
           + ", ".join(f"{k} +{v['added']:,} of {v['read']:,}" for k, v in res["catalogs"].items()) + ")"]
    for name, d in res["panel"].items():
        parts = []
        for role, v in d.items():
            c = f", world C's kind {v['c_listed']:.1%} of {v['c_kind']}" if v.get("c_listed") is not None else ""
            parts.append(f"{role} {v['listed']:.1%} listed{c}, +{v['window_median']:.0f} in the median window"
                         + (f" ({v['with_key']} of {v['n']} with a key)" if v.get("with_key", v["n"]) < v["n"] else ""))
        out.append(f"ZCAT {name:12s} " + " | ".join(parts))
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("bank", "raw", "folds", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--skip", default="", help="catalogs left out, by name (pubchemlite,chebi)")
    a = ap.parse_args(argv)
    add(a.bank, a.raw, a.folds, a.out, [s for s in a.skip.split(",") if s])


if __name__ == "__main__":
    cli()
