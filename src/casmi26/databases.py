"""Structure databases (COCONUT, PubChem) as candidate sources, and how much of the training
molecules each one covers.

Build each database once into a parquet file, then measure coverage:

    casmi26-db coconut  ~/casmi-db/coconut_csv_lite-09-2026.zip  --out ~/casmi-db/coconut.parquet
    casmi26-db pubchem  ~/casmi-db/CID-InChI-Key.gz              --out ~/casmi-db/pubchem.parquet
    casmi26-db coverage --data data --db coconut=~/casmi-db/coconut.parquet \\
                                    --db pubchem=~/casmi-db/pubchem.parquet
    casmi26-db pubchem-smiles ~/casmi-db/CID-SMILES.gz --keys ~/casmi-db/pubchem.parquet \\
                                    --out ~/casmi-db/pubchem_smiles.parquet

Every database file has one row per structure with `key14` (InChIKey first block) and `mass`
(monoisotopic, from the formula); COCONUT files also carry `smiles` and can be passed to
`casmi26-validate --database`. The PubChem file keeps keys and masses only; `pubchem-smiles` adds
the SMILES (CID-SMILES.gz, joined on CID) and sorts by mass, so a search reads only the parquet row
groups around its query masses instead of loading 100M structures (`open_databases`).

Coverage compares keys with the dataset's own `inchikey14` column (standard InChI), not the
tautomer-canonical metric key, so a few percent of tautomers may be counted as missing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from casmi26 import paths
from casmi26.chem import formula_mass
from casmi26.data import TRAIN, load_meta
from casmi26.structures import Structures

MIN_MASS, MAX_MASS = 100.0, 1600.0  # the test spans 157-1159 Da
ENVEDA_LIBS = ("enveda-np-examples", "enveda-180")


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


@dataclass
class Database:
    """Structures without spectra (e.g. COCONUT), sorted by mass."""

    smiles: np.ndarray
    mass: np.ndarray
    key14: np.ndarray | None = None  # InChIKey first block, used to drop duplicates
    source: np.ndarray | None = None  # database each entry comes from ("coconut", "pubchem", ...)

    def window(self, mass: float, ppm: float) -> np.ndarray:
        if not np.isfinite(mass):
            return np.zeros(0, dtype=np.int64)
        lo, hi = np.searchsorted(self.mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return np.arange(lo, hi)


SORTED_KEY = b"casmi26.sorted_by"  # parquet metadata: rows sorted by mass, read in windows


def is_windowed(path: str | Path) -> bool:
    path = Path(path).expanduser()
    if path.suffix != ".parquet":
        return False
    meta = pq.ParquetFile(path).schema_arrow.metadata or {}
    return meta.get(SORTED_KEY) == b"mass"


def _intervals(masses, ppm: float, shifts=(0.0,)) -> np.ndarray:
    """Merged [lo, hi] mass intervals around every mass (and every mass + shift)."""
    m = np.asarray(masses, np.float64)
    m = m[np.isfinite(m)]
    m = np.concatenate([m + d for d in shifts]) if len(m) else m
    if not len(m):
        return np.zeros((0, 2))
    iv = np.stack([m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)], axis=1)
    iv = iv[np.argsort(iv[:, 0])]
    merged = [iv[0].copy()]
    for lo, hi in iv[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append(np.array([lo, hi]))
    return np.array(merged)


def _inside(mass: np.ndarray, iv: np.ndarray) -> np.ndarray:
    j = np.searchsorted(iv[:, 0], mass, side="right") - 1
    return (j >= 0) & (mass <= iv[np.maximum(j, 0), 1])


def load_windows(path: str | Path, masses, ppm: float, shifts=(0.0,)) -> Database:
    """The entries of a mass-sorted parquet (see `build_pubchem_smiles`) within `ppm` of any of
    `masses` (+ shifts): only the overlapping row groups are read."""
    path = Path(path).expanduser()
    iv = _intervals(masses, ppm, shifts)
    pf = pq.ParquetFile(path)
    col = pf.schema_arrow.get_field_index("mass")
    groups = []
    for g in range(pf.metadata.num_row_groups):
        stats = pf.metadata.row_group(g).column(col).statistics
        lo, hi = (stats.min, stats.max) if stats is not None and stats.has_min_max else (0, 1e9)
        k = np.searchsorted(iv[:, 0], hi, side="right") - 1  # last interval starting <= hi
        if len(iv) and k >= 0 and iv[k, 1] >= lo:
            groups.append(g)
    names = [n for n in ("smiles", "mass", "key14") if n in pf.schema_arrow.names]
    parts = []
    for start in range(0, len(groups), 32):  # a few row groups at a time: memory stays small
        chunk = pf.read_row_groups(groups[start : start + 32], columns=names)
        keep = _inside(chunk.column("mass").to_numpy().astype(np.float64), iv)
        parts.append(chunk.filter(pa.array(keep)))
    if parts:
        table = pa.concat_tables(parts)
        mass = table.column("mass").to_numpy().astype(np.float64)
    else:
        table = pa.table({n: pa.array([], pa.float64() if n == "mass" else pa.string())
                          for n in names})  # fmt: skip
        mass = np.zeros(0)
    order = np.argsort(mass, kind="stable")
    key14 = (
        table.column("key14").to_numpy(zero_copy_only=False)[order] if "key14" in names else None
    )
    return Database(
        table.column("smiles").to_numpy(zero_copy_only=False).astype(object)[order],
        mass[order],
        key14.astype(object) if key14 is not None else None,
    )


def source_name(path: str | Path) -> str:
    """ "pubchem" for pubchem_smiles.parquet, "coconut" for coconut.parquet, ..."""
    return Path(path).stem.split("_")[0].split("-")[0].lower()


def merge_databases(dbs: list[tuple[str, Database]]) -> Database:
    """One database, sorted by mass; an entry in several keeps the first database's copy (list
    COCONUT before PubChem)."""
    frames = []
    for rank, (name, db) in enumerate(dbs):
        key = db.key14 if db.key14 is not None else np.full(len(db.mass), None, dtype=object)
        frames.append(pd.DataFrame({"smiles": db.smiles, "mass": db.mass, "key14": key,
                                    "source": name, "rank": rank}))  # fmt: skip
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["smiles", "mass", "key14", "source", "rank"])
    )
    df = df.sort_values(["rank"], kind="stable")
    dup = df["key14"].notna() & df["key14"].duplicated()
    df = df[~dup].sort_values("mass", kind="stable")
    return Database(
        df["smiles"].to_numpy(dtype=object),
        df["mass"].to_numpy(dtype=np.float64),
        df["key14"].to_numpy(dtype=object),
        df["source"].to_numpy(dtype=object),
    )


def open_databases(
    paths_: list[str | Path], masses=None, ppm: float = 15.0, shifts=(0.0,), log=print
) -> Database | None:
    """Every database as one: small files are read whole, mass-sorted parquet files (PubChem)
    only around `masses`."""
    dbs = []
    for path in paths_:
        path = Path(path).expanduser()
        if is_windowed(path):
            if masses is None:
                raise ValueError(f"{path} is read in windows: pass the query masses")
            db = load_windows(path, masses, ppm, shifts)
        else:
            db = load_database(path)
        log(f"database {source_name(path)}: {len(db.mass):,} structures from {path}")
        dbs.append((source_name(path), db))
    if not dbs:
        return None
    return merge_databases(dbs) if len(dbs) > 1 else replace_source(*dbs[0])


def replace_source(name: str, db: Database) -> Database:
    return Database(db.smiles, db.mass, db.key14, np.full(len(db.mass), name, dtype=object))


def load_database(path: str | Path) -> Database:
    """A CSV or parquet file with a `smiles` column and `mass` or `formula` (else RDKit computes it)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    path = Path(path).expanduser()
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "mass" not in df:
        formula_col = next((c for c in ("formula", "molecular_formula") if c in df), None)
        if formula_col is None:
            mols = (Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df["smiles"])
            df["formula"] = [CalcMolFormula(m) if m is not None else None for m in mols]
            formula_col = "formula"
        df["mass"] = [formula_mass(f) for f in df[formula_col]]
    df = df.dropna(subset=["smiles", "mass"]).sort_values("mass", kind="stable")
    if "key14" not in df:
        key_col = next(
            (c for c in df.columns if "inchikey" in c.lower() or "inchi_key" in c.lower()), None
        )
        if key_col is not None:
            df["key14"] = df[key_col].astype(str).str[:14]
        elif len(df) <= 200_000:
            mols = (Chem.MolFromSmiles(s) for s in df["smiles"])
            df["key14"] = [Chem.MolToInchiKey(m)[:14] if m is not None else None for m in mols]
    key14 = df["key14"].to_numpy(dtype=object) if "key14" in df else None
    return Database(
        df["smiles"].to_numpy(dtype=object), df["mass"].to_numpy(dtype=np.float64), key14
    )


# ---- COCONUT -----------------------------------------------------------------------------------
def _pick(columns: list[str], *wanted: str) -> str | None:
    """First column whose lower-case name contains one of `wanted` (in order of preference)."""
    lower = {c.lower(): c for c in columns}
    for w in wanted:
        for name, original in lower.items():
            if w in name:
                return original
    return None


def _read_csv_any(path: Path, usecols=None, nrows=None) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith((".csv", ".tsv")))
            with zf.open(member) as fh:
                sep = "\t" if member.lower().endswith(".tsv") else ","
                return pd.read_csv(fh, sep=sep, usecols=usecols, nrows=nrows, low_memory=False)
    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    return pd.read_csv(path, sep=sep, usecols=usecols, nrows=nrows, low_memory=False)


def build_coconut(src: str | Path, out: str | Path) -> pd.DataFrame:
    """COCONUT CSV export (zip or csv) -> parquet with smiles, key14, formula, mass, id."""
    start, src = time.time(), Path(src).expanduser()
    columns = list(_read_csv_any(src, nrows=0).columns)
    smiles_col = _pick(columns, "canonical_smiles", "smiles")
    key_col = _pick(columns, "standard_inchi_key", "inchi_key", "inchikey")
    formula_col = _pick(columns, "molecular_formula", "formula")
    id_col = _pick(columns, "identifier", "coconut_id", "id")
    if smiles_col is None:
        raise SystemExit(f"no SMILES column in {src}: {columns}")
    _log(f"columns: smiles={smiles_col} key={key_col} formula={formula_col} id={id_col}", start)
    used = [c for c in (smiles_col, key_col, formula_col, id_col) if c]
    df = _read_csv_any(src, usecols=used)
    df = df.rename(
        columns={smiles_col: "smiles", key_col: "key", formula_col: "formula", id_col: "id"}
    )
    df = df.dropna(subset=["smiles"])
    df = df[~df["smiles"].astype(str).str.contains(".", regex=False)]  # single components only
    _log(f"read {len(df):,} structures", start)

    if "key" not in df or "formula" not in df:  # derive what the export lacks with RDKit
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        RDLogger.DisableLog("rdApp.*")
        mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
        if "key" not in df:
            df["key"] = [Chem.MolToInchiKey(m) if m is not None else None for m in mols]
        if "formula" not in df:
            df["formula"] = [CalcMolFormula(m) if m is not None else None for m in mols]
        _log("computed missing keys / formulas with RDKit", start)

    codes, uniques = pd.factorize(df["formula"])
    df["mass"] = np.array([formula_mass(f) for f in uniques] + [np.nan])[codes]
    df["key14"] = df["key"].astype(str).str[:14]
    df = df[df["mass"].between(MIN_MASS, MAX_MASS) & (df["key14"].str.len() == 14)]
    df = df.drop_duplicates("key14").sort_values("mass", kind="stable")
    keep = ["smiles", "key14", "formula", "mass"] + (["id"] if "id" in df else [])
    table = df[keep].reset_index(drop=True)
    table["source"] = "coconut"
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    _log(f"wrote {out}: {len(table):,} structures ({MIN_MASS:.0f}-{MAX_MASS:.0f} Da)", start)
    return table


# ---- PubChem -----------------------------------------------------------------------------------
def build_pubchem(src: str | Path, out: str | Path, block_mb: int = 64) -> int:
    """PubChem CID-InChI-Key(.gz) -> parquet with cid, key14, mass (float32), streamed.

    The formula comes from the InChI's first layer. Mixtures ('.' in the formula), isotope-labelled
    entries (/i layer) and masses outside 100-1600 Da are dropped.
    """
    start, src = time.time(), Path(src).expanduser()
    compression = "gzip" if src.suffix == ".gz" else None
    reader = pv.open_csv(
        pa.input_stream(str(src), compression=compression),
        read_options=pv.ReadOptions(
            column_names=["cid", "inchi", "key"], block_size=block_mb << 20
        ),
        parse_options=pv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pv.ConvertOptions(
            column_types={"cid": pa.int64(), "inchi": pa.string(), "key": pa.string()}
        ),
    )
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("cid", pa.int64()), ("key14", pa.string()), ("mass", pa.float32())])
    masses: dict[str, float] = {}
    seen = kept = 0
    with pq.ParquetWriter(out, schema, compression="zstd") as writer:
        for batch in reader:
            seen += batch.num_rows
            inchi = batch.column("inchi")
            formula = pc.struct_field(pc.extract_regex(inchi, r"^InChI=1S?/(?P<f>[^/]+)"), [0])
            ok = pc.and_(
                pc.invert(pc.match_substring(formula, ".")),
                pc.invert(pc.match_substring(inchi, "/i")),
            )
            ok = pc.fill_null(ok, False)
            formula = pc.filter(formula, ok).dictionary_encode()
            uniques = formula.dictionary.to_pylist()
            for f in uniques:
                if f not in masses:
                    masses[f] = formula_mass(f)
            lookup = np.array([masses[f] for f in uniques] + [np.nan])
            mass = lookup[formula.indices.to_numpy(zero_copy_only=False)]
            in_range = (mass >= MIN_MASS) & (mass <= MAX_MASS)
            rows = pc.filter(batch, ok).filter(pa.array(in_range))
            key14 = pc.utf8_slice_codeunits(rows.column("key"), 0, 14)
            writer.write_table(
                pa.table(
                    {
                        "cid": rows.column("cid"),
                        "key14": key14,
                        "mass": mass[in_range].astype("f4"),
                    },
                    schema=schema,
                )
            )
            kept += rows.num_rows
            if seen // 10_000_000 != (seen - batch.num_rows) // 10_000_000:
                _log(f"{seen / 1e6:.0f}M read, {kept / 1e6:.1f}M kept", start)
    _log(f"wrote {out}: {kept:,} of {seen:,} structures", start)
    return kept


def build_pubchem_smiles(
    src: str | Path,
    keys: str | Path,
    out: str | Path,
    bin_da: float = 5.0,
    block_mb: int = 64,
    row_group: int = 65_536,
    log=None,
) -> int:
    """PubChem CID-SMILES(.gz) + the `pubchem` parquet (cid, key14, mass) -> one parquet with
    smiles, key14, mass, cid sorted by mass (row groups of `row_group` rows).

    Both inputs are in CID order, so they are merge-joined in one streaming pass; rows go to
    temporary mass buckets of `bin_da` Da, which are then sorted one at a time (memory stays at a
    few GB). The key and mass filters of `build_pubchem` (no mixtures or isotope labels, 100-1600
    Da) carry over through the join.
    """
    start = time.time()
    log = log or (lambda m: _log(m, start))
    src, keys, out = (Path(x).expanduser() for x in (src, keys, out))
    compression = "gzip" if src.suffix == ".gz" else None
    reader = pv.open_csv(
        pa.input_stream(str(src), compression=compression),
        read_options=pv.ReadOptions(column_names=["cid", "smiles"], block_size=block_mb << 20),
        parse_options=pv.ParseOptions(
            delimiter="\t", quote_char=False, invalid_row_handler=lambda row: "skip"
        ),
        convert_options=pv.ConvertOptions(column_types={"cid": pa.int64(), "smiles": pa.string()}),
    )
    key_batches = pq.ParquetFile(keys).iter_batches(
        batch_size=2_000_000, columns=["cid", "key14", "mass"]
    )
    tmp = out.parent / (out.stem + "_buckets")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    schema = pa.schema([("smiles", pa.string()), ("key14", pa.string()), ("mass", pa.float64()),
                        ("cid", pa.int64())])  # fmt: skip
    writers: dict[int, pq.ParquetWriter] = {}
    a_cid, a_key, a_mass = np.zeros(0, np.int64), pa.array([], pa.string()), np.zeros(0)
    exhausted, seen, kept, last = False, 0, 0, -1
    try:
        for batch in reader:
            b_cid = batch.column("cid").to_numpy(zero_copy_only=False)
            if not len(b_cid):
                continue
            if b_cid[0] <= last or (np.diff(b_cid) <= 0).any():
                raise ValueError("CID-SMILES is not in increasing CID order")
            last = int(b_cid[-1])
            seen += len(b_cid)
            while not exhausted and (not len(a_cid) or a_cid[-1] < b_cid[-1]):
                try:
                    kb = next(key_batches)
                except StopIteration:
                    exhausted = True
                    break
                new_cid = kb.column("cid").to_numpy()
                if (np.diff(new_cid) <= 0).any() or (len(a_cid) and new_cid[0] <= a_cid[-1]):
                    raise ValueError(f"{keys} is not in increasing CID order")
                a_cid = np.concatenate([a_cid, new_cid])
                a_key = pa.concat_arrays([a_key, kb.column("key14")])
                a_mass = np.concatenate([a_mass, kb.column("mass").to_numpy().astype(np.float64)])
            pos = np.searchsorted(a_cid, b_cid)
            ok = pos < len(a_cid)
            ok[ok] = a_cid[pos[ok]] == b_cid[ok]
            idx = pos[ok]
            if len(idx):
                mass = a_mass[idx]
                bucket = np.floor((mass - MIN_MASS) / bin_da).astype(np.int64)
                rows = pa.table({
                    "smiles": batch.column("smiles").filter(pa.array(ok)),
                    "key14": a_key.take(pa.array(idx)),
                    "mass": mass,
                    "cid": b_cid[ok],
                }, schema=schema)  # fmt: skip
                for b in np.unique(bucket):
                    if b not in writers:
                        writers[b] = pq.ParquetWriter(tmp / f"{b:05d}.parquet", schema)
                    writers[b].write_table(rows.filter(pa.array(bucket == b)))
                kept += len(idx)
            drop = a_cid <= b_cid[-1]
            a_cid, a_mass = a_cid[~drop], a_mass[~drop]
            a_key = a_key.filter(pa.array(~drop))
            if seen // 10_000_000 != (seen - len(b_cid)) // 10_000_000:
                log(f"{seen / 1e6:.0f}M SMILES read, {kept / 1e6:.1f}M joined")
    finally:
        for w in writers.values():
            w.close()
    log(f"joined {kept:,} of {seen:,} SMILES; sorting {len(writers)} mass buckets")
    out.parent.mkdir(parents=True, exist_ok=True)
    final = schema.with_metadata({SORTED_KEY: b"mass"})
    with pq.ParquetWriter(out, final, compression="zstd") as writer:
        for b in sorted(writers):
            table = pq.read_table(tmp / f"{b:05d}.parquet").sort_by("mass")
            writer.write_table(table.cast(final), row_group_size=row_group)
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"wrote {out}: {kept:,} structures sorted by mass ({out.stat().st_size / 1e9:.2f} GB)")
    return kept


# ---- coverage ----------------------------------------------------------------------------------
_NP_MODEL: list = []


def _np_model():
    """RDKit's NP-likeness model, read once per process (it prints while loading)."""
    if not _NP_MODEL:
        import contextlib
        import io

        from rdkit.Contrib.NP_Score import npscorer

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _NP_MODEL.append(npscorer.readNPModel())
    return _NP_MODEL[0]


def _np_likeness(smiles: np.ndarray) -> np.ndarray:
    """RDKit NP-likeness score (Ertl 2008): > 0 looks like a natural product."""
    from rdkit import Chem, RDLogger
    from rdkit.Contrib.NP_Score import npscorer

    RDLogger.DisableLog("rdApp.*")
    model = _np_model()
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            out[i] = npscorer.scoreMol(mol, model)
    return out


def _membership(path: Path, keys: np.ndarray) -> np.ndarray:
    """Which of `keys` appear in the database's key14 column (streamed, low memory)."""
    wanted = pa.array(keys.astype(str))
    found: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=["key14"], batch_size=2_000_000):
        col = batch.column(0)
        found.update(pc.filter(col, pc.is_in(col, value_set=wanted)).to_pylist())
    return np.array([k in found for k in keys])


def _window_counts(path: Path, masses: np.ndarray, ppm: float) -> np.ndarray:
    db = np.sort(pq.read_table(path, columns=["mass"]).column(0).to_numpy().astype(np.float64))
    lo = np.searchsorted(db, masses * (1 - ppm * 1e-6))
    hi = np.searchsorted(db, masses * (1 + ppm * 1e-6))
    return hi - lo


def coverage(data: Path, dbs: dict[str, Path], ppm: float = 10.0, log=print) -> dict:
    start = time.time()
    meta = load_meta(
        Path(data) / TRAIN,
        ["inchikey14", "ingest_lib", "normalized_smiles", "smiles", "molecular_formula"],
    )
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    valid = s.row_struct >= 0
    n = len(s)
    in_np = np.zeros(n, bool)
    in_np[s.row_struct[valid & (lib == "enveda-np-examples")]] = True
    public = np.zeros(n, bool)
    public[s.row_struct[valid & ~np.isin(lib, ENVEDA_LIBS)]] = True
    ok = np.isfinite(s.mass)
    _log(f"{n:,} training structures; scoring NP-likeness", start)
    np_score = _np_likeness(s.smiles)
    np_like = np_score > 0

    groups = {
        "np-examples (test-like, all class 1)": in_np & ok,
        "Enveda-only & NP-like (closest to C2/C3)": ~public & np_like & ok,
        "Enveda-only, all": ~public & ok,
        "public libraries & NP-like": public & np_like & ok,
    }
    hits, windows = {}, {}
    for name, path in dbs.items():
        hits[name] = _membership(path, s.key14)
        windows[name] = _window_counts(path, s.mass, ppm)
        _log(f"{name}: {hits[name].sum():,} training structures found", start)

    report = {"ppm": ppm, "databases": {k: str(v) for k, v in dbs.items()}, "groups": {}}
    names = list(dbs)
    for group, mask in groups.items():
        row = {"n": int(mask.sum())}
        if row["n"] == 0:
            report["groups"][group] = row
            continue
        member = np.column_stack([hits[k][mask] for k in names])
        for j, k in enumerate(names):
            row[f"in {k}"] = float(member[:, j].mean())
            row[f"only in {k}"] = float((member[:, j] & (member.sum(1) == 1)).mean())
            w = windows[k][mask]
            row[f"{k} candidates/window median"] = float(np.median(w))
            row[f"{k} candidates/window p90"] = float(np.quantile(w, 0.9))
        row["in any"] = float(member.any(1).mean())
        row["in none"] = float((~member.any(1)).mean())
        report["groups"][group] = row
    return report


C2P_KEYS = Path(__file__).with_name("c2p_keys.txt")


def c2p_keys(data: Path, pubchem: Path, n: int = 400, seed: int = 0, log=print) -> list[str]:
    """InChIKey first blocks of `n` Enveda-only, NP-like training structures that PubChem lists:
    the realistic class-2 validation set ("C2P"). Their spectra are only in Enveda's libraries
    (like a hidden class-2 molecule, which has no public spectra), 95% of them are in PubChem and
    almost none in COCONUT. The fingerprint models must be trained without them
    (`casmi26-train-fp --holdout-keys`)."""
    start = time.time()
    meta = load_meta(Path(data) / TRAIN, ["inchikey14", "ingest_lib", "normalized_smiles", "smiles",
                                          "molecular_formula"])  # fmt: skip
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    valid = s.row_struct >= 0
    public = np.zeros(len(s), bool)
    public[s.row_struct[valid & ~np.isin(lib, ENVEDA_LIBS)]] = True
    in_np = np.zeros(len(s), bool)
    in_np[s.row_struct[valid & (lib == "enveda-np-examples")]] = True
    seen = np.zeros(len(s), bool)
    seen[s.row_struct[valid]] = True
    cand = np.flatnonzero(seen & ~public & ~in_np & np.isfinite(s.mass))
    _log(f"{len(cand):,} Enveda-only structures; scoring NP-likeness", start)
    np_like = cand[_np_likeness(s.smiles[cand]) > 0]
    found = np.asarray(_membership(Path(pubchem).expanduser(), s.key14[np_like]), bool)
    pool = np.sort(np.array([str(k) for k in s.key14[np_like][found]], dtype=object))
    _log(f"{len(np_like):,} NP-like, {len(pool):,} of them in PubChem", start)
    if not len(pool):
        return []
    pick = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
    return sorted(pool[pick].tolist())


C3R_KEYS = Path(__file__).with_name("c3r_keys.txt")


def c3r_keys(data: Path, pubchem: Path, coconut: Path, n: int = 300, seed: int = 0,
             log=print) -> list[str]:  # fmt: skip
    """InChIKey first blocks of `n` NP-like training structures that neither PubChem nor COCONUT
    lists: real class-3 molecules ("C3R"). Deleting a known compound from the database overstates
    what a derivative generator can reach (its close relatives stay behind); these are genuinely
    absent. (The fingerprint models saw their spectra, so only the generator's reach is honest
    on them, not the ranking of what it generates.)"""
    start = time.time()
    meta = load_meta(Path(data) / TRAIN, ["inchikey14", "ingest_lib", "normalized_smiles", "smiles",
                                          "molecular_formula"])  # fmt: skip
    s = Structures.from_meta(meta)
    seen = np.zeros(len(s), bool)
    seen[s.row_struct[s.row_struct >= 0]] = True
    cand = np.flatnonzero(seen & np.isfinite(s.mass))
    _log(f"{len(cand):,} training structures; scoring NP-likeness", start)
    np_like = cand[_np_likeness(s.smiles[cand]) > 0]
    keys = s.key14[np_like].astype(str)
    in_pc = np.asarray(_membership(Path(pubchem).expanduser(), keys), bool)
    in_co = np.asarray(_membership(Path(coconut).expanduser(), keys), bool)
    pool = np.sort(keys[~in_pc & ~in_co])
    _log(f"{len(np_like):,} NP-like; {len(pool):,} in neither PubChem nor COCONUT", start)
    if not len(pool):
        return []
    pick = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
    return sorted(pool[pick].tolist())


def read_keys(path: str | Path) -> set[str]:
    lines = Path(path).expanduser().read_text().splitlines()
    return {x.strip() for x in lines if x.strip() and not x.startswith("#")}


def sample_database(path: str | Path, n: int, seed: int = 0) -> Database:
    """About `n` random entries of a large (mass-sorted) database, e.g. PubChem decoys for
    fingerprint-model training: whole random row groups, then a random subset."""
    pf = pq.ParquetFile(Path(path).expanduser())
    rng = np.random.default_rng(seed)
    groups, total = [], 0
    for g in rng.permutation(pf.metadata.num_row_groups):
        groups.append(int(g))
        total += pf.metadata.row_group(int(g)).num_rows
        if total >= 4 * n:
            break
    table = pf.read_row_groups(sorted(groups), columns=["smiles", "mass", "key14"])
    keep = np.sort(rng.choice(table.num_rows, min(n, table.num_rows), replace=False))
    table = table.take(pa.array(keep))
    mass = table.column("mass").to_numpy().astype(np.float64)
    order = np.argsort(mass, kind="stable")
    return Database(
        table.column("smiles").to_numpy(zero_copy_only=False).astype(object)[order],
        mass[order],
        table.column("key14").to_numpy(zero_copy_only=False).astype(object)[order],
    )


def print_coverage(report: dict) -> None:
    for group, row in report["groups"].items():
        print(f"\n{group}   n={row['n']:,}")
        for key, value in row.items():
            if key == "n":
                continue
            text = f"{value:.1%}" if "window" not in key else f"{value:,.0f}"
            print(f"  {key:<40}{text:>10}")


# ---- CLI -------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Structure databases for CASMI 2026")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coconut", help="COCONUT CSV export -> parquet")
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pubchem", help="PubChem CID-InChI-Key.gz -> parquet (keys + masses)")
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser(
        "pubchem-smiles", help="CID-SMILES.gz + pubchem parquet -> SMILES table sorted by mass"
    )
    p.add_argument("src", type=Path, help="PubChem Compound/Extras/CID-SMILES.gz")
    p.add_argument("--keys", type=Path, required=True, help="output of `casmi26-db pubchem`")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("c2p-keys", help="write the realistic class-2 validation set (keys)")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--pubchem", type=Path, required=True, help="output of `casmi26-db pubchem`")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=C2P_KEYS)
    p = sub.add_parser("c3r-keys", help="write the real class-3 set: in neither PubChem nor COCONUT")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--pubchem", type=Path, required=True, help="a PubChem parquet with key14")
    p.add_argument("--coconut", type=Path, required=True, help="coconut.parquet (with key14)")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=C3R_KEYS)
    p = sub.add_parser("silver-keys", help="write the silver evaluation set (casmi26.folds): "
                       "Enveda-only NP-like training structures that PubChem lists")  # fmt: skip
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--pubchem", type=Path, required=True, help="a PubChem parquet with key14")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None, help="default: src/casmi26/silver_keys.txt")
    p = sub.add_parser("coverage", help="share of training molecules found in each database")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--db", action="append", required=True, help="name=path.parquet (repeatable)")
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--out-dir", type=Path, default=None, help="default: experiments/coverage")
    args = parser.parse_args(argv)

    if args.cmd == "coconut":
        build_coconut(args.src, args.out)
    elif args.cmd == "pubchem":
        build_pubchem(args.src, args.out)
    elif args.cmd == "pubchem-smiles":
        build_pubchem_smiles(args.src, args.keys, args.out)
    elif args.cmd == "c2p-keys":
        keys = c2p_keys(args.data or paths.data_dir(), args.pubchem, args.n, args.seed)
        header = (f"# C2P validation set: {len(keys)} Enveda-only NP-like structures in PubChem "
                  f"(casmi26-db c2p-keys --n {args.n} --seed {args.seed})\n")  # fmt: skip
        args.out.write_text(header + "\n".join(keys) + "\n")
        print(f"wrote {args.out}: {len(keys)} keys")
    elif args.cmd == "silver-keys":
        from casmi26.folds import SILVER_KEYS

        out = args.out or SILVER_KEYS
        keys = c2p_keys(args.data or paths.data_dir(), args.pubchem, args.n, args.seed)
        header = (f"# silver set: {len(keys)} Enveda-only NP-like training structures in PubChem; "
                  f"held out of the fold encoders' own fold and of every other learned model "
                  f"(casmi26-db silver-keys --n {args.n} --seed {args.seed})\n")  # fmt: skip
        out.write_text(header + "\n".join(keys) + "\n")
        print(f"wrote {out}: {len(keys)} keys")
    elif args.cmd == "c3r-keys":
        keys = c3r_keys(args.data or paths.data_dir(), args.pubchem, args.coconut, args.n, args.seed)
        header = (f"# C3R validation set: {len(keys)} NP-like training structures in neither PubChem "
                  f"nor COCONUT (casmi26-db c3r-keys --n {args.n} --seed {args.seed})\n")  # fmt: skip
        args.out.write_text(header + "\n".join(keys) + "\n")
        print(f"wrote {args.out}: {len(keys)} keys")
    else:
        dbs = {}
        for item in args.db:
            name, _, path = item.partition("=")
            dbs[name] = Path(path).expanduser()
        report = coverage(args.data or paths.data_dir(), dbs, args.ppm)
        print_coverage(report)
        out_dir = args.out_dir or (paths.repo_root() or Path.cwd()) / "experiments" / "coverage"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
        path = out_dir / f"{stamp}_{'_'.join(dbs)}.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
