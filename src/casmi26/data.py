"""Read the competition parquet files without holding every peak list in memory.

train.parquet has ~2.5M spectra. Its scalar columns fit easily in memory (strings are read as
categoricals), but the peak lists would take several GB as Python objects, so `load_peaks` streams
the file and keeps only the rows it is asked for, optionally cleaning them on the way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi26.chem import ADDUCT_DELTA, ELECTRON, parse_adduct
from casmi26.spectra import Spectra, _offsets, _ranges, clean

TRAIN, TEST = "train.parquet", "test.parquet"
MZ_COL, INTENSITY_COL = "ms2_mzs", "ms2_normalized_intensities"

TRAIN_META = [
    "precursor_mz",
    "adduct",
    "ionization_mode",
    "ingest_lib",
    "inchikey14",
    "normalized_smiles",
    "smiles",
    "molecular_formula",
    "instrument_type",
]
QUERY_META = [
    "molecule_id",
    "spectrum_id",
    "precursor_mz",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "collision_energy_ev",
]
CE_COL = "collision_energy_ev"


def schema(path: str | Path) -> pa.Schema:
    return pq.read_schema(path)


def peak_columns(path: str | Path) -> tuple[str, str]:
    """Names of the m/z and intensity list columns (the documented names, else the first match)."""
    fields = {f.name: f.type for f in schema(path)}
    if MZ_COL in fields and INTENSITY_COL in fields:
        return MZ_COL, INTENSITY_COL
    lists = [n for n, t in fields.items() if pa.types.is_list(t) or pa.types.is_large_list(t)]
    mz = [n for n in lists if "mz" in n.lower()]
    it = [n for n in lists if "intens" in n.lower()]
    if not mz or not it:
        raise KeyError(f"no peak list columns in {path}: {sorted(fields)}")
    return mz[0], it[0]


def load_meta(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Scalar columns that exist in the file (strings as categoricals), in file row order."""
    fields = {f.name: f.type for f in schema(path)}
    wanted = [c for c in (columns or TRAIN_META) if c in fields]
    strings = [
        c for c in wanted if pa.types.is_string(fields[c]) or pa.types.is_large_string(fields[c])
    ]
    table = pq.read_table(path, columns=wanted, read_dictionary=strings)
    return table.to_pandas()


def _map_values(series: pd.Series, func) -> np.ndarray:
    """Apply func once per distinct value (fast on categoricals); returns an object array."""
    codes, uniques = pd.factorize(series)
    mapped = np.array([func(v) for v in uniques] + [func(None)], dtype=object)
    return mapped[codes]  # code -1 (missing value) picks the last entry, func(None)


def _polarity_of(mode) -> int:
    text = str(mode).strip().lower() if mode is not None else ""
    return 1 if text.startswith(("pos", "+")) else -1 if text.startswith(("neg", "-")) else 0


def _adduct_polarity(adduct) -> int:
    text = str(adduct).strip() if adduct is not None else ""
    return 1 if text.endswith("+") else -1 if text.endswith("-") else 0


def polarity(meta: pd.DataFrame) -> np.ndarray:
    """+1 / -1 per row from ionization_mode, falling back on the adduct's trailing sign; 0 if unknown."""
    pol = np.zeros(len(meta), dtype=np.int8)
    if "ionization_mode" in meta:
        pol = _map_values(meta["ionization_mode"], _polarity_of).astype(np.int8)
    if "adduct" in meta and (pol == 0).any():
        from_adduct = _map_values(meta["adduct"], _adduct_polarity).astype(np.int8)
        pol = np.where(pol == 0, from_adduct, pol).astype(np.int8)
    return pol


def normalise_adduct(adduct) -> str:
    return (
        ""
        if adduct is None or (isinstance(adduct, float) and np.isnan(adduct))
        else str(adduct).replace(" ", "")
    )


def _known_adduct(adduct) -> bool:
    return adduct in ADDUCT_DELTA or parse_adduct(adduct) is not None


def unknown_adducts(meta: pd.DataFrame) -> dict[str, int]:
    """Adduct strings that can't be turned into a mass shift."""
    if "adduct" not in meta:
        return {}
    counts = pd.Series(_map_values(meta["adduct"], normalise_adduct)).value_counts()
    return {a: int(n) for a, n in counts.items() if not _known_adduct(a)}


def neutral_masses(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(neutral mass per spectrum, whether its adduct was understood).

    Unknown adducts fall back on [M+H]+ / [M-H]- by polarity; callers should prefer the spectra
    whose adduct is known (see library.make_queries).
    """
    precursor = meta["precursor_mz"].to_numpy(dtype=np.float64)
    if "adduct" in meta:
        codes, uniques = pd.factorize(pd.Series(_map_values(meta["adduct"], normalise_adduct)))
        params = [parse_adduct(a) if a not in ADDUCT_DELTA else None for a in uniques]
        n_mol = np.array([p[0] if p else 1 for p in params] + [1], dtype=np.float64)[codes]
        groups = np.array([p[1] if p else 0.0 for p in params] + [0.0])[codes]
        charge = np.array([p[2] if p else 1 for p in params] + [1], dtype=np.float64)[codes]
        delta = np.array([ADDUCT_DELTA.get(a, np.nan) for a in uniques] + [np.nan])[codes]
        known = np.array([_known_adduct(a) for a in uniques] + [False])[codes]
        parsed = (precursor * np.abs(charge) - groups + charge * ELECTRON) / n_mol
        mass = np.where(np.isfinite(delta), precursor - delta, parsed)
    else:
        mass, known = np.full(len(meta), np.nan), np.zeros(len(meta), dtype=bool)
    pol = polarity(meta)
    default = precursor - np.where(pol < 0, ADDUCT_DELTA["[M-H]-"], ADDUCT_DELTA["[M+H]+"])
    return np.where(known, mass, default), known


def _take_lists(column: pa.Array, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(starts, lengths, values) of the lists at positions `local` of an Arrow list array."""
    offsets = column.offsets.to_numpy()  # absolute positions into column.values, also for slices
    values = column.values.to_numpy(zero_copy_only=False)
    starts = offsets[local].astype(np.int64)
    lens = (offsets[local + 1] - offsets[local]).astype(np.int64)
    if column.null_count:
        lens[column.is_null().to_numpy(zero_copy_only=False)[local]] = 0
    return starts, lens, values


def load_peaks(
    path: str | Path,
    rows,
    precursor_mz=None,
    clean_kwargs: dict | None = None,
    batch_size: int = 20_000,
    process=None,
) -> Spectra:
    """Peak lists of the given file rows, in the order given (repeats allowed).

    If `precursor_mz` (aligned with `rows`) is passed, every batch is cleaned with
    `spectra.clean(**clean_kwargs)` as it is read (or with `process(raw, precursor_mz)` if
    given), so raw peaks never pile up in memory.
    """
    rows = np.asarray(rows, dtype=np.int64)
    unique, inverse = np.unique(rows, return_inverse=True)
    precursor_unique = None
    if precursor_mz is not None:
        precursor_unique = np.empty(len(unique))
        precursor_unique[inverse] = np.asarray(precursor_mz, dtype=np.float64)

    mz_col, it_col = peak_columns(path)
    pf = pq.ParquetFile(path)
    group_rows = [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]
    group_start = np.concatenate([[0], np.cumsum(group_rows)]).astype(np.int64)
    parts, done = [], 0
    for g in range(len(group_rows)):
        lo, hi = np.searchsorted(unique, [group_start[g], group_start[g + 1]])
        if lo == hi:
            continue
        wanted, start = unique[lo:hi], group_start[g]
        for batch in pf.iter_batches(
            batch_size=batch_size, row_groups=[g], columns=[mz_col, it_col]
        ):
            i, j = np.searchsorted(wanted, [start, start + batch.num_rows])
            if i < j:
                local = wanted[i:j] - start
                s_mz, l_mz, v_mz = _take_lists(batch.column(0), local)
                s_it, l_it, v_it = _take_lists(batch.column(1), local)
                lens = np.minimum(l_mz, l_it)
                raw = Spectra(
                    _offsets(lens),
                    v_mz[_ranges(s_mz, lens)].astype(np.float32),
                    v_it[_ranges(s_it, lens)].astype(np.float32),
                )
                if precursor_unique is not None:
                    prec = precursor_unique[done : done + len(local)]
                    raw = (
                        process(raw, prec) if process else clean(raw, prec, **(clean_kwargs or {}))
                    )
                parts.append(raw)
                done += len(local)
            start += batch.num_rows
    if done != len(unique):
        raise IndexError(f"rows out of range for {path}: found {done} of {len(unique)}")
    spectra = Spectra.concat(parts)
    identity = len(unique) == len(rows) and np.array_equal(unique, rows)
    return spectra if identity else spectra.subset(inverse)


def load_queries(
    path: str | Path, clean_kwargs: dict | None = None
) -> tuple[pd.DataFrame, Spectra, Spectra]:
    """A small file of query spectra (test.parquet): metadata, cleaned peaks and raw peaks."""
    meta = load_meta(path, QUERY_META)
    raw = load_peaks(path, np.arange(len(meta)))
    return meta, clean(raw, meta["precursor_mz"].to_numpy(), **(clean_kwargs or {})), raw


def _mean_abs(values) -> float:
    try:
        arr = np.abs(np.asarray(values, np.float64).ravel())
    except (TypeError, ValueError):
        return np.nan
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else np.nan


def ce_of(meta: pd.DataFrame) -> np.ndarray:
    """Collision energy per row (mean |eV| of the row's list; NaN if unknown). Accepts the raw
    list column or a precomputed float column "ce"."""
    if "ce" in meta:
        return meta["ce"].to_numpy(np.float64)
    if CE_COL not in meta:
        return np.full(len(meta), np.nan)
    return np.array([_mean_abs(v) if v is not None else np.nan for v in meta[CE_COL]])


def collision_energy(path: str | Path, rows=None) -> np.ndarray:
    """Mean |collision energy| per file row (or for `rows`), NaN if missing; fast for 2.5M rows."""
    import pyarrow.compute as pc

    if CE_COL not in {f.name for f in schema(path)}:
        n = pq.ParquetFile(path).metadata.num_rows if rows is None else len(rows)
        return np.full(n, np.nan)
    col = pq.read_table(path, columns=[CE_COL]).column(0).combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
        n = len(col)
        lengths = pc.fill_null(pc.list_value_length(col), 0).to_numpy(zero_copy_only=False)
        flat = pc.abs(pc.list_flatten(col)).to_numpy(zero_copy_only=False).astype(np.float64)
        owner = np.repeat(np.arange(n), lengths)
        good = np.isfinite(flat)
        total = np.bincount(owner[good], weights=flat[good], minlength=n)
        count = np.bincount(owner[good], minlength=n)
        out = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    else:
        out = np.abs(col.to_numpy(zero_copy_only=False).astype(np.float64))
    return out if rows is None else out[np.asarray(rows, np.int64)]


def test_fingerprint(path: str | Path) -> str:
    """Short hash of a test file's molecules and precursor masses (tells visible from hidden)."""
    import hashlib

    frame = pq.read_table(path, columns=["molecule_id", "precursor_mz"]).to_pandas()
    rows = sorted(f"{m}:{p:.4f}" for m, p in zip(frame["molecule_id"], frame["precursor_mz"]))
    return hashlib.sha1("\n".join(rows).encode()).hexdigest()[:16]
