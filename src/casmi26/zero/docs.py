"""How documented a structure is in PubChem: the substance records deposited for it and the articles linked to it.

PubChem's folder Compound/Extras lists, for every compound (CID), the substances whose deposit it is (CID-SID.gz) and the
PubMed articles linked to it (CID-PMID.gz): text files of whole numbers, CID first, one pair per line (a third column, a
kind of link, is not read). A compound deposited once by a vendor's catalogue and one that laboratories keep measuring
weigh the same in a mass window; these two counts tell them apart. No ranker reads them: a molecule of the bench is in a
public library or in Enveda's own, so on the bench every answer is documented, and what the counts are worth there is
more than what they are worth on a test of molecules nobody has published a spectrum of. They enter as a small, hand-set
push inside the sets K and P (casmi26.zero.infer, --docs), and the lab (casmi26.zero.evid) says what the bench gives it.

  build   CID-SID.gz + CID-PMID.gz + our PubChem table (smiles, key14, mass, cid, sorted by mass) -> docs.parquet:
          key14, mass, sids, pmids, sorted by mass in row groups, one row for every structure (first block of the InChIKey:
          its stereo forms' counts add) that has more than one deposit or an article. A structure the file does not hold
          is documented by one deposit and no article: its push is 0.
  read    the rows within some ppm of some masses (only the row groups that overlap are read): the kernel's use.

Two more counts of the same folder can be written next to the two (EXTRA; the learned promotion of casmi26.zero.promo
reads them, nothing else does): the names PubChem lists for a compound (CID-Synonym-filtered.gz: CID, tab, a name, one
line a name) and the patents that name it (CID-Patent.gz: CID, tab, a patent, one line a patent). A compound many
laboratories studied has many names; one a company made and patented has patents and few articles. The rows written
are the same either way (more than one deposit, or an article): a structure the table does not hold has no name and no
patent here. What is NOT read, and why: whether a catalogue of natural products (COCONUT, LOTUS, NPAtlas) or a spectral
library deposited the compound. On the bench a molecule hidden from the known structures still has those deposits; on
Kaggle a candidate of PubChem that had them would be a known structure, not a candidate of PubChem. The column would
tell the bench what it hid.

  extend  a table already built + the files of the names and of the patents + our PubChem table -> the same rows, with the
          same deposits and articles, and the new columns: the two count files are not read again (the site may not
          give them a second time).

  python -m casmi26.zero.docs build --sid CID-SID.gz --pmid CID-PMID.gz --pubchem pubchem_smiles.parquet --out docs.parquet
                                    [--syn CID-Synonym-filtered.gz] [--pat CID-Patent.gz]
  python -m casmi26.zero.docs extend --base docs.parquet --pubchem pubchem_smiles.parquet --out docs2.parquet
                                     [--syn CID-Synonym-filtered.gz] [--pat CID-Patent.gz]
"""
from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq

from casmi26.databases import _inside, _intervals

NAME = "docs.parquet"
SCHEMA = pa.schema([("key14", pa.string()), ("mass", pa.float64()), ("sids", pa.int32()), ("pmids", pa.int32())])
EXTRA = ("syns", "pats")             # the counts a table may have next to the two: names, patents (lines of CID, tab, a text)
MORE = {"d_sids": "sids", "d_pmids": "pmids", "d_syns": "syns", "d_pats": "pats"}   # the columns `more` gives, and the count each is of
# two structures everyone has measured: what the files say of them tells whether the files were read as they are
# (caffeine and aspirin have hundreds of deposits and thousands of articles)
KNOWN = {"caffeine": "RYYVLZVUVIJVGH", "aspirin": "BSYNRYMUTXBXSQ"}
KNOWN_MIN = (20, 100)                # the deposits and the articles either must have at least
KNOWN_EXTRA = 20                     # ... and the names, and the patents, when the table has them


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def head(path, n: int = 3) -> list[str]:
    """The first lines of a text file, gzipped or not (for the log: what the site sent)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out = []
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            out.append(line.rstrip("\n")[:80])
            if len(out) >= n:
                break
    return out


def counts(path, start: float | None = None, block_mb: int = 64) -> tuple[np.ndarray, dict]:
    """A file of lines `CID <tab> id [<tab> kind]` -> how many different ids every CID has (an array by CID) and what was
    read. The pairs need not be in order; a pair written twice in a row counts once."""
    start = time.time() if start is None else start
    path = Path(path)
    first = head(path)
    cols = len(first[0].split("\t")) if first else 0
    if cols < 2 or not all(x.strip().lstrip("-").isdigit() for line in first for x in line.split("\t")[:2]):
        raise ValueError(f"{path.name} is not lines of CID, tab, id: it starts with {first}")
    names = [f"c{i}" for i in range(cols)]
    reader = pv.open_csv(
        pa.input_stream(str(path), compression="gzip" if path.suffix == ".gz" else None),
        read_options=pv.ReadOptions(column_names=names, block_size=block_mb << 20),
        parse_options=pv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=lambda row: "skip"),
        convert_options=pv.ConvertOptions(column_types={"c0": pa.int64(), "c1": pa.int64()}, include_columns=["c0", "c1"]),
    )
    out = np.zeros(1 << 20, np.int32)
    lines, pairs, last, said = 0, 0, -1, 0
    for batch in reader:
        cid = batch.column("c0").to_numpy(zero_copy_only=False)
        other = batch.column("c1").to_numpy(zero_copy_only=False)
        lines += len(cid)
        ok = (cid > 0) & (other >= 0) & (other < (1 << 32))
        key = np.unique((cid[ok] << 32) | other[ok])
        if len(key) and key[0] == last:
            key = key[1:]
        if not len(key):
            continue
        last = int(key[-1])
        ids, n = np.unique(key >> 32, return_counts=True)
        if ids[-1] >= len(out):
            out = np.concatenate([out, np.zeros(max(int(ids[-1]) + 1 - len(out), len(out)), np.int32)])
        out[ids] += n.astype(np.int32)
        pairs += len(key)
        if lines - said >= 50_000_000:
            said = lines
            _log(f"{path.name}: {lines:,} lines", start)
    with_any = int((out > 0).sum())
    info = {"file": path.name, "columns": cols, "lines": lines, "pairs": pairs, "compounds": with_any,
            "largest_cid": int(np.flatnonzero(out)[-1]) if with_any else 0}
    _log(f"{path.name}: {lines:,} lines in {cols} columns, {pairs:,} different pairs for {with_any:,} compounds", start)
    return out, info


def lines_of(path, start: float | None = None, block_mb: int = 64) -> tuple[np.ndarray, dict]:
    """A file of lines `CID <tab> a text` (a name, a patent) -> how many lines every CID has (an array by CID) and what
    was read. A line that is not two columns with a number first is not counted."""
    start = time.time() if start is None else start
    path = Path(path)
    first = head(path)
    if not first or not all(len(line.split("\t")) >= 2 and line.split("\t")[0].strip().isdigit() for line in first):
        raise ValueError(f"{path.name} is not lines of CID, tab, a text: it starts with {first}")
    reader = pv.open_csv(
        pa.input_stream(str(path), compression="gzip" if path.suffix == ".gz" else None),
        read_options=pv.ReadOptions(column_names=["c0", "c1"], block_size=block_mb << 20),
        parse_options=pv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=lambda row: "skip"),
        convert_options=pv.ConvertOptions(column_types={"c0": pa.int64(), "c1": pa.binary()}, include_columns=["c0"]),
    )
    out = np.zeros(1 << 20, np.int32)
    lines, said = 0, 0
    for batch in reader:
        cid = batch.column("c0").to_numpy(zero_copy_only=False)
        cid = cid[np.isfinite(cid.astype(np.float64)) & (cid > 0)].astype(np.int64)
        if not len(cid):
            continue
        lines += len(cid)
        ids, n = np.unique(cid, return_counts=True)
        if ids[-1] >= len(out):
            out = np.concatenate([out, np.zeros(max(int(ids[-1]) + 1 - len(out), len(out)), np.int32)])
        out[ids] += n.astype(np.int32)
        if lines - said >= 50_000_000:
            said = lines
            _log(f"{path.name}: {lines:,} lines", start)
    with_any = int((out > 0).sum())
    info = {"file": path.name, "lines": lines, "compounds": with_any, "largest_cid": int(np.flatnonzero(out)[-1]) if with_any else 0}
    _log(f"{path.name}: {lines:,} lines for {with_any:,} compounds", start)
    return out, info


def _take(counted: np.ndarray, cid: np.ndarray) -> np.ndarray:
    ok = (cid >= 0) & (cid < len(counted))
    return np.where(ok, counted[np.where(ok, cid, 0)], 0).astype(np.int64)


def build(sid, pmid, pubchem, out, row_group: int = 65_536, batch: int = 2_000_000, check: bool = False, syn=None, pat=None) -> dict:
    """The table of the module's text. check: stop, and write nothing, unless the files say of caffeine or aspirin what
    everyone knows (a file read with its columns shifted would give them a deposit or two). syn, pat: the files of the
    names and of the patents; each one given adds its column (syns, pats) after the two."""
    start = time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    s, s_info = counts(sid, start)
    p, p_info = counts(pmid, start)
    extra, extra_info = {}, {}
    for name, path in zip(EXTRA, (syn, pat)):
        if path:
            extra[name], extra_info[name] = lines_of(path, start)
    schema = pa.schema([*SCHEMA, *((name, pa.int32()) for name in extra)])
    counted = ["sids", "pmids", *extra]
    pf = pq.ParquetFile(pubchem)
    missing = [c for c in ("key14", "mass", "cid") if c not in pf.schema_arrow.names]
    if missing:
        raise ValueError(f"{pubchem} has no column {missing}: the table of cluster/zero_db.sh has smiles, key14, mass, cid")
    tmp = out.with_name(out.name + ".part")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    seen = structures = kept = many = cited = 0
    top = -np.inf
    known: dict = {}
    carry = None

    def flush(f: pd.DataFrame) -> None:
        nonlocal structures, kept, many, cited
        if not len(f):
            return
        # a structure's stereo forms have one mass; the same first block at another mass (another charge state) is another row
        a = f.groupby(["key14", f["mass"].round(3).rename("m3")], sort=False).agg(
            mass=("mass", "min"), **{c: (c, "sum") for c in counted}).reset_index()
        structures += len(a)
        for name, key in KNOWN.items():
            got = a[a["key14"] == key]
            if len(got):
                known[name] = tuple(int(got[c].max()) for c in counted)
        a = a[(a["sids"] >= 2) | (a["pmids"] >= 1)].sort_values(["mass", "key14"], kind="stable")
        kept += len(a)
        many += int((a["sids"] >= 2).sum())
        cited += int((a["pmids"] >= 1).sum())
        if len(a):
            writer.write_table(pa.table({"key14": pa.array(a["key14"].to_numpy(dtype=object), pa.string()),
                                         "mass": pa.array(a["mass"].to_numpy(np.float64)),
                                         **{c: pa.array(np.minimum(a[c].to_numpy(), 2**31 - 1).astype(np.int32)) for c in counted}},
                                        schema=schema), row_group_size=row_group)

    try:
        for b in pf.iter_batches(batch_size=batch, columns=["key14", "mass", "cid"]):
            f = b.to_pandas()
            if not len(f):
                continue
            mass = f["mass"].to_numpy(np.float64)
            if mass[0] < top - 1e-9 or (np.diff(mass) < -1e-9).any():
                raise ValueError(f"{pubchem} is not sorted by mass")
            top = float(mass[-1])
            seen += len(f)
            cid = f["cid"].to_numpy(np.int64)
            f = f.assign(sids=_take(s, cid), pmids=_take(p, cid), **{c: _take(v, cid) for c, v in extra.items()}).drop(columns="cid")
            if carry is not None and len(carry):
                f = pd.concat([carry, f], ignore_index=True)
            cut = int(np.searchsorted(f["mass"].to_numpy(np.float64), top - 2e-3, side="left"))   # the last masses wait for the next rows
            flush(f.iloc[:cut])
            carry = f.iloc[cut:]
            if seen % (10 * batch) < batch:
                _log(f"{seen:,} compounds of the table, {structures:,} structures, {kept:,} kept", start)
        if carry is not None:
            flush(carry)
    finally:
        writer.close()
    info = {"sid": s_info, "pmid": p_info, **extra_info, "columns": counted, "compounds": seen, "structures": structures, "kept": kept,
            "several_deposits": many, "with_article": cited, "known": known, "seconds": round(time.time() - start, 1)}
    words = {"sids": "deposits", "pmids": "articles", "syns": "names", "pats": "patents"}
    print("ZDOCS " + ", ".join(f"{name}: " + " and ".join(f"{n:,} {words[c]}" for c, n in zip(counted, v)) for name, v in known.items()) if known
          else "ZDOCS neither caffeine nor aspirin is in the PubChem table", flush=True)
    if check and not any(v[0] >= KNOWN_MIN[0] and v[1] >= KNOWN_MIN[1] for v in known.values()):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ZDOCS FAILED: the files do not say of caffeine or aspirin what everyone knows ({known or 'neither is in the table'}): "
                         f"they are not CID, tab, id as the code reads them (first lines: {head(sid)} and {head(pmid)}); nothing was written")
    for at, (c, path) in enumerate(zip(extra, (q for q in (syn, pat) if q)), 2):
        if check and not any(v[at] >= KNOWN_EXTRA for v in known.values()):
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"ZDOCS FAILED: {Path(path).name} gives caffeine and aspirin fewer than {KNOWN_EXTRA} {words[c]} ({known}): it is not "
                             f"CID, tab, a text as the code reads it (first lines: {head(path)}); nothing was written")
    tmp.replace(out)
    share = kept / max(structures, 1)
    print(f"ZDOCS table: {kept:,} of the {structures:,} structures of our PubChem table ({seen:,} compounds) have more than one deposit or an "
          f"article ({share:.1%}): {many:,} several deposits, {cited:,} an article; {out.stat().st_size / 2**20:,.0f} MB in {out}", flush=True)
    return info


def extend(base, pubchem, out, syn=None, pat=None, row_group: int = 65_536, batch: int = 2_000_000, check: bool = False) -> dict:
    """The table `base` (key14, mass, sids, pmids, sorted by mass: what `build` wrote) with the columns of the names and of
    the patents (syn, pat: the files; each one given adds its column), counted per structure of the PubChem table as `build`
    counts them. The rows, their order, the deposits and the articles are the base's own; a row whose structure the
    PubChem table does not hold (at its mass, to 0.001) gets 0. check: write nothing unless most rows found their
    structure and caffeine or aspirin have the names and the patents everyone knows."""
    start = time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra, extra_info = {}, {}
    for name, path in zip(EXTRA, (syn, pat)):
        if path:
            extra[name], extra_info[name] = lines_of(path, start)
    if not extra:
        raise ValueError("extend adds the names and the patents to a table: give --syn, --pat or both")
    bf = pq.ParquetFile(base)
    lacking = [c for c in SCHEMA.names if c not in bf.schema_arrow.names]
    if lacking:
        raise ValueError(f"{base} has no column {lacking}: it is not a table `build` wrote")
    pf = pq.ParquetFile(pubchem)
    missing = [c for c in ("key14", "mass", "cid") if c not in pf.schema_arrow.names]
    if missing:
        raise ValueError(f"{pubchem} has no column {missing}: the table of cluster/zero_db.sh has smiles, key14, mass, cid")
    schema = pa.schema([*SCHEMA, *((name, pa.int32()) for name in extra)])
    counted = ["sids", "pmids", *extra]
    tmp = out.with_name(out.name + ".part")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    rows_of_base = bf.iter_batches(batch_size=batch, columns=list(SCHEMA.names))
    held = pd.DataFrame({c: pd.Series([], dtype=object if c == "key14" else np.float64 if c == "mass" else np.int32) for c in SCHEMA.names})
    ended = False
    seen = structures = kept = found = 0
    top, base_top = -np.inf, -np.inf
    known: dict = {}
    carry = None

    def before(mass: float) -> pd.DataFrame:
        """The base's rows lighter than `mass`, in their order, once each."""
        nonlocal held, ended, base_top
        while not ended and (not len(held) or held["mass"].iloc[-1] < mass):
            b = next(rows_of_base, None)
            if b is None:
                ended = True
                break
            g = b.to_pandas()
            m = g["mass"].to_numpy(np.float64)
            if len(m) and (m[0] < base_top - 1e-9 or (np.diff(m) < -1e-9).any()):
                raise ValueError(f"{base} is not sorted by mass")
            base_top = float(m[-1]) if len(m) else base_top
            held = pd.concat([held, g], ignore_index=True) if len(held) else g
        cut = int(np.searchsorted(held["mass"].to_numpy(np.float64), mass, side="left"))
        got, held = held.iloc[:cut], held.iloc[cut:].reset_index(drop=True)
        return got

    def flush(f: pd.DataFrame, upto: float) -> None:
        nonlocal structures, kept, found
        rows = before(upto)
        if len(f):
            a = f.groupby(["key14", f["mass"].round(3).rename("m3")], sort=False).agg(**{c: (c, "sum") for c in extra}).reset_index()
            structures += len(a)
        else:
            a = pd.DataFrame({"key14": pd.Series([], dtype=object), "m3": pd.Series([], dtype=np.float64), **{c: pd.Series([], dtype=np.int64) for c in extra}})
        if not len(rows):
            return
        j = rows.assign(m3=rows["mass"].round(3)).merge(a.assign(_in=1), on=["key14", "m3"], how="left", sort=False)
        found += int(j["_in"].notna().sum())
        kept += len(j)
        for name, key in KNOWN.items():
            got = j[j["key14"] == key]
            if len(got):
                known[name] = tuple(int(np.nan_to_num(got[c].max())) for c in counted)
        writer.write_table(pa.table({"key14": pa.array(j["key14"].to_numpy(dtype=object), pa.string()),
                                     "mass": pa.array(j["mass"].to_numpy(np.float64)),
                                     **{c: pa.array(np.minimum(np.nan_to_num(j[c].to_numpy(np.float64)), 2**31 - 1).astype(np.int32)) for c in counted}},
                                    schema=schema), row_group_size=row_group)

    try:
        for b in pf.iter_batches(batch_size=batch, columns=["key14", "mass", "cid"]):
            f = b.to_pandas()
            if not len(f):
                continue
            mass = f["mass"].to_numpy(np.float64)
            if mass[0] < top - 1e-9 or (np.diff(mass) < -1e-9).any():
                raise ValueError(f"{pubchem} is not sorted by mass")
            top = float(mass[-1])
            seen += len(f)
            cid = f["cid"].to_numpy(np.int64)
            f = f.assign(**{c: _take(v, cid) for c, v in extra.items()}).drop(columns="cid")
            if carry is not None and len(carry):
                f = pd.concat([carry, f], ignore_index=True)
            cut = int(np.searchsorted(f["mass"].to_numpy(np.float64), top - 2e-3, side="left"))   # the last masses wait for the next rows
            flush(f.iloc[:cut], top - 2e-3)
            carry = f.iloc[cut:]
            if seen % (10 * batch) < batch:
                _log(f"{seen:,} compounds of the table, {structures:,} structures, {kept:,} rows of {Path(base).name} written", start)
        flush(carry if carry is not None else pd.DataFrame({"key14": [], "mass": [], **{c: [] for c in extra}}), np.inf)
    finally:
        writer.close()
    total = int(bf.metadata.num_rows)
    words = {"sids": "deposits", "pmids": "articles", "syns": "names", "pats": "patents"}
    info = {"base": Path(base).name, **extra_info, "columns": counted, "compounds": seen, "structures": structures, "kept": kept, "found": found,
            "known": known, "seconds": round(time.time() - start, 1)}
    print("ZDOCS " + ", ".join(f"{name}: " + " and ".join(f"{n:,} {words[c]}" for c, n in zip(counted, v)) for name, v in known.items()) if known
          else "ZDOCS neither caffeine nor aspirin is in the table", flush=True)
    if kept != total:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ZDOCS FAILED: {kept:,} rows written of the {total:,} of {Path(base).name}: nothing was kept")
    if check and found < 0.9 * max(kept, 1):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ZDOCS FAILED: only {found:,} of the {kept:,} rows of {Path(base).name} found their structure in {Path(pubchem).name}: "
                         "the table was built from another PubChem table; nothing was written")
    for at, (c, path) in enumerate(zip(extra, (q for q in (syn, pat) if q)), 2):
        if check and not any(v[at] >= KNOWN_EXTRA for v in known.values()):
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"ZDOCS FAILED: {Path(path).name} gives caffeine and aspirin fewer than {KNOWN_EXTRA} {words[c]} ({known}): it is not "
                             f"CID, tab, a text as the code reads it (first lines: {head(path)}); nothing was written")
    tmp.replace(out)
    print(f"ZDOCS table: the {kept:,} rows of {Path(base).name} with " + " and ".join(words[c] for c in extra) + f" ({found:,} found their structure among "
          f"the {structures:,} of our PubChem table, {found / max(kept, 1):.1%}); {out.stat().st_size / 2**20:,.0f} MB in {out}", flush=True)
    return info


def read(path, masses, ppm: float = 12.0) -> pd.DataFrame:
    """The table's rows within `ppm` of any of `masses`, one per structure (key14, sids, pmids, and the counts of EXTRA the
    table has): only the row groups that overlap are read."""
    path = Path(path)
    iv = _intervals(masses, ppm)
    pf = pq.ParquetFile(path)
    counted = ["sids", "pmids", *(c for c in EXTRA if c in pf.schema_arrow.names)]
    col = pf.schema_arrow.get_field_index("mass")
    groups = []
    for g in range(pf.metadata.num_row_groups):
        stats = pf.metadata.row_group(g).column(col).statistics
        lo, hi = (stats.min, stats.max) if stats is not None and stats.has_min_max else (0, 1e9)
        k = np.searchsorted(iv[:, 0], hi, side="right") - 1
        if len(iv) and k >= 0 and iv[k, 1] >= lo:
            groups.append(g)
    parts = []
    for at in range(0, len(groups), 32):
        chunk = pf.read_row_groups(groups[at:at + 32], columns=["key14", "mass", *counted])
        keep = _inside(chunk.column("mass").to_numpy().astype(np.float64), iv)
        parts.append(chunk.filter(pa.array(keep)).select(["key14", *counted]).to_pandas())
    if not parts:
        return pd.DataFrame({"key14": pd.Series([], dtype=object), **{c: pd.Series([], dtype=np.int64) for c in counted}})
    f = pd.concat(parts, ignore_index=True)
    return f.groupby("key14", sort=False, as_index=False).max()


def pop(sids, pmids) -> np.ndarray:
    """How documented: ln(deposits) + ln(1 + articles); 0 for one deposit and no article, which is also what a structure
    the table does not hold is given."""
    return np.log(np.maximum(np.asarray(sids, np.float64), 1.0)) + np.log1p(np.maximum(np.asarray(pmids, np.float64), 0.0))


def of(frame: pd.DataFrame, keys) -> np.ndarray:
    """pop of every key14 of `keys`, from the rows `read` gave."""
    said = pd.Series(pop(frame["sids"], frame["pmids"]), index=frame["key14"].to_numpy(dtype=object))
    return pd.Series(np.asarray(keys, dtype=object)).map(said).fillna(0.0).to_numpy(np.float64)


def more(frame: pd.DataFrame, keys) -> dict:
    """Every count of the rows `read` gave, apart, for every key14 of `keys`: {d_sids: ln(deposits), d_pmids: ln(1 +
    articles), d_syns: ln(1 + names), d_pats: ln(1 + patents)}; the last two only when the table has them. 0 for a
    structure the table does not hold, as `of` gives; d_sids + d_pmids is `of`."""
    keys = pd.Series(np.asarray(keys, dtype=object))
    out = {}
    for name, c in MORE.items():
        if c not in frame.columns:
            continue
        v = frame[c].to_numpy(np.float64)
        said = pd.Series(np.log(np.maximum(v, 1.0)) if c == "sids" else np.log1p(np.maximum(v, 0.0)), index=frame["key14"].to_numpy(dtype=object))
        out[name] = keys.map(said).fillna(0.0).to_numpy(np.float64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sid", required=True)
    b.add_argument("--pmid", required=True)
    b.add_argument("--pubchem", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--syn", default=None, help="CID-Synonym-filtered.gz: the column syns, a compound's names")
    b.add_argument("--pat", default=None, help="CID-Patent.gz: the column pats, the patents that name a compound")
    b.add_argument("--check", action="store_true", help="write nothing unless caffeine or aspirin are as documented as everyone knows")
    e = sub.add_parser("extend")
    e.add_argument("--base", required=True, help="docs.parquet: the table whose rows, deposits and articles are kept")
    e.add_argument("--pubchem", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--syn", default=None, help="CID-Synonym-filtered.gz: the column syns, a compound's names")
    e.add_argument("--pat", default=None, help="CID-Patent.gz: the column pats, the patents that name a compound")
    e.add_argument("--check", action="store_true", help="write nothing unless the rows find their structures and caffeine or aspirin have names and patents")
    a = ap.parse_args()
    if a.what == "extend":
        extend(a.base, a.pubchem, a.out, syn=a.syn, pat=a.pat, check=a.check)
    else:
        build(a.sid, a.pmid, a.pubchem, a.out, check=a.check, syn=a.syn, pat=a.pat)


if __name__ == "__main__":
    main()
