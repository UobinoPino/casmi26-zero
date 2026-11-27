"""Duplicates in the training file, at the levels that matter for training and for leaks.

  1  spectra per molecule: how concentrated the file is (the weight of a molecule in training is capped)
  2  one molecule under several structures (salts, labels, charges, tautomers) and in several libraries: folds go by
     molecule (wide key); a gold molecule's public spectra are what world A keeps and the other worlds hide
  3  exact copies of a spectrum (same molecule, same peaks to 0.001 Da and 0.1% of the base peak): dropped from training
     and never counted as independent evidence; and one peak list filed under two molecules (label conflicts)
Needs the split's molecules.parquet (casmi26.zero.folds build). Writes OUT/dups.json and OUT/dup_rows.npy (the file
rows that repeat an earlier spectrum of their molecule: the rows a trainer skips).

    uv run python -m casmi26.zero.dups --data data --folds OUT
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi26.data import TRAIN, _take_lists, load_meta, peak_columns
from casmi26.spectra import _offsets, _ranges
from casmi26.zero.folds import ENVEDA_LIBS, GOLD_LIB

_C1, _C2, _C3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)
MIN_PEAKS = 3  # shorter peak lists are equal by chance: not counted as copies


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _row_hash(mz: np.ndarray, it: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """One 64-bit hash per spectrum from its flat peaks: m/z to 0.001 Da, intensity to 0.1% of the base peak, in any
    peak order. 0 for an empty spectrum."""
    n = len(lens)
    out = np.zeros(n, np.uint64)
    filled = lens > 0
    if not filled.any():
        return out
    starts = _offsets(lens)[:-1][filled]
    mz = np.nan_to_num(mz.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    it = np.clip(np.nan_to_num(it.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    base = np.maximum.reduceat(it, starts)
    rel = it / np.repeat(np.where(base > 0, base, 1.0), lens[filled])
    tok = np.rint(mz * 1000).astype(np.int64).astype(np.uint64) * _C1 + np.rint(rel * 1000).astype(np.int64).astype(np.uint64) * _C2
    tok ^= tok >> np.uint64(29)
    tok *= _C3
    tok ^= tok >> np.uint64(32)
    out[filled] = np.add.reduceat(tok, starts)
    return out


def peak_hashes(path: str | Path, batch_size: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """(hash, number of peaks) of every file row, streamed."""
    mz_col, it_col = peak_columns(path)
    hashes, counts = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=[mz_col, it_col]):
        local = np.arange(batch.num_rows)
        s_mz, l_mz, v_mz = _take_lists(batch.column(0), local)
        s_it, l_it, v_it = _take_lists(batch.column(1), local)
        lens = np.minimum(l_mz, l_it)
        hashes.append(_row_hash(v_mz[_ranges(s_mz, lens)], v_it[_ranges(s_it, lens)], lens))
        counts.append(lens.astype(np.int32))
    if not hashes:
        return np.zeros(0, np.uint64), np.zeros(0, np.int32)
    return np.concatenate(hashes), np.concatenate(counts)


def _quantiles(x) -> dict:
    x = np.asarray(x, np.float64)
    if not len(x):
        return {}
    return {"median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)), "p99": float(np.quantile(x, 0.99)), "max": float(x.max())}


def report(data, folds, out=None) -> dict:
    start = time.time()
    folds = Path(folds)
    train = Path(data) / TRAIN if Path(data).is_dir() else Path(data)
    mol = pd.read_parquet(folds / "molecules.parquet")
    meta = load_meta(train, ["inchikey14", "ingest_lib", "precursor_mz", "adduct", "instrument_type"])
    n_rows = len(meta)
    key = meta["inchikey14"].astype(object)
    df = pd.DataFrame({
        "mol": key.map(dict(zip(mol["inchikey14"], mol["mol"]))).to_numpy(),
        "lib": meta["ingest_lib"].astype(object).to_numpy(),
        "inst": meta["instrument_type"].astype(object).to_numpy() if "instrument_type" in meta else None,
    })
    res: dict = {"rows": int(n_rows), "rows_without_a_key": int(key.isna().sum())}

    # 1 spectra per molecule
    per_mol = df.groupby("mol").size().sort_values(ascending=False)
    top = max(1, len(per_mol) // 100)
    res["molecules"] = int(len(per_mol))
    res["spectra_per_molecule"] = _quantiles(per_mol)
    res["share_of_spectra_in_the_top_1pct_molecules"] = round(float(per_mol.iloc[:top].sum() / max(1, per_mol.sum())), 4)
    res["molecules_with_100_or_more_spectra"] = int((per_mol >= 100).sum())
    res["molecules_with_one_spectrum"] = int((per_mol == 1).sum())
    libs = {}
    for lib, g in df.groupby("lib"):
        pm = g.groupby("mol").size()
        inst = g["inst"].value_counts().head(2).to_dict() if "inst" in g and g["inst"].notna().any() else {}
        libs[str(lib)] = {"spectra": int(len(g)), "molecules": int(len(pm)), "spectra_per_molecule": _quantiles(pm),
                          "instruments": {str(k): int(v) for k, v in inst.items()}}
    res["libraries"] = dict(sorted(libs.items(), key=lambda kv: -kv[1]["spectra"]))

    # 2 one molecule under several structures, and in several libraries
    per_struct = mol.groupby("mol").agg(structures=("inchikey14", "size"), metric_keys=("metric_key", "nunique"))
    several = per_struct[per_struct["structures"] > 1]
    res["structures"] = int(len(mol))
    res["molecules_with_several_structures"] = int(len(several))
    res["of_them_with_several_metric_keys"] = int((several["metric_keys"] > 1).sum())  # salts, charges: the metric tells them apart
    res["of_them_tautomers_only"] = int((several["metric_keys"] == 1).sum())            # one metric key, several file keys
    examples = []
    for m_id in several.sort_values("structures", ascending=False).head(5).index:
        g = mol[mol["mol"] == m_id]
        examples.append({"mol": m_id, "structures": g["smiles"].head(4).tolist(), "libs": sorted(set(";".join(g["libs"]).split(";")))})
    res["examples_of_several_structures"] = examples
    lib_sets = df.dropna(subset=["mol"]).drop_duplicates(["mol", "lib"]).groupby("mol")["lib"].agg(lambda s: tuple(sorted(s)))
    n_libs = lib_sets.map(len)
    res["molecules_in_several_libraries"] = int((n_libs > 1).sum())
    gold = lib_sets[lib_sets.map(lambda t: GOLD_LIB in t)]
    public_of_gold = Counter(lib for t in gold for lib in t if lib not in ENVEDA_LIBS)
    res["gold_molecules"] = int(len(gold))
    res["gold_with_public_spectra"] = int(gold.map(lambda t: any(v not in ENVEDA_LIBS for v in t)).sum())
    res["gold_also_in_enveda_180"] = int(gold.map(lambda t: "enveda-180" in t).sum())
    res["gold_by_public_library"] = dict(public_of_gold.most_common(10))
    e180 = lib_sets[lib_sets.map(lambda t: "enveda-180" in t)]
    res["enveda_180_molecules"] = int(len(e180))
    res["enveda_180_with_public_spectra"] = int(e180.map(lambda t: any(v not in ENVEDA_LIBS for v in t)).sum())
    _log("molecule and library counts done; hashing the peak lists", start)

    # 3 exact copies
    h, n_peaks = peak_hashes(train)
    if len(h) != n_rows:
        raise SystemExit(f"peak rows {len(h)} != metadata rows {n_rows}")
    df["h"], df["n"] = h, n_peaks
    df["row"] = np.arange(n_rows)
    ok = df[(df["n"] >= MIN_PEAKS) & df["mol"].notna()]
    res["spectra_with_fewer_than_3_peaks"] = int((df["n"] < MIN_PEAKS).sum())
    first_in_mol = ok.drop_duplicates(["mol", "h", "n"], keep="first")
    first_in_lib = ok.drop_duplicates(["mol", "lib", "h", "n"], keep="first")
    dup_rows = np.setdiff1d(ok["row"].to_numpy(), first_in_mol["row"].to_numpy())
    res["exact_copies"] = int(len(dup_rows))
    res["exact_copies_within_one_library"] = int(len(ok) - len(first_in_lib))
    res["exact_copies_across_libraries"] = int(len(first_in_lib) - len(first_in_mol))
    res["share_of_spectra_that_are_exact_copies"] = round(float(len(dup_rows) / max(1, len(ok))), 4)
    within = (ok.groupby("lib").size() - first_in_lib.groupby("lib").size()).sort_values(ascending=False)
    res["exact_copies_within_one_library_by_library"] = {str(k): int(v) for k, v in within.head(10).items() if v > 0}
    pairs: Counter = Counter()
    shared = first_in_lib[first_in_lib.duplicated(["mol", "h", "n"], keep=False)]
    for t in shared.groupby(["mol", "h", "n"])["lib"].agg(lambda s: tuple(sorted(set(s)))):
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                pairs[f"{t[i]} + {t[j]}"] += 1
    res["library_pairs_sharing_exact_copies"] = dict(pairs.most_common(10))
    gold_rows = ok[ok["lib"] == GOLD_LIB]
    res["gold_spectra"] = int(len(gold_rows))
    res["gold_spectra_that_copy_another_library"] = int(gold_rows.merge(
        shared[shared["lib"] != GOLD_LIB][["mol", "h", "n"]].drop_duplicates(), on=["mol", "h", "n"]).shape[0])
    # one peak list under two molecules (5 peaks or more, so that it is not chance)
    rich = ok[ok["n"] >= 5].drop_duplicates(["mol", "h", "n"])
    conflict = rich[rich.duplicated(["h", "n"], keep=False)]
    res["peak_lists_filed_under_two_molecules"] = int(conflict.groupby(["h", "n"]).ngroups)
    res["molecules_touched_by_them"] = int(conflict["mol"].nunique())
    form = dict(zip(mol["mol"], mol["formula"]))
    same_formula = conflict.assign(f=conflict["mol"].map(form)).groupby(["h", "n"])["f"].nunique()
    res["of_them_between_isomers"] = int((same_formula == 1).sum())
    res["seconds"] = round(time.time() - start, 1)

    out = Path(out) if out else folds / "dups.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    np.save(out.with_name("dup_rows.npy"), dup_rows.astype(np.int64))
    _log(f"wrote {out} and {out.with_name('dup_rows.npy')} ({len(dup_rows):,} rows to skip)", start)
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with train.parquet")
    ap.add_argument("--folds", required=True, help="the split's folder (molecules.parquet)")
    ap.add_argument("--out", default=None, help="default: FOLDS/dups.json")
    a = ap.parse_args(argv)
    print("ZDUPS", json.dumps(report(a.data, a.folds, a.out), indent=1))


if __name__ == "__main__":
    cli()
