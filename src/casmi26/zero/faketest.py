"""A stand-in for the hidden test: 400 gold molecules of the panel, written as the competition's files, to run a public
notebook (or ours) on Kaggle in full and time it, without spending a submission.

The hidden test is about 400 Enveda timsTOF molecules (casmi26.zero.simextra). The stand-in takes --n molecules of the
panel, never of the sealed fold (-1), with a mass in [--mass-lo, --mass-hi]: every gold molecule (spectra in
enveda-np-examples) and then silver ones (measured by Enveda only) drawn at random until there are --n; a molecule is a
wide key, so its twins come along. Its test.parquet holds their spectra of the test's instrument (enveda-np-examples,
enveda-180), in the columns and types of the competition's own test.parquet; train.parquet is the
competition's without any spectrum of theirs (every library), so the stages that read the training file (library
anchors, networking against train) meet them as they would meet a hidden molecule. --keep-train keeps them.

A notebook that tells the visible test from the hidden one by the spectrum ids (the public 0.531 pipeline does) takes
the stand-in for the hidden test and runs every stage.

Written to OUT:
  test.parquet            the stand-in, in the competition's schema
  train.parquet           the competition's, without the stand-in's molecules
  sample_submission.csv   molecule_id, smiles: one row per stand-in molecule, the competition's placeholder
  casmi-faketest.txt      a marker: a notebook finds the folder by it (INPUT.rglob('casmi-faketest.txt'))
  the competition's other files, copied
Beside OUT, never in it (it is not uploaded): OUT-truth.csv, the answers (molecule_id, smiles, inchikey14, mass, fold, role).
  dataset-metadata.json   for `kaggle datasets create -p OUT` (private unless told), when --owner is given

    python -m casmi26.zero.faketest build --comp COMP --folds FOLDS --out OUT [--n 400] [--seed 0] [--owner NAME]
    python -m casmi26.zero.faketest score --truth truth.csv --sub submission.csv
Lines to read: ZFAKE.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

GOLD_LIB = "enveda-np-examples"
QUERY_LIBS = ("enveda-np-examples", "enveda-180")  # the test's instrument
ROLES = ("gold", "silver")
MARKER = "casmi-faketest.txt"
SLUG = "enveda-casmi26-molecule-id-mass-spectra"
OWN = {"train.parquet", "test.parquet", "sample_submission.csv"}


def _log(msg: str, start: float) -> None:
    print(f"ZFAKE [{(time.time() - start) / 60:5.1f} min] {msg}", flush=True)


def ids_like(examples: list[str], n: int, base: int = 900_000) -> list[str]:
    """n new ids written as the examples are (their prefix and digit width), numbered from base: none can be one of
    the competition's own. Examples without a trailing number give 'fake000001' and so on."""
    m = re.fullmatch(r"(.*?)(\d+)", str(examples[0])) if examples else None
    if not m:
        return [f"fake{i:06d}" for i in range(1, n + 1)]
    prefix, width = m.group(1), max(len(m.group(2)), len(str(base + n)))
    return [f"{prefix}{base + i:0{width}d}" for i in range(1, n + 1)]


def choose(mols: pd.DataFrame, n: int, seed: int, lo: float, hi: float) -> pd.DataFrame:
    """n molecules (one row each: mol, smiles, inchikey14 of its first structure, mass, fold, role), drawn at random:
    every gold molecule first (outside the sealed fold, in [lo, hi] Da), then silver ones until there are n."""
    ok = mols[(mols["fold"] >= 0) & mols["mass"].between(lo, hi)]
    first = ok.sort_values(["mol", "inchikey14"]).drop_duplicates("mol")
    rng = np.random.default_rng(seed)
    out = []
    for role in ROLES:
        g = first[first["role"] == role]
        need = n - sum(len(x) for x in out)
        if need <= 0:
            break
        take = np.sort(rng.choice(len(g), size=min(need, len(g)), replace=False))
        out.append(g.iloc[take])
    pick = pd.concat(out) if out else first.iloc[:0]
    if len(pick) < n:
        raise ValueError(f"only {len(pick):,} gold and silver molecules outside the sealed fold in [{lo}, {hi}] Da; asked for {n}")
    return pick.reset_index(drop=True)


def build(comp, folds, out, n: int = 400, seed: int = 0, lo: float = 150.0, hi: float = 1200.0,
          keep_train: bool = False, owner: str | None = None, batch: int = 100_000) -> dict:
    start = time.time()
    comp, folds, out = Path(comp), Path(folds), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty: give a new folder")
    out.mkdir(parents=True, exist_ok=True)
    test_schema = pq.read_schema(comp / "test.parquet")
    real = pq.read_table(comp / "test.parquet", columns=["molecule_id", "spectrum_id"]).to_pandas()
    sample = pd.read_csv(comp / "sample_submission.csv", dtype=str, keep_default_na=False)
    if list(sample.columns)[:1] != ["molecule_id"]:
        raise ValueError(f"sample_submission.csv starts with {list(sample.columns)[:1]}, not molecule_id")

    mols = pd.read_parquet(folds / "molecules.parquet", columns=["inchikey14", "smiles", "mol", "mass", "role", "fold"])
    pick = choose(mols, n, seed, lo, hi)
    keys = mols.loc[mols["mol"].isin(set(pick["mol"])), ["inchikey14", "mol"]]
    key_to_mol = dict(zip(keys["inchikey14"], keys["mol"]))
    mol_ids = dict(zip(pick["mol"], ids_like(sorted(real["molecule_id"].astype(str).unique()), n)))
    roles = pick["role"].value_counts()
    _log(f"{n} molecules ({', '.join(f'{r} {roles.get(r, 0)}' for r in ROLES)}; {len(keys):,} structures), masses {pick['mass'].min():.0f} / "
         f"{pick['mass'].median():.0f} / {pick['mass'].max():.0f} Da (min / median / max; the hidden test: 157 / 348 / 1,159)", start)

    src = pq.ParquetFile(comp / "train.parquet")
    need = [f.name for f in test_schema if f.name not in ("molecule_id", "spectrum_id")]
    missing = [c for c in need + ["inchikey14", "ingest_lib"] if c not in src.schema_arrow.names]
    if missing:
        raise ValueError(f"train.parquet has no column {missing}: the stand-in cannot be written in the test's schema")
    value_set = pa.array(sorted(key_to_mol), type=pa.string())
    writer = pq.ParquetWriter(out / "train.parquet", src.schema_arrow, compression="zstd")
    parts, kept, dropped = [], 0, 0
    try:
        for b in src.iter_batches(batch_size=batch):
            t = pa.Table.from_batches([b])
            hit = pc.fill_null(pc.is_in(pc.cast(t["inchikey14"], pa.string()), value_set=value_set), False)
            gold = pc.and_(hit, pc.is_in(pc.cast(t["ingest_lib"], pa.string()), value_set=pa.array(QUERY_LIBS, type=pa.string())))
            if pc.any(gold).as_py():
                parts.append(t.filter(gold).select(need + ["inchikey14"]))
            rest = t if keep_train else t.filter(pc.invert(hit))
            dropped += t.num_rows - rest.num_rows
            kept += rest.num_rows
            writer.write_table(rest)
    finally:
        writer.close()
    _log(f"train.parquet: {kept:,} spectra kept, {dropped:,} of the stand-in's molecules left out", start)

    q = pa.concat_tables(parts).to_pandas()
    q["mol"] = q.pop("inchikey14").map(key_to_mol)
    q = q.sort_values("mol", kind="stable").reset_index(drop=True)
    q.insert(0, "molecule_id", q["mol"].map(mol_ids))
    q.insert(1, "spectrum_id", ids_like(sorted(real["spectrum_id"].astype(str).unique()), len(q)))
    without = set(pick["mol"]) - set(q["mol"])
    if without:
        raise ValueError(f"{len(without)} chosen molecules have no spectrum of {', '.join(QUERY_LIBS)}: the panel and train.parquet disagree")
    test = pa.Table.from_pandas(q[[f.name for f in test_schema]], preserve_index=False).cast(test_schema)
    pq.write_table(test, out / "test.parquet")
    _log(f"test.parquet: {test.num_rows:,} spectra of {n} molecules; adducts: "
         + ", ".join(f"{a} {c}" for a, c in q["adduct"].value_counts().head(5).items()), start)

    sub = pd.DataFrame({"molecule_id": [mol_ids[m] for m in pick["mol"]]})
    for c in sample.columns[1:]:
        sub[c] = sample[c].iloc[0]
    sub.to_csv(out / "sample_submission.csv", index=False)
    (out / MARKER).write_text("A stand-in for the hidden test, written by casmi26.zero.faketest; not the competition's data.\n")
    for f in sorted(comp.iterdir()):
        if f.is_file() and f.name not in OWN:
            shutil.copy2(f, out / f.name)
    answers = out.parent / f"{out.name}-truth.csv"
    pd.DataFrame({"molecule_id": [mol_ids[m] for m in pick["mol"]], "smiles": pick["smiles"],
                  "inchikey14": pick["inchikey14"], "mass": pick["mass"].round(4), "fold": pick["fold"], "role": pick["role"]}).to_csv(answers, index=False)
    if owner:
        meta = {"title": "casmi26 hidden-test stand-in", "id": f"{owner}/{SLUG}", "licenses": [{"name": "other"}]}
        (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    info = {"molecules": n, "spectra": test.num_rows, "train_kept": kept, "train_dropped": dropped,
            "gigabytes": round(size / 1e9, 2), "answers": str(answers), "out": str(out)}
    _log(f"{out}: {info['gigabytes']} GB to upload; the answers are beside it, not in it: {answers}", start)
    return info


def score(truth, sub) -> float:
    from casmi26.metric import mrr_at_25

    t = pd.read_csv(truth, dtype=str, keep_default_na=False)
    s = pd.read_csv(sub, dtype=str, keep_default_na=False)
    s = s[s["molecule_id"].isin(set(t["molecule_id"]))]
    value = mrr_at_25(t[["molecule_id", "smiles"]], s[["molecule_id", "smiles"]])
    print(f"ZFAKE score: MRR@25 {value:.4f} over {len(t)} molecules", flush=True)
    return value


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="casmi26.zero.faketest", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--comp", required=True, help="the competition's folder (train.parquet, test.parquet, sample_submission.csv)")
    b.add_argument("--folds", required=True, help="the split Z folder (molecules.parquet)")
    b.add_argument("--out", required=True, help="a new folder: the dataset to upload")
    b.add_argument("--n", type=int, default=400)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--mass-lo", type=float, default=150.0)
    b.add_argument("--mass-hi", type=float, default=1200.0)
    b.add_argument("--keep-train", action="store_true", help="leave the stand-in's molecules in train.parquet")
    b.add_argument("--owner", default=None, help="your Kaggle user name: writes dataset-metadata.json")
    s = sub.add_parser("score")
    s.add_argument("--truth", required=True)
    s.add_argument("--sub", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.comp, a.folds, a.out, a.n, a.seed, a.mass_lo, a.mass_hi, a.keep_train, a.owner)
    else:
        score(a.truth, a.sub)


if __name__ == "__main__":
    cli()
