"""Database structures for MS2Mol-style training (m3): structures with no spectrum, mixed into training as
formula-only examples (ms2mol.py train --db), so the decoder learns which natural products and PubChem structures
exist -- class-2 answers are in databases, and class-3 answers are usually their close analogs.

Source: the candidate pool midx's pipeline searches (pool_meta.parquet: key, smiles, formula), plus any further
parquet/CSV files with a SMILES column. Kept: parseable, elements C H N O P S F Cl only, at most MAX_HEAVY heavy atoms,
SMILES (without stereo) at most MAX_TOKENS tokens; one per InChIKey first block. Left out: every structure in the
EXCLUDE files (molecules.tsv of the proxy and of the held-out splits: their ik14 column, or a key per line), so the
proxy and held-out tests stay honest. At most MAX structures (a random sample).
    python ms2mol_db.py --sources pool_meta.parquet [...] --exclude PROXY/molecules.tsv DATA/molecules.tsv:test,val \\
        --out DATA/db.parquet [--max 3000000] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED = {"C", "H", "N", "O", "P", "S", "F", "Cl"}
MAX_HEAVY, MAX_TOKENS = 80, 254


def _one(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    from ms2mol import tokenize
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() > MAX_HEAVY or len(Chem.GetMolFrags(m)) != 1:
            return None
        if any(a.GetSymbol() not in ALLOWED for a in m.GetAtoms()) or any(a.GetFormalCharge() for a in m.GetAtoms()):
            return None
        Chem.RemoveStereochemistry(m)
        plain = Chem.MolToSmiles(m, isomericSmiles=False)
        tok = tokenize(plain)
        if tok is None or len(tok) > MAX_TOKENS:
            return None
        return plain, CalcMolFormula(m), Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def read_smiles(path):
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, sep=None, engine="python")
    col = next((c for c in ("smiles", "normalized_smiles", "canonical_smiles", "SMILES", "smi") if c in df.columns), None)
    if col is None:
        raise SystemExit(f"{p}: no SMILES column in {list(df.columns)[:12]}")
    return df[col].dropna().astype(str).unique()


def excluded(spec):
    """'molecules.tsv' (all its ik14) or 'molecules.tsv:test,val' (those splits only) or a file of keys."""
    path, _, splits = spec.partition(":")
    p = Path(path)
    if p.suffix == ".tsv":
        m = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("ik14", "split", "smiles"))
        if splits:
            m = m[m.split.isin(splits.split(","))]
        keys = set(m.ik14.astype(str))
        if "smiles" in m:                          # also RDKit's own key (the competition's column may differ)
            from rdkit import Chem, RDLogger
            RDLogger.DisableLog("rdApp.*")
            for s in m.smiles.dropna():
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    keys.add(Chem.MolToInchiKey(mol)[:14])
        return keys
    return set(p.read_text().split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True); ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    smiles = np.unique(np.concatenate([read_smiles(s) for s in a.sources]))
    rep = {"source_smiles": int(len(smiles))}
    rng = np.random.default_rng(a.seed)
    if len(smiles) > 1.3 * a.max:                      # parse a bit more than needed; filters drop some
        smiles = rng.choice(smiles, int(1.3 * a.max), replace=False)
    with Pool(a.workers) as pool:
        res = [r for r in pool.imap_unordered(_one, smiles, chunksize=2000) if r]
    d = pd.DataFrame(res, columns=["plain", "formula", "ik14"]).drop_duplicates("ik14")
    rep["kept_after_filters"] = int(len(d))
    ex = set().union(*[excluded(e) for e in a.exclude]) if a.exclude else set()
    d = d[~d.ik14.isin(ex)]
    rep["excluded_keys"] = len(ex); rep["after_exclusion"] = int(len(d))
    if len(d) > a.max:
        d = d.sample(a.max, random_state=a.seed)
    d.reset_index(drop=True).to_parquet(a.out, index=False)
    rep["written"] = int(len(d))
    heavy = d.plain.str.count(r"[A-Z]|[cnosp]")
    rep["heavy_atoms_quantiles"] = {str(q): float(heavy.quantile(q)) for q in (0.1, 0.5, 0.9)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print("DB", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
