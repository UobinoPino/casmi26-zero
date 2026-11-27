"""How much would free natural-product structure databases add to our candidates? (class 2 recall, class 3 analogs)

Each database (LOTUS, COCONUT, NPAtlas, ...) is reduced to InChIKey first blocks (its InChIKey column, else RDKit
from its SMILES) and compared with
  pool    the candidate pool midx's pipeline searches (pool_meta.parquet)
  train   the competition's training structures (train.parquet: inchikey14), library by library
  proxy   enveda-np-examples, Enveda's own natural products (our offline stand-in for the hidden test)
Reported: per database, its size, how many structures are new to the pool; how many proxy structures the pool holds,
how many each database holds, and how many each database holds that the pool does not (the class-2 answers it would
add). For the proxy structures no database holds (class-3-like), the most similar structure anywhere (Morgan r=2,
2048 bits) and the formula difference to it: how often a "dark" natural product is one step from a known one
(a glycoside more or less, a methyl, a hydroxyl ...), which says whether enumerating such derivatives is worth it.
    python np_coverage.py --train train.parquet --pool pool_meta.parquet [...] --db lotus=FILE coconut=FILE npatlas=FILE
        --out DIR [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ELEMS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]


def _key(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


def _fp_formula(smi):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)
        return DataStructs.BitVectToText(fp), CalcMolFormula(m)
    except Exception:
        return None


def read_table(path: Path) -> pd.DataFrame:
    s = "".join(path.suffixes).lower()
    if s.endswith(".parquet"):
        return pd.read_parquet(path)
    if ".sdf" in s:
        from rdkit import Chem
        rows = []
        for m in Chem.ForwardSDMolSupplier(str(path)):
            if m is not None:
                rows.append(dict(smiles=Chem.MolToSmiles(m)))
        return pd.DataFrame(rows)
    sep = "\t" if (".tsv" in s or ".txt" in s) else ","
    return pd.read_csv(path, sep=sep, low_memory=False, on_bad_lines="skip")


def keys_and_smiles(df: pd.DataFrame, workers: int):
    """{ik14: smiles} from a table: an InChIKey column if present, else RDKit keys from its SMILES column."""
    low = {c.lower(): c for c in df.columns}
    scol = next((low[c] for c in low if "smiles" in c and "2d" not in c), None) or \
        next((low[c] for c in low if "smiles" in c), None)
    kcol = next((low[c] for c in low if "inchikey" in c and "14" not in c), None) or \
        next((low[c] for c in low if "inchikey" in c), None)
    if scol is None:
        raise SystemExit(f"no SMILES column in {list(df.columns)[:20]}")
    d = df[[c for c in (kcol, scol) if c]].dropna(subset=[scol]).drop_duplicates(subset=[scol])
    if kcol:
        k = d[kcol].astype(str).str[:14]
        ok = k.str.fullmatch(r"[A-Z]{14}")
        out = dict(zip(k[ok], d[scol][ok].astype(str)))
        rest = d[~ok][scol].astype(str).tolist()
    else:
        out, rest = {}, d[scol].astype(str).tolist()
    if rest:
        with Pool(workers) as p:
            for s, kk in zip(rest, p.map(_key, rest, chunksize=2000)):
                if kk and kk not in out:
                    out[kk] = s
    return out, dict(smiles_column=scol, inchikey_column=kcol)


def counts(formula):
    c = dict.fromkeys(ELEMS, 0)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        if el in c:
            c[el] += int(n) if n else 1
    return np.array([c[e] for e in ELEMS])


def delta_str(a, b):
    d = counts(a) - counts(b)
    if not d.any():
        return "same formula"
    return " ".join(f"{'+' if v > 0 else ''}{v}{e}" for e, v in zip(ELEMS, d) if v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--db", nargs="+", required=True, help="NAME=FILE (csv, tsv, gz, parquet, sdf)")
    ap.add_argument("--proxy-lib", default="enveda-np-examples"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {}
    tr = pd.read_parquet(a.train, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).drop_duplicates(
        ["ingest_lib", "inchikey14"])
    proxy = tr[tr.ingest_lib == a.proxy_lib].drop_duplicates("inchikey14")
    pkeys = set(proxy.inchikey14)
    other_train = set(tr[tr.ingest_lib != a.proxy_lib].inchikey14)
    rep["train"] = dict(structures=int(tr.inchikey14.nunique()), libraries=tr.groupby("ingest_lib").inchikey14.nunique().to_dict(),
                        proxy=len(pkeys), proxy_also_in_other_libraries=len(pkeys & other_train))
    pool = {}
    for p in a.pool:
        k, cols = keys_and_smiles(read_table(Path(p)), a.workers)
        pool.update(k)
        print(f"pool {p}: {len(k)} structures ({cols})", flush=True)
    pk = set(pool)
    rep["pool"] = dict(structures=len(pk), proxy_in_pool=len(pkeys & pk), train_in_pool=len(set(tr.inchikey14) & pk))
    dbs, union = {}, dict(pool)
    for spec in a.db:
        name, path = spec.split("=", 1)
        k, cols = keys_and_smiles(read_table(Path(path)), a.workers)
        dbs[name] = set(k)
        for kk, s in k.items():
            union.setdefault(kk, s)
        rep[name] = dict(structures=len(k), new_to_pool=len(set(k) - pk), proxy_held=len(pkeys & set(k)),
                         proxy_held_not_in_pool=len((pkeys & set(k)) - pk), columns=cols)
        print(name, json.dumps(rep[name]), flush=True)
    all_db = set().union(*dbs.values())
    covered = pk | all_db
    rep["union"] = dict(structures=len(union), new_to_pool=len(all_db - pk), proxy_held=len(pkeys & covered),
                        proxy_added_over_pool=len((pkeys & all_db) - pk), proxy_in_no_database=len(pkeys - covered))
    print("union", json.dumps(rep["union"]), flush=True)
    # the proxy structures no database holds: their nearest known structure, and the formula step to it
    dark = proxy[~proxy.inchikey14.isin(covered)]
    if len(dark):
        from rdkit import DataStructs
        keys = list(union)
        with Pool(a.workers) as p:
            res = p.map(_fp_formula, [union[k] for k in keys], chunksize=2000)
        ok = [i for i, r in enumerate(res) if r]
        fps = [DataStructs.CreateFromBitString(res[i][0]) for i in ok]
        forms = [res[i][1] for i in ok]
        okeys = [keys[i] for i in ok]
        rows = []
        for r in dark.itertuples(index=False):
            q = _fp_formula(r.normalized_smiles)
            if q is None:
                continue
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(DataStructs.CreateFromBitString(q[0]), fps))
            j = int(sims.argmax())
            rows.append(dict(ik14=r.inchikey14, smiles=r.normalized_smiles, formula=q[1], best_sim=round(float(sims[j]), 3),
                             best_key=okeys[j], best_smiles=union[okeys[j]], best_formula=forms[j],
                             best_in=("pool" if okeys[j] in pk else ",".join(n for n, s in dbs.items() if okeys[j] in s)),
                             delta=delta_str(q[1], forms[j]), n_above_0_7=int((sims >= 0.7).sum())))
        dk = pd.DataFrame(rows)
        dk.to_csv(out / "dark_proxy_nearest.tsv", sep="\t", index=False)
        rep["dark_proxy"] = dict(
            n=len(dk), nearest_similarity_quantiles={str(q): float(dk.best_sim.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)},
            share_with_analog_ge_0_7=round(float((dk.best_sim >= 0.7).mean()), 3),
            share_with_analog_ge_0_85=round(float((dk.best_sim >= 0.85).mean()), 3),
            top_formula_steps=Counter(dk[dk.best_sim >= 0.7].delta).most_common(20))
        print("dark proxy", json.dumps(rep["dark_proxy"], default=str), flush=True)
    (out / "np_coverage.json").write_text(json.dumps(rep, indent=1, default=str))
    print("written", out / "np_coverage.json")


if __name__ == "__main__":
    main()
