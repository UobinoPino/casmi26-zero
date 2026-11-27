"""Where do Enveda's measured structures come from? (class 3 as a lookup problem)

MS2Mol's dark set was not generated: it is 226 purified natural products bought from a vendor (AnalytiCon Discovery)
that PubChem and COCONUT did not list yet. If the hidden class 3 was made the same way, part of it sits in vendor
catalogues we have not searched. COCONUT records the source collections of every structure, so:
  1  for the structures of each Enveda library that COCONUT holds (enveda-np-examples: the library closest to the
     test; enveda-180), the share that each COCONUT collection lists, next to that collection's share of all of
     COCONUT (enrichment = the ratio). One vendor collection far above 1 = that vendor's catalogue is the source.
  2  for the real absent structures (--dark: InChIKey first blocks, e.g. src/casmi26/c3r_keys.txt), the most similar
     COCONUT structure (Morgan r=2, 2048 bits): its similarity, its collections, the formula step to it. Newer
     members of one catalogue show as near-identical neighbours from one collection; derivatives as a few formula steps.
    python c3_sources.py --train train.parquet --coconut coconut.csv --dark c3r_keys.txt --out DIR [--workers 16]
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

from np_coverage import _fp_formula, delta_str


def split_collections(v) -> list:
    if not isinstance(v, str) or not v.strip():
        return []
    s = v.strip().strip("[]{}")
    parts = re.split(r"\s*\|\s*", s) if "|" in s else re.split(r"\s*;\s*", s) if ";" in s else re.split(r"',\s*'|\",\s*\"", s)
    return [p.strip().strip("'\"") for p in parts if p.strip().strip("'\"")]


def pick(cols, pats):
    for p in pats:
        for c in cols:
            if re.search(p, c, re.I):
                return c
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--coconut", required=True)
    ap.add_argument("--dark", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--libs", default="enveda-np-examples,enveda-180"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sep = "\t" if ".tsv" in a.coconut else ","
    cols = list(pd.read_csv(a.coconut, sep=sep, nrows=0).columns)
    kcol = pick(cols, [r"inchi_?key"]); scol = pick(cols, [r"canonical_smiles", r"smiles"])
    ccol = pick(cols, [r"^collections?$", r"collection", r"sources?$", r"database"])
    print("COCONUT columns:", cols); print(f"key {kcol} | smiles {scol} | collections {ccol}", flush=True)
    assert kcol and ccol, "no InChIKey or no collection column in the COCONUT file: give the complete CSV (it lists collections)"
    co = pd.read_csv(a.coconut, sep=sep, usecols=[c for c in (kcol, scol, ccol) if c], dtype=str, low_memory=False)
    co["ik14"] = co[kcol].str[:14]
    co = co.dropna(subset=["ik14"]).drop_duplicates("ik14")
    print("collection cell examples:", co[ccol].dropna().head(3).tolist(), flush=True)
    co["cl"] = co[ccol].map(split_collections)
    base = Counter(c for cl in co.cl for c in cl); n_all = len(co)
    print(f"COCONUT: {n_all} structures, {len(base)} collections", flush=True)
    tr = pd.read_parquet(a.train, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).drop_duplicates(["ingest_lib", "inchikey14"])
    by_key = co.set_index("ik14")
    rep = dict(coconut=dict(structures=n_all, collections=len(base)))
    for lib in a.libs.split(","):
        keys = set(tr[tr.ingest_lib == lib].inchikey14)
        hit = by_key.loc[by_key.index.intersection(list(keys))]
        cnt = Counter(c for cl in hit.cl for c in cl)
        only = Counter(cl[0] for cl in hit.cl if len(cl) == 1)
        rows = [dict(collection=c, structures=n, share=round(n / max(len(hit), 1), 3), share_of_coconut=round(base[c] / n_all, 3),
                     enrichment=round((n / max(len(hit), 1)) / (base[c] / n_all), 1), only_here=only.get(c, 0)) for c, n in cnt.most_common()]
        t = pd.DataFrame(rows)
        t.to_csv(out / f"sources_{lib}.csv", index=False)
        rep[lib] = dict(structures=len(keys), in_coconut=len(hit), top=rows[:12])
        print(f"\n== {lib}: {len(keys)} structures, {len(hit)} in COCONUT; collections by enrichment (at least 5 structures)")
        if len(t):
            print(t[t.structures >= 5].sort_values("enrichment", ascending=False).head(15).to_string(index=False), flush=True)
    if a.dark and scol:
        dk = {x.strip() for x in Path(a.dark).read_text().split("\n") if x.strip() and not x.startswith("#")}
        q = tr[tr.inchikey14.isin(dk)].drop_duplicates("inchikey14")
        print(f"\n== dark structures: {len(q)} of {len(dk)} keys found in train; fingerprinting COCONUT ...", flush=True)
        from rdkit import DataStructs
        smi = co[scol].fillna("").tolist()
        with Pool(a.workers) as p:
            res = p.map(_fp_formula, smi, chunksize=2000)
        ok = [i for i, r in enumerate(res) if r]
        fps = [DataStructs.CreateFromBitString(res[i][0]) for i in ok]
        rows = []
        for r in q.itertuples(index=False):
            f = _fp_formula(r.normalized_smiles)
            if f is None:
                continue
            s = np.asarray(DataStructs.BulkTanimotoSimilarity(DataStructs.CreateFromBitString(f[0]), fps))
            j = int(s.argmax()); i = ok[j]
            rows.append(dict(ik14=r.inchikey14, lib=r.ingest_lib, smiles=r.normalized_smiles, best_sim=round(float(s[j]), 3),
                             best_smiles=smi[i], best_collections="|".join(co.cl.iloc[i]), delta=delta_str(f[1], res[i][1]),
                             n_above_0_7=int((s >= 0.7).sum())))
        d = pd.DataFrame(rows); d.to_csv(out / "dark_nearest.tsv", sep="\t", index=False)
        near = d[d.best_sim >= 0.7]
        rep["dark"] = dict(n=len(d), similarity_quantiles={str(x): float(d.best_sim.quantile(x)) for x in (0.1, 0.25, 0.5, 0.75, 0.9)},
                           share_ge_0_7=round(float((d.best_sim >= 0.7).mean()), 3), share_ge_0_85=round(float((d.best_sim >= 0.85).mean()), 3),
                           neighbour_collections=Counter(c for v in near.best_collections for c in v.split("|") if c).most_common(12),
                           formula_steps=Counter(near.delta).most_common(20))
        print("DARK", json.dumps(rep["dark"], default=str), flush=True)
    (out / "c3_sources.json").write_text(json.dumps(rep, indent=1, default=str))
    print("written", out / "c3_sources.json")


if __name__ == "__main__":
    main()
