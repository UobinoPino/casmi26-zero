"""Split K3: the split of the generators -> features -> one-ranker pipeline.

Query molecules are the only ones that ever give ranker rows or scores:
  gold    enveda-np-examples (splitK's gold)
  silver  splitK's silver (Enveda-only structures of enveda-180 that PubChem lists)
  bronze  natural products of the public libraries (no Enveda library) that COCONUT lists: other instruments, the
          right chemistry; they give the ranker enough groups (--bronze N, drawn by a stable hash)
Every learned base model is trained ONCE without the queries and without their margin (every other structure with
Morgan r=2 / 2048-bit Tanimoto >= --margin to a query), so it is honest for all queries at once. That is written the
way every trainer already understands (fpnet2 --splitk-fold -1, Split.trainable): in the assignment, queries and
margin have fold -1; `--splitk-fold -1` ("full") is then the model without them.
The rankers are cross-validated over the queries: queries linked at Tanimoto >= --margin form a group, a group gets
one ranker fold (crc32 of its smallest key % 5); a group with a molecule of splitK's sealed holdout is sealed (-1),
and so is --sealed-bronze of the bronze groups. splitk_eval.csv carries the ranker fold.
Written to OUT with splitK's file names, so every tool takes it with --splits OUT:
  splitk_eval.csv            inchikey14, metric_key, role, fold (ranker fold; -1 sealed), group, query_lib
  splitk_assignment.parquet  every training structure: role (gold/silver/bronze/margin/train), fold (-1: never trained on)
  splitk_manifest.json, k3_margin_keys.txt
    uv run python -m casmi26.k3 --data data --splitk splits --assignment SPLITK/splitk_assignment.parquet \
        --coconut coconut.csv --out splits-k3 [--bronze 3000] [--margin 0.8] [--procs 28]
"""
from __future__ import annotations

import argparse
import json
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import splitk

BRONZE_SALT = "k3-bronze-v1"


def _fp(smi):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        return None if m is None else DataStructs.BitVectToText(
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m))
    except Exception:
        return None


def fingerprints(smiles, procs=1):
    from rdkit import DataStructs
    if procs > 1 and len(smiles) > 2000:
        with Pool(procs) as p:
            txt = p.map(_fp, smiles, chunksize=2000)
    else:
        txt = [_fp(s) for s in smiles]
    return [DataStructs.CreateFromBitString(t) if t else None for t in txt]


def groups_and_margin(q_keys, q_fps, o_keys, o_fps, margin):
    """Connected components of the queries at Tanimoto >= margin ({key: group id = smallest key}), and the other
    structures at >= margin to any query."""
    from rdkit import DataStructs
    parent = {k: k for k in q_keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ok_q = [(k, f) for k, f in zip(q_keys, q_fps) if f is not None]
    qf = [f for _, f in ok_q]
    ok_o = [(k, f) for k, f in zip(o_keys, o_fps) if f is not None]
    of = [f for _, f in ok_o]
    near = np.zeros(len(of), bool)
    for i, (k, f) in enumerate(ok_q):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(f, qf[i + 1:])) if i + 1 < len(qf) else np.zeros(0)
        for j in np.flatnonzero(s >= margin):
            a, b = find(k), find(ok_q[i + 1 + j][0])
            if a != b:
                parent[max(a, b)] = min(a, b)
        if of:
            near |= np.asarray(DataStructs.BulkTanimotoSimilarity(f, of)) >= margin
    return {k: find(k) for k in q_keys}, {k for (k, _), n in zip(ok_o, near) if n}


def build(data, splitk_dir, assignment, coconut, out, bronze=3000, margin=0.8, sealed_bronze=0.15, procs=1) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(assignment)                      # inchikey14, n_spec, libs, metric_key, role, fold
    st = splitk.structures(Path(data) / "train.parquet")[["inchikey14", "smiles"]]
    a = a.merge(st, on="inchikey14", how="left")
    old = pd.read_csv(Path(splitk_dir) / "splitk_eval.csv")
    sealed_old = set(old.loc[old.fold == -1, "metric_key"])
    sep = "\t" if ".tsv" in str(coconut) else ","
    cols = list(pd.read_csv(coconut, sep=sep, nrows=0).columns)
    kcol = next(c for c in cols if "inchi" in c.lower() and "key" in c.lower())
    npk = set(pd.read_csv(coconut, sep=sep, usecols=[kcol], dtype=str)[kcol].dropna().str[:14])
    cand = a[(a.role == "train") & ~a.libs.str.contains("enveda", regex=False) & a.inchikey14.isin(npk)]
    cand_mk = sorted(set(cand.metric_key), key=lambda k: zlib.crc32(f"{BRONZE_SALT}:{k}".encode()))
    bronze_mk = set(cand_mk[:bronze])
    a["role"] = np.where(a.metric_key.isin(bronze_mk) & (a.role == "train"), "bronze", a.role)
    q = a[a.role.isin(["gold", "silver", "bronze"])].drop_duplicates("metric_key")
    o = a[a.role == "train"].drop_duplicates("metric_key")
    grp, near = groups_and_margin(q.metric_key.tolist(), fingerprints(q.smiles.fillna("").tolist(), procs),
                                  o.metric_key.tolist(), fingerprints(o.smiles.fillna("").tolist(), procs), margin)
    a["role"] = np.where(a.metric_key.isin(near) & (a.role == "train"), "margin", a.role)
    members = pd.Series(grp).groupby(pd.Series(grp)).apply(lambda s: list(s.index))
    role_of = dict(zip(q.metric_key, q.role))
    gfold = {}
    for g, ks in members.items():
        if any(k in sealed_old for k in ks):
            gfold[g] = -1
        elif all(role_of[k] == "bronze" for k in ks) and (zlib.crc32(f"k3-seal:{g}".encode()) % 10000) < sealed_bronze * 10000:
            gfold[g] = -1
        else:
            gfold[g] = zlib.crc32(str(g).encode()) % 5
    qa = a[a.role.isin(["gold", "silver", "bronze"])].copy()
    qa["group"] = qa.metric_key.map(grp)
    qa["fold"] = qa.group.map(gfold).astype(int)

    def qlib(row):                                       # the library its query spectra come from
        if row.role == "gold":
            return splitk.GOLD_LIB
        if row.role == "silver":
            return "enveda-180"
        return None
    qa["query_lib"] = [qlib(r) for r in qa.itertuples()]
    if (qa.role == "bronze").any():                      # bronze: the public library with most of its spectra
        t = pd.read_parquet(Path(data) / "train.parquet", columns=["inchikey14", "ingest_lib"])
        t = t[t.inchikey14.isin(set(qa.loc[qa.role == "bronze", "inchikey14"]))]
        top = t.groupby(["inchikey14", "ingest_lib"]).size().reset_index(name="n").sort_values("n", ascending=False)
        top = top.drop_duplicates("inchikey14").set_index("inchikey14").ingest_lib
        qa.loc[qa.role == "bronze", "query_lib"] = qa.loc[qa.role == "bronze", "inchikey14"].map(top)
    ev = qa[["inchikey14", "metric_key", "role", "fold", "group", "query_lib"]].sort_values(["role", "inchikey14"])
    ev.to_csv(out / "splitk_eval.csv", index=False)
    a["fold"] = np.where(a.role != "train", -1, a.fold).astype("int8")      # never trained on: queries and margin
    a.drop(columns=["smiles"]).to_parquet(out / "splitk_assignment.parquet", index=False)
    (out / "k3_margin_keys.txt").write_text("\n".join(sorted(set(a.loc[a.role == "margin", "inchikey14"]))) + "\n")
    qk = ev.drop_duplicates("metric_key")
    m = {"schema_version": 3, "params": {"folds": 5, "bronze": bronze, "margin": margin, "sealed_bronze": sealed_bronze},
         "structures": int(len(a)), "structures_by_role": a.role.value_counts().to_dict(),
         "never_trained_on": int((a.fold == -1).sum()), "share_never_trained_on": round(float((a.fold == -1).mean()), 4),
         "queries_by_role_and_fold": {r: {str(f): int(n) for f, n in g.groupby("fold").size().items()} for r, g in qk.groupby("role")},
         "groups": int(qk.group.nunique()), "largest_group": int(qk.groupby("group").size().max()),
         "bronze_candidates": len(cand_mk), "bronze_query_libs": qk[qk.role == "bronze"].query_lib.value_counts().head(8).to_dict()}
    (out / "splitk_manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    return m


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data"); ap.add_argument("--splitk", default="splits")
    ap.add_argument("--assignment", required=True); ap.add_argument("--coconut", required=True)
    ap.add_argument("--out", default="splits-k3"); ap.add_argument("--bronze", type=int, default=3000)
    ap.add_argument("--margin", type=float, default=0.8); ap.add_argument("--sealed-bronze", type=float, default=0.15)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    print("K3", json.dumps(build(a.data, a.splitk, a.assignment, a.coconut, a.out, a.bronze, a.margin, a.sealed_bronze, a.procs)))


if __name__ == "__main__":
    cli()
