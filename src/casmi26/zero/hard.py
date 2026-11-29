"""Hard decoys for the encoder E: the structures of a molecule's own PubChem window that are hardest to tell from it.

The encoder draws its decoys at random in the mass window, so the structures most like the answer come up rarely, and
those are the ones it meets at the top of a real list. casmi26.zero.mine has them already, for every molecule of the
training file (the judge trains on them): `near` (the most alike in the window), `soft` (drawn with a chance that grows
with likeness) and `iso` (isomers at random). This module turns them into the table the encoder's training reads: one
packed fingerprint per decoy, in the order of the encoder's cache.

Never a decoy: a structure with the molecule's own heavy-atom graph and formula. That is a tautomer of it, or the same
skeleton with a double bond moved; the metric counts a tautomer as the answer, and mine.py says it does not catch the
ones PubChem files under another key. (A structure with the answer's very fingerprint is masked by the training itself.)
`blocked` comes from mine.py: the structures the split hides from a fold copy (the panel, its margin, their look-alikes).

    python -m casmi26.zero.hard --neg MINE --folds SPLIT --cache CACHE --out OUT [--procs 28]
MINE is the folder of casmi26.zero.mine (neg.parquet), CACHE the encoder's data (casmi26.zero.encdata). Writes
OUT/hard_fp.npy [n, 512] uint8, hard_off.npy (where every molecule of the cache starts), hard_blocked.npy, hard_kind.npy
and hard.json; kept while MINE and CACHE stay the same. The log ends with the lines to read (ZHARD).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import fp as zfp
from casmi26.zero.mine import KINDS

SCHEMA = "zero-hard-1"
PUBCHEM_KINDS = (1, 2, 3)     # near, soft, iso: `known` structures are the encoder's own known decoys already


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def graph(smiles) -> str | None:
    """The heavy-atom graph of a structure: its atoms and which is bound to which, no bond orders, no hydrogens, no
    stereo. Two tautomers share it."""
    from rdkit import Chem
    from rdkit.Chem import rdMolHash

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)                       # the hash would keep it, the metric does not
        return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None


def _graphs(smiles: list) -> list:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [graph(s) for s in smiles]


def graphs(smiles: list, procs: int = 1, chunk: int = 5000) -> list:
    smiles = list(smiles)
    if procs <= 1 or len(smiles) <= chunk:
        return _graphs(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(procs) as ex:
        return [g for part in ex.map(_graphs, parts) for g in part]


def signature(neg: Path, cache: Path) -> dict:
    mine = json.loads((neg / "mine.json").read_text()) if (neg / "mine.json").exists() else {}
    meta = json.loads((cache / "meta.json").read_text())
    return {"schema": SCHEMA, "negatives": mine.get("negatives"), "mined_in": mine.get("seconds"), "neg_bytes": (neg / "neg.parquet").stat().st_size,
            "cache": meta.get("signature") or {k: meta.get(k) for k in ("molecules", "spectra", "known")}}


def build(neg, folds, cache, out, procs: int = 1) -> dict:
    start = time.time()
    neg, folds, cache, out = Path(neg), Path(folds), Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sig = signature(neg, cache)
    names = ("hard_fp.npy", "hard_off.npy", "hard_blocked.npy", "hard_kind.npy")
    if (out / "hard.json").exists() and all((out / n).exists() for n in names):
        old = json.loads((out / "hard.json").read_text())
        if old.get("signature") == sig:
            print(f"the hard decoys of {out} are up to date ({old['decoys']:,} for {old['with_any']:,} molecules)", flush=True)
            for line in lines(old):
                print(line, flush=True)
            return old
    mols = pd.read_parquet(cache / "mols.parquet", columns=["mol"])["mol"]
    at = pd.Series(np.arange(len(mols)), index=mols.to_numpy(dtype=object))
    t = pd.read_parquet(neg / "neg.parquet", columns=["mol", "kind", "smiles", "sim", "same", "blocked"])
    t = t[t["kind"].isin(PUBCHEM_KINDS)]
    t["at"] = t["mol"].map(at)
    asked = len(t)
    t = t[t["at"].notna()].reset_index(drop=True)
    t["at"] = t["at"].astype(np.int64)
    _log(f"{asked:,} negatives of the kinds {', '.join(KINDS[k] for k in PUBCHEM_KINDS)}, {len(t):,} of molecules of the cache; fingerprints "
         f"on {procs} cores", start)
    fps, ok = zfp.packed_many(t["smiles"].tolist(), procs)

    # the molecule's own heavy-atom graphs, and those of the decoys with its formula
    st = pd.read_parquet(folds / "molecules.parquet", columns=["mol", "parent", "smiles"])
    st = st[st["mol"].isin(set(t["mol"]))]
    own_smiles = st["parent"].where(st["parent"].notna(), st["smiles"]).tolist()
    st = st.assign(graph=graphs(own_smiles, procs))
    own = st[st["graph"].notna()].groupby("mol")["graph"].agg(frozenset).to_dict()
    same = t["same"].to_numpy(bool) & ok
    g = np.full(len(t), None, dtype=object)
    g[same] = graphs(t.loc[same, "smiles"].tolist(), procs)
    twin = np.fromiter((gi is not None and gi in own.get(m, ()) for gi, m in zip(g, t["mol"])), bool, len(t))
    _log(f"{int(same.sum()):,} decoys have their molecule's formula; {int(twin.sum()):,} of them its heavy-atom graph too (a tautomer, or a "
         f"double bond moved): dropped", start)

    keep = ok & ~twin
    t, fps = t[keep].reset_index(drop=True), fps[keep]
    order = np.argsort(t["at"].to_numpy(), kind="stable")
    t, fps = t.iloc[order].reset_index(drop=True), np.ascontiguousarray(fps[order])
    off = np.zeros(len(mols) + 1, np.int64)
    np.cumsum(np.bincount(t["at"].to_numpy(), minlength=len(mols)), out=off[1:])
    blocked = t["blocked"].to_numpy(bool)
    kind = t["kind"].to_numpy(np.uint8)
    per = np.diff(off)
    info = {"schema": SCHEMA, "signature": sig, "molecules": int(len(mols)), "decoys": int(len(t)), "with_any": int((per > 0).sum()),
            "per_molecule_median": float(np.median(per[per > 0])) if (per > 0).any() else 0.0,
            "unreadable": int((~ok).sum()), "same_formula": int(same.sum()), "same_graph_dropped": int(twin.sum()),
            "blocked": int(blocked.sum()),
            "kinds": {KINDS[k]: {"decoys": int((kind == k).sum()), "sim_median": round(float(t.loc[kind == k, "sim"].median()), 3) if (kind == k).any() else None}
                      for k in PUBCHEM_KINDS},
            "seconds": round(time.time() - start, 1)}
    for name, arr in (("hard_fp.npy", fps), ("hard_off.npy", off), ("hard_blocked.npy", blocked), ("hard_kind.npy", kind)):
        tmp = out / (name + ".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(out / name)
    (out / "hard.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def lines(info: dict) -> list[str]:
    k = info["kinds"]
    return [f"ZHARD {info['decoys']:,} hard decoys for {info['with_any']:,} of {info['molecules']:,} molecules (median {info['per_molecule_median']:.0f} "
            f"each): " + ", ".join(f"{name} {v['decoys']:,} (likeness {v['sim_median']})" for name, v in k.items()),
            f"ZHARD dropped: {info['same_graph_dropped']:,} with their molecule's formula and heavy-atom graph (tautomers), "
            f"{info['unreadable']:,} RDKit cannot read | hidden from a fold copy: {info['blocked']:,} | {info['seconds']:.0f} s"]


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neg", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    build(a.neg, a.folds, a.cache, a.out, a.procs)


if __name__ == "__main__":
    cli()
