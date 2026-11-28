"""An optional column from public weights: the spectrum a public simulator predicts for every known structure.

The simulator is GLACIER, of the research code ms-pred (Coley group, MIT), with the checkpoint its authors publish,
trained on MassSpecGym. It is not ours and not retrained by us: the organisers allow it, and it enters as a column
the lists can do without. casmi26.zero.pubsim predicts, under ms-pred's own Python; this module names the structures
and keeps the predictions as one store that the bench and the kernel read with numpy alone.

The public weights have seen the spectra of most panel molecules that public libraries measured (the gold ones are in
MassSpecGym). What the column is worth is therefore read on the molecules only Enveda measured, and on the board.

    python -m casmi26.zero.pub list --folds SPLIT [--coconut COCONUT] --out OUT [--limit N]
    python -m casmi26.zero.pub store --sim SIM --out OUT
list   OUT/structs.tsv: sid, key, smiles. One line per known structure, as casmi26.zero.lanes.known_table knows them
       (the training file's molecules drawn as their parents, and the COCONUT structures the file does not hold), one
       per InChIKey first block, in a fixed random order: a job that runs out of time has predicted a fair sample.
store  SIM is the folder of casmi26.zero.pubsim (chunk_s*.npz, shard*.json). OUT gets pub_keys.parquet (key, sid, in
       the order of the keys), pub_off.npy, pub_mz.npy, pub_it.npy (per structure and energy, the peaks) and
       pub.json. A structure without all its energies is not in the store. The log ends with the lines to read (ZPUB).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.spectra import Spectra, _offsets, _ranges
from casmi26.zero import lanes

SCHEMA = "zero-pub-1"
FILES = ("pub_keys.parquet", "pub_off.npy", "pub_mz.npy", "pub_it.npy", "pub.json")
_START = time.time()


def _log(message: str) -> None:
    print(f"[{time.time() - _START:7.1f}s] {message}", flush=True)


# ---- the structures to predict ----------------------------------------------------------------------
def list_structs(folds, coconut, out, limit: int = 0, seed: int = 0) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["smiles", "parent", "inchikey14", "mass"])
    s = s[s["parent"].notna() & np.isfinite(s["mass"].to_numpy(np.float64))]
    frame = pd.DataFrame({"key": lanes._keys(s["inchikey14"].to_numpy(dtype=object), s["smiles"].to_numpy(dtype=object)),
                          "smiles": s["parent"].to_numpy(dtype=object), "file": True})
    n_co = 0
    if coconut and Path(coconut).exists():
        co = pd.read_parquet(coconut, columns=["smiles", "key14", "mass"])
        co = co[~co["key14"].isin(set(s["inchikey14"])) & co["mass"].notna() & co["smiles"].notna()]
        n_co = len(co)
        frame = pd.concat([frame, pd.DataFrame({"key": lanes._keys(co["key14"].to_numpy(dtype=object), co["smiles"].to_numpy(dtype=object)),
                                                "smiles": co["smiles"].to_numpy(dtype=object), "file": False})], ignore_index=True)
    frame = frame[frame["smiles"].astype(str).str.len() > 0]
    frame = frame[~frame["smiles"].astype(str).str.contains(r"[\t\n\r]")]
    frame = frame.drop_duplicates("key", keep="first")
    frame = frame.iloc[np.random.default_rng(seed).permutation(len(frame))].reset_index(drop=True)
    if limit:
        frame = frame.iloc[:limit]
    frame.insert(0, "sid", np.arange(len(frame), dtype=np.int64))
    frame[["sid", "key", "smiles"]].to_csv(out / "structs.tsv", sep="\t", index=False)
    info = {"structures": int(len(frame)), "of_the_file": int(frame["file"].sum()), "of_coconut": int((~frame["file"]).sum()),
            "coconut_rows_outside_the_file": int(n_co), "seed": seed, "limit": int(limit)}
    (out / "structs.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"ZPUB structures to predict: {info['structures']:,} ({info['of_the_file']:,} of the training file, {info['of_coconut']:,} of COCONUT "
          "alone), one per InChIKey first block", flush=True)
    return info


def read_structs(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"sid": np.int64, "key": str, "smiles": str}, keep_default_na=False)


# ---- the predictions as one store ---------------------------------------------------------------------
def build_store(sim, out, structs=None) -> dict:
    sim, out = Path(sim), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = read_structs(structs if structs else out / "structs.tsv")
    shards = [json.loads(p.read_text()) for p in sorted(sim.glob("shard*.json"))]
    if not shards:
        raise SystemExit(f"ZPUB FAILED: no shard*.json in {sim}: the simulator did not end a run there (cluster/zero_pub.sh)")
    for name in ("energies", "adduct", "instrument", "tag"):
        if any(s[name] != shards[0][name] for s in shards):
            raise SystemExit(f"ZPUB FAILED: the shards of {sim} were not predicted alike ({name}: {[s[name] for s in shards]})")
    energies = [float(e) for e in shards[0]["energies"]]
    sid, ce, n, mz, it = [], [], [], [], []
    for p in sorted(sim.glob("chunk_s*_*.npz")):
        with np.load(p) as z:
            sid.append(z["sid"]); ce.append(z["ce"]); n.append(z["n"]); mz.append(z["mz"]); it.append(z["it"])
    if not sid:
        raise SystemExit(f"ZPUB FAILED: no chunk in {sim}")
    sid, ce, n = np.concatenate(sid), np.concatenate(ce), np.concatenate(n).astype(np.int64)
    mz, it = np.concatenate(mz), np.concatenate(it)
    start = _offsets(n)[:-1]
    grid = np.array(energies, np.float64)
    j = np.abs(ce.astype(np.float64)[:, None] - grid[None, :]).argmin(1)
    known = np.abs(ce - grid[j]) < 1e-3
    # one spectrum per structure and energy: the last one written
    row = np.arange(len(sid))
    order = np.lexsort((row, j, sid))
    order = order[known[order]]
    last = np.ones(len(order), bool)
    last[:-1] = (sid[order][1:] != sid[order][:-1]) | (j[order][1:] != j[order][:-1])
    order = order[last]
    whole = pd.Series(sid[order]).map(pd.Series(sid[order]).value_counts()).to_numpy() == len(grid)
    order = order[whole]                                      # [structures with every energy] x [energies], by sid then energy
    have = st[st["sid"].isin(sid[order])].sort_values("key", kind="stable").reset_index(drop=True)
    if not len(have):
        raise SystemExit(f"ZPUB FAILED: no structure of {sim} has all its {len(grid)} energies")
    first = pd.Series(np.arange(0, len(order), len(grid)), index=sid[order][::len(grid)])
    rows = order[(first.reindex(have["sid"]).to_numpy(np.int64)[:, None] + np.arange(len(grid))[None, :]).ravel()]
    gather = _ranges(start[rows], n[rows])
    off = _offsets(n[rows])
    np.save(out / "pub_off.npy", off)
    np.save(out / "pub_mz.npy", mz[gather].astype(np.float32))
    np.save(out / "pub_it.npy", it[gather].astype(np.float16))
    have[["key", "sid"]].to_parquet(out / "pub_keys.parquet", index=False)
    lens = n[rows]
    left = {}
    for s in shards:
        for k, v in s.get("left_out", {}).items():
            left[k] = left.get(k, 0) + int(v)
    info = {"schema": SCHEMA, "energies": energies, "adduct": shards[0]["adduct"], "instrument": shards[0]["instrument"],
            "tag": shards[0]["tag"], "structures_asked": int(len(st)), "structures": int(len(have)),
            "share": round(len(have) / max(len(st), 1), 4), "spectra": int(len(rows)), "peaks": int(lens.sum()),
            "peaks_median": float(np.median(lens)), "peaks_p90": float(np.percentile(lens, 90)), "empty": int((lens == 0).sum()),
            "left_out": left, "finished": bool(all(s["finished"] for s in shards)),
            "megabytes": round(sum((out / f).stat().st_size for f in FILES[:4]) / 1e6, 1),
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "pub.json").write_text(json.dumps(info, indent=1) + "\n")
    for text in lines(info):
        print(text, flush=True)
    return info


def lines(info: dict) -> list[str]:
    out = [f"ZPUB store: {info['structures']:,} of {info['structures_asked']:,} structures have their predicted spectra ({info['share']:.1%}), as "
           f"{info['adduct']} on {info['instrument']} at " + ", ".join(f"{e:g}" for e in info["energies"])
           + f"; {info['peaks_median']:.0f} peaks a spectrum (90th percentile {info['peaks_p90']:.0f}), {info['empty']:,} spectra without a peak; "
           f"{info['megabytes']:.0f} MB"]
    if any(info["left_out"].values()):
        out.append("ZPUB store, structures left out: " + ", ".join(f"{k} {v:,}" for k, v in info["left_out"].items() if v))
    if not info["finished"]:
        out.append("ZPUB store: THE LIST WAS NOT FINISHED (the store holds what was predicted): launch cluster/zero_pub.sh again, it goes on from there")
    out.append(f"ZPUB store made by: {info['tag']}")
    return out


class Simulated:
    """The store, read with numpy: the predicted spectra of the structures by their key."""

    def __init__(self, folder):
        folder = Path(folder)
        self.info = json.loads((folder / "pub.json").read_text())
        if self.info.get("schema") != SCHEMA:
            raise ValueError(f"{folder / 'pub.json'}: schema {self.info.get('schema')!r}, not {SCHEMA!r}")
        self.energies = np.array(self.info["energies"], np.float64)
        self.index = pd.Index(pd.read_parquet(folder / "pub_keys.parquet", columns=["key"])["key"].to_numpy(dtype=object))
        self.off = np.load(folder / "pub_off.npy")
        self.mz = np.load(folder / "pub_mz.npy", mmap_mode="r")
        self.it = np.load(folder / "pub_it.npy", mmap_mode="r")
        if len(self.off) != len(self.index) * len(self.energies) + 1:
            raise ValueError(f"{folder}: {len(self.off) - 1} spectra for {len(self.index)} structures at {len(self.energies)} energies")

    def __len__(self) -> int:
        return len(self.index)

    def where(self, keys) -> np.ndarray:
        """The place of every key in the store (-1: no predicted spectrum)."""
        return self.index.get_indexer(pd.Index(np.asarray(keys, dtype=object))).astype(np.int64)

    def spectra(self, places, energy: int) -> Spectra:
        """The raw predicted spectra of the structures at `places`, at the energy of that index."""
        rows = np.asarray(places, np.int64) * len(self.energies) + int(energy)
        lens = self.off[rows + 1] - self.off[rows]
        gather = _ranges(self.off[rows], lens)
        return Spectra(_offsets(lens), np.asarray(self.mz[gather], np.float32), np.asarray(self.it[gather], np.float32))

    def merged(self, places) -> Spectra:
        """The energies of every structure as one peak list (each energy's spectrum against its own strongest peak)."""
        places = np.asarray(places, np.int64)
        rows = (places[:, None] * len(self.energies) + np.arange(len(self.energies))[None, :]).ravel()
        lens = self.off[rows + 1] - self.off[rows]
        gather = _ranges(self.off[rows], lens)
        return Spectra(_offsets(lens.reshape(len(places), -1).sum(1)), np.asarray(self.mz[gather], np.float32),
                       np.asarray(self.it[gather], np.float32))


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--folds", required=True); p.add_argument("--coconut", default=None); p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("store")
    p.add_argument("--sim", required=True); p.add_argument("--out", required=True); p.add_argument("--structs", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        list_structs(a.folds, a.coconut, a.out, a.limit)
    else:
        build_store(a.sim, a.out, a.structs)


if __name__ == "__main__":
    cli()
