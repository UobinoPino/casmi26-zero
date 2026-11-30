"""The judge X: what a candidate's pieces say about a query, learnt from the training file.

casmi26.zero.frag gives every (candidate, peak) a code: the candidate's pieces do not explain the peak, or the peak is
the whole molecule, or a piece that one cleavage releases, or two. Its fixed columns weigh a peak by its intensity.
The judge learns the weights: a small transformer reads the query's spectra (the tokens of the encoder E) and gives
every peak four values, one per code; a candidate's score is the sum, over the peaks, of the value of its code there.

The model never sees a structure: no fingerprint, no source, only which peaks of the query a candidate's pieces
explain and how deep. What it learns is which peaks of a spectrum a true structure explains, and that holds on a
molecule nobody has measured. What it could learn by heart is tied to the spectra it trained on, so the bench reads the
copy that never met the panel. It is also cheap: one pass per query, then one sum per candidate.

  data   for every molecule with spectra: at most 24 of them (spread over its libraries), its structure as the file
         writes it, its hard negatives (casmi26.zero.mine), and the code of every (candidate, peak), two bits each
  train  groups of the molecule's own structure and 31 of its negatives; the loss is the cross-entropy of the softmax
         of the scores over the group, plus a small per-candidate term that keeps the score on one scale across
         queries. Two copies, as the encoder: `fold` never meets the panel nor its margin, as a query or as a
         negative, and keeps the checkpoint that ranks the margin's molecules best; `all` trains on everything for as
         many steps as `fold` chose: the model for Kaggle, with no offline number of its own
  score  Scorer: the values of a query's peaks from a checkpoint; casmi26.zero.frag (the bench) and
         casmi26.zero.infer (Kaggle) sum them over the codes they compute anyway
  rich   `data --rich` keeps, for every (candidate, peak), the sixteen bits of casmi26.zero.xrich instead of two: the
         class of the bond cut, the hydrogens moved, the ion, whether the other side of the cut is in the spectrum.
         A judge trained on such data gives every peak one value per word of every group, and a candidate's score is
         the sum over the peaks and the groups: the same model, the same cost, more to tell two candidates apart. The
         data say which judge is trained; a checkpoint says which codes it reads (Scorer.rich)
  shares `train --shares DIR` (on rich data) also reads, for every (candidate, peak), the byte casmi26.zero.xshare
         wrote: how much of the spectrum a simulator predicts for the candidate falls on that peak, and how much on no
         peak at all. The judge learns the comparison the simulator's cosine fixes by hand. The fold copy reads the
         bytes of the simulator's fold copy, the all copy those of its all copy; a checkpoint says which simulator it
         needs at its side (Scorer.shares)

    python -m casmi26.zero.judge data  --cache CACHE --folds SPLIT --neg MINE --out XDATA [--procs 28] [--limit N] [--rich]
    python -m casmi26.zero.judge train --cache CACHE --data XDATA --out OUT --copy fold|all [--minutes 20] [--steps N]
        [--shares SHARES]
CACHE is the encoder's data (casmi26.zero.encdata; any node's copy: the spectra are found by their row in the
training file). Writes OUT/judge_fold.pt and judge_fold.json, or judge_all.pt. Lines to read: ZJUDGE.
"""

from __future__ import annotations

import argparse
import copy as copylib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import frag, xrich
from casmi26.zero.encdata import ADDUCTS, INSTRUMENTS
from casmi26.zero.encoder import K_DRAW, K_PROB, Data

MAX_ROWS = 24                 # spectra of a molecule kept for training
_NO_CODES = np.zeros((1, 0), np.int64)   # a query collated without candidates
SCHEMA = "zero-judge-1"
N_CODES = frag.N_CODES
_S: dict = {}                 # what the workers of `build` read (set before the pool forks)


@dataclass
class Config:
    d: int = 256
    layers: int = 4
    heads: int = 4
    ff: int = 768
    dropout: float = 0.1
    n_freq: int = 48
    lam_lo: float = 0.02
    lam_hi: float = 2000.0
    max_tokens: int = 160
    max_spec: int = 8
    group: int = 32           # candidates of a query in a step, its own structure among them
    batch: int = 128
    lr: float = 5e-4
    wd: float = 0.01
    warmup: int = 300
    ema: float = 0.995
    bce_weight: float = 0.2
    rich: int = 0             # 1: the codes of casmi26.zero.xrich (set by the data the copy is trained on)
    shares: int = 0           # 1: a simulator's byte next to them (casmi26.zero.xshare; set by `train --shares`)


def log(message: str) -> None:
    print(f"[zjudge {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _offsets(counts) -> np.ndarray:
    off = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=off[1:])
    return off


# ---- two bits per code ----------------------------------------------------------------------------------
def pack(codes: np.ndarray) -> np.ndarray:
    """Codes 0..3 of any shape, four to a byte (row after row)."""
    flat = np.asarray(codes, np.uint8).ravel()
    flat = np.concatenate([flat, np.zeros((-len(flat)) % 4, np.uint8)]).reshape(-1, 4)
    return (flat[:, 0] | (flat[:, 1] << 2) | (flat[:, 2] << 4) | (flat[:, 3] << 6)).astype(np.uint8)


def unpack(buf: np.ndarray, n_cand: int, n_peaks: int) -> np.ndarray:
    b = np.asarray(buf, np.uint8)
    flat = np.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], 1).ravel()[: n_cand * n_peaks]
    return flat.reshape(n_cand, n_peaks)


def packed_size(n_cand, n_peaks):
    return (np.asarray(n_cand, np.int64) * np.asarray(n_peaks, np.int64) + 3) // 4


def total(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """[candidates] float32: a candidate's score from the values of the query's peaks (values [peaks, 4] and codes of
    two bits, or [peaks, xrich.N_VALUES] and rich codes, or [peaks, xrich.N_VALUES + xrich.S_VALUES] and rich codes
    joined with a simulator's bytes; codes [candidates, peaks])."""
    if values.shape[1] != N_CODES:
        return xrich.total(values, codes)
    if not codes.shape[1]:
        return np.zeros(len(codes), np.float32)
    return values[np.arange(codes.shape[1])[None, :], codes].sum(1).astype(np.float32)


# ---- the query's tokens, each with the place of its peak --------------------------------------------------
def tokens(data, rows: np.ndarray, starts: np.ndarray, cfg, rng=None) -> dict:
    """casmi26.zero.encoder.Data.tokens (the same draws in the same order), with `pk`: for every token, where its peak
    stands among the peaks of the molecule's spectra (starts: the place of each row's first peak)."""
    cap = max(4, (cfg.max_tokens - 1) // max(1, len(rows)))
    shift = 1.0 + (rng.normal(0.0, 2e-6) if rng is not None else 0.0)
    mzs, nls, its, ads, ens, ins, pks = [], [], [], [], [], [], []
    for r, first in zip(rows, starts):
        a, b = data.off[r], data.off[r + 1]
        mz = np.asarray(data.mz[a:b], np.float64)
        it = np.asarray(data.it[a:b], np.float32)
        pk = int(first) + np.arange(len(mz), dtype=np.int64)
        prec = data.row_prec[r] * shift
        limit = cap
        if rng is not None and len(mz):
            mz = mz * (shift + rng.normal(0.0, 1e-6, len(mz)))
            it = it * np.exp(rng.normal(0.0, 0.25, len(it))).astype(np.float32)
            if len(mz) > 4 and rng.random() < 0.5:
                keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
                keep[int(np.argmax(it))] = True
                mz, it, pk = mz[keep], it[keep], pk[keep]
            if len(mz) > 8 and rng.random() < 0.3:
                limit = min(cap, int(rng.integers(8, 65)))
            it = it / it.max()
        if len(mz) > limit:
            top = np.argpartition(-it, limit - 1)[:limit]
            mz, it, pk = mz[top], it[top], pk[top]
        n = len(mz)
        mzs.append(mz); nls.append(prec - mz); its.append(it); pks.append(pk)
        ads.append(np.full(n, data.row_adduct[r])); ens.append(np.full(n, data.row_energy[r], np.float32))
        ins.append(np.full(n, data.row_inst[r]))
    cat = np.concatenate
    known = data.row_known[rows]
    mass = np.median(data.row_mass[rows][known] if known.any() else data.row_mass[rows])
    return {"mz": cat(mzs), "nl": cat(nls), "it": cat(its), "ad": cat(ads), "en": cat(ens), "ins": cat(ins), "pk": cat(pks),
            "mass": float(mass * shift), "nspec": len(rows)}


def query_tokens(store, rows: np.ndarray, cfg) -> dict:
    """The tokens of a query as the bench and Kaggle ask it: its spectra in order, nothing drawn."""
    rows = np.asarray(rows, np.int64)
    return tokens(store, rows, _offsets(store.off[rows + 1] - store.off[rows])[:-1], cfg)


# ---- the data ---------------------------------------------------------------------------------------------
def pick_rows(data: Data, mol: int, max_rows: int, rng) -> np.ndarray:
    """The molecule's spectra kept for training: those with an adduct we can read when it has any (as the encoder
    draws them), at most max_rows, taken in turn from its libraries."""
    rows = data.rows_of(mol)
    known = data.row_known[rows]
    if known.any() and not known.all():
        rows = rows[known]
    if len(rows) > max_rows:
        rows = rows[rng.permutation(len(rows))]
        turn = pd.Series(np.arange(len(rows))).groupby(data.row_lib[rows]).cumcount().to_numpy()
        rows = rows[np.argsort(turn, kind="stable")[:max_rows]]
    return np.sort(rows)


def _build_one(i: int):
    try:
        return i, _block(i)
    except Exception as err:  # noqa: BLE001  (one molecule that breaks must not cost an hour of the others)
        return i, f"{type(err).__name__}: {err}"


def _block(i: int):
    s = _S
    data = s["data"]
    a, b = s["neg_off"][i], s["neg_off"][i + 1]
    smiles = [s["truth"][i], *s["neg_smiles"][a:b]]
    frs = [frag.pieces(x) for x in smiles]
    if not len(frs[0]):
        return None                                                 # its own structure cannot be cut: nothing to learn from
    keep = np.array([len(f) > 0 for f in frs], bool)
    rows = pick_rows(data, i, s["max_rows"], np.random.default_rng([s["seed"], i]))
    cut, spectra = [f for f, k in zip(frs, keep) if k], frag.spectra_of(data, rows)
    codes = xrich.query_codes(cut, spectra) if s["rich"] else frag.query_codes(cut, spectra)
    return {"rows": s["file_row"][rows], "row_peaks": (data.off[rows + 1] - data.off[rows]).astype(np.int32),
            "kind": np.r_[0, s["neg_kind"][a:b]].astype(np.uint8)[keep], "blocked": np.r_[False, s["neg_blocked"][a:b]][keep],
            "sim": np.r_[1.0, s["neg_sim"][a:b]].astype(np.float32)[keep],
            "codes": np.ascontiguousarray(codes, "<u2").view(np.uint8).ravel() if s["rich"] else pack(codes),
            "same": int((codes[1:] == codes[0]).all(1).sum()), "peaks": int(codes.shape[1])}


def candidates(data: Data, folds, neg) -> dict:
    """Every molecule's own structure and its negatives, as the data lay them: truth [molecules of the cache], and the
    negatives of molecule i at neg_off[i]:neg_off[i + 1] of neg_smiles, neg_kind, neg_blocked, neg_sim (by kind, the
    most alike first inside a kind). casmi26.zero.xshare reads the same candidates in the same order."""
    from casmi26.zero import mine

    names = data.mols["mol"].to_numpy(dtype=object)
    m = mine.molecules(folds)
    truth = pd.Series(m["smiles"], index=m["mol"]).reindex(names).to_numpy(dtype=object)
    ng = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles", "sim", "blocked"])
    at = pd.Series(np.arange(len(names)), index=names).reindex(ng["mol"]).to_numpy()
    ng = ng[np.isfinite(at)].assign(at=at[np.isfinite(at)].astype(np.int64)).sort_values(["at", "kind"], kind="stable")
    return {"names": names, "truth": truth, "neg_off": _offsets(np.bincount(ng["at"], minlength=len(names))),
            "neg_smiles": ng["smiles"].to_numpy(dtype=object), "neg_kind": ng["kind"].to_numpy(np.uint8),
            "neg_blocked": ng["blocked"].to_numpy(bool), "neg_sim": ng["sim"].to_numpy(np.float32)}


def build(cache, folds, neg, out, procs: int = 1, max_rows: int = MAX_ROWS, limit: int = 0, seed: int = 0, rich: bool = False) -> dict:
    from casmi26.zero import mine

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "x_meta.json").unlink(missing_ok=True)
    data = Data(cache)
    cand = candidates(data, folds, neg)
    names, truth = cand.pop("names"), cand["truth"]
    todo = np.flatnonzero((np.diff(data.mol_off) > 0) & pd.notna(truth) & (np.diff(cand["neg_off"]) > 0))
    if limit:
        todo = todo[:limit]
    _S.update(data=data, max_rows=max_rows, seed=seed, rich=bool(rich), **cand,
              file_row=pd.read_parquet(Path(cache) / "rows.parquet", columns=["file_row"])["file_row"].to_numpy(np.int64))
    log(f"{len(todo):,} molecules with spectra, a structure and negatives ({len(cand['neg_smiles']):,} negatives); at most {max_rows} spectra each; {procs} cores"
        + ("; the codes of casmi26.zero.xrich, sixteen bits a peak" if rich else ""))
    keep: dict = {k: [] for k in ("rows", "row_peaks", "kind", "blocked", "sim")}
    per = {k: [] for k in ("mol", "n_cand", "n_rows", "n_peaks", "same")}
    uncut, broken = 0, []

    def take(i, got):
        nonlocal uncut
        if got is None:
            uncut += 1
            return
        if isinstance(got, str):                                    # the molecule broke: left out and said
            broken.append(f"{names[i]}: {got}")
            return
        for k in keep:
            keep[k].append(got[k])
        codes.write(got["codes"].tobytes())
        per["mol"].append(names[i]); per["n_cand"].append(len(got["kind"])); per["n_rows"].append(len(got["rows"]))
        per["n_peaks"].append(got["peaks"]); per["same"].append(got["same"])

    try:
        with open(out / "x_codes.bin", "wb") as codes:
            if procs > 1 and len(todo) > 1:
                import multiprocessing as mp

                with mp.get_context("fork").Pool(procs) as pool:
                    for n, (i, got) in enumerate(pool.imap(_build_one, todo.tolist(), chunksize=16), 1):
                        take(i, got)
                        if n % 20000 == 0:
                            log(f"{n:,} of {len(todo):,} molecules")
            else:
                for i in todo.tolist():
                    take(*_build_one(i))
    finally:
        _S.clear()
    cat = np.concatenate
    for k, dtype in (("rows", np.int64), ("row_peaks", np.int32), ("kind", np.uint8), ("blocked", bool), ("sim", np.float32)):
        np.save(out / f"x_{k}.npy", cat(keep[k]).astype(dtype) if keep[k] else np.zeros(0, dtype))
    mols = pd.DataFrame(per)
    mols.to_parquet(out / "x_mols.parquet", index=False)
    kind = cat(keep["kind"]) if keep["kind"] else np.zeros(0, np.uint8)
    info = {"schema": SCHEMA, "molecules": int(len(mols)), "uncut": int(uncut), "broken": len(broken), "broken_first": broken[:3],
            "candidates": int(mols["n_cand"].sum()),
            "negatives": {name: int((kind == k).sum()) for k, name in mine.KINDS.items()},
            "blocked": int(cat(keep["blocked"]).sum()) if keep["blocked"] else 0,
            "spectra": int(mols["n_rows"].sum()), "peaks": int(mols["n_peaks"].sum()),
            "same_codes": round(float(mols["same"].sum() / max(1, (mols["n_cand"] - 1).sum())), 4),
            "bytes": int((out / "x_codes.bin").stat().st_size), "max_rows": max_rows, "seed": seed, "rich": int(bool(rich)),
            "tol_da": frag.TOL_DA, "depth": frag.DEPTH, "seconds": round(time.time() - start, 1)}
    print(f"ZJUDGE data{' (rich codes)' if rich else ''}: {info['molecules']:,} molecules ({info['uncut']:,} more whose own structure cannot be cut), {info['candidates']:,} "
          f"candidates, {info['spectra']:,} spectra, {info['peaks']:,} peaks; negatives " + ", ".join(f"{k} {v:,}" for k, v in info["negatives"].items())
          + f"; {info['blocked']:,} blocked for the fold copy; {info['same_codes']:.1%} of the negatives have the answer's codes on every peak; "
          f"{info['bytes'] / 1e6:.0f} MB; {info['seconds']:.0f} s", flush=True)
    if broken:
        print(f"ZJUDGE data warning: {len(broken):,} molecules broke and are left out; the first: " + " | ".join(broken[:3]), flush=True)
    if not len(mols) or len(broken) > 0.02 * len(todo):
        raise RuntimeError(f"the judge's data hold {len(mols):,} molecules and {len(broken):,} broke: not a set to train on")
    (out / "x_meta.json").write_text(json.dumps(info, indent=1) + "\n")       # written last: a folder with it is whole
    return info


SHARE_KEYS = ("molecules", "candidates", "peaks", "bytes", "seed", "max_rows")   # what a simulator's bytes must share with the data they go next to


class XData:
    """The folder `build` wrote, against a copy of the encoder's cache (the spectra are found by their row in the
    training file, so the cache may be another node's)."""

    def __init__(self, path, data: Data, shares=None, copy: str | None = None):
        """shares, copy: the folder casmi26.zero.xshare wrote for these data and the copy that reads it: `block` then
        gives the rich codes joined with the simulator's bytes (casmi26.zero.xrich.join)."""
        path = Path(path)
        self.info = json.loads((path / "x_meta.json").read_text())
        if self.info.get("schema") != SCHEMA:
            raise ValueError(f"{path} was written as {self.info.get('schema')}, this code reads {SCHEMA}")
        m = pd.read_parquet(path / "x_mols.parquet")
        index = {name: i for i, name in enumerate(data.mols["mol"])}
        self.mol = np.array([index.get(x, -1) for x in m["mol"]], np.int64)
        if (self.mol < 0).any():
            raise ValueError(f"{int((self.mol < 0).sum()):,} molecules of {path} are not in the cache {data.cache}: another split?")
        self.rich = bool(self.info.get("rich"))                      # sixteen bits a code (casmi26.zero.xrich), or two
        self.n_cand, self.n_peaks = m["n_cand"].to_numpy(np.int64), m["n_peaks"].to_numpy(np.int64)
        self.cand_off, self.row_off = _offsets(self.n_cand), _offsets(m["n_rows"].to_numpy(np.int64))
        self.code_off = _offsets(2 * self.n_cand * self.n_peaks if self.rich else packed_size(self.n_cand, self.n_peaks))
        self.kind, self.blocked = np.load(path / "x_kind.npy"), np.load(path / "x_blocked.npy")
        self.row_peaks = np.load(path / "x_row_peaks.npy")
        file_row = pd.read_parquet(Path(data.cache) / "rows.parquet", columns=["file_row"])["file_row"].to_numpy(np.int64)
        where = pd.Series(np.arange(len(file_row)), index=file_row).reindex(np.load(path / "x_rows.npy")).to_numpy()
        if not np.isfinite(where).all():
            raise ValueError(f"spectra of {path} are not in the cache {data.cache}")
        self.rows = where.astype(np.int64)
        if not np.array_equal(data.off[self.rows + 1] - data.off[self.rows], self.row_peaks):
            raise ValueError(f"the spectra of the cache {data.cache} are not cleaned as those {path} was built on")
        self.codes = np.memmap(path / "x_codes.bin", np.uint8, "r") if self.info["bytes"] else np.zeros(0, np.uint8)
        if len(self.codes) != self.code_off[-1]:
            raise ValueError(f"{path / 'x_codes.bin'} holds {len(self.codes):,} bytes, its index says {int(self.code_off[-1]):,}")
        self.shares, self.share_info = None, None
        if shares is not None:
            self.read_shares(shares, copy)

    def read_shares(self, folder, copy: str) -> None:
        """The simulator's bytes of one copy (casmi26.zero.xshare): one byte per (candidate, peak), laid as the codes."""
        folder = Path(folder)
        if not self.rich:
            raise ValueError(f"the simulator's bytes ({folder}) go next to rich codes, and these data were built without them (judge data --rich)")
        if not (folder / "x_share.json").exists():
            raise FileNotFoundError(f"no x_share.json in {folder}: python -m casmi26.zero.xshare writes it last (a folder without it is not whole)")
        info = json.loads((folder / "x_share.json").read_text())
        mine = {k: self.info.get(k) for k in SHARE_KEYS}
        if info.get("data") != mine:
            raise ValueError(f"{folder} was written for other data ({info.get('data')}) than these ({mine}): python -m casmi26.zero.xshare again")
        if info.get("limit"):
            raise ValueError(f"{folder} holds the first {info['limit']:,} molecules only (a timing of casmi26.zero.xshare): not bytes to train on")
        if (info.get("sim", {}).get(copy) or {}).get("copy") != copy:
            raise ValueError(f"the {copy} copy would read what the simulator's {(info.get('sim', {}).get(copy) or {}).get('copy')} copy predicted ({folder})")
        self.share_off = _offsets(self.n_cand * self.n_peaks)
        self.shares = np.memmap(folder / f"x_share_{copy}.bin", np.uint8, "r") if self.share_off[-1] else np.zeros(0, np.uint8)
        if len(self.shares) != self.share_off[-1]:
            raise ValueError(f"{folder / f'x_share_{copy}.bin'} holds {len(self.shares):,} bytes, the data say {int(self.share_off[-1]):,}")
        self.share_info = info

    def __len__(self) -> int:
        return len(self.mol)

    def block(self, k: int) -> tuple:
        """(rows of the cache, peaks per row, kind [C], blocked [C], codes [C, P]) of molecule k; candidate 0 is its own."""
        c0, c1 = self.cand_off[k], self.cand_off[k + 1]
        r0, r1 = self.row_off[k], self.row_off[k + 1]
        buf = self.codes[self.code_off[k] : self.code_off[k + 1]]
        if self.rich:
            codes = np.frombuffer(np.asarray(buf).tobytes(), "<u2").reshape(int(self.n_cand[k]), int(self.n_peaks[k]))
        else:
            codes = unpack(buf, int(self.n_cand[k]), int(self.n_peaks[k]))
        if self.shares is not None:                                  # the simulator's byte above the sixteen bits
            codes = xrich.join(codes, np.asarray(self.shares[self.share_off[k] : self.share_off[k + 1]]).reshape(codes.shape))
        return self.rows[r0:r1], self.row_peaks[r0:r1], self.kind[c0:c1], self.blocked[c0:c1], codes


# ---- training batches ---------------------------------------------------------------------------------------
def collate(samples: list[dict], group: int) -> dict:
    n, width = len(samples), max(1, max(len(s["mz"]) for s in samples))
    out = {"mz": np.zeros((n, width)), "nl": np.zeros((n, width)), "it": np.zeros((n, width), np.float32),
           "ad": np.zeros((n, width), np.int64), "en": np.full((n, width), -1.0, np.float32),
           "ins": np.zeros((n, width), np.int64), "mask": np.zeros((n, width), bool),
           "mass": np.array([s["mass"] for s in samples]), "nspec": np.array([s["nspec"] for s in samples], np.float32),
           "codes": np.zeros((n, group, width), np.int64), "cand": np.zeros((n, group), bool)}
    for i, s in enumerate(samples):
        m = len(s["mz"])
        for key in ("mz", "nl", "it", "ad", "en", "ins"):
            out[key][i, :m] = s[key]
        out["mask"][i, :m] = True
        c = s["codes"]
        out["codes"][i, : len(c), : c.shape[1]] = c
        out["cand"][i, : len(c)] = True
    return out


def draw_rows(data: Data, rows: np.ndarray, max_spec: int, rng) -> np.ndarray:
    """Positions in `rows` of a random query (casmi26.zero.encoder.Data.train_rows on the spectra kept): one library,
    drawn by the square root of its spectra, 1 to max_spec of them."""
    pos = np.arange(len(rows))
    libs, counts = np.unique(data.row_lib[rows], return_counts=True)
    if len(libs) > 1:
        w = np.sqrt(counts)
        pos = pos[data.row_lib[rows] == libs[rng.choice(len(libs), p=w / w.sum())]]
    k = min(len(pos), max_spec, int(rng.choice(K_DRAW, p=K_PROB)))
    return pos if k == len(pos) else np.sort(rng.choice(pos, k, replace=False))


def usable(xd: XData, data: Data, copy: str) -> np.ndarray:
    """The molecules of the data a copy trains on: with a negative it may see; for `fold`, trainable ones only."""
    free = np.add.reduceat((~xd.blocked if copy == "fold" else np.ones(len(xd.blocked), bool)).astype(np.int64), xd.cand_off[:-1]) if len(xd) else np.zeros(0)
    ok = free > 1                                                    # its own structure and one more
    return np.flatnonzero(ok & data.mol_trainable[xd.mol]) if copy == "fold" else np.flatnonzero(ok)


def make_stream(xd: XData, data: Data, cfg: Config, copy: str, seed: int):
    import torch

    class Stream(torch.utils.data.IterableDataset):
        def __init__(self):
            self.pool = usable(xd, data, copy)

        def sample(self, k: int, rng) -> dict:
            rows, row_peaks, _, blocked, codes = xd.block(k)
            pos = draw_rows(data, rows, cfg.max_spec, rng)
            s = tokens(data, rows[pos], _offsets(row_peaks)[:-1][pos], cfg, rng)
            neg = np.flatnonzero(~blocked[1:]) + 1 if copy == "fold" else np.arange(1, len(blocked))
            if len(neg) > cfg.group - 1:
                neg = rng.choice(neg, cfg.group - 1, replace=False)
            s["codes"] = codes[np.r_[0, neg]][:, s["pk"]]
            return s

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([seed, info.id if info else 0])
            b = cfg.batch
            while True:                                              # 8 batches drawn at once and cut by length: less padding
                samples = [self.sample(int(k), rng) for k in rng.choice(self.pool, 8 * b)]
                order = np.argsort([len(s["mz"]) for s in samples], kind="stable")
                cuts = [order[i : i + b] for i in range(0, len(order), b)]
                for j in rng.permutation(len(cuts)):
                    yield {k: torch.from_numpy(v) for k, v in collate([samples[i] for i in cuts[j]], cfg.group).items()}

    return Stream()


# ---- the model ----------------------------------------------------------------------------------------------
def build_model(cfg: Config):
    import torch
    from torch import nn

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            d, f = cfg.d, 2 * cfg.n_freq
            lam = torch.logspace(math.log10(cfg.lam_lo), math.log10(cfg.lam_hi), cfg.n_freq, dtype=torch.float64)
            self.register_buffer("freq", 2 * math.pi / lam)
            self.peak = nn.Linear(2 * f + 2, d)                      # the input of the encoder E, layer for layer
            self.adduct = nn.Embedding(len(ADDUCTS), d)
            self.inst = nn.Embedding(len(INSTRUMENTS), d)
            self.energy = nn.Linear(3, d)
            self.first = nn.Linear(f + 1, d)
            self.cls = nn.Parameter(torch.zeros(d))
            self.norm_in = nn.LayerNorm(d)
            layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, activation="gelu", batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.value = nn.Linear(d, xrich.n_values(bool(cfg.shares)) if cfg.rich else N_CODES)   # of a peak, per code (per word of every group)
            nn.init.zeros_(self.value.weight)
            nn.init.zeros_(self.value.bias)
            self.log_scale = nn.Parameter(torch.zeros(()))           # of the per-candidate term: sigmoid(scale * score + bias)
            self.bias = nn.Parameter(torch.zeros(()))

        def sinus(self, x):
            phase = x.double().unsqueeze(-1) * self.freq
            return torch.cat([phase.sin(), phase.cos()], -1).float()

        def values(self, mz, nl, it, ad, en, ins, mask, mass, nspec):
            """[B, T, 4]: what each peak is worth under each code; 0 where there is no peak. A judge of rich codes:
            [B, T, xrich.N_VALUES], one value per word of every group."""
            it = it.float().clamp(min=0)
            known = (en >= 0).float()
            e = torch.log1p(en.float().clamp(min=0)) / 5
            x = self.peak(torch.cat([self.sinus(mz), self.sinus(nl), it.sqrt().unsqueeze(-1),
                                     (torch.log10(it + 1e-3) / 3 + 1).unsqueeze(-1)], -1))
            x = x + self.adduct(ad) + self.inst(ins) + self.energy(torch.stack([known, e * known, e * e * known], -1))
            first = self.first(torch.cat([self.sinus(mass), (nspec.float() / 8).unsqueeze(-1)], -1)) + self.cls
            x = self.norm_in(torch.cat([first.unsqueeze(1), x], 1))
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
            h = self.norm(self.body(x, src_key_padding_mask=pad)[:, 1:])
            return self.value(h).float() * mask.unsqueeze(-1)

        def forward(self, mz, nl, it, ad, en, ins, mask, mass, nspec, codes):
            """[B, G]: the score of every candidate (codes [B, G, T])."""
            v = self.values(mz, nl, it, ad, en, ins, mask, mass, nspec)
            v = v.unsqueeze(1).expand(-1, codes.shape[1], -1, -1)
            if not cfg.rich:
                return torch.gather(v, 3, codes.unsqueeze(-1)).squeeze(-1).sum(-1)
            out, at = 0.0, 0
            for _, first, bits, size in xrich.groups(bool(cfg.shares)):   # the value of the code's word in every group
                out = out + torch.gather(v, 3, (((codes >> first) & ((1 << bits) - 1)) + at).unsqueeze(-1)).squeeze(-1)
                at += size
            return out.sum(-1)

    return Judge()


def run_model(model, b: dict):
    return model(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"], b["codes"])


def losses(model, b: dict, cfg: Config, amp: bool):
    import torch
    from torch.nn import functional as F

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        s = run_model(model, b)
    s = s.float()
    cand = b["cand"]
    ce = F.cross_entropy(s.masked_fill(~cand, -1e4), torch.zeros(len(s), dtype=torch.long, device=s.device))
    target = torch.zeros_like(s)
    target[:, 0] = 1.0
    bce = (F.binary_cross_entropy_with_logits(model.log_scale.exp() * s + model.bias, target, reduction="none") * cand).sum() / cand.sum()
    first = ((s.masked_fill(~cand, -1e4).argmax(1) == 0) & (cand.sum(1) > 1)).float().sum() / (cand.sum(1) > 1).float().sum().clamp(min=1)
    return ce + cfg.bce_weight * bce, {"ce": float(ce.detach()), "bce": float(bce.detach()), "first": float(first)}


# ---- what a copy is worth on molecules it did not train on --------------------------------------------------
def hand_made(data, rows: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """casmi26.zero.frag's frag_pars from stored codes: the yardstick the judge must beat."""
    it = np.concatenate([np.asarray(data.it[data.off[r] : data.off[r + 1]], np.float64) for r in rows]) if len(rows) else np.zeros(0)
    return (frag.WEIGHT[np.asarray(codes) & 3] * it).sum(1) / max(it.sum(), 1e-12)    # rich codes keep frag's in their first two bits


def _standing(score: np.ndarray) -> tuple[float, float]:
    """(reciprocal rank, share of the first place) of candidate 0, ties sharing their places."""
    better, tied = int((score[1:] > score[0]).sum()), int((score[1:] == score[0]).sum())
    return float(np.mean(1.0 / (better + 1 + np.arange(tied + 1)))), (1.0 / (tied + 1) if better == 0 else 0.0)


def evaluate(model, xd: XData, data: Data, which: np.ndarray, cfg: Config, dev, amp: bool, batch: int = 256) -> dict:
    """The model on the molecules `which` (positions in the data): each asked with the spectra of its largest library
    kept (at most max_spec), against all its negatives a fold copy may see."""
    import torch

    from casmi26.zero import mine

    model.eval()
    got = {"rr": [], "first": [], "rr_hand": [], "first_hand": []}
    wins = {name: [[], []] for name in mine.KINDS.values()}
    blocks = []
    for k in which:
        rows, row_peaks, kind, blocked, codes = xd.block(int(k))
        libs, counts = np.unique(data.row_lib[rows], return_counts=True)
        pos = np.flatnonzero(data.row_lib[rows] == libs[np.argmax(counts)])[: cfg.max_spec]
        keep = np.r_[True, ~blocked[1:]]
        if keep.sum() < 2:
            continue
        s = tokens(data, rows[pos], _offsets(row_peaks)[:-1][pos], cfg)
        peaks = np.concatenate([np.arange(a, a + n) for a, n in zip(_offsets(row_peaks)[:-1][pos], row_peaks[pos])])
        blocks.append((s, codes[keep], kind[keep], hand_made(data, rows[pos], codes[keep][:, peaks])))
    with torch.no_grad():
        for i in range(0, len(blocks), batch):
            part = blocks[i : i + batch]
            b = {k: torch.from_numpy(v).to(dev) for k, v in collate([{**s, "codes": _NO_CODES} for s, *_ in part], 1).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                v = model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"])
            v = v.float().cpu().numpy()
            for j, (s, codes, kind, hand) in enumerate(part):
                score = total(v[j, : len(s["pk"])], codes[:, s["pk"]])
                for name, x in (("", score), ("_hand", hand)):
                    rr, first = _standing(x)
                    got[f"rr{name}"].append(rr); got[f"first{name}"].append(first)
                for code, name in mine.KINDS.items():
                    sel = kind == code
                    if sel.any():
                        for slot, x in enumerate((score, hand)):
                            wins[name][slot].append(float(np.mean((x[0] > x[sel]) + 0.5 * (x[0] == x[sel]))))
    model.train()
    out = {"molecules": len(got["rr"]), "mrr": float(np.mean(got["rr"])) if got["rr"] else 0.0,
           "first": float(np.mean(got["first"])) if got["rr"] else 0.0,
           "mrr_hand": float(np.mean(got["rr_hand"])) if got["rr"] else 0.0, "first_hand": float(np.mean(got["first_hand"])) if got["rr"] else 0.0,
           "beats": {name: {"judge": round(float(np.mean(w[0])), 4), "hand": round(float(np.mean(w[1])), 4), "molecules": len(w[0])}
                     for name, w in wins.items() if w[0]}}
    return out


def eval_line(tag: str, r: dict) -> str:
    return (f"ZJUDGE {tag}: {r['molecules']:,} molecules | the answer first {r['first']:.1%} (intensity weights: {r['first_hand']:.1%}), "
            f"MRR {r['mrr']:.4f} ({r['mrr_hand']:.4f}) | it beats a negative, by kind: "
            + ", ".join(f"{name} {d['judge']:.1%} ({d['hand']:.1%})" for name, d in r["beats"].items()))


# ---- training -----------------------------------------------------------------------------------------------
def train(cache, xdata, out, copy: str = "fold", minutes: float = 20.0, steps: int = 0, workers: int = 8, seed: int = 0,
          cfg: Config | None = None, device: str | None = None, eval_minutes: float = 2.0, select: int = 2000, log_every: int = 200,
          shares=None) -> dict:
    """shares: the folder of casmi26.zero.xshare for these data: the copy reads its simulator's bytes as well."""
    import torch

    if copy not in ("fold", "all"):
        raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
    cfg = cfg or Config()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if copy == "all" and not steps and (out / "judge_fold.json").exists():       # as many steps as the fold copy chose
        steps = int(json.loads((out / "judge_fold.json").read_text())["best"]["step"])
        log(f"copy all: {steps:,} steps, the fold copy's choice")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    data = Data(cache)
    xd = XData(xdata, data, shares, copy)
    if bool(cfg.rich) != xd.rich or bool(cfg.shares) != (xd.shares is not None):   # the data say which codes the copy reads
        cfg = replace(cfg, rich=int(xd.rich), shares=int(xd.shares is not None))
    if copy == "all" and (out / "judge_fold.json").exists():         # the two copies of a judge read the same things
        was = json.loads((out / "judge_fold.json").read_text()).get("cfg", {})
        if (int(was.get("rich", 0)), int(was.get("shares", 0))) != (cfg.rich, cfg.shares):
            raise ValueError(f"the fold copy in {out} reads rich={was.get('rich', 0)}, shares={was.get('shares', 0)} and this all copy would read "
                             f"rich={cfg.rich}, shares={cfg.shares}: the same data and --shares for both")
    stream = make_stream(xd, data, cfg, copy, seed)
    if not len(stream.pool):
        raise RuntimeError(f"no molecule of {xdata} to train the {copy} copy on")
    role = data.mol_role[xd.mol]
    if copy == "fold" and not set(role[stream.pool]) <= {"train"}:
        raise RuntimeError(f"the fold copy would see molecules with roles {sorted(set(role[stream.pool]))}")
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero(role == "margin")
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False)) if copy == "fold" and len(margin) else np.zeros(0, np.int64)
    log(f"copy {copy} on {dev}: {len(stream.pool):,} molecules to train on of {len(xd):,}; selection {len(sel):,} margin molecules")
    model = build_model(cfg).to(dev)
    ema = copylib.deepcopy(model).requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.wd}, {"params": plain, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.98),
                            fused=amp)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                                         multiprocessing_context="fork" if workers else None, pin_memory=amp)
    params = sum(p.numel() for p in model.parameters())
    log(f"{params / 1e6:.2f}M parameters, batch {cfg.batch}, groups of {cfg.group}, {minutes:g} minutes" + (f" or {steps:,} steps" if steps else "")
        + (f"; rich codes: {xrich.n_values(bool(cfg.shares))} values a peak" if cfg.rich else "")
        + (f"; with what the simulator {xd.share_info['sim'].get('name')} predicts on every peak ({copy} copy, step {xd.share_info['sim'][copy].get('step')})"
           if cfg.shares else "")
        + ("; a cross-fit: the bytes it learns from were written by the halves " + " and ".join(xd.share_info["sim"][copy]["halves"])
           + ", each molecule by the one that never saw it" if cfg.shares and xd.share_info["sim"][copy].get("halves") else ""))
    reads = {"name": xd.share_info["sim"].get("name"), "cut": xd.share_info["sim"].get("cut"), **xd.share_info["sim"][copy]} if cfg.shares else None
    meta = {k: data.meta[k] for k in ("libs", "adducts", "instruments", "clean") if k in data.meta}
    t0 = time.time()
    step, last_log, last_eval, curve, best = 0, t0, t0, [], {"score": -1.0, "step": 0}
    agg: dict = {}
    model.train()

    def state() -> dict:
        return {"schema": SCHEMA, "model": ema.state_dict(), "cfg": asdict(cfg), "step": step, "copy": copy, "seed": seed,
                "minutes": (time.time() - t0) / 60, "meta": meta, "frag": {"tol_da": frag.TOL_DA, "depth": frag.DEPTH},
                **({"shares": reads} if reads else {})}                # the simulator whose bytes it was trained on

    def save(path: Path) -> None:                                    # whole or not at all, also when the job is cut
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state(), tmp)
        tmp.replace(path)

    def check(tag: str) -> None:
        nonlocal best
        if copy == "all":
            return
        r = evaluate(ema, xd, data, sel, cfg, dev, amp) if len(sel) else {"molecules": 0}
        point = {"step": step, "minutes": round((time.time() - t0) / 60, 2), "score": r.get("mrr", float(step)), **{k: r.get(k) for k in ("first", "mrr_hand", "first_hand")}}
        curve.append(point)
        if point["score"] > best["score"]:
            best = {"score": point["score"], "step": step, "eval": r}
            save(out / "judge_fold.pt")
        if r["molecules"]:
            log(eval_line(f"{tag}, step {step:,}", r)[7:] + f" | best MRR {best['score']:.4f} at step {best['step']:,}")

    for batch in loader:
        elapsed = time.time() - t0
        if (steps and step >= steps) or (not steps and elapsed >= minutes * 60.0):
            break
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        lr = cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        loss, parts = losses(model, b, cfg, amp)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is not a number at step {step}: {parts}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            w = min(cfg.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - w)
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + v
        agg["n"] = agg.get("n", 0) + 1
        now = time.time()
        if step % log_every == 0 or now - last_log > 120:
            n = max(1, agg.pop("n"))
            log(f"step {step:,} | {elapsed / 60:.1f} min | {step / max(elapsed, 1e-9):.1f} steps/s | " + ", ".join(f"{k} {v / n:.4f}" for k, v in agg.items()))
            agg, last_log = {}, now
        if now - last_eval > eval_minutes * 60.0:
            check("check")
            last_eval = time.time()
    check("end")
    res = {"copy": copy, "steps": step, "minutes": round((time.time() - t0) / 60, 2), "params": params, "cfg": asdict(cfg), "trained_on": int(len(stream.pool)),
           "seed": seed, "data": xd.info, **({"shares": reads} if reads else {})}
    if copy == "all":
        save(out / "judge_all.pt")
        print(f"ZJUDGE copy all: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes: judge_all.pt (the model for Kaggle, "
              f"no offline number of its own)", flush=True)
    else:
        res.update(best=best, curve=curve)
        (out / "judge_fold.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"ZJUDGE copy fold: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes; kept step {best['step']:,}", flush=True)
        if best.get("eval", {}).get("molecules"):
            print(eval_line("the margin, the step kept", best["eval"]), flush=True)
    return res


# ---- a checkpoint at work -----------------------------------------------------------------------------------
class Scorer:
    """The values of a query's peaks from a checkpoint, and the sum over a candidate's codes."""

    def __init__(self, ckpt, device: str | None = None):
        import torch

        self.dev = torch.device(device or "cpu")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("schema") != SCHEMA:
            raise ValueError(f"{ckpt} was written as {state.get('schema')}, this code reads {SCHEMA}")
        made = state.get("frag") or {}
        if made.get("tol_da") != frag.TOL_DA or made.get("depth") != frag.DEPTH:
            raise ValueError(f"{ckpt} was trained on codes cut as {made}, casmi26.zero.frag now cuts with {frag.TOL_DA} Da, depth {frag.DEPTH}")
        self.cfg = Config(**state["cfg"])
        self.rich = bool(self.cfg.rich)                              # the codes the candidates must come with (casmi26.zero.xrich)
        self.shares = state.get("shares") if self.cfg.shares else None   # the simulator whose bytes they must be joined with: its name, cut, copy and step
        if self.cfg.shares and not self.shares:
            raise ValueError(f"{ckpt} reads a simulator's bytes and does not say which simulator's")
        self.n_values = xrich.n_values(bool(self.cfg.shares)) if self.rich else N_CODES
        self.model = build_model(self.cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.dev).eval()
        self.note = {"copy": state.get("copy"), "step": state.get("step"), **({"rich": 1} if self.rich else {}),
                     **({"shares": self.shares.get("name"), "shares_step": self.shares.get("step")} if self.shares else {})}

    def values(self, store, queries: list, batch: int = 64) -> list:
        """For every query (rows of `store`, a casmi26.zero.encoder.Data or a casmi26.zero.infer.Store): [peaks of its
        spectra in order, 4] (a judge of rich codes: xrich.N_VALUES). A peak the tokens leave out is worth nothing under
        any code."""
        import torch

        queries = [np.asarray(q, np.int64) for q in queries]
        toks = [query_tokens(store, q, self.cfg) if len(q) else None for q in queries]
        out = [np.zeros((int((store.off[q + 1] - store.off[q]).sum()) if len(q) else 0, self.n_values), np.float32) for q in queries]
        order = sorted((i for i, t in enumerate(toks) if t is not None and len(t["mz"])), key=lambda i: len(toks[i]["mz"]))
        with torch.no_grad():
            for a in range(0, len(order), batch):
                ids = order[a : a + batch]
                b = {k: torch.from_numpy(v).to(self.dev) for k, v in collate([{**toks[i], "codes": _NO_CODES} for i in ids], 1).items()}
                v = self.model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"]).float().cpu().numpy()
                for j, i in enumerate(ids):
                    out[i][toks[i]["pk"]] = v[j, : len(toks[i]["pk"])]
        return out

    @staticmethod
    def score(codes: np.ndarray, values: np.ndarray) -> np.ndarray:
        """[candidates]: the sum over the peaks of the value of each candidate's code (codes [candidates, peaks]; rich
        codes for the values of a judge that reads them, joined with the simulator's bytes for one that reads those)."""
        return total(values, codes)


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--cache", required=True); d.add_argument("--folds", required=True); d.add_argument("--neg", required=True)
    d.add_argument("--out", required=True); d.add_argument("--procs", type=int, default=1); d.add_argument("--limit", type=int, default=0)
    d.add_argument("--max-rows", type=int, default=MAX_ROWS)
    d.add_argument("--rich", action="store_true", help="the codes of casmi26.zero.xrich: the judge trained on these data reads them")
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--copy", choices=("fold", "all"), default="fold"); t.add_argument("--minutes", type=float, default=20.0)
    t.add_argument("--steps", type=int, default=0); t.add_argument("--workers", type=int, default=8); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-minutes", type=float, default=2.0); t.add_argument("--select", type=int, default=2000); t.add_argument("--device", default=None)
    t.add_argument("--shares", default=None, help="the folder of casmi26.zero.xshare for these data: the judge reads the simulator's bytes too")
    for name, kind in (("d", int), ("layers", int), ("heads", int), ("ff", int), ("batch", int), ("group", int), ("lr", float), ("max-tokens", int)):
        t.add_argument(f"--{name}", type=kind, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "data":
        build(a.cache, a.folds, a.neg, a.out, a.procs, a.max_rows, a.limit, rich=a.rich)
    else:
        over = {k: getattr(a, k) for k in ("d", "layers", "heads", "ff", "batch", "group", "lr", "max_tokens") if getattr(a, k) is not None}
        train(a.cache, a.data, a.out, a.copy, a.minutes, a.steps, a.workers, a.seed, Config(**over), a.device, a.eval_minutes, a.select,
              shares=a.shares)


if __name__ == "__main__":
    cli()
