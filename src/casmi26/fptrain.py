"""Train the spectrum -> fingerprint model (fpmodel.py). Needs torch; a GPU makes it practical.

Run it as the Kaggle notebook kaggle/train-fp (GPU, ~1-3 h), or locally with a GPU:

    uv run --with torch casmi26-train-fp --data data --database ~/casmi-db/coconut.parquet \
        --out models/fp_model.npz

Recipe (after the public "Analog Propagation" notebook, Apache-2.0, which documents why each part
is there):
  * inputs: up to --per-struct spectra per training structure (test instrument first), prepped
    as in fpmodel.prep; 50% of training inputs are 2-4 same-polarity spectra of one structure
    merged into one peak list, because test molecules come with several spectra;
  * augmentation: peak dropout, intensity jitter and +-5 ppm m/z noise (the model memorises the
    ~275k training structures fast otherwise);
  * loss: per-bit cross-entropy plus a ranking loss: each spectrum scored (f . z) against 63 decoy
    structures from the same +-10 ppm window of training structures and COCONUT, the competitors
    it meets at inference;
  * the checkpoint with the best held-out ranking is kept, not the last one (held-out quality
    peaks and then decays while the training loss keeps falling).

Structures with spectra in --holdout-lib (default enveda-np-examples, the validation molecules)
are left out entirely, so casmi26-validate stays honest with this model. With --fold k (of
--folds K) the evaluation pool (casmi26.folds: the gold library plus silver_keys.txt) is split
instead: fold k is left out and the rest of the pool is trained on, so `casmi26-validate --oof`
can score every pool molecule with the encoder that never saw it.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import paths
from casmi26.analog import FP_BITS
from casmi26.data import (
    TRAIN,
    TRAIN_META,
    _map_values,
    collision_energy,
    load_meta,
    load_peaks,
    normalise_adduct,
    polarity,
)
from casmi26.fpmodel import (
    DM_RES,
    INSTRUMENTS,
    MAX_PEAKS,
    N2_MASS,
    instrument_index,
    merge,
    prep,
    save_weights,
    sin_frequencies,
)
from casmi26.spectra import _ranges
from casmi26.structures import Structures

HOLDOUT_LIB = "enveda-np-examples"


# ---- dataset ------------------------------------------------------------------------------------
ELEMENTS = ("C", "H", "N", "O", "P", "S", "X", "rings")  # auxiliary targets (X: halogens)


def element_counts(smiles) -> np.ndarray:
    """Counts of C, H, N, O, P, S, halogens and rings (zeros if the SMILES does not parse)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out = np.zeros(len(ELEMENTS), np.float32)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return out
    index = {e: i for i, e in enumerate(ELEMENTS)}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        key = "X" if sym in ("F", "Cl", "Br", "I") else sym
        if key in index:
            out[index[key]] += 1
        out[1] += atom.GetTotalNumHs()
    out[index["rings"]] = rdMolDescriptors.CalcNumRings(mol)
    return out


def _fingerprints(smiles: list) -> tuple[np.ndarray, np.ndarray]:
    from casmi26.analog import FP_BITS, fingerprint

    out = np.zeros((len(smiles), (FP_BITS + 7) // 8 + 1), np.uint8)  # last column: valid flag
    counts = np.zeros((len(smiles), len(ELEMENTS)), np.float32)
    for i, s in enumerate(smiles):
        fp = fingerprint(s) if isinstance(s, str) else None
        if fp is not None:
            out[i, :-1], out[i, -1] = fp, 1
            counts[i] = element_counts(s)
    return out, counts


def fingerprint_matrix(
    smiles, workers: int | None = None, log=print
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(packed fingerprints, valid, element counts) for many SMILES, on all cores."""
    smiles = list(smiles)
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    workers = workers or os.cpu_count() or 1
    parts = []
    if workers > 1 and len(chunks) > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            for i, part in enumerate(pool.imap(_fingerprints, chunks)):
                parts.append(part)
                if (i + 1) % 50 == 0:
                    log(f"fingerprints: {(i + 1) * 2000:,} / {len(smiles):,}")
    else:
        parts = [_fingerprints(c) for c in chunks]
    full = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 1), np.uint8)
    counts = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, len(ELEMENTS)))
    return full[:, :-1], full[:, -1].astype(bool), counts


def build_dataset(
    train_path,
    out,
    database=None,
    holdout_lib: str | None = HOLDOUT_LIB,
    per_struct: int = 8,
    prefer_instrument: str = "timsTOF",
    val_frac: float = 0.03,
    n_adducts: int = 30,
    seed: int = 0,
    workers: int | None = None,
    log=print,
    holdout_keys: set[str] | None = None,
    fold: int | None = None,
    folds: int = 4,
) -> Path:
    """Training spectra, their structures' fingerprints and a decoy pool, as one .npz file.
    holdout_keys: structures (InChIKey first blocks) kept out as well, e.g. the C2P set.
    fold: leave out that fold of the evaluation pool (casmi26.folds) instead of a library."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    meta = load_meta(train_path, TRAIN_META)
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy() if "ingest_lib" in meta else None
    rows = np.flatnonzero(s.row_struct >= 0)
    rows = rows[np.isfinite(s.mass[s.row_struct[rows]])]
    holdout = np.zeros(0, np.int64)
    fold_info: dict = {}
    if fold is not None:
        from casmi26.folds import fold_of, pool_hash, pool_structures, silver_keys

        silver = silver_keys()
        pool = pool_structures(s, lib, silver)
        keys = s.key14[pool].astype(str)
        holdout = pool[np.array([fold_of(k, folds) == fold for k in keys], bool)]
        fold_info = {"fold": int(fold), "folds": int(folds), "eval_pool": len(pool),
                     "silver": len(silver), "pool_hash": pool_hash(keys)}  # fmt: skip
        log(f"fold {fold} of {folds}: evaluation pool {len(pool):,} structures ({len(silver):,} "
            f"silver keys), {len(holdout):,} held out")  # fmt: skip
        holdout_lib = None
    elif holdout_lib and lib is not None:
        holdout = np.unique(s.row_struct[rows[lib[rows] == holdout_lib]])
    if holdout_keys:
        by_key = np.flatnonzero(np.isin(s.key14.astype(str), list(holdout_keys)))
        holdout = np.union1d(holdout, by_key)
    rows = rows[~np.isin(s.row_struct[rows], holdout)]
    what = f"fold {fold} of the evaluation pool" if fold is not None else holdout_lib
    log(f"{len(rows):,} training spectra; {len(holdout)} structures held out ({what}"
        + (f" + {len(holdout_keys)} listed keys" if holdout_keys else "") + ")")  # fmt: skip

    inst = np.zeros(len(meta), np.int8) + INSTRUMENTS.index("other")
    if "instrument_type" in meta:
        inst = _map_values(meta["instrument_type"], instrument_index).astype(np.int8)
    wanted = instrument_index(prefer_instrument)
    pick = pd.DataFrame(
        {
            "row": rows,
            "s": s.row_struct[rows],
            "m": inst[rows] == wanted,
            "r": rng.random(len(rows)),
        }
    )
    pick = pick.sort_values(["s", "m", "r"], ascending=[True, False, True])
    rows = np.sort(pick.groupby("s", sort=False).head(per_struct)["row"].to_numpy())
    structs = s.row_struct[rows]
    log(f"{len(rows):,} spectra chosen (<= {per_struct} per structure)")

    # Decoy pool: training structures, plus database entries not already among them.
    train_structs = np.unique(structs)
    pool_smiles = list(s.smiles[train_structs])
    pool_mass = list(s.mass[train_structs])
    pool_key = list(s.key14[train_structs])
    if database is not None and database.key14 is not None:
        known = set(s.key14[np.isfinite(s.mass)])  # includes the held-out structures
        extra = np.array([k is not None and k not in known for k in database.key14])
        extra &= np.isfinite(database.mass)
        _, first = np.unique(database.key14[extra].astype(str), return_index=True)
        idx = np.flatnonzero(extra)[first]
        pool_smiles += list(database.smiles[idx])
        pool_mass += list(database.mass[idx])
        pool_key += list(database.key14[idx])
        log(
            f"decoy pool: {len(train_structs):,} training structures + {len(idx):,} from the database"
        )
    elif database is not None:
        log("database has no key14 column: decoys from training structures only")
    fp, ok, elem = fingerprint_matrix(pool_smiles, workers, log)
    pool_mass = np.asarray(pool_mass, np.float64)
    order = np.flatnonzero(ok)[np.argsort(pool_mass[ok], kind="stable")]
    pool_of = np.full(len(pool_smiles), -1, np.int64)
    pool_of[order] = np.arange(len(order))
    struct_pool = np.full(len(s), -1, np.int64)
    struct_pool[train_structs] = pool_of[: len(train_structs)]
    keep = struct_pool[structs] >= 0
    rows, structs = rows[keep], structs[keep]
    log(f"fingerprints: {int(ok.sum()):,} valid of {len(ok):,}")

    precursor = meta["precursor_mz"].to_numpy(np.float64)
    spectra = load_peaks(train_path, rows, precursor[rows], process=prep)
    ce = collision_energy(train_path, rows)
    log(f"collision energy known for {np.isfinite(ce).mean():.0%} of spectra")
    adducts = _map_values(meta["adduct"], normalise_adduct)[rows].astype(str)
    counts = pd.Series(adducts).value_counts()
    vocab = [a for a in counts.index[: n_adducts - 1] if counts[a] >= 20] + ["<other>"]
    index = {a: i for i, a in enumerate(vocab)}
    val_structs = rng.random(len(s)) < val_frac
    np.savez(
        out,
        off=spectra.offsets,
        mz=spectra.mz.astype(np.float32),
        it=spectra.intensity.astype(np.float16),
        prec=precursor[rows].astype(np.float32),
        ce=ce.astype(np.float32),
        adduct=np.array([index.get(a, len(vocab) - 1) for a in adducts], np.int16),
        inst=inst[rows],
        pol=polarity(meta)[rows].astype(np.int8),
        pool_idx=struct_pool[structs].astype(np.int32),
        is_val=val_structs[structs],
        pool_fp=fp[order],
        pool_mass=pool_mass[order],
        pool_elem=np.log1p(elem[order]).astype(np.float16),
        config=np.array(
            json.dumps(
                {
                    "adducts": vocab,
                    "nbits": FP_BITS,
                    "holdout_lib": holdout_lib,
                    "holdout_keys": len(holdout_keys or ()),
                    "holdout_structures": len(holdout),
                    **fold_info,
                    "per_struct": per_struct,
                    "spectra": len(rows),
                    "pool": len(order),
                }
            )
        ),
    )
    log(f"dataset: {len(rows):,} spectra, pool {len(order):,} -> {out}")
    return out


# ---- model --------------------------------------------------------------------------------------
def make_model(
    nbits: int,
    n_adducts: int,
    d: int,
    layers: int,
    heads: int,
    hidden: int,
    drop: float,
    use_ce: bool = False,
    dm_bins: int = 0,
    n_aux: int = 0,
):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff1, self.ff2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.drop = nn.Dropout(drop)

        def forward(self, x, attend):
            B, N, D = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, N, 3, heads, D // heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attend)
            x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
            y = self.drop(F.gelu(self.ff1(self.n2(x)), approximate="tanh"))
            return x + self.drop(self.ff2(y))

    class FPNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("freq", torch.from_numpy(sin_frequencies(d)), persistent=False)
            self.peak = nn.Linear(2 * d + 1, d)
            self.glob = nn.Linear(d + 2 + (3 if use_ce else 0), d)
            if dm_bins:
                self.dm = nn.Embedding(dm_bins, heads)
                nn.init.zeros_(self.dm.weight)  # starts as no bias
            if n_aux:
                self.aux = nn.Linear(2 * d, n_aux)  # training-only head (element counts)
            self.adduct = nn.Embedding(n_adducts, d)
            self.instrument = nn.Embedding(len(INSTRUMENTS), d)
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            self.head1, self.head2 = nn.Linear(2 * d, hidden), nn.Linear(hidden, nbits)
            self.drop = nn.Dropout(drop)

        def embed(self, x):
            a = x.float().unsqueeze(-1) * self.freq
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

        def ce_inputs(self, ce, prec):
            ce = ce.float().abs()
            known = torch.isfinite(ce) & (ce > 0)
            ev = torch.where(known, ce.clamp(0.0, 200.0), torch.zeros_like(ce))
            ecm = ev * N2_MASS / (N2_MASS + prec.float().clamp(min=1.0))
            return torch.stack([ev / 100.0, known.float(), ecm / 10.0], -1)

        def forward(self, mz, it, pad, prec, adduct, inst, pol, ce=None, return_aux=False):
            nl = (prec[:, None] - mz).clamp(min=0)
            p = self.peak(torch.cat([self.embed(mz), self.embed(nl), it.unsqueeze(-1)], -1))
            parts = [self.embed(prec), pol.unsqueeze(-1), (torch.log1p(prec) / 10.0).unsqueeze(-1)]
            if use_ce:
                if ce is None:
                    ce = torch.full_like(prec, float("nan"))
                parts.append(self.ce_inputs(ce, prec))
            g = self.glob(torch.cat(parts, -1)) + self.adduct(adduct) + self.instrument(inst)
            x = torch.cat([g.unsqueeze(1).to(p.dtype), p], 1)
            full = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
            attend = (~full)[:, None, None, :]
            if dm_bins:
                d_mz = (mz.float()[:, :, None] - mz.float()[:, None, :]).abs()
                idx = torch.round(d_mz / DM_RES).clamp(max=dm_bins - 1).long()
                bias = F.pad(self.dm(idx).permute(0, 3, 1, 2), (1, 0, 1, 0))
                blocked = torch.zeros_like(bias[:, :1]).masked_fill(~attend, float("-inf"))
                attend = bias + blocked  # float mask: added to the attention scores
            for block in self.blocks:
                x = block(x, attend.to(x.dtype) if dm_bins else attend)
            x = self.norm(x)
            keep = (~pad).unsqueeze(-1).to(x.dtype)
            mean = (x[:, 1:] * keep).sum(1) / keep.sum(1).clamp(min=1)
            pooled = torch.cat([x[:, 0], mean], -1)
            hidden_ = self.drop(F.gelu(self.head1(pooled), approximate="tanh"))
            logits = self.head2(hidden_)
            if return_aux:
                return logits, (self.aux(pooled) if n_aux else None)
            return logits

    return FPNet()


def export(model, config: dict, path) -> None:
    weights = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    save_weights(path, weights, config)


# ---- batches ------------------------------------------------------------------------------------
class Batches:
    """Padded training batches from the dataset arrays (numpy; runs in a background thread)."""

    def __init__(self, z: dict):
        self.off, self.mz, self.it = z["off"], z["mz"], z["it"].astype(np.float32)
        self.prec, self.adduct, self.inst, self.pol = z["prec"], z["adduct"], z["inst"], z["pol"]
        self.ce = (
            z["ce"].astype(np.float32) if "ce" in z else np.full(len(self.prec), np.nan, np.float32)
        )
        self.pool_idx, self.pool_mass = z["pool_idx"].astype(np.int64), z["pool_mass"]
        key = self.pool_idx * 3 + (self.pol.astype(np.int64) + 1)  # same structure and polarity
        self.g_order = np.argsort(key, kind="stable")
        skey = key[self.g_order]
        self.g_lo = np.searchsorted(skey, key, "left")
        self.g_hi = np.searchsorted(skey, key, "right")

    def negatives(self, pos, k, rng, ppm: float = 10.0):
        m = self.pool_mass[pos]
        lo = np.searchsorted(self.pool_mass, m * (1 - ppm * 1e-6), "left")
        hi = np.searchsorted(self.pool_mass, m * (1 + ppm * 1e-6), "right")
        n = hi - lo
        c = lo[:, None] + (rng.random((len(pos), k)) * n[:, None]).astype(np.int64)
        c = np.where(c == pos[:, None], np.where(c + 1 < hi[:, None], c + 1, lo[:, None]), c)
        lonely = n <= 1  # no isomer in the pool: random decoys
        c[lonely] = rng.integers(0, len(self.pool_mass), (int(lonely.sum()), k))
        return c

    def make(self, ids, k: int, rng, aug: bool = False, merge_p: float = 0.0):
        ids = np.asarray(ids, np.int64)
        B = len(ids)
        starts = self.off[ids]
        lens = np.minimum(self.off[ids + 1] - starts, MAX_PEAKS)
        merged = {}
        ce = self.ce[ids].copy()
        if merge_p > 0:
            for r in np.flatnonzero(rng.random(B) < merge_p):
                i = ids[r]
                a, b = self.g_lo[i], self.g_hi[i]
                if b - a < 2:
                    continue
                n = int(rng.integers(2, min(4, b - a) + 1))
                peers = rng.choice(self.g_order[a:b], n, replace=False)
                if i not in peers:
                    peers[0] = i
                merged[r] = merge(
                    [self.mz[self.off[j] : self.off[j + 1]] for j in peers],
                    [self.it[self.off[j] : self.off[j + 1]] for j in peers],
                )
                lens[r] = len(merged[r][0])
                energies = self.ce[peers]
                energies = energies[np.isfinite(energies)]
                ce[r] = energies.mean() if len(energies) else np.nan
        N = max(int(lens.max()) if B else 1, 1)
        mz = np.zeros((B, N), np.float32)
        it = np.zeros((B, N), np.float32)
        pad = np.ones((B, N), bool)
        single = np.array([r not in merged for r in range(B)])
        sl = lens[single]
        src = _ranges(starts[single], sl)
        row = np.repeat(np.flatnonzero(single), sl)
        col = np.arange(len(src)) - np.repeat(np.cumsum(sl) - sl, sl)
        mz[row, col], it[row, col], pad[row, col] = self.mz[src], self.it[src], False
        for r, (m, v) in merged.items():
            mz[r, : len(m)], it[r, : len(v)], pad[r, : len(m)] = m, v, False
        if aug:
            drop = rng.random((B, N)) < rng.uniform(0.0, 0.3, (B, 1))
            pad = pad | drop
            it = it * np.exp(rng.normal(0.0, 0.25, (B, N))).astype(np.float32)
            mz = mz * (1.0 + rng.normal(0.0, 5e-6, (B, N))).astype(np.float32)
            empty = pad.all(1)
            pad[empty, 0] = False
        pos = self.pool_idx[ids]
        cand = np.concatenate([pos[:, None], self.negatives(pos, k, rng)], 1) if k > 0 else None
        return (
            mz,
            it,
            pad,
            self.prec[ids].astype(np.float32),
            self.adduct[ids].astype(np.int64),
            self.inst[ids].astype(np.int64),
            self.pol[ids].astype(np.float32),
            ce,
            pos,
            cand,
        )


# ---- training -----------------------------------------------------------------------------------
def train(
    dataset,
    out,
    steps: int = 30_000,
    batch: int = 256,
    lr: float = 3e-4,
    warmup: int = 1000,
    d: int = 512,
    layers: int = 6,
    heads: int = 8,
    hidden: int = 2048,
    drop: float = 0.1,
    negatives: int = 63,
    lam: float = 1.0,
    merge_p: float = 0.5,
    use_ce: bool = True,
    dm_bins: int = 50_001,
    aux_weight: float = 0.1,
    val_every: int = 1000,
    val_size: int = 4096,
    patience: int = 8,
    max_minutes: float = 300.0,
    seed: int = 7,
    device: str = "auto",
    log=print,
) -> dict:
    import torch
    import torch.nn.functional as F

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    z = dict(np.load(dataset, allow_pickle=False))
    config = json.loads(str(z.pop("config")))
    nbits = config["nbits"]
    data = Batches(z)
    pool = torch.from_numpy(np.ascontiguousarray(z["pool_fp"])).to(device)
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def bits(idx):  # unpack pool fingerprints on the device
        packed = pool[torch.as_tensor(idx, device=device)]
        return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)[..., :nbits].float()

    is_val = z["is_val"]
    train_ids, val_ids = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    vrng = np.random.default_rng(seed + 1)
    val_ids = np.sort(vrng.choice(val_ids, min(val_size, len(val_ids)), replace=False))
    val_batches = [
        data.make(val_ids[i : i + batch], negatives, vrng) for i in range(0, len(val_ids), batch)
    ]
    log(
        f"device {device}; {len(train_ids):,} training / {len(val_ids):,} validation spectra; "
        f"pool {len(data.pool_mass):,}; {nbits} bits"
    )

    elem = (
        torch.from_numpy(z["pool_elem"].astype(np.float32)).to(device) if "pool_elem" in z else None
    )
    n_aux = elem.shape[1] if (elem is not None and aux_weight > 0) else 0
    model = make_model(
        nbits, len(config["adducts"]), d, layers, heads, hidden, drop, use_ce, dm_bins, n_aux
    ).to(device)
    log(
        f"inputs: collision energy {'on' if use_ce else 'off'}, mass-difference bias "
        f"{dm_bins or 'off'}, auxiliary element head {'on' if n_aux else 'off'}"
    )
    log(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    amp = device == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    def to_dev(b):
        mz, it, pad, prec, ad, ins, pol, ce, pos, cand = b
        t = [
            torch.from_numpy(x).to(device, non_blocking=True)
            for x in (mz, it, pad, prec, ad, ins, pol, ce)
        ]
        return t, pos, cand

    def scores(logits, cand):
        raw = torch.bmm(bits(cand), logits.float().unsqueeze(-1)).squeeze(-1)  # f . z, fp32
        return (raw - raw.mean(1, keepdim=True)) / math.sqrt(nbits)

    def evaluate() -> tuple[float, float]:
        model.eval()
        rr, top1 = [], []
        with torch.no_grad(), torch.autocast(device, enabled=amp, dtype=torch.float16):
            for b in val_batches:
                inputs, _, cand = to_dev(b)
                sc = scores(model(*inputs), cand)
                rank = (sc > sc[:, :1]).sum(1) + 1
                rr.append((1.0 / rank.float()).cpu().numpy())
                top1.append((rank == 1).float().cpu().numpy())
        model.train()
        return float(np.concatenate(rr).mean()), float(np.concatenate(top1).mean())

    stop = threading.Event()
    q: queue.Queue = queue.Queue(maxsize=6)

    def producer():
        prng = np.random.default_rng(seed + 2)
        while not stop.is_set():
            ids = prng.choice(train_ids, batch, replace=len(train_ids) < batch)
            q.put(data.make(ids, negatives, prng, aug=True, merge_p=merge_p))

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    def lr_at(step):
        if step < warmup:
            return lr * step / max(warmup, 1)
        p = min((step - warmup) / max(steps - warmup, 1), 1.0)
        return lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))

    t0 = time.time()
    best = {"mrr": -1.0}
    history, since_best, run = [], 0, np.zeros(3)
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        inputs, pos, cand = to_dev(q.get())
        with torch.autocast(device, enabled=amp, dtype=torch.float16):
            logits, aux = model(*inputs, return_aux=True)
        logits = logits.float()
        target = bits(pos)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        sc = scores(logits, cand)
        rank_loss = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=device))
        loss = bce + lam * rank_loss
        if aux is not None:
            aux_target = elem[torch.as_tensor(pos, device=device)]
            loss = loss + aux_weight * F.mse_loss(aux.float(), aux_target)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log(f"step {step}: non-finite loss, skipped")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        run += [bce.item(), rank_loss.item(), (sc.argmax(1) == 0).float().mean().item()]
        if (step + 1) % 200 == 0:
            el = time.time() - t0
            log(
                f"step {step + 1}: bce {run[0] / 200:.4f} rank {run[1] / 200:.3f} "
                f"top1 {run[2] / 200:.3f} lr {lr_at(step):.1e} ({(step + 1) * batch / el:.0f} spectra/s)"
            )
            run[:] = 0
        last = step + 1 == steps or (time.time() - t0) / 60 > max_minutes
        if (step + 1) % val_every == 0 or last:
            mrr, top1 = evaluate()
            history.append(
                {
                    "step": step + 1,
                    "val_mrr": mrr,
                    "val_top1": top1,
                    "minutes": round((time.time() - t0) / 60, 1),
                }
            )
            better = mrr > best["mrr"]
            log(
                f"  validation at step {step + 1}: MRR {mrr:.3f} top1 {top1:.3f}"
                + ("  <- best" if better else "")
            )
            if better:
                best = {"mrr": mrr, "top1": top1, "step": step + 1}
                since_best = 0
                export(
                    model,
                    {
                        **config,
                        "d": d,
                        "layers": layers,
                        "heads": heads,
                        "hidden": hidden,
                        "step": step + 1,
                        "val_mrr": mrr,
                        "val_top1": top1,
                        "merge_p": merge_p,
                        "ce": bool(use_ce),
                        "dm_bins": int(dm_bins),
                    },
                    out,
                )
            else:
                since_best += 1
            if since_best >= patience:
                log(f"no improvement in {patience} checks: stopping")
                break
        if last:
            break
    stop.set()
    while not q.empty():
        q.get_nowait()
    report = {
        "best": best,
        "history": history,
        "dataset": config,
        "minutes": (time.time() - t0) / 60,
    }
    Path(out).with_suffix(".json").write_text(json.dumps(report, indent=2))
    log(f"best validation MRR {best['mrr']:.3f} at step {best.get('step')}; weights in {out}")
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train the spectrum -> fingerprint model")
    parser.add_argument("--data", type=Path, default=None, help="folder with train.parquet")
    parser.add_argument(
        "--database",
        type=Path,
        action="append",
        default=[],
        help="decoys, e.g. coconut.parquet; repeat to add pubchem_smiles.parquet (sampled)",
    )
    parser.add_argument(
        "--decoy-sample",
        type=int,
        default=500_000,
        help="entries sampled from each mass-sorted database (PubChem) for the decoy pool",
    )
    parser.add_argument(
        "--holdout-keys",
        type=Path,
        default=None,
        help="also hold out these structures (InChIKey first blocks), e.g. src/casmi26/c2p_keys.txt",
    )
    parser.add_argument("--fold", type=int, default=None,
                        help="leave out this fold of the evaluation pool (casmi26.folds) instead of "
                        "--holdout-lib: fold encoders for `casmi26-validate --oof`")  # fmt: skip
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--work", type=Path, default=Path("fp-work"), help="dataset cache folder")
    parser.add_argument("--out", type=Path, default=Path("fp_model.npz"))
    parser.add_argument("--holdout-lib", default=HOLDOUT_LIB, help="'none' to train on everything")
    parser.add_argument("--per-struct", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--negatives", type=int, default=63)
    parser.add_argument("--merge-p", type=float, default=0.5)
    parser.add_argument("--no-ce", action="store_true", help="v1: no collision-energy input")
    parser.add_argument(
        "--dm-bins", type=int, default=50_001, help="mass-difference bias bins (0: off, v1)"
    )
    parser.add_argument("--aux-weight", type=float, default=0.1, help="element-count head (0: off)")
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-minutes", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    start = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - start:7.1f}s] {message}", flush=True)

    data = args.data or paths.data_dir()
    holdout = None if args.holdout_lib.lower() == "none" else args.holdout_lib
    holdout_keys = None
    tag = ""
    if args.holdout_keys is not None:
        import hashlib

        from casmi26.databases import read_keys

        holdout_keys = read_keys(args.holdout_keys)
        tag = "_k" + hashlib.sha1("\n".join(sorted(holdout_keys)).encode()).hexdigest()[:8]
    names = "+".join(Path(d).stem for d in args.database)
    tag += f"_{names}" if names else ""
    if args.fold is not None:
        from casmi26.folds import silver_keys

        holdout = None
        tag += f"_fold{args.fold}of{args.folds}_s{len(silver_keys())}"
    args.work.mkdir(parents=True, exist_ok=True)
    dataset = args.work / f"fp_dataset_{holdout or 'all'}{tag}_{args.per_struct}_v2.npz"
    if not dataset.exists():
        database = None
        if args.database:
            from casmi26.databases import (
                is_windowed,
                load_database,
                merge_databases,
                sample_database,
                source_name,
            )

            dbs = []
            for path in args.database:
                db = (sample_database(path, args.decoy_sample, args.seed) if is_windowed(path)
                      else load_database(path))  # fmt: skip
                log(f"decoys from {source_name(path)}: {len(db.mass):,} structures")
                dbs.append((source_name(path), db))
            database = merge_databases(dbs)
        build_dataset(
            Path(data) / TRAIN,
            dataset,
            database,
            holdout,
            args.per_struct,
            workers=args.workers,
            log=log,
            holdout_keys=holdout_keys,
            fold=args.fold,
            folds=args.folds,
        )
    else:
        log(f"reusing {dataset}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    return train(
        dataset,
        args.out,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        hidden=args.hidden,
        negatives=args.negatives,
        merge_p=args.merge_p,
        use_ce=not args.no_ce,
        dm_bins=args.dm_bins,
        aux_weight=args.aux_weight,
        val_every=args.val_every,
        patience=args.patience,
        max_minutes=args.max_minutes,
        seed=args.seed,
        device=args.device,
        log=log,
    )


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
