"""G and F, the generators of lane 5: a structure written from what the encoder predicts, when no database holds it.

Both read the same condition and write the structure as a SMILES without stereo (the metric ignores it):
  condition  the fingerprint bits the encoder E gives a probability of 0.1 or more (casmi26.zero.fp: 4,096 bits), each
             as one token = the bit and its probability in tenths, at most 192 of them, and the neutral mass. Two
             transformer layers read them.
  G          writes one symbol at a time (a causal transformer, 8 layers of 512, that attends to the condition). At the
             test a beam search gives its most probable writings; the writings of one structure add up, so every
             structure has a probability.
  F          writes the whole sequence at once, by discrete flow matching (the scheme of MSFlow, trained here from
             zero): the same transformer without the causal mask, told the time t. Training replaces each symbol by a
             random one with chance 1 - t and asks for the right ones back; at the test it starts from random symbols
             and in --steps steps moves them to the predicted ones, pushed towards the condition (classifier-free
             guidance: one training example in ten has no bits). A structure's score is how many of the
             samples wrote it.
Neither is ever shown a spectrum. They train on structures alone: the trainable molecules of the split, COCONUT and a
sample of PubChem in the test's mass range (natural-product-like structures drawn --np-weight times as often). Every
structure of the panel and of its margin is taken out, by its key and by its fingerprint, so what is measured on the
panel is measured on structures neither generator has seen: the test's situation when no database holds the answer.
The bits of a training example are the structure's true bits made wrong the way E is wrong: from E's out-of-fold
predictions on the panel (gold left out: it is the molecules the generators are judged on first), how often a true
bit of a given frequency gets which probability, and how often a false one does, for four levels of how good a
prediction is as a whole. One example in ten has its true bits untouched.

    python -m casmi26.zero.gen data --folds SPLIT --out DATA [--pubchem pubchem_smiles.parquet] [--coconut coconut.parquet]
        [--pubchem-n 10000000] [--procs 28]
    python -m casmi26.zero.gen train --data DATA --out OUT --kind g|f [--minutes 765] [--pred ENC/panel_pred_fold.npz
        --folds SPLIT] [--workers 10]
    python -m casmi26.zero.gen margin --ckpt OUT/gen.pt --pred ENC/panel_pred_fold.npz --folds SPLIT [--out OUT]
DATA/mols.parquet   smiles (no stereo, canonical), mass, src (0 training file, 1 COCONUT, 2 PubChem), np (NP-likeness),
                    ntok, held (2,000 structures never trained on: the checks while training)
DATA/vocab.json     the symbols; DATA/data.json: counts, and the line that gives F its sequence length from the mass
OUT/gen.pt          the model (the average of its weights over training), with its vocabulary and its noise tables
OUT/panel_gen.parquet  what it wrote for the panel molecules of the margin test: mol, place, smiles, score
The lines to read start with ZGEN. The margin test: for panel molecules, with E's out-of-fold bits, in how many the
right structure (the metric's key) is among the structures written with the query's mass (+-10 ppm), by place; and the
same with the true bits, which is the ceiling a better encoder would reach.
"""

from __future__ import annotations

import argparse
import copy as copylib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import fp as zfp

PAD, BOS, EOS = 0, 1, 2
SPECIAL = ("<pad>", "<bos>", "<eos>")
MAX_LEN = 160                     # symbols of a structure, at most
MAX_BITS = 192                    # bit tokens of a condition, at most
TAU = 0.1                         # a bit under this probability is not shown
NBUCKET = 10                      # 0: not shown; 1..9: the probability in tenths
TOP = NBUCKET - 1
QUALITY = 4                       # levels of how good a whole prediction is
CLASSES = 6                       # classes of bits by how often they are on
MASS_LO, MASS_HI = 100.0, 1250.0
MAX_HEAVY = 100
PPM = 10.0
KEEP = 100                        # structures kept per molecule
ELEMENTS = frozenset(("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"))
TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|%\d\d|[BCNOSPFIbcnosp]|\d|[()=#\-+\\/:~.@*$]")
NFREQ = 32
PACE = (50, 250)             # a training taken up from weights without their minutes measures its pace between these steps


def log(message: str) -> None:
    print(f"[zgen {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---- structures as symbols -------------------------------------------------------------------------
def tokenize(smiles: str) -> list | None:
    """The symbols of a SMILES, None when a character is not one of them."""
    toks = TOKEN.findall(smiles)
    return toks if "".join(toks) == smiles else None


class Vocab:
    def __init__(self, tokens: list):
        self.tokens = list(SPECIAL) + [t for t in tokens if t not in SPECIAL]
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, smiles: str) -> list | None:
        toks = tokenize(smiles)
        if toks is None:
            return None
        try:
            return [self.index[t] for t in toks]
        except KeyError:
            return None

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i in (PAD, EOS):
                break
            if i != BOS:
                out.append(self.tokens[i])
        return "".join(out)


def clean(smiles, lo: float = MASS_LO, hi: float = MASS_HI):
    """(mol, SMILES without stereo, mass) of a structure a generator may write: one neutral piece of the test's elements,
    no isotope label, in the mass range; None otherwise."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    if not isinstance(smiles, str) or not smiles or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    charge = 0
    for a in mol.GetAtoms():
        if a.GetSymbol() not in ELEMENTS or a.GetIsotope() or a.GetNumRadicalElectrons():
            return None
        charge += a.GetFormalCharge()
    if charge or not 2 <= mol.GetNumHeavyAtoms() <= MAX_HEAVY:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        mass = float(Descriptors.ExactMolWt(mol))
        if not lo <= mass <= hi:
            return None
        return mol, Chem.MolToSmiles(mol), mass
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None


def canvas_length(mass, line) -> int:
    """How many symbols F writes for a molecule of this mass (the rest of them are padding)."""
    return int(min(MAX_LEN, max(16, math.ceil(line[0] + line[1] * float(mass)) + 4)))


# ---- the data ---------------------------------------------------------------------------------------
_EXCLUDED: frozenset = frozenset()
_WITH_NP = True


def _clean_chunk(smiles: list):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    gen = zfp._generator()
    rows, counts = [], Counter()
    for s in smiles:
        c = clean(s)
        if c is None:
            continue
        mol, canon, mass = c
        toks = tokenize(canon)
        if toks is None or len(toks) > MAX_LEN - 8:
            continue
        if _EXCLUDED and np.packbits(gen.GetFingerprintAsNumPy(mol).astype(bool)).tobytes() in _EXCLUDED:
            rows.append(None)                                   # a structure with a hidden molecule's fingerprint
            continue
        score = np.nan
        if _WITH_NP:
            try:
                from casmi26.zero.keys import np_score

                score = np_score(mol)
            except Exception:  # noqa: BLE001
                score = np.nan
        counts.update(toks)
        rows.append((canon, mass, score, len(toks)))
    return rows, counts


def _pubchem_sample(path, n: int, seed: int):
    """About n rows of the PubChem table in the mass range, drawn evenly along the mass axis (the table is sorted by
    mass, so the row groups outside the range are never read)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    col = pf.schema_arrow.names.index("mass")
    groups, total = [], 0
    for g in range(pf.num_row_groups):
        md = pf.metadata.row_group(g)
        st = md.column(col).statistics
        if st is None or not st.has_min_max or (st.max >= MASS_LO and st.min <= MASS_HI):
            groups.append(g)
            total += md.num_rows
    rate = min(1.0, n / max(total, 1))
    rng = np.random.default_rng(seed)
    names = [c for c in ("smiles", "key14", "mass") if c in pf.schema_arrow.names]
    for start in range(0, len(groups), 16):
        t = pf.read_row_groups(groups[start : start + 16], columns=names).to_pandas()
        keep = t["mass"].between(MASS_LO, MASS_HI).to_numpy() & (rng.random(len(t)) < rate)
        yield t.loc[keep, [c for c in names if c != "mass"]], total


def build_data(folds, out, pubchem=None, coconut=None, pubchem_n: int = 10_000_000, procs: int = 8, seed: int = 0,
               with_np: bool = True, min_count: int = 20, held: int = 2000) -> dict:
    global _EXCLUDED, _WITH_NP
    from multiprocessing import get_context

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(Path(folds) / "molecules.parquet")
    trainable = s["trainable"].fillna(False).astype(bool).to_numpy()
    hidden = s[~trainable]
    keys = set(hidden["inchikey14"].dropna().astype(str))
    margin = Path(folds) / "margin_keys.txt"
    if margin.exists():
        keys |= {k.strip() for k in margin.read_text().split() if k.strip()}
    drawn = [x for col in ("canon", "parent", "smiles") if col in hidden for x in hidden[col].dropna().astype(str)]
    fps, ok = zfp.packed_many(drawn, procs)
    _EXCLUDED = frozenset(row.tobytes() for row, o in zip(fps, ok) if o)
    _WITH_NP = with_np
    log(f"hidden from the generators: {len(hidden):,} structures of the panel and its margin ({len(keys):,} keys, "
        f"{len(_EXCLUDED):,} fingerprints)")

    def source_frames():
        t = s[trainable]
        smi = t["canon"].where(t["canon"].notna(), t["smiles"]) if "canon" in t else t["smiles"]
        yield 0, pd.DataFrame({"smiles": smi.to_numpy(dtype=object), "key14": t["inchikey14"].to_numpy(dtype=object)})
        if coconut and Path(coconut).exists():
            c = pd.read_parquet(coconut)
            yield 1, c[[x for x in ("smiles", "key14") if x in c]]
        if pubchem and Path(pubchem).exists():
            for frame, total in _pubchem_sample(pubchem, pubchem_n, seed):
                yield 2, frame

    rows, counts = {"smiles": [], "mass": [], "np": [], "ntok": [], "src": []}, Counter()
    seen = {0: 0, 1: 0, 2: 0}
    by_key = {0: 0, 1: 0, 2: 0}
    by_fp = 0
    pool = get_context("fork").Pool(procs) if procs > 1 else None
    try:
        for src, frame in source_frames():
            seen[src] += len(frame)
            if "key14" in frame:
                hide = frame["key14"].astype(str).isin(keys).to_numpy()
                by_key[src] += int(hide.sum())
                frame = frame[~hide]
            smiles = [x for x in frame["smiles"] if isinstance(x, str)]
            parts = [smiles[i : i + 4000] for i in range(0, len(smiles), 4000)]
            for got, cnt in (pool.imap(_clean_chunk, parts) if pool else map(_clean_chunk, parts)):
                counts.update(cnt)
                for r in got:
                    if r is None:
                        by_fp += 1
                        continue
                    rows["smiles"].append(r[0])
                    rows["mass"].append(r[1])
                    rows["np"].append(r[2])
                    rows["ntok"].append(r[3])
                    rows["src"].append(src)
            log(f"source {src}: {seen[src]:,} read, {len(rows['smiles']):,} structures so far")
    finally:
        if pool:
            pool.close()
            pool.join()
    df = pd.DataFrame(rows)
    df["src"] = df["src"].astype(np.int8)
    df["np"] = df["np"].astype(np.float32)
    df["ntok"] = df["ntok"].astype(np.int16)
    n_all = len(df)
    df = df.drop_duplicates("smiles", keep="first").reset_index(drop=True)
    rare = sorted(t for t, c in counts.items() if c < min_count)
    if rare:
        bad = df["smiles"].str.contains("|".join(re.escape(t) for t in rare), regex=True).to_numpy()
        df = df[~bad].reset_index(drop=True)
    tokens = sorted(t for t, c in counts.items() if c >= min_count)
    if not len(df):
        raise SystemExit("ZGEN FAILED: no structure left for the generators")
    # no hidden structure may be left: the same check the workers made, on the SMILES themselves
    left = 0
    for col in ("canon", "smiles"):
        if col in hidden:
            got = [clean(x) for x in hidden[col].dropna().astype(str).head(20000)]
            left += int(df["smiles"].isin({g[1] for g in got if g}).sum())
    rng = np.random.default_rng(seed)
    df["held"] = False
    df.loc[rng.choice(len(df), min(held, len(df) // 10), replace=False), "held"] = True
    # F's sequence length from the mass: a line through the 99th percentile of the lengths per 50 Da
    bins = (df["mass"] // 50).astype(int)
    g = df.groupby(bins)["ntok"]
    q99, size = g.quantile(0.99), g.size()
    use = size >= max(20, min(200, len(df) // 50))
    if use.sum() >= 2:
        slope, icpt = np.polyfit((q99.index[use] + 0.5) * 50.0, q99[use].to_numpy(), 1)
    else:
        slope, icpt = 0.0, float(df["ntok"].quantile(0.99))
    line = [float(icpt), float(slope)]
    df.to_parquet(out / "mols.parquet", index=False)
    (out / "vocab.json").write_text(json.dumps({"tokens": tokens}) + "\n")
    info = {"structures": len(df), "by_source": {str(k): int(v) for k, v in df["src"].value_counts().sort_index().items()},
            "read": seen, "hidden_by_key": by_key, "hidden_by_fingerprint": by_fp, "before_duplicates_and_rare_symbols": n_all,
            "rare_symbols": rare, "symbols": len(tokens), "hidden_left": left, "canvas": line, "held": int(df["held"].sum()),
            "natural_products": int(((df["np"] > 0) | (df["src"] == 1)).sum()), "median_symbols": float(df["ntok"].median()),
            "seconds": round(time.time() - start, 1)}
    (out / "data.json").write_text(json.dumps(info, indent=1) + "\n")
    for line_ in data_report(info):
        print(line_, flush=True)
    return info


def data_report(info: dict) -> list[str]:
    names = {"0": "training file", "1": "COCONUT", "2": "PubChem"}
    parts = ", ".join(f"{names.get(k, k)} {v:,}" for k, v in info["by_source"].items())
    hk = sum(info["hidden_by_key"].values()) if isinstance(info["hidden_by_key"], dict) else info["hidden_by_key"]
    return [
        f"ZGEN data: {info['structures']:,} structures ({parts}); {info['natural_products']:,} look like natural products; "
        f"{info['symbols']} symbols, a structure is {info['median_symbols']:.0f} of them (median)",
        f"ZGEN data: taken out because the panel or its margin has them: {hk:,} by key, {info['hidden_by_fingerprint']:,} by "
        f"fingerprint; left in the table: {info['hidden_left']} (must be 0)",
        f"ZGEN data: F writes {info['canvas'][0]:.1f} + {info['canvas'][1]:.4f} x mass symbols (+4); {info['held']:,} structures held "
        f"for the checks; {info['seconds'] / 60:.1f} minutes",
    ]


class Table:
    """The structures as one block of bytes: the workers of the stream share it without copying it."""

    def __init__(self, data):
        import pyarrow as pa
        import pyarrow.parquet as pq

        data = Path(data)
        t = pq.read_table(data / "mols.parquet")
        col = t.column("smiles").combine_chunks()
        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0) if col.num_chunks == 1 else pa.concat_arrays(col.chunks)
        wide = pa.types.is_large_string(col.type)
        bufs = col.buffers()
        self._col = col
        self.off = np.frombuffer(bufs[1], np.int64 if wide else np.int32)[col.offset : col.offset + len(col) + 1]
        self.blob = np.frombuffer(bufs[2], np.uint8)
        self.mass = t.column("mass").to_numpy().astype(np.float64)
        self.src = t.column("src").to_numpy()
        self.np = np.nan_to_num(t.column("np").to_numpy().astype(np.float32), nan=-9.0)
        self.held = t.column("held").to_numpy().astype(bool)
        self.vocab = Vocab(json.loads((data / "vocab.json").read_text())["tokens"])
        self.info = json.loads((data / "data.json").read_text())
        self.canvas = self.info["canvas"]

    def __len__(self) -> int:
        return len(self.mass)

    def smiles(self, i: int) -> str:
        return self.blob[self.off[i] : self.off[i + 1]].tobytes().decode()


# ---- the condition: bits as the encoder gives them -----------------------------------------------------
def bucket_of(p: np.ndarray) -> np.ndarray:
    return np.where(p < TAU, 0, np.minimum((p * 10.0).astype(np.int64), TOP))


def default_noise() -> dict:
    """Mild errors, for a run without the encoder's predictions (rehearsals)."""
    on = np.zeros((QUALITY, CLASSES, NBUCKET))
    on[..., 0], on[..., TOP], on[..., 5] = 0.15, 0.6, 0.25
    off = np.zeros((QUALITY, CLASSES, NBUCKET))
    off[..., 0], off[..., 2] = 0.998, 0.002
    return _noise_tables(np.arange(zfp.NBITS) * CLASSES // zfp.NBITS, on, off, 0)


def _noise_tables(cls, on, off, n: int) -> dict:
    off_rate = off[..., 1:].sum(-1)
    off_in = off[..., 1:] / np.maximum(off_rate[..., None], 1e-12)
    return {"cls": np.asarray(cls, np.int64), "on": on, "off": off, "on_cum": np.cumsum(on, -1), "off_rate": off_rate,
            "off_cum": np.cumsum(off_in, -1), "n": int(n)}


def fit_noise(truth: np.ndarray, prob: np.ndarray) -> dict:
    """How the encoder is wrong: truth [n, bits] 0/1, prob [n, bits] its out-of-fold probabilities."""
    truth = np.asarray(truth, bool)
    n, nb = truth.shape
    order = np.argsort(truth.mean(0), kind="stable")
    cls = np.empty(nb, np.int64)
    cls[order] = np.arange(nb) * CLASSES // nb
    p = np.clip(prob.astype(np.float64), 1e-6, 1 - 1e-6)
    bad = -(np.where(truth, np.log(p), np.log1p(-p))).mean(1)
    q = np.empty(n, np.int64)
    q[np.argsort(bad, kind="stable")] = np.arange(n) * QUALITY // max(n, 1)
    flat = ((q[:, None] * CLASSES + cls[None, :]) * NBUCKET + bucket_of(p)).ravel()
    size = QUALITY * CLASSES * NBUCKET
    t = truth.ravel()
    on = np.bincount(flat[t], minlength=size).reshape(QUALITY, CLASSES, NBUCKET).astype(np.float64)
    off = np.bincount(flat[~t], minlength=size).reshape(QUALITY, CLASSES, NBUCKET).astype(np.float64)
    on[..., TOP] += 1e-3                                            # a class no molecule has: its bits are shown as sure
    off[..., 0] += 1e-3
    return _noise_tables(cls, on / on.sum(-1, keepdims=True), off / off.sum(-1, keepdims=True), n)


def corrupt(on_bits: np.ndarray, noise: dict, rng, q: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A structure's true bits as the encoder would give them: (bits, buckets), the surest first. q: the quarter of the
    encoder's molecules to imitate (0 its best), drawn when not given."""
    q = int(rng.integers(QUALITY)) if q is None else int(q)
    cls = noise["cls"]
    b = (rng.random(len(on_bits))[:, None] > noise["on_cum"][q][cls[on_bits]]).sum(1)
    keep = b > 0
    bits, buckets = on_bits[keep], np.minimum(b[keep], TOP)
    false = rng.random(len(cls)) < noise["off_rate"][q][cls]
    false[on_bits] = False
    idx = np.flatnonzero(false)
    if len(idx):
        fb = 1 + (rng.random(len(idx))[:, None] > noise["off_cum"][q][cls[idx]]).sum(1)
        bits, buckets = np.concatenate([bits, idx]), np.concatenate([buckets, np.minimum(fb, TOP)])
    order = np.lexsort((rng.random(len(bits)), -buckets))[:MAX_BITS]
    return bits[order].astype(np.int64), buckets[order].astype(np.int64)


def condition_from_logits(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(bits, buckets) of one query from the encoder's logits, the surest first."""
    p = 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))
    idx = np.flatnonzero(p >= TAU)
    idx = idx[np.argsort(-p[idx], kind="stable")][:MAX_BITS]
    return idx.astype(np.int64), bucket_of(p[idx])


def condition_from_bits(on_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    on_bits = np.asarray(on_bits, np.int64)[:MAX_BITS]
    return on_bits, np.full(len(on_bits), TOP, np.int64)


def pack_conditions(conds: list, masses) -> dict:
    k = max(1, max(len(b) for b, _ in conds))
    bits = np.full((len(conds), k), zfp.NBITS, np.int64)
    buckets = np.zeros((len(conds), k), np.int64)
    for i, (b, u) in enumerate(conds):
        bits[i, : len(b)], buckets[i, : len(b)] = b, u
    return {"bits": bits, "buckets": buckets, "mass": np.asarray(masses, np.float32)}


# ---- the stream of training examples -----------------------------------------------------------------
@dataclass
class Config:
    kind: str = "g"
    dim: int = 512
    layers: int = 8
    heads: int = 8
    ff: int = 2048
    cond_layers: int = 2
    dropout: float = 0.0              # the examples are noisy already: wrong bits, a new writing every time
    batch: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: float = 0.03
    ema: float = 0.999
    uncond: float = -1.0              # the share of examples without bits; -1: 0.1 for F (its guidance), 0 for G
    clean: float = 0.1
    random_smiles: float = -1.0       # the share of examples written from a random atom; -1: 0.9 for G, 0 for F
    np_weight: float = 3.0
    vocab: int = 0


def load_real(files, folds, vocab: Vocab) -> dict:
    """The conditions an encoder gave for training molecules it never saw (held_cond.npz of casmi26.zero.encoder --hold,
    one file per part of the cross-fit), with the writing of each molecule: {"smiles", "ids", "bits" [n, draws,
    MAX_BITS] (-1: an empty place), "buckets", "mass" [n, draws]}. A molecule this vocabulary cannot write is left out."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    parts = [np.load(f, allow_pickle=False) for f in files]
    draws = min(h["bits"].shape[1] for h in parts)
    mol = np.concatenate([h["mol"].astype(str) for h in parts])
    bits = np.concatenate([h["bits"][:, :draws] for h in parts])
    buckets = np.concatenate([h["buckets"][:, :draws] for h in parts])
    mass = np.concatenate([h["mass"][:, :draws] for h in parts])
    t = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "canon", "trainable"]).drop_duplicates("mol")
    canon, trainable = dict(zip(t["mol"], t["canon"])), dict(zip(t["mol"], t["trainable"]))
    keep, smiles, ids = [], [], []
    for j, m in enumerate(mol):
        c = clean(canon.get(m), 0.0, 1e9) if isinstance(canon.get(m), str) and trainable.get(m) else None
        w = vocab.encode(c[1]) if c else None
        if w is None or len(w) > MAX_LEN - 2 or not (np.isfinite(mass[j]).all() and (mass[j] > 0).all()):
            continue
        keep.append(j); smiles.append(c[1]); ids.append(w)
    keep = np.asarray(keep, np.int64)
    return {"smiles": smiles, "ids": ids, "bits": bits[keep], "buckets": buckets[keep], "mass": mass[keep], "asked": int(len(mol)),
            "files": len(parts)}


def make_stream(table: Table, noise: dict, cfg: Config, seed: int, real: dict | None = None, real_share: float = 0.0):
    """real, real_share: with that chance an example is not a structure of the table with simulated mistakes but a
    training molecule with the bits an encoder that never saw it gave (load_real): one of its conditions, its query's
    mass, its structure written anew."""
    import torch

    w = np.where((table.src != 2) | (table.np > 0), cfg.np_weight, 1.0)
    w[table.held] = 0.0
    cum = np.cumsum(w)
    vocab, line = table.vocab, table.canvas

    class Stream(torch.utils.data.IterableDataset):
        def sample(self, i: int, rng, gen):
            from rdkit import Chem

            canon = table.smiles(i)
            mol = Chem.MolFromSmiles(canon)
            if mol is None:
                return None
            ids = None
            if rng.random() < cfg.random_smiles:
                try:
                    ids = vocab.encode(Chem.MolToSmiles(mol, canonical=False, doRandom=True))
                except Exception:  # noqa: BLE001
                    ids = None
            if ids is None or len(ids) > MAX_LEN - 2:
                ids = vocab.encode(canon)
            if ids is None or len(ids) > MAX_LEN - 2:
                return None
            on = np.flatnonzero(gen.GetFingerprintAsNumPy(mol))
            r = rng.random()
            if r < cfg.uncond:
                cond = (np.zeros(0, np.int64), np.zeros(0, np.int64))
            elif r < cfg.uncond + cfg.clean:
                cond = condition_from_bits(rng.permutation(on))
            else:
                cond = corrupt(on, noise, rng)
            mass = float(table.mass[i]) * (1.0 + 3e-6 * float(rng.standard_normal()))
            return {"ids": ids, "cond": cond, "mass": mass, "len": max(len(ids), canvas_length(mass, line)) if cfg.kind == "f" else len(ids)}

        def real(self, rng):
            from rdkit import Chem

            j = int(rng.integers(len(real["ids"])))
            d = int(rng.integers(real["bits"].shape[1]))
            ids = None
            if rng.random() < cfg.random_smiles:
                try:
                    ids = vocab.encode(Chem.MolToSmiles(Chem.MolFromSmiles(real["smiles"][j]), canonical=False, doRandom=True))
                except Exception:  # noqa: BLE001
                    ids = None
            if ids is None or len(ids) > MAX_LEN - 2:
                ids = real["ids"][j]
            b = real["bits"][j, d]
            k = b >= 0
            cond = (b[k].astype(np.int64), real["buckets"][j, d][k].astype(np.int64))
            mass = float(real["mass"][j, d]) * (1.0 + 1e-6 * float(rng.standard_normal()))
            return {"ids": ids, "cond": cond, "mass": mass, "len": max(len(ids), canvas_length(mass, line)) if cfg.kind == "f" else len(ids)}

        def __iter__(self):
            from rdkit import RDLogger

            RDLogger.DisableLog("rdApp.*")
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([seed, info.id if info else 0])
            gen = zfp._generator()
            while True:
                got = []
                while len(got) < cfg.batch * 16:
                    if real is not None and rng.random() < real_share:
                        got.append(self.real(rng))
                        continue
                    i = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), len(cum) - 1)
                    s = self.sample(i, rng, gen)
                    if s is not None:
                        got.append(s)
                got.sort(key=lambda s: s["len"])
                batches = [got[j : j + cfg.batch] for j in range(0, len(got), cfg.batch)]
                for j in rng.permutation(len(batches)):
                    yield collate(batches[j], cfg.kind)

    return Stream()


def collate(samples: list, kind: str) -> dict:
    import torch

    c = pack_conditions([s["cond"] for s in samples], [s["mass"] for s in samples])
    if kind == "g":
        width = max(len(s["ids"]) for s in samples) + 2
        x = np.full((len(samples), width), PAD, np.int64)
        for i, s in enumerate(samples):
            x[i, 0] = BOS
            x[i, 1 : 1 + len(s["ids"])] = s["ids"]
            x[i, 1 + len(s["ids"])] = EOS
    else:
        width = min(MAX_LEN, max(s["len"] for s in samples))
        x = np.full((len(samples), width), PAD, np.int64)
        for i, s in enumerate(samples):
            x[i, : len(s["ids"])] = s["ids"][:width]
    c["x"] = x
    return {k: torch.from_numpy(v) for k, v in c.items()}


# ---- the two networks --------------------------------------------------------------------------------
def build_model(cfg: Config):
    import torch
    import torch.nn.functional as F
    from torch import nn

    d, causal = cfg.dim, cfg.kind == "g"
    mass_freq = 2 * math.pi / torch.logspace(math.log10(0.02), math.log10(2000.0), NFREQ)
    time_freq = 2 * math.pi * torch.arange(1, NFREQ + 1, dtype=torch.float32) / 4.0

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

        def split(self, x):
            b, n, _ = x.shape
            return x.view(b, n, cfg.heads, d // cfg.heads).transpose(1, 2)

        def forward(self, x, mem=None, mask=None, causal=False, cache=None):
            q = self.split(self.q(x))
            if mem is None:
                k, v = self.split(self.k(x)), self.split(self.v(x))
                if cache is not None:                          # one new symbol: the earlier ones are in the cache
                    if "k" in cache:
                        k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
                    cache["k"], cache["v"] = k, v
                    causal = False
            elif cache is not None and "k" in cache:
                k, v = cache["k"], cache["v"]
            else:
                k, v = self.split(self.k(mem)), self.split(self.v(mem))
                if cache is not None:
                    cache["k"], cache["v"] = k, v
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
            return self.o(y.transpose(1, 2).reshape(x.shape))

    class Block(nn.Module):
        def __init__(self, cross: bool):
            super().__init__()
            self.n1, self.sa = nn.LayerNorm(d), Attention()
            self.cross = cross
            if cross:
                self.n2, self.ca = nn.LayerNorm(d), Attention()
            self.n3 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, cfg.ff), nn.GELU(), nn.Linear(cfg.ff, d))
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x, mem=None, mem_mask=None, self_mask=None, causal=False, cache=None):
            sa = None if cache is None else cache.setdefault("sa", {})
            x = x + self.drop(self.sa(self.n1(x), mask=self_mask, causal=causal, cache=sa))
            if self.cross:
                ca = None if cache is None else cache.setdefault("ca", {})
                x = x + self.drop(self.ca(self.n2(x), mem=mem, mask=mem_mask, cache=ca))
            return x + self.drop(self.ff(self.n3(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.causal = causal
            self.tok = nn.Embedding(cfg.vocab, d)
            self.pos = nn.Embedding(MAX_LEN + 2, d)
            self.bit = nn.Embedding(zfp.NBITS + 1, d, padding_idx=zfp.NBITS)
            self.bucket = nn.Embedding(NBUCKET, d)
            self.mass = nn.Sequential(nn.Linear(2 * NFREQ, d), nn.GELU(), nn.Linear(d, d))
            self.cond = nn.ModuleList(Block(False) for _ in range(cfg.cond_layers))
            self.cond_norm = nn.LayerNorm(d)
            self.time = None if causal else nn.Sequential(nn.Linear(2 * NFREQ, d), nn.GELU(), nn.Linear(d, d))
            self.blocks = nn.ModuleList(Block(True) for _ in range(cfg.layers))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, cfg.vocab)
            self.register_buffer("mass_freq", mass_freq, persistent=False)
            self.register_buffer("time_freq", time_freq, persistent=False)

        def memory(self, bits, buckets, mass):
            """What the condition says: (memory [B, 1 + K, d], who may be read [B, 1, 1, 1 + K])."""
            a = mass.double().unsqueeze(-1) * self.mass_freq.double()      # 0.02 Da at 1,000 Da: more than a float holds
            m = self.mass(torch.cat([a.sin(), a.cos()], -1).to(self.tok.weight.dtype)).unsqueeze(1)
            x = torch.cat([m, self.bit(bits) + self.bucket(buckets)], 1)
            there = torch.cat([torch.ones_like(bits[:, :1], dtype=torch.bool), bits != zfp.NBITS], 1)[:, None, None, :]
            for block in self.cond:
                x = block(x, self_mask=there)
            return self.cond_norm(x), there

        def forward(self, x, mem, mem_mask, t=None, cache=None, offset: int = 0):
            pos = torch.arange(offset, offset + x.shape[1], device=x.device)
            h = self.tok(x) + self.pos(pos)
            if self.time is not None:
                a = t.float().unsqueeze(-1) * self.time_freq
                h = h + self.time(torch.cat([a.sin(), a.cos()], -1).to(h.dtype)).unsqueeze(1)
            for i, block in enumerate(self.blocks):
                h = block(h, mem, mem_mask, causal=self.causal, cache=None if cache is None else cache[i])
            return self.head(self.norm(h))

    return Net()


def loss_of(model, b: dict, cfg: Config):
    """The training loss of one batch (tensors on the model's device)."""
    import torch
    import torch.nn.functional as F

    mem, mask = model.memory(b["bits"], b["buckets"], b["mass"])
    x = b["x"]
    if cfg.kind == "g":
        logits = model(x[:, :-1], mem, mask)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=PAD)
    t = torch.rand(x.shape[0], device=x.device) * (1 - 1e-3)
    keep = torch.rand(x.shape, device=x.device) < t[:, None]
    xt = torch.where(keep, x, torch.randint_like(x, cfg.vocab))
    logits = model(xt, mem, mask, t=t)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x.reshape(-1))


# ---- writing structures ------------------------------------------------------------------------------
def _autocast(dev):
    import torch

    return torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")


def beam_search(model, cond: dict, width: int = 256, max_len: int = MAX_LEN, guard=None) -> list[tuple[list, float]]:
    """G's most probable writings for one condition (tensors of batch 1): [(symbols, log-probability)], best first.
    guard: a casmi26.zero.massbeam.Guard, the beam held to the query's mass (None: free)."""
    import torch

    dev = cond["bits"].device
    with torch.no_grad(), _autocast(dev):
        mem, mask = model.memory(cond["bits"], cond["buckets"], cond["mass"])
        cache = [{} for _ in model.blocks]
        seqs = torch.full((1, 1), BOS, dtype=torch.long, device=dev)
        scores = torch.zeros(1, device=dev)
        done: list = []
        floor = -math.inf
        states = guard.start() if guard is not None else None
        for step in range(max_len + 1):
            n = seqs.shape[0]
            logits = model(seqs[:, -1:], mem.expand(n, -1, -1), mask.expand(n, -1, -1, -1), cache=cache, offset=step)[:, -1]
            logp = torch.log_softmax(logits.float(), -1)
            logp[:, PAD] = -math.inf
            logp[:, BOS] = -math.inf
            if guard is not None:
                logp[guard.mask(states)] = -math.inf                # what would leave the grammar or the query's mass
            if step == max_len:
                logp[:, :] = -math.inf                              # out of room: nothing more may be written
            cand = (scores[:, None] + logp).flatten()
            top = cand.topk(min(width, cand.numel()))
            ok = torch.isfinite(top.values)
            src, tok, val = (top.indices // logp.shape[1])[ok], (top.indices % logp.shape[1])[ok], top.values[ok]
            ended = tok == EOS
            for i in ended.nonzero().flatten().tolist():
                done.append((seqs[src[i], 1:].tolist(), float(val[i])))
            if len(done) >= width:
                done.sort(key=lambda d: -d[1])
                done = done[:width]
                floor = done[-1][1]
            alive = ~ended
            if not bool(alive.any()):
                break
            src, tok, scores = src[alive], tok[alive], val[alive]
            if float(scores.max()) < floor:                         # no writing still open can enter the list
                break
            seqs = torch.cat([seqs[src], tok[:, None]], 1)
            if guard is not None:
                states = guard.advance(states, src.tolist(), tok.tolist())
            for layer in cache:
                for part in layer.values():
                    part["k"], part["v"] = part["k"].index_select(0, src), part["v"].index_select(0, src)
        done.sort(key=lambda d: -d[1])
        return done[:width]


def flow_sample(model, cond: dict, length: int, n: int = 100, steps: int = 64, guidance: float = 1.5, temperature: float = 1.0,
                generator=None) -> list[list]:
    """F's samples for one condition (tensors of batch 1): n sequences of `length` symbols."""
    import torch

    dev = cond["bits"].device
    vocab = model.head.out_features
    with torch.no_grad(), _autocast(dev):
        mem, mask = model.memory(cond["bits"], cond["buckets"], cond["mass"])
        mem, mask = mem.expand(n, -1, -1), mask.expand(n, -1, -1, -1)
        if guidance != 1.0:
            none = torch.full_like(cond["bits"][:, :1], zfp.NBITS)
            mem0, mask0 = model.memory(none, torch.zeros_like(none), cond["mass"])
            mem0, mask0 = mem0.expand(n, -1, -1), mask0.expand(n, -1, -1, -1)
        x = torch.randint(0, vocab, (n, length), device=dev, generator=generator)
        h = 1.0 / steps
        for s in range(steps):
            t = torch.full((n,), s * h, device=dev)
            logits = model(x, mem, mask, t=t).float()
            if guidance != 1.0:
                base = model(x, mem0, mask0, t=t).float()
                logits = base + guidance * (logits - base)
            if s == steps - 1:
                x = logits.argmax(-1)
                break
            p = torch.softmax(logits / temperature, -1)
            new = torch.multinomial(p.view(-1, vocab), 1, generator=generator).view(n, length)
            jump = torch.rand((n, length), device=dev, generator=generator) < h / (1.0 - s * h)
            x = torch.where(jump, new, x)
    return x.tolist()


def finish(writings: list, mass: float, ppm: float = PPM, keep: int = KEEP) -> tuple[pd.DataFrame, dict]:
    """The structures among the writings [(SMILES, log-probability or None)]: readable, of the query's mass, one row
    each, best first. A structure's score is the log of its writings' summed probability (G) or of how many samples
    wrote it (F)."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    tol = ppm * 1e-6 * mass
    score: dict = {}
    valid = right = 0
    for text, lp in writings:
        c = clean(text, 0.0, 1e9) if text else None
        if c is None:
            continue
        valid += 1
        if abs(c[2] - mass) > tol:
            continue
        right += 1
        p = math.exp(lp) if lp is not None else 1.0
        score[c[1]] = score.get(c[1], 0.0) + p
    rows = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:keep]
    df = pd.DataFrame({"smiles": [r[0] for r in rows], "score": [math.log(max(r[1], 1e-300)) for r in rows]})
    n = max(len(writings), 1)
    return df, {"writings": len(writings), "valid": valid / n, "right_mass": right / n, "structures": len(score)}


def generate(model, vocab: Vocab, kind: str, cond: tuple, mass: float, line, dev, width: int = 256, samples: int = 100,
             steps: int = 64, guidance: float = 1.5, generator=None, hold: bool = False) -> tuple[pd.DataFrame, dict]:
    """The structures one generator writes for one query. hold: G's beam held to the query's mass (casmi26.zero.massbeam)."""
    import torch

    c = {k: torch.from_numpy(v).to(dev) for k, v in pack_conditions([cond], [mass]).items()}
    if kind == "g":
        guard = None
        if hold:
            from casmi26.zero import massbeam

            guard = massbeam.Guard(vocab.tokens, mass, PPM, EOS, dev)
        writings = [(vocab.decode(ids), lp) for ids, lp in beam_search(model, c, width, guard=guard)]
    else:
        writings = [(vocab.decode(ids), None) for ids in flow_sample(model, c, canvas_length(mass, line), samples, steps, guidance,
                                                                    generator=generator)]
    return finish(writings, mass)


# ---- checkpoints -------------------------------------------------------------------------------------
def save(path: Path, model, cfg: Config, table: Table, noise: dict, extra: dict) -> None:
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "tokens": table.vocab.tokens[len(SPECIAL):], "canvas": table.canvas,
                "noise": {k: (v if isinstance(v, int) else np.asarray(v)) for k, v in noise.items()}, **extra}, tmp)
    tmp.replace(path)


def load(path, dev=None):
    """(model, vocabulary, config, the whole checkpoint) of a trained generator."""
    import torch

    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=dev, weights_only=False)
    cfg = Config(**state["cfg"])
    model = build_model(cfg).to(dev)
    model.load_state_dict(state["model"])
    model.eval()
    return model, Vocab(state["tokens"]), cfg, state


# ---- the margin test ---------------------------------------------------------------------------------
def _place(args) -> int:
    """The place (from 1) of the first structure that is the answer, 0 when none is. An answer is a structure with the
    metric's key of one of the molecule's asked structures; a structure with the InChIKey block of one of those has that
    key (the block ignores stereo and labels), which spares it the tautomer canonicalisation."""
    smiles, answers, file_keys = args
    from rdkit import Chem, RDLogger

    from casmi26.metric import metric_key

    RDLogger.DisableLog("rdApp.*")
    for i, s in enumerate(smiles):
        try:
            mol = Chem.MolFromSmiles(s)
            key = Chem.MolToInchiKey(mol)[:14] if mol is not None else None
        except Exception:  # noqa: BLE001
            key = None
        if key and key in file_keys:
            return i + 1
        if metric_key(s) in answers:
            return i + 1
    return 0


def _summary(places: np.ndarray) -> dict:
    n = max(len(places), 1)
    hit = places > 0
    out = {f"in{k}": float((hit & (places <= k)).sum() / n) for k in (1, 10, 25, 100)}
    out["mrr25"] = float(np.where(hit & (places <= 25), 1.0 / np.maximum(places, 1), 0.0).sum() / n)
    out["n"] = int(len(places))
    return out


def margin_test(model, vocab: Vocab, cfg: Config, line, pred, folds, out=None, n_role: int = 300, n_true: int = 150,
                width: int = 256, samples: int = 100, steps: int = 64, guidance: float = 1.5, procs: int = 8, seed: int = 0,
                dev=None, name: str = "", n_gold: int = 0, fold: int | None = None, hold: bool = False) -> dict:
    import torch

    from casmi26.zero import bench

    dev = dev or next(model.parameters()).device
    start = time.time()
    panel = bench.load_panel(folds)
    s = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "inchikey14", "metric_key"])
    s = s[s["mol"].isin(set(panel.frame["mol"]))]
    by_mol = {m: g for m, g in s.groupby("mol")}
    fast = []
    for m, ans in zip(panel.frame["mol"], panel.answers):
        g = by_mol.get(m)
        fast.append(frozenset(g.loc[g["metric_key"].isin(ans), "inchikey14"].dropna().astype(str)) if g is not None else frozenset())
    z = np.load(pred, allow_pickle=False)
    row = {str(m): j for j, m in enumerate(z["mol"])}
    rng = np.random.default_rng(seed)
    chosen = []
    for role in ("gold", "silver", "bronze"):
        idx = np.array([i for i, (m, r, f) in enumerate(zip(panel.frame["mol"], panel.frame["role"], panel.frame["fold"]))
                        if r == role and str(m) in row and (fold is None or int(f) == fold)], int)
        cap = n_role if role != "gold" else n_gold                  # gold: all of it, unless a rehearsal asks for a few
        if cap and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        chosen += idx.tolist()
    true_set = set(np.array(chosen)[np.sort(rng.choice(len(chosen), min(n_true, len(chosen)), replace=False))].tolist()) if chosen else set()
    gen = torch.Generator(device=dev).manual_seed(seed)
    model.eval()
    rows, tasks, stats = [], [], []
    for count, i in enumerate(chosen):
        mol = panel.frame["mol"].iloc[i]
        j = row[str(mol)]
        runs = [("encoder", condition_from_logits(z["z"][j].astype(np.float32)), float(z["mass"][j]))]
        if i in true_set and bool(panel.frame["readable"].iloc[i]):
            runs.append(("true", condition_from_bits(np.flatnonzero(zfp.unpack(panel.fp[i]))), float(panel.frame["mass"].iloc[i])))
        for which, cond, mass in runs:
            df, st = generate(model, vocab, cfg.kind, cond, mass, line, dev, width, samples, steps, guidance, gen, hold=hold)
            tasks.append((df["smiles"].tolist(), panel.answers[i], fast[i]))
            stats.append({"i": i, "bits": which, **st})
            if which == "encoder":
                rows.append(df.assign(mol=str(mol), place=np.arange(1, len(df) + 1)))
        if count and count % 100 == 0:
            log(f"margin test: {count:,} of {len(chosen):,} molecules, {(time.time() - start) / 60:.1f} minutes")
    if procs > 1 and len(tasks) > 8:
        from multiprocessing import get_context

        with get_context("spawn").Pool(procs) as pool:
            places = pool.map(_place, tasks, chunksize=4)
    else:
        places = [_place(t) for t in tasks]
    st = pd.DataFrame(stats)
    st["place"] = places
    st["role"] = panel.frame["role"].to_numpy()[st["i"].to_numpy()] if len(st) else []
    res = {"name": name, "kind": cfg.kind, "molecules": len(chosen), "minutes": round((time.time() - start) / 60, 1), "groups": {},
           "width": int(width), "hold": bool(hold and cfg.kind == "g")}
    for which in ("encoder", "true"):
        g = st[st["bits"] == which] if len(st) else st
        for role in ("gold", "silver", "bronze", "all"):
            r = g if role == "all" else g[g["role"] == role]
            if len(r):
                res["groups"][f"{which}/{role}"] = {**_summary(r["place"].to_numpy()), "valid": float(r["valid"].mean()),
                                                    "right_mass": float(r["right_mass"].mean()), "structures": float(r["structures"].median())}
    if out is not None and rows:
        pd.concat(rows, ignore_index=True)[["mol", "place", "smiles", "score"]].to_parquet(Path(out) / "panel_gen.parquet", index=False)
        (Path(out) / "margin.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def margin_report(res: dict) -> list[str]:
    label = f"{res['name'] or res['kind']} ({'one symbol at a time' if res['kind'] == 'g' else 'flow matching'}"
    label += ", the beam held to the query's mass)" if res.get("hold") else ")"
    lines = []
    for key, g in res["groups"].items():
        which, role = key.split("/")
        bits = "the encoder's bits" if which == "encoder" else "the true bits (the ceiling)"
        lines.append(f"ZGEN {label} | {bits} | {role} ({g['n']:,}): the answer first {g['in1']:.1%}, in 10 {g['in10']:.1%}, in 25 "
                     f"{g['in25']:.1%}, in 100 {g['in100']:.1%} | MRR@25 {g['mrr25']:.4f} | writings readable {g['valid']:.0%}, of the "
                     f"query's mass {g['right_mass']:.0%}; structures per molecule {g['structures']:.0f} (median)")
    enc = res["groups"].get("encoder/all")
    if enc:
        verdict = "passes" if enc["in100"] >= 0.05 else "does NOT pass"
        lines.append(f"ZGEN {label} | test 1 {verdict}: with the encoder's bits the answer is among the first 100 for {enc['in100']:.1%} of "
                     f"{enc['n']:,} panel molecules (the bar is 5%); {res['minutes']:.0f} minutes")
    return lines


# ---- training ----------------------------------------------------------------------------------------
# ---- the probe: where the generator and the encoder part ------------------------------------------------
def _places_of(cond, truth_on) -> dict:
    bits, buckets = cond
    hit = np.isin(bits, truth_on)
    sure = buckets >= 7
    return {"filled": int(len(bits)), "true": int(hit.sum()), "recall": float(hit.sum() / max(len(truth_on), 1)),
            "precision": float(hit.mean()) if len(bits) else 0.0, "sure": int(sure.sum()), "sure_true": int((hit & sure).sum())}


def probe(model, vocab: Vocab, cfg: Config, state: dict, pred, folds, out=None, n_role: int = 60, n_write: int = 60, width: int = 256,
          samples: int = 100, steps: int = 64, guidance: float = 1.5, procs: int = 8, seed: int = 0, dev=None, name: str = "") -> dict:
    """On panel molecules, the same query mass for all, three kinds of bits side by side: the true ones, the simulated
    ones (the true bits spoiled by the tables the generator trained on, one draw per quarter of the encoder's
    molecules) and the encoder's. (1) What the places of the condition hold. (2) G's loss per symbol on the right
    answer: the simulated bits are what it trained on, so a much higher loss with the encoder's says the simulation
    does not look like the encoder. (3) What the generator writes for n_write gold molecules with each."""
    import torch
    import torch.nn.functional as F

    from casmi26.zero import bench

    dev = dev or next(model.parameters()).device
    start = time.time()
    noise = state["noise"]
    panel = bench.load_panel(folds)
    s = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "inchikey14", "metric_key"])
    s = s[s["mol"].isin(set(panel.frame["mol"]))]
    by_mol = {m: g for m, g in s.groupby("mol")}
    z = np.load(pred, allow_pickle=False)
    row = {str(m): j for j, m in enumerate(z["mol"])}
    rng = np.random.default_rng(seed)
    chosen = []
    for role in ("gold", "silver", "bronze"):
        idx = np.array([i for i, (m, r, ok) in enumerate(zip(panel.frame["mol"], panel.frame["role"], panel.frame["readable"]))
                        if r == role and ok and str(m) in row], int)
        if role != "gold" and len(idx) > n_role:
            idx = np.sort(rng.choice(idx, n_role, replace=False))
        chosen += idx.tolist()
    gold = [i for i in chosen if panel.frame["role"].iloc[i] == "gold"]
    write = set(np.asarray(gold)[np.sort(rng.choice(len(gold), min(n_write, len(gold)), replace=False))].tolist()) if gold else set()
    kinds = ["true", *[f"sim{q}" for q in range(QUALITY)], "encoder"]
    gen = torch.Generator(device=dev).manual_seed(seed)
    model.eval()
    rows, tasks, wrote = [], [], []
    for count, i in enumerate(chosen):
        mol = panel.frame["mol"].iloc[i]
        j = row[str(mol)]
        truth = np.flatnonzero(zfp.unpack(panel.fp[i]))
        mass = float(z["mass"][j]) if np.isfinite(z["mass"][j]) else float(panel.frame["mass"].iloc[i])
        conds = {"true": condition_from_bits(rng.permutation(truth)), "encoder": condition_from_logits(z["z"][j].astype(np.float32))}
        for q in range(QUALITY):
            conds[f"sim{q}"] = corrupt(truth, noise, rng, q)
        rec = {"i": i, "role": panel.frame["role"].iloc[i], "bits": int(len(truth)),
               "shown": int((z["z"][j].astype(np.float32) >= math.log(TAU / (1 - TAU))).sum())}
        for k in kinds:
            rec.update({f"{k}_{a}": b for a, b in _places_of(conds[k], truth).items()})
        c0 = clean(panel.frame["smiles"].iloc[i], 0.0, 1e9)
        ids = vocab.encode(c0[1]) if c0 else None
        if cfg.kind == "g" and ids is not None and len(ids) <= MAX_LEN - 2:
            c = {k: torch.from_numpy(v).to(dev) for k, v in pack_conditions([conds[k] for k in kinds], [mass] * len(kinds)).items()}
            x = torch.tensor([[BOS] + ids + [EOS]], device=dev).expand(len(kinds), -1)
            with torch.no_grad(), _autocast(dev):
                mem, mask = model.memory(c["bits"], c["buckets"], c["mass"])
                logits = model(x[:, :-1], mem, mask)
            ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none").mean(1).cpu().numpy()
            rec.update({f"{k}_loss": float(v) for k, v in zip(kinds, ce)})
        rows.append(rec)
        if i in write:
            g = by_mol.get(mol)
            fast = frozenset(g.loc[g["metric_key"].isin(panel.answers[i]), "inchikey14"].dropna().astype(str)) if g is not None else frozenset()
            q = int(rng.integers(QUALITY))
            for k in ("true", f"sim{q}", "encoder"):
                df, st = generate(model, vocab, cfg.kind, conds[k], mass, state["canvas"], dev, width, samples, steps, guidance, gen)
                tasks.append((df["smiles"].tolist(), panel.answers[i], fast))
                wrote.append({"i": i, "bits": k if k in ("true", "encoder") else "sim", "right_mass": st["right_mass"], "valid": st["valid"]})
        if count and count % 100 == 0:
            log(f"probe: {count:,} of {len(chosen):,} molecules, {(time.time() - start) / 60:.1f} minutes")
    if procs > 1 and len(tasks) > 8:
        from multiprocessing import get_context

        with get_context("spawn").Pool(procs) as pool:
            places = pool.map(_place, tasks, chunksize=4)
    else:
        places = [_place(t) for t in tasks]
    t = pd.DataFrame(rows)
    w = pd.DataFrame(wrote)
    res = {"name": name, "kind": cfg.kind, "molecules": int(len(t)), "true_bits": float(t["bits"].median()) if len(t) else 0.0,
           "shown": float(t["shown"].median()) if len(t) else 0.0, "places": {}, "loss": {}, "written": {},
           "minutes": round((time.time() - start) / 60, 1)}
    for k in kinds:
        if len(t):
            res["places"][k] = {a: float(t[f"{k}_{a}"].median()) for a in ("filled", "true", "recall", "precision", "sure", "sure_true")}
        if len(t) and f"{k}_loss" in t:
            v = t[f"{k}_loss"].dropna().to_numpy()
            res["loss"][k] = {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)), "n": int(len(v))}
    if len(w):
        w["place"] = places
        for k in ("true", "sim", "encoder"):
            r = w[w["bits"] == k]
            res["written"][k] = {**_summary(r["place"].to_numpy()), "right_mass": float(r["right_mass"].mean()), "valid": float(r["valid"].mean())}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "probe.json").write_text(json.dumps(res, indent=1) + "\n")
        t.to_parquet(Path(out) / "probe_rows.parquet", index=False)
    return res


def probe_report(res: dict) -> list[str]:
    label = f"ZGEN {res.get('name') or res['kind']} probe"
    out = [f"{label} | {res['molecules']:,} panel molecules, medians; a molecule has {res['true_bits']:.0f} true bits and the encoder gives "
           f"{res['shown']:.0f} bits {TAU} or more; a condition has {MAX_BITS} places; the simulated bits: best quarter to worst"]
    sims = [f"sim{q}" for q in range(QUALITY)]
    pl = res["places"]
    if pl:
        def cell(k):
            p_ = pl[k]
            return (f"{p_['true']:.0f} true of {p_['filled']:.0f} filled ({p_['recall']:.0%} of the molecule's); sure places (0.7 or more) "
                    f"{p_['sure']:.0f}, true {p_['sure_true']:.0f}")
        out.append(f"{label} | the places, the encoder's bits: {cell('encoder')}")
        out.append(f"{label} | the places, simulated bits: " + " | ".join(cell(k) for k in sims))
    lo = res["loss"]
    if lo:
        out.append(f"{label} | loss per symbol on the right answer ({lo['encoder']['n']} molecules): true bits {lo['true']['median']:.2f} | simulated "
                   + " / ".join(f"{lo[k]['median']:.2f}" for k in sims)
                   + f" | the encoder's {lo['encoder']['median']:.2f} (a quarter under {lo['encoder']['q25']:.2f}, a quarter over {lo['encoder']['q75']:.2f})")
    wr = res["written"]
    if wr:
        def cell2(k):
            return (f"in 100 {wr[k]['in100']:.1%}, first {wr[k]['in1']:.1%}, MRR@25 {wr[k]['mrr25']:.3f}, writings of the query's mass "
                    f"{wr[k]['right_mass']:.0%}")
        out.append(f"{label} | written for {wr['encoder']['n']} gold molecules (the query's mass for all): true bits: {cell2('true')} | simulated bits: "
                   f"{cell2('sim')} | the encoder's bits: {cell2('encoder')}")
    out.append(f"{label} | {res['minutes']:.0f} minutes")
    return out


# ---- tuning on the encoder's own bits ------------------------------------------------------------------
def _panel_items(panel, z, vocab: Vocab, keep) -> list:
    """The panel molecules `keep` picks, each with the encoder's logits for it, the query's mass and its writing."""
    row = {str(m): j for j, m in enumerate(z["mol"])}
    items = []
    for i, (m, ok) in enumerate(zip(panel.frame["mol"], panel.frame["readable"])):
        if not ok or str(m) not in row or not keep(i):
            continue
        c = clean(panel.frame["smiles"].iloc[i], 0.0, 1e9)
        ids = vocab.encode(c[1]) if c else None
        if ids is None or len(ids) > MAX_LEN - 2:
            continue
        j = row[str(m)]
        mass = float(z["mass"][j]) if np.isfinite(z["mass"][j]) else float(panel.frame["mass"].iloc[i])
        items.append({"i": i, "smiles": c[1], "ids": ids, "z": z["z"][j].astype(np.float32), "mass": mass})
    return items


def _answer_loss(model, items: list, cfg: Config, dev, batch: int = 64) -> float:
    """G's loss per symbol on the right answers of `items`, with the encoder's bits (the median over the molecules)."""
    import torch
    import torch.nn.functional as F

    if cfg.kind != "g" or not items:
        return float("nan")
    out = []
    model.eval()
    for a in range(0, len(items), batch):
        part = items[a : a + batch]
        b = collate([{"ids": it["ids"], "cond": condition_from_logits(it["z"]), "mass": it["mass"], "len": len(it["ids"])} for it in part], "g")
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad(), _autocast(dev):
            mem, mask = model.memory(b["bits"], b["buckets"], b["mass"])
            logits = model(b["x"][:, :-1], mem, mask)
        ce = F.cross_entropy(logits.float().transpose(1, 2), b["x"][:, 1:], reduction="none", ignore_index=PAD)
        n = (b["x"][:, 1:] != PAD).sum(1).clamp(min=1)
        out += (ce.sum(1) / n).cpu().tolist()
    return float(np.median(out))


def tune(ckpt, data, pred, folds, out, holdout: int, steps: int = 3000, lr: float = 1e-4, batch: int = 128, real: float = 0.5,
         jitter: float = 0.3, workers: int = 8, seed: int = 0, device: str | None = None, test: dict | None = None,
         check: int = 500, with_before: bool = True) -> dict:
    """A trained generator learns the encoder's own errors: it trains on, half and half, the panel molecules outside
    fold `holdout` with the bits the encoder gave for them out of fold (their logits shaken a little, another
    writing every time) and the simulated examples it knows. Then the held fold, which no panel group shares with the
    others, says what that is worth: the same molecules written before and after, with the encoder's bits. Every
    `check` steps the held fold's loss on the right answer is read, which shows whether more steps would still help.
    with_before False: the held fold is written once, by the tuned weights only (the writings a whole panel needs)."""
    import torch
    from rdkit import Chem, RDLogger

    from casmi26.zero import bench

    RDLogger.DisableLog("rdApp.*")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    start = time.time()
    base, vocab, cfg, state = load(ckpt, dev)
    name = state.get("name", "") or cfg.kind
    table = Table(data)
    if state["tokens"] != table.vocab.tokens[len(SPECIAL):]:
        raise SystemExit(f"ZGEN FAILED: {ckpt} was trained with other symbols than {data} has")
    panel = bench.load_panel(folds)
    z = np.load(pred, allow_pickle=False)
    fold = panel.frame["fold"].to_numpy()
    items = _panel_items(panel, z, vocab, lambda i: int(fold[i]) != holdout)
    held = _panel_items(panel, z, vocab, lambda i: int(fold[i]) == holdout)
    whole = holdout < 0                                         # no fold is held: the weights for the test, with nothing to measure them on
    if len(items) < 50 or not (held or whole):
        raise SystemExit(f"ZGEN FAILED: {len(items)} panel molecules to train on and {len(held)} in fold {holdout}: nothing to measure")
    n_real = max(1, min(batch - 1, int(round(batch * real))))
    sim_cfg = Config(**{**asdict(cfg), "batch": batch - n_real})
    if sim_cfg.random_smiles < 0:
        sim_cfg.random_smiles = 0.9 if cfg.kind == "g" else 0.0
    if sim_cfg.uncond < 0:
        sim_cfg.uncond = 0.0 if cfg.kind == "g" else 0.1
    loader = torch.utils.data.DataLoader(make_stream(table, state["noise"], sim_cfg, seed + 7), batch_size=None, num_workers=workers,
                                         prefetch_factor=4 if workers else None)
    batches = iter(loader)
    rng = np.random.default_rng(seed)

    def real_batch() -> dict:
        got = []
        for k in rng.integers(len(items), size=n_real):
            it = items[int(k)]
            ids = None
            if rng.random() < sim_cfg.random_smiles:
                try:
                    ids = vocab.encode(Chem.MolToSmiles(Chem.MolFromSmiles(it["smiles"]), canonical=False, doRandom=True))
                except Exception:  # noqa: BLE001
                    ids = None
            if ids is None or len(ids) > MAX_LEN - 2:
                ids = it["ids"]
            zz = it["z"] + rng.normal(0.0, jitter, len(it["z"])).astype(np.float32) if jitter > 0 else it["z"]
            mass = it["mass"] * (1.0 + 1e-6 * float(rng.standard_normal()))
            got.append({"ids": ids, "cond": condition_from_logits(zz), "mass": mass,
                        "len": max(len(ids), canvas_length(mass, table.canvas)) if cfg.kind == "f" else len(ids)})
        return collate(got, cfg.kind)

    loss_before = _answer_loss(base, held, cfg, dev)
    model = copylib.deepcopy(base).train()
    ema = copylib.deepcopy(base).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    decay = [q for q in model.parameters() if q.ndim >= 2]
    rest = [q for q in model.parameters() if q.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.98))
    amp = dev.type == "cuda"
    log(f"{name}: tuning on {len(items):,} panel molecules with the encoder's bits, "
        + ("no fold held" if whole else f"fold {holdout} held ({len(held):,})") + f"; {steps:,} steps of "
        f"{n_real} such and {batch - n_real} simulated")
    curve, agg, last, along = [], [0.0, 0.0, 0], time.time(), []
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / 100.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        br = {k: v.to(dev) for k, v in real_batch().items()}
        bs = {k: v.to(dev, non_blocking=True) for k, v in next(batches).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lr_, ls_ = loss_of(model, br, cfg), loss_of(model, bs, cfg)
        loss = lr_ + ls_
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.995, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - k)
        agg[0] += float(lr_.detach()); agg[1] += float(ls_.detach()); agg[2] += 1
        if step == 1 or step == steps or time.time() - last >= 60:
            curve.append({"step": step, "real": round(agg[0] / agg[2], 4), "simulated": round(agg[1] / agg[2], 4)})
            log(f"step {step:,} of {steps:,} | loss with the encoder's bits {curve[-1]['real']:.4f} | simulated {curve[-1]['simulated']:.4f}")
            agg, last = [0.0, 0.0, 0], time.time()
        if cfg.kind == "g" and check > 0 and step % check == 0 and step < steps and held:
            along.append({"step": step, "loss": round(_answer_loss(ema, held, cfg, dev), 4)})
            log(f"step {step:,}: the held fold's loss on the right answer {along[-1]['loss']:.4f} (it was {loss_before:.4f})")
    stop = getattr(batches, "_shutdown_workers", None)
    if stop:
        stop()
    del batches, loader
    save(out / "gen.pt", ema, cfg, table, state["noise"], {"step": int(state.get("step", 0)) + steps, "name": name, "tuned": {"holdout": holdout, "steps": steps}})
    loss_after = _answer_loss(ema, held, cfg, dev)
    t = {"n_role": 120, "n_true": 0, **(test or {})}
    before = (margin_test(base, vocab, cfg, state["canvas"], pred, folds, out=None, seed=seed, dev=dev, name=name, fold=holdout, **t)
              if with_before and not whole else {"groups": {}})
    after = (margin_test(ema, vocab, cfg, state["canvas"], pred, folds, out=out, seed=seed, dev=dev, name=name, fold=holdout, **t)
             if not whole else {"groups": {}})
    res = {"name": name, "kind": cfg.kind, "holdout": holdout, "trained_on": len(items), "held": len(held), "steps": steps, "lr": lr,
           "batch": batch, "real": n_real, "jitter": jitter, "curve": curve, "held_loss": {"before": loss_before, "after": loss_after, "along": along},
           "before": before["groups"], "after": after["groups"], "minutes": round((time.time() - start) / 60, 1)}
    (out / "tune.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def tune_report(res: dict) -> list[str]:
    label = f"ZGEN {res['name']} tune, " + (f"fold {res['holdout']} held" if res["holdout"] >= 0 else "the whole panel (the weights for the test)")
    c = res["curve"]
    out = [f"{label} | trained on {res['trained_on']:,} panel molecules with the encoder's own bits ({res['real']} of {res['batch']} a step, the rest "
           f"simulated), {res['steps']:,} steps; loss with the encoder's bits {c[0]['real']:.2f} -> {c[-1]['real']:.2f}, simulated "
           f"{c[0]['simulated']:.2f} -> {c[-1]['simulated']:.2f}; {res['minutes']:.0f} minutes"]
    hl = res["held_loss"]
    if hl["before"] == hl["before"] and res["held"]:
        out.append(f"{label} | the held fold, never trained on ({res['held']:,} molecules): loss per symbol on the right answer with the encoder's "
                   f"bits {hl['before']:.2f} before -> {hl['after']:.2f} after"
                   + ("; along the way " + ", ".join(f"{a['loss']:.2f} at {a['step']:,}" for a in hl["along"]) if hl.get("along") else ""))
    for role in ("gold", "silver", "bronze", "all"):
        b, a = res["before"].get(f"encoder/{role}"), res["after"].get(f"encoder/{role}")
        if a and not b:
            out.append(f"{label} | written with the encoder's bits by the tuned weights, {role} ({a['n']}): in 100 {a['in100']:.1%}, in 10 "
                       f"{a['in10']:.1%}, first {a['in1']:.1%}, MRR@25 {a['mrr25']:.4f}; writings of the query's mass {a['right_mass']:.0%}; "
                       f"structures per molecule {a['structures']:.0f} (median)")
        if b and a:
            out.append(f"{label} | written with the encoder's bits, {role} ({a['n']}), before -> after: in 100 {b['in100']:.1%} -> {a['in100']:.1%}, "
                       f"in 10 {b['in10']:.1%} -> {a['in10']:.1%}, first {b['in1']:.1%} -> {a['in1']:.1%}, MRR@25 {b['mrr25']:.4f} -> "
                       f"{a['mrr25']:.4f}; writings of the query's mass {b['right_mass']:.0%} -> {a['right_mass']:.0%}")
    return out


# ---- what the writings add to the lists -------------------------------------------------------------------
WORTH_K = (1, 2, 3, 5, 10)         # the place of the list a generator's first writing may take
WORTH_N = (1, 2, 3, 5, 10, 20)     # how many of its writings go in
SURE_T = (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05)   # how sure the generator is of its first writing: its probability
SURE_K = (1, 2)                    # where the writings of a molecule it is sure of go
SURE_N = (1, 2, 3)                 # ... and how many of them


def merged_rr(p: np.ndarray, g: np.ndarray, wrote: np.ndarray, k: int, n: int, top: int = 25) -> np.ndarray:
    """The reciprocal rank of the answer in a list that takes the generator's first n writings from place k on.
    p: the answer's place in the list (0: not there); g: its place among the writings (0: not there); wrote: how many
    writings the molecule has. The list's structures from place k on move down by the writings that came in."""
    p, g = np.asarray(p, np.int64), np.asarray(g, np.int64)
    took = np.minimum(np.asarray(wrote, np.int64), n)
    p2 = np.where(p >= k, p + took, p)
    g2 = np.where((g > 0) & (g <= n), k + g - 1, 0)
    rr_p = np.where((p > 0) & (p2 <= top), 1.0 / np.maximum(p2, 1), 0.0)
    rr_g = np.where((g2 > 0) & (g2 <= top), 1.0 / np.maximum(g2, 1), 0.0)
    return np.maximum(rr_p, rr_g)


def sure_rr(p, g, wrote, conf, rule, top: int = 25) -> np.ndarray:
    """The reciprocal rank under a rule that reads how sure the generator is. rule = (t, k, n, k0, n0): a molecule
    whose first writing has probability t or more takes its first n writings from place k on; any other takes its
    first n0 from place k0 on (n0 = 0: its list stays as it is)."""
    t, k, n, k0, n0 = rule
    return np.where(np.asarray(conf) >= t, merged_rr(p, g, wrote, k, n, top), merged_rr(p, g, wrote, k0, n0, top))


def worth(writings: list, lists, folds, pred, out=None, procs: int = 8, top: int = 25) -> dict:
    """What the generator's writings (panel_gen.parquet of margin tests, each molecule written by weights that never
    saw it) would add to the lists the bench ranked (lists_rank4.parquet: one list per molecule and world). By world
    and role, over the molecules that have a list there and were written for: the lists' MRR@25; the most a gate could
    make of both (the better of the two lists, molecule by molecule); and the best plain rule, the generator's first n
    writings from place k on for every molecule alike (chosen on these same molecules, so a little flattering). The
    worlds are weighted by the bench's shares. An estimate: a writing that is already in the list is counted twice."""
    from casmi26.zero import bench

    start = time.time()
    panel = bench.load_panel(folds)
    at = panel.index()
    files = []
    for w in writings:
        w = Path(w)
        files += sorted(w.glob("*/panel_gen.parquet")) or sorted(w.glob("panel_gen.parquet")) if w.is_dir() else [w]
    if not files:
        raise SystemExit(f"ZGEN FAILED: no panel_gen.parquet under {', '.join(map(str, writings))}")
    g = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    g = g[g["mol"].isin(at)].sort_values(["mol", "place"])
    fold = panel.frame["fold"].to_numpy()
    z = np.load(pred, allow_pickle=False)
    known = {str(m) for m in z["mol"]}
    folds_done = sorted({int(fold[at[m]]) for m in g["mol"].unique()})
    asked = np.array([str(m) in known and int(f) in folds_done for m, f in zip(panel.frame["mol"], fold)], bool)
    s_ = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "inchikey14", "metric_key"])
    s_ = s_[s_["mol"].isin(set(g["mol"]))]
    by_mol = {m: t for m, t in s_.groupby("mol")}
    tasks, order, wrote = [], [], np.zeros(len(panel), np.int64)
    for m, t in g.groupby("mol", sort=False):
        i = at[m]
        wrote[i] = len(t)
        b = by_mol.get(m)
        fast = frozenset(b.loc[b["metric_key"].isin(panel.answers[i]), "inchikey14"].dropna().astype(str)) if b is not None else frozenset()
        tasks.append((t["smiles"].tolist()[:top], panel.answers[i], fast))
        order.append(i)
    if procs > 1 and len(tasks) > 8:
        from multiprocessing import get_context

        with get_context("spawn").Pool(procs) as pool:
            places = pool.map(_place, tasks, chunksize=8)
    else:
        places = [_place(t) for t in tasks]
    r_g = np.zeros(len(panel), np.int64)
    r_g[np.asarray(order, np.int64)] = places
    conf = np.zeros(len(panel))                                # the probability the generator gives its first writing
    for m, sc in g.drop_duplicates("mol")[["mol", "score"]].itertuples(index=False):
        conf[at[m]] = math.exp(min(float(sc), 0.0))
    ls = pd.read_parquet(lists, columns=["mol", "world", "metric_key", "rank"])
    ls = ls[ls["mol"].isin(at)]
    role = panel.frame["role"].to_numpy()
    res = {"molecules": int(asked.sum()), "folds": folds_done, "files": len(files), "worlds": {}, "alone": {}, "rules": {}}
    for r in ("gold", "silver", "bronze", "every"):
        sel = asked & ((role == r) | (r == "every"))
        if sel.any():
            rr = np.where((r_g[sel] > 0) & (r_g[sel] <= top), 1.0 / np.maximum(r_g[sel], 1), 0.0)
            res["alone"][r] = {"n": int(sel.sum()), "mrr": float(rr.mean()), "first": float((r_g[sel] == 1).mean()),
                               "found": float((r_g[sel] > 0).mean()), "wrote": float((wrote[sel] > 0).mean())}
    per = {}                                                   # (world, role) -> the molecules' places
    which = {}                                                 # (world, role) -> those molecules
    listed = np.zeros(len(panel), bool)
    for w, lw in ls.groupby("world"):
        has = np.zeros(len(panel), bool)
        has[[at[m] for m in lw["mol"].unique()]] = True
        listed |= has
        head = lw[lw["rank"] <= top]
        hit = np.fromiter((k in panel.answers[at[m]] for m, k in zip(head["mol"], head["metric_key"])), bool, len(head))
        r_p = np.zeros(len(panel), np.int64)
        for m, r in head[hit].groupby("mol")["rank"].min().items():
            r_p[at[m]] = int(r)
        res["worlds"][w] = {}
        for r in ("gold", "silver", "bronze", "every"):
            sel = asked & has & ((role == r) | (r == "every"))
            if not sel.any():
                continue
            p_, g_, n_ = r_p[sel], r_g[sel], wrote[sel]
            per[(w, r)] = (p_, g_, n_)
            which[(w, r)] = np.flatnonzero(sel)
            base = np.where(p_ > 0, 1.0 / np.maximum(p_, 1), 0.0)
            alone = np.where(g_ > 0, 1.0 / np.maximum(g_, 1), 0.0)
            res["worlds"][w][r] = {"n": int(sel.sum()), "lists": float(base.mean()), "oracle": float(np.maximum(base, alone).mean()),
                                   "only_writings": float(((p_ == 0) & (g_ > 0)).mean()), "found": float((p_ > 0).mean())}
    # world E: the answer is in no database and is no derivative, so no list holds it; only what is written can
    if "E" not in res["worlds"] and bench.QUOTA.get("E", 0.0) > 0 and listed.any():
        res["worlds"]["E"] = {}
        for r in ("gold", "silver", "bronze", "every"):
            sel = asked & listed & ((role == r) | (r == "every"))
            if not sel.any():
                continue
            g_ = r_g[sel]
            per[("E", r)] = (np.zeros(int(sel.sum()), np.int64), g_, wrote[sel])
            which[("E", r)] = np.flatnonzero(sel)
            alone = np.where(g_ > 0, 1.0 / np.maximum(g_, 1), 0.0)
            res["worlds"]["E"][r] = {"n": int(sel.sum()), "lists": 0.0, "oracle": float(alone.mean()), "only_writings": float((g_ > 0).mean()),
                                     "found": 0.0, "construct": True}
    quota = {w: bench.QUOTA.get(w, 0.0) for w in res["worlds"]}
    res["board"] = {}
    for r in ("gold", "silver", "bronze", "every"):
        have = [w for w in res["worlds"] if r in res["worlds"][w] and quota[w] > 0]
        if not have:
            continue
        tot = sum(quota[w] for w in have)
        mix = lambda f: float(sum(quota[w] * f(w) for w in have) / tot)  # noqa: E731
        rules = {(k, n): mix(lambda w: float(merged_rr(*per[(w, r)], k, n, top).mean())) for k in WORTH_K for n in WORTH_N}
        (k, n), best = max(rules.items(), key=lambda kv: kv[1])
        res["board"][r] = {"lists": mix(lambda w: res["worlds"][w][r]["lists"]), "oracle": mix(lambda w: res["worlds"][w][r]["oracle"]),
                           "rule": best, "k": k, "n": n, "worlds": "".join(have)}
        res["rules"][r] = {f"{k}/{n}": round(v, 4) for (k, n), v in rules.items()}
        for w in have:
            res["worlds"][w][r]["rule"] = float(merged_rr(*per[(w, r)], k, n, top).mean())
    # ---- the rules that read how sure the generator is of its first writing
    res["sure"] = {}
    low = [(1, 0)] + [(k, n) for k in WORTH_K for n in WORTH_N]
    rules_s = [(t, k, n, k0, n0) for t in SURE_T for k in SURE_K for n in SURE_N for k0, n0 in low]
    half = fold.astype(np.int64) % 2                                            # the rule chosen on the folds of one parity is measured on the others
    for r in ("gold", "every"):
        have = [w for w in res["worlds"] if (w, r) in per and quota[w] > 0]
        if not have:
            continue
        tot = sum(quota[w] for w in have)
        table = {w: ({kn: merged_rr(*per[(w, r)], *kn, top) for kn in set(low) | {(k, n) for k in SURE_K for n in SURE_N}},
                     conf[which[(w, r)]], half[which[(w, r)]]) for w in have}

        def value(rule, side=None, table=table, have=have, tot=tot):
            t, k, n, k0, n0 = rule
            out_ = 0.0
            for w in have:
                rr, c, h = table[w]
                v = np.where(c >= t, rr[(k, n)], rr[(k0, n0)])
                v = v if side is None else v[h == side]
                out_ += quota[w] * (float(v.mean()) if len(v) else 0.0)
            return out_ / tot

        still = (2.0, 1, 1, 1, 0)                              # nobody is that sure: every list stays as it is
        best = max(rules_s, key=value)
        held = []
        for side in (0, 1):
            pick = max(rules_s, key=lambda rule, side=side: value(rule, side))
            held.append(value(pick, 1 - side) - value(still, 1 - side))
        any_w = max(have, key=lambda w: len(which[(w, r)]))
        idx = which[(any_w, r)]
        res["sure"][r] = {"rule": list(best), "value": value(best), "lists": value(still), "held": float(np.mean(held)), "worlds": "".join(have),
                          "plain": max(value((2.0, 1, 1, k0, n0)) for k0, n0 in low),
                          "levels": [{"t": t, "share": float((conf[idx] >= t).mean()),
                                      "first": float((r_g[idx][conf[idx] >= t] == 1).mean()) if (conf[idx] >= t).any() else 0.0} for t in SURE_T],
                          "by_world": {w: float(np.where(table[w][1] >= best[0], table[w][0][(best[1], best[2])], table[w][0][(best[3], best[4])]).mean()
                                                - table[w][0][(1, 0)].mean()) for w in have}}
    res["minutes"] = round((time.time() - start) / 60, 1)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def worth_report(res: dict) -> list[str]:
    label = "ZGEN worth"
    out = [f"{label} | {res['molecules']:,} panel molecules of the folds {', '.join(map(str, res['folds']))}, each written by weights that "
           f"never saw it ({res['files']} files)"]
    for r, a in res["alone"].items():
        out.append(f"{label} | the writings alone, {r} ({a['n']:,}): MRR@25 {a['mrr']:.4f}, the answer first {a['first']:.1%}, among the "
                   f"first 25 {a['found']:.1%}; a writing of the query's mass for {a['wrote']:.1%}")
    for r in ("gold", "every"):
        b = res["board"].get(r)
        if not b:
            continue
        for w, d in res["worlds"].items():
            v = d.get(r)
            if v and "rule" in v:
                out.append(f"{label} | {r}, world {w} ({v['n']:,} molecules): the lists {v['lists']:.4f} | the better of the two, molecule by "
                           f"molecule {v['oracle']:.4f} ({v['oracle'] - v['lists']:+.4f}) | the rule {v['rule']:.4f} ({v['rule'] - v['lists']:+.4f}) | "
                           f"the answer only among the writings for {v['only_writings']:.1%}")
        out.append(f"{label} | {r}, on the board's scale (worlds {b['worlds']} by their shares): the lists {b['lists']:.4f} | the most a gate "
                   f"could make of both {b['oracle']:.4f} ({b['oracle'] - b['lists']:+.4f}) | the best plain rule, the first {b['n']} writings "
                   f"from place {b['k']} on: {b['rule']:.4f} ({b['rule'] - b['lists']:+.4f})")
    for r, v in (res.get("sure") or {}).items():
        t, k, n, k0, n0 = v["rule"]
        out.append(f"{label} | how sure the generator is, {r}: " + "; ".join(
            f">= {lv['t']:g}: {lv['share']:.1%} of the molecules, its first writing the answer for {lv['first']:.0%}" for lv in v["levels"]
            if lv["t"] in (0.9, 0.7, 0.5, 0.3, 0.1)))
        out.append(f"{label} | {r}, on the board's scale with the worlds {v['worlds']}: the lists {v['lists']:.4f} | the best plain rule "
                   f"{v['plain']:.4f} ({v['plain'] - v['lists']:+.4f}) | the best rule by sureness {v['value']:.4f} ({v['value'] - v['lists']:+.4f}): "
                   f"sure at {t:g} or more, the first {n} writings from place {k} on; the others "
                   + (f"the first {n0} from place {k0} on" if n0 else "keep their list")
                   + f" | chosen on half the folds and measured on the other half: {v['held']:+.4f} | by world: "
                   + ", ".join(f"{w} {d:+.4f}" for w, d in v["by_world"].items()))
    out.append(f"{label} | {res['minutes']:.0f} minutes")
    return out


def noise_from(pred, folds) -> dict:
    """The noise tables from the encoder's out-of-fold predictions on the panel, gold left out."""
    from casmi26.zero import bench

    panel = bench.load_panel(folds)
    z = np.load(pred, allow_pickle=False)
    row = {str(m): j for j, m in enumerate(z["mol"])}
    use = [(i, row[str(m)]) for i, (m, r, ok) in enumerate(zip(panel.frame["mol"], panel.frame["role"], panel.frame["readable"]))
           if r != "gold" and ok and str(m) in row]
    if len(use) < 50:
        log(f"only {len(use)} panel molecules with predictions: the default noise")
        return default_noise()
    truth = zfp.unpack(panel.fp[[i for i, _ in use]]) > 0.5
    prob = 1.0 / (1.0 + np.exp(-z["z"][[j for _, j in use]].astype(np.float32)))
    return fit_noise(truth, prob)


def noise_report(noise: dict) -> str:
    if not noise.get("n"):
        return "ZGEN noise: the default tables (no predictions of the encoder were given)"
    on, off = noise["on"], noise["off"]
    shown = 1.0 - on[..., 0].mean(1)
    sure = on[..., 7:].sum(-1).mean(1)
    false = off[..., 1:].sum(-1).mean(1) * zfp.NBITS
    return ("ZGEN noise: from the encoder on " + f"{noise['n']:,} panel molecules, best quarter to worst: a true bit is shown "
            + " / ".join(f"{x:.0%}" for x in shown) + ", given 0.7 or more " + " / ".join(f"{x:.0%}" for x in sure)
            + "; false bits shown per molecule " + " / ".join(f"{x:.0f}" for x in false))


def held_check(model, table: Table, cfg: Config, dev, n: int = 48, seed: int = 0) -> dict:
    """With their true bits, how many held structures the generator writes back (first place / anywhere)."""
    from rdkit import Chem, RDLogger

    import torch

    RDLogger.DisableLog("rdApp.*")
    idx = np.flatnonzero(table.held)
    idx = idx[np.random.default_rng(seed).permutation(len(idx))[:n]]
    gen = zfp._generator()
    g = torch.Generator(device=dev).manual_seed(seed)
    first = anywhere = 0
    valid = []
    for i in idx:
        canon = table.smiles(int(i))
        mol = Chem.MolFromSmiles(canon)
        cond = condition_from_bits(np.flatnonzero(gen.GetFingerprintAsNumPy(mol)))
        df, st = generate(model, table.vocab, cfg.kind, cond, float(table.mass[i]), table.canvas, dev, width=16, samples=24, steps=32,
                          generator=g)
        valid.append(st["valid"])
        got = df["smiles"].tolist()
        first += bool(got) and got[0] == canon
        anywhere += canon in got
    n = max(len(idx), 1)
    return {"n": int(len(idx)), "first": first / n, "anywhere": anywhere / n, "valid": float(np.mean(valid)) if valid else 0.0}


def train(data, out, kind: str = "g", minutes: float = 765.0, steps: int = 0, pred=None, folds=None, workers: int = 8, seed: int = 0,
          device: str | None = None, check_minutes: float = 90.0, overrides: dict | None = None, test: dict | None = None,
          name: str = "", resume: bool = False, save_minutes: float = 30.0, init=None, real=None, real_share: float = 0.75) -> dict:
    """resume: when OUT/gen.pt is there (a run the node cut short), the training goes on from those weights, and the
    minutes they were trained for count as done. The weights are saved every save_minutes, so that is the most a cut costs.
    init: the weights of another run to start from (its network; the minutes are all this run's): a second phase.
    real: held_cond.npz files of a cross-fit of the encoder (load_real, needs folds): real_share of the examples are
    then training molecules with the bits an encoder that never saw them gave, the rest the table's with simulated mistakes."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    table = Table(data)
    start = None
    if init and not (resume and (out / "gen.pt").exists()):
        start = torch.load(init, map_location="cpu", weights_only=False)
        if start["cfg"]["kind"] != kind or start["tokens"] != table.vocab.tokens[len(SPECIAL):]:
            raise SystemExit(f"ZGEN FAILED: {init} is a {start['cfg']['kind']} of other symbols than {data} has: it cannot start a {kind}")
        overrides = {**{k: start["cfg"][k] for k in ("dim", "layers", "heads", "ff", "cond_layers")}, **(overrides or {})}
    if real and not folds:
        raise SystemExit("ZGEN FAILED: the encoder's conditions for training molecules (--real) need the split (--folds)")
    if not 0 <= real_share <= 1:
        raise SystemExit(f"ZGEN FAILED: --real-share is a share from 0 to 1, not {real_share}")
    cfg = Config(kind=kind, vocab=len(table.vocab), **(overrides or {}))
    if cfg.random_smiles < 0:      # F writes every position at once: one writing per structure, or it would mix several
        cfg.random_smiles = 0.9 if kind == "g" else 0.0
    if cfg.uncond < 0:
        cfg.uncond = 0.0 if kind == "g" else 0.1
    noise = noise_from(pred, folds) if pred and folds and Path(pred).exists() else default_noise()
    print(noise_report(noise), flush=True)
    model = build_model(cfg).to(dev)
    step0, seen0, past = 0, 0, 0.0          # past: the seconds trained before this launch; None until they are measured
    if resume and (out / "gen.pt").exists():
        old = torch.load(out / "gen.pt", map_location="cpu", weights_only=False)
        was = Config(**old["cfg"])
        same = all(getattr(was, k) == getattr(cfg, k) for k in ("kind", "dim", "layers", "heads", "ff", "cond_layers", "vocab"))
        if not same or old["tokens"] != table.vocab.tokens[len(SPECIAL):]:
            raise SystemExit(f"ZGEN FAILED: {out / 'gen.pt'} is another model ({was.kind}, {was.dim} wide, {was.layers} layers, "
                             f"{was.vocab} symbols): it cannot be trained on as {kind}. Move it away to start again")
        model.load_state_dict(old["model"])
        step0 = int(old.get("step", 0))
        seen0 = int(old.get("seen", step0 * cfg.batch))
        past = float(old["seconds"]) if old.get("seconds") is not None else None
        log(f"{name or kind}: the training goes on from {out / 'gen.pt'}: step {step0:,}"
            + (f", {past / 60:.0f} minutes done" if past is not None else ", its minutes are measured from the first steps"))
        del old
    elif start is not None:
        model.load_state_dict(start["model"])
        step0 = int(start.get("step", 0))
        seen0 = int(start.get("seen", step0 * cfg.batch))
        log(f"{name or kind}: a second phase, from the weights of {init} (step {step0:,}); the minutes are all this run's")
    start = None
    real = load_real(real, folds, table.vocab) if real else None
    if real is not None:
        if not len(real["ids"]):
            raise SystemExit("ZGEN FAILED: none of the molecules of --real can be written with this vocabulary")
        log(f"{name or kind}: {len(real['ids']):,} training molecules with the bits an encoder that never saw them gave ({real['asked']:,} in "
            f"{real['files']} files, {real['bits'].shape[1]} conditions each): {real_share:.0%} of the examples; the rest are the table's "
            "structures with simulated mistakes")
    ema = copylib.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in model.parameters())
    log(f"{name or kind}: {'one symbol at a time' if kind == 'g' else 'flow matching'}, {params / 1e6:.1f} million parameters, "
        f"{len(table):,} structures, {len(table.vocab)} symbols, {minutes:.0f} minutes on {dev}")
    decay = [p for n_, p in model.named_parameters() if p.ndim >= 2]
    rest = [p for n_, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=cfg.lr,
                            betas=(0.9, 0.98))
    stream = make_stream(table, noise, cfg, seed + step0, real, real_share)          # after a cut, other examples than the first time
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                                         persistent_workers=False)
    amp = dev.type == "cuda"
    budget = minutes * 60.0
    t0 = last = last_save = time.time()
    next_check = check_minutes * 60.0
    step, seen, agg, since, mark = step0, seen0, 0.0, 0, 0.0
    if steps and past is None:
        past = 0.0                                     # a run counted in steps needs no minutes
    curve = []
    model.train()
    batches = iter(loader)

    def extra(now: float) -> dict:
        return {"step": step, "name": name, "seen": seen, "seconds": round((past or 0.0) + now - t0, 1)}

    while True:
        elapsed = time.time() - t0
        if past is None and step - step0 == PACE[0]:
            mark = elapsed                             # the loader's first seconds are not the pace
        if past is None and step - step0 >= PACE[1]:   # weights saved before the minutes were kept: at this pace, their steps took
            past = step0 * (elapsed - mark) / (PACE[1] - PACE[0])
            log(f"{name or kind}: at this pace the {step0:,} steps before took {past / 60:.0f} minutes: they count as done")
        frac = step / steps if steps else ((past or 0.0) + elapsed) / max(budget, 1e-9)
        if frac >= 1.0 and not (past is None and step0):
            break
        frac = min(frac, 1.0)
        lr = cfg.lr * (frac / cfg.warmup if frac < cfg.warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup))))
        if step0:
            lr *= min(1.0, (step - step0 + 1) / 300.0)             # the optimiser starts again: its first steps are small
        for group in opt.param_groups:
            group["lr"] = lr
        b = {k: v.to(dev, non_blocking=True) for k, v in next(batches).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_of(model, b, cfg)
        if not torch.isfinite(loss):
            log(f"step {step:,}: the loss is not a number, the batch is skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(cfg.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - k)
        step += 1
        seen += b["x"].shape[0]
        agg += float(loss.detach())
        since += 1
        now = time.time()
        if now - last >= 120 or step == step0 + 1:
            log(f"step {step:,} | loss {agg / since:.4f} | {(seen - seen0) / max(now - t0, 1e-9):,.0f} structures/s | lr {lr:.2e} | "
                f"{((past or 0.0) + now - t0) / 60:.0f} of {minutes:.0f} minutes")
            curve.append({"step": step, "minutes": round(((past or 0.0) + now - t0) / 60, 1), "loss": round(agg / since, 4)})
            agg, since, last = 0.0, 0, now
        if now - t0 >= next_check:
            next_check += check_minutes * 60.0
            c = held_check(ema, table, cfg, dev, seed=seed)
            if curve:
                curve[-1].update({"held_first": c["first"], "held_anywhere": c["anywhere"]})
            log(f"step {step:,} | held structures, true bits ({c['n']}): written first {c['first']:.0%}, written at all {c['anywhere']:.0%}, "
                f"writings readable {c['valid']:.0%}")
            save(out / "gen.pt", ema, cfg, table, noise, extra(time.time()))
            last_save = time.time()
            model.train()
        elif now - last_save >= save_minutes * 60.0:
            save(out / "gen.pt", ema, cfg, table, noise, extra(now))
            last_save = now
    stop = getattr(batches, "_shutdown_workers", None)          # the stream is endless: its workers are told to stop
    if stop:
        stop()
    del batches, loader
    end = time.time()
    check = held_check(ema, table, cfg, dev, seed=seed)
    save(out / "gen.pt", ema, cfg, table, noise, extra(end))
    res = {"name": name, "kind": kind, "steps": step, "structures_seen": seen, "minutes": round(((past or 0.0) + end - t0) / 60, 1),
           "parameters": params, "per_second": round((seen - seen0) / max(end - t0, 1e-9)), "held": check, "curve": curve, "cfg": asdict(cfg),
           "noise_n": noise.get("n", 0), "resumed_at_step": step0,
           "real": {"molecules": len(real["ids"]), "share": real_share} if real is not None else None, "init": str(init) if init else None}
    label = f"{name or kind} ({'one symbol at a time' if kind == 'g' else 'flow matching'})"
    print(f"ZGEN {label}: {step:,} steps, {seen / 1e6:.1f} million examples ({seen / max(len(table), 1):.1f} passes) in {res['minutes']:.0f} "
          f"minutes, {res['per_second']:,} structures/s, {params / 1e6:.1f} million parameters"
          + (f"; cut once and taken up again at step {step0:,}" if step0 else ""), flush=True)
    print(f"ZGEN {label} | held structures with their true bits ({check['n']}): written first {check['first']:.0%}, written at all "
          f"{check['anywhere']:.0%}, writings readable {check['valid']:.0%}", flush=True)
    (out / "gen.json").write_text(json.dumps(res, indent=1) + "\n")     # the model is whole: the margin test can be run again alone
    if pred and folds and Path(pred).exists():
        m = margin_test(ema, table.vocab, cfg, table.canvas, pred, folds, out=out, seed=seed, dev=dev, name=name, **(test or {}))
        res["margin"] = m
        for line in margin_report(m):
            print(line, flush=True)
        (out / "gen.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"done: {out}")
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--folds", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--pubchem", default=None)
    d.add_argument("--coconut", default=None)
    d.add_argument("--pubchem-n", type=int, default=10_000_000)
    d.add_argument("--procs", type=int, default=8)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--np", type=int, default=1, help="0: no NP-likeness (faster; every PubChem structure is drawn alike)")
    d.add_argument("--min-count", type=int, default=20)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--kind", choices=("g", "f"), required=True)
    t.add_argument("--name", default="")
    t.add_argument("--minutes", type=float, default=765.0)
    t.add_argument("--steps", type=int, default=0, help="stop after this many steps instead of the minutes (tests)")
    t.add_argument("--pred", default=None, help="the encoder's panel_pred_fold.npz: the noise tables and the margin test")
    t.add_argument("--folds", default=None)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    t.add_argument("--check-minutes", type=float, default=90.0)
    t.add_argument("--save-minutes", type=float, default=30.0, help="the weights are saved this often: what a cut of the job costs at most")
    t.add_argument("--resume", action="store_true", help="go on from OUT/gen.pt when it is there (a run the node cut short)")
    t.add_argument("--init", default=None, help="the weights of another run to start from: a second phase with minutes of its own")
    t.add_argument("--real", nargs="+", default=None, help="held_cond.npz files of the encoder's cross-fit (casmi26.zero.encoder --hold)")
    t.add_argument("--real-share", type=float, default=0.75, help="the share of the examples that carry such a condition")
    for name, kind in (("dim", int), ("layers", int), ("heads", int), ("ff", int), ("batch", int), ("lr", float), ("np-weight", float)):
        t.add_argument(f"--{name}", type=kind, default=None)
    m = sub.add_parser("margin")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--pred", required=True)
    m.add_argument("--folds", required=True)
    m.add_argument("--out", default=None)
    m.add_argument("--device", default=None)
    m.add_argument("--hold", action="store_true", help="G's beam held to the query's mass (casmi26.zero.massbeam)")
    pr = sub.add_parser("probe")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--pred", required=True)
    pr.add_argument("--folds", required=True)
    pr.add_argument("--out", default=None)
    pr.add_argument("--device", default=None)
    pr.add_argument("--n-write", type=int, default=None, help="gold molecules the generator writes for, with each kind of bits (default 60)")
    wo = sub.add_parser("worth")
    wo.add_argument("--writings", nargs="+", required=True, help="folders that hold FOLD/panel_gen.parquet, or such files")
    wo.add_argument("--lists", required=True, help="the lists the bench ranked (lists_rank4.parquet of a rank run)")
    wo.add_argument("--folds", required=True)
    wo.add_argument("--pred", required=True)
    wo.add_argument("--out", default=None)
    wo.add_argument("--procs", type=int, default=8)
    tu = sub.add_parser("tune")
    tu.add_argument("--ckpt", required=True)
    tu.add_argument("--data", required=True)
    tu.add_argument("--pred", required=True)
    tu.add_argument("--folds", required=True)
    tu.add_argument("--out", required=True)
    tu.add_argument("--holdout", type=int, required=True, help="the fold of the panel that is not trained on and says what the tuning is worth; "
                    "-1: none, the weights for the test")
    tu.add_argument("--steps", type=int, default=3000)
    tu.add_argument("--lr", type=float, default=1e-4)
    tu.add_argument("--check", type=int, default=500, help="steps between two readings of the held fold's loss")
    tu.add_argument("--no-before", action="store_true", help="the held fold is written by the tuned weights only")
    tu.add_argument("--batch", type=int, default=128)
    tu.add_argument("--real", type=float, default=0.5, help="the share of a step's examples that carry the encoder's own bits")
    tu.add_argument("--jitter", type=float, default=0.3)
    tu.add_argument("--workers", type=int, default=8)
    tu.add_argument("--seed", type=int, default=0)
    tu.add_argument("--device", default=None)
    for p in (t, m, pr, tu):
        p.add_argument("--test-n", type=int, default=None, help="silver and bronze molecules of the margin test (gold: all)")
        p.add_argument("--test-true", type=int, default=None)
        p.add_argument("--test-gold", type=int, default=None, help="gold molecules of the margin test (default: all; rehearsals take a few)")
        p.add_argument("--width", type=int, default=None)
        p.add_argument("--samples", type=int, default=None)
        p.add_argument("--flow-steps", type=int, default=None)
        p.add_argument("--guidance", type=float, default=None)
        p.add_argument("--procs", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "data":
        build_data(a.folds, a.out, a.pubchem, a.coconut, a.pubchem_n, a.procs, a.seed, bool(a.np), a.min_count)
        return
    if a.cmd == "worth":
        for line in worth_report(worth(a.writings, a.lists, a.folds, a.pred, a.out, a.procs)):
            print(line, flush=True)
        return
    test = {k: v for k, v in (("n_role", a.test_n), ("n_true", a.test_true), ("n_gold", a.test_gold), ("width", a.width),
                              ("samples", a.samples), ("steps", a.flow_steps), ("guidance", a.guidance), ("procs", a.procs)) if v is not None}
    if a.cmd == "tune":
        keep = {k: v for k, v in test.items() if k in ("n_role", "n_true", "n_gold", "width", "samples", "steps", "guidance", "procs")}
        for line in tune_report(tune(a.ckpt, a.data, a.pred, a.folds, a.out, a.holdout, a.steps, a.lr, a.batch, a.real, a.jitter, a.workers,
                                     a.seed, a.device, keep, a.check, not a.no_before)):
            print(line, flush=True)
        return
    if a.cmd == "train":
        over = {k: v for k, v in (("dim", a.dim), ("layers", a.layers), ("heads", a.heads), ("ff", a.ff), ("batch", a.batch), ("lr", a.lr),
                                  ("np_weight", a.np_weight)) if v is not None}
        train(a.data, a.out, a.kind, a.minutes, a.steps, a.pred, a.folds, a.workers, a.seed, a.device, a.check_minutes, over, test, a.name,
              resume=a.resume, save_minutes=a.save_minutes, init=a.init, real=a.real, real_share=a.real_share)
        return
    import torch

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, vocab, cfg, state = load(a.ckpt, dev)
    if a.cmd == "probe":
        keep = {k: v for k, v in test.items() if k in ("n_role", "width", "samples", "steps", "guidance", "procs")}
        if a.n_write is not None:
            keep["n_write"] = a.n_write
        for line in probe_report(probe(model, vocab, cfg, state, a.pred, a.folds, out=a.out, dev=dev, name=state.get("name", ""), **keep)):
            print(line, flush=True)
        return
    res = margin_test(model, vocab, cfg, state["canvas"], a.pred, a.folds, out=a.out, dev=dev, name=state.get("name", ""), hold=a.hold, **test)
    for line in margin_report(res):
        print(line, flush=True)


if __name__ == "__main__":
    cli()
