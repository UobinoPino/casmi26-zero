"""MS2Mol-style de novo model: a transformer that reads an MS/MS spectrum and writes the molecule as SMILES.

Enveda's MS2Mol (a sequence-to-sequence transformer) is not released; this is our version, trained on the Enveda
timsTOF spectra exported for DiffMS (cluster/diffms_export.py: one entry per structure, its spectra merged, each peak
assigned a fragment formula by DiffMS's own code; Murcko-scaffold split).

  encoder  one token per peak (up to MAX_PEAKS, strongest first): fragment formula, neutral loss (precursor formula
           minus fragment), intensity, m/z; plus one token for the precursor formula. No positions (a set).
  decoder  SMILES tokens (stereo removed: the metric compares InChIKey first blocks), trained on randomised SMILES
           (augmentation: every epoch writes each molecule a different way).
  search   beam search constrained to the formula: a token that would exceed the formula's count of any heavy atom
           is not allowed, and the end token only when every heavy-atom count is met; finished SMILES must parse and
           match the full formula (hydrogens too). Candidates ranked by length-normalised log-probability, unique by
           InChIKey first block, top 25.

  python ms2mol.py train --data DATA --out RUN [--epochs 30] [--batch 128]
  python ms2mol.py eval  --data DATA --ckpt RUN/best.pt --out RUN/eval [--split test] [--beam 25] [--limit N]
                         [--formulas DATA/formulas_test.tsv --nform 2]   (formulas found from the spectrum, as on Kaggle)
Written for Python 3.9 (DiffMS's environment): torch, rdkit, numpy, pandas.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ELEM = ["C", "H", "N", "O", "P", "S", "F", "Cl"]
HEAVY = [e for e in ELEM if e != "H"]
MAX_PEAKS, MAX_LEN = 64, 160
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
TOKEN_RE = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
ATOM_RE = re.compile(r"Cl|Br|[A-Z][a-z]?|[cnosp]")


# ---------------------------------------------------------------- chemistry helpers
def formula_vec(f: str) -> np.ndarray:
    v = np.zeros(len(ELEM), np.float32)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f or ""):
        if el in ELEM:
            v[ELEM.index(el)] += int(n) if n else 1
    return v


def tokenize(smi: str) -> list:
    toks = TOKEN_RE.findall(smi)
    return toks if "".join(toks) == smi else None


def token_heavy(tok: str) -> np.ndarray:
    """Heavy atoms a SMILES token adds (an atom token, bracket atoms included; 0 for bonds, rings, branches)."""
    v = np.zeros(len(HEAVY), np.float32)
    if tok in SPECIAL:
        return v
    body = tok[1:-1] if tok.startswith("[") else tok
    if tok.startswith("["):                         # [nH], [C@@H], [N+], [O-]: the element after any isotope digits
        m = re.match(r"\d*(Cl|Br|[A-Z][a-z]?|[cnosp])", body)
        sym = m.group(1) if m else None
    else:
        sym = body if ATOM_RE.fullmatch(body) else None
    if sym:
        sym = sym.capitalize() if sym in "cnosp" else sym
        if sym in HEAVY:
            v[HEAVY.index(sym)] = 1
        else:
            v[:] = 1e6                              # an element outside the formula alphabet: never allowed
    return v


def plain_smiles(smi: str, random: bool = False):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToSmiles(m, isomericSmiles=False, doRandom=random, canonical=not random)
    except Exception:
        return None


def ik14(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None


# ---------------------------------------------------------------- data
MIST_ION = {"[M+NH4]+": "[M+H3N+H]+"}                                  # DiffMS's name for it
ADDUCTS2 = ["[M+H]+", "[M+Na]+"]                                       # m2
ADDUCTS5 = ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+"]       # m3 onwards
N_META = len(ADDUCTS2) + 6                                             # m2's acquisition size


def n_meta(adducts) -> int:
    return len(adducts) + 6


def model_adducts(model) -> list:
    """The adducts a model's acquisition tokens know (from its input size; none for m1)."""
    k = model.cfg.get("n_feat", N_FEAT) - N_FEAT - 6
    return ADDUCTS5 if k == len(ADDUCTS5) else ADDUCTS2


def meta_vec(adduct, instrument, lib, ce, adducts=ADDUCTS2) -> np.ndarray:
    """The acquisition, given to every token: adduct ([M+H]+ / [M+Na]+), instrument class (orbitrap / tof / other),
    whether the spectrum is Enveda's own (the hidden test is), collision energy / 100 (0 and a flag when unknown)."""
    ce = float(ce) if ce is not None and np.isfinite(float(ce)) else None
    return np.array([adduct == a for a in adducts] + [instrument == "orbitrap", instrument == "tof",
                     instrument not in ("orbitrap", "tof"), str(lib).startswith("enveda"),
                     (ce or 0.0) / 100.0, ce is None], np.float32)


def structure_only_tokens(formula: str, adducts) -> np.ndarray:
    """A database structure with no spectrum: only the precursor token (its formula), the acquisition all
    'unknown' (no adduct, instrument other, not Enveda, no energy). Teaches the decoder which structures exist."""
    return peak_tokens(None, formula_vec(formula), meta_vec("", "other", "", float("nan"), adducts))


def peak_tokens(sub: dict, prec: np.ndarray, meta: np.ndarray = None) -> np.ndarray:
    """(n, F) features: the precursor token first, then up to MAX_PEAKS peaks by intensity; with meta (meta_vec),
    the acquisition appended to every token."""
    rows = [np.concatenate([np.log1p(prec), np.zeros(len(ELEM), np.float32), [1.0, 0.0, 1.0, 0.0]])]
    tbl = (sub or {}).get("output_tbl")
    if tbl:
        it = np.asarray(tbl["ms2_inten"], np.float32)
        it = it / it.max() if it.max() > 0 else it
        order = np.argsort(-it)[:MAX_PEAKS]
        for i in order:
            f = formula_vec(tbl["formula"][i])
            loss = np.clip(prec - f, 0, None)
            mz = float(tbl["mz"][i])
            rows.append(np.concatenate([np.log1p(f), np.log1p(loss),
                                        [float(it[i]), math.log(max(float(it[i]), 1e-4)) / 10, 0.0, mz / 1000.0]]))
    x = np.stack(rows).astype(np.float32)
    if meta is not None:
        x = np.concatenate([x, np.repeat(meta[None], len(x), 0)], 1)
    return x


N_FEAT = 2 * len(ELEM) + 4          # without the acquisition (m1); with it N_FEAT + N_META
IT, LOGIT, ISPREC = 2 * len(ELEM), 2 * len(ELEM) + 1, 2 * len(ELEM) + 2      # columns: intensity, its log, precursor


def set_max_len(n):
    global MAX_LEN
    MAX_LEN = int(n)


def entry_meta(data: Path, adducts=ADDUCTS2) -> dict:
    """spec -> meta_vec, from molecules.tsv (an export with lib / instrument / ce columns)."""
    m = pd.read_csv(data / "molecules.tsv", sep="\t")
    for c, v in (("lib", ""), ("instrument", "other"), ("ce", np.nan)):
        if c not in m:
            m[c] = v
    return {s: meta_vec(a, i, l, c, adducts) for s, a, i, l, c in zip(m.spec, m.ionization, m.instrument, m.lib, m.ce)}


def load_entries(data: str, split_file: str = None, meta: bool = False, adducts=ADDUCTS2) -> pd.DataFrame:
    """labels.tsv + split + per-entry peak tokens (cached in DATA/ms2mol_cache[_meta].pt); meta: with the
    acquisition (meta_vec) in every token, and a 'meta' column."""
    data = Path(data)
    lab = pd.read_csv(data / "labels.tsv", sep="\t")
    sp = pd.read_csv(split_file or data / "splits" / "split.tsv", sep="\t")
    d = lab.merge(sp, left_on="spec", right_on="name")
    metas = entry_meta(data, adducts) if meta else {}
    cache = data / (("ms2mol_cache_meta.pt" if len(adducts) == 2 else f"ms2mol_cache_meta{len(adducts)}.pt")
                    if meta else "ms2mol_cache.pt")
    if cache.is_file():
        feats = torch.load(cache, weights_only=True)
    else:
        feats = {}
        allp = pd.read_csv(data / "labels.tsv", sep="\t")
        for spec, form in zip(allp.spec, allp.formula):
            p = data / "subformulae" / f"{spec}.json"
            sub = json.loads(p.read_text()) if p.is_file() else None
            feats[spec] = torch.from_numpy(peak_tokens(sub, formula_vec(form), metas.get(spec) if meta else None))
        torch.save(feats, cache)
    d = d[d.spec.isin(feats.keys())].reset_index(drop=True)
    d["feat"] = [feats[s] for s in d.spec]
    d["meta"] = [metas.get(s) for s in d.spec]
    d["plain"] = [plain_smiles(s) for s in d.smiles]
    d = d[d.plain.notna()].reset_index(drop=True)
    d["ik14"] = [ik14(s) for s in d.plain]
    return d


class Vocab:
    def __init__(self, tokens):
        self.itos = list(SPECIAL) + sorted(set(tokens) - set(SPECIAL))
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, smiles, n_random=2, seed=0):
        toks = set()
        for s in smiles:
            for k in range(n_random + 1):
                v = plain_smiles(s, random=k > 0)
                t = tokenize(v) if v else None
                if t:
                    toks.update(t)
        return cls(toks)

    def encode(self, smi, strict=False):
        t = tokenize(smi)
        if t is None or len(t) + 2 > MAX_LEN or (strict and any(x not in self.stoi for x in t)):
            return None
        return [BOS] + [self.stoi.get(x, UNK) for x in t] + [EOS]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK:
                out.append(self.itos[i])
        return "".join(out)

    def heavy_table(self):
        return torch.from_numpy(np.stack([token_heavy(t) for t in self.itos]))

    def grammar_tables(self):
        """branch: +1 for '(', -1 for ')'; ring: the ring-bond label a token opens or closes (-1: none)."""
        branch = torch.tensor([1 if t == "(" else -1 if t == ")" else 0 for t in self.itos])
        ring = torch.tensor([int(t[1:]) if t.startswith("%") else int(t) if t.isdigit() else -1 for t in self.itos])
        return branch, ring


_FPGEN = {}


def morgan_bits(plain: str, n_bits: int) -> np.ndarray:
    """Morgan fingerprint (radius 2) as a 0/1 vector: the target of the encoder's fingerprint head."""
    from rdkit.Chem import rdFingerprintGenerator
    g = _FPGEN.get(n_bits) or _FPGEN.setdefault(n_bits, rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits))
    m = Chem.MolFromSmiles(plain)
    return g.GetFingerprintAsNumPy(m).astype(np.float32) if m is not None else np.zeros(n_bits, np.float32)


def pad_feats(feats):
    n = max(f.shape[0] for f in feats)
    x = torch.zeros(len(feats), n, feats[0].shape[1])
    mask = torch.ones(len(feats), n, dtype=torch.bool)       # True = padding
    for i, f in enumerate(feats):
        x[i, :f.shape[0]] = f
        mask[i, :f.shape[0]] = False
    return x, mask


def _seed_worker(i):
    """Each loader worker its own NumPy stream (forked workers would otherwise draw the same random SMILES choices)."""
    np.random.seed((torch.initial_seed() + i) % 2 ** 32)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Spectrum augmentation: each peak dropped with a probability drawn up to 0.3 (the precursor token kept),
    intensities multiplied by log-normal noise (sigma 0.25), renormalised to a maximum of 1."""
    keep = torch.rand(x.shape[0]) >= np.random.uniform(0, 0.3)
    keep[0] = True
    x = x[keep].clone()
    pk = x[:, ISPREC] == 0
    if pk.any():
        it = x[pk, IT] * torch.exp(torch.randn(int(pk.sum())) * 0.25)
        it = it / it.max().clamp(min=1e-6)
        x[pk, IT] = it
        x[pk, LOGIT] = torch.log(it.clamp(min=1e-4)) / 10
    return x


def mask_precursor(x: torch.Tensor) -> torch.Tensor:
    """MS2Mol's precursor masking: the precursor formula hidden (its token's element counts and every peak's
    neutral loss, which is precursor minus fragment, set to 0), so the decoder has to read the structure from the
    fragments instead of recalling the training structures of a formula. Decoding still keeps to the formula
    (the beam search's constraint), so nothing is lost at test time."""
    x = x.clone()
    x[0, :len(ELEM)] = 0
    x[:, len(ELEM):2 * len(ELEM)] = 0
    return x


def structure_weights(keys) -> np.ndarray:
    """MS2Mol's loss weighting: each entry 1 / (entries of its structure), scaled to a mean of 1, so structures with
    many spectra (adducts, libraries) do not dominate."""
    s = pd.Series(list(keys))
    w = 1.0 / s.map(s.value_counts()).to_numpy(float)
    return w / w.mean()


class TrainSet(torch.utils.data.Dataset):
    """Spectra (random SMILES, augmentation) plus, with db (DataFrame plain/formula), db_ratio x as many database
    structures per epoch, drawn at random, as structure-only examples (structure_only_tokens).
    prec_mask: share of spectra whose precursor formula is hidden (mask_precursor); weights: per entry loss weight."""
    def __init__(self, d, vocab, random_p=0.7, aug=0.0, db=None, db_ratio=0.0, adducts=ADDUCTS2, fp_bits=0,
                 strict=False, prec_mask=0.0, weights=None):
        self.d, self.v, self.p, self.aug = d.reset_index(drop=True), vocab, random_p, aug
        self.fp_bits, self.strict = fp_bits, strict
        self.db = db.reset_index(drop=True) if db is not None and len(db) else None
        self.n_db = int(round(db_ratio * len(self.d))) if self.db is not None else 0
        self.adducts = adducts
        self.prec_mask = prec_mask
        self.w = np.ones(len(self.d)) if weights is None else np.asarray(weights, float)

    def __len__(self):
        return len(self.d) + self.n_db

    def _smiles_ids(self, plain):
        ids = None
        if np.random.rand() < self.p:
            s = plain_smiles(plain, random=True)
            ids = self.v.encode(s, self.strict) if s else None
        return ids if ids is not None else self.v.encode(plain, self.strict)

    def _fp(self, plain):
        return torch.from_numpy(morgan_bits(plain, self.fp_bits)) if self.fp_bits else None

    def __getitem__(self, i):
        if i >= len(self.d):                          # a database structure, drawn at random
            r = self.db.iloc[np.random.randint(len(self.db))]
            return (torch.from_numpy(structure_only_tokens(r.formula, self.adducts)), self._smiles_ids(r.plain),
                    self._fp(r.plain), 1.0)
        r = self.d.iloc[i]
        ids = self._smiles_ids(r.plain)
        x = augment(r.feat) if self.aug and np.random.rand() < self.aug else r.feat
        if self.prec_mask and np.random.rand() < self.prec_mask:
            x = mask_precursor(x)
        return x, ids, self._fp(r.plain), float(self.w[i])


def collate(batch):
    batch = [b for b in batch if b[1] is not None]
    if not batch:                                    # every SMILES unusable (e.g. unknown tokens): skipped
        return None
    x, mask = pad_feats([b[0] for b in batch])
    n = max(len(b[1]) for b in batch)
    y = torch.full((len(batch), n), PAD, dtype=torch.long)
    for i, b in enumerate(batch):
        y[i, :len(b[1])] = torch.tensor(b[1])
    fp = torch.stack([b[2] for b in batch]) if len(batch[0]) > 2 and batch[0][2] is not None else None
    w = torch.tensor([b[3] if len(b) > 3 else 1.0 for b in batch], dtype=torch.float32)
    return x, mask, y, fp, w


# ---------------------------------------------------------------- model
class MS2Mol(nn.Module):
    def __init__(self, vocab_size, d=512, enc_layers=4, dec_layers=6, heads=8, ff=2048, dropout=0.1,
                 n_feat=N_FEAT, max_len=160, fp_bits=0):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d=d, enc_layers=enc_layers, dec_layers=dec_layers, heads=heads,
                        ff=ff, dropout=dropout, n_feat=n_feat, max_len=max_len, fp_bits=fp_bits)
        self.fp = nn.Linear(d, fp_bits) if fp_bits else None   # auxiliary: the structure's fingerprint from the spectrum
        self.inp = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Linear(d, d))
        self.kind = nn.Embedding(2, d)                    # 0 precursor token, 1 peak
        el = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, enc_layers, enable_nested_tensor=False)
        self.emb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len + 2, d)
        dl = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dl, dec_layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)

    def encode(self, x, mask):
        kind = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        kind[:, 0] = 0
        return self.enc(self.inp(x) + self.kind(kind), src_key_padding_mask=mask)

    def decode(self, y, mem, mem_mask):
        n = y.shape[1]
        h = self.emb(y) + self.pos(torch.arange(n, device=y.device))[None]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=y.device), 1)
        h = self.dec(h, mem, tgt_mask=causal, tgt_key_padding_mask=(y == PAD), memory_key_padding_mask=mem_mask)
        return self.out(self.norm(h))

    def forward(self, x, mask, y):
        return self.decode(y, self.encode(x, mask), mask)

    def fp_logits(self, mem, mask):
        keep = (~mask).unsqueeze(-1).to(mem.dtype)
        return self.fp((mem * keep).sum(1) / keep.sum(1).clamp(min=1))


def warm_start(model, ck) -> dict:
    """Copy a trained checkpoint's weights into a model of the same size: equal shapes as they are; the input layer
    with the acquisition columns mapped (an older model knew 2 adducts: its columns go to the same adducts, the new
    adducts' columns start at 0); anything else (the fingerprint head) keeps its fresh initialisation."""
    old, new = ck["model"], model.state_dict()
    copied, mapped, fresh = 0, 0, []
    for k, v in new.items():
        if k in old and old[k].shape == v.shape:
            new[k] = old[k].clone(); copied += 1
        elif k == "inp.0.weight" and k in old:
            w = torch.zeros_like(v)
            ko, kn = old[k].shape[1] - N_FEAT - 6, v.shape[1] - N_FEAT - 6
            w[:, :N_FEAT + ko] = old[k][:, :N_FEAT + ko]
            w[:, N_FEAT + kn:] = old[k][:, N_FEAT + ko:]
            new[k] = w; mapped += 1
        else:
            fresh.append(k)
    model.load_state_dict(new)
    return dict(copied=copied, mapped=mapped, fresh=fresh)


# ---------------------------------------------------------------- training
def run_train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    set_max_len(a.max_len)
    adducts = ADDUCTS5 if a.n_adducts == 5 else ADDUCTS2
    d = load_entries(a.data, a.split_file or None, meta=a.meta, adducts=adducts)
    tr, va = d[d.split == "train"], d[d.split == "val"]
    if a.limit:
        tr, va = tr.head(a.limit), va.head(max(a.limit // 10, 8))
    print(f"data: {len(tr)} train, {len(va)} val entries ({time.time() - t0:.0f} s)", flush=True)
    last = out / "last.pt"
    ck = torch.load(last, map_location="cpu", weights_only=True) if last.is_file() else None
    db = None
    if a.db:
        db = pd.read_parquet(a.db, columns=["plain", "formula"])
        print(f"database structures: {len(db)}, {int(round(a.db_ratio * len(tr)))} drawn per epoch", flush=True)
    init = torch.load(a.init, map_location="cpu", weights_only=True) if a.init and not ck else None
    if ck or init:                                   # continuing, or a warm start: that model's vocabulary and size
        src = ck or init
        vocab = Vocab(src["vocab"][len(SPECIAL):])
        c = src["cfg"]
        a.d, a.enc_layers, a.dec_layers, a.max_len = c["d"], c["enc_layers"], c["dec_layers"], c.get("max_len", 160)
        if ck:
            a.fp_bits, a.dropout = c.get("fp_bits", 0), c.get("dropout", 0.1)
        set_max_len(a.max_len)
    else:
        vocab = Vocab.build(list(tr.plain) + (list(db.plain.sample(min(len(db), 200000), random_state=0))
                                              if db is not None else []))
    model = MS2Mol(len(vocab.itos), d=a.d, enc_layers=a.enc_layers, dec_layers=a.dec_layers, ff=4 * a.d,
                   heads=max(8, a.d // 64), n_feat=N_FEAT + (n_meta(adducts) if a.meta else 0), max_len=a.max_len,
                   fp_bits=a.fp_bits, dropout=a.dropout).to(dev)
    strict = bool(a.init)                            # a warm-started run keeps the vocabulary: unknown tokens skip
    if init:
        rep_ws = warm_start(model, init)
        print(f"warm start from {a.init} (epoch {init.get('epoch')}): {rep_ws['copied']} tensors copied, "
              f"{rep_ws['mapped']} mapped, fresh: {rep_ws['fresh']}", flush=True)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, vocab {len(vocab.itos)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, a.beta2))
    wts = structure_weights(tr.ik14) if a.weight_structures else None
    if wts is not None:
        print(f"structure weights: {tr.ik14.nunique()} structures in {len(tr)} entries, weight "
              f"min {wts.min():.2f} max {wts.max():.2f}", flush=True)
    trainset = TrainSet(tr, vocab, aug=a.aug, db=db, db_ratio=a.db_ratio, adducts=adducts, fp_bits=a.fp_bits,
                        strict=strict, prec_mask=a.prec_mask, weights=wts)
    print(f"precursor masked in {a.prec_mask:.0%} of training spectra, dropout {a.dropout}", flush=True)
    steps_per_epoch = math.ceil(len(trainset) / a.batch)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    start, best = 0, float("inf")
    if ck:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"continuing after epoch {ck['epoch']} (best val loss {best:.4f})", flush=True)
    dl = torch.utils.data.DataLoader(trainset, batch_size=a.batch, shuffle=True, collate_fn=collate,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0,
                                     worker_init_fn=_seed_worker)
    vl = torch.utils.data.DataLoader(TrainSet(va, vocab, random_p=0.0, strict=strict), batch_size=a.batch,
                                     collate_fn=collate, num_workers=a.workers)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    for ep in range(start, a.epochs):
        model.train(); te = time.time(); tl = tn = fl = 0.0
        for b in dl:
            if b is None:
                continue
            x, mask, y, fp, w = b
            x, mask, y, w = x.to(dev), mask.to(dev), y.to(dev), w.to(dev)
            with torch.autocast(**amp):
                mem = model.encode(x, mask)
                logits = model.decode(y[:, :-1], mem, mask)
                tgt = y[:, 1:]
                ce_tok = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                         ignore_index=PAD, label_smoothing=0.1, reduction="none").reshape(tgt.shape)
                wt = w[:, None] * (tgt != PAD).float()     # per-token loss, each entry weighted (all 1: plain mean)
                ce = (ce_tok * wt).sum() / wt.sum().clamp(min=1e-6)
                loss = ce
                if model.fp is not None and fp is not None:
                    fpl = F.binary_cross_entropy_with_logits(model.fp_logits(mem, mask).float(), fp.to(dev),
                                                             reduction="none").mean(1)
                    fpl = (fpl * w).sum() / w.sum().clamp(min=1e-6)
                    loss = loss + a.fp_weight * fpl
                    fl += fpl.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += ce.item(); tn += 1
        model.eval(); vls = vn = 0.0
        with torch.no_grad(), torch.autocast(**amp):
            for b in vl:
                if b is None:
                    continue
                x, mask, y = b[0].to(dev), b[1].to(dev), b[2].to(dev)
                logits = model(x, mask, y[:, :-1])
                vls += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1),
                                       ignore_index=PAD).item(); vn += 1
        vloss = vls / vn if vn else float("inf")     # no usable validation batch: unknown, never "best"
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                     best=min(best, vloss), vocab=vocab.itos, cfg=model.cfg)
        if vloss < best:
            best = vloss
            torch.save(dict(state, best=best), out / "best.pt")
        torch.save(state, last)
        line = dict(epoch=ep, train_loss=round(tl / max(tn, 1), 4), fp_loss=round(fl / max(tn, 1), 4),
                    val_loss=round(vloss, 4), best=round(best, 4),
                    lr=sched.get_last_lr()[0], minutes=round((time.time() - te) / 60, 1))
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print("EPOCH", json.dumps(line), flush=True)


# ---------------------------------------------------------------- formula-constrained beam search
@torch.no_grad()
def beam_search(model, x, mask, target, heavy_tab, grammar, beam=25, max_len=MAX_LEN, alpha=0.6, enough=4):
    """x, mask: one batch of B spectra; target: (B, H) heavy-atom counts; grammar: Vocab.grammar_tables().
    Allowed tokens: no heavy atom beyond the formula, ')' only inside a branch, the end token only on the exact
    heavy-atom formula with every branch and ring closed. Stops once every molecule has enough * beam finished
    candidates. Returns per molecule a list of (score, token ids), best first."""
    dev = x.device
    branch_tab, ring_tab = grammar[0].to(dev), grammar[1].to(dev)
    close_tok = (branch_tab == -1)
    B, K, V = x.shape[0], beam, heavy_tab.shape[0]
    mem = model.encode(x, mask)
    mem, mmask = mem.repeat_interleave(K, 0), mask.repeat_interleave(K, 0)
    tgt = target.repeat_interleave(K, 0)                      # (BK, H)
    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.full((B, K), float("-inf"), device=dev); scores[:, 0] = 0
    counts = torch.zeros(B * K, heavy_tab.shape[1], device=dev)
    depth = torch.zeros(B * K, dtype=torch.long, device=dev)
    rings = torch.zeros(B * K, 100, dtype=torch.bool, device=dev)      # ring-bond labels open
    done = [[] for _ in range(B)]
    for step in range(max_len - 1):
        logp = F.log_softmax(model.decode(seqs, mem, mmask)[:, -1].float(), -1)        # (BK, V)
        ok = ((counts[:, None, :] + heavy_tab[None]) <= tgt[:, None, :]).all(-1)    # no heavy atom beyond the formula
        ok &= ~(close_tok[None, :] & (depth[:, None] <= 0))                       # ')' only inside a branch
        ok[:, EOS] = (counts == tgt).all(-1) & (depth == 0) & ~rings.any(-1)       # end: exact formula, all closed
        ok[:, PAD] = False; ok[:, BOS] = False; ok[:, UNK] = False
        logp = logp.masked_fill(~ok, float("-inf"))
        cand = (scores.reshape(-1, 1) + logp).reshape(B, K * V)
        top, idx = cand.topk(2 * K, -1)
        new_seq, new_scores, new_counts = [], torch.full((B, K), float("-inf"), device=dev), []
        src_rows, tok_rows = torch.zeros(B, K, dtype=torch.long), torch.full((B, K), PAD, dtype=torch.long)
        top_c, idx_c = top.cpu(), idx.cpu()
        for b in range(B):
            k = 0
            for s, j in zip(top_c[b].tolist(), idx_c[b].tolist()):
                if s == float("-inf") or k == K:
                    break
                src, tok = j // V, j % V
                if tok == EOS:
                    ids = seqs[b * K + src, 1:].tolist()
                    done[b].append((s / ((len(ids) + 1) ** alpha), ids))
                    continue
                src_rows[b, k], tok_rows[b, k] = b * K + src, tok
                new_scores[b, k] = s
                k += 1
            for kk in range(k, K):                             # unused beam slots stay dead
                src_rows[b, kk] = b * K
        rows = src_rows.reshape(-1).to(dev)
        toks = tok_rows.reshape(-1, 1).to(dev)
        seqs = torch.cat([seqs[rows], toks], 1)
        counts = counts[rows] + heavy_tab[toks[:, 0]]
        depth = depth[rows] + branch_tab[toks[:, 0]]
        rings = rings[rows].clone()
        rl = ring_tab[toks[:, 0]]
        hit = rl >= 0
        if hit.any():
            r_idx = hit.nonzero()[:, 0]
            rings[r_idx, rl[hit]] = ~rings[r_idx, rl[hit]]                  # a label opens, then closes
        scores = new_scores
        if torch.isinf(scores).all() or all(len(x) >= enough * K for x in done):
            break
    return [sorted(dl, key=lambda t: -t[0]) for dl in done]


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    vocab = Vocab(ck["vocab"][len(SPECIAL):])
    assert vocab.itos == ck["vocab"], "vocabulary order differs from the checkpoint's"
    model = MS2Mol(**ck["cfg"]).to(dev); model.load_state_dict(ck["model"]); model.eval()
    set_max_len(model.cfg.get("max_len", 160))
    return model, vocab


def uses_meta(model) -> bool:
    return model.cfg.get("n_feat", N_FEAT) > N_FEAT


def decode_jobs(model, vocab, jobs, beam=25, batch=16, dev="cpu", amp="none", log_every=1, stop=None):
    """jobs: [(key, formula, formula rank, formula log-prob, peak tokens)]. Returns {key: [(beam score, SMILES,
    formula rank, formula log-prob)]}, only SMILES that parse and match their formula. amp: none | fp16 | bf16
    (the model's matrix products in that precision; scores in fp32). stop(): checked between batches, True ends early."""
    heavy_tab, grammar = vocab.heavy_table().to(dev), vocab.grammar_tables()
    found, t0 = {}, time.time()
    use = amp != "none" and str(dev).startswith("cuda")
    ctx = dict(device_type="cuda", dtype=torch.float16 if amp == "fp16" else torch.bfloat16)
    for n, st in enumerate(range(0, len(jobs), batch)):
        if stop is not None and stop():
            break
        g = jobs[st:st + batch]
        x, mask = pad_feats([j[4] for j in g])
        target = torch.from_numpy(np.stack([formula_vec(j[1])[[ELEM.index(e) for e in HEAVY]] for j in g]))
        with torch.autocast(**ctx, enabled=use):
            res = beam_search(model, x.to(dev), mask.to(dev), target.to(dev), heavy_tab, grammar, beam=beam,
                              max_len=model.cfg.get("max_len", 160))
        for (key, form, frank, flogp, _), cands in zip(g, res):
            lst = found.setdefault(key, [])
            for score, ids in cands:
                smi = vocab.decode(ids)
                m = Chem.MolFromSmiles(smi)
                if m is None or CalcMolFormula(m) != form:
                    continue
                lst.append((score, smi, frank, flogp))
        if log_every and n % log_every == 0:
            print(f"EVAL {min(st + batch, len(jobs))}/{len(jobs)} decodings, {time.time() - t0:.0f} s", flush=True)
    return found


@torch.no_grad()
def fp_probs(model, jobs, batch=64, dev="cpu") -> dict:
    """{(key, formula): the fingerprint head's bit probabilities} per decoding job (empty without a head)."""
    out = {}
    if getattr(model, "fp", None) is None:
        return out
    for st in range(0, len(jobs), batch):
        g = jobs[st:st + batch]
        x, mask = pad_feats([j[4] for j in g])
        x, mask = x.to(dev), mask.to(dev)
        p = torch.sigmoid(model.fp_logits(model.encode(x, mask), mask).float()).cpu().numpy()
        for j, pp in zip(g, p):
            out[(j[0], j[1])] = pp
    return out


def soft_tanimoto(p: np.ndarray, b: np.ndarray) -> float:
    """Tanimoto between predicted bit probabilities p and a candidate's 0/1 fingerprint b (MS2Mol's reranker compares
    each candidate with properties predicted from the spectrum; here the predicted fingerprint)."""
    i = float((p * b).sum())
    return i / max(float(p.sum() + b.sum()) - i, 1e-6)


def fp_sims(model, found: dict, probs: dict) -> dict:
    """{(key, SMILES): soft Tanimoto of the candidate to the fingerprint predicted under its own formula}."""
    sims, nb = {}, model.cfg.get("fp_bits", 0)
    for key, lst in found.items():
        for _, smi, _, _ in lst:
            m = Chem.MolFromSmiles(smi)
            p = probs.get((key, CalcMolFormula(m))) if m is not None else None
            sims[(key, smi)] = soft_tanimoto(p, morgan_bits(smi, nb)) if p is not None else 0.0
    return sims


def run_eval(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, vocab = load_model(a.ckpt, dev)
    d = load_entries(a.data, a.split_file or None, meta=uses_meta(model), adducts=model_adducts(model))
    d = d[d.split == a.split].reset_index(drop=True)
    if a.lib:                                        # only the entries from these libraries (an export with --by-lib)
        m = pd.read_csv(Path(a.data) / "molecules.tsv", sep="\t", usecols=["spec", "lib"])
        lib = dict(zip(m.spec, m.lib))
        d = d[d.spec.map(lib).isin(a.lib.split(","))].reset_index(drop=True)
    assert len(d), f"no {a.split} entries{' from ' + a.lib if a.lib else ''} in {a.data}"
    if a.limit:
        d = d.head(a.limit)
    mols = pd.read_csv(Path(a.data) / "molecules.tsv", sep="\t", usecols=["ik14", "seen_public"])
    seen = dict(zip(mols.ik14, mols.seen_public))
    # what to decode: (molecule, formula, peak tokens). With --formulas, the top --nform formulas found from the
    # spectrum (formula_find.py), each with the peaks' fragment formulas re-assigned under it, as at test time;
    # without, the true formula (an upper bound)
    jobs = []
    if a.formulas:
        from src.mist.utils.spectra_utils import get_output_dict
        fz = pd.read_csv(a.formulas, sep="\t")
        fz = fz[fz["rank"] <= a.nform]
        pk = pd.read_parquet(Path(a.data) / "peaks.parquet").set_index("spec")
        by_spec = {s: list(g.sort_values("rank").itertuples(index=False)) for s, g in fz.groupby("spec")}
        for i, r in d.iterrows():
            p = pk.loc[r.spec]
            spec = np.stack([np.asarray(p.mz, float), np.asarray(p.inten, float)], 1)
            for f in by_spec.get(r.spec, []):
                sub = get_output_dict(r.spec, spec, f.formula, "ppm", 15.0, MIST_ION.get(p.ionization, p.ionization))
                jobs.append((i, f.formula, int(f.rank), float(getattr(f, "logp", 0.0)),
                             torch.from_numpy(peak_tokens(sub, formula_vec(f.formula), r.meta))))
    else:
        jobs = [(i, r.formula, 1, 0.0, r.feat) for i, r in d.iterrows()]
    t0 = time.time()
    found = decode_jobs(model, vocab, jobs, beam=a.beam, batch=a.batch, dev=dev, amp=a.amp)
    sims = fp_sims(model, found, fp_probs(model, jobs, dev=dev))
    # every candidate kept (to re-rank later without decoding again), then one ranking per weight pair:
    # candidate score = beam score + wf * log P(formula) (formula ranker) + wp * fingerprint similarity
    keyc = {}
    cand_rows = []
    for i, lst in found.items():
        for score, smi, frank, flogp in lst:
            k = keyc.get(smi) or keyc.setdefault(smi, ik14(smi))
            cand_rows.append(dict(spec=d.spec[i], smiles=smi, ik14=k, beam_score=score, formula_rank=frank,
                                  formula_logp=flogp, fp_sim=sims.get((i, smi), 0.0)))
    pd.DataFrame(cand_rows).to_parquet(out / "candidates.parquet", index=False)
    fws = [float(w) for w in str(a.formula_weights).split(",")]
    pws = [float(w) for w in str(a.fp_weights).split(",")] if model.fp is not None else [0.0]
    grid = [(fws[0], pws[0])] + [(w, pws[0]) for w in fws[1:]] + [(fws[0], p) for p in pws[1:]]
    by_w, by_p, rows = {}, {}, []
    for wi, (w, wp) in enumerate(grid):
        rws = []
        for i, r in d.iterrows():
            keys, frs = [], []
            for score, smi, frank, flogp in sorted(found.get(i, []),
                                                   key=lambda t: -(t[0] + w * t[3] + wp * sims.get((i, t[1]), 0.0))):
                k = keyc.get(smi)
                if k and k not in keys:
                    keys.append(k); frs.append(frank)
            rank = keys.index(r.ik14) + 1 if r.ik14 in keys else 0
            rws.append(dict(spec=r.spec, ik14=r.ik14, valid=len(found.get(i, [])), unique=len(keys), rank=rank,
                            hit_formula_rank=frs[rank - 1] if rank else 0,
                            seen_public=bool(seen.get(r.ik14, False)), top25=";".join(keys[:25])))
        rk = np.array([x["rank"] for x in rws])
        res = dict(top1=round(float((rk == 1).mean()), 4), top10=round(float(((rk > 0) & (rk <= 10)).mean()), 4),
                   mrr25=round(float(np.where((rk > 0) & (rk <= 25), 1.0 / np.clip(rk, 1, None), 0).mean()), 4))
        if wp == pws[0]:
            by_w[w] = res
        if w == fws[0]:
            by_p[wp] = res
        if wi == 0:
            rows = rws
    e = pd.DataFrame(rows)
    rr = np.where((e["rank"] > 0) & (e["rank"] <= 25), 1.0 / e["rank"].clip(lower=1), 0.0)
    rep = dict(n=int(len(e)), top1=round(float((e["rank"] == 1).mean()), 4),
               top10=round(float(((e["rank"] > 0) & (e["rank"] <= 10)).mean()), 4), mrr25=round(float(rr.mean()), 4),
               valid_per_molecule=float(e.valid.median()), unique_median=float(e.unique.median()),
               any_candidate=round(float((e.unique > 0).mean()), 3),
               seconds_per_molecule=round((time.time() - t0) / max(len(e), 1), 2), beam=a.beam,
               formulas=("found, top %d" % a.nform) if a.formulas else "true",
               formula_weight=fws[0], by_formula_weight=by_w, fp_weight=pws[0], by_fp_weight=by_p,
               fp_sim_true=round(float(np.mean([sims[(i, s)] for i, lst in found.items() for _, s, _, _ in lst
                                                if keyc.get(s) == d.ik14[i]] or [0])), 3),
               fp_sim_all=round(float(np.mean(list(sims.values()) or [0])), 3), amp=a.amp)
    e.to_csv(out / "per_molecule.csv", index=False)
    (out / "score.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=30); t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--warmup", type=int, default=2000)
    t.add_argument("--d", type=int, default=512); t.add_argument("--enc-layers", type=int, default=4)
    t.add_argument("--dec-layers", type=int, default=6); t.add_argument("--workers", type=int, default=8)
    t.add_argument("--limit", type=int, default=0, help="first N training entries only (a trial)")
    t.add_argument("--meta", action="store_true", help="give every token the acquisition (adduct, instrument, CE)")
    t.add_argument("--max-len", type=int, default=160, help="longest SMILES in tokens (natural products: 256)")
    t.add_argument("--aug", type=float, default=0.0, help="share of training spectra augmented (augment())")
    t.add_argument("--n-adducts", type=int, default=2, choices=[2, 5], help="adducts the acquisition tokens name")
    t.add_argument("--beta2", type=float, default=0.999, help="Adam beta2 (0.98: steadier on long, mixed data)")
    t.add_argument("--init", default="", help="warm start from this trained checkpoint (its vocabulary and size)")
    t.add_argument("--fp-bits", type=int, default=0, help="fingerprint head size (0: none; 2048: Morgan r=2)")
    t.add_argument("--fp-weight", type=float, default=1.0, help="weight of the fingerprint loss")
    t.add_argument("--db", default="", help="database structures (parquet: plain, formula) mixed in as structure-only")
    t.add_argument("--db-ratio", type=float, default=0.5, help="database examples per epoch, per training spectrum")
    t.add_argument("--prec-mask", type=float, default=0.0, help="share of spectra with the precursor formula hidden "
                   "(MS2Mol: 0.5; their largest ablation effect after the tokenizer)")
    t.add_argument("--weight-structures", action="store_true", help="loss weight 1 / (entries of the structure)")
    t.add_argument("--dropout", type=float, default=0.1, help="MS2Mol used 0.2")
    t.add_argument("--split-file", default="", help="another split (name, split) than DATA/splits/split.tsv, e.g. the "
                   "novelty split of ms2mol_novel_split.py")
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True); e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True)
    e.add_argument("--split", default="test"); e.add_argument("--beam", type=int, default=25)
    e.add_argument("--split-file", default="", help="as for train")
    e.add_argument("--batch", type=int, default=16); e.add_argument("--limit", type=int, default=0)
    e.add_argument("--formulas", default="", help="formula_find.py output: decode under the formulas found")
    e.add_argument("--nform", type=int, default=2)
    e.add_argument("--formula-weights", default="0", help="comma list; the first is the headline score")
    e.add_argument("--fp-weights", default="0", help="comma list: weights of the fingerprint similarity (the "
                   "fingerprint head's prediction vs each candidate); the first is the headline score")
    e.add_argument("--amp", default="none", choices=["none", "fp16", "bf16"])
    e.add_argument("--lib", default="", help="test only the entries of these libraries")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    run_train(a) if a.cmd == "train" else run_eval(a)


if __name__ == "__main__":
    main()
