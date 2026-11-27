"""Class 3: a fingerprint- and formula-conditioned structure generator (the "backward" model).

The published de novo methods that work (MSNovelist, DiffMS, FlowMS, MARLIN) split the problem in
two: spectrum -> fingerprint, which we already have (casmi26.fpmodel), and fingerprint + formula ->
structure, a decoder that is pretrained on millions of structures without any spectrum (the
fingerprint of a structure is computed, not measured). This module is that decoder:

  * corpus: COCONUT plus the training structures, minus every structure a class-3 check must not
    have seen (the enveda-np-examples answers, the real-absent C3R keys, and their tautomers);
    canonical SMILES without stereochemistry (the metric ignores it), random SMILES orders as
    augmentation;
  * model: a 3-layer GRU over SMILES tokens; the condition (fingerprint probabilities + element
    counts) sets its initial state and enters every step, and every step also sees how many atoms
    of each element are still to be placed (MSNovelist's formula tracking);
  * noise: the fingerprint model is wrong on some bits, so training corrupts the condition both
    ways (drops on-bits, adds off-bits) and softens it into probabilities (MARLIN's symmetric
    noise), so the decoder learns to read predicted fingerprints, not perfect ones;
  * decoding: beam search and sampling under hard constraints: an element whose atoms are all
    placed can no longer be emitted, the sequence can end only when every heavy atom is placed and
    every branch and ring is closed; RDKit then keeps the structures whose formula (hydrogens
    included) is exactly the target.

Training runs in torch (a Kaggle GPU notebook, kaggle/train-fpgen); the weights are exported to a
.npz and decoding runs in numpy, so the submission needs no torch (and forked workers stay safe).

    uv run casmi26-fpgen corpus --database ~/casmi-db/coconut.parquet --out fpgen-work/corpus.npz
    uv run casmi26-fpgen train --corpus fpgen-work/corpus.npz --out models/fpgen.npz
    uv run casmi26-fpgen check --model models/fpgen.npz --corpus fpgen-work/corpus.npz
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")  # the formula condition
HEAVY = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "X")  # tracked while decoding (X: other)
N_REM = len(HEAVY)
TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br|Cl|%\d{2}|[BCNOPSFIbcnops]|\(|\)|=|#|-|\+|\.|/|\\|:|~|@|\?|>|\*|\$|\d)"
)
BRACKET_EL = re.compile(r"^\[(?:\d+)?([A-Z][a-z]?|[a-z][a-z]?)")
PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
MAX_LEN = 160
MODEL_FILE = "fpgen.npz"
# token types for the decoding grammar
T_ATOM, T_DIGIT, T_OPEN, T_CLOSE, T_BOND, T_EOS, T_OTHER = range(7)


# ---- chemistry helpers ------------------------------------------------------------------------
def tokenize(smiles: str) -> list[str] | None:
    toks = TOKEN_RE.findall(smiles)
    return toks if "".join(toks) == smiles else None


def token_element(tok: str) -> str | None:
    if tok in ("Cl", "Br") or (len(tok) == 1 and tok.upper() in "BCNOPSFI" and tok.isalpha()):
        return tok if tok in ("Cl", "Br") else tok.upper()
    if tok.startswith("["):
        m = BRACKET_EL.match(tok)
        if m:
            el = m.group(1)
            return el[0].upper() + el[1:] if el.islower() else el
    return None


def _heavy_index(el: str | None) -> int:
    if el is None:
        return -1
    return HEAVY.index(el) if el in HEAVY[:-1] else N_REM - 1


def parse_formula(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def hill(counts: dict[str, int]) -> str:
    """Hill-order formula string, as RDKit's CalcMolFormula writes it (C, H, then A-Z)."""
    order = [e for e in ("C", "H") if counts.get(e)] + sorted(
        e for e in counts if e not in ("C", "H") and counts[e])  # fmt: skip
    return "".join(e + (str(counts[e]) if counts[e] > 1 else "") for e in order)


def formula_vector(counts: dict[str, int]) -> np.ndarray:
    """20 numbers: log1p and /50 of each ELEMENTS count."""
    c = np.array([counts.get(e, 0) for e in ELEMENTS], np.float32)
    return np.concatenate([np.log1p(c), c / 50.0]).astype(np.float32)


def heavy_counts(counts: dict[str, int]) -> np.ndarray:
    v = np.zeros(N_REM, np.int64)
    for el, n in counts.items():
        if el == "H":
            continue
        v[_heavy_index(el)] += n
    return v


def rem_features(rem: np.ndarray) -> np.ndarray:
    """(..., 20): remaining heavy atoms per element, scaled, and whether any remain."""
    rem = np.asarray(rem, np.float32)
    return np.concatenate([rem / 10.0, (rem > 0).astype(np.float32)], axis=-1)


@lru_cache(maxsize=200_000)
def canonical(smiles: str) -> tuple[str, str] | None:
    """(canonical SMILES without stereo, formula) or None (unreadable, several fragments)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    if "." in smi:
        return None
    return smi, CalcMolFormula(mol)


def random_smiles(smiles: str, rng) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=False, doRandom=True)


# ---- vocabulary -------------------------------------------------------------------------------
@dataclass
class Vocab:
    tokens: list[str]

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.tokens)}
        n = len(self.tokens)
        self.elem = np.full(n, -1, np.int64)
        self.kind = np.full(n, T_OTHER, np.int64)
        self.label = np.full(n, -1, np.int64)  # ring-bond label
        for i, t in enumerate(self.tokens):
            el = token_element(t)
            if el is not None:
                self.elem[i], self.kind[i] = _heavy_index(el), T_ATOM
            elif t.isdigit() or t.startswith("%"):
                self.kind[i], self.label[i] = T_DIGIT, int(t.lstrip("%"))
            elif t == "(":
                self.kind[i] = T_OPEN
            elif t == ")":
                self.kind[i] = T_CLOSE
            elif t in ("=", "#", "-", ":"):
                self.kind[i] = T_BOND
            elif t == EOS:
                self.kind[i] = T_EOS
        self.onehot = np.zeros((n, N_REM), np.float32)  # atoms placed by each token
        for i in np.flatnonzero(self.elem >= 0):
            self.onehot[i, self.elem[i]] = 1.0

    @classmethod
    def build(cls, smiles: list[str], min_count: int = 5) -> Vocab:
        counts: dict[str, int] = {}
        for s in smiles:
            for t in tokenize(s) or []:
                counts[t] = counts.get(t, 0) + 1
        keep = sorted(t for t, c in counts.items() if c >= min_count and t != ".")
        return cls([PAD, BOS, EOS, *keep])

    def encode(self, smiles: str) -> list[int] | None:
        toks = tokenize(smiles)
        if toks is None or any(t not in self.index for t in toks):
            return None
        return [self.index[BOS], *(self.index[t] for t in toks), self.index[EOS]]


# ---- corpus -----------------------------------------------------------------------------------
def excluded_keys(
    train_path, exclude_libs=("enveda-np-examples",), extra_keys=()
) -> tuple[set, set]:
    """(InChIKey first blocks, metric keys) the generator must never see: every structure with
    spectra in `exclude_libs` (the class-3 checks' answers) and `extra_keys` (C3R)."""
    from casmi26.data import TRAIN_META, load_meta
    from casmi26.metric import metric_key
    from casmi26.structures import Structures

    meta = load_meta(train_path, TRAIN_META)
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    held = np.unique(s.row_struct[np.isin(lib, list(exclude_libs)) & (s.row_struct >= 0)])
    keys = {str(k) for k in s.key14[held]} | {str(k) for k in extra_keys}
    by_key = {str(k): str(sm) for k, sm in zip(s.key14, s.smiles)}
    mkeys = {metric_key(by_key[k]) for k in keys if k in by_key} - {None}
    return keys, mkeys


def _canon_worker(smiles: str):
    return canonical(smiles)


def build_corpus(train_path, database_paths, out, exclude_libs=("enveda-np-examples",),
                 extra_keys=(), max_heavy: int = 90, workers: int | None = None,
                 log=print) -> Path:  # fmt: skip
    """corpus.npz: canonical SMILES, formulas, packed fingerprints (analog.fingerprint), and the
    vocabulary; excluded structures (and tautomers of them) removed."""
    import multiprocessing as mp

    from casmi26.analog import fingerprint
    from casmi26.data import TRAIN_META, load_meta
    from casmi26.databases import load_database
    from casmi26.metric import metric_key
    from casmi26.structures import Structures

    start = time.time()
    keys, mkeys = excluded_keys(train_path, exclude_libs, extra_keys)
    log(f"excluded: {len(keys):,} structures ({len(mkeys):,} metric keys)")
    s = Structures.from_meta(load_meta(train_path, TRAIN_META))
    pool = [(str(k), str(sm)) for k, sm in zip(s.key14, s.smiles)]
    for path in database_paths:
        db = load_database(path)
        ks = db.key14 if db.key14 is not None else [None] * len(db.smiles)
        pool += [(str(k), str(sm)) for k, sm in zip(ks, db.smiles)]
        log(f"database {path}: {len(db.smiles):,} structures")
    pool = [(k, sm) for k, sm in pool if k not in keys]
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as p:
        canon = p.map(_canon_worker, [sm for _, sm in pool], chunksize=2000)
    seen, smiles, formulas = set(), [], []
    excl_formula = set()
    by_key = {str(k): str(sm) for k, sm in zip(s.key14, s.smiles)}
    for k in keys:
        c = canonical(by_key[k]) if k in by_key else None
        if c:
            excl_formula.add(c[1])
    for c in canon:
        if c is None or c[0] in seen:
            continue
        smi, form = c
        heavy = sum(n for el, n in parse_formula(form).items() if el != "H")
        if heavy > max_heavy or "+" in form or "-" in form:
            continue
        if form in excl_formula and metric_key(smi) in mkeys:
            continue  # a tautomer of an excluded structure
        seen.add(smi)
        smiles.append(smi)
        formulas.append(form)
    log(f"corpus: {len(smiles):,} structures after canonicalisation, dedupe and exclusion "
        f"({time.time() - start:.0f}s)")  # fmt: skip
    with ctx.Pool(workers) as p:
        fps = p.map(fingerprint, smiles, chunksize=2000)
    ok = np.array([f is not None for f in fps])
    smiles = [s_ for s_, o in zip(smiles, ok) if o]
    formulas = [f for f, o in zip(formulas, ok) if o]
    packed = np.stack([f for f in fps if f is not None]).astype(np.uint8)
    vocab = Vocab.build(smiles)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, smiles=np.array(smiles, dtype=object), formulas=np.array(formulas, dtype=object),
             fps=packed, vocab=np.array(vocab.tokens, dtype=object),
             excluded=np.array(sorted(keys), dtype=object))  # fmt: skip
    log(f"wrote {out}: {len(smiles):,} structures, {packed.shape[1] * 8} fingerprint bits, "
        f"{len(vocab.tokens)} tokens ({time.time() - start:.0f}s)")  # fmt: skip
    return out


# ---- the network (torch, training only) -----------------------------------------------------------
def _torch_net(nbits: int, vocab_size: int, emb: int = 128, hidden: int = 512, layers: int = 3,
               cond: int = 512):  # fmt: skip
    import torch
    from torch import nn

    class GenNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cond = nn.Sequential(nn.Linear(nbits + 2 * len(ELEMENTS), 1024), nn.ReLU(),
                                      nn.Dropout(0.1), nn.Linear(1024, cond), nn.ReLU())  # fmt: skip
            self.h0 = nn.Linear(cond, layers * hidden)
            self.c_in = nn.Linear(cond, 128)
            self.emb = nn.Embedding(vocab_size, emb)
            self.gru = nn.GRU(emb + 2 * N_REM + 128, hidden, layers, batch_first=True,
                              dropout=0.1 if layers > 1 else 0.0)  # fmt: skip
            self.out = nn.Linear(hidden, vocab_size)
            self.layers, self.hidden = layers, hidden

        def forward(self, fp, form, tokens, rem):
            c = self.cond(torch.cat([fp, form], 1))
            b, t = tokens.shape
            h0 = torch.tanh(self.h0(c)).view(b, self.layers, self.hidden).transpose(0, 1)
            x = torch.cat([self.emb(tokens), rem, self.c_in(c).unsqueeze(1).expand(-1, t, -1)], 2)
            y, _ = self.gru(x, h0.contiguous())
            return self.out(y)

    return GenNet()


def export(net, vocab: Vocab, path, config: dict) -> None:
    """The torch network's weights as float16 numpy arrays (numpy decoding, no torch needed)."""
    sd = {
        k: v.detach().cpu().float().numpy().astype(np.float16) for k, v in net.state_dict().items()
    }
    np.savez_compressed(path, vocab=np.array(vocab.tokens, dtype=object),
                        config=np.array(json.dumps(config)), **{f"w:{k}": v for k, v in sd.items()})  # fmt: skip


# ---- decoding (numpy) -------------------------------------------------------------------------
def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class FpGenerator:
    """Numpy decoder of an exported network: generate(fp probabilities, formula) -> [(SMILES, ll)]."""

    def __init__(self, weights: dict, vocab: Vocab, config: dict):
        self.w = {k: v.astype(np.float32) for k, v in weights.items()}
        self.vocab = vocab
        self.config = config
        self.layers = int(config["layers"])
        self.hidden = int(config["hidden"])
        self.nbits = int(config["nbits"])

    @classmethod
    def load(cls, path) -> FpGenerator | None:
        path = Path(path)
        if not path.exists():
            return None
        z = np.load(path, allow_pickle=True)
        weights = {k[2:]: z[k] for k in z.files if k.startswith("w:")}
        return cls(weights, Vocab(list(z["vocab"])), json.loads(str(z["config"])))

    # the network, one step at a time
    def _cond(self, fp: np.ndarray, form: np.ndarray) -> np.ndarray:
        w = self.w
        x = np.concatenate([fp, form])[None, :]
        x = np.maximum(x @ w["cond.0.weight"].T + w["cond.0.bias"], 0)
        return np.maximum(x @ w["cond.3.weight"].T + w["cond.3.bias"], 0)[0]

    def _step(self, tok: np.ndarray, rem: np.ndarray, cin: np.ndarray, h: np.ndarray):
        """tok (B,), rem (B, N_REM), h (L, B, H) -> (log-probabilities (B, V), new h)."""
        w, hid = self.w, self.hidden
        x = np.concatenate([w["emb.weight"][tok], rem_features(rem),
                            np.broadcast_to(cin, (len(tok), cin.shape[-1]))], 1)  # fmt: skip
        new = np.empty_like(h)
        for layer in range(self.layers):
            gi = x @ w[f"gru.weight_ih_l{layer}"].T + w[f"gru.bias_ih_l{layer}"]
            gh = h[layer] @ w[f"gru.weight_hh_l{layer}"].T + w[f"gru.bias_hh_l{layer}"]
            r = _sigmoid(gi[:, :hid] + gh[:, :hid])
            z = _sigmoid(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
            n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
            new[layer] = (1 - z) * n + z * h[layer]
            x = new[layer]
        logits = x @ w["out.weight"].T + w["out.bias"]
        logits -= logits.max(1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(1, keepdims=True)), new

    def _allowed(self, prev_kind, rem, depth, rings, length, max_len) -> np.ndarray:
        """(B, V) grammar and formula mask."""
        v = self.vocab
        b = len(prev_kind)
        rem_total = rem.sum(1)
        after_atomish = np.isin(prev_kind, (T_ATOM, T_DIGIT, T_CLOSE))
        start = prev_kind == -1
        ok = np.zeros((b, len(v.tokens)), bool)
        atoms = v.kind == T_ATOM
        # an atom: its element still has atoms to place (not right after an atom-less start issue)
        has = np.zeros((b, len(v.tokens)), bool)
        has[:, atoms] = rem[:, v.elem[atoms]] > 0
        ok |= has & (~np.isin(prev_kind, (T_OTHER,)))[:, None]
        n_open = np.array([int(r).bit_count() for r in rings])
        room = (length < max_len - 2)[:, None]
        ok[:, v.kind == T_OPEN] = (after_atomish & (rem_total > 0))[:, None]
        ok[:, v.kind == T_CLOSE] = (after_atomish & (depth > 0))[:, None]
        ok[:, v.kind == T_BOND] = ((after_atomish | (prev_kind == T_OPEN)) & (rem_total > 0))[
            :, None
        ]
        for i in np.flatnonzero(v.kind == T_DIGIT):
            lab = v.label[i]
            is_open = ((rings >> lab) & 1).astype(bool)
            ok[:, i] = (after_atomish | (prev_kind == T_BOND)) & (
                is_open | ((rem_total > 0) & (n_open < 6)))  # fmt: skip
        ok[:, v.kind == T_EOS] = (after_atomish & (rem_total == 0) & (depth == 0)
                                  & (n_open == 0))[:, None]  # fmt: skip
        ok[start] = False
        ok[np.ix_(start, np.flatnonzero(atoms))] = has[np.ix_(start, np.flatnonzero(atoms))]
        ok &= room | (v.kind == T_EOS)[None, :] | (v.kind == T_CLOSE)[None, :] | (
            v.kind == T_DIGIT)[None, :]  # fmt: skip
        return ok

    def _advance(self, tok, rem, depth, rings):
        v = self.vocab
        kind = v.kind[tok]
        rem = rem - v.onehot[tok].astype(np.int64)
        depth = depth + (kind == T_OPEN) - (kind == T_CLOSE)
        lab = np.where(kind == T_DIGIT, v.label[tok], 0)
        rings = np.where(kind == T_DIGIT, rings ^ (1 << lab), rings)
        return kind, rem, depth, rings

    def _init(self, fp_prob: np.ndarray, counts: dict[str, int]):
        fp = np.zeros(self.nbits, np.float32)
        fp[: min(self.nbits, len(fp_prob))] = fp_prob[: self.nbits]
        c = self._cond(fp, formula_vector(counts))
        h = np.tanh(c @ self.w["h0.weight"].T + self.w["h0.bias"]).reshape(self.layers, self.hidden)
        cin = c @ self.w["c_in.weight"].T + self.w["c_in.bias"]
        return h, cin

    def beam(self, fp_prob: np.ndarray, counts: dict[str, int], width: int = 64,
             max_len: int = MAX_LEN, alpha: float = 0.6) -> list[tuple[str, float]]:  # fmt: skip
        """Beam search under the formula: [(SMILES as decoded, length-normalised log-prob)]."""
        v = self.vocab
        h0, cin = self._init(fp_prob, counts)
        rem = heavy_counts(counts)[None, :]
        if rem.sum() == 0:
            return []
        seqs = [[]]
        logp = np.zeros(1)
        h = h0[:, None, :].copy()
        prev_kind = np.array([-1])
        depth, rings = np.zeros(1, np.int64), np.zeros(1, np.int64)
        tok = np.array([v.index[BOS]])
        done: list[tuple[str, float]] = []
        for t in range(max_len):
            lp, h = self._step(tok, rem, cin, h)
            mask = self._allowed(prev_kind, rem, depth, rings, np.full(len(tok), t), max_len)
            lp = np.where(mask, lp, -np.inf)
            total = logp[:, None] + lp
            flat = total.ravel()
            k = min(2 * width, int(np.isfinite(flat).sum()))
            if k == 0:
                break
            best = np.argpartition(-flat, k - 1)[:k]
            best = best[np.argsort(-flat[best])]
            src, nxt = np.divmod(best, lp.shape[1])
            keep = []
            for s_, n_, sc in zip(src, nxt, flat[best]):
                if v.kind[n_] == T_EOS:
                    length = len(seqs[s_]) + 1
                    done.append(("".join(v.tokens[i] for i in seqs[s_]), float(sc / length**alpha)))
                elif len(keep) < width:
                    keep.append((s_, n_, sc))
            if not keep or len(done) >= 4 * width:
                break
            src = np.array([k_[0] for k_ in keep])
            tok = np.array([k_[1] for k_ in keep])
            logp = np.array([k_[2] for k_ in keep])
            seqs = [seqs[s_] + [int(n_)] for s_, n_ in zip(src, tok)]
            h = h[:, src]
            prev_kind, rem, depth, rings = self._advance(tok, rem[src], depth[src], rings[src])
        done.sort(key=lambda x: -x[1])
        return done

    def sample(self, fp_prob: np.ndarray, counts: dict[str, int], n: int = 64,
               temperature: float = 1.0, max_len: int = MAX_LEN, seed: int = 0) -> list[tuple[str, float]]:  # fmt: skip
        """Ancestral sampling under the same constraints (diversity beyond the beam)."""
        v = self.vocab
        rng = np.random.default_rng(seed)
        h0, cin = self._init(fp_prob, counts)
        rem = np.repeat(heavy_counts(counts)[None, :], n, 0)
        if rem.sum() == 0:
            return []
        h = np.repeat(h0[:, None, :], n, 1)
        tok = np.full(n, v.index[BOS])
        prev_kind = np.full(n, -1)
        depth, rings = np.zeros(n, np.int64), np.zeros(n, np.int64)
        seqs = [[] for _ in range(n)]
        logp = np.zeros(n)
        alive = np.ones(n, bool)
        out = []
        for t in range(max_len):
            lp, h = self._step(tok, rem, cin, h)
            mask = self._allowed(prev_kind, rem, depth, rings, np.full(n, t), max_len)
            lp = np.where(mask, lp, -np.inf)
            with np.errstate(invalid="ignore"):  # rows with nothing allowed: dropped below
                p = np.exp((lp - lp.max(1, keepdims=True)) / temperature)
            p[~np.isfinite(lp)] = 0.0
            ps = p.sum(1)
            dead = (ps <= 0) & alive
            alive &= ~dead
            if not alive.any():
                break
            p = p / np.where(ps > 0, ps, 1.0)[:, None]
            nxt = np.array([rng.choice(len(row), p=row) if a else 0 for row, a in zip(p, alive)])
            logp = logp + np.where(alive, lp[np.arange(n), nxt], 0.0)
            for i in np.flatnonzero(alive):
                if v.kind[nxt[i]] == T_EOS:
                    out.append(("".join(v.tokens[j] for j in seqs[i]),
                                float(logp[i] / (len(seqs[i]) + 1) ** 0.6)))  # fmt: skip
                    alive[i] = False
                else:
                    seqs[i].append(int(nxt[i]))
            tok = np.where(alive, nxt, v.index[PAD])
            prev_kind, rem, depth, rings = self._advance(tok, rem, depth, rings)
        return out

    def generate(self, fp_prob: np.ndarray, formula: str, width: int = 64, samples: int = 64,
                 keep: int = 100) -> list[tuple[str, float]]:  # fmt: skip
        """Valid structures with exactly `formula` (hydrogens included), best first:
        [(canonical SMILES without stereo, log-likelihood per token)]."""
        counts = parse_formula(formula)
        raw = self.beam(fp_prob, counts, width)
        if samples:
            raw += self.sample(fp_prob, counts, samples)
        best: dict[str, float] = {}
        for smi, ll in raw:
            c = canonical(smi)
            if c is None or c[1] != formula:
                continue
            if ll > best.get(c[0], -np.inf):
                best[c[0]] = ll
        return sorted(best.items(), key=lambda x: -x[1])[:keep]


# ---- training ---------------------------------------------------------------------------------
def train(corpus, out, steps: int = 60_000, batch: int = 256, lr: float = 1e-3, hidden: int = 512,
          layers: int = 3, emb: int = 128, max_minutes: float = 420.0, device: str = "auto",
          val_every: int = 2000, seed: int = 0, log=print) -> dict:  # fmt: skip
    """Train on corpus.npz; the best (validation loss) weights are exported to `out` as training
    goes, so a run cut short still leaves a usable model."""
    import torch
    from torch import nn

    start = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    z = np.load(corpus, allow_pickle=True)
    smiles, formulas, fps = list(z["smiles"]), list(z["formulas"]), z["fps"]
    vocab = Vocab(list(z["vocab"]))
    nbits = fps.shape[1] * 8
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))  # fmt: skip
    n = len(smiles)
    order = rng.permutation(n)
    n_val = min(2000, max(1, n // 20))
    val, tr = order[:n_val], order[n_val:]
    forms = np.stack([formula_vector(parse_formula(f)) for f in formulas])
    config = {"nbits": nbits, "hidden": hidden, "layers": layers, "emb": emb,
              "corpus": str(corpus), "n": n}  # fmt: skip
    net = _torch_net(nbits, len(vocab.tokens), emb, hidden, layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    # warmup then cosine decay over `total` steps; `total` shrinks to what fits in max_minutes once
    # the speed is known, so a run that would be cut short still ends with a decayed rate
    total = [steps]

    def lr_at(i: int) -> float:
        warm = max(1, int(0.05 * total[0]))
        if i < warm:
            return (i + 1) / warm
        prog = min(1.0, (i - warm) / max(1, total[0] - warm))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    onehot = torch.tensor(vocab.onehot, device=dev)
    bits_lut = torch.tensor(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1),
                            dtype=torch.float32, device=dev)  # fmt: skip
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.index[PAD], reduction="mean")

    def batch_of(idx, augment: bool):
        seqs, keep = [], []
        for i in idx:
            smi = random_smiles(smiles[i], rng) if augment and rng.random() < 0.7 else smiles[i]
            ids = vocab.encode(smi) or vocab.encode(smiles[i])
            if ids is not None and len(ids) <= MAX_LEN:
                seqs.append(ids)
                keep.append(i)
        keep = np.array(keep)
        t = max(len(s_) for s_ in seqs)
        arr = np.full((len(seqs), t), vocab.index[PAD], np.int64)
        for j, s_ in enumerate(seqs):
            arr[j, : len(s_)] = s_
        tokens = torch.tensor(arr, device=dev)
        fp = bits_lut[torch.tensor(fps[keep].astype(np.int64), device=dev)].view(len(keep), -1)
        heavy = torch.tensor(np.stack([heavy_counts(parse_formula(formulas[i])) for i in keep]),
                             dtype=torch.float32, device=dev)  # fmt: skip
        # what is left to place when predicting token t+1: heavy atoms minus those in tokens[:t+1]
        rem = (heavy[:, None, :] - torch.cumsum(onehot[tokens[:, :-1]], 1)).clamp(min=0)
        remf = torch.cat([rem / 10.0, (rem > 0).float()], 2)
        form = torch.tensor(forms[keep], device=dev)
        return fp, form, tokens, remf

    def noisy(fp):
        """Symmetric bit noise, then soft values: what a predicted fingerprint looks like."""
        b = fp.shape[0]
        p_drop = torch.rand(b, 1, device=dev) * 0.35
        on = fp * (torch.rand_like(fp) > p_drop).float()
        n_on = fp.sum(1, keepdim=True).clamp(min=1)
        p_add = torch.rand(b, 1, device=dev) * 0.3 * n_on / (fp.shape[1] - n_on)
        noisy = torch.maximum(on, (torch.rand_like(fp) < p_add).float() * (1 - fp))
        soft = noisy * (0.55 + 0.45 * torch.rand_like(fp)) + (1 - noisy) * (
            0.15 * torch.rand_like(fp) * (torch.rand_like(fp) < 0.2).float())  # fmt: skip
        return soft

    def val_loss():
        net.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val), batch):
                fp, form, tokens, remf = batch_of(val[i : i + batch], False)
                logits = net(noisy(fp), form, tokens[:, :-1], remf)
                ce = loss_fn(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
                tot += ce.item() * len(tokens)
                cnt += len(tokens)
        net.train()
        return tot / max(cnt, 1)

    best, history = np.inf, []
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    log(f"training on {dev}: {len(tr):,} structures, {nbits} bits, {len(vocab.tokens)} tokens, "
        f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")  # fmt: skip
    t_loop = time.time()
    step = 0
    while step < total[0]:
        step += 1
        if step == 301:  # measured speed: fit the schedule into the time budget
            per = (time.time() - t_loop) / 300
            left = max_minutes * 60 - (time.time() - start)
            fits = 300 + int(0.9 * left / per)
            if fits < total[0]:
                log(f"{per * 1000:.0f} ms per step: {fits:,} steps fit in {max_minutes:.0f} "
                    f"minutes (asked {total[0]:,})")  # fmt: skip
                total[0] = max(fits, 1000)
        idx = rng.choice(tr, batch, replace=False) if len(tr) >= batch else rng.choice(tr, batch)
        fp, form, tokens, remf = batch_of(idx, True)
        with torch.autocast(dev.type, enabled=use_amp):
            logits = net(noisy(fp), form, tokens[:, :-1], remf)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        out_of_time = (time.time() - start) / 60 > max_minutes
        if step % val_every == 0 or step == total[0] or out_of_time:
            vl = val_loss()
            history.append((step, loss.item(), vl))
            log(f"step {step:,}: train {loss.item():.3f} val {vl:.3f} ({time.time() - start:.0f}s)")
            if vl < best:
                best = vl
                export(net, vocab, out, {**config, "step": step, "val_loss": vl})
        if out_of_time:
            log(f"stopped at {max_minutes:.0f} minutes")
            break
    return {"best_val_loss": best, "history": history, "out": str(out)}


def check(model_path, corpus, n: int = 50, seed: int = 1, noise: float = 0.2, log=print) -> dict:
    """Exact recovery from the true fingerprint (with `noise` bits dropped) and formula, on corpus
    structures (a sanity check of the decoder, not a class-3 estimate)."""
    gen = FpGenerator.load(model_path)
    z = np.load(corpus, allow_pickle=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(z["smiles"]), min(n, len(z["smiles"])), replace=False)
    ranks = []
    for i in idx:
        bits = np.unpackbits(z["fps"][i]).astype(np.float32)
        bits *= rng.random(len(bits)) > noise
        out = gen.generate(bits * 0.9, str(z["formulas"][i]), width=32, samples=32)
        got = [s_ for s_, _ in out]
        ranks.append(got.index(str(z["smiles"][i])) + 1 if str(z["smiles"][i]) in got else np.inf)
    r = np.array(ranks)
    res = {"n": len(r), "top1": float(np.mean(r <= 1)), "top10": float(np.mean(r <= 10)),
           "any": float(np.mean(np.isfinite(r)))}  # fmt: skip
    log(f"recovery from its own fingerprint ({noise:.0%} bits dropped): {res}")
    return res


# ---- formula candidates for a query -------------------------------------------------------------
def decompose(mass: float, ppm: float = 5.0, top: int = 3) -> list[str]:
    """Neutral formulas CcHhNnOoSs within `ppm` of `mass` that pass the Seven Golden Rules'
    element ratios and RDBE checks, closest first (for queries whose window lists nothing)."""
    from casmi26.chem import MONOISOTOPIC as M

    tol = mass * ppm * 1e-6
    out = []
    for s in range(3):
        for n in range(7):
            for o in range(31):
                rest = mass - s * M["S"] - n * M["N"] - o * M["O"]
                for c in range(max(1, int(rest / 14.5) - 2), int(rest / 12.0) + 1):
                    h = round((rest - c * 12.0) / M["H"])
                    if h < 0:
                        continue
                    err = abs(c * 12.0 + h * M["H"] + n * M["N"] + o * M["O"] + s * M["S"] - mass)
                    rdbe = c - h / 2 + n / 2 + 1
                    if err > tol or rdbe < 0 or rdbe != int(rdbe):
                        continue
                    if not (0.2 <= h / c <= 3.1 and n / c <= 1.3 and o / c <= 1.2 and s / c <= 0.8):
                        continue
                    f = hill({"C": c, "H": h, "N": n, "O": o, "S": s})
                    out.append((err + 0.3e-6 * mass * (n + 2 * s), f))
    out.sort()
    return [f for _, f in out[:top]]


def query_formulas(table, fp_scores: np.ndarray | None, mass: float, top: int = 3) -> list[str]:
    """The formulas to generate for: those of the tier-0 candidates of the query's window, ranked
    by their best fingerprint score (then how many candidates share them); mass decomposition
    when the window is empty."""
    from casmi26.ranker import formula

    if table is not None and len(table):
        tier0 = (table["tier"].to_numpy() == 0) if "tier" in table else np.ones(len(table), bool)
        forms = [formula(s_) if t else None for s_, t in zip(table["smiles"], tier0)]
        fp = np.asarray(fp_scores if fp_scores is not None else np.zeros(len(table)), np.float64)
        best: dict[str, tuple[float, int]] = {}
        for f, sc in zip(forms, np.nan_to_num(fp, nan=-np.inf)):
            if not f or "+" in f or "-" in f:
                continue
            b, cnt = best.get(f, (-np.inf, 0))
            best[f] = (max(b, sc), cnt + 1)
        if best:
            return [f for f, _ in sorted(best.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:top]]
    return decompose(mass, top=top)


# ---- CLI ---------------------------------------------------------------------------------------
def main(argv: list[str] | None = None):
    from casmi26 import paths
    from casmi26.data import TRAIN

    parser = argparse.ArgumentParser(description="Fingerprint-conditioned structure generator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus", help="build corpus.npz (structures, fingerprints, vocabulary)")
    c.add_argument("--data", type=Path, default=None)
    c.add_argument("--database", type=Path, action="append", default=[])
    c.add_argument("--exclude-keys", type=Path, default=None,
                   help="more InChIKey first blocks to keep out (default: the package's "
                   "c3r_keys.txt when present)")  # fmt: skip
    c.add_argument("--out", type=Path, default=Path("fpgen-work/corpus.npz"))
    c.add_argument("--workers", type=int, default=None)
    t = sub.add_parser("train", help="train and export the decoder")
    t.add_argument("--corpus", type=Path, default=Path("fpgen-work/corpus.npz"))
    t.add_argument("--out", type=Path, default=Path("models") / MODEL_FILE)
    t.add_argument("--steps", type=int, default=60_000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--max-minutes", type=float, default=420.0)
    t.add_argument("--device", default="auto")
    t.add_argument("--val-every", type=int, default=2000)
    k = sub.add_parser("check", help="exact recovery from own fingerprints (sanity check)")
    k.add_argument("--model", type=Path, default=Path("models") / MODEL_FILE)
    k.add_argument("--corpus", type=Path, default=Path("fpgen-work/corpus.npz"))
    k.add_argument("--n", type=int, default=50)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    if args.cmd == "corpus":
        from casmi26.databases import read_keys

        data = Path(args.data or paths.data_dir()) / TRAIN
        keys_file = args.exclude_keys or Path(__file__).with_name("c3r_keys.txt")
        extra = read_keys(keys_file) if Path(keys_file).exists() else set()
        log(f"extra exclusions: {len(extra)} keys from {keys_file if extra else 'none'}")
        return build_corpus(data, args.database, args.out, extra_keys=extra,
                            workers=args.workers, log=log)  # fmt: skip
    if args.cmd == "train":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        return train(args.corpus, args.out, args.steps, args.batch, args.lr, args.hidden,
                     args.layers, max_minutes=args.max_minutes, device=args.device,
                     val_every=args.val_every, log=log)  # fmt: skip
    return check(args.model, args.corpus, args.n, log=log)


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
