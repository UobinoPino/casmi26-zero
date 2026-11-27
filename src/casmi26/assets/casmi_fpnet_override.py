"""FPNet-2: drop-in replacement for casmi/fpnet.py (Ahmed's casmi26-v3-models package).

Installed as casmi/fpnet.py next to the original, renamed casmi/fpnet_base.py (casmi26.fpnet2
does this when it assembles a code folder). Everything the original exports is re-exported, so
the PubChem channel (pc_runner / probe_core2: fpnet.ModelBank, fpnet.prep_peaks) and the training
data (traindata) work unchanged. Checkpoints may carry an `ext` dict of optional extensions; a
checkpoint without it builds and runs exactly the original model:

  mz_lo      finest Fourier wavelength exponent for m/z, neutral loss and precursor (original -2,
             i.e. 0.01 Da; -4 resolves mass defect)
  ecm        feed the centre-of-mass collision energy E_lab * 28 / (28 + m_ion) (N2 gas) instead
             of the lab energy: heavy ions fragment less at the same eV
  n_instr,   instrument-family and source-library embeddings added to the global token; at test
  n_lib      time test_instr / test_lib are used (timsTOF, enveda-180)
  n_aux      an auxiliary head (training only: RDBE, sugar count, natural-product substructures)
  multi      every spectrum of a molecule (one polarity) in ONE sequence instead of one merged peak list: each peak
             carries its own spectrum's precursor (so the neutral loss is right for every adduct), collision energy,
             adduct and slot (spectra ordered by energy); the value is the number of slots. The items come from
             multi_item, and collate_pk gives the per-peak arrays the forward takes as pk_* keywords.
  mdiff      mass differences between peaks as a bias of the attention (C2): for every pair of peaks the signed m/z
             difference (key minus query) goes through a Fourier embedding (wavelengths 0.02 to 500 Da) and a small
             network to one number per head, added to the attention scores of every block. The global token has no
             bias. The last layer starts at zero, so the model starts as the one without it.
"""

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn

from . import fpnet_base as _b
from .fpnet_base import *


class FPNet(_b.FPNet):
    def __init__(self, nbits, d=512, layers=8, heads=8, drop=0.1, n_elem=10, ext=None):
        super().__init__(nbits, d=d, layers=layers, heads=heads, drop=drop, n_elem=n_elem)
        self.ext = dict(ext or {})
        e = self.ext
        if e.get("mz_lo") is not None:
            self.mz_emb = _b.SinEmb(d, lo=float(e["mz_lo"]))
            self.nl_emb = _b.SinEmb(d, lo=float(e["mz_lo"]))
            self.prec_emb = _b.SinEmb(d, lo=float(e["mz_lo"]))
        if e.get("n_instr"):
            self.instr_emb = nn.Embedding(int(e["n_instr"]), d)
            self.lib_emb = nn.Embedding(int(e["n_lib"]), d)
            nn.init.zeros_(self.instr_emb.weight)
            nn.init.zeros_(self.lib_emb.weight)
        if e.get("multi"):
            self.sp_ce = nn.Linear(d // 4 + 1, d)
            self.sp_ad = nn.Embedding(_b.N_ADDUCT, d)
            self.sp_ix = nn.Embedding(int(e["multi"]), d)
            for w in (self.sp_ce.weight, self.sp_ce.bias, self.sp_ad.weight, self.sp_ix.weight):
                nn.init.zeros_(w)                   # starts as the plain model: the spectrum terms are learned
        if e.get("mdiff"):
            self.md_emb = _b.SinEmb(MD_DIM, lo=-1.7, hi=2.7)     # finer than 0.02 Da is the noise of the m/z itself
            self.md = nn.Sequential(nn.Linear(MD_DIM, MD_DIM), nn.GELU(), nn.Linear(MD_DIM, heads))
            nn.init.zeros_(self.md[2].weight)
            nn.init.zeros_(self.md[2].bias)
        if e.get("n_aux"):
            self.aux_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, int(e["n_aux"])))
        self.aux = None

    def forward(self, mz, it, pad, prec, ad, ce, ce_known, merged, mode, return_emb=False, instr=None, lib=None,
                pk_prec=None, pk_ad=None, pk_ce=None, pk_cek=None, pk_ix=None):
        e = self.ext
        b_, _n = mz.shape
        multi = bool(e.get("multi")) and pk_prec is not None
        nl = ((pk_prec if multi else prec[:, None]) - mz).clamp(min=0)
        pf = torch.cat([self.mz_emb(mz), self.nl_emb(nl), self.int_emb(torch.stack([it, it * it], -1))], -1)
        p = self.pk(pf)
        if multi:                                   # what the peak's own spectrum was: energy, adduct, slot
            ce_pk = pk_ce * 280.0 / (28.0 + pk_prec) if e.get("ecm") else pk_ce
            p = p + self.sp_ce(torch.cat([self.ce_emb(ce_pk / 10.0 + 1.0), pk_cek.unsqueeze(-1)], -1)) \
                + self.sp_ad(pk_ad) + self.sp_ix(pk_ix.clamp(max=int(e["multi"]) - 1))
        ce_in = ce * 280.0 / (28.0 + prec) if e.get("ecm") else ce   # x10: same embedding range as eV
        g = self.gl(torch.cat([self.prec_emb(prec), self.ce_emb(ce_in / 10.0 + 1.0),
                               ce_known.unsqueeze(-1), merged.unsqueeze(-1), mode.unsqueeze(-1),
                               torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad)
        if e.get("n_instr"):
            if instr is None:
                instr = torch.full_like(ad, int(e.get("test_instr", 0)))
            if lib is None:
                lib = torch.full_like(ad, int(e.get("test_lib", 0)))
            g = g + self.instr_emb(instr) + self.lib_emb(lib)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(b_, 1, dtype=torch.bool, device=pad.device), pad], 1)
        if e.get("mdiff"):                           # (B, heads, N+1, N+1): the pair bias, -inf on the padded keys
            bias = self.md(self.md_emb(mz[:, None, :] - mz[:, :, None])).permute(0, 3, 1, 2)
            bias = F.pad(bias, (1, 0, 1, 0)).masked_fill(pad[:, None, None, :], float("-inf"))
            for blk in self.blocks:
                x = _block_biased(blk, x, bias)
        else:
            for blk in self.blocks:
                x = blk(x, pad)
        x = self.norm(x)
        msk = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)
        emb = torch.cat([x[:, 0], mean], -1)
        z = self.head(emb)
        self.aux = self.aux_head(emb) if hasattr(self, "aux_head") else None
        if return_emb:
            return z, self.elem_head(emb), emb
        return z, self.elem_head(emb)


MD_DIM = 32          # Fourier features of a mass difference (mdiff)


def _block_biased(blk, x, bias):
    """fpnet_base.Block.forward with a float attention mask (the pair bias, -inf on padded keys) in place of the
    boolean one."""
    b_, n, d = x.shape
    y = blk.n1(x)
    q, k, v = blk.qkv(y).view(b_, n, 3, blk.h, d // blk.h).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
    x = x + blk.drop(blk.o(a.transpose(1, 2).reshape(b_, n, d)))
    return x + blk.drop(blk.ff(blk.n2(x)))


MAX_TOK = 384        # peaks of one multi-spectrum sequence
MAX_SPEC = 6


def multi_item(specs, mode, max_tok=MAX_TOK, max_spec=MAX_SPEC):
    """Every spectrum of one molecule and polarity as one item (the `multi` extension).

    specs: dicts with mz, it (raw peaks), prec, adduct_ix, ce (eV, nan = unknown), n (spectra merged into it).
    The spectra are ordered by collision energy (unknown last), each is cleaned by prep_peaks on its own (so its base
    peak is 1) with a cap of max_tok / number of spectra peaks, and the peaks are concatenated. The global token takes
    the first spectrum's precursor and adduct and the mean known energy."""
    known = lambda s: s["ce"] is not None and not np.isnan(s["ce"])
    specs = sorted(specs, key=lambda s: (0, float(s["ce"]), float(s["prec"])) if known(s) else (1, 0.0, float(s["prec"])))[:max_spec]
    cap = min(_b.MAX_PEAKS, max_tok // max(1, len(specs)))
    mz, it, pp, pa, pc, pk, px = [], [], [], [], [], [], []
    for k, s in enumerate(specs):
        m, i = _b.prep_peaks(s["mz"], s["it"], s["prec"], max_peaks=cap)
        n = len(m)
        mz.append(m); it.append(i)
        pp.append(np.full(n, s["prec"], np.float32)); pa.append(np.full(n, s["adduct_ix"], np.int64))
        pc.append(np.full(n, float(s["ce"]) if known(s) else 0.0, np.float32)); pk.append(np.full(n, 1.0 if known(s) else 0.0, np.float32))
        px.append(np.full(n, k, np.int64))
    ces = [float(s["ce"]) for s in specs if known(s)]
    cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    return {"mz": cat(mz, np.float32), "it": cat(it, np.float32), "prec": float(specs[0]["prec"]), "adduct_ix": int(specs[0]["adduct_ix"]),
            "ce": float(np.mean(ces)) if ces else 0.0, "ce_known": 1.0 if ces else 0.0,
            "n_merged": min(int(sum(max(1, int(s.get("n", 1))) for s in specs)), 8), "mode": float(mode),
            "pk_prec": cat(pp, np.float32), "pk_ad": cat(pa, np.int64), "pk_ce": cat(pc, np.float32), "pk_cek": cat(pk, np.float32),
            "pk_ix": cat(px, np.int64)}


def collate_pk(items):
    """The per-peak arrays of multi_item items, padded like collate pads mz: {pk_*: (B, N) numpy}."""
    n = max(1, max(len(x["mz"]) for x in items))
    out = {}
    for k, dt in (("pk_prec", np.float32), ("pk_ad", np.int64), ("pk_ce", np.float32), ("pk_cek", np.float32), ("pk_ix", np.int64)):
        a = np.zeros((len(items), n), dt)
        for i, x in enumerate(items):
            a[i, :len(x[k])] = x[k]
            if k == "pk_prec" and len(x[k]) == 0:
                a[i, 0] = x["prec"]
        out[k] = a
    return out


def save_ckpt(path, model, step, extra=None):
    d = {"model": model.state_dict(), "step": step, "nbits": model.nbits, "d": model.d, "layers": model.layers,
         "heads": model.heads, "ext": getattr(model, "ext", {})}
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8), ext=ck.get("ext"))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class ModelBank(_b.ModelBank):
    """As the original, built with this module's load_model (extended checkpoints)."""

    def __init__(self, paths, device="cuda"):
        self.device = device
        self.models = [load_model(p, device) for p in paths]
        self.nbits = self.models[0].nbits
        self.dtype = _b.autocast_dtype(device)
