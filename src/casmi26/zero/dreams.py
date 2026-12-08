"""DreaMS, the public spectrum transformer (pluskal-lab/DreaMS, MIT licence, weights roman-bushuiev/DreaMS on Hugging
Face), as a spectrum encoder of ours: its forward written again here, so neither its package nor its pinned versions
(torch 2.2, pytorch-lightning 2.0) are needed, on the node or on Kaggle.

Weights   ssl_model.ckpt only: the model pretrained without labels (masked peaks of unannotated MassIVE spectra). Its
          fine-tuned sibling (embedding_model.ckpt) learnt from library spectra with structures and is not used: it
          may have seen the panel's molecules with their answers.
Convert   the checkpoint is a Lightning pickle: it is read with an unpickler that builds tensors, plain containers and
          argparse's Namespace only; any other object of the file (their classes, a callback, a path) becomes an
          inert stand-in, so nothing of the file runs. Written: dreams_ssl.pt (the backbone's weights, the masked-peak
          head kept for the check, the hyperparameters as plain values) and dreams_args.json.
Input     as DreaMS's own SpectrumPreprocessor with DataFormatA: the 60 strongest peaks kept in m/z order, padded with
          zeros to 60, intensities relative to the strongest, the precursor prepended as a peak of intensity 1.1:
          61 tokens of (m/z, intensity). The model knows positive spectra of charge 1 with m/z up to 1000 only: a row
          of another polarity, a precursor above 1000 or fewer than 3 peaks gets no embedding (ok = False).
Output    "api": what DreaMS's dreams_intermediates returns, the output of the last layer's feed-forward block at the
          precursor token (their embedding); "hidden": the last layer's state at that token.
Check     the masked-peak head on spectra of ours: a few peaks of each have their m/z replaced by the mask value and
          the model names their m/z; a model read wrongly names noise (about 0% within 1 Da).

    python -m casmi26.zero.dreams convert --ckpt ssl_model.ckpt --out DIR
    python -m casmi26.zero.dreams check --model DIR/dreams_ssl.pt --cache CACHE [--n 3000] [--device cuda]
    python -m casmi26.zero.dreams embed --model DIR/dreams_ssl.pt --cache CACHE --out OUT [--device cuda]
        [--batch 512] [--max-gb 1.5] [--dims 256] [--limit N]
embed writes OUT/emb.npy (float16, one row per row of CACHE/rows.parquet; zeros where ok is False), OUT/ok.npy and
OUT/emb.json (written last). When the whole matrix would pass --max-gb it is projected on its --dims first principal
axes (fitted on the rows that are ok) and the projection is kept in OUT/proj.npz for the test's spectra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCHEMA = "zero-dreams-1"
N_PEAKS = 60                    # dreams_intermediates' n_highest_peaks
PREC_INTENS = 1.1               # SpectrumPreprocessor's prec_intens
MAX_MZ = 1000.0                 # DataFormatA: max_mz = max_prec_mz = 1000, charge 1
MIN_PEAKS = 3                   # DataFormatA: min_peaks_n
HEADS = ("ff_out.", "ff_out_intens.", "ro_out.", "mz_masking_loss.")


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- reading the checkpoint without running it ---------------------------------------------------------------------
class _Inert:
    """What any object of the pickle that is not a tensor or a plain container becomes: it keeps what it was given."""
    _where = "?"

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2 and (state[0] is None or isinstance(state[0], dict)):
            state = {**(state[0] or {}), **(state[1] or {})}
        if isinstance(state, dict):
            self.__dict__.update({k: v for k, v in state.items() if isinstance(k, str)})
        else:
            self._state = state

    def __repr__(self):
        return f"<inert {self._where}>"


_ALLOWED = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("argparse", "Namespace"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "slice"), ("builtins", "complex"),
    ("builtins", "tuple"), ("builtins", "list"), ("builtins", "dict"), ("builtins", "bytearray"),
    ("builtins", "object"), ("copyreg", "_reconstructor"),
    ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor_v3"),
    ("torch._utils", "_rebuild_parameter"), ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch", "Size"), ("torch", "device"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
}


class _SafeUnpickler(pickle.Unpickler):
    seen: set = set()

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module == "torch":                       # dtypes (torch.float32) and storage types, nothing callable else
            obj = getattr(torch, name, None)
            if isinstance(obj, torch.dtype) or (isinstance(obj, type) and name.endswith("Storage")):
                return obj
        _SafeUnpickler.seen.add(f"{module}.{name}")
        return type(name, (_Inert,), {"_where": f"{module}.{name}"})


_SAFE_PICKLE = types.ModuleType("casmi26_safe_pickle")
_SAFE_PICKLE.Unpickler = _SafeUnpickler
_SAFE_PICKLE.load = pickle.load
_SAFE_PICKLE.loads = pickle.loads
_SAFE_PICKLE.__version__ = "0"


def read_checkpoint(path) -> tuple[dict, dict, list[str]]:
    """(state_dict, hyperparameters as plain values, the classes of the file that were made inert)."""
    _SafeUnpickler.seen = set()
    ck = torch.load(str(path), map_location="cpu", pickle_module=_SAFE_PICKLE, weights_only=False)
    if not isinstance(ck, dict) or "state_dict" not in ck:
        raise ValueError(f"{path}: not a Lightning checkpoint (no state_dict)")
    state = {k: v for k, v in ck["state_dict"].items() if isinstance(v, torch.Tensor)}
    hp = ck.get("hyper_parameters") or {}
    args = hp.get("args") if isinstance(hp, dict) else None
    raw = vars(args) if args is not None and hasattr(args, "__dict__") else (hp if isinstance(hp, dict) else {})
    plain = {}
    for k, v in raw.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            plain[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
            plain[k] = list(v)
        elif isinstance(v, _Inert):
            plain[k] = f"<{v._where}>"
    return state, plain, sorted(_SafeUnpickler.seen)


def sha256(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def convert(ckpt, out) -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state, args, inert = read_checkpoint(ckpt)
    _log(f"read {ckpt}: {len(state)} tensors; made inert: {', '.join(inert) or 'nothing'}", start)
    fmt = str(args.get("dformat", ""))
    if fmt and "DataFormatA" not in fmt:
        raise ValueError(f"the checkpoint's data format is {fmt}, not DataFormatA: the input of this module would be wrong")
    if args.get("charge_feature"):
        raise ValueError("the checkpoint wants the charge as a feature: not written for that")
    back = {k: v.float().contiguous() for k, v in state.items() if not k.startswith(HEADS)}
    head = {k: v.float().contiguous() for k, v in state.items() if k.startswith("ff_out.")}
    net = DreamsNet.from_state(back, args)          # fails here, not on the node, if the file is not what we read
    info = {"schema": SCHEMA, "source": Path(ckpt).name, "sha256": sha256(ckpt), "tensors": len(back),
            "parameters": int(sum(p.numel() for p in net.parameters())), "head": sorted(head), "inert": inert,
            "d_model": net.d_model, "layers": net.n_layers, "heads": net.n_heads, "graphormer": net.graphormer,
            "pre_norm": net.pre_norm, "scale_norm": net.scale_norm, "fourier": int(net.fourier_enc.b.shape[1])}
    torch.save({"schema": SCHEMA, "args": args, "state": back, "head": head, "info": info}, out / "dreams_ssl.pt")
    (out / "dreams_args.json").write_text(json.dumps({"info": info, "args": args}, indent=1, default=str))
    _log(f"ZDREAMS convert: {info['parameters']:,} parameters, d_model {net.d_model}, {net.n_layers} layers, "
         f"{net.n_heads} heads, graphormer {net.graphormer}, pre-norm {net.pre_norm}, scale-norm {net.scale_norm}, "
         f"{info['fourier']} frequencies; masked-peak head: {'yes' if head else 'no'}; sha256 {info['sha256'][:16]}; "
         f"written {out / 'dreams_ssl.pt'} ({(out / 'dreams_ssl.pt').stat().st_size / 1e6:.0f} MB)", start)
    return info


# ---- the model -------------------------------------------------------------------------------------------------------
def _mlp(state: dict, prefix: str, act_last: bool) -> nn.Sequential:
    """DreaMS's FeedForward rebuilt from its weights: Linear, Dropout, ReLU between, ReLU after the last when act_last
    (the same indices, so the state dict loads as it is)."""
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in state if k.startswith(prefix) and k.endswith(".weight")})
    if not idx:
        raise ValueError(f"no weights under {prefix}")
    layers: list[nn.Module] = []
    for j, i in enumerate(idx):
        while len(layers) < i:
            layers.append(nn.Identity())
        w = state[f"{prefix}{i}.weight"]
        layers.append(nn.Linear(w.shape[1], w.shape[0], bias=f"{prefix}{i}.bias" in state))
        last = j == len(idx) - 1
        if not last:
            layers.append(nn.Dropout(0.0))
            layers.append(nn.ReLU())
        elif act_last:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _last(seq: nn.Sequential) -> nn.Linear:
    return [m for m in seq if isinstance(m, nn.Linear)][-1]


class _Wrap(nn.Module):
    def __init__(self, seq: nn.Sequential):
        super().__init__()
        self.ff = seq

    def forward(self, x):
        return self.ff(x)


class _ScaleNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * (self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-5))


class _Att(nn.Module):
    def __init__(self, d: int, heads: int, bias: bool, d_graph: int):
        super().__init__()
        self.d, self.h = d, heads
        self.weights = nn.Parameter(torch.zeros(4 * d, d))
        self.biases = nn.Parameter(torch.zeros(4 * d)) if bias else None
        self.lin_graphormer = nn.Linear(d_graph, heads, bias=False) if d_graph else None

    def _proj(self, x, a, b):
        return F.linear(x, self.weights[a:b], None if self.biases is None else self.biases[a:b])


class _FF(nn.Module):
    def __init__(self, d: int, bias: bool):
        super().__init__()
        self.in_proj = nn.Linear(d, 4 * d, bias=bias)
        self.out_proj = nn.Linear(4 * d, d, bias=bias)

    def forward(self, x):
        return self.out_proj(F.relu(self.in_proj(x)))


class _Encoder(nn.Module):
    def __init__(self, d, layers, heads, bias, d_graph, pre_norm, scale_norm):
        super().__init__()
        self.atts = nn.ModuleList([_Att(d, heads, bias, d_graph) for _ in range(layers)])
        self.ffs = nn.ModuleList([_FF(d, bias) for _ in range(layers)])
        n = 2 * layers + (1 if pre_norm else 0)
        self.scales = nn.ModuleList([_ScaleNorm() if scale_norm else nn.LayerNorm(d) for _ in range(n)])


class _Fourier(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("b", torch.zeros(1, n))

    def forward(self, x):
        # in float32 also under autocast (fine-tuning in bfloat16): the high frequencies of an m/z need every digit
        with torch.autocast(x.device.type, enabled=False):
            x = 2 * torch.pi * x.float() @ self.b.float()
            return torch.cat((torch.cos(x), torch.sin(x)), dim=-1)


class DreamsNet(nn.Module):
    """DreaMS's backbone at inference (no dropout), the same names as its state dict."""

    def __init__(self, state: dict, args: dict):
        super().__init__()
        if args.get("vanilla_transformer"):
            raise ValueError("vanilla_transformer checkpoints are not written for")
        if args.get("d_mz_token") and not args.get("d_fourier"):
            raise ValueError("m/z tokens instead of Fourier features: not written for")
        if str(args.get("attn_mech", "dot-product")) != "dot-product":
            raise ValueError(f"attention {args.get('attn_mech')}: only dot-product is written")
        self.max_mz = float(args.get("max_mz") or MAX_MZ)
        self.fourier_enc = _Fourier(state["fourier_enc.b"].shape[1])
        self.ff_fourier = _Wrap(_mlp(state, "ff_fourier.ff.", True))
        self.ff_peak = _Wrap(_mlp(state, "ff_peak.ff.", True))
        if self.ff_peak.ff[0].in_features != 2:
            raise ValueError(f"the peak tokens have {self.ff_peak.ff[0].in_features} features, not (m/z, intensity)")
        if self.ff_fourier.ff[0].in_features != 2 * state["fourier_enc.b"].shape[1]:
            raise ValueError("the Fourier block does not take cos and sin of every frequency")
        d = _last(self.ff_fourier.ff).out_features + _last(self.ff_peak.ff).out_features
        layers = len({k.split(".")[2] for k in state if k.startswith("transformer_encoder.atts.")})
        heads = int(args["n_heads"])
        g = state.get("transformer_encoder.atts.0.lin_graphormer.weight")
        self.graphormer = bool(args.get("graphormer_mz_diffs"))
        self.graph_param = g is not None
        if self.graph_param and not self.graphormer:
            raise ValueError("graphormer weights in a checkpoint whose arguments say no graphormer")
        if self.graph_param and g.shape[0] != heads:
            raise ValueError(f"graphormer weights for {g.shape[0]} heads, arguments say {heads}")
        n_scales = len({k.split(".")[2] for k in state if k.startswith("transformer_encoder.scales.")})
        self.pre_norm = n_scales == 2 * layers + 1
        if not self.pre_norm and n_scales != 2 * layers:
            raise ValueError(f"{n_scales} norms for {layers} layers")
        if "pre_norm" in args and bool(args["pre_norm"]) != self.pre_norm:
            raise ValueError(f"the arguments say pre_norm={args['pre_norm']}, the weights say {self.pre_norm}")
        self.scale_norm = "transformer_encoder.scales.0.scale" in state
        bias = "transformer_encoder.atts.0.biases" in state
        self.d_model, self.n_layers, self.n_heads = d, layers, heads
        self.transformer_encoder = _Encoder(d, layers, heads, bias, 0 if g is None else g.shape[1], self.pre_norm, self.scale_norm)
        if "ff_out.ff.0.weight" in state:
            self.ff_out = _Wrap(_mlp(state, "ff_out.ff.", False))
        self.mask_val = float(args.get("mask_val", -1.0))
        self.bin = float(args.get("hot_mz_bin_size") or 0.05)
        self.objective = str(args.get("train_objective", ""))

    @classmethod
    def from_state(cls, state: dict, args: dict, head: dict | None = None) -> "DreamsNet":
        full = {**state, **(head or {})}
        net = cls(full, args)
        want = {k: v for k, v in full.items() if k != "fourier_enc.Fourier frequencies"}
        missing, unexpected = net.load_state_dict(want, strict=False)
        if missing or unexpected:
            raise ValueError(f"the weights do not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
        return net.eval()

    @classmethod
    def load(cls, path, head: bool = False) -> "DreamsNet":
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
        if ck.get("schema") != SCHEMA:
            raise ValueError(f"{path}: not a model of casmi26.zero.dreams")
        return cls.from_state(ck["state"], ck["args"], ck["head"] if head else None)

    def forward(self, spec: torch.Tensor, tokens: bool = False):
        """spec (B, N, 2) of tokens(); returns (api, hidden) at the precursor token, (B, d) each; tokens: the last
        layer's state at every token too."""
        pad = spec[:, :, 0] == 0
        peak = self.ff_peak(spec / spec.new_tensor([self.max_mz, 1.0]))
        four = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak, four], dim=-1)
        if self.graphormer and not self.graph_param:
            s = four.sum(-1)
            fixed = (s[:, :, None] - s[:, None, :]).unsqueeze(1)
        enc = self.transformer_encoder
        B, N, d = x.shape
        h, hd = self.n_heads, d // self.n_heads
        api = None
        for i in range(self.n_layers):
            att, ff = enc.atts[i], enc.ffs[i]
            s_att, s_ff = enc.scales[2 * i], enc.scales[2 * i + 1]
            r = x
            y = s_att(x) if self.pre_norm else x
            q, k, v = att._proj(y, 0, 3 * d).chunk(3, dim=-1)
            q = q.reshape(B, N, h, hd).transpose(1, 2)
            k = k.reshape(B, N, h, hd).transpose(1, 2)
            v = v.reshape(B, N, h, hd).transpose(1, 2)
            w = (q @ k.transpose(-2, -1)) * hd ** -0.5
            if self.graphormer:
                if self.graph_param:                 # W(f_i - f_j) = W f_i - W f_j: no (B, N, N, d) tensor
                    p = att.lin_graphormer(four)     # (B, N, h)
                    w = w + (p[:, :, None, :] - p[:, None, :, :]).permute(0, 3, 1, 2)
                else:
                    w = w + fixed
            w = w.masked_fill(pad[:, None, :, None], -1e9)   # DreaMS masks the padded queries' rows, not the keys
            o = (torch.softmax(w, dim=-1) @ v).transpose(1, 2).reshape(B, N, d)
            x = r + att._proj(o, 3 * d, 4 * d)
            x = s_att(x) if not self.pre_norm else x
            r = x
            y = s_ff(x) if self.pre_norm else x
            y = ff(y)
            if i == self.n_layers - 1:
                api = y[:, 0]
            x = r + y
            x = s_ff(x) if not self.pre_norm else x
        if self.pre_norm:
            x = enc.scales[-1](x)
        return (api, x[:, 0], x) if tokens else (api, x[:, 0])


# ---- the GPU ---------------------------------------------------------------------------------------------------------
def pick_device(device: str) -> str:
    """cuda: the GPU of the node with the most free memory (the cluster does not keep one job's GPU from another's)."""
    if device != "cuda" or not torch.cuda.is_available():
        return device
    free = []
    for i in range(torch.cuda.device_count()):
        f, t = torch.cuda.mem_get_info(i)
        free.append((f, i))
        print(f"ZDREAMS GPU {i}: {f / 1e9:.1f} GB free of {t / 1e9:.1f}", flush=True)
    best = max(free)[1]
    print(f"ZDREAMS on GPU {best}", flush=True)
    return f"cuda:{best}"


def _oom(e: BaseException) -> bool:
    m = str(e)
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in m or "NVML" in m


def run_split(net, x: torch.Tensor, device: str, tokens: bool = False, smallest: int = 4):
    """net(x) on the device, halving the batch while the GPU has no room for it."""
    try:
        with torch.inference_mode():
            return net(x.to(device), tokens=tokens)
    except RuntimeError as e:
        if not _oom(e) or len(x) <= smallest:
            raise
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    h = len(x) // 2
    a, b = run_split(net, x[:h], device, tokens, smallest), run_split(net, x[h:], device, tokens, smallest)
    return tuple(torch.cat([u, v]) for u, v in zip(a, b))


# ---- the input -------------------------------------------------------------------------------------------------------
def tokens(mz: np.ndarray, it: np.ndarray, prec: float, n: int = N_PEAKS) -> np.ndarray | None:
    """One spectrum as DreaMS's preprocessing makes it, (n + 1, 2) float32; None when it has fewer than 3 peaks."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    good = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[good], it[good]
    if len(mz) < MIN_PEAKS:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    keep = np.sort(np.argsort(it)[-n:])
    out = np.zeros((n + 1, 2), np.float64)
    out[0] = (prec, PREC_INTENS)
    k = len(keep)
    out[1:k + 1, 0] = mz[keep]
    out[1:k + 1, 1] = it[keep] / it[keep].max()
    return out.astype(np.float32)


def usable(pol: int, prec: float) -> bool:
    return pol > 0 and np.isfinite(prec) and 0 < prec <= MAX_MZ


class Cache:
    """The rows of the cache of casmi26.zero.encdata, as DreaMS's tokens."""

    def __init__(self, cache):
        import pandas as pd
        cache = Path(cache)
        self.off = np.load(cache / "spec_off.npy")
        self.mz = np.load(cache / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(cache / "spec_it.npy", mmap_mode="r")
        r = pd.read_parquet(cache / "rows.parquet", columns=["mol", "pol", "precursor"])
        self.mol = r["mol"].to_numpy(np.int64)
        self.pol = r["pol"].to_numpy(np.int64)
        self.prec = r["precursor"].to_numpy(np.float64)
        self.n = len(r)

    def batch(self, rows) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(rows), N_PEAKS + 1, 2), np.float32)
        ok = np.zeros(len(rows), bool)
        for j, i in enumerate(rows):
            if not usable(self.pol[i], self.prec[i]):
                continue
            a, b = self.off[i], self.off[i + 1]
            t = tokens(self.mz[a:b], self.it[a:b], self.prec[i])
            if t is not None:
                x[j], ok[j] = t, True
        return x, ok


# ---- the check -------------------------------------------------------------------------------------------------------
def check(model, cache, n: int = 3000, device: str = "cpu", seed: int = 0, batch: int = 256) -> dict:
    """The masked-peak head on n usable spectra of the cache: 2 peaks of each (not the precursor token), drawn in
    proportion to their intensity as in DreaMS's training, get the mask value as m/z; the head names their m/z."""
    start = time.time()
    device = pick_device(device)
    net = DreamsNet.load(model, head=True).to(device)
    if not hasattr(net, "ff_out"):
        raise ValueError(f"{model}: no masked-peak head was kept, nothing to check with")
    c = Cache(cache)
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero((c.pol > 0) & (c.prec <= MAX_MZ) & (np.diff(c.off) >= 6))
    rows = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    hit_bin = hit_da = total = 0
    mode_da = 0
    errs = []
    for s in range(0, len(rows), batch):
        x, ok = c.batch(rows[s:s + batch])
        x = x[ok]
        if not len(x):
            continue
        mask = np.zeros(x.shape[:2], bool)
        for j in range(len(x)):
            idx = np.flatnonzero((x[j, 1:, 1] > 0) & (x[j, 1:, 1] < 1)) + 1
            if len(idx) < 3:
                continue
            p = x[j, idx, 1] / x[j, idx, 1].sum()
            mask[j, rng.choice(idx, size=2, replace=False, p=p)] = True
        true = x[mask][:, 0].copy()
        xm = x.copy()
        xm[mask, 0] = net.mask_val
        if "mask_peak" in str(getattr(net, "objective", "")):
            xm[mask, 1] = net.mask_val
        _, _, hid = run_split(net, torch.from_numpy(xm), device, tokens=True)
        with torch.inference_mode():
            logits = net.ff_out(hid[torch.from_numpy(mask).to(device)])
        pred = logits.argmax(-1).float().cpu().numpy() * net.bin
        hit_bin += int((np.abs(pred - true) <= net.bin * 1.01).sum())
        hit_da += int((np.abs(pred - true) <= 1.0).sum())
        errs.append(np.abs(pred - true))
        # the control: the most common m/z of the batch's masked peaks, named for every one of them
        m = np.round(true)
        vals, cnt = np.unique(m, return_counts=True)
        mode_da += int((np.abs(true - vals[cnt.argmax()]) <= 1.0).sum())
        total += len(true)
    e = np.concatenate(errs) if errs else np.zeros(0)
    res = {"peaks": total, "within_bin": hit_bin / max(total, 1), "within_1da": hit_da / max(total, 1),
           "control_1da": mode_da / max(total, 1), "median_error": float(np.median(e)) if len(e) else float("nan")}
    _log(f"ZDREAMS check: {total:,} masked peaks of {len(rows):,} spectra | m/z named within one bin "
         f"({net.bin:g}) {100 * res['within_bin']:.1f}%, within 1 Da {100 * res['within_1da']:.1f}% "
         f"(control, the batch's most common m/z: {100 * res['control_1da']:.1f}%), median error {res['median_error']:.2f}", start)
    return res


# ---- the embeddings --------------------------------------------------------------------------------------------------
def embed(model, cache, out, device: str = "cpu", batch: int = 256, max_gb: float = 1.5, dims: int = 256,
          limit: int | None = None, which: str = "api") -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "emb.json"
    if meta.exists():
        meta.unlink()
    device = pick_device(device)
    net = DreamsNet.load(model).to(device)
    c = Cache(cache)
    n = c.n if limit is None else min(limit, c.n)
    d = net.d_model
    ok_all = np.zeros(n, bool)
    tmp = np.lib.format.open_memmap(out / "emb_full.tmp.npy", mode="w+", dtype=np.float16, shape=(n, d))
    last = time.time()
    for s in range(0, n, batch):
        rows = np.arange(s, min(s + batch, n))
        x, ok = c.batch(rows)
        ok_all[rows] = ok
        if ok.any():
            api, hid = run_split(net, torch.from_numpy(x[ok]), device)
            v = (api if which == "api" else hid).float().cpu().numpy()
            if not np.isfinite(v).all():
                raise ValueError(f"rows {s}..: an embedding is not finite")
            tmp[rows[ok]] = v.astype(np.float16)
        if time.time() - last > 60:
            last = time.time()
            _log(f"{s + len(rows):,} of {n:,} rows", start)
    tmp.flush()
    full_gb = n * d * 2 / 1e9
    proj = None
    if full_gb > max_gb and dims < d:
        e = np.asarray(tmp[np.flatnonzero(ok_all)[:: max(1, int(ok_all.sum()) // 100_000)]], np.float32)
        mean = e.mean(0)
        _, sv, vt = np.linalg.svd(e - mean, full_matrices=False)
        comp = vt[:dims].astype(np.float32)
        kept = float((sv[:dims] ** 2).sum() / (sv ** 2).sum())
        res = np.lib.format.open_memmap(out / "emb.npy", mode="w+", dtype=np.float16, shape=(n, dims))
        for s in range(0, n, 200_000):
            blk = np.asarray(tmp[s:s + 200_000], np.float32)
            r = (blk - mean) @ comp.T
            r[~ok_all[s:s + 200_000]] = 0
            res[s:s + 200_000] = r.astype(np.float16)
        res.flush()
        np.savez(out / "proj.npz", mean=mean, comp=comp, variance_kept=kept)
        (out / "emb_full.tmp.npy").unlink()
        proj = {"dims": dims, "variance_kept": kept}
    else:
        (out / "emb_full.tmp.npy").rename(out / "emb.npy")
    np.save(out / "ok.npy", ok_all)
    info = {"schema": SCHEMA, "model": str(model), "cache": str(cache), "rows": int(n), "ok": int(ok_all.sum()),
            "which": which, "d_model": d, "dims": dims if proj else d, "projection": proj,
            "molecules_ok": int(len(np.unique(c.mol[:n][ok_all]))), "seconds": round(time.time() - start, 1)}
    meta.write_text(json.dumps(info, indent=1))
    _log(f"ZDREAMS embed: {info['ok']:,} of {n:,} rows have an embedding ({info['molecules_ok']:,} molecules), "
         f"{info['dims']} dims{' (projected, ' + format(100 * proj['variance_kept'], '.1f') + '% of the variance)' if proj else ''}, "
         f"{(out / 'emb.npy').stat().st_size / 1e9:.2f} GB in {out}", start)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="casmi26.zero.dreams", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("convert")
    a.add_argument("--ckpt", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("check")
    b.add_argument("--model", required=True)
    b.add_argument("--cache", required=True)
    b.add_argument("--n", type=int, default=3000)
    b.add_argument("--device", default="cpu")
    c = sub.add_parser("embed")
    c.add_argument("--model", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--device", default="cpu")
    c.add_argument("--batch", type=int, default=256)
    c.add_argument("--max-gb", type=float, default=1.5)
    c.add_argument("--dims", type=int, default=256)
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--which", choices=["api", "hidden"], default="api")
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        convert(a.ckpt, a.out)
    elif a.cmd == "check":
        check(a.model, a.cache, a.n, a.device)
    else:
        embed(a.model, a.cache, a.out, a.device, a.batch, a.max_gb, a.dims, a.limit, a.which)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
