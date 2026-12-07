"""casmi26.zero.dreams: the checkpoint is read without running it, and the forward written for speed (the graphormer
term factored, no (B, N, N, d) tensor) gives what the plain form of DreaMS's equations gives."""

import argparse
import collections
import math
import pathlib

import numpy as np
import pytest
import torch
from torch import nn

from casmi26.zero import dreams as zd


class DataFormatA:              # a class of the test: the reader must make it inert, keeping its name
    max_mz = 1000.0


class Holder:
    def __init__(self):
        self.n = 7


class Root:                     # a pickle that would call a function of the standard library when read
    def __reduce__(self):
        return (math.sqrt, (4.0,))


def _ff(dims, act_last, bias):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=bias))
        if i < len(dims) - 2:
            layers += [nn.Dropout(0.0), nn.ReLU()]
        elif act_last:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _state(d_four=40, d_peak=24, layers=3, heads=4, n_freq=30, graph=True, param=True, pre_norm=False, scnorm=False, bias=True):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05
    d = d_four + d_peak
    sd = collections.OrderedDict()
    b = torch.rand(1, n_freq, generator=g) * 3
    sd["fourier_enc.b"] = b
    sd["fourier_enc.Fourier frequencies"] = b
    for name, dims in (("ff_fourier", [2 * n_freq, 48, 48, d_four]), ("ff_peak", [2, d_peak, d_peak])):
        for j, m in enumerate(_ff(dims, True, bias)):
            if isinstance(m, nn.Linear):
                sd[f"{name}.ff.{j}.weight"] = r(m.out_features, m.in_features)
                if bias:
                    sd[f"{name}.ff.{j}.bias"] = r(m.out_features)
    for i in range(layers):
        p = f"transformer_encoder.atts.{i}."
        sd[p + "weights"] = r(4 * d, d) * 4
        if bias:
            sd[p + "biases"] = r(4 * d)
        if graph and param:
            sd[p + "lin_graphormer.weight"] = r(heads, d_four)
        for nm, (o, n) in (("in_proj", (4 * d, d)), ("out_proj", (d, 4 * d))):
            sd[f"transformer_encoder.ffs.{i}.{nm}.weight"] = r(o, n) * 4
            if bias:
                sd[f"transformer_encoder.ffs.{i}.{nm}.bias"] = r(o)
    for j in range(2 * layers + (1 if pre_norm else 0)):
        if scnorm:
            sd[f"transformer_encoder.scales.{j}.scale"] = torch.tensor(d ** 0.5)
        else:
            sd[f"transformer_encoder.scales.{j}.weight"] = 1 + r(d)
            sd[f"transformer_encoder.scales.{j}.bias"] = r(d)
    sd["ff_out.ff.0.weight"] = r(d, d)
    sd["ff_out.ff.0.bias"] = r(d)
    sd["ff_out.ff.3.weight"] = r(20000, d)
    sd["ff_out.ff.3.bias"] = r(20000)
    args = argparse.Namespace(n_heads=heads, graphormer_mz_diffs=graph, graphormer_parametrized=param, pre_norm=pre_norm,
                              scnorm=scnorm, attn_mech="dot-product", charge_feature=False, vanilla_transformer=False,
                              d_fourier=d_four, d_peak=d_peak, d_mz_token=None, hot_mz_bin_size=0.05, mask_val=-1.0,
                              train_objective="mask_mz_hot", dformat=DataFormatA(), gains_dir=pathlib.PurePosixPath("/x"))
    return sd, args


def _plain(sd, a, spec):
    """DreaMS's equations as written, with the whole pairwise tensor: the reference."""
    def seq(prefix, x, act_last):
        idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith("weight")})
        for j, i in enumerate(idx):
            x = torch.nn.functional.linear(x, sd[f"{prefix}{i}.weight"], sd.get(f"{prefix}{i}.bias"))
            if j < len(idx) - 1 or act_last:
                x = torch.relu(x)
        return x

    def norm(j, x):
        if f"transformer_encoder.scales.{j}.scale" in sd:
            return x * sd[f"transformer_encoder.scales.{j}.scale"] / torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-5)
        return torch.nn.functional.layer_norm(x, x.shape[-1:], sd[f"transformer_encoder.scales.{j}.weight"],
                                              sd[f"transformer_encoder.scales.{j}.bias"])

    pad = spec[:, :, 0] == 0
    peak = seq("ff_peak.ff.", spec / torch.tensor([1000.0, 1.0]), True)
    f = 2 * torch.pi * spec[..., [0]] @ sd["fourier_enc.b"]
    four = seq("ff_fourier.ff.", torch.cat([torch.cos(f), torch.sin(f)], -1), True)
    x = torch.cat([peak, four], -1)
    dist = four.unsqueeze(2) - four.unsqueeze(1) if a.graphormer_mz_diffs else None
    B, N, d = x.shape
    h = a.n_heads
    L = len({k.split(".")[2] for k in sd if k.startswith("transformer_encoder.atts.")})
    api = None
    for i in range(L):
        W, bb = sd[f"transformer_encoder.atts.{i}.weights"], sd.get(f"transformer_encoder.atts.{i}.biases")
        lin = lambda t, s, e: torch.nn.functional.linear(t, W[s:e], None if bb is None else bb[s:e])
        r = x
        y = norm(2 * i, x) if a.pre_norm else x
        q, k, v = (lin(y, j * d, (j + 1) * d).reshape(B, N, h, d // h).transpose(1, 2) for j in range(3))
        w = torch.einsum("bhnd,bhdm->bhnm", q, k.transpose(-2, -1)) * (d // h) ** -0.5
        if dist is not None:
            g = sd.get(f"transformer_encoder.atts.{i}.lin_graphormer.weight")
            w = w + (torch.nn.functional.linear(dist, g).permute(0, 3, 1, 2) if g is not None else dist.sum(-1).unsqueeze(1))
        w = w.masked_fill(pad.unsqueeze(1).unsqueeze(-1), -1e9)
        o = (torch.softmax(w, -1) @ v).transpose(1, 2).reshape(B, N, d)
        x = r + lin(o, 3 * d, 4 * d)
        x = x if a.pre_norm else norm(2 * i, x)
        r = x
        y = norm(2 * i + 1, x) if a.pre_norm else x
        p = f"transformer_encoder.ffs.{i}."
        y = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(y, sd[p + "in_proj.weight"], sd.get(p + "in_proj.bias"))),
                                       sd[p + "out_proj.weight"], sd.get(p + "out_proj.bias"))
        api = y[:, 0]
        x = r + y
        x = x if a.pre_norm else norm(2 * i + 1, x)
    if a.pre_norm:
        x = norm(2 * L, x)
    return api, x


def _spectra(n=12, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(3, 90))
        mz = np.sort(rng.uniform(50, 900, k))
        out.append(zd.tokens(mz, rng.uniform(1, 100, k), float(mz.max() + 20)))
    return torch.from_numpy(np.stack(out))


@pytest.mark.parametrize("cfg", [dict(), dict(pre_norm=True, scnorm=True, bias=False), dict(param=False, scnorm=True),
                                 dict(graph=False, param=False, pre_norm=True)])
def test_forward_matches_the_plain_equations(tmp_path, cfg):
    sd, a = _state(**cfg)
    ck = {"state_dict": sd, "hyper_parameters": {"args": a, "spec_preproc": Holder()}, "callbacks": {"x": Root()},
          "optimizer_states": [{"state": {0: {"exp_avg": torch.zeros(3)}}}], "epoch": 3}
    torch.save(ck, tmp_path / "ssl.ckpt")
    info = zd.convert(tmp_path / "ssl.ckpt", tmp_path)
    assert "math.sqrt" in info["inert"] and any(s.endswith("Holder") for s in info["inert"])
    _, args, _ = zd.read_checkpoint(tmp_path / "ssl.ckpt")
    assert args["dformat"].endswith("DataFormatA>") and args["n_heads"] == a.n_heads
    net = zd.DreamsNet.load(tmp_path / "dreams_ssl.pt", head=True)
    x = _spectra()
    with torch.no_grad():
        api, hid, tok = net(x, tokens=True)
        ra, rx = _plain(sd, a, x)
    assert torch.allclose(api, ra, atol=1e-4, rtol=1e-4)
    assert torch.allclose(hid, rx[:, 0], atol=1e-4, rtol=1e-4)
    assert torch.allclose(tok, rx, atol=1e-4, rtol=1e-4)
    assert net.ff_out(tok).shape[-1] == 20000


def test_tokens_as_dreams_preprocessing():
    mz = np.array([300.0, 100.0, 200.0, 150.0, 120.0])
    it = np.array([5.0, 50.0, 10.0, 0.0, 20.0])
    t = zd.tokens(mz, it, 310.0, n=3)
    assert t.shape == (4, 2)
    assert t[0].tolist() == pytest.approx([310.0, 1.1])
    assert t[1:, 0].tolist() == [100.0, 120.0, 200.0]          # the 3 strongest, in m/z order
    assert t[1:, 1].tolist() == pytest.approx([1.0, 0.4, 0.2])
    t = zd.tokens(mz[:4], it[:4], 310.0, n=6)
    assert (t[5:] == 0).all() and t.shape == (7, 2)            # padded with zeros
    assert zd.tokens(mz[:2], it[:2], 310.0) is None
    assert zd.usable(1, 999.0) and not zd.usable(-1, 300.0) and not zd.usable(1, 1000.5)


def test_rejects_other_architectures(tmp_path):
    sd, a = _state()
    a.attn_mech = "additive_v"
    torch.save({"state_dict": sd, "hyper_parameters": {"args": a}}, tmp_path / "x.ckpt")
    with pytest.raises(ValueError):
        zd.convert(tmp_path / "x.ckpt", tmp_path)


def test_a_batch_the_gpu_has_no_room_for_is_halved():
    calls = []

    def net(x, tokens=False):
        calls.append(len(x))
        if len(x) > 8:
            raise RuntimeError("NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED")
        return x.sum(-1), x[:, 0]

    x = torch.arange(40 * 3, dtype=torch.float32).reshape(40, 3)
    a, b = zd.run_split(net, x, "cpu")
    assert torch.equal(a, x.sum(-1)) and torch.equal(b, x[:, 0])
    assert max(c for c in calls if c <= 8) <= 8 and calls[0] == 40
    with pytest.raises(RuntimeError):
        zd.run_split(lambda x, tokens=False: (_ for _ in ()).throw(RuntimeError("other")), x, "cpu")
    assert zd.pick_device("cpu") == "cpu"
