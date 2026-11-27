"""Spectrum -> fingerprint model: predict a molecule's fingerprint bits from its MS/MS spectra, then
score each candidate by how well its bits agree with the prediction.

For per-bit logits z and a candidate with bits f, the Bayes log-likelihood of the candidate is

    sum_i f_i log sigma(z_i) + (1 - f_i) log sigma(-z_i)  =  f . z  +  (the same for every candidate)

because log sigma(z) - log sigma(-z) = z. So ranking by the model is a dot product with the logits.

The architecture and training recipe follow the public "Analog Propagation" notebook (Apache-2.0),
which measured this channel at 0.47 class-2 MRR alone and a clear gain on top of analog propagation:
a transformer over the peaks, each peak embedded from its m/z, its neutral loss and its intensity,
plus one token for the precursor, adduct, instrument and polarity. The target is the fingerprint the
analog channel already uses (analog.fingerprint: ECFP4 + ECFP6 + RDKit path + MACCS, 6311 bits), so
candidate bits are computed once for both channels.

Version 2 options (config keys, off for older models):
  * "ce": collision energy as input (mean eV of the spectrum, whether it is known, and the
    centre-of-mass energy E * 28 / (28 + m/z) that actually fragments the ion; playbook section 5);
  * "dm_bins": pairwise mass differences between peaks as an attention bias, a learned value per
    head for every 0.01 Da bin of |m/z_i - m/z_j| up to 500 Da, so attention can find neutral
    losses (H2O, CO, hexose...) without a hand-made list (playbook section 11).

Training needs torch and a GPU (fptrain.py, run as a Kaggle notebook). Inference here is plain
numpy, so the submission kernel and local validation need neither torch nor a GPU. A molecule is
fed two ways and the logits averaged: each spectrum on its own, and the spectra of each polarity
merged into one peak list (the model is trained on both kinds of input).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi26.spectra import Spectra, _offsets

MAX_PEAKS = 128
MERGE_TOL = 0.005  # peaks of merged spectra closer than this are one peak (the stronger kept)
INSTRUMENTS = ("timstof", "orbitrap", "qtof", "other")
FREQ_RANGE = (-2.0, 3.2)  # m/z embedding wavelengths from 10^-2 to 10^3.2 Da
DM_RES = 0.01  # mass-difference bias: bin width (Da)
N2_MASS = 28.0  # collision gas


def ce_features(ce, precursor) -> np.ndarray:
    """(B, 3) collision-energy inputs: eV / 100 (0 if unknown), known flag, E_cm / 10."""
    ce = np.abs(np.asarray(ce, np.float32))
    known = np.isfinite(ce) & (ce > 0)
    ev = np.where(known, np.clip(ce, 0.0, 200.0), 0.0).astype(np.float32)
    prec = np.asarray(precursor, np.float32)
    ecm = ev * N2_MASS / (N2_MASS + np.maximum(prec, 1.0))
    return np.stack([ev / 100.0, known.astype(np.float32), ecm / 10.0], -1).astype(np.float32)


def dm_index(mz: np.ndarray, bins: int) -> np.ndarray:
    """(B, N, N) bin of |m/z_i - m/z_j| (float32 arithmetic, as on the GPU)."""
    mz = mz.astype(np.float32)
    d = np.abs(mz[:, :, None] - mz[:, None, :])
    return np.minimum(np.rint(d / np.float32(DM_RES)), bins - 1).astype(np.int64)


def instrument_index(name) -> int:
    t = str(name).lower() if name is not None else ""
    if "timstof" in t:
        return 0
    if any(k in t for k in ("orbitrap", "ftms", "qft", "exactive", "itft", "hybrid ft")):
        return 1
    if "tof" in t:
        return 2
    return 3


def prep(spectra: Spectra, precursor, max_peaks: int = MAX_PEAKS, floor: float = 1e-3) -> Spectra:
    """Model input: peaks up to precursor + 1.5 Da and above `floor` x the base peak, the strongest
    `max_peaks`, sorted by m/z, intensities as sqrt(intensity / base peak)."""
    precursor = np.asarray(precursor, np.float64)
    lens = spectra.lengths()
    owner = np.repeat(np.arange(len(lens)), lens)
    mz = spectra.mz.astype(np.float64)
    it = spectra.intensity.astype(np.float64)
    keep = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    if len(precursor):
        limit = np.where(np.isfinite(precursor), precursor + 1.5, np.inf)
        keep &= mz <= limit[owner]
    base = np.zeros(len(lens))
    np.maximum.at(base, owner[keep], it[keep])
    keep &= it >= floor * base[owner]
    mz, it, owner = mz[keep], it[keep], owner[keep]
    order = np.lexsort((-it, owner))  # strongest first within each spectrum
    counts = np.bincount(owner, minlength=len(lens))
    starts = _offsets(counts)[:-1]
    rank = np.arange(len(order)) - np.repeat(starts, counts)
    top = order[rank < max_peaks]
    top = top[np.lexsort((mz[top], owner[top]))]
    owner = owner[top]
    rel = np.sqrt(it[top] / base[owner])
    counts = np.bincount(owner, minlength=len(lens))
    return Spectra(_offsets(counts), mz[top].astype(np.float32), rel.astype(np.float32))


def merge(mz_list, it_list, max_peaks: int = MAX_PEAKS, tol: float = MERGE_TOL):
    """Several prepped spectra as one peak list: near-duplicate m/z collapse to the stronger peak."""
    mz = np.concatenate([np.asarray(m, np.float64) for m in mz_list])
    it = np.concatenate([np.asarray(v, np.float64) for v in it_list])
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    group = np.concatenate([[0], np.cumsum(np.diff(mz) >= tol)])
    best = np.lexsort((-it, group))
    first = np.concatenate([[True], group[best][1:] != group[best][:-1]])
    pick = best[first]
    if len(pick) > max_peaks:
        pick = pick[np.argsort(-it[pick], kind="stable")[:max_peaks]]
    pick = np.sort(pick)
    return mz[pick].astype(np.float32), it[pick].astype(np.float32)


# ---- numpy forward pass (mirrors fptrain.FPNet exactly) -----------------------------------------
def sin_frequencies(d: int) -> np.ndarray:
    lo, hi = FREQ_RANGE
    wavelengths = 10.0 ** ((hi - lo) * np.linspace(0.0, 1.0, d // 2) + lo)
    return (2 * np.pi / wavelengths).astype(np.float32)


def _sin_embed(x: np.ndarray, freq: np.ndarray) -> np.ndarray:
    a = x.astype(np.float32)[..., None] * freq  # float32 phases, as on the GPU
    return np.concatenate([np.sin(a), np.cos(a)], axis=-1)


def _linear(x, w, b):
    return x @ w.T + b


def _layer_norm(x, g, b, eps: float = 1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    """tanh-approximated GELU, in place on a temporary (x**3 via a float power is very slow)."""
    y = x * x
    y *= 0.044715
    y += 1.0
    y *= x
    y *= 0.7978845608028654
    np.tanh(y, out=y)
    y += 1.0
    y *= x
    y *= 0.5
    return y


class FingerprintModel:
    """Trained weights (from fptrain) and a numpy forward pass."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.config = config
        self.d = int(config["d"])
        self.layers = int(config["layers"])
        self.heads = int(config["heads"])
        self.nbits = int(config["nbits"])
        self.adducts = {a: i for i, a in enumerate(config["adducts"])}
        self.freq = sin_frequencies(self.d)
        # Share of merged multi-spectrum inputs in training: a model is fed the kind of input it
        # was trained on (0: single spectra only; 1: merged only; in between: both, averaged).
        self.merge_p = float(config.get("merge_p", 0.5))
        self.use_ce = bool(config.get("ce", False))
        self.dm_bins = int(config.get("dm_bins", 0))

    @classmethod
    def load(cls, path: str | Path) -> FingerprintModel:
        with np.load(Path(path).expanduser(), allow_pickle=False) as z:
            config = json.loads(str(z["__config__"]))
            weights = {k: z[k] for k in z.files if k != "__config__"}
        return cls(weights, config)

    def save(self, path: str | Path) -> None:
        save_weights(path, self.w, self.config)

    def adduct_index(self, adduct) -> int:
        return self.adducts.get(str(adduct), len(self.adducts) - 1)  # last entry: "<other>"

    def forward(self, mz, it, pad, precursor, adduct, instrument, polarity, ce=None) -> np.ndarray:
        """Logits (B, nbits) for a padded batch: mz/it/pad (B, N), the rest (B,)."""
        w, d, h = self.w, self.d, self.heads
        precursor = np.asarray(precursor, np.float32)
        nl = np.maximum(precursor[:, None] - mz, 0.0)
        peaks = np.concatenate(
            [_sin_embed(mz, self.freq), _sin_embed(nl, self.freq), it[..., None]], -1
        )
        p = _linear(peaks, w["peak.weight"], w["peak.bias"])
        g_in = np.concatenate(
            [
                _sin_embed(precursor, self.freq),
                np.asarray(polarity, np.float32)[:, None],
                (np.log1p(precursor) / 10.0)[:, None],
            ]
            + ([ce_features(np.full(len(precursor), np.nan) if ce is None else ce, precursor)]
               if self.use_ce else []),
            -1,
        )  # fmt: skip
        g = _linear(g_in, w["glob.weight"], w["glob.bias"])
        g = (
            g
            + w["adduct.weight"][np.asarray(adduct)]
            + w["instrument.weight"][np.asarray(instrument)]
        )
        x = np.concatenate([g[:, None, :], p], 1)
        full_pad = np.concatenate([np.zeros((len(pad), 1), bool), pad], 1)
        mask = np.where(full_pad, -np.inf, 0.0).astype(np.float32)[:, None, None, :]
        B, N, _ = x.shape
        if self.dm_bins:
            bias = np.zeros((B, h, N, N), np.float32)
            bias[:, :, 1:, 1:] = w["dm.weight"][dm_index(mz, self.dm_bins)].transpose(0, 3, 1, 2)
            mask = mask + bias
        for i in range(self.layers):
            pre = f"blocks.{i}."
            y = _layer_norm(x, w[pre + "n1.weight"], w[pre + "n1.bias"])
            qkv = _linear(y, w[pre + "qkv.weight"], w[pre + "qkv.bias"])
            q, k, v = qkv.reshape(B, N, 3, h, d // h).transpose(2, 0, 3, 1, 4)
            s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // h) + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            a = (s / s.sum(-1, keepdims=True)) @ v
            x = x + _linear(
                a.transpose(0, 2, 1, 3).reshape(B, N, d), w[pre + "o.weight"], w[pre + "o.bias"]
            )
            y = _layer_norm(x, w[pre + "n2.weight"], w[pre + "n2.bias"])
            y = _gelu(_linear(y, w[pre + "ff1.weight"], w[pre + "ff1.bias"]))
            x = x + _linear(y, w[pre + "ff2.weight"], w[pre + "ff2.bias"])
        x = _layer_norm(x, w["norm.weight"], w["norm.bias"])
        keep = (~pad).astype(np.float32)[..., None]
        mean = (x[:, 1:] * keep).sum(1) / np.maximum(keep.sum(1), 1.0)
        hidden = _gelu(
            _linear(np.concatenate([x[:, 0], mean], -1), w["head1.weight"], w["head1.bias"])
        )
        return _linear(hidden, w["head2.weight"], w["head2.bias"])

    def logits(self, views: list[tuple], batch: int = 64) -> np.ndarray:
        """Logits (len(views), nbits) for views (mz, it, precursor, adduct_idx, instrument_idx,
        polarity[, collision energy]) of prepped peaks."""
        out = np.zeros((len(views), self.nbits), np.float32)
        order = np.argsort([len(v[0]) for v in views], kind="stable")  # batch similar lengths
        for start in range(0, len(views), batch):
            rows = order[start : start + batch]
            chunk = [views[i] for i in rows]
            n = max(max(len(v[0]) for v in chunk), 1)
            mz = np.zeros((len(chunk), n), np.float32)
            it = np.zeros((len(chunk), n), np.float32)
            pad = np.ones((len(chunk), n), bool)
            for r, v in enumerate(chunk):
                mz[r, : len(v[0])], it[r, : len(v[1])], pad[r, : len(v[0])] = v[0], v[1], False
            ce = np.array([v[6] if len(v) > 6 else np.nan for v in chunk], np.float32)
            out[rows] = self.forward(
                mz, it, pad, *(np.array([v[j] for v in chunk]) for j in range(2, 6)), ce
            )
        return out

    def molecule_views(
        self, raw: Spectra, precursor, adducts, polarity, instrument, ce=None
    ) -> tuple:
        """(single-spectrum views, merged views) of one molecule, as `logits` inputs."""
        spectra = prep(raw, precursor)
        ce = np.full(len(spectra), np.nan) if ce is None else np.asarray(ce, np.float64)
        inst = instrument_index(instrument)
        singles = []
        for j in range(len(spectra)):
            mz, it = spectra.peaks(j)
            if len(mz):
                singles.append(
                    (
                        mz,
                        it,
                        float(precursor[j]),
                        self.adduct_index(adducts[j]),
                        inst,
                        float(polarity[j]),
                        float(ce[j]),
                    )
                )
        merged = []
        pol = np.asarray(polarity)
        for sign in np.unique(pol):
            group = [j for j in np.flatnonzero(pol == sign) if spectra.lengths()[j] > 0]
            if len(group) < 2:
                continue
            ads = [str(adducts[j]) for j in group]
            first = group[ads.index(max(set(ads), key=ads.count))]  # a spectrum of the main adduct
            mz, it = merge(*zip(*(spectra.peaks(j) for j in group)))
            energies = ce[group]
            energies = energies[np.isfinite(energies)]
            merged.append(
                (
                    mz,
                    it,
                    float(precursor[first]),
                    self.adduct_index(adducts[first]),
                    inst,
                    float(sign),
                    float(energies.mean()) if len(energies) else np.nan,
                )
            )
        return singles, merged

    def combine(self, single: np.ndarray, merged: np.ndarray) -> np.ndarray | None:
        """Molecule logits: mean of the single views, averaged with the mean of the merged views
        (a single-spectrum model uses only the former, a merged-only model the latter if any)."""
        if self.merge_p <= 0.0:
            merged = merged[:0]
        elif self.merge_p >= 0.99 and len(merged):
            single = single[:0]
        parts = [x.mean(0) for x in (single, merged) if len(x)]
        return np.mean(parts, axis=0).astype(np.float32) if parts else None

    def predict_queries(self, queries, instrument: str | None = "timsTOF", log=None) -> dict:
        """Molecule logits for many queries (library.Query), batched across molecules."""
        views, owners = [], []
        for i, q in enumerate(queries):
            raw = q.raw if q.raw is not None else q.spectra
            singles, merged = self.molecule_views(
                raw, q.precursor, q.adduct, q.polarity, instrument, getattr(q, "ce", None)
            )
            if self.merge_p <= 0.0:
                merged = []  # never used by a single-spectrum model: skip the forward pass
            views += singles + merged
            owners += [(i, 0)] * len(singles) + [(i, 1)] * len(merged)
        z = self.logits(views) if views else np.zeros((0, self.nbits), np.float32)
        out = {}
        owners = np.array(owners, dtype=np.int64).reshape(-1, 2)
        for i, q in enumerate(queries):
            mine = owners[:, 0] == i
            res = self.combine(z[mine & (owners[:, 1] == 0)], z[mine & (owners[:, 1] == 1)])
            if res is not None:
                out[q.molecule_id] = res
        if log:
            log(
                f"fingerprint model: {len(views):,} views, {len(out):,} of {len(queries):,} molecules"
            )
        return out


class FingerprintEnsemble:
    """Several models read the same spectra; molecule logits are averaged over the models.

    The public notebook's largest isolated leaderboard gain (+0.019) came from pairing a model
    trained on merged spectra with one trained on single spectra; two models of the same kind
    did not help."""

    def __init__(self, models: list[FingerprintModel]):
        self.models = models
        self.nbits = min(m.nbits for m in models)
        self.config = {
            "models": [m.config for m in models],
            "step": [m.config.get("step") for m in models],
        }

    def predict_queries(self, queries, instrument: str | None = "timsTOF", log=None) -> dict:
        return {k: z.mean(0) for k, z in self.predict_stacked(queries, instrument, log).items()}

    def predict_stacked(self, queries, instrument: str | None = "timsTOF", log=None) -> dict:
        """Per molecule: logits of every model, (n_models, nbits); NaN rows for a model that
        could not read the molecule."""
        per_model = [m.predict_queries(queries, instrument, log) for m in self.models]
        out = {}
        for q in queries:
            if not any(q.molecule_id in p for p in per_model):
                continue
            z = np.full((len(per_model), self.nbits), np.nan, np.float32)
            for i, p in enumerate(per_model):
                if q.molecule_id in p:
                    z[i] = p[q.molecule_id][: self.nbits]
            out[q.molecule_id] = z
        return out


def predict_stacked(model, queries, instrument="timsTOF", log=None) -> dict:
    """(n_models, nbits) logits per molecule, for one model or an ensemble."""
    if isinstance(model, FingerprintEnsemble):
        return model.predict_stacked(queries, instrument, log)
    return {k: z[None] for k, z in model.predict_queries(queries, instrument, log).items()}


def ranker_order(paths) -> list[Path]:
    """Encoder files in the order the class-2 ranker reads them. Its per-model features fp_m0 and
    fp_m1 were learned on a merged-spectra encoder (fp_model.npz) and the single-spectrum one
    (fp_model_single.npz); every other encoder (e.g. the fold encoders) goes after those two, so
    it joins the averaged prediction without changing what fp_m0 and fp_m1 mean."""
    paths = sorted((Path(p) for p in paths), key=lambda p: (p.name != "fp_model.npz", str(p)))
    single = [p for p in paths if "single" in p.stem]
    merged = [p for p in paths if "single" not in p.stem]
    return merged[:1] + single[:1] + merged[1:] + single[1:]


def load_models(paths) -> FingerprintModel | FingerprintEnsemble | None:
    """One model, or an ensemble when several files are given."""
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths or [])]
    models = [FingerprintModel.load(p) for p in paths]
    if not models:
        return None
    return models[0] if len(models) == 1 else FingerprintEnsemble(models)


def describe(model) -> str:
    models = model.models if isinstance(model, FingerprintEnsemble) else [model]

    def extras(m) -> str:
        flags = [f for f, on in (("ce", m.use_ce), ("dm", m.dm_bins)) if on]
        return f", {'+'.join(flags)}" if flags else ""

    def held(m) -> str:
        c = m.config
        if c.get("fold") is not None:
            return f"fold {c['fold']}/{c.get('folds')} of the evaluation pool"
        return str(c.get("holdout_lib"))

    return "; ".join(
        f"step {m.config.get('step')}, merge_p {m.merge_p:g}, held out {held(m)}" + extras(m)
        for m in models
    )


def save_weights(path: str | Path, weights: dict, config: dict) -> None:
    arrays = {k: np.asarray(v, np.float16) for k, v in weights.items()}
    np.savez(Path(path), __config__=np.array(json.dumps(config)), **arrays)


def random_model(
    nbits: int = 64,
    d: int = 32,
    layers: int = 2,
    heads: int = 4,
    hidden: int = 64,
    adducts=("[M+H]+", "[M-H]-", "<other>"),
    seed: int = 0,
    ce: bool = False,
    dm_bins: int = 0,
) -> FingerprintModel:
    """Untrained weights of the right shapes (tests and dry runs)."""
    rng = np.random.default_rng(seed)
    shapes = weight_shapes(
        nbits, d, layers, hidden, len(adducts), len(INSTRUMENTS), heads, ce, dm_bins
    )
    weights = {
        k: (rng.normal(0, 0.5 / np.sqrt(s[-1]), s) if len(s) > 1 else rng.normal(0, 0.05, s))
        for k, s in shapes.items()
    }
    for k, value in weights.items():
        if k.endswith(("n1.weight", "n2.weight", "norm.weight")):
            weights[k] = np.ones_like(value)
    config = {
        "nbits": nbits,
        "d": d,
        "layers": layers,
        "heads": heads,
        "hidden": hidden,
        "adducts": list(adducts),
        "ce": ce,
        "dm_bins": dm_bins,
    }
    return FingerprintModel(weights, config)


def weight_shapes(
    nbits, d, layers, hidden, n_adducts, n_instruments, heads=4, ce=False, dm_bins=0
) -> dict[str, tuple]:
    shapes = {
        "peak.weight": (d, 2 * d + 1), "peak.bias": (d,),
        "glob.weight": (d, d + 2 + (3 if ce else 0)), "glob.bias": (d,),
        "adduct.weight": (n_adducts, d), "instrument.weight": (n_instruments, d),
        "norm.weight": (d,), "norm.bias": (d,),
        "head1.weight": (hidden, 2 * d), "head1.bias": (hidden,),
        "head2.weight": (nbits, hidden), "head2.bias": (nbits,),
    }  # fmt: skip
    for i in range(layers):
        pre = f"blocks.{i}."
        shapes |= {
            pre + "n1.weight": (d,), pre + "n1.bias": (d,),
            pre + "qkv.weight": (3 * d, d), pre + "qkv.bias": (3 * d,),
            pre + "o.weight": (d, d), pre + "o.bias": (d,),
            pre + "n2.weight": (d,), pre + "n2.bias": (d,),
            pre + "ff1.weight": (4 * d, d), pre + "ff1.bias": (4 * d,),
            pre + "ff2.weight": (d, 4 * d), pre + "ff2.bias": (d,),
        }  # fmt: skip
    if dm_bins:
        shapes["dm.weight"] = (dm_bins, heads)
    return shapes


def candidate_scores(bits: np.ndarray, ok: np.ndarray, z: np.ndarray) -> np.ndarray:
    """f . z per candidate (bits: unpacked fingerprints, possibly padded past nbits)."""
    n = min(bits.shape[1], len(z))
    raw = bits[:, :n] @ z[:n]
    if (~ok).any():
        raw[~ok] = raw[ok].min() if ok.any() else 0.0
    return raw
