"""FR 3-25: the public notebooks' learned fragment-graph re-ranker, on our finished lists (casmi26.zero.after, step fr325).

The public notebook of 0.531 orders the places 3 to 25 of every list again with FRNet, a network that scores how well a
candidate's fragment graph explains the query's peaks; places 1 and 2 never move. Its files are a public Kaggle dataset
(casmi26-fr3to25-clean: fragfeat.py, model.py, fr_model.pt), pinned here by their SHA-256 as the notebook pins them.
The dataset carries its training too: the script (fr_train_clean_v1.py, its SHA-256 in train_provenance.json), the
settings, the seed, the log and the list of its inputs with their hashes. The spectra are the competition's training
file alone, the wrong candidates come from free structure databases; three of the listed inputs come without the code
that made them, so the training can be read but not repeated bit for bit. Nothing here trains: the weights are theirs.
The rule is theirs too:

    a list's candidates 3..n are ordered by  -place + W x z,   z = the candidate's score standardised inside its list

(W = 3), only when the query's merged spectrum has MIN_PEAKS peaks or more, and within BUDGET_S seconds for the whole
file (a list past the budget keeps its order). The spectra are the query file's own, unprocessed, as the notebook reads
them (ms2_mzs, ms2_normalized_intensities, adduct, ionization_mode, precursor_mz).

Their fragfeat.py and model.py are imported from a temporary copy after their hashes are checked; fragfeat needs numba.
The model was trained on the competition's whole training file, the bench's panel with it: the bench cannot measure
it honestly and the board is its measure.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SLUG = "casmi26-fr3to25-clean"
PINS = {
    "fragfeat.py": "7b54023d89617fafebbd052e500dba30a7825d8e6893e8bf6567fe11ab7f8ecf",
    "model.py": "b6276a285903181455df40bfe1215788f31f3ed6466066152efa68d2f21f596d",
}
MODELS = (("fr_model.pt", "4888123625bfff8b56ee631b4048a402c5620ab5e7d403132de39814687443df"),)
W = 3.0             # the weight of the within-list z-score against the place
KEEP = 2            # places 1 and 2 never move
MIN_PEAKS = 3       # merged peaks the query needs before its list is ordered again
BUDGET_S = 2400.0   # seconds for the whole file


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find(root) -> Path | None:
    """The folder under root that holds the pinned files (None: none)."""
    for p in sorted(Path(root).rglob(MODELS[0][0])):
        d = p.parent
        if "sample_submission" in d.parts:
            continue
        if all((d / n).is_file() and sha(d / n) == s for n, s in list(PINS.items()) + list(MODELS)):
            return d
    return None


def load(asset_dir, device: str = "cpu"):
    """(fragfeat, the networks): their code imported from a checked copy, their weights checked and loaded."""
    import torch

    asset_dir = Path(asset_dir)
    code = Path(tempfile.mkdtemp(prefix="fr325_code_"))
    mods = {}
    for n, s in PINS.items():
        shutil.copyfile(asset_dir / n, code / n)
        if sha(code / n) != s:
            raise ValueError(f"fr325: {n} is not the pinned file")
        name = "fr325_" + n[:-3]
        spec = importlib.util.spec_from_file_location(name, code / n)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        mods[n[:-3]] = m
    ff, md = mods["fragfeat"], mods["model"]
    if not getattr(ff, "HAVE_NUMBA", False):
        raise RuntimeError("fr325: numba is not there (fragfeat's pure-Python enumeration is too slow)")
    nets = []
    for n, s in MODELS:
        if sha(asset_dir / n) != s:
            raise ValueError(f"fr325: {n} is not the pinned file")
        ck = torch.load(asset_dir / n, map_location="cpu", weights_only=True)
        a = ck.get("args", {})
        net = md.FRNet(d=int(a.get("d", 128)), layers=int(a.get("layers", 5)), no_frag=bool(a.get("no_frag", False)))
        net.load_state_dict(ck["state"])
        net.to(device).eval()
        nets.append(net)
    if not ff.warmup():
        raise RuntimeError("fr325: fragfeat's warm-up failed")
    return ff, nets


def raw_spectra(test) -> dict:
    """molecule_id -> the file's spectra of it, unprocessed, as fragfeat.merge_spectra takes them."""
    import pyarrow.parquet as pq

    names = pq.ParquetFile(test).schema_arrow.names
    cols = [c for c in ("molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "precursor_mz") if c in names]
    t = pq.read_table(test, columns=cols).to_pandas()
    out: dict = {}
    for r in t.itertuples(index=False):
        add = str(getattr(r, "adduct", "") or "")
        ion = str(getattr(r, "ionization_mode", "") or "").lower()
        mode = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if add.endswith("+") else -1))
        out.setdefault(str(r.molecule_id), []).append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                                         adduct=add, mode=mode, prec=float(r.precursor_mz)))
    return out


def batch(feats, device: str = "cpu") -> dict:
    """The candidates' fragment graphs as one batch for FRNet (the notebook's packing)."""
    import torch

    fs = [f for f in feats if f is not None]
    nn_ = np.array([f["node_cat"].shape[0] for f in fs], np.int32)
    ne = np.array([f["edge"].shape[0] for f in fs], np.int32)
    npk = np.array([f["peak_x"].shape[0] for f in fs], np.int32)
    shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
    edge = np.concatenate([f["edge"] for f in fs], axis=0).astype(np.int64) + np.repeat(shift, ne)[:, None]
    p = int(npk.max())
    peak_x = np.zeros((len(fs), p, 7), np.float32)
    peak_mask = np.zeros((len(fs), p), bool)
    rr = np.repeat(np.arange(len(fs)), npk)
    cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
    peak_x[rr, cc] = np.concatenate([f["peak_x"] for f in fs], axis=0)
    peak_mask[rr, cc] = True

    def t(a, dt=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a)).to(device, dt)

    return dict(node_cat=t(np.concatenate([f["node_cat"] for f in fs]).astype(np.int64), torch.long),
                node_x=t(np.concatenate([f["node_x"] for f in fs]).astype(np.float32)),
                edge=t(edge, torch.long), edge_cat=t(np.concatenate([f["edge_cat"] for f in fs]).astype(np.int64), torch.long),
                edge_x=t(np.concatenate([f["edge_x"] for f in fs]).astype(np.float32)), peak_x=t(peak_x), peak_mask=t(peak_mask, torch.bool),
                glob_x=t(np.stack([f["glob_x"] for f in fs]).astype(np.float32)),
                graph=t(np.repeat(np.arange(len(fs)), nn_).astype(np.int64), torch.long), n_graphs=len(fs))


def zscore(scores) -> np.ndarray:
    """Within-list z-score over the finite values (a spread under 1e-8: 0); NaN stays NaN."""
    sc = np.asarray(scores, np.float64)
    z = np.full_like(sc, np.nan)
    ok = np.isfinite(sc)
    if ok.any():
        v = sc[ok]
        sd = float(v.std())
        z[ok] = 0.0 if sd < 1e-8 else (v - v.mean()) / sd
    return z


def ensemble(per_model) -> np.ndarray:
    """One model: its logits; several: the mean of their finite z-scores."""
    if len(per_model) == 1:
        return np.asarray(per_model[0], np.float64)
    zs = np.vstack([zscore(s) for s in per_model])
    ok = np.isfinite(zs)
    cnt = ok.sum(0)
    return np.where(cnt > 0, np.where(ok, zs, 0.0).sum(0) / np.maximum(cnt, 1), np.nan)


def order(n: int, scores, w: float = W) -> list[int]:
    """The new order of a list of n candidates: places 1..KEEP stay, the others by -place + w x z (stable). Candidates
    without a score take z 0."""
    if n <= KEEP + 1:
        return list(range(n))
    sc = np.asarray(scores, np.float64)[:n]
    if not np.isfinite(sc).any():
        return list(range(n))
    z = np.nan_to_num(zscore(sc), nan=0.0)
    tail = sorted(range(KEEP, n), key=lambda j: (-(-(j + 1) + w * z[j]), j))
    return list(range(KEEP)) + tail


class Scorer:
    """FRNet on a query file: scores(molecule_id, smiles) gives each model's logits (NaN where a candidate has none)."""

    def __init__(self, asset_dir, test, device: str = "cpu"):
        self.ff, self.nets = load(asset_dir, device)
        self.spectra = raw_spectra(test)
        self.device = device

    def scores(self, molecule_id, smiles: list) -> tuple[list, int, int]:
        """(per model, the merged spectrum's peaks, featurisation errors)."""
        import torch

        out = [[math.nan] * len(smiles) for _ in self.nets]
        sp = self.spectra.get(str(molecule_id))
        spec = self.ff.merge_spectra(sp) if sp else None
        npk = 0 if spec is None else int(len(spec["mz"]))
        if spec is None or npk < MIN_PEAKS:
            return out, npk, 0
        qtab = self.ff.query_table(spec)
        feats, errs = [], 0
        for s in smiles:
            try:
                feats.append(self.ff.featurize(spec, qtab, s) if isinstance(s, str) and s else None)
            except Exception:  # noqa: BLE001
                feats.append(None)
                errs += 1
        pos = [i for i, f in enumerate(feats) if f is not None]
        if not pos:
            return out, npk, errs
        with torch.no_grad():
            b = batch(feats, self.device)
            for k, net in enumerate(self.nets):
                logits = net(b).float().cpu().numpy()
                for i, v in zip(pos, logits):
                    out[k][i] = float(v) if math.isfinite(float(v)) else math.nan
        return out, npk, errs


def rerank(lists: dict, names, scorer, w: float = W, budget_s: float = BUDGET_S) -> tuple[dict, dict]:
    """The lists ({index: frame in order, column smiles}) with places 3..n ordered again; names[index] is the molecule_id
    the query file gives the list."""
    began = time.monotonic()
    out, n = dict(lists), {"lists": len(lists), "scored": 0, "changed": 0, "third_changed": 0, "moved": 0, "few_peaks": 0,
                           "no_scores": 0, "short": 0, "over_budget": 0, "feature_errors": 0, "errors": 0}
    for i, g in lists.items():
        if time.monotonic() - began > budget_s:
            n["over_budget"] += 1
            continue
        smiles = g["smiles"].tolist()
        if len(smiles) <= KEEP + 1:
            n["short"] += 1
            continue
        try:
            per, npk, errs = scorer.scores(names[i], smiles)
            n["feature_errors"] += errs
            sc = ensemble(per)
            if not np.isfinite(sc).any():
                n["few_peaks" if npk < MIN_PEAKS else "no_scores"] += 1
                continue
            new = order(len(smiles), sc, w)
            n["scored"] += 1
            if new != list(range(len(smiles))):
                out[i] = g.iloc[new]
                n["changed"] += 1
                n["moved"] += sum(a != b for a, b in enumerate(new))
                n["third_changed"] += int(new[KEEP] != KEEP)
        except Exception:  # noqa: BLE001
            n["errors"] += 1
    n["weight"], n["seconds"] = w, round(time.monotonic() - began, 1)
    return out, n
