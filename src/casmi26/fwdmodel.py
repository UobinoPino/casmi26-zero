"""The forward model: SMILES -> predicted MS/MS, and how well a prediction matches a spectrum.

"Train a SMILES -> MS/MS predictor too": the generator (casmi26.fpgen) proposes structures from
the spectrum; this model predicts each proposal's spectrum so the proposals can be checked against
the one observed (noisy-channel reranking: P(structure | spectrum) ~ P(spectrum | structure) x
P(structure)). Same idea as CFM-ID / ICEBERG, on our own fragmentation:

  * fragments: casmi26.fragtree (every piece released by <= 3 cleavage events, with additive
    chemistry features);
  * P(observed): casmi26.fragmodel (already trained, class 2);
  * intensity: this model, a LightGBM regression of sqrt(relative intensity) of the peak a
    fragment explains, trained on the observed fragments of training spectra (the fragment
    model's structures, validation answers and panel structures held out);
  * prediction: each fragment ion weighs P(observed) x E[sqrt intensity | observed].

Scores per candidate (fw_*): cosine between predicted and observed spectra (matched by formula-
level fragment explanation, precursor region excluded) and the share of the five strongest
predicted fragments that are observed.

    uv run casmi26-fwdmodel --out src/casmi26/fwdmodel.json      # ~10 min
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from casmi26.fragmodel import MODEL_FEATURES, model_matrix, observed
from casmi26.fragtree import EMPTY, SHIFTS, Fragments, H, explain, fragments, ion_offsets, prob_key

MODEL_FILE = Path(__file__).with_name("fwdmodel.json")
FW_NAMES = ("fw_cos", "fw_top")


def observed_intensity(fr: Fragments, mz, intensity, polarity: int, adduct=None,
                       tol_da: float = 0.003, tol_ppm: float = 15.0) -> np.ndarray:  # fmt: skip
    """(F,) sqrt(relative intensity) of the strongest peak each fragment's ions match (0: none)."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(intensity, np.float64)
    out = np.zeros(len(fr))
    if len(fr) == 0 or len(mz) == 0 or it.max() <= 0:
        return out
    rel = np.sqrt(it / it.max())
    ion = (fr.mass[:, None, None] + SHIFTS[None, :, None] * H
           + ion_offsets(polarity, adduct)[None, None, :]).reshape(len(fr), -1)  # fmt: skip
    tol = np.maximum(tol_da, ion * tol_ppm * 1e-6)
    order = np.argsort(mz)
    smz, srel = mz[order], rel[order]
    lo = np.searchsorted(smz, (ion - tol).ravel(), "left").reshape(ion.shape)
    hi = np.searchsorted(smz, (ion + tol).ravel(), "right").reshape(ion.shape)
    for f in np.flatnonzero((hi > lo).any(1)):
        best = 0.0
        for a, b in zip(lo[f], hi[f]):
            if b > a:
                best = max(best, float(srel[a:b].max()))
        out[f] = best
    return out


class FwdModel:
    def __init__(self, trees, meta: dict):
        self.trees = trees
        self.meta = meta

    def intensity(self, X: np.ndarray) -> np.ndarray:
        return (
            np.clip(self.trees.predict(np.asarray(X, np.float32)), 0.0, 1.0)
            if len(X)
            else np.zeros(0)
        )

    def predicted(self, fr: Fragments, fragmodel, polarity: int, adduct=None, ce=np.nan,
                  p_observed: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """(F,) predicted weight of each fragment: P(observed) x E[sqrt intensity | observed]
        (P(observed) from the fragment model unless given)."""
        if len(fr) == 0:
            return np.zeros(0)
        X = model_matrix(fr, polarity, adduct, ce)
        p = p_observed
        if p is None:
            p = fragmodel.proba(X) if fragmodel is not None else np.ones(len(fr))
        return p * self.intensity(X)

    def save(self, path: str | Path = MODEL_FILE) -> None:
        Path(path).write_text(json.dumps({"trees": self.trees.to_json(), "meta": self.meta,
                                          "features": MODEL_FEATURES}))  # fmt: skip

    @classmethod
    def load(cls, path: str | Path | None = None) -> FwdModel | None:
        from casmi26.ranker import Trees

        path = Path(path or MODEL_FILE)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("features") != MODEL_FEATURES:
            raise ValueError(f"{path}: trained on other features; retrain with casmi26-fwdmodel")
        return cls(Trees.from_json(data["trees"]), data.get("meta", {}))


def scores(model: FwdModel, fragmodel, smiles, spectra_peaks, polarities, adducts,
           precursors=None, ces=None, prob_cache: dict | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """FW_NAMES per candidate, averaged over the query's spectra. prob_cache: the fragment
    model's probabilities shared with casmi26.fragtree.query_scores on the same `smiles`."""
    frags = [fragments(s) if isinstance(s, str) else EMPTY for s in smiles]
    c = len(frags)
    acc = {k: np.zeros(c) for k in FW_NAMES}
    used = 0
    cache: dict = {}
    for j, (mz, it) in enumerate(spectra_peaks):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        pre = None if precursors is None else precursors[j]
        if pre is not None and np.isfinite(pre):
            keep = mz < pre - 1.5
            mz, it = mz[keep], it[keep]
        if len(mz) == 0 or it.max() <= 0:
            continue
        pol = int(polarities[j]) if polarities is not None else 1
        pol = pol if pol != 0 else 1
        add = adducts[j] if adducts is not None else None
        ce = float(ces[j]) if ces is not None and ces[j] is not None else np.nan
        key = prob_key(pol, add, ce)
        if key not in cache:
            probs = (prob_cache or {}).get(key) if fragmodel is not None else None
            if probs is None and fragmodel is not None:
                probs = [
                    fragmodel.fragment_proba(f, pol, add, ce) if len(f) else None for f in frags
                ]
                if prob_cache is not None:
                    prob_cache[key] = probs
            cache[key] = [model.predicted(f, fragmodel, pol, add, ce,
                                          probs[i] if probs is not None else None)
                          for i, f in enumerate(frags)]  # fmt: skip
        pred = cache[key]
        obs = np.sqrt(it / it.max())
        ex = explain(frags, mz, pol, add)
        for i, (fr, w) in enumerate(zip(frags, pred)):
            if not len(fr):
                continue
            rows = ex.frag[i]
            got = np.where(rows >= 0, w[np.maximum(rows, 0)], 0.0)
            norm = np.sqrt((w**2).sum()) * np.sqrt((obs**2).sum())
            acc["fw_cos"][i] += float((got * obs).sum() / norm) if norm > 0 else 0.0
            top = np.argsort(-w)[:5]
            seen = observed(fr, mz, pol, add)
            acc["fw_top"][i] += float((w[top] * seen[top]).sum() / max(w[top].sum(), 1e-12))
        used += 1
    if not used:
        return {k: np.full(c, np.nan) for k in FW_NAMES}
    return {k: v / used for k, v in acc.items()}


# ---- training -----------------------------------------------------------------------------------
def build_dataset(train_path, n_spectra: int = 40000, seed: int = 3, part: int | None = 0,
                  log=print):  # fmt: skip
    """(X, y, structure) over the observed fragments of sampled training spectra."""
    from casmi26.data import collision_energy, load_peaks, polarity
    from casmi26.fragmodel import training_rows
    from casmi26.spectra import clean

    start = time.time()
    rows, meta, s = training_rows(train_path, n_spectra, seed, ("enveda-np-examples",), part, log)
    spectra = clean(load_peaks(train_path, rows), meta["precursor_mz"].to_numpy(np.float64)[rows],
                    tol_da=0.01, noise=0.005, max_peaks=128, centroid="merge")  # fmt: skip
    pol = polarity(meta.iloc[rows])
    ce = collision_energy(train_path, rows)
    adducts = meta["adduct"].astype(object).to_numpy()[rows]
    prec = meta["precursor_mz"].to_numpy(np.float64)[rows]
    Xs, ys, gs = [], [], []
    for k, r in enumerate(rows):
        st = int(s.row_struct[r])
        fr = fragments(str(s.smiles[st]))
        mz, it = spectra.peaks(k)
        keep = mz < prec[k] - 1.5
        mz, it = mz[keep], it[keep]
        if len(fr) == 0 or len(mz) < 3:
            continue
        p = 1 if pol[k] >= 0 else -1
        y = observed_intensity(fr, mz, it, p, adducts[k])
        obs = y > 0
        if not obs.any():
            continue
        Xs.append(model_matrix(fr, p, adducts[k], ce[k])[obs])
        ys.append(y[obs])
        gs.append(np.full(obs.sum(), st))
        if (k + 1) % 5000 == 0:
            log(f"  {k + 1:,} spectra ({time.time() - start:.0f}s)")
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    log(f"observed fragments: {len(y):,} (mean sqrt intensity {y.mean():.3f})")
    return X, y, g


def train(X, y, groups, rounds: int = 300, seed: int = 0, log=print) -> FwdModel:
    import lightgbm as lgb

    from casmi26.ranker import Trees

    params = {"objective": "regression", "learning_rate": 0.06, "num_leaves": 63,
              "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambda_l2": 2.0, "verbose": -1, "seed": seed}  # fmt: skip
    rng = np.random.default_rng(seed)
    structs = np.unique(groups)
    held = set(rng.choice(structs, max(1, len(structs) // 5), replace=False).tolist())
    test = np.isin(groups, list(held))
    booster = lgb.train(params, lgb.Dataset(X[~test], y[~test]), num_boost_round=rounds)
    pred = booster.predict(X[test])
    corr = float(np.corrcoef(pred, y[test])[0, 1]) if test.sum() > 2 else float("nan")
    base = float(np.corrcoef(np.full(test.sum(), y[~test].mean()) + 1e-9 * rng.random(test.sum()),
                             y[test])[0, 1]) if test.sum() > 2 else float("nan")  # fmt: skip
    log(f"held-out structures: intensity correlation {corr:.3f} (constant {base:.3f}) on "
        f"{test.sum():,} fragments")  # fmt: skip
    booster = lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)
    return FwdModel(Trees.from_boosters([booster]), {"corr": corr, "rows": len(y),
                                                     "rounds": rounds, "panel_holdout": True})  # fmt: skip


def main(argv: list[str] | None = None) -> Path:
    from casmi26 import paths
    from casmi26.data import TRAIN

    parser = argparse.ArgumentParser(description="Train the forward (intensity) model")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=MODEL_FILE)
    parser.add_argument("--spectra", type=int, default=40000)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    data = Path(args.data or paths.data_dir()) / TRAIN
    X, y, g = build_dataset(data, args.spectra, args.seed, log=log)
    model = train(X, y, g, args.rounds, log=log)
    model.save(args.out)
    log(f"wrote {args.out}")
    return args.out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
