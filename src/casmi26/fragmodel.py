"""Learned fragment probabilities: which of a candidate's fragments should show up in its spectrum.

casmi26.fragtree enumerates every fragment a structure can release (<= 3 cleavage events) and says
which peaks each candidate *could* explain. Isomers often explain the same peaks combinatorially;
what separates them is whether the fragments that explain the peaks are *likely* ones, and whether
the fragments the structure should give most readily are there. This model supplies the missing
likelihood: P(fragment observed | fragment, spectrum), a LightGBM classifier over

  * the fragment's additive features from fragtree (elements; aromatic, ring, sugar atoms; charge
    sites: basic / aromatic / amide N, phenol, acid, alcohol, ether O; the classes of the bonds
    cut on its boundary; hashed radius-1 and radius-2 environments of the atoms at the cut, i.e.
    Weisfeiler-Lehman message passing without learned weights),
  * its route (depth, cleavage cost), size (mass, share of the molecule), unsaturation (DBE), H/C,
    O/C, N/C,
  * the spectrum (polarity, adduct group, collision energy) and the molecule (mass, heavy atoms).

Labels come from training spectra of structures that are not validation answers
(enveda-np-examples is held out, like the fingerprint and cleavage models): a fragment is observed
when one of its ions (+-2 H, protonated / deprotonated / adduct-retaining) matches a peak.
Negatives are subsampled (and re-weighted). Importance weighting (the Monte Carlo correction for
sampling from the wrong distribution): spectra from the test's instrument (timsTOF) count
--tims-weight times, so the model leans toward how the hidden spectra fragment. Compiled to numpy
(ranker.Trees): no LightGBM at inference.

    uv run casmi26-fragmodel --out src/casmi26/fragmodel.json          # ~20-40 min, prints AUC

fragtree.query_scores(..., model=FragModel.load()) then adds the fl_* scores.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from casmi26.fragtree import (
    EL_INDEX,
    FEATURES,
    SHIFTS,
    Fragments,
    H,
    fragments,
    ion_offsets,
)

MODEL_FILE = Path(__file__).with_name("fragmodel.json")
CONTEXT = ["depth", "cost", "mass", "mass_frac", "heavy_frac", "dbe", "h_c", "o_c", "n_c",
           "mol_mass", "mol_heavy", "polarity", "adduct_group", "ce"]  # fmt: skip
MODEL_FEATURES = list(FEATURES) + CONTEXT
_C, _H, _N, _O = (EL_INDEX[x] for x in ("C", "H", "N", "O"))
_HAL = [EL_INDEX[x] for x in ("F", "Cl", "Br", "I")]


def adduct_group(adduct) -> int:
    from casmi26.cleavage import adduct_group as group

    return group(adduct)


def model_matrix(fr: Fragments, polarity: int, adduct: str | None, ce: float = np.nan) -> np.ndarray:
    """(F, len(MODEL_FEATURES)) float32 for one structure's fragments in one spectrum's setting."""
    f = len(fr)
    if f == 0:
        return np.zeros((0, len(MODEL_FEATURES)), np.float32)
    comp = fr.comp
    heavy = comp.sum(1) - comp[:, _H]
    mol_heavy = max(float(fr.whole.sum() - fr.whole[_H]), 1.0)
    mol_mass = float(fr.mass.max()) if len(fr.mass) else 1.0
    c = np.maximum(comp[:, _C], 1.0)
    dbe = comp[:, _C] - (comp[:, _H] + comp[:, _HAL].sum(1)) / 2.0 + comp[:, _N] / 2.0 + 1.0
    ctx = np.column_stack([
        fr.depth.astype(np.float64), fr.cost, fr.mass, fr.mass / mol_mass, heavy / mol_heavy, dbe,
        comp[:, _H] / c, comp[:, _O] / c, comp[:, _N] / c, np.full(f, mol_mass),
        np.full(f, mol_heavy), np.full(f, 1.0 if polarity >= 0 else -1.0),
        np.full(f, float(adduct_group(adduct))), np.full(f, ce if np.isfinite(ce) else np.nan),
    ])  # fmt: skip
    return np.hstack([fr.feat.astype(np.float32), ctx.astype(np.float32)])


def observed(fr: Fragments, mz: np.ndarray, polarity: int, adduct: str | None = None,
             tol_da: float = 0.003, tol_ppm: float = 15.0) -> np.ndarray:  # fmt: skip
    """(F,) bool: some ion of the fragment (+-2 H, the adduct's ion types) matches a peak."""
    mz = np.sort(np.asarray(mz, np.float64))
    if len(fr) == 0 or len(mz) == 0:
        return np.zeros(len(fr), bool)
    ion = (fr.mass[:, None, None] + SHIFTS[None, :, None] * H
           + ion_offsets(polarity, adduct)[None, None, :]).reshape(len(fr), -1)  # fmt: skip
    pos = np.clip(np.searchsorted(mz, ion), 1, len(mz) - 1)
    near = np.minimum(np.abs(ion - mz[pos - 1]), np.abs(ion - mz[pos]))
    near = np.where(len(mz) == 1, np.abs(ion - mz[0]), near)
    tol = np.maximum(tol_da, ion * tol_ppm * 1e-6)
    return (near <= tol).any(axis=1)


class FragModel:
    def __init__(self, trees, meta: dict):
        self.trees = trees
        self.meta = meta

    def proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        z = self.trees.predict(np.asarray(X, np.float32))
        return 0.5 * (1.0 + np.tanh(0.5 * z))  # sigmoid of the boosters' raw score

    def fragment_proba(self, fr: Fragments, polarity: int, adduct=None, ce=np.nan) -> np.ndarray:
        return self.proba(model_matrix(fr, polarity, adduct, ce))

    def save(self, path: str | Path = MODEL_FILE) -> None:
        Path(path).write_text(json.dumps({"trees": self.trees.to_json(), "meta": self.meta,
                                          "features": MODEL_FEATURES}))  # fmt: skip

    @classmethod
    def load(cls, path: str | Path | None = None) -> FragModel | None:
        from casmi26.ranker import Trees

        path = Path(path or MODEL_FILE)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("features") != MODEL_FEATURES:
            raise ValueError(f"{path}: trained on other features; retrain with casmi26-fragmodel")
        return cls(Trees.from_json(data["trees"]), data.get("meta", {}))


# ---- training -----------------------------------------------------------------------------------
def split_of(key14: str, n: int = 2) -> int:
    """Stable split of structures (fragment model vs isomer ranker: never the same structures)."""
    return zlib.crc32(str(key14).encode()) % n


def is_panel(key14: str) -> bool:
    """The held-out panel structures (1 in 5, another hash than split_of): neither the fragment
    model nor the isomer re-ranker trains on them, so casmi26-panel can measure every connectivity
    scorer on molecules none of them saw, in every library."""
    return zlib.crc32(f"panel|{key14}".encode()) % 5 == 0


def training_rows(train_path, n_spectra: int, seed: int, exclude_libs, part: int | None,
                  log=print, panel_holdout: bool = True):  # fmt: skip
    """(rows, meta, structures) of sampled training spectra of structures with no spectrum in
    `exclude_libs`; with `part`, only structures whose split_of is that part; the panel structures
    (is_panel) never, unless panel_holdout is False."""
    from casmi26.data import TRAIN_META, load_meta
    from casmi26.folds import silver_structures
    from casmi26.structures import Structures

    meta = load_meta(train_path, TRAIN_META)
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    held = np.unique(s.row_struct[np.isin(lib, list(exclude_libs)) & (s.row_struct >= 0)])
    held = np.union1d(held, silver_structures(s))  # the silver evaluation set (casmi26.folds)
    ok = (s.row_struct >= 0) & ~np.isin(s.row_struct, held) & ~np.isin(lib, list(exclude_libs))
    adducts = meta["adduct"].astype(object).to_numpy()
    ok &= np.array([adduct_group(a) < 5 for a in adducts])
    if part is not None:
        good = np.array([split_of(k) == part for k in s.key14], bool)
        ok &= good[np.maximum(s.row_struct, 0)]
    if panel_holdout:
        panel = np.array([is_panel(k) for k in s.key14], bool)
        ok &= ~panel[np.maximum(s.row_struct, 0)]
    rows = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    struct = s.row_struct[rows]
    seen: dict[int, int] = {}
    pick = []
    for r in rng.permutation(len(rows)):
        st = int(struct[r])
        if seen.get(st, 0) < 3:
            seen[st] = seen.get(st, 0) + 1
            pick.append(rows[r])
        if len(pick) >= n_spectra:
            break
    rows = np.sort(np.array(pick, np.int64))
    log(f"training spectra: {len(rows):,} of {len(set(s.row_struct[rows])):,} structures "
        f"({len(held):,} structures held out: {', '.join(exclude_libs)}, silver set"
        + ("; the panel structures too" if panel_holdout else "") + ")")  # fmt: skip
    return rows, meta, s


def is_tims(instrument, lib) -> bool:
    return "tims" in str(instrument).lower() or str(lib).startswith("enveda")


def build_dataset(train_path, n_spectra: int = 20000, seed: int = 0,
                  exclude_libs=("enveda-np-examples",), neg_keep: float = 0.15,
                  part: int | None = 0, tol_da: float = 0.003, tol_ppm: float = 15.0,
                  tims_weight: float = 3.0, log=print):  # fmt: skip
    """(X, y, weight, structure per row)."""
    from casmi26.data import collision_energy, load_peaks, polarity
    from casmi26.spectra import clean

    start = time.time()
    rows, meta, s = training_rows(train_path, n_spectra, seed, exclude_libs, part, log)
    raw = load_peaks(train_path, rows)
    prec = meta["precursor_mz"].to_numpy(np.float64)[rows]
    spectra = clean(raw, prec, tol_da=0.01, noise=0.005, max_peaks=128, centroid="merge")
    pol = polarity(meta.iloc[rows])
    ce = collision_energy(train_path, rows)
    adducts = meta["adduct"].astype(object).to_numpy()[rows]
    inst = meta["instrument_type"].astype(object).to_numpy()[rows] if "instrument_type" in meta \
        else np.full(len(rows), "", dtype=object)
    libs = meta["ingest_lib"].astype(object).to_numpy()[rows]
    rng = np.random.default_rng(seed + 1)
    Xs, ys, ws, gs = [], [], [], []
    for k, r in enumerate(rows):
        st = int(s.row_struct[r])
        fr = fragments(str(s.smiles[st]))
        mz, _ = spectra.peaks(k)
        if len(fr) == 0 or len(mz) < 3:
            continue
        p = 1 if pol[k] >= 0 else -1
        y = observed(fr, mz, p, adducts[k], tol_da, tol_ppm)
        keep = y | (rng.random(len(y)) < neg_keep)
        X = model_matrix(fr, p, adducts[k], ce[k])[keep]
        Xs.append(X)
        ys.append(y[keep])
        imp = tims_weight if is_tims(inst[k], libs[k]) else 1.0
        ws.append(imp * np.where(y[keep], 1.0, 1.0 / neg_keep))
        gs.append(np.full(keep.sum(), st))
        if (k + 1) % 2000 == 0:
            log(f"  {k + 1:,} spectra ({time.time() - start:.0f}s)")
    X, y = np.vstack(Xs), np.concatenate(ys).astype(np.float64)
    w, g = np.concatenate(ws), np.concatenate(gs)
    log(f"fragment rows: {len(y):,} ({y.mean():.1%} observed after subsampling negatives at "
        f"{neg_keep:.0%})")  # fmt: skip
    return X, y, w, g


def train(X, y, w, groups, rounds: int = 300, seed: int = 0, log=print) -> FragModel:
    import lightgbm as lgb

    from casmi26.cleavage import _auc
    from casmi26.ranker import Trees

    params = {"objective": "binary", "learning_rate": 0.06, "num_leaves": 63,
              "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambda_l2": 2.0, "verbose": -1, "seed": seed}  # fmt: skip
    structs = np.unique(groups)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(structs, max(1, len(structs) // 5), replace=False).tolist())
    test = np.isin(groups, list(held))
    booster = lgb.train(params, lgb.Dataset(X[~test], y[~test], weight=w[~test]),
                        num_boost_round=rounds)  # fmt: skip
    p = np.clip(booster.predict(X[test]), 1e-6, 1 - 1e-6)
    auc = _auc(y[test], p)
    log(f"held-out structures: AUC {auc:.3f} on {test.sum():,} rows")
    imp = booster.feature_importance("gain")
    top = np.argsort(-imp)[:15]
    log("top features: " + ", ".join(f"{MODEL_FEATURES[i]} {imp[i] / max(imp.sum(), 1e-12):.1%}" for i in top))
    booster = lgb.train(params, lgb.Dataset(X, y, weight=w), num_boost_round=rounds)
    meta = {"auc": auc, "rows": len(y), "rounds": rounds}
    return FragModel(Trees.from_boosters([booster]), meta)


def main(argv: list[str] | None = None) -> Path:
    from casmi26 import paths
    from casmi26.data import TRAIN

    parser = argparse.ArgumentParser(description="Train the fragment-probability model")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=MODEL_FILE)
    parser.add_argument("--spectra", type=int, default=40000)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--neg-keep", type=float, default=0.15)
    parser.add_argument("--exclude-lib", action="append", default=None,
                        help="libraries whose structures stay unseen (default enveda-np-examples)")  # fmt: skip
    parser.add_argument("--tims-weight", type=float, default=3.0,
                        help="importance weight of timsTOF spectra (the test's instrument)")  # fmt: skip
    parser.add_argument("--part", type=int, default=0,
                        help="structure half to train on (the isomer ranker trains on the other); "
                        "-1: all")  # fmt: skip
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    data = args.data or paths.data_dir()
    exclude = tuple(args.exclude_lib or ["enveda-np-examples"])
    X, y, w, g = build_dataset(Path(data) / TRAIN, args.spectra, args.seed, exclude,
                               args.neg_keep, None if args.part < 0 else args.part,
                               tims_weight=args.tims_weight, log=log)  # fmt: skip
    model = train(X, y, w, g, args.rounds, args.seed, log)
    model.meta.update(exclude_libs=list(exclude), part=args.part, spectra=args.spectra,
                      tims_weight=args.tims_weight, panel_holdout=True)  # fmt: skip
    model.save(args.out)
    log(f"wrote {args.out}")
    return args.out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
