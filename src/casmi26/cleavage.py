"""Connectivity evidence: a learned bond-cleavage model ("CFM-lite") for telling isomers apart.

When the answer is in our list but not first, the candidate above it has the same molecular
formula 99% of the time. Similarity channels (analogs, fingerprints) barely see how the atoms are
connected; fragmentation does. The MetFrag-lite channel (fragments.py) only asks whether each peak
*could* be explained by some cut, which isomers share. This model asks the sharper question the
competition's top teams pointed at: which fragments should this structure produce, and are they
there?

  * every acyclic bond, and every pair of bonds in one ring, splits a candidate into two sides;
    each side is a possible fragment ion (neutral mass +- 2 H transfers, + or - a proton);
  * a LightGBM classifier learns P(side observed) from the chemistry of the cut (elements,
    aromaticity, carbonyl / acetal / glycosidic bonds, hydrogens, side size and composition) on
    training spectra of structures that are not validation answers (enveda-np-examples is held
    out, like the fingerprint models); it is compiled to numpy (ranker.Trees), no LightGBM needed
    to score;
  * a candidate is scored on the query's spectra: log-likelihood of which predicted fragments are
    and are not observed (cx_ll), the share of its expected fragments that are observed
    (cx_recall), and the share of the spectrum its likely fragments explain (cx_expl).

Train it (about 10-20 minutes), then use it through the ranker features:

    uv run casmi26-cleavage --data data --out src/casmi26/cleavage.json
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from casmi26.chem import MONOISOTOPIC, PROTON

H = MONOISOTOPIC["H"]
MODEL_FILE = Path(__file__).with_name("cleavage.json")
ELEMENT = {"C": 0, "N": 1, "O": 2, "S": 3, "P": 4}  # anything else: 5
SIDE_FEATURES = [
    "is_ring", "bond_order", "ring_size", "ring_aromatic",
    "elem_in", "elem_out", "arom_in", "arom_out", "ring_in", "ring_out", "deg_in", "deg_out",
    "h_in", "h_out", "het_in", "het_out", "carbonyl_in", "carbonyl_out", "acetal_in", "acetal_out",
    "elem2_in", "elem2_out",
    "side_heavy", "side_frac", "side_mass", "side_mass_frac", "side_O", "side_N", "side_arom",
    "other_heavy", "mol_heavy", "mol_mass",
]  # fmt: skip
SPECTRUM_FEATURES = ["polarity", "adduct_group"]
FEATURES = SIDE_FEATURES + SPECTRUM_FEATURES
SHIFTS = np.arange(-2, 3)
ADDUCT_GROUPS = {"[M+H]+": 0, "[M+Na]+": 1, "[M+NH4]+": 2, "[M-H]-": 3, "[M+H-H2O]+": 4}


def adduct_group(adduct) -> int:
    return ADDUCT_GROUPS.get(str(adduct).replace(" ", ""), 5)


def _components(n, adjacency, cut) -> list[list[int]]:
    from casmi26.fragments import _components as comps

    return comps(n, adjacency, cut)


@lru_cache(maxsize=4096)  # ~20 KB per structure, and every forked worker has its own
def cut_sides(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """(neutral masses, SIDE_FEATURES) of both sides of every acyclic-bond cut and every
    same-ring two-bond cut; empty arrays if the SMILES cannot be read."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    empty = (np.zeros(0), np.zeros((0, len(SIDE_FEATURES)), np.float32))
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() < 2:
        return empty
    n = mol.GetNumAtoms()
    elem = np.zeros(n)
    arom, inring, deg, hcnt, het, carbonyl, acetal = (np.zeros(n) for _ in range(7))
    weights = np.zeros(n)
    for atom in mol.GetAtoms():
        i, sym = atom.GetIdx(), atom.GetSymbol()
        mass = MONOISOTOPIC.get(sym)
        if mass is None:
            return empty
        elem[i] = ELEMENT.get(sym, 5)
        arom[i], inring[i] = atom.GetIsAromatic(), atom.IsInRing()
        deg[i], hcnt[i] = atom.GetDegree(), atom.GetTotalNumHs()
        weights[i] = mass + hcnt[i] * H
        nbrs = [nb.GetSymbol() for nb in atom.GetNeighbors()]
        het[i] = sum(s in ("N", "O", "S") for s in nbrs)
        if sym == "C":
            carbonyl[i] = any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(atom).GetSymbol() == "O"
                              for b in atom.GetBonds())  # fmt: skip
            acetal[i] = sum(1 for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 1
                            and b.GetOtherAtom(atom).GetSymbol() == "O") >= 2  # fmt: skip
    is_o, is_n = (elem == 2).astype(float), (elem == 1).astype(float)
    total_mass, total_heavy = float(weights.sum()), float(n)
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    bonds = {}
    for bond in mol.GetBonds():
        a, b, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adjacency[a].append((b, k))
        adjacency[b].append((a, k))
        bonds[k] = (a, b, bond.GetBondTypeAsDouble(), bond.IsInRing())

    masses, rows = [], []

    def add(side: list[int], cut_atoms, is_ring, order, ring_size, ring_arom):
        mask = np.zeros(n, bool)
        mask[side] = True
        (a_in, a_out), second = cut_atoms[0], cut_atoms[1] if len(cut_atoms) > 1 else None
        m = float(weights[mask].sum())
        masses.append(m)
        rows.append([
            is_ring, order, ring_size, ring_arom,
            elem[a_in], elem[a_out], arom[a_in], arom[a_out], inring[a_in], inring[a_out],
            deg[a_in], deg[a_out], hcnt[a_in], hcnt[a_out], het[a_in], het[a_out],
            carbonyl[a_in], carbonyl[a_out], acetal[a_in], acetal[a_out],
            elem[second[0]] if second else -1, elem[second[1]] if second else -1,
            float(mask.sum()), float(mask.sum()) / total_heavy, m, m / total_mass,
            float(is_o[mask].sum()), float(is_n[mask].sum()), float(arom[mask].sum()),
            total_heavy - float(mask.sum()), total_heavy, total_mass,
        ])  # fmt: skip

    for k, (a, b, order, ring) in bonds.items():
        if ring:
            continue
        comps = _components(n, adjacency, frozenset([k]))
        if len(comps) != 2:
            continue
        side_a = next(c for c in comps if a in c)
        side_b = next(c for c in comps if b in c)
        add(side_a, [(a, b)], 0, order, 0, 0)
        add(side_b, [(b, a)], 0, order, 0, 0)
    for ring in mol.GetRingInfo().BondRings():
        ring_arom = float(all(mol.GetBondWithIdx(k).GetIsAromatic() for k in ring))
        for k1, k2 in combinations(ring, 2):
            comps = _components(n, adjacency, frozenset([k1, k2]))
            if len(comps) != 2:
                continue
            (a1, b1, o1, _), (a2, b2, _, _) = bonds[k1], bonds[k2]
            for comp in comps:
                c = set(comp)
                in1, out1 = (a1, b1) if a1 in c else (b1, a1)
                in2, out2 = (a2, b2) if a2 in c else (b2, a2)
                add(comp, [(in1, out1), (in2, out2)], 1, o1, len(ring), ring_arom)
    if not masses:
        return empty
    return np.asarray(masses, np.float64), np.asarray(rows, np.float32)


def ion_matches(masses: np.ndarray, mz: np.ndarray, polarity: int, tol: float) -> np.ndarray:
    """(peaks x sides) whether peak k lies within tol of side i's ion (+-2 H, +-proton)."""
    charge = PROTON if polarity >= 0 else -PROTON
    ions = masses[:, None] + SHIFTS[None, :] * H + charge  # sides x shifts
    diff = np.abs(np.asarray(mz, np.float64)[:, None, None] - ions[None, :, :])
    return (diff <= tol).any(axis=2)


def label_sides(masses, mz, polarity, tol, precursor_mass=None) -> np.ndarray:
    """1 where some peak matches the side's ion; sides at the full molecule's mass excluded by
    the caller (they are not fragments)."""
    if len(masses) == 0 or len(mz) == 0:
        return np.zeros(len(masses), np.int8)
    return ion_matches(masses, mz, polarity, tol).any(axis=0).astype(np.int8)


class CleavageModel:
    def __init__(self, trees, meta: dict):
        self.trees = trees
        self.meta = meta

    @classmethod
    def load(cls, path: str | Path | None = None) -> CleavageModel | None:
        from casmi26.ranker import Trees

        path = Path(path or MODEL_FILE)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("features") != FEATURES:
            raise ValueError(f"{path}: trained with other features; retrain it")
        return cls(Trees.from_json(data["trees"]), data.get("meta", {}))

    def save(self, path: str | Path | None = None) -> None:
        Path(path or MODEL_FILE).write_text(json.dumps(
            {"features": FEATURES, "meta": self.meta, "trees": self.trees.to_json()}))  # fmt: skip

    def proba(self, X: np.ndarray, chunk: int = 4096) -> np.ndarray:
        out = np.empty(len(X))
        for i in range(0, len(X), chunk):
            out[i:i + chunk] = self.trees.predict(X[i:i + chunk])
        return 1.0 / (1.0 + np.exp(-out))


CX_NAMES = ("cx_ll", "cx_recall", "cx_expl", "cx_n")


def scores(model: CleavageModel, smiles, peaks, polarities, adducts, tol: float = 0.01,
           mass: float | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """Connectivity features per candidate, averaged over the query's spectra (peaks: list of
    (mz, intensity) per spectrum): cx_ll (mean log-likelihood of which predicted fragments are
    observed), cx_recall (share of the expected fragments observed), cx_expl (share of the
    spectrum explained, each peak by its likeliest fragment), cx_n (log number of fragments)."""
    n = len(smiles)
    out = {k: np.full(n, np.nan) for k in CX_NAMES}
    groups: dict = {}  # (polarity, adduct group) -> spectra with it
    for j, (pol, add) in enumerate(zip(polarities, adducts)):
        if len(peaks[j][0]):
            groups.setdefault((1 if pol >= 0 else -1, adduct_group(add)), []).append(j)
    if not groups:
        return out
    sides = []
    for smi in smiles:
        masses, side = cut_sides(smi) if isinstance(smi, str) else (np.zeros(0), None)
        if len(masses):
            keep = masses > 40.0
            if mass is not None and np.isfinite(mass):
                keep &= masses < mass - 1.0
            masses, side = masses[keep], side[keep]
        sides.append((masses, side))
    stacked = [sd for m, sd in sides if len(m)]
    if not stacked:
        return out
    side_all = np.vstack(stacked)
    probs = {}
    for pol, grp in groups:
        X = np.hstack([side_all, np.tile(np.array([pol, grp], np.float32), (len(side_all), 1))])
        probs[(pol, grp)] = np.clip(model.proba(X), 1e-4, 1 - 1e-4)
    starts = np.cumsum([0] + [len(m) for m, _ in sides if len(m)])
    k = 0
    for i, (masses, _) in enumerate(sides):
        if not len(masses):
            continue
        lo, hi = starts[k], starts[k + 1]
        k += 1
        lls, recalls, expls = [], [], []
        for (pol, grp), members in groups.items():
            p = probs[(pol, grp)][lo:hi]
            for j in members:
                mz, it = peaks[j]
                match = ion_matches(masses, mz, pol, tol)  # peaks x sides
                y = match.any(axis=0)
                lls.append(float(np.mean(np.where(y, np.log(p), np.log(1 - p)))))
                recalls.append(float((p * y).sum() / p.sum()))
                w = np.sqrt(np.asarray(it, np.float64))
                best = np.where(match, p[None, :], 0.0).max(axis=1)
                expls.append(float((w * best).sum() / w.sum()) if w.sum() > 0 else 0.0)
        out["cx_ll"][i], out["cx_recall"][i] = np.mean(lls), np.mean(recalls)
        out["cx_expl"][i], out["cx_n"][i] = np.mean(expls), np.log(len(masses))
    return out


# ---- training -----------------------------------------------------------------------------------
def build_dataset(train_path, n_spectra: int = 20000, seed: int = 0,
                  exclude_libs=("enveda-np-examples",), tol: float = 0.01, log=print):  # fmt: skip
    """(X, y, structure per row) from sampled training spectra of structures that have no spectra
    in `exclude_libs` (the validation answers stay unseen)."""
    from casmi26.data import TRAIN_META, load_meta, load_peaks, polarity
    from casmi26.folds import silver_structures
    from casmi26.spectra import clean
    from casmi26.structures import Structures

    start = time.time()
    meta = load_meta(train_path, TRAIN_META)
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    held = np.unique(s.row_struct[np.isin(lib, list(exclude_libs)) & (s.row_struct >= 0)])
    held = np.union1d(held, silver_structures(s))  # the silver evaluation set (casmi26.folds)
    ok = (s.row_struct >= 0) & ~np.isin(s.row_struct, held) & ~np.isin(lib, list(exclude_libs))
    adducts = meta["adduct"].astype(object).to_numpy()
    ok &= np.array([adduct_group(a) < 5 for a in adducts])
    rows = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    # at most 3 spectra per structure, then a random sample
    struct = s.row_struct[rows]
    order = rng.permutation(len(rows))
    seen: dict[int, int] = {}
    pick = []
    for r in order:
        st = int(struct[r])
        if seen.get(st, 0) < 3:
            seen[st] = seen.get(st, 0) + 1
            pick.append(rows[r])
        if len(pick) >= n_spectra:
            break
    rows = np.sort(np.array(pick, np.int64))
    log(f"cleavage data: {len(rows):,} spectra of {len(set(s.row_struct[rows])):,} structures "
        f"({len(held):,} structures held out: {', '.join(exclude_libs)}, silver set); {time.time() - start:.0f}s")  # fmt: skip
    raw = load_peaks(train_path, rows)
    prec = meta["precursor_mz"].to_numpy(np.float64)[rows]
    spectra = clean(raw, prec, tol_da=tol, noise=0.005, max_peaks=128, centroid="merge")
    pol = polarity(meta.iloc[rows])
    Xs, ys, gs = [], [], []
    for k, r in enumerate(rows):
        st = int(s.row_struct[r])
        masses, side = cut_sides(str(s.smiles[st]))
        if len(masses) == 0:
            continue
        keep = (masses > 40.0) & (masses < s.mass[st] - 1.0)
        masses, side = masses[keep], side[keep]
        mz, _ = spectra.peaks(k)
        if len(masses) == 0 or len(mz) < 3:
            continue
        p = 1 if pol[k] >= 0 else -1
        y = label_sides(masses, mz, p, tol)
        Xs.append(np.hstack([side, np.tile(np.array([p, adduct_group(adducts[r])], np.float32),
                                           (len(side), 1))]))  # fmt: skip
        ys.append(y)
        gs.append(np.full(len(y), st))
        if (k + 1) % 5000 == 0:
            log(f"  {k + 1:,} spectra featurised ({time.time() - start:.0f}s)")
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    log(f"cleavage data: {len(y):,} fragment sides, {y.mean():.1%} observed")
    return X, y, g


def train(X, y, groups, rounds: int = 200, seed: int = 0, log=print) -> CleavageModel:
    """LightGBM binary classifier; AUC and log-loss on a 20% structure-held-out split first."""
    import lightgbm as lgb

    from casmi26.ranker import Trees

    params = {"objective": "binary", "learning_rate": 0.08, "num_leaves": 31,
              "min_data_in_leaf": 100, "feature_fraction": 0.9, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": seed}  # fmt: skip
    structs = np.unique(groups)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(structs, max(1, len(structs) // 5), replace=False).tolist())
    test = np.isin(groups, list(held))
    booster = lgb.train(params, lgb.Dataset(X[~test], y[~test]), num_boost_round=rounds)
    p = np.clip(booster.predict(X[test]), 1e-6, 1 - 1e-6)
    auc = _auc(y[test], p)
    base = y[~test].mean()
    ll = float(-np.mean(y[test] * np.log(p) + (1 - y[test]) * np.log(1 - p)))
    ll0 = float(-np.mean(y[test] * np.log(base) + (1 - y[test]) * np.log(1 - base)))
    log(f"held-out structures: AUC {auc:.3f}, log-loss {ll:.4f} (constant {ll0:.4f})")
    booster = lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)
    meta = {"auc": auc, "logloss": ll, "logloss_constant": ll0, "rows": len(y),
            "observed": float(y.mean()), "rounds": rounds}  # fmt: skip
    return CleavageModel(Trees.from_boosters([booster]), meta)


def _auc(y, p) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(argv: list[str] | None = None) -> Path:
    from casmi26 import paths
    from casmi26.data import TRAIN

    parser = argparse.ArgumentParser(description="Train the bond-cleavage model (connectivity)")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=MODEL_FILE)
    parser.add_argument("--spectra", type=int, default=20000)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--exclude-lib", action="append", default=None,
                        help="libraries whose structures stay unseen (default enveda-np-examples)")  # fmt: skip
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    data = args.data or paths.data_dir()
    X, y, g = build_dataset(Path(data) / TRAIN, args.spectra, args.seed,
                               tuple(args.exclude_lib or ["enveda-np-examples"]), log=log)  # fmt: skip
    model = train(X, y, g, args.rounds, args.seed, log)
    model.meta["exclude_libs"] = args.exclude_lib or ["enveda-np-examples"]
    model.save(args.out)
    log(f"wrote {args.out}")
    return args.out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
