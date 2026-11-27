"""Isomer re-ranker: learning to put the true structure above its same-formula isomers.

The database-scope ranker learns from 500 simulated validation groups; that is enough to weigh a
few strong channels, not to learn fine connectivity evidence. This model learns the isomer
comparison itself from thousands of training spectra, the way metric learning does with hard
negatives (a triplet / contrastive objective where the negatives are the hardest possible: same
formula, different connectivity):

  * query  = a training spectrum of a structure X (never a validation answer: enveda-np-examples
    is held out, and X is from the other half of the structures than the fragment model's, so the
    fragment probabilities it sees are out of sample);
  * group  = X and up to --isomers of its isomers (same formula, another metric key) from COCONUT
    and the training structures;
  * inputs = only connectivity evidence (casmi26.fragtree fx_*, casmi26.fragmodel fl_*), each raw
    and relative to the rest of the group (z-score, rank), so nothing leaks from the spectrum ->
    fingerprint model, which saw these spectra;
  * LambdaRank, groups weighted toward the test's instrument (importance weights).

Its output, iso_score, is one feature of the database ranker, which decides how far to trust it
against the fingerprint and analog channels.

    uv run casmi26-isorank --database ~/casmi-db/coconut.parquet --out src/casmi26/isorank.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from casmi26.fragtree import FL_NAMES, FX_NAMES

MODEL_FILE = Path(__file__).with_name("isorank.json")
BASE = tuple(FX_NAMES) + tuple(FL_NAMES)  # v0.17: with the parsimony scores (retrain v0.16 models)
ISO_FEATURES = [f"{n}{s}" for n in BASE for s in ("", "_gz", "_gr")]


def _rank_share(v: np.ndarray) -> np.ndarray:
    from casmi26.ranker import _rank_desc

    return _rank_desc(v) / max(len(v) - 1, 1)


def iso_matrix(sc: dict, groups: np.ndarray | None = None) -> np.ndarray:
    """(C, len(ISO_FEATURES)): each score raw, z-scored and rank-shared within the candidate's
    formula group (its isomers)."""
    c = len(next(iter(sc.values())))
    groups = np.zeros(c, np.int64) if groups is None else np.asarray(groups)
    cols = []
    for name in BASE:
        v = np.asarray(sc.get(name, np.full(c, np.nan)), np.float64)
        gz, gr = np.full(c, np.nan), np.full(c, np.nan)
        for g in np.unique(groups):
            m = groups == g
            x = v[m]
            fin = np.isfinite(x)
            if fin.sum() >= 2:
                sd = x[fin].std()
                gz[m] = (x - x[fin].mean()) / sd if sd > 0 else 0.0
                gr[m] = _rank_share(x)
        cols += [v, gz, gr]
    return np.column_stack(cols).astype(np.float32)


class IsoRanker:
    def __init__(self, trees, meta: dict):
        self.trees = trees
        self.meta = meta

    def scores(self, sc: dict, smiles=None) -> dict:
        """{"iso_score": per candidate} from fragtree.query_scores output (FX + FL names); the
        relative features compare each candidate with its isomers among `smiles`."""
        if not all(k in sc for k in BASE):
            return {}
        groups = None
        if smiles is not None:
            forms = np.array([_formula(x) or "" for x in smiles], dtype=object)
            groups = np.unique(forms, return_inverse=True)[1]
        return {"iso_score": self.trees.predict(iso_matrix(sc, groups))}

    def save(self, path: str | Path = MODEL_FILE) -> None:
        Path(path).write_text(json.dumps({"trees": self.trees.to_json(), "meta": self.meta,
                                          "features": ISO_FEATURES}))  # fmt: skip

    @classmethod
    def load(cls, path: str | Path | None = None) -> IsoRanker | None:
        from casmi26.ranker import Trees

        path = Path(path or MODEL_FILE)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("features") != ISO_FEATURES:
            raise ValueError(f"{path}: trained on other features; retrain with casmi26-isorank")
        return cls(Trees.from_json(data["trees"]), data.get("meta", {}))


# ---- training groups ----------------------------------------------------------------------------
def _formula(smiles: str) -> str | None:
    from casmi26.ranker import formula

    return formula(smiles)


def _similarity(smiles: str, others: list[str]) -> np.ndarray:
    """ECFP4 Tanimoto of `smiles` to each of `others` (0 where unreadable)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = Chem.MolFromSmiles(smiles)
    if ref is None:
        return np.zeros(len(others))
    fr = gen.GetFingerprint(ref)
    fps = []
    for x in others:
        m = Chem.MolFromSmiles(x)
        fps.append(gen.GetFingerprint(m) if m is not None else None)
    ok = [f for f in fps if f is not None]
    sims = iter(DataStructs.BulkTanimotoSimilarity(fr, ok)) if ok else iter(())
    return np.array([next(sims) if f is not None else 0.0 for f in fps])


def isomer_groups(train_path, database_paths, n_spectra: int, isomers: int, seed: int,
                  exclude_libs=("enveda-np-examples",), part: int = 1, ppm: float = 5.0,
                  hard: float = 0.5, log=print) -> list[dict]:  # fmt: skip
    """[{row, smiles: [X, isomers...], label, polarity, adduct, ce, precursor, weight}].

    Hard negative mining: a share `hard` of the isomers are the ones most similar to X (ECFP4),
    the rest random. At inference the rivals are the candidates the fingerprint model likes best,
    i.e. look-alikes of the answer; random isomers alone made training too easy (held-out isomer
    MRR 0.655 against 0.49 among the validation rivals)."""
    from casmi26.fragmodel import training_rows

    rows, meta, s = training_rows(train_path, n_spectra, seed, exclude_libs, part, log)
    return groups_for_rows(train_path, rows, meta, s, database_paths, isomers, seed, ppm, hard,
                           log)  # fmt: skip


def groups_for_rows(train_path, rows, meta, s, database_paths, isomers: int, seed: int,
                    ppm: float = 5.0, hard: float = 0.5, log=print) -> list[dict]:  # fmt: skip
    """Isomer groups (see isomer_groups) for the given training-file rows."""
    from casmi26.data import collision_energy, polarity
    from casmi26.databases import open_databases
    from casmi26.fragmodel import is_tims
    from casmi26.metric import metric_key

    masses = s.mass[s.row_struct[rows]]
    db = open_databases(list(database_paths), masses=masses, ppm=ppm, log=log) if database_paths \
        else None  # fmt: skip
    pol = polarity(meta.iloc[rows])
    ce = collision_energy(train_path, rows)
    adducts = meta["adduct"].astype(object).to_numpy()[rows]
    inst = meta["instrument_type"].astype(object).to_numpy()[rows] if "instrument_type" in meta \
        else np.full(len(rows), "", dtype=object)  # fmt: skip
    libs = meta["ingest_lib"].astype(object).to_numpy()[rows]
    prec = meta["precursor_mz"].to_numpy(np.float64)[rows]
    order = np.argsort(s.mass)
    sorted_mass = s.mass[order]
    rng = np.random.default_rng(seed + 7)
    out = []
    for k, r in enumerate(rows):
        st = int(s.row_struct[r])
        smi = str(s.smiles[st])
        form = _formula(smi)
        key = metric_key(smi)
        if form is None or key is None:
            continue
        m = s.mass[st]
        pool: dict = {}  # key14 (or SMILES) -> SMILES, same formula only
        lo, hi = np.searchsorted(sorted_mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        for j in order[lo:hi]:
            if j != st and _formula(str(s.smiles[j])) == form:
                pool.setdefault(str(s.key14[j]), str(s.smiles[j]))
        if db is not None:
            idx = db.window(m, ppm)
            keys = db.key14[idx] if db.key14 is not None else db.smiles[idx]
            for x, kk in zip(db.smiles[idx], keys):
                if _formula(str(x)) == form:
                    pool.setdefault(str(kk), str(x))
        pool.pop(str(s.key14[st]), None)
        cand = list(pool.values())
        if len(cand) < 2:
            continue
        sim = _similarity(smi, cand)
        n_hard = round(hard * isomers)
        by_sim = list(np.argsort(-sim, kind="stable"))
        first = by_sim[:n_hard]
        taken = set(first)
        rest = [i for i in rng.permutation(len(cand)) if i not in taken]
        seen, iso = {key}, []
        for i in first + rest:  # the hardest first, then random ones
            ck = metric_key(cand[i])
            if ck is None or ck in seen:
                continue  # a tautomer of X (or of a pick) is the same answer for the metric
            seen.add(ck)
            iso.append(cand[i])
            if len(iso) >= isomers:
                break
        if len(iso) < 2:
            continue
        cands = [smi] + iso
        perm = rng.permutation(len(cands))  # the answer's position must carry nothing
        out.append({"row": int(r), "k": k, "smiles": [cands[i] for i in perm],
                    "label": (perm == 0).astype(np.int8), "polarity": int(pol[k]) or 1,
                    "adduct": adducts[k], "ce": float(ce[k]), "precursor": float(prec[k]),
                    "weight": 3.0 if is_tims(inst[k], libs[k]) else 1.0, "struct": st})  # fmt: skip
    log(f"isomer groups: {len(out):,} (median {int(np.median([len(g['smiles']) for g in out]))} "
        "candidates)" if out else "isomer groups: none")  # fmt: skip
    return out


_WORK: dict = {}


def _featurise(i: int):
    g = _WORK["groups"][i]
    from casmi26.fragtree import query_scores

    mz, it = _WORK["spectra"].peaks(g["k"])
    sc = query_scores(g["smiles"], [(mz, it)], [g["polarity"]], [g["adduct"]], [g["precursor"]],
                      model=_WORK["model"], ces=[g["ce"]])  # fmt: skip
    return iso_matrix(sc), sc


def featurise(groups: list[dict], spectra, model, workers: int = 1, log=print) -> list:
    """Per group: (iso_matrix, raw scores)."""
    import multiprocessing as mp

    _WORK.update(groups=groups, spectra=spectra, model=model)
    start = time.time()
    if workers <= 1:
        out = []
        for i in range(len(groups)):
            out.append(_featurise(i))
            if (i + 1) % 500 == 0:
                log(f"  {i + 1:,} groups featurised ({time.time() - start:.0f}s)")
        return out
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(_featurise, range(len(groups)), chunksize=16)
    log(f"  {len(out):,} groups featurised with {workers} workers ({time.time() - start:.0f}s)")
    return out


def _mrr(scores: list, labels: list) -> float:
    from casmi26.ranker import group_rr

    rr = []
    for sc, y in zip(scores, labels):
        n = len(y)
        g = {"y": y, "tier": np.zeros(n), "err": np.zeros(n), "nspec": np.zeros(n)}
        rr.append(group_rr(np.nan_to_num(np.asarray(sc, np.float64), nan=-1e9), g))
    return float(np.mean(rr)) if rr else float("nan")


def train(feats: list, groups: list[dict], rounds: int = 300, seed: int = 0, log=print):
    """Structure-held-out check (20%), then the fit on everything. Returns (IsoRanker, report)."""
    import lightgbm as lgb

    from casmi26.ranker import Trees

    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 5],
              "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 40,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "seed": seed}  # fmt: skip
    structs = np.array([g["struct"] for g in groups])
    rng = np.random.default_rng(seed)
    uniq = np.unique(structs)
    held = set(rng.choice(uniq, max(1, len(uniq) // 5), replace=False).tolist())
    test = np.array([st in held for st in structs])

    def fit(idx):
        X = np.vstack([feats[i][0] for i in idx])
        y = np.concatenate([groups[i]["label"] for i in idx])
        sizes = [len(groups[i]["label"]) for i in idx]
        w = np.array([groups[i]["weight"] for i in idx])
        data = lgb.Dataset(X, y, group=sizes)
        data.set_weight(np.repeat(w, sizes))
        return lgb.train(params, data, num_boost_round=rounds)

    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    booster = fit(tr)
    labels = [groups[i]["label"] for i in te]
    report = {"model": _mrr([booster.predict(feats[i][0]) for i in te], labels),
              "chance": _mrr([np.zeros(len(y)) for y in labels], labels)}
    for name in ("fx_disc", "fx_expl", "fl_expl", "fl_disc", "fl_cos", "fl_prec"):
        if name in feats[te[0]][1]:
            report[name] = _mrr([feats[i][1][name] for i in te], labels)
    log("held-out structures, isomer MRR: " + ", ".join(f"{k} {v:.3f}" for k, v in report.items()))
    imp = booster.feature_importance("gain")
    top = np.argsort(-imp)[:12]
    log("top features: " + ", ".join(f"{ISO_FEATURES[i]} {imp[i] / max(imp.sum(), 1e-12):.1%}" for i in top))
    booster = fit(np.arange(len(groups)))
    return IsoRanker(Trees.from_boosters([booster]), {"heldout": report, "groups": len(groups),
                                                       "rounds": rounds}), report  # fmt: skip


def main(argv: list[str] | None = None) -> Path:
    from casmi26 import paths
    from casmi26.data import TRAIN, load_peaks
    from casmi26.fragmodel import MODEL_FILE as FL_FILE
    from casmi26.fragmodel import FragModel
    from casmi26.spectra import clean

    parser = argparse.ArgumentParser(description="Train the isomer re-ranker")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--database", type=Path, action="append", default=[],
                        help="isomer sources (COCONUT; PubChem's mass-sorted parquet works too)")  # fmt: skip
    parser.add_argument("--fragmodel", type=Path, default=FL_FILE)
    parser.add_argument("--out", type=Path, default=MODEL_FILE)
    parser.add_argument("--spectra", type=int, default=15000)
    parser.add_argument("--isomers", type=int, default=40)
    parser.add_argument("--hard", type=float, default=0.5,
                        help="share of the isomers that are the most similar to the answer")  # fmt: skip
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    data = Path(args.data or paths.data_dir()) / TRAIN
    model = FragModel.load(args.fragmodel)
    if model is None:
        raise SystemExit(f"{args.fragmodel} not found: run casmi26-fragmodel first")
    if model.meta.get("part") not in (0, None):
        log(f"WARNING: the fragment model was trained on part {model.meta.get('part')}")
    if not model.meta.get("panel_holdout"):
        log("WARNING: the fragment model saw the panel structures (retrain it with v0.17)")
    groups = isomer_groups(data, args.database, args.spectra, args.isomers, args.seed,
                           hard=args.hard, log=log)  # fmt: skip
    rows = np.array([g["row"] for g in groups], np.int64)
    from casmi26.data import TRAIN_META, load_meta

    meta = load_meta(data, TRAIN_META)
    raw = load_peaks(data, rows)
    spectra = clean(raw, meta["precursor_mz"].to_numpy(np.float64)[rows], tol_da=0.01,
                    noise=0.005, max_peaks=128, centroid="merge")  # fmt: skip
    for i, g in enumerate(groups):
        g["k"] = i  # position in `spectra`
    feats = featurise(groups, spectra, model, args.workers, log)
    iso, _report = train(feats, groups, args.rounds, args.seed, log)
    iso.meta.update(fragmodel=str(args.fragmodel), isomers=args.isomers, spectra=args.spectra,
                    hard=args.hard, panel_holdout=True)  # fmt: skip
    iso.save(args.out)
    log(f"wrote {args.out}")
    return args.out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
