"""Class 3: rank the generated candidates, decide which molecules are novel, choose where to insert.

Generation (casmi26.denovo: analog edits and regioisomers; casmi26.fpgen: the fingerprint-
conditioned decoder) proposes candidates; this module turns them into guesses:

  * candidate features (per generated structure, the query's own top candidates scored in the same
    pass for reference): fingerprint fit (f.z, within-pool z and rank, gap to our best database
    candidate), the decoder's log-likelihood, where it came from (edit family, regioisomer,
    decoder), similarity to its parent and to our own top candidates, fragmentation evidence
    (fragtree fx_*, the fragment model's fl_*), the forward model's predicted-spectrum match
    (fw_*), NP-likeness; each also relative to the best of our own top candidates;
  * C3Ranker: LambdaRank over those, trained out of fold on the generated pools of class-3
    simulations (label: the answer, by metric key) -> order "c3";
  * detector features (per query): how well the library and our database candidates explain the
    spectrum (best library score, fingerprint confidence, fragmentation and forward-model fit of
    our top candidates) against the best generated candidate;
  * C3Gate: P(class 3 | query), LightGBM trained on validation records of every class, its base
    rate corrected to the hidden test's class-3 share (--c3-share);
  * policy: replay every (P3 threshold, slots) on the records, value per class = its hidden share
    (C1 0.16, C2 0.32 from the leaderboard probes, class 3 = --c3-share), class 3 represented by
    the most honest simulation available: C3h (relatives hidden too, fingerprint models never saw
    the spectra), else C3R (real absent, but the fingerprint models saw them), else C3 (with a
    warning: deletion leaves the relatives behind and overstates reach). The ranker and the gate
    train on the honest class too.

    uv run casmi26-c3 fit --run experiments/validate/<run>.csv --features experiments/c3/<run>.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

RANK_FILE = Path(__file__).with_name("c3rank.json")
GATE_FILE = Path(__file__).with_name("c3gate.json")
OWN_TOP = 5  # our own top candidates scored in the same pass (the reference)
KEEP_FP, KEEP_GEN = 60, 40  # pool cut: best by fingerprint fit, plus best by decoder likelihood
C3_CLASSES = ("C3", "C3h", "C3R")
SHARES = {"C1": 0.16, "C2": 0.32}
DERIVED = ("fx_pars", "fx_expl", "fl_cos", "fl_expl", "fw_cos", "fw_top", "iso_score")
CAND_FEATURES = [
    "fp", "fp_z", "fp_rank", "fp_gap_own", "gen_ll", "gen_ll_z", "is_fpgen", "is_edit",
    "is_regio", "n_steps", "edit_code", "parent_tan", "own_tan_max", "own_tan_top1",
    "formula_rank", "np_like",
    "fx_expl", "fx_disc", "fx_pars", "fx_pars_disc", "fx_ncut", "fx_cost", "fx_top",
    "fl_expl", "fl_cos", "fl_prec", "fl_miss", "fw_cos", "fw_top",
    *[f"{n}_vs_own" for n in DERIVED],
]  # fmt: skip
QUERY_FEATURES = [
    "lib_max", "lib_2nd", "own_n", "own_fp_best", "own_fp_gap12", "analog_max",
    "own_fx_pars", "own_fl_cos", "own_fw_cos", "gen_n", "gen_fpgen_share", "gen_best_score",
    "gen_score_gap12", "gen_fp_gap", "gen_fx_pars_gap", "gen_fl_cos_gap", "gen_fw_cos_gap",
    "gen_best_ll",
]  # fmt: skip


def _edit_code(edit: str) -> int:
    from casmi26.denovo import EDITS

    if edit == "fpgen":
        return -2
    if edit == "regioisomer":
        return -1
    first = str(edit).split("+")[0]
    names = [e.name for e in EDITS]
    return names.index(first) if first in names else len(names)


def _tanimoto_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = a @ b.T
    return inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1e-9)


def _ecfp(smiles) -> tuple[np.ndarray, np.ndarray]:
    from casmi26.analog import _fp_matrix

    bits, ok = _fp_matrix(list(smiles))
    return bits[:, :2048], ok


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    fin = np.isfinite(x)
    if fin.sum() < 2 or x[fin].std() == 0:
        return np.where(fin, 0.0, np.nan)
    return (x - x[fin].mean()) / x[fin].std()


def pool_features(search, query, ev, table: pd.DataFrame, frame: pd.DataFrame
                  ) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """(generated candidates, cut and with CAND_FEATURES, sorted by the c3 order; QUERY_FEATURES).
    `frame`: casmi26.denovo.generate output (smiles, key14, edit, parent, gen_ll, formula_rank)."""
    from casmi26.analog import candidate_scores
    from casmi26.gate import FP_SCALE

    qf = dict.fromkeys(QUERY_FEATURES, np.nan)
    lib = np.sort(ev.table["library"].to_numpy(np.float64))[::-1] if len(ev.table) else np.zeros(0)
    qf["lib_max"] = float(lib[0]) if len(lib) else 0.0
    qf["lib_2nd"] = float(lib[1]) if len(lib) > 1 else 0.0
    own = table[table["tier"] == 0] if "tier" in table else table
    qf["own_n"] = float(np.log1p(len(own)))
    sims = getattr(ev, "sims", None) or {}
    first = next(iter(sims.values()), None)
    qf["analog_max"] = float(first[0]) if first is not None and len(first) else 0.0
    z = search._fp_z(query)
    own_top = own.head(OWN_TOP)
    known = set(table["key14"].dropna().astype(str)) if "key14" in table else set()
    if frame is None or not len(frame):
        return pd.DataFrame(columns=["smiles", *CAND_FEATURES, "score"]), qf
    frame = frame[~frame["key14"].astype(str).isin(known)].reset_index(drop=True)
    if not len(frame):
        return pd.DataFrame(columns=["smiles", *CAND_FEATURES, "score"]), qf
    from casmi26.analog import _fp_matrix

    bits, ok = _fp_matrix(frame["smiles"].tolist())
    fp = candidate_scores(bits, ok, z) if z is not None else np.zeros(len(frame))
    frame = frame.assign(fp=fp)
    # the cut: best by fingerprint fit, plus the decoder's most likely
    by_fp = set(np.argsort(-np.nan_to_num(fp, nan=-np.inf))[:KEEP_FP].tolist())
    ll = frame["gen_ll"].to_numpy(np.float64) if "gen_ll" in frame else np.full(len(frame), np.nan)
    by_ll = (
        set(np.argsort(-np.nan_to_num(ll, nan=-np.inf))[:KEEP_GEN].tolist())
        if np.isfinite(ll).any()
        else set()
    )
    frame = frame.iloc[sorted(by_fp | by_ll)].reset_index(drop=True)
    n = len(frame)
    own_bits, own_ok = _fp_matrix(own_top["smiles"].tolist()) if len(own_top) else (None, None)
    own_fp = (
        candidate_scores(own_bits, own_ok, z)
        if z is not None and own_bits is not None
        else np.zeros(0)
    )
    qf["own_fp_best"] = float(np.nanmax(own_fp)) if len(own_fp) else np.nan
    qf["own_fp_gap12"] = float((np.sort(own_fp)[::-1][0] - np.sort(own_fp)[::-1][1]) / FP_SCALE) \
        if len(own_fp) > 1 else np.nan  # fmt: skip
    f = pd.DataFrame(index=range(n))
    f["fp"] = frame["fp"].to_numpy(np.float64)
    f["fp_z"] = _z(f["fp"].to_numpy())
    from casmi26.ranker import _rank_desc

    f["fp_rank"] = _rank_desc(f["fp"].to_numpy()) / max(n - 1, 1)
    f["fp_gap_own"] = (f["fp"] - qf["own_fp_best"]) / FP_SCALE
    edit = frame["edit"].astype(str).to_numpy() if "edit" in frame else np.full(n, "")
    f["gen_ll"] = frame["gen_ll"].to_numpy(np.float64) if "gen_ll" in frame else np.nan
    f["gen_ll_z"] = _z(f["gen_ll"].to_numpy())
    f["is_fpgen"] = (edit == "fpgen").astype(float)
    f["is_regio"] = (edit == "regioisomer").astype(float)
    f["is_edit"] = 1.0 - f["is_fpgen"] - f["is_regio"]
    f["n_steps"] = [0 if e == "fpgen" else e.count("+") + 1 for e in edit]
    f["edit_code"] = [_edit_code(e) for e in edit]
    cb, _ = _ecfp(frame["smiles"])
    if "parent" in frame:
        par = frame["parent"].astype(str).tolist()
        pb, pok = _ecfp([p if p not in ("", "nan", "None") else "C" for p in par])
        tan = (cb * pb).sum(1) / np.maximum(cb.sum(1) + pb.sum(1) - (cb * pb).sum(1), 1e-9)
        f["parent_tan"] = np.where(pok & (edit != "fpgen"), tan, np.nan)
    else:
        f["parent_tan"] = np.nan
    if len(own_top):
        ob, _ = _ecfp(own_top["smiles"])
        t = _tanimoto_rows(cb, ob)
        f["own_tan_max"] = t.max(1)
        f["own_tan_top1"] = t[:, 0]
    else:
        f["own_tan_max"] = f["own_tan_top1"] = np.nan
    f["formula_rank"] = (
        frame["formula_rank"].to_numpy(np.float64) if "formula_rank" in frame else np.nan
    )
    try:
        from casmi26.databases import _np_likeness

        f["np_like"] = _np_likeness(frame["smiles"].to_numpy(dtype=object))
    except Exception:  # noqa: BLE001 - the NP scorer is optional
        f["np_like"] = np.nan
    # evidence scored jointly with our own top candidates: comparable numbers
    joint = own_top["smiles"].tolist() + frame["smiles"].tolist()
    ev_scores = _evidence_scores(search, query, joint)
    k = len(own_top)
    for name in CAND_FEATURES:
        if name in ev_scores:
            f[name] = ev_scores[name][k:]
    for name in DERIVED:
        if name in ev_scores:
            own_best = (
                np.nanmax(ev_scores[name][:k])
                if k and np.isfinite(ev_scores[name][:k]).any()
                else np.nan
            )
            f[f"{name}_vs_own"] = ev_scores[name][k:] - own_best
            qf_key = {"fx_pars": "own_fx_pars", "fl_cos": "own_fl_cos", "fw_cos": "own_fw_cos"}.get(
                name
            )
            if qf_key:
                qf[qf_key] = own_best
        else:
            f[f"{name}_vs_own"] = np.nan
    for name in CAND_FEATURES:
        if name not in f:
            f[name] = np.nan
    X = f[CAND_FEATURES].to_numpy(np.float64)
    # the gate's features come from the fallback order whatever ranks the pool, so they mean the
    # same in validation (where the ranker is being fitted) and in the submission
    fallback = _fallback_score(f)
    rank = getattr(search, "c3rank", None)
    score = rank.score(X) if rank is not None else fallback
    base = frame.drop(columns=[c for c in f.columns if c in frame.columns]).reset_index(drop=True)
    out = pd.concat([base, f], axis=1)
    out["score"] = score
    out["fallback"] = fallback
    ref = out.iloc[int(np.argmax(fallback))]
    fb = np.sort(fallback)[::-1]
    out = out.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    qf["gen_n"] = float(np.log1p(len(out)))
    qf["gen_fpgen_share"] = float((edit == "fpgen").mean()) if len(edit) else 0.0
    qf["gen_best_score"] = float(fb[0])
    qf["gen_score_gap12"] = float(fb[0] - fb[1]) if len(fb) > 1 else np.nan
    gap = out["fp_gap_own"].to_numpy(np.float64)
    qf["gen_fp_gap"] = float(np.nanmax(gap)) if np.isfinite(gap).any() else np.nan
    for name, key in (("fx_pars", "gen_fx_pars_gap"), ("fl_cos", "gen_fl_cos_gap"),
                      ("fw_cos", "gen_fw_cos_gap")):  # fmt: skip
        v = float(ref[f"{name}_vs_own"])
        qf[key] = v if np.isfinite(v) else np.nan
    ll = out["gen_ll"].to_numpy(np.float64)
    qf["gen_best_ll"] = float(np.nanmax(ll)) if np.isfinite(ll).any() else np.nan
    return out, qf


def _fallback_score(f: pd.DataFrame) -> np.ndarray:
    """Without a trained C3 ranker: fingerprint fit, plus the forward model when available."""
    s = np.nan_to_num(f["fp_z"].to_numpy(np.float64), nan=-3.0)
    for name, w in (("fw_cos", 2.0), ("fx_pars", 1.0)):
        v = f[name].to_numpy(np.float64)
        if np.isfinite(v).any():
            s = s + w * np.nan_to_num(_z(v), nan=0.0)
    return s


def _evidence_scores(search, query, smiles: list[str]) -> dict[str, np.ndarray]:
    from casmi26.fragtree import query_scores

    spectra = search._analog_spectra(query)
    peaks = [spectra.peaks(j) for j in range(len(spectra))]
    pre = query.precursor if query.precursor is not None else [None] * len(peaks)
    a = search.analog
    probs: dict = {}  # fragment-model probabilities, predicted once for both
    out = query_scores(smiles, peaks, query.polarity, query.adduct, pre, a.fx_tol_da, a.fx_tol_ppm,
                       getattr(search, "fragmodel", None), query.ce, probs)  # fmt: skip
    fwd = getattr(search, "fwdmodel", None)
    if fwd is not None:
        from casmi26.fwdmodel import scores as fw_scores

        out.update(fw_scores(fwd, getattr(search, "fragmodel", None), smiles, peaks,
                             query.polarity, query.adduct, pre, query.ce, probs))  # fmt: skip
    iso = getattr(search, "isorank", None)
    if iso is not None and all(k in out for k in ("fl_expl", "fx_pars")):
        try:
            out.update(iso.scores(out, smiles))
        except Exception:  # noqa: BLE001, S110 - an isomer ranker trained on other inputs
            pass
    return out


def attach(search, fpgen=None, fwdmodel=None, c3rank=None, c3gate=None) -> str:
    """Load the class-3 models (paths; None = not used) into a HybridSearch and turn class-3
    scoring on. The fragment model and the isomer ranker (evidence features) are loaded from the
    package when the search has none. Returns a note for the log."""
    notes = []
    if fpgen is not None:
        from casmi26.fpgen import FpGenerator

        search.fpgen = FpGenerator.load(fpgen)
        if search.fpgen is None:
            raise FileNotFoundError(fpgen)
        cfg = search.fpgen.config
        notes.append(f"decoder {Path(fpgen).name} (hidden {cfg.get('hidden')}, {cfg.get('nbits')} bits"
                     f", val loss {cfg.get('val_loss', float('nan')):.3f})")  # fmt: skip
    if fwdmodel is not None:
        from casmi26.fwdmodel import FwdModel

        search.fwdmodel = FwdModel.load(fwdmodel)
        if search.fwdmodel is None:
            raise FileNotFoundError(fwdmodel)
        notes.append(
            f"forward model {Path(fwdmodel).name} (corr {search.fwdmodel.meta.get('corr', float('nan')):.3f})"
        )
    if c3rank is not None:
        search.c3rank = C3Ranker.load(c3rank)
        if search.c3rank is None:
            raise FileNotFoundError(c3rank)
        notes.append(f"C3 ranker {Path(c3rank).name}")
    if c3gate is not None:
        search.c3gate = C3Gate.load(c3gate)
        if search.c3gate is None:
            raise FileNotFoundError(c3gate)
        m = search.c3gate.meta
        notes.append(f"C3 gate {Path(c3gate).name} (fitted on {m.get('honest', '?')}, policy P3 >= "
                     f"{m.get('threshold', '?')} at {m.get('slots', '?')})")  # fmt: skip
    if getattr(search, "fragmodel", None) is None:
        from casmi26.fragmodel import FragModel

        search.fragmodel = FragModel.load()
        notes.append("fragment model from the package" if search.fragmodel is not None
                     else "no fragment model (fl_* missing)")  # fmt: skip
    if getattr(search, "isorank", None) is None and search.fragmodel is not None:
        from casmi26.isorank import IsoRanker

        try:
            search.isorank = IsoRanker.load()
        except Exception:  # noqa: BLE001 - trained on other inputs: iso_score missing
            search.isorank = None
    search.c3 = True
    return "class 3: " + ("; ".join(notes) if notes else "fallback order (no class-3 models)")


# ---- models ------------------------------------------------------------------------------------
class _TreeModel:
    features: ClassVar[list[str]] = []
    default_file: Path = RANK_FILE

    def __init__(self, trees, meta: dict):
        self.trees = trees
        self.meta = meta

    def save(self, path=None) -> None:
        Path(path or self.default_file).write_text(json.dumps(
            {"trees": self.trees.to_json(), "meta": self.meta, "features": self.features}))  # fmt: skip

    @classmethod
    def load(cls, path=None):
        from casmi26.ranker import Trees

        path = Path(path or cls.default_file)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("features") != cls.features:
            raise ValueError(f"{path}: trained on other features; retrain with casmi26-c3 fit")
        return cls(Trees.from_json(data["trees"]), data.get("meta", {}))


class C3Ranker(_TreeModel):
    features = CAND_FEATURES
    default_file = RANK_FILE

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.trees.predict(np.asarray(X, np.float32)) if len(X) else np.zeros(0)


class C3Gate(_TreeModel):
    features = QUERY_FEATURES
    default_file = GATE_FILE

    def p3(self, qf: dict, share: float | None = None) -> float:
        """P(class 3) for one query, its base rate moved from the training mix to `share`."""
        x = np.array([[qf.get(k, np.nan) for k in QUERY_FEATURES]], np.float32)
        logit = float(self.trees.predict(x)[0])
        return float(_shift(logit, self.meta.get("train_rate", 0.5),
                            share if share is not None else self.meta.get("share", 0.4)))  # fmt: skip


def _shift(logit, train_rate: float, target: float):
    """Prior correction: posterior odds x (target odds / training odds)."""
    adj = np.log(target / (1 - target)) - np.log(train_rate / (1 - train_rate))
    return 1.0 / (1.0 + np.exp(-(np.asarray(logit) + adj)))


# ---- validation-side helpers ------------------------------------------------------------------
def c3_record(search, query, ev, table, frame: pd.DataFrame, answer_smiles: str,
              answer_keys: set, scored: pd.DataFrame | None = None, qf: dict | None = None
              ) -> tuple[dict, dict | None]:  # fmt: skip
    """(dn_c3_* record fields, candidate group for casmi26-c3 fit) for one validation molecule.
    scored, qf: pool_features output when the search already computed it (denovo_pass)."""
    from casmi26.metric import metric_key
    from casmi26.ranker import formula
    from casmi26.validate import _element_graph

    target_f = formula(answer_smiles)
    target_k = metric_key(answer_smiles)
    target_g = _element_graph(answer_smiles)
    memo: dict = {}

    def same_metric_key(s) -> bool:  # tautomers share the element graph: the slow key only then
        if s not in memo:
            memo[s] = (formula(s) == target_f and _element_graph(s) == target_g
                       and metric_key(s) == target_k)  # fmt: skip
        return memo[s]

    def is_answer(df):
        if not len(df):
            return np.zeros(0, bool)
        by_key = df["key14"].astype(str).isin(answer_keys).to_numpy()
        return by_key | np.array([same_metric_key(s) for s in df["smiles"]], bool)

    frame = frame if frame is not None else pd.DataFrame(columns=["smiles", "key14", "edit"])
    rec = {"dn_c3_formula_tried": bool(target_f in (frame.attrs.get("formulas") or [])),
           "dn_c3_reach": bool(is_answer(frame).any()) if len(frame) else False}  # fmt: skip
    if len(frame) and "edit" in frame:
        hit = is_answer(frame)
        rec["dn_c3_reach_fpgen"] = bool(hit[frame["edit"].to_numpy() == "fpgen"].any())
        rec["dn_c3_reach_edit"] = bool(hit[frame["edit"].to_numpy() != "fpgen"].any())
    if scored is None or qf is None:
        scored, qf = pool_features(search, query, ev, table, frame)
    rec.update({f"dn_q_{k}": v for k, v in qf.items()})
    hit = is_answer(scored)
    rec["dn_rank_c3"] = float(np.flatnonzero(hit)[0] + 1) if hit.any() else np.nan
    rec["dn_n_c3"] = len(scored)
    if len(scored):
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        a, b = Chem.MolFromSmiles(answer_smiles), Chem.MolFromSmiles(str(scored["smiles"].iloc[0]))
        rec["dn_c3_top1_tan"] = (DataStructs.TanimotoSimilarity(gen.GetFingerprint(a), gen.GetFingerprint(b))
                                 if a is not None and b is not None else np.nan)  # fmt: skip
    group = None
    if len(scored):
        group = {"X": scored[CAND_FEATURES].to_numpy(np.float32), "y": hit.astype(np.int8),
                 "smiles": scored["smiles"].tolist(), "edit": scored["edit"].astype(str).tolist()}  # fmt: skip
    return rec, group


# ---- fit: ranker, gate, policy, report ------------------------------------------------------------
def _oof_ranker(groups: list[dict], folds: int = 5, rounds: int = 200, seed: int = 0,
                train_classes=None):  # fmt: skip
    """(out-of-fold scores per group, C3Ranker fitted on all). Only groups of train_classes
    (default: all) are fitted on; every group is scored by the fold model that never saw its
    molecule."""
    import lightgbm as lgb

    from casmi26.ranker import Trees

    params = {"objective": "lambdarank", "metric": "ndcg", "learning_rate": 0.05,
              "num_leaves": 15, "min_data_in_leaf": 20, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed}  # fmt: skip
    golds = np.array([g["gold"] for g in groups])
    uniq = np.unique(golds)
    fold_of = dict(zip(uniq, np.random.default_rng(seed).permutation(len(uniq)) % folds))
    fold = np.array([fold_of[g] for g in golds])

    def fit(idx):
        idx = [i for i in idx if groups[i]["y"].any()
               and (train_classes is None or groups[i].get("cls") in train_classes)]  # fmt: skip
        if not idx:
            return None
        X = np.vstack([groups[i]["X"] for i in idx])
        y = np.concatenate([groups[i]["y"] for i in idx])
        return lgb.train(params, lgb.Dataset(X, y, group=[len(groups[i]["y"]) for i in idx]),
                         num_boost_round=rounds)  # fmt: skip

    oof = [None] * len(groups)
    for f in range(folds):
        model = fit(np.flatnonzero(fold != f))
        for i in np.flatnonzero(fold == f):
            oof[i] = model.predict(groups[i]["X"]) if model is not None else \
                -np.arange(len(groups[i]["y"]), dtype=float)  # fmt: skip
    full = fit(np.arange(len(groups)))
    ranker = C3Ranker(Trees.from_boosters([full]), {"groups": len(groups)}) if full else None
    return oof, ranker


def _oof_gate(frame: pd.DataFrame, label: np.ndarray, folds: int = 5, seed: int = 0):
    import lightgbm as lgb

    from casmi26.ranker import Trees

    X = frame[[f"dn_q_{k}" for k in QUERY_FEATURES]].to_numpy(np.float64)
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7,
              "min_data_in_leaf": 20, "feature_fraction": 0.8, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed}  # fmt: skip
    golds = frame["gold_id"].to_numpy()
    uniq = np.unique(golds)
    fold_of = dict(zip(uniq, np.random.default_rng(seed + 1).permutation(len(uniq)) % folds))
    fold = np.array([fold_of[g] for g in golds])
    oof = np.zeros(len(frame))
    for f in range(folds):
        tr, te = fold != f, fold == f
        if len(np.unique(label[tr])) < 2:
            oof[te] = 0.0
            continue
        b = lgb.train(params, lgb.Dataset(X[tr], label[tr]), num_boost_round=200)
        oof[te] = b.predict(X[te], raw_score=True)
    full = lgb.train(params, lgb.Dataset(X, label), num_boost_round=200)
    return oof, C3Gate(Trees.from_boosters([full]), {"train_rate": float(label.mean())})


def _auc(y, s) -> float:
    from casmi26.cleavage import _auc as auc

    return auc(np.asarray(y), np.asarray(s))


def replay(frame: pd.DataFrame, p3: np.ndarray, threshold: float, slots: list[int],
           k: int = 25) -> np.ndarray:  # fmt: skip
    """Reciprocal rank per record after inserting the c3 order's best at `slots` wherever
    P3 >= threshold."""
    from casmi26.gate import final_rank

    out = np.zeros(len(frame))
    for i, (base, gr, n, p) in enumerate(zip(frame["rank"], frame["dn_rank_c3"],
                                             frame["dn_n_c3"], p3)):  # fmt: skip
        n = 0 if n is None or not np.isfinite(float(n)) else int(n)
        r = final_rank(base, gr, n, slots, bool(p >= threshold and n > 0))
        out[i] = 1.0 / r if r is not None and np.isfinite(r) and r <= k else 0.0
    return out


SLOT_GRID = ("1", "2", "3", "1,3", "2,4", "3,6", "5,10", "10,20", "20,25", "25")
P3_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)


def fit(runs: list[Path], features: list[Path], share: float = 0.4, out_dir: Path | None = None,
        write: bool = True, log=print, discount: float = 3.0,
        cost_scale: float = 2.0) -> dict:  # fmt: skip
    """Train the C3 ranker (out of fold) and the gate, replay every policy, print the report.
    discount: the simulated class-3 gain is divided by this before a policy is chosen;
    cost_scale: the C1/C2 changes (the cost of inserting) are multiplied by this. Four class-3
    submissions (0.358 baseline; c3 0.357, safe 0.357, aggressive 0.352, probe 0.270) fit
    leaderboard = 0.34 x simulated gain + 1.95 x simulated cost, so the default 3 and 2 judge a
    policy the way the leaderboard did."""
    from casmi26.gate import parse_slots

    frames = []
    for i, run in enumerate(runs):
        f = pd.read_csv(run)
        f["run"] = i
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)
    if "dn_rank_c3" not in frame:
        raise SystemExit("these runs have no class-3 records: casmi26-validate --denovo --save-c3")
    frame["gold_id"] = frame["run"].astype(str) + ":" + frame["molecule"].astype(str)
    groups = []
    for i, path in enumerate(features):
        with open(path, "rb") as fh:
            for g in pickle.load(fh):
                g["gold"] = f"{i}:{g['molecule']}"
                groups.append(g)
    c3cls = [c for c in C3_CLASSES if c in set(frame["class"])]
    honest = next((c for c in ("C3h", "C3R", "C3") if c in c3cls), None)
    if honest is None:
        raise SystemExit("no class-3 records (C3, C3h or C3R) in these runs")
    if honest == "C3":
        log("WARNING: only deletion-simulated C3: it overstated reach ~3x for us and the podium "
            "team; add --classes C3h (or a C3R run) for the policy")  # fmt: skip

    # 1. the harness: can the generators reach the answer, and where do we rank it
    print("\nclass-3 harness (answer = metric key; reach before the pool cut)")
    rows = []
    for cls in c3cls:
        sub = frame[frame["class"] == cls]
        r = sub["dn_rank_c3"]
        rows.append({"class": cls, "n": len(sub),
                     "formula tried": sub["dn_c3_formula_tried"].mean(),
                     "reach": sub["dn_c3_reach"].mean(),
                     "reach edits": sub.get("dn_c3_reach_edit", pd.Series(np.nan)).mean(),
                     "reach decoder": sub.get("dn_c3_reach_fpgen", pd.Series(np.nan)).mean(),
                     "in pool": r.notna().mean(),
                     "top-1 Tanimoto": sub.get("dn_c3_top1_tan", pd.Series(np.nan)).mean()})  # fmt: skip
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. the ranker, out of fold
    labelled = [g for g in groups if g["cls"] in C3_CLASSES]
    train_cls = [c for c in ("C3h", "C3R") if c in c3cls] or ["C3"]
    print(f"\nC3 ranker: fitted on {'+'.join(train_cls)} pools "
          f"({sum(g['cls'] in train_cls for g in labelled)} groups, "
          f"{sum(g['cls'] in train_cls and g['y'].any() for g in labelled)} with the answer)")  # fmt: skip
    oof, ranker = _oof_ranker(labelled, train_classes=train_cls) if labelled else ([], None)
    rank_of = {}
    for g, sc in zip(labelled, oof):
        hit = np.flatnonzero(g["y"][np.argsort(-sc, kind="stable")])
        rank_of[(g["gold"], g["cls"])] = float(hit[0] + 1) if len(hit) else np.nan
    key = list(zip(frame["gold_id"], frame["class"]))
    before = frame["dn_rank_c3"].copy()
    frame["dn_rank_c3"] = [rank_of.get(k_, r) for k_, r in zip(key, frame["dn_rank_c3"])]

    def mrr(r) -> float:
        r = pd.Series(r, dtype=float)
        return float(np.where(r <= 25, 1.0 / r.fillna(1e9), 0.0).mean()) if len(r) else 0.0

    for cls in c3cls:
        m = frame["class"] == cls
        a, b = before[m], frame.loc[m, "dn_rank_c3"]
        print(f"{cls}: answer's rank among the generated, fallback order hit@1 {np.mean(a <= 1):.3f} "
              f"@10 {np.mean(a <= 10):.3f} MRR {mrr(a):.3f} | C3 ranker (out of fold) hit@1 "
              f"{np.mean(b <= 1):.3f} @10 {np.mean(b <= 10):.3f} MRR {mrr(b):.3f}")  # fmt: skip
    m = (frame["class"] == honest).to_numpy()
    use_ranker = ranker is not None and mrr(frame.loc[m, "dn_rank_c3"]) > mrr(before[m])
    if not use_ranker:
        frame["dn_rank_c3"] = before
        print(f"C3 ranker: not better than the fallback order on {honest} out of fold: not used")

    # 3. the gate (class 3 = the honest class; the others are not shown to it), out of fold, and
    # the policy replay
    use = frame["class"].isin(["C1", "C2", "C2h", honest]).to_numpy()
    f = frame[use].reset_index(drop=True)
    label = (f["class"] == honest).to_numpy().astype(int)
    oof_logit, gate = _oof_gate(f, label)
    train_rate = float(label.mean())
    p = _shift(oof_logit, train_rate, share)
    print(f"\ngate: AUC {honest} vs classes 1/2 (out of fold) {_auc(label, oof_logit):.3f}; "
          f"training mix {train_rate:.2f} class 3, corrected to a {share:.2f} share")  # fmt: skip
    value = {"C1": SHARES["C1"], "C2": SHARES["C2"] / 2, "C2h": SHARES["C2"] / 2, honest: share}
    if "C2h" not in set(f["class"]):
        value["C2"] = SHARES["C2"]
    raw_value = dict(value)
    value = {c: (w / discount if c == honest else w * cost_scale) for c, w in value.items()}
    cls_arr = f["class"].to_numpy()

    def objective(rr, weights=value):
        return sum(w * rr[cls_arr == c].mean() for c, w in weights.items() if (cls_arr == c).any())

    base_rr = np.where(f["rank"].notna() & (f["rank"] <= 25), 1.0 / f["rank"].fillna(1e9), 0.0)
    base, base_raw = objective(base_rr), objective(base_rr, raw_value)
    grid = []
    for t in P3_GRID:
        for sl in SLOT_GRID:
            rr = replay(f, p, t, parse_slots(sl))
            grid.append({"p3": t, "slots": sl, "objective": objective(rr), "change": objective(rr) - base,
                         "undiscounted": objective(rr, raw_value) - base_raw,
                         **{f"d_{c}": rr[cls_arr == c].mean() - base_rr[cls_arr == c].mean()
                            for c in value if (cls_arr == c).any()},
                         "opened": float((p >= t)[cls_arr != honest].mean())})  # fmt: skip
    g = pd.DataFrame(grid).sort_values("objective", ascending=False)
    print(f"\ninsertion policies (class 3 = {honest} at a {share:.2f} share, its simulated gain "
          f"divided by {discount:g}; C1 {SHARES['C1']}, C2 {SHARES['C2']}, their changes x "
          f"{cost_scale:g}), best first; "
          f"objective without insertion {base:.4f}; 'undiscounted' trusts the simulation as is:")  # fmt: skip
    print(g.head(12).round(4).to_string(index=False))
    if discount != 1 or cost_scale != 1:
        top_raw = g.sort_values("undiscounted", ascending=False).iloc[0]
        print(f"(trusting {honest} as is, the best would be {top_raw['slots']} at P3 >= "
              f"{top_raw['p3']}: {top_raw['undiscounted']:+.4f}, but {top_raw['change']:+.4f} if "
              f"class 3 is {discount:g}x harder and costs {cost_scale:g}x larger)")  # fmt: skip
    best = g.iloc[0]
    verdict = best["change"] > 0.002
    print("\nVERDICT (class 3): " + (
        f"insert at {best['slots']} when P3 >= {best['p3']}: {best['change']:+.4f} expected with "
        f"the class-3 gain divided by {discount:g} and costs x {cost_scale:g} "
        f"({best['undiscounted']:+.4f} undiscounted; "
        f"{honest} {best.get('d_' + honest, 0):+.3f} MRR, cost C1 {best.get('d_C1', 0):+.4f}, "
        f"C2 {best.get('d_C2', 0):+.4f}, C2h {best.get('d_C2h', 0):+.4f})" if verdict else
        f"no policy gains more than 0.002 ({best['change']:+.4f}) with the class-3 gain divided "
        f"by {discount:g} and costs x {cost_scale:g}: keep class 3 off"))  # fmt: skip
    report = {
        "harness": rows,
        "policies": g.head(30).to_dict("records"),
        "honest": honest,
        "share": share,
        "discount": discount,
        "cost_scale": cost_scale,
        "best": best.to_dict(),
        "verdict": bool(verdict),
    }
    report["ranker_used"] = bool(use_ranker)
    if write:
        rank_path = out_dir / RANK_FILE.name if out_dir else RANK_FILE
        if use_ranker:
            ranker.meta.update(classes=c3cls, train_classes=train_cls)
            ranker.save(rank_path)
        elif rank_path.exists():
            rank_path.unlink()  # a stale ranker would reorder what this policy was chosen on
            log(f"removed {rank_path} (the fallback order is the better one)")
        gate.meta.update(share=share, threshold=float(best["p3"]), slots=str(best["slots"]),
                         honest=honest, discount=discount, cost_scale=cost_scale)  # fmt: skip
        gate.save(out_dir / GATE_FILE.name if out_dir else None)
        log(f"wrote {'c3rank.json and ' if use_ranker else ''}c3gate.json; kernel setting: "
            f'SET += ["denovo_p3={best["p3"]}", "denovo_slots={best["slots"]}", '
            f'"denovo_order=c3"]')  # fmt: skip
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Class 3: ranker, gate, policy")
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser(
        "fit", help="train the C3 ranker and gate on validation runs, choose a policy"
    )
    f.add_argument("--run", type=Path, action="append", required=True,
                   help="casmi26-validate CSV with --denovo (C1, C2[, C2h], C3/C3h/C3R records)")  # fmt: skip
    f.add_argument("--features", type=Path, action="append", default=[],
                   help="the matching --save-c3 pickles")  # fmt: skip
    f.add_argument("--c3-share", type=float, default=0.4,
                   help="class 3's share of the hidden test (probes: ~0.40-0.45 in no database)")  # fmt: skip
    f.add_argument("--c3-discount", type=float, default=3.0,
                   help="divide the simulated class-3 gain by this before choosing the policy "
                   "(the leaderboard gave 0.34x the simulated gain); 1 = trust it as is")  # fmt: skip
    f.add_argument("--cost-scale", type=float, default=2.0,
                   help="multiply the C1/C2 changes by this (the leaderboard charged 1.95x the "
                   "simulated cost); 1 = trust it as is")  # fmt: skip
    f.add_argument("--out-dir", type=Path, default=None, help="default: the package")
    f.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    return fit(
        args.run,
        args.features,
        args.c3_share,
        args.out_dir,
        not args.no_write,
        log,
        args.c3_discount,
        args.cost_scale,
    )


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
