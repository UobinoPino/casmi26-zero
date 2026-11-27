"""Learned ranker (playbook section 12): a LightGBM LambdaRank model over every evidence channel.

The hand-weighted score in analog.score adds channels with fixed weights and forces library
matches above a threshold to the top. The playbook flags both as limits: forcing library hits cost
0.034 class-2 MRR in a public test (an 80% match to a hidden structure is usually an analog), and a
fixed sum cannot use relative evidence ("this candidate's fingerprint score is 2 sd above the rest
of the window"). The ranker learns the combination instead, from one group per simulated molecule:

  * features: every channel (library best/mean, analog scores at several depths and powers in both
    similarity modes, fingerprint-model log-likelihood, fragmentation, provenance, spectrum count,
    mass error) plus within-group transforms (z-score, rank, gap to the best) and group context
    (window size, best library match, best analog similarity);
  * rows: the class-1 and class-2 simulations of the validation molecules, weighted by what each
    class is worth on the leaderboard (about 0.16 and 0.27 per unit of MRR), because provenance
    features learn the class mix they are trained on;
  * honesty: 5-fold cross-validation by molecule gives out-of-fold MRR to compare with the
    hand-weighted score on the same molecules; the saved ranker is a bag of seeds fitted on all.

The ranker is tied to the channels it was trained with (retrain it after changing a model or the
tuned defaults). It is used when ranker.json sits next to this file. LightGBM is needed only to train it: the
trees are compiled to numpy arrays (Trees), so the submission runs without LightGBM.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

RANKER_FILE = Path(__file__).with_name("ranker.json")
MODES = ("max", "hybrid")
N_MAX = 800  # analogs the evidence must hold for the features below
ANALOG_SPECS = ((50, 1.0), (200, 1.0), (800, 1.0), (800, 3.0), (10, 0.0))  # (analogs, sim power)
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [1, 5, 25],
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "lambdarank_truncation_level": 30,
    "verbose": -1,
}


# ---- features -----------------------------------------------------------------------------------
def _analog(ev, mode: str, n: int, power: float, top3: bool = False) -> np.ndarray:
    rows = len(ev.table)
    sims = ev.sims.get(mode)
    if sims is None or len(sims) == 0 or rows == 0:
        return np.zeros(rows)
    n = min(n, len(sims))
    m = ev.tan[mode][:, :n].astype(np.float32) * (sims[:n] ** power).astype(np.float32)[None, :]
    cols = ev.self_col[mode]  # a training candidate's own spectrum is not its analog
    hit = np.flatnonzero((cols >= 0) & (cols < n))
    m[hit, cols[hit]] = 0.0
    if top3:
        return -np.sort(-m, axis=1)[:, :3].mean(axis=1) if n >= 3 else m.max(axis=1)
    return m.max(axis=1)


EXTRA_EVIDENCE = ("frag_mw", "frag_h0", "cx_ll", "cx_recall", "cx_expl", "cx_n",
                  "fx_expl", "fx_d1", "fx_disc", "fx_top", "fx_cost", "fx_pair", "fx_nfrag",
                  "fx_pars", "fx_pars_sq", "fx_pars_disc", "fx_pars_top", "fx_ncut",
                  "fl_expl", "fl_disc", "fl_prec", "fl_miss", "fl_cos", "iso_score")


def _within(x: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-score and gap to the best (both against the tier-0 window), and rank share."""
    ref = x[base] if base.any() else x
    ref = ref[np.isfinite(ref)]
    if len(ref) == 0:
        nan = np.full(len(x), np.nan)
        return nan, nan, nan
    sd = ref.std()
    z = (x - ref.mean()) / sd if sd > 0 else np.zeros(len(x))
    rank = _rank_desc(x)  # ties share their average rank (never the table's order)
    return z, rank / max(len(x) - 1, 1), x - ref.max()


FP_BLOCKS = (
    ("ecfp4", 0, 2048),
    ("ecfp6", 2048, 4096),
    ("rdkit", 4096, 6144),
    ("maccs", 6144, 6311),
)
MAX_MODELS = 3  # per-model fingerprint features fp_m0..fp_m2 (NaN when fewer models)
RRF_K = 60
PROP_NAMES = (
    "p_heavy", "p_rings", "p_arom", "p_fsp3", "p_n", "p_o", "p_s", "p_p", "p_hal", "p_pyranose",
    "p_charge",
)  # fmt: skip


@lru_cache(maxsize=400_000)
def formula(smiles) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


@lru_cache(maxsize=1)
def _pyranose():
    from rdkit import Chem

    return Chem.MolFromSmarts("[OX2;R]1[CX4;R][CX4;R][CX4;R][CX4;R][CX4;R]1")


@lru_cache(maxsize=400_000)
def props(smiles) -> tuple:
    """Candidate structure descriptors (a structural prior the ranker may or may not trust)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as d

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return (np.nan,) * len(PROP_NAMES)
    count = {}
    for atom in mol.GetAtoms():
        count[atom.GetSymbol()] = count.get(atom.GetSymbol(), 0) + 1
    return (
        mol.GetNumHeavyAtoms(),
        d.CalcNumRings(mol),
        d.CalcNumAromaticRings(mol),
        d.CalcFractionCSP3(mol),
        count.get("N", 0),
        count.get("O", 0),
        count.get("S", 0),
        count.get("P", 0),
        sum(count.get(x, 0) for x in ("F", "Cl", "Br", "I")),
        len(mol.GetSubstructMatches(_pyranose())),
        Chem.GetFormalCharge(mol),
    )


def _rank_desc(x: np.ndarray) -> np.ndarray:
    """0 for the largest value (NaN last); tied values share their average rank.

    Ties must not be broken by row order: in validation the table order can depend on where the
    answer was inserted, and a stable sort then hands the answer a better rank than its tied
    rivals (all database entries tie on the library score, for instance). v0.10-v0.15 did that."""
    v = np.asarray(x, np.float64)
    key = -np.where(np.isnan(v), -np.inf, v)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cut = np.flatnonzero(ks[1:] != ks[:-1]) + 1  # (inf == inf, unlike a difference)
    starts, ends = np.r_[0, cut], np.r_[cut, len(ks)]
    rank = np.empty(len(v))
    rank[order] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    return rank


def _best(x: np.ndarray, base: np.ndarray) -> int:
    """Row of the channel's top candidate (tier 0 first); -1 when several rows tie for the top
    (picking the first would let the table's order decide)."""
    v = np.nan_to_num(np.asarray(x, np.float64), nan=-np.inf)
    pool = np.where(base, v, -np.inf) if base.any() else v
    top = pool.max() if len(pool) else -np.inf
    hits = np.flatnonzero(pool == top)
    return int(hits[0]) if len(hits) == 1 and np.isfinite(top) else -1


def _fp_features(ev, n: int, base: np.ndarray, cols: dict) -> np.ndarray | None:
    """Several readings of the fingerprint prediction, and the candidate-candidate Tanimoto."""
    fpz, packed = getattr(ev, "fpz", None), getattr(ev, "bits", None)
    names = ["fp_blk_" + b for b, *_ in FP_BLOCKS] + [f"fp_m{m}" for m in range(MAX_MODELS)]
    names += ["fp_softtan", "fp_cos", "fp_llbit", "fp_miss_pred", "fp_miss_cand", "fp_on_bits"]
    if fpz is None or packed is None or n == 0:
        for name in names:
            cols[name] = np.full(n, np.nan)
        return None
    f = np.unpackbits(packed, axis=1).astype(np.float32)
    nb = min(f.shape[1], fpz.shape[1])
    f = f[:, :nb]
    z = np.nanmean(fpz[:, :nb], axis=0).astype(np.float32)
    z = np.nan_to_num(z)
    for name, a, b in FP_BLOCKS:
        cols["fp_blk_" + name] = f[:, a : min(b, nb)] @ z[a : min(b, nb)]
    for m in range(MAX_MODELS):
        ok = m < len(fpz) and np.isfinite(fpz[m]).all()
        cols[f"fp_m{m}"] = f @ np.nan_to_num(fpz[m, :nb]) if ok else np.full(n, np.nan)
    prob = 0.5 * (1.0 + np.tanh(0.5 * z))  # sigmoid without exp overflow
    inter = f @ prob
    on = f.sum(1)
    cols["fp_softtan"] = inter / np.maximum(on + prob.sum() - inter, 1e-9)
    cols["fp_cos"] = inter / np.maximum(np.sqrt(on) * np.linalg.norm(prob), 1e-9)
    cols["fp_llbit"] = (f @ z) / np.maximum(on, 1.0)
    cols["fp_miss_pred"] = prob.sum() - inter  # predicted bits the candidate lacks
    cols["fp_miss_cand"] = on - inter  # candidate bits the model did not predict
    cols["fp_on_bits"] = on
    inter_cc = f @ f.T
    return inter_cc / np.maximum(on[:, None] + on[None, :] - inter_cc, 1e-9)  # Tanimoto


def features(ev, params, ppm: float = 10.0) -> tuple[np.ndarray, list[str]]:
    """Feature matrix (candidates x features) for one molecule's evidence."""
    from casmi26.analog import fp_term, score

    t = ev.table
    n = len(t)
    lib = t["library"].to_numpy(np.float64)
    tier = t["tier"].to_numpy(np.float64)
    base = tier == 0
    cols: dict[str, np.ndarray] = {
        "library": lib,
        "lib_best": t["lib_best"].to_numpy(np.float64) if "lib_best" in t else lib,
        "lib_mean": t["lib_mean"].to_numpy(np.float64) if "lib_mean" in t else lib,
        "is_train": (t["struct"].to_numpy() >= 0).astype(np.float64),
        "log_spectra": np.log1p(t["n_spectra"].to_numpy(np.float64)),
        "tier": tier,
        "abs_err": np.abs(t["err_ppm"].to_numpy(np.float64)) / ppm,
        "frag": np.asarray(ev.frag, np.float64),
        "linear": score(ev, params, ppm).astype(np.float64),
    }
    fp = np.asarray(ev.fp, np.float64) if ev.fp is not None else np.full(n, np.nan)
    cols["fp"] = fp
    cols["fp_z"] = fp_term(fp, "z") if ev.fp is not None else np.full(n, np.nan)
    for mode in MODES:
        for a, pw in ANALOG_SPECS:
            cols[f"an_{mode}_{a}_{pw:g}"] = _analog(ev, mode, a, pw)
        cols[f"an_{mode}_top3"] = _analog(ev, mode, N_MAX, 1.0, top3=True)
    tan = _fp_features(ev, n, base, cols)
    extra = getattr(ev, "extra", None) or {}
    for name in EXTRA_EVIDENCE:  # connectivity: MetFrag-weighted fragments and the cleavage model
        value = extra.get(name)
        cols[name] = np.asarray(value, np.float64) if value is not None else np.full(n, np.nan)

    within = ("library", "linear", "an_max_800_1", "an_hybrid_800_1", "fp", "frag")
    within += ("fp_softtan", "fp_blk_ecfp4", "fp_blk_maccs", "fp_miss_pred", "fp_m0", "fp_m1")
    within += ("frag_mw", "cx_ll", "cx_recall", "cx_expl")
    within += ("fx_expl", "fx_disc", "fx_top", "fx_cost", "fx_pair", "fl_expl", "fl_disc",
               "fl_cos", "iso_score", "fx_pars", "fx_pars_disc", "fx_ncut")
    for name in within:
        z, rank, gap = _within(cols[name], base)
        cols[f"{name}_z"], cols[f"{name}_rank"], cols[f"{name}_gap"] = z, rank, gap

    # Fusion and agreement between channels (the multi-stage recommender tricks: reciprocal-rank
    # fusion of the generators, and similarity of each candidate to every channel's top pick).
    channels = ("library", "linear", "an_max_800_1", "an_hybrid_800_1", "fp", "frag", "fp_softtan")
    ranks = {c: _rank_desc(cols[c]) for c in channels}
    cols["rrf"] = sum(1.0 / (RRF_K + ranks[c]) for c in channels)
    cols["rrf_nolib"] = sum(1.0 / (RRF_K + ranks[c]) for c in channels if c != "library")
    cols["n_top5"] = sum((ranks[c] < 5).astype(np.float64) for c in channels)
    add_evidence_fusion(cols)
    add_nofp_fusion(cols)
    for c in ("fp", "linear", "an_max_800_1", "library"):
        top = _best(cols[c], base) if n else -1
        cols[f"tan_top_{c}"] = tan[:, top] if tan is not None and top >= 0 else np.full(n, np.nan)
    if tan is not None and np.isfinite(fp).any():
        w = np.exp(np.clip(np.nan_to_num(cols["fp_z"]), -10, 10))
        w = w / w.sum()
        cols["fp_support"] = tan @ w  # fingerprint probability mass on structural neighbours
        cols["tan_max_other"] = (
            np.max(np.where(np.eye(n, dtype=bool), -1.0, tan), axis=1) if n > 1 else np.zeros(n)
        )
    else:
        cols["fp_support"] = np.full(n, np.nan)
        cols["tan_max_other"] = np.full(n, np.nan)

    # Formula context: how crowded the candidate's formula is, and whether channels agree on it.
    forms = np.array([formula(s) or "" for s in t["smiles"]], dtype=object)
    _, inv, counts = np.unique(forms, return_inverse=True, return_counts=True)
    cols["f_count"] = np.log(counts[inv].astype(np.float64))
    for c in ("fp", "linear"):
        top = _best(cols[c], base) if n else -1
        cols[f"f_same_top_{c}"] = ((forms == forms[top]).astype(np.float64) if top >= 0
                                   else np.full(n, np.nan))  # fmt: skip
    fp_best_in_formula = np.full(len(counts), -np.inf)
    np.maximum.at(fp_best_in_formula, inv, np.nan_to_num(fp, nan=-np.inf))
    cols["f_fp_gap"] = np.where(np.isfinite(fp), fp - fp_best_in_formula[inv], np.nan)

    prop = np.array([props(s) for s in t["smiles"]], np.float64).reshape(n, len(PROP_NAMES))
    for k, name in enumerate(PROP_NAMES):
        cols[name] = prop[:, k]

    top_fp = np.sort(fp[np.isfinite(fp)])[::-1]
    group = {
        "g_log_n0": np.log1p(base.sum()),
        "g_lib_max": lib.max() if n else 0.0,
        "g_top_sim_max": ev.sims["max"][0] if len(ev.sims.get("max", [])) else 0.0,
        "g_top_sim_hybrid": ev.sims["hybrid"][0] if len(ev.sims.get("hybrid", [])) else 0.0,
        "g_fp_gap12": (top_fp[0] - top_fp[1]) / 80.0 if len(top_fp) > 1 else np.nan,
        "g_n_formulas": np.log(len(counts)) if n else 0.0,
        "g_n_train": np.log1p(cols["is_train"][base].sum()),
    }
    for name, value in group.items():
        cols[name] = np.full(n, value, np.float64)
    names = list(cols)
    return np.column_stack([cols[k] for k in names]).astype(np.float32), names


EVIDENCE_CHANNELS = ("library", "an_max_800_1", "an_hybrid_800_1", "fp", "frag", "fp_softtan")


def add_evidence_fusion(cols: dict) -> None:
    """Fusion over the spectral-evidence channels only (no hand-weighted score, which carries the
    provenance penalty and the mass term)."""
    ranks = {c: _rank_desc(np.asarray(cols[c], np.float64)) for c in EVIDENCE_CHANNELS}
    cols["rrf_ev"] = sum(1.0 / (RRF_K + ranks[c]) for c in EVIDENCE_CHANNELS)
    cols["rrf_ev_nolib"] = sum(
        1.0 / (RRF_K + ranks[c]) for c in EVIDENCE_CHANNELS if c != "library"
    )
    cols["n_top5_ev"] = sum((ranks[c] < 5).astype(np.float64) for c in EVIDENCE_CHANNELS)


# Channels that exist without the fingerprint model: the fusion a ranker trained without it can use.
NOFP_CHANNELS = ("library", "an_max_800_1", "an_hybrid_800_1", "frag")


def add_nofp_fusion(cols: dict) -> None:
    """Reciprocal-rank fusion and top-5 votes over the channels that need no fingerprint model."""
    ranks = {c: _rank_desc(np.asarray(cols[c], np.float64)) for c in NOFP_CHANNELS}
    cols["rrf_nf"] = sum(1.0 / (RRF_K + ranks[c]) for c in NOFP_CHANNELS)
    cols["rrf_nf_nolib"] = sum(1.0 / (RRF_K + ranks[c]) for c in NOFP_CHANNELS if c != "library")
    cols["n_top5_nf"] = sum((ranks[c] < 5).astype(np.float64) for c in NOFP_CHANNELS)


# Evidence-only features: what the spectra say about each candidate, and nothing about where the
# candidate comes from. The public notebook's ranker (0.335 on the board) excluded provenance for
# the same reason: every validation answer is a well-known molecule with public spectra, while a
# hidden class-2 answer has none, so provenance- and prior-like features learn a shortcut.
NOT_EVIDENCE = (
    "is_train", "log_spectra", "tier", "abs_err", "linear", "rrf", "rrf_nolib", "n_top5",
    "tan_top_linear", "tan_max_other", "fp_on_bits", "fp_miss_cand", "f_count",
    "f_same_top_linear", "g_n_formulas", "g_n_train",
)  # fmt: skip


def evidence_features(names: list[str]) -> list[str]:
    def excluded(n: str) -> bool:
        if n.startswith("p_"):
            return True
        base = n
        for suffix in ("_z", "_rank", "_gap"):
            if n.endswith(suffix) and n[: -len(suffix)] in names:
                base = n[: -len(suffix)]
        return base in NOT_EVIDENCE

    return [n for n in names if not excluded(n)]


def nofp_features(names: list[str]) -> list[str]:
    """Evidence features that exist without the fingerprint model (no fp_*, no candidate-candidate
    Tanimoto, no fusion over the fingerprint channels): what a ranker trained on simulations from
    libraries the fingerprint models were trained on may use."""
    fp_dependent = {"rrf_ev", "rrf_ev_nolib", "n_top5_ev", "f_fp_gap", "f_same_top_fp", "g_fp_gap12"}
    out = []
    for n in evidence_features(names):
        base = n
        for suffix in ("_z", "_rank", "_gap"):
            if n.endswith(suffix) and n[: -len(suffix)] in names:
                base = n[: -len(suffix)]
        if base == "fp" or base.startswith(("fp_", "tan_")) or base in fp_dependent:
            continue
        out.append(n)
    return out


def backfill(groups: list[dict], names: list[str]) -> list[str]:
    """Add features introduced after a feature file was saved (computed from its columns; on the
    saved one-row-per-structure groups, so ranks can differ slightly from the submission's)."""
    for marker, channels, adder in (("rrf_ev", EVIDENCE_CHANNELS, add_evidence_fusion),
                                    ("rrf_nf", NOFP_CHANNELS, add_nofp_fusion)):  # fmt: skip
        if marker in names or not all(c in names for c in channels):
            continue
        idx = {c: names.index(c) for c in channels}
        new = None
        for g in groups:
            cols = {c: g["X"][:, j].astype(np.float64) for c, j in idx.items()}
            adder(cols)
            new = [k for k in cols if k not in idx]
            g["X"] = np.column_stack([g["X"]] + [cols[k] for k in new]).astype(np.float32)
        names = names + (new or [])
    return names


FEATURE_GROUPS = {  # for the lab's analysis: prefix -> channel group
    "library": ("library", "lib_best", "lib_mean"),
    "provenance": ("is_train", "log_spectra"),
    "mass": ("tier", "abs_err"),
    "frag": ("frag",),
    "connectivity": ("cx_", "frag_mw", "frag_h0"),
    "fragtree": ("fx_",),
    "fraglearn": ("fl_",),
    "isorank": ("iso_",),
    "linear": ("linear",),
    "analog_max": ("an_max_",),
    "analog_hybrid": ("an_hybrid_",),
    "fp_core": ("fp", "fp_z", "fp_gap", "fp_rank"),
    "fp_views": ("fp_blk_", "fp_m", "fp_softtan", "fp_cos", "fp_llbit", "fp_miss_", "fp_on_bits", "fp_support"),
    "fusion": ("rrf", "n_top5", "tan_top_", "tan_max_other"),
    "formula": ("f_",),
    "structure": ("p_",),
    "group": ("g_",),
}  # fmt: skip


def feature_group(name: str) -> str:
    """The channel group a feature belongs to (longest matching prefix wins)."""
    best, length = "other", -1
    for group, prefixes in FEATURE_GROUPS.items():
        for prefix in prefixes:
            if (name == prefix or name.startswith(prefix)) and len(prefix) > length:
                best, length = group, len(prefix)
    return best


# ---- model --------------------------------------------------------------------------------------
def _pack(a: np.ndarray) -> dict:
    import base64
    import zlib

    a = np.ascontiguousarray(a)
    data = base64.b64encode(zlib.compress(a.tobytes(), 6)).decode("ascii")
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": data}


def _unpack(d: dict) -> np.ndarray:
    import base64
    import zlib

    raw = zlib.decompress(base64.b64decode(d["data"]))
    return np.frombuffer(raw, dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()


class Trees:
    """LightGBM trees compiled to flat numpy arrays: prediction without LightGBM.

    LightGBM needs no install on Kaggle this way, and its OpenMP threads cannot deadlock in the
    forked ranking workers. Splits follow LightGBM's numerical decision rule exactly: NaN is 0
    unless the split has a NaN default; a missing (NaN or zero) value takes the default side."""

    FIELDS = ("feature", "threshold", "left", "right", "default_left", "missing", "leaf", "value")

    def __init__(self, arrays: dict, roots: np.ndarray, n_models: int, depth: int):
        self.a = {k: np.asarray(arrays[k]) for k in self.FIELDS}
        self.a["threshold"] = self.a["threshold"].astype(np.float64)
        self.a["value"] = self.a["value"].astype(np.float64)
        self.a["leaf"] = self.a["leaf"].astype(bool)
        self.a["default_left"] = self.a["default_left"].astype(bool)
        self.roots = np.asarray(roots, np.int64)
        self.n_models = n_models
        self.depth = depth

    @classmethod
    def from_boosters(cls, boosters) -> Trees:
        cols = {k: [] for k in cls.FIELDS}
        roots, depth = [], 0

        def walk(node, level) -> int:
            nonlocal depth
            depth = max(depth, level)
            at = len(cols["leaf"])
            for k in cls.FIELDS:
                cols[k].append(0)
            if "leaf_value" in node:
                cols["leaf"][at], cols["value"][at] = 1, node["leaf_value"]
                return at
            if node.get("decision_type", "<=") != "<=":
                raise ValueError(f"unsupported split {node.get('decision_type')}")
            cols["feature"][at] = node["split_feature"]
            cols["threshold"][at] = node["threshold"]
            cols["default_left"][at] = int(bool(node.get("default_left", True)))
            cols["missing"][at] = {"None": 0, "Zero": 1, "NaN": 2}[node.get("missing_type", "None")]
            cols["left"][at] = walk(node["left_child"], level + 1)
            cols["right"][at] = walk(node["right_child"], level + 1)
            return at

        for b in boosters:
            for tree in b.dump_model()["tree_info"]:
                roots.append(walk(tree["tree_structure"], 0))
        return cls({k: np.array(v) for k, v in cols.items()}, np.array(roots), len(boosters), depth)

    def to_json(self) -> dict:
        """Arrays as zlib-compressed base64 (exact, and ~20x smaller than JSON number lists)."""
        return {
            "encoding": "zlib-b64",
            "arrays": {k: _pack(v) for k, v in self.a.items()},
            "roots": _pack(self.roots),
            "n_models": self.n_models,
            "depth": self.depth,
        }

    @classmethod
    def from_json(cls, data: dict) -> Trees:
        if data.get("encoding") == "zlib-b64":
            arrays = {k: _unpack(v) for k, v in data["arrays"].items()}
            return cls(arrays, _unpack(data["roots"]), data["n_models"], data["depth"])
        return cls(data["arrays"], data["roots"], data["n_models"], data["depth"])  # v0.8 lists

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Mean over models of the summed leaf values (the boosters' raw scores)."""
        a = self.a
        X = np.asarray(X, np.float32).astype(np.float64)
        n = len(X)
        if n == 0:
            return np.zeros(0)
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        rows = np.broadcast_to(np.arange(n)[:, None], node.shape)
        for _ in range(self.depth):
            inner = ~a["leaf"][node]
            if not inner.any():
                break
            nd, r = node[inner], rows[inner]
            v = X[r, a["feature"][nd]]
            missing = a["missing"][nd]
            nan = np.isnan(v)
            v = np.where(nan & (missing != 2), 0.0, v)
            default = ((missing == 1) & (np.abs(v) <= 1e-35)) | ((missing == 2) & nan)
            left = np.where(default, a["default_left"][nd], v <= a["threshold"][nd])
            node[inner] = np.where(left, a["left"][nd], a["right"][nd])
        return a["value"][node].sum(axis=1) / self.n_models


class Ranker:
    """Members (each a bag of boosters over a feature subset, stored as compiled trees). One member:
    its mean raw prediction. Several: each z-scored within the molecule, then a weighted mean.
    Optional two stages: only the top `stage2_k` candidates by the hand-weighted score are
    re-scored; the rest keep that order below them."""

    def __init__(self, members: list[dict], meta: dict, stage2_k: int | None = None):
        self.members = members  # dicts: trees (Trees), features (names), weight
        self.meta = meta
        self.stage2_k = stage2_k
        self.uses_fp = bool(meta.get("uses_fp", False))

    @property
    def scope(self) -> str:
        """ "all": the ranker orders every candidate. "database": it only reorders database
        entries among themselves, inside the slots the hand-weighted order gives them (training
        structures and the train/database interleaving stay exactly as hand-weighted)."""
        return self.meta.get("scope", "all")

    @property
    def n_models(self) -> int:
        return sum(m["trees"].n_models for m in self.members)

    @property
    def names(self) -> list[str]:
        return self.members[0]["features"] if self.members else []

    @classmethod
    def from_boosters(cls, boosters, names, meta, stage2_k=None) -> Ranker:
        member = {"trees": Trees.from_boosters(boosters), "features": list(names), "weight": 1.0}
        return cls([member], meta, stage2_k)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Ranker | None:
        path = Path(path or RANKER_FILE)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if "members" in data:
            members = [
                {
                    "trees": Trees.from_json(m["trees"]),
                    "features": m["features"],
                    "weight": m["weight"],
                }
                for m in data["members"]
            ]
        else:  # v0.8 format: one bag over every feature
            members = [
                {
                    "trees": Trees.from_json(data["trees"]),
                    "features": data["features"],
                    "weight": 1.0,
                }
            ]
        return cls(members, data.get("meta", {}), data.get("stage2_k"))

    def save(self, path: str | Path | None = None) -> None:
        data = {
            "meta": self.meta,
            "stage2_k": self.stage2_k,
            "members": [
                {"trees": m["trees"].to_json(), "features": m["features"], "weight": m["weight"]}
                for m in self.members
            ],
        }
        Path(path or RANKER_FILE).write_text(json.dumps(data))

    def predict(self, X: np.ndarray, names: list[str] | None = None, group: dict | None = None):
        """Scores for one molecule's candidates. X has the columns `names` (default: the first
        member's features, in order). `group` (tier, err, nspec, linear) enables stage two."""
        if len(X) == 0:
            return np.zeros(0)
        names = names or self.names
        where = {n: i for i, n in enumerate(names)}
        parts = []
        for m in self.members:
            cols = [where[f] for f in m["features"]]
            s = m["trees"].predict(X[:, cols])
            if len(self.members) > 1:
                sd = s.std()
                s = (s - s.mean()) / sd if sd > 0 else s * 0.0
            parts.append(m["weight"] * s)
        score = np.sum(parts, axis=0) / max(sum(m["weight"] for m in self.members), 1e-9)
        if self.stage2_k and group is not None:
            top = stage1_top(group, self.stage2_k)
            score = np.where(top, score + 1e6, group["linear"])
        return score


def slot_scores(g: dict, is_train: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Scores that reproduce the hand-weighted order's train/database slots, filling each pool's
    slots in the order of `inner` (g: tier, err, nspec, linear)."""
    base = np.lexsort((g["err"], -g["nspec"], -g["linear"], g["tier"]))
    out = np.empty(len(base))
    for pool in (True, False):
        slots = np.flatnonzero(is_train[base] == pool).astype(np.float64)
        idx = np.flatnonzero(is_train == pool)
        cols = (g["err"][idx], -g["nspec"][idx], -np.asarray(inner, np.float64)[idx],
                g["tier"][idx])  # fmt: skip
        order = np.lexsort(cols)
        if pool or not len(order):  # training rows: never the answer of a database-scope group
            out[idx[order]] = -slots
            continue
        keys = np.column_stack([np.asarray(c, np.float64)[order] for c in cols])
        new = np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)]
        tie = np.cumsum(new) - 1  # exact ties share their slots' mean (group_rr averages over
        size = np.bincount(tie)  # them); a shared value is nudged off the other pool's slots
        mean_slot = np.bincount(tie, slots) / size + 1e-6 * (size > 1)
        out[idx[order]] = -mean_slot[tie]
    return out


def database_scores(ranker: Ranker, X: np.ndarray, names: list[str], g: dict,
                    is_train: np.ndarray) -> np.ndarray:  # fmt: skip
    """Final scores for a database-scope ranker: hand-weighted slots, database entries reordered
    by the ranker."""
    inner = np.asarray(g["linear"], np.float64).copy()
    db = ~is_train
    if db.any():
        inner[db] = ranker.predict(X[db], names)
    return slot_scores(g, is_train, inner)


def _database_rows(g: dict, it: int) -> dict:
    db = g["X"][:, it] == 0
    return {k: (v[db] if isinstance(v, np.ndarray) and len(v) == len(db) else v)
            for k, v in g.items()}  # fmt: skip


def database_oof(groups: list[dict], names: list[str], spec: dict, folds: int = 5, seed: int = 0):
    """Out-of-fold scores of a database-scope ranker: trained on the database entries of the
    groups whose answer is a database entry (C2, C2h), applied in the hand-weighted slots."""
    it = names.index("is_train")
    fold = fold_of(groups, folds, seed)
    out: list = [None] * len(groups)
    for f in range(folds):
        train = [_database_rows(g, it) for g, k in zip(groups, fold) if k != f and g["cls"] != "C1"]
        if not any(t["y"].any() for t in train):
            raise ValueError("no database answers to train on: pass --database to casmi26-validate")
        cols = [names.index(x) for x in spec["features"]]
        trees = fit_trees(train, cols, spec.get("params", {}), spec.get("rounds", 300),
                          spec.get("seeds", 1))  # fmt: skip
        model = Ranker([{"trees": trees, "features": spec["features"], "weight": 1.0}], {})
        for i in np.flatnonzero(fold == f):
            g = groups[i]
            out[i] = database_scores(model, g["X"], names, g, g["X"][:, it] == 1)
    return out


def fit_database_ranker(groups, names, spec: dict, meta: dict, seeds: int = 5) -> Ranker:
    it = names.index("is_train")
    train = [_database_rows(g, it) for g in groups if g["cls"] != "C1"]
    cols = [names.index(x) for x in spec["features"]]
    trees = fit_trees(train, cols, spec.get("params", {}), spec.get("rounds", 300), seeds)
    return Ranker([{"trees": trees, "features": spec["features"], "weight": 1.0}],
                  {**meta, "scope": "database"})  # fmt: skip


def stage1_top(g: dict, k: int) -> np.ndarray:
    """Mask of the first k candidates in the hand-weighted order (tier first)."""
    idx = np.lexsort((g["err"], -g["nspec"], -g["linear"], g["tier"]))
    top = np.zeros(len(idx), bool)
    top[idx[:k]] = True
    return top


def fit_trees(groups: list[dict], cols, params: dict, rounds: int, seeds: int, stage2_k=None):
    """One bag of boosters (as Trees) on the given feature columns."""
    import lightgbm as lgb

    groups = [g for g in groups if g["y"].any()]
    if stage2_k:  # train where stage two operates: on each molecule's stage-one top k
        groups = [{**g, "_keep": stage1_top(g, stage2_k)} for g in groups]
        groups = [g for g in groups if g["y"][g["_keep"]].any()]
    take = (lambda g, a: a[g["_keep"]]) if stage2_k else (lambda g, a: a)
    X = np.vstack([take(g, g["X"])[:, cols] for g in groups])
    y = np.concatenate([take(g, g["y"]) for g in groups]).astype(np.float64)
    w = np.concatenate([np.full(len(take(g, g["y"])), g.get("weight", 1.0)) for g in groups])
    sizes = [len(take(g, g["y"])) for g in groups]
    boosters = []
    for seed in range(seeds):
        p = {**PARAMS, **params, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
        if p.get("objective") == "binary":
            p = {k: v for k, v in p.items() if not k.startswith(("lambdarank", "ndcg"))}
            p["metric"] = "binary_logloss"
        data = lgb.Dataset(X, y, weight=w, group=None if p.get("objective") == "binary" else sizes)
        boosters.append(lgb.train(p, data, num_boost_round=rounds))
    return Trees.from_boosters(boosters)


def fit(groups: list[dict], rounds: int = 300, seeds: int = 5, params: dict | None = None) -> list:
    """Boosters (one per seed) over all features (kept for the v0.8 interface)."""
    import lightgbm as lgb

    groups = [g for g in groups if g["y"].any()]
    X = np.vstack([g["X"] for g in groups])
    y = np.concatenate([g["y"] for g in groups]).astype(np.float64)
    w = np.concatenate([np.full(len(g["y"]), g.get("weight", 1.0)) for g in groups])
    sizes = [len(g["y"]) for g in groups]
    out = []
    for seed in range(seeds):
        p = {
            **PARAMS,
            **(params or {}),
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
        }
        out.append(lgb.train(p, lgb.Dataset(X, y, weight=w, group=sizes), num_boost_round=rounds))
    return out


def group_rr(scores: np.ndarray, g: dict, k: int = 25) -> float:
    """Reciprocal rank of the answer under the pipeline's ordering (tier first, then score),
    expected over a random order of exact ties.

    Breaking ties by row order would reward whatever put the answer early in the table (v0.15's
    collapse put it in row 0: a ranker with constant scores then "found" every answer)."""
    y = np.asarray(g["y"]).astype(bool)
    if not y.any():
        return 0.0
    cols = (np.asarray(g["err"], np.float64), -np.asarray(g["nspec"], np.float64),
            -np.nan_to_num(np.asarray(scores, np.float64), nan=-np.inf),
            np.asarray(g["tier"], np.float64))  # fmt: skip
    idx = np.lexsort(cols)
    keys = np.column_stack([c[idx] for c in cols])
    new = np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(idx)]
    ys = y[idx]
    for b, e in zip(starts, ends):
        m = int(ys[b:e].sum())
        if not m:
            continue
        t = e - b  # the first answer among t tied rows holding m answers, placed at random
        rr, p_rest = 0.0, 1.0
        for j in range(1, t - m + 2):  # P(first answer at tie position j)
            p = p_rest * m / (t - j + 1)
            if b + j <= k:
                rr += p / (b + j)
            p_rest *= 1.0 - m / (t - j + 1)
        return rr
    return 0.0


def fold_of(groups: list[dict], folds: int, seed: int) -> np.ndarray:
    """Fold per group, by molecule (all classes of one molecule share a fold)."""
    golds = np.array(sorted({g["gold"] for g in groups}))
    by_gold = dict(zip(golds, np.random.default_rng(seed).permutation(len(golds)) % folds))
    return np.array([by_gold[g["gold"]] for g in groups])


def oof_scores(groups: list[dict], names: list[str], spec: dict, folds: int = 5, seed: int = 0):
    """Out-of-fold candidate scores for every group under one ranker spec:
    {features: [...], params: {...}, rounds, seeds, stage2_k}."""
    cols = [names.index(f) for f in spec["features"]]
    fold = fold_of(groups, folds, seed)
    out: list = [None] * len(groups)
    for f in range(folds):
        train = [g for g, k in zip(groups, fold) if k != f]
        trees = fit_trees(
            train, cols, spec.get("params", {}), spec.get("rounds", 300), spec.get("seeds", 1),
            spec.get("stage2_k"),
        )  # fmt: skip
        model = Ranker([{"trees": trees, "features": spec["features"], "weight": 1.0}], {},
                       spec.get("stage2_k"))  # fmt: skip
        for i in np.flatnonzero(fold == f):
            out[i] = model.predict(groups[i]["X"], names, groups[i])
    return out


def class_mrr(groups: list[dict], scores: list) -> dict:
    out = {}
    for cls in sorted({g["cls"] for g in groups}):
        rr = [group_rr(s, g) for g, s in zip(groups, scores) if g["cls"] == cls]
        out[cls] = float(np.mean(rr)) if rr else 0.0
    return out


def objective(mrr: dict, weights: dict) -> float:
    return float(sum(w * mrr.get(c, 0.0) for c, w in weights.items()))


def collapse(X: np.ndarray, table, is_x: np.ndarray, linear: np.ndarray) -> dict:
    """One row per InChIKey first block (the answer's row if any, else the best library match),
    kept in the table's order (never the answer first: see group_rr)."""
    key = table["key14"].where(table["key14"].notna(), table["smiles"]).to_numpy(dtype=object)
    order = np.lexsort((-table["library"].to_numpy(), ~is_x))
    _, first = np.unique(key[order].astype(str), return_index=True)
    keep = np.sort(order[first])
    return {
        "X": X[keep],
        "y": is_x[keep].astype(np.int8),
        "tier": table["tier"].to_numpy()[keep],
        "err": np.abs(table["err_ppm"].to_numpy())[keep],
        "nspec": table["n_spectra"].to_numpy()[keep],
        "linear": linear[keep],
    }


def train_and_save(
    groups: list[dict],
    names: list[str],
    class_weights: dict,
    analog_params,
    uses_fp: bool,
    fp_models: str = "",
    folds: int = 5,
    rounds: int = 300,
    seeds: int = 5,
    path: str | Path | None = None,
    log=print,
) -> dict:
    """The default ranker (all features, LambdaRank): out-of-fold check, then fit and save."""
    for g in groups:
        g["weight"] = class_weights.get(g["cls"], 1.0)
    log(f"ranker: {len(groups)} groups, {len(names)} features; {folds}-fold check by molecule")
    spec = {"features": list(names), "params": {}, "rounds": rounds, "seeds": 3}
    ranker_mrr = class_mrr(groups, oof_scores(groups, names, spec, folds))
    linear_mrr = class_mrr(groups, [g["linear"] for g in groups])
    report = {c: {"n": sum(g["cls"] == c for g in groups), "ranker": ranker_mrr[c],
                  "linear": linear_mrr[c]} for c in ranker_mrr}  # fmt: skip
    for cls, r in report.items():
        log(
            f"  {cls}: out-of-fold ranker MRR {r['ranker']:.3f}  vs  hand-weighted {r['linear']:.3f}"
        )
    value = {c: class_weights.get(c, 0) for c in ranker_mrr}
    gain = sum(value[c] * (ranker_mrr[c] - linear_mrr[c]) for c in ranker_mrr)
    report["expected_lb_change"] = gain
    log(f"  expected leaderboard change (class weights {value}): {gain:+.4f}")
    if path is not None:
        meta = {"uses_fp": uses_fp, "fp_models": fp_models, "analog_params": asdict(analog_params),
                "class_weights": class_weights, "cv": report, "rounds": rounds}  # fmt: skip
        spec["seeds"] = seeds
        trees = fit_trees(groups, list(range(len(names))), {}, rounds, seeds)
        Ranker([{"trees": trees, "features": list(names), "weight": 1.0}], meta).save(path)
        log(f"wrote {path}")
    return report
