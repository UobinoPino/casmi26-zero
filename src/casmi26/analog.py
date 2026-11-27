"""Class 2: analog propagation, and the hybrid search that combines it with library search.

A molecule without reference spectra usually has structural relatives that do have them. Relatives
fragment into many of the same ions, some shifted by their mass difference, so matching the query
against every training structure's representative spectrum, both directly and shifted by the
precursor-mass difference, finds those relatives ("analogs"). Each candidate is then scored by
how closely it resembles the best analogs:

    analog(c) = max over the top-N analogs a of  sim(a)^p * Tanimoto(fp(c), fp(a))

The idea and first settings (N = 200, p = 3, +-200 Da, one representative per structure preferring
the test's instrument, then the richest spectrum) follow the public "Analog Propagation" notebook
(Apache-2.0). The comparison uses an inverted peak index: every representative peak is sorted by
m/z (direct matches) and by m/z minus the representative's mass (shifted matches), so a query
spectrum is compared with all ~275k representatives in milliseconds.

HybridSearch ranks the candidates in the mass window (training structures plus database entries,
e.g. COCONUT) by

    10 * library (if >= lib_threshold)             class-1 identifications first
    + analog score                                  relatives (optionally excluding the candidate)
    + lib_weight * library                          weaker direct evidence
    - unmatched_penalty * [training structure whose own spectra do not match]
    + frag_weight * fragmentation explain-score     in-silico fragmentation (fragments.py)
    + fp_weight * fingerprint-model score           spectrum -> fingerprint model (fpmodel.py)
    - mass_weight * |mass error| / ppm

All weights live in AnalogParams; `casmi26-validate --method hybrid --sweep` tunes them and can
write the result to hybrid_defaults.json, which the submission then uses.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.data import load_peaks
from casmi26.databases import Database
from casmi26.fpmodel import candidate_scores, predict_stacked
from casmi26.fragments import explained, explained_weighted, fragment_masses
from casmi26.library import LibrarySearch, Query, SearchParams
from casmi26.spectra import Spectra, _ranges, clean

DEFAULTS_FILE = Path(__file__).with_name("hybrid_defaults.json")
FP_BITS = 3 * 2048 + 167  # fingerprint(): ECFP4, ECFP6, RDKit path (2048 each) and MACCS keys


@dataclass
class AnalogParams:
    # analog retrieval
    window_da: float = 200.0  # analogs within +- this mass of the query
    mode: str = "max"  # "max": best of direct and shifted; "hybrid": both, peak by peak
    tol_da: float = 0.01  # the analog index keeps richer spectra than the library search
    noise: float = 0.005
    max_peaks: int = 128
    keep: int = 3000  # analogs cached per molecule before exclusions
    # scoring
    n_analogs: int = 200
    sim_power: float = 3.0
    agg: str = "max"  # "max" or "top3" (mean of the three best analog terms)
    exclude_self: bool = False  # a training candidate's own spectrum does not count as an analog
    lib_threshold: float = 0.6  # library similarity that counts as a class-1 identification
    lib_weight: float = 0.25
    unmatched_penalty: float = 0.0
    frag_weight: float = 0.0
    mass_weight: float = 0.0
    fp_weight: float = 0.0  # spectrum -> fingerprint model (only when a model is loaded)
    fp_norm: str = "z"  # "z": standardised within the molecule; "scaled": (f.z - best) / 80
    # large databases (PubChem): stage one keeps the db_keep database entries whose ECFP4 bits
    # best match the fingerprint model's prediction (0: keep all); PubChem-only entries can be
    # penalised against COCONUT and training structures
    db_keep: int = 0
    pubchem_penalty: float = 0.0
    # PubChem gate (--pubchem-gate, see casmi26.gate): PubChem-only entries get their own evidence
    # pass (stage one keeps gate_keep of them) and enter the list only when no library match
    # reaches gate_lib and the best of them beats our best f.z by more than gate_delta x 80; then
    # the best of them (ordered by gate_order: ranker, linear or fp) take the positions gate_slots
    gate_keep: int = 1000
    gate_lib: float = 0.5
    gate_delta: float = 0.5
    gate_slots: str = "2,4,6"
    gate_order: str = "ranker"
    # de novo (class 3, --denovo, see casmi26.denovo): candidates made by editing relatives
    # (denovo_analogs spectral analogs, denovo_parents structures per edit mass offset, the top
    # denovo_top of our list); stage one keeps denovo_keep; inserted like the gate's picks
    denovo_analogs: int = 20
    denovo_parents: int = 4
    denovo_top: int = 3
    denovo_keep: int = 200
    denovo_lib: float = 0.8
    denovo_delta: float = 0.0
    denovo_slots: str = "20,25"
    denovo_order: str = "linear"
    # deep fragmentation with isomer contrast (casmi26.fragtree, fx_* features for the ranker): the
    # fx_k candidates with the best fingerprint score (tier 0) are fragmented, 0 = off
    fx_k: int = 40
    fx_tol_da: float = 0.003
    fx_tol_ppm: float = 15.0
    # class 3 (casmi26.c3): the fingerprint-conditioned decoder (casmi26.fpgen) generates for the
    # fpgen_formulas best formulas of the window (beam fpgen_width + fpgen_samples samples, keeping
    # fpgen_keep); with denovo_p3 >= 0 the class-3 gate's P(class 3), calibrated to a
    # denovo_share class-3 share, opens the insertion instead of denovo_lib / denovo_delta; no
    # generation at all when a library match reaches denovo_skip_lib (a confident class 1)
    fpgen_formulas: int = 3
    fpgen_width: int = 48
    fpgen_samples: int = 48
    fpgen_keep: int = 100
    denovo_p3: float = -1.0
    denovo_share: float = 0.4
    denovo_skip_lib: float = 1.01

    @classmethod
    def from_defaults(cls, path: Path = DEFAULTS_FILE) -> AnalogParams:
        """Tuned values from hybrid_defaults.json when present, else the class defaults."""
        params = cls()
        if path.exists():
            known = {f.name for f in fields(cls)}
            for key, value in json.loads(path.read_text()).items():
                if key in known:
                    setattr(params, key, value)
        return params


def _xlog2x(x: np.ndarray) -> np.ndarray:
    return x * np.log2(x)


class AnalogIndex:
    """One representative spectrum per training structure, searchable directly and mass-shifted."""

    def __init__(self, rows, structs, masses, spectra: Spectra, tol_da: float):
        self.row = np.asarray(rows, np.int64)
        self.struct = np.asarray(structs, np.int64)
        self.mass = np.asarray(masses, np.float64)
        self.tol = tol_da
        lens = spectra.lengths()
        owner = np.repeat(np.arange(len(self.row), dtype=np.int32), lens)
        mz = spectra.mz.astype(np.float64)
        it = spectra.intensity.astype(np.float32)
        order = np.argsort(mz, kind="stable")
        self.d_key, self.d_int, self.d_own = mz[order], it[order], owner[order]
        shifted = mz - self.mass[owner]  # fragment m/z relative to the neutral precursor
        order = np.argsort(shifted, kind="stable")
        self.s_key, self.s_int, self.s_own = shifted[order], it[order], owner[order]

    def __len__(self) -> int:
        return len(self.row)

    @classmethod
    def build(
        cls,
        search: LibrarySearch,
        params: AnalogParams,
        prefer_instrument: str | None = None,
        log=print,
    ) -> AnalogIndex:
        meta, s = search.meta, search.structures
        valid = (s.row_struct >= 0) & np.isfinite(s.mass[np.maximum(s.row_struct, 0)])
        rows = np.flatnonzero(valid)
        match = np.zeros(len(rows), bool)
        if prefer_instrument and "instrument_type" in meta:
            codes, uniques = pd.factorize(meta["instrument_type"].iloc[rows])
            wanted = _norm(prefer_instrument)
            ok = np.array([_norm(u) == wanted for u in uniques] + [False])
            match = ok[codes]
        # Two candidate rows per structure, instrument-matched first; keep the richer one.
        pick = pd.DataFrame({"row": rows, "s": s.row_struct[rows], "m": match})
        pick = pick.sort_values(["s", "m", "row"], ascending=[True, False, True])
        pick = pick.groupby("s", sort=False).head(2)
        kwargs = {
            "tol_da": params.tol_da,
            "noise": params.noise,
            "max_peaks": params.max_peaks,
            "centroid": "merge",
        }
        spectra = load_peaks(
            search.path, pick["row"].to_numpy(), search.precursor[pick["row"]], kwargs
        )
        pick["n"] = spectra.lengths()
        pick["i"] = np.arange(len(pick))
        pick = pick[pick["n"] > 0].sort_values(["s", "m", "n"], ascending=[True, False, False])
        pick = pick.drop_duplicates("s")
        log(
            f"analog index: {len(pick):,} representatives, {int(pick['m'].sum()):,} on {prefer_instrument}"
        )
        chosen = spectra.subset(pick["i"].to_numpy())
        structs = pick["s"].to_numpy()
        return cls(pick["row"].to_numpy(), structs, s.mass[structs], chosen, params.tol_da)

    def _entries(self, keys, ints, owners, q_keys, q_int):
        lo = np.searchsorted(keys, q_keys - self.tol, "left")
        hi = np.searchsorted(keys, q_keys + self.tol, "right")
        idx = _ranges(lo, hi - lo)
        q = np.repeat(np.arange(len(q_keys)), hi - lo)
        a = q_int[q]
        b = ints[idx].astype(np.float64)
        return q, owners[idx], _xlog2x(a + b) - _xlog2x(a) - _xlog2x(b)

    def similarity(self, q_mz, q_int, q_mass: float, mode: str = "max") -> np.ndarray:
        """Entropy similarity to every representative, direct and mass-shifted.

        mode="max": the better of the two whole-spectrum similarities. mode="hybrid": each query
        peak counts once, through whichever match (direct or shifted) is stronger. The query must
        be cleaned with the index's tolerance (peaks >= 2 * tol apart)."""
        q_mz = np.asarray(q_mz, np.float64)
        q_int = np.asarray(q_int, np.float64)
        n = len(self.row)
        if len(q_mz) == 0:
            return np.zeros(n)
        dq, do, dg = self._entries(self.d_key, self.d_int, self.d_own, q_mz, q_int)
        sq, so, sg = self._entries(self.s_key, self.s_int, self.s_own, q_mz - q_mass, q_int)
        if mode == "hybrid":
            pair = np.concatenate([do, so]).astype(np.int64) * len(q_mz) + np.concatenate([dq, sq])
            gain = np.concatenate([dg, sg])
            order = np.lexsort((-gain, pair))
            first = np.ones(len(order), bool)
            first[1:] = pair[order][1:] != pair[order][:-1]
            best = order[first]
            sims = 0.5 * np.bincount(pair[best] // len(q_mz), weights=gain[best], minlength=n)
        else:
            direct = 0.5 * np.bincount(do, weights=dg, minlength=n)
            shifted = 0.5 * np.bincount(so, weights=sg, minlength=n)
            sims = np.maximum(direct, shifted)
        return np.clip(sims, 0.0, 1.0)


def _norm(x) -> str:
    return (
        str(x).lower().replace("-", "").replace(" ", "").replace("_", "") if x is not None else ""
    )


@lru_cache(maxsize=1)
def _generators():
    from rdkit.Chem import rdFingerprintGenerator

    return (
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
        rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
        rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
    )


@lru_cache(maxsize=400_000)
def ecfp4(smiles: str) -> np.ndarray | None:
    """The first block of `fingerprint` alone (ECFP4, 2048 bits), packed: 15x cheaper, for
    stage one over large database windows."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    try:
        return np.packbits(_generators()[0].GetFingerprintAsNumPy(mol).astype(bool))
    except Exception:  # noqa: BLE001
        return None


def stage_one(table: pd.DataFrame, z: np.ndarray | None, keep: int) -> pd.DataFrame:
    """Keep every training candidate and the `keep` database entries with the highest ECFP4
    part of the fingerprint-model score f . z (the answer is never protected: validation
    measures the recall of this cut)."""
    db = np.flatnonzero(table["struct"].to_numpy() < 0)
    if keep <= 0 or len(db) <= keep or z is None:
        return table
    fps = [ecfp4(s) for s in table["smiles"].to_numpy(dtype=object)[db]]
    ok = np.array([f is not None for f in fps], bool)
    bits = np.zeros((len(db), 2048), np.float32)
    if ok.any():
        bits[ok] = np.unpackbits(np.stack([f for f in fps if f is not None]), axis=1)
    n = min(2048, len(z))  # real models predict all 6,311 bits; tiny test models fewer
    s = bits[:, :n] @ np.asarray(z[:n], np.float32)
    s[~ok] = -np.inf
    top = db[np.argsort(-s, kind="stable")[:keep]]
    mask = table["struct"].to_numpy() >= 0
    mask[top] = True
    return table[mask].reset_index(drop=True)


@lru_cache(maxsize=300_000)
def fingerprint(smiles: str) -> np.ndarray | None:
    """ECFP4 + ECFP6 + RDKit path fingerprint + MACCS keys, as packed bits."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    gens = _generators()
    try:
        bits = np.concatenate(
            [
                gens[0].GetFingerprintAsNumPy(mol),
                gens[1].GetFingerprintAsNumPy(mol),
                gens[2].GetFingerprintAsNumPy(mol),
                np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8),
            ]
        ).astype(bool)
    except Exception:  # noqa: BLE001 - RDKit raises several exception types
        return None
    return np.packbits(bits)


def _fp_matrix(smiles) -> tuple[np.ndarray, np.ndarray]:
    fps = [fingerprint(s) if isinstance(s, str) else None for s in smiles]
    ok = np.array([f is not None for f in fps], bool)
    width = (FP_BITS + 7) // 8
    packed = np.zeros((len(fps), width), np.uint8)
    for i, f in enumerate(fps):
        if f is not None:
            packed[i] = f
    return np.unpackbits(packed, axis=1).astype(np.float32), ok


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)


@dataclass
class Evidence:
    """Everything the final score needs for one molecule, so weights can be re-tuned cheaply."""

    table: (
        pd.DataFrame
    )  # candidates: smiles, key14, struct, tier, library, n_spectra, err_ppm, is_x
    sims: dict  # mode -> analog similarities, best first
    tan: dict  # mode -> (candidates x analogs) Tanimoto, float16
    self_col: dict  # mode -> column of each training candidate's own analog, -1 if none
    frag: np.ndarray  # fragmentation explain-score per candidate (zeros if not computed)
    fp: np.ndarray | None = None  # fingerprint-model log-likelihood f . z (None without a model)
    fpz: np.ndarray | None = None  # per-model predicted logits (n_models, nbits)
    bits: np.ndarray | None = None  # candidates' packed fingerprints (for the ranker's features)
    extra: dict | None = None  # more fragmentation evidence (frag_mw, frag_h0, cx_* with a model)


def fp_term(fp: np.ndarray, norm: str) -> np.ndarray:
    """The fingerprint-model score on a scale that combines with the other terms."""
    if len(fp) == 0:
        return fp
    if norm == "scaled":
        return (fp - fp.max()) / 80.0
    sd = fp.std()
    return (fp - fp.mean()) / sd if sd > 0 else np.zeros_like(fp)


def score(ev: Evidence, p: AnalogParams, ppm: float = 10.0, parts: bool = False):
    """Final score per candidate (with parts=True: also the analog term alone)."""
    t = ev.table
    library = t["library"].to_numpy()
    n = min(p.n_analogs, len(ev.sims.get(p.mode, [])))
    analog = np.zeros(len(t))
    if n > 0 and len(t):
        m = ev.tan[p.mode][:, :n].astype(np.float32) * (ev.sims[p.mode][:n] ** p.sim_power)[None, :]
        if p.exclude_self:
            cols = ev.self_col[p.mode]
            rows = np.flatnonzero((cols >= 0) & (cols < n))
            m[rows, cols[rows]] = 0.0
        if p.agg == "top3" and n >= 3:
            analog = -np.sort(-m, axis=1)[:, :3].mean(axis=1)
        else:
            analog = m.max(axis=1)
    confident = np.where(library >= p.lib_threshold, library, 0.0)
    unmatched = (t["struct"].to_numpy() >= 0) & (library < p.lib_threshold)
    final = (
        10.0 * confident
        + analog
        + p.lib_weight * library
        - p.unmatched_penalty * unmatched
        + p.frag_weight * ev.frag
        - p.mass_weight * np.abs(t["err_ppm"].to_numpy()) / ppm
    )
    if p.fp_weight and ev.fp is not None:
        final = final + p.fp_weight * fp_term(ev.fp, p.fp_norm)
    if p.pubchem_penalty and "source" in t:
        final = final - p.pubchem_penalty * (t["source"].to_numpy(dtype=object) == "pubchem")
    return (final, analog) if parts else final


METRIC_HEAD = 60  # rows whose tautomer-canonical metric key is computed (5 ms each, cached)


def dedupe_metric(t: pd.DataFrame, head: int = METRIC_HEAD) -> pd.DataFrame:
    """Keep the first of each metric key among the top `head` rows. Tautomers of one structure
    have different InChIKeys but the same metric key (RDKit tautomer canonicalisation), so a
    second copy would only waste a slot. Adds the key as column "mkey"."""
    from casmi26.metric import metric_key

    raw = t["key14"].where(t["key14"].notna(), t["smiles"]).astype(str).to_numpy(dtype=object)
    mkey = raw.copy()
    for i, smiles in enumerate(t["smiles"].to_numpy(dtype=object)[:head]):
        mkey[i] = metric_key(str(smiles)) or raw[i]
    t = t.assign(mkey=mkey)
    return t[~t["mkey"].duplicated()].reset_index(drop=True)


def order(ev: Evidence, final: np.ndarray, analog: np.ndarray | None = None) -> pd.DataFrame:
    """Candidates by tier, then score; one row per InChIKey first block, and per metric key
    among the top rows."""
    t = ev.table.assign(score=final, frag=ev.frag)
    if analog is not None:
        t["analog"] = analog
    if ev.fp is not None:
        t["fp"] = ev.fp
    idx = np.lexsort(
        (
            t["err_ppm"].abs().to_numpy(),
            -t["n_spectra"].to_numpy(),
            -final,
            t["tier"].to_numpy(),
        )
    )
    t = t.iloc[idx]
    key = t["key14"].where(t["key14"].notna(), t["smiles"])
    return dedupe_metric(t[~key.duplicated()].reset_index(drop=True))


class HybridSearch(LibrarySearch):
    """Library search for class 1 plus analog propagation over training and database candidates."""

    def __init__(
        self,
        train_path: str | Path,
        params: SearchParams | None = None,
        analog: AnalogParams | None = None,
        database: Database | None = None,
        prefer_instrument: str | None = "timsTOF",
        log=print,
        fp_model=None,
        ranker=None,
        **kwargs,
    ):
        super().__init__(train_path, params, **kwargs)
        self.analog = analog or AnalogParams.from_defaults()
        self.database = database
        self.prefer_instrument = prefer_instrument
        self.log = log
        self.index: AnalogIndex | None = None
        self._analogs: dict = {}
        self.fp_model = fp_model  # fpmodel.FingerprintModel or None
        self.fp_logits: dict = {}  # molecule_id -> predicted logits
        self.ranker = ranker  # ranker.Ranker or None: learned scores instead of analog.score
        self.gate_database: Database | None = None  # PubChem, used only through the gate
        self.gate_insert = True  # False: leave our list alone, report the picks (table.attrs)
        self.denovo = False  # class-3 candidates by analog editing (casmi26.denovo)
        self.denovo_strict = False  # True: a class-3 error fails the molecule (diagnostics)
        self.cleavage = None  # cleavage.CleavageModel: connectivity features (cx_*) when set
        self.fragmodel = None  # fragmodel.FragModel: learned fragment probabilities (fl_*)
        self.isorank = None  # isorank.IsoRanker: isomer re-ranker score (iso_*)
        self.fx = False  # compute fragtree fx_* (set when a ranker or saved features need them)
        self.c3 = False  # class 3: score generated candidates with casmi26.c3 (order "c3", P3)
        self.fpgen = None  # fpgen.FpGenerator: the fingerprint-conditioned decoder
        self.fwdmodel = None  # fwdmodel.FwdModel: predicted spectra (fw_*)
        self.c3rank = None  # c3.C3Ranker
        self.c3gate = None  # c3.C3Gate

    def use_ranker(self, ranker) -> str:
        """Attach a learned ranker if its inputs are available; returns a note for the log."""
        if ranker is None:
            self.ranker = None
            return "no ranker: hand-weighted score"
        if ranker.uses_fp and self.fp_model is None:
            self.ranker = None
            return "ranker needs the fingerprint model, which is not loaded: hand-weighted score"
        needs_cx = any(f.startswith("cx_") for m in ranker.members for f in m["features"])
        if needs_cx and self.cleavage is None:
            from casmi26.cleavage import MODEL_FILE, CleavageModel

            self.cleavage = CleavageModel.load()
            if self.cleavage is None:
                self.ranker = None
                return f"ranker needs {MODEL_FILE.name}, which is missing: hand-weighted score"
        feats = {f for m in ranker.members for f in m["features"]}
        self.fx = self.fx or any(f.startswith(("fx_", "fl_", "iso_")) for f in feats)
        if any(f.startswith(("fl_", "iso_")) for f in feats) and self.fragmodel is None:
            from casmi26.fragmodel import MODEL_FILE as FL_FILE
            from casmi26.fragmodel import FragModel

            self.fragmodel = FragModel.load()
            if self.fragmodel is None:
                self.ranker = None
                return f"ranker needs {FL_FILE.name}, which is missing: hand-weighted score"
        if any(f.startswith("iso_") for f in feats) and self.isorank is None:
            from casmi26.isorank import MODEL_FILE as ISO_FILE
            from casmi26.isorank import IsoRanker

            self.isorank = IsoRanker.load()
            if self.isorank is None:
                self.ranker = None
                return f"ranker needs {ISO_FILE.name}, which is missing: hand-weighted score"
        self.ranker = ranker
        note = ""
        if ranker.uses_fp and self.fp_model is not None:
            from casmi26.fpmodel import describe

            trained_with, now = ranker.meta.get("fp_models", ""), describe(self.fp_model)
            if trained_with and trained_with != now:
                note = (
                    f"; WARNING trained with other fingerprint models ({trained_with}): retrain it"
                )
        cv = ranker.meta.get("cv", {})
        oof = ", ".join(f"{c} {v['ranker']:.3f}" for c, v in cv.items() if isinstance(v, dict))
        scope = ", database entries only" if ranker.scope == "database" else ""
        return f"learned ranker ({ranker.n_models} models{scope}; out-of-fold MRR {oof}){note}"

    def final_scores(self, ev: Evidence) -> tuple[np.ndarray, np.ndarray]:
        """(score per candidate, analog term): the learned ranker's if attached, else analog.score."""
        linear, analog = score(ev, self.analog, self.params.ppm, parts=True)
        if self.ranker is None:
            return linear, analog
        from casmi26.ranker import features

        X, names = features(ev, self.analog, self.params.ppm)
        t = ev.table
        group = {
            "tier": t["tier"].to_numpy(),
            "err": np.abs(t["err_ppm"].to_numpy()),
            "nspec": t["n_spectra"].to_numpy(),
            "linear": linear,
        }
        if self.ranker.scope == "database":
            from casmi26.ranker import database_scores

            is_train = t["struct"].to_numpy() >= 0
            return database_scores(self.ranker, X, names, group, is_train), analog
        return self.ranker.predict(X, names, group), analog

    def precompute_fp(self, queries, strict: bool = False) -> None:
        """Fingerprint-model logits for all queries at once (batched; before forking workers).
        If the batch fails, molecules are retried one by one and failures go without the model."""
        if self.fp_model is None:
            return
        todo = [q for q in queries if q.molecule_id not in self.fp_logits]
        if strict:
            self.fp_logits.update(
                predict_stacked(self.fp_model, todo, self.prefer_instrument, self.log)
            )
            return
        try:
            self.fp_logits.update(
                predict_stacked(self.fp_model, todo, self.prefer_instrument, self.log)
            )
            return
        except Exception as exc:  # noqa: BLE001
            self.log(f"fingerprint model failed on the batch ({exc!r}); retrying per molecule")
        failed = 0
        for q in todo:
            try:
                self.fp_logits.update(predict_stacked(self.fp_model, [q], self.prefer_instrument))
            except Exception:  # noqa: BLE001
                failed += 1
        self.log(f"fingerprint model: {failed} of {len(todo)} molecules without predictions")

    def _fp_stacked(self, query: Query):
        if self.fp_model is None:
            return None
        if query.molecule_id not in self.fp_logits:
            self.fp_logits.update(predict_stacked(self.fp_model, [query], self.prefer_instrument))
        return self.fp_logits.get(query.molecule_id)

    def _fp_z(self, query: Query) -> np.ndarray | None:
        """Predicted fingerprint logits averaged over the models, or None."""
        stacked = self._fp_stacked(query)
        if stacked is None or not np.isfinite(stacked).any():
            return None
        return np.nan_to_num(np.nanmean(stacked, axis=0))

    def _fp_scores(self, query: Query, bits: np.ndarray, ok: np.ndarray):
        """(f . z with z averaged over the models, per-model logits), or (None, None)."""
        stacked = self._fp_stacked(query)
        if stacked is None:
            return None, None
        z = self._fp_z(query)
        return (candidate_scores(bits, ok, z) if z is not None else None), stacked

    def prepare(self, items) -> None:
        super().prepare(items)
        if self.index is None:
            self.index = AnalogIndex.build(self, self.analog, self.prefer_instrument, self.log)

    def _database_window(self, query: Query) -> pd.DataFrame | None:
        if self.database is None:
            return None
        idx = self.database.window(query.mass, self.params.ppm)
        frame = {"smiles": self.database.smiles[idx], "mass": self.database.mass[idx]}
        if self.database.key14 is not None:
            frame["key14"] = self.database.key14[idx]
        if self.database.source is not None:
            frame["source"] = self.database.source[idx]
        return pd.DataFrame(frame)

    def _analog_spectra(self, query: Query) -> Spectra:
        a = self.analog
        if query.raw is None:  # already cleaned for the library search (peaks >= 0.04 Da apart)
            return query.spectra
        return clean(
            query.raw,
            query.precursor,
            tol_da=a.tol_da,
            noise=a.noise,
            max_peaks=a.max_peaks,
            centroid="merge",
        )

    def analogs(self, query: Query, mode: str) -> tuple[np.ndarray, np.ndarray]:
        """Best representatives for this molecule (max over its spectra), before exclusions."""
        key = (query.molecule_id, mode)
        if key not in self._analogs:
            if self.index is None:
                self.index = AnalogIndex.build(self, self.analog, self.prefer_instrument, self.log)
            idx = self.index
            spectra = self._analog_spectra(query)
            best = np.zeros(len(idx))
            for j in range(len(spectra)):
                np.maximum(best, idx.similarity(*spectra.peaks(j), query.mass, mode), out=best)
            best[np.abs(idx.mass - query.mass) > self.analog.window_da] = 0.0
            keep = min(self.analog.keep, len(best) - 1)
            top = np.argpartition(-best, keep)[: keep + 1] if keep > 0 else np.arange(len(best))
            top = top[np.argsort(-best[top], kind="stable")]
            top = top[best[top] > 0]
            self._analogs[key] = (top, best[top])
        return self._analogs[key]

    def _fragment_scores(self, query: Query, smiles, fp=None, tier=None) -> tuple[np.ndarray, dict]:
        """(MetFrag-lite explained share per candidate, more fragmentation evidence: frag_mw
        (MetFrag peak weights), frag_h0 (no hydrogen rearrangement), cx_* (cleavage model), fx_*
        (deep fragmentation with isomer contrast, on the fx_k candidates the fingerprint model
        likes best; NaN elsewhere))."""
        spectra = self._analog_spectra(query)
        peaks = [spectra.peaks(j) for j in range(len(spectra))]
        tol = self.analog.tol_da
        out = np.zeros(len(smiles))
        mw, h0 = np.zeros(len(smiles)), np.zeros(len(smiles))
        for i, s in enumerate(smiles):
            frag = fragment_masses(s) if isinstance(s, str) else np.zeros(0)
            pairs = list(zip(peaks, query.polarity))
            out[i] = max((explained(frag, mz, it, pol, tol) for (mz, it), pol in pairs), default=0.0)
            mw[i] = max((explained_weighted(frag, mz, it, pol, tol) for (mz, it), pol in pairs),
                        default=0.0)  # fmt: skip
            h0[i] = max((explained_weighted(frag, mz, it, pol, tol, 0.0, (0,))
                         for (mz, it), pol in pairs), default=0.0)  # fmt: skip
        extra = {"frag_mw": mw, "frag_h0": h0}
        if self.cleavage is not None:
            from casmi26.cleavage import scores as cleavage_scores

            extra.update(cleavage_scores(self.cleavage, list(smiles), peaks, query.polarity,
                                         query.adduct, tol, query.mass))  # fmt: skip
        if self.analog.fx_k > 0 and (self.fx or self.fragmodel is not None):
            extra.update(self._fx_scores(query, smiles, peaks, fp, tier))
        return out, extra

    def _fx_scores(self, query: Query, smiles, peaks, fp=None, tier=None) -> dict:
        """casmi26.fragtree scores over the query's fx_k best candidates (by f.z among tier 0,
        else the table's first rows): the isomer contrast is relative to that set."""
        from casmi26.fragtree import FX_NAMES, query_scores

        a = self.analog
        smiles = np.asarray(list(smiles), dtype=object)
        n = len(smiles)
        out = {k: np.full(n, np.nan) for k in FX_NAMES}
        if n == 0:
            return out
        pool = np.flatnonzero(tier == 0) if tier is not None else np.arange(n)
        if not len(pool):
            pool = np.arange(n)
        if fp is not None and np.isfinite(fp[pool]).any():
            pool = pool[np.argsort(-np.nan_to_num(fp[pool], nan=-np.inf), kind="stable")]
        pick = np.sort(pool[: a.fx_k])
        pre = query.precursor if query.precursor is not None else [None] * len(peaks)
        sc = query_scores(smiles[pick], peaks, query.polarity, query.adduct, pre,
                          a.fx_tol_da, a.fx_tol_ppm, self.fragmodel, query.ce)  # fmt: skip
        if self.isorank is not None:
            sc.update(self.isorank.scores(sc, smiles[pick]))
        for k, v in sc.items():
            out.setdefault(k, np.full(n, np.nan))[pick] = v
        return out

    def evidence(
        self,
        query: Query,
        hidden_rows=None,
        hidden_structs=None,
        extra=None,
        modes=None,
        n_max: int | None = None,
        fragments: bool | None = None,
    ) -> Evidence:
        a = self.analog
        if extra is None:
            extra = self._database_window(query)
        table = super().rank(query, hidden_rows, hidden_structs, extra, details=True)
        table = table.rename(columns={"score": "library"})
        train_keys = set(table.loc[table["struct"] >= 0, "key14"].dropna())
        duplicate = (table["struct"] < 0) & table["key14"].isin(
            train_keys
        )  # DB copy of a training row
        table = table[~duplicate | table["is_x"]].reset_index(drop=True)
        if a.db_keep:
            table = stage_one(table, self._fp_z(query), a.db_keep)

        if self.ranker is not None:  # the ranker's features need both modes and deep analog lists
            from casmi26.ranker import MODES, N_MAX

            modes = sorted(set(modes or []) | set(MODES) | {a.mode})
            n_max = max(n_max or 0, N_MAX, a.n_analogs)
            fragments = True
        modes = modes or [a.mode]
        n_max = max(n_max or a.n_analogs, 1)
        sims, tans, selfs = {}, {}, {}
        cand_fp, cand_ok = _fp_matrix(table["smiles"])
        for mode in modes:
            reps, s = self.analogs(query, mode)
            drop = np.zeros(len(reps), bool)
            if hidden_rows is not None and len(hidden_rows):
                drop |= np.isin(self.index.row[reps], hidden_rows)
            if hidden_structs is not None and len(hidden_structs):
                drop |= np.isin(self.index.struct[reps], hidden_structs)
            reps, s = reps[~drop][:n_max], s[~drop][:n_max]
            ana_fp, ana_ok = _fp_matrix(self.structures.smiles[self.index.struct[reps]])
            tan = tanimoto(cand_fp, ana_fp) if len(reps) else np.zeros((len(table), 0))
            tan[~cand_ok] = 0.0
            tan[:, ~ana_ok] = 0.0
            col_of = {int(st): j for j, st in reversed(list(enumerate(self.index.struct[reps])))}
            selfs[mode] = np.array([col_of.get(int(st), -1) for st in table["struct"]])
            sims[mode], tans[mode] = s, tan.astype(np.float16)
        fp, fpz = self._fp_scores(query, cand_fp, cand_ok)
        want_frag = a.frag_weight > 0 if fragments is None else fragments
        frag, extra = (self._fragment_scores(query, table["smiles"], fp, table["tier"].to_numpy())
                       if want_frag else (np.zeros(len(table)), {}))  # fmt: skip
        packed = np.packbits(cand_fp.astype(bool), axis=1)
        packed[~cand_ok] = 0
        return Evidence(table, sims, tans, selfs, frag, fp, fpz, packed, extra)

    def rank(self, query, hidden_rows=None, hidden_structs=None, extra=None, details=False):
        ev = self.evidence(query, hidden_rows, hidden_structs, extra)
        final, analog = self.final_scores(ev)
        table = order(ev, final, analog)
        if self.gate_database is not None:
            table, _ = self.gated(query, ev, table, hidden_rows, hidden_structs)
        if self.denovo:
            try:
                table, _ = self.denovo_gated(query, ev, table, hidden_rows, hidden_structs)
            except Exception:  # class 3 must never cost the class-1/2 list
                if self.denovo_strict:
                    raise
                import traceback

                table.attrs["denovo_error"] = traceback.format_exc(limit=4)
        if details:
            return table
        return table["smiles"].head(8 * self.params.k).tolist()

    # ---- PubChem gate (casmi26.gate) ----------------------------------------------------------
    def _gate_frame(self, query: Query) -> pd.DataFrame:
        db = self.gate_database
        idx = db.window(query.mass, self.params.ppm)
        frame = {"smiles": db.smiles[idx], "mass": db.mass[idx]}
        frame["key14"] = db.key14[idx] if db.key14 is not None else np.full(len(idx), None)
        return pd.DataFrame(frame)

    def gate_pass(self, query, ev: Evidence, table: pd.DataFrame, hidden_rows=None,
                  hidden_structs=None, frame: pd.DataFrame | None = None):  # fmt: skip
        """PubChem-only candidates: extra_pass over the gate database's window (validation
        passes its own frame, with is_x)."""
        if frame is None:
            frame = self._gate_frame(query)
        return self.extra_pass(query, ev, table, frame.assign(source="pubchem"),
                               self.analog.gate_keep, hidden_rows, hidden_structs)  # fmt: skip

    def denovo_pass(self, query, ev: Evidence, table: pd.DataFrame, hidden_rows=None,
                    hidden_structs=None, database=None, mark=None, avoid=None):  # fmt: skip
        """Generated (class-3) candidates: casmi26.denovo.generate, then extra_pass (orders fp,
        linear, ranker) and, with self.c3, casmi26.c3 (order "c3", stats "qf" and "p3"). `mark`
        (validation): a function frame -> is_x flags; `avoid`: see denovo.generate."""
        from casmi26.denovo import generate

        a = self.analog
        lib_max = float(ev.table["library"].max()) if len(ev.table) else 0.0
        if lib_max >= a.denovo_skip_lib:  # a confident library match: nothing to generate
            return None, {"lib_max": lib_max, "gap": np.nan, "n": 0, "generated": 0,
                          "generated_x": False, "frame": None}  # fmt: skip
        frame = generate(self, query, table, hidden_structs, database=database, avoid=avoid)
        n_generated = len(frame)
        if mark is not None and len(frame):
            frame = frame.assign(is_x=mark(frame))
        generated_x = bool(frame["is_x"].any()) if "is_x" in frame and len(frame) else False
        ranked, stats = self.extra_pass(query, ev, table, frame.assign(source="denovo"),
                                        a.denovo_keep, hidden_rows, hidden_structs)  # fmt: skip
        stats.update(generated=n_generated, generated_x=generated_x, frame=frame)
        if self.c3:
            from casmi26.c3 import pool_features

            scored, qf = pool_features(self, query, ev, table, frame)
            ranked = dict(ranked or {})
            ranked["c3"] = scored
            stats.update(qf=qf, scored=scored, n_c3=len(scored))
            if self.c3gate is not None:
                stats["p3"] = self.c3gate.p3(qf, a.denovo_share)
        return ranked, stats

    def extra_pass(self, query, ev: Evidence, table: pd.DataFrame, frame: pd.DataFrame,
                   keep: int, hidden_rows=None, hidden_structs=None):  # fmt: skip
        """({order: extra candidates in that order} or None, statistics) for candidates from
        outside our list (PubChem-only entries, generated structures): the ones already among
        our candidates (key14) are dropped, stage one keeps `keep` by ECFP4 f.z, then they get
        their own evidence pass. `ev`/`table`: our evidence and ordered list."""
        from casmi26.gate import FP_SCALE
        from casmi26.metric import metric_key

        a, ppm = self.analog, self.params.ppm
        lib = ev.table["library"].to_numpy(np.float64)
        stats = {"lib_max": float(lib.max()) if len(lib) else 0.0, "gap": np.nan, "n": 0}
        z = self._fp_z(query)
        if z is None or ev.fp is None or frame is None or not len(frame):
            return None, stats
        known = set(ev.table["key14"].dropna())  # training structures and our database entries
        frame = frame[~frame["key14"].isin(known).to_numpy(bool)]
        if not len(frame):
            return None, stats
        cut = stage_one(frame.assign(struct=-1), z, keep).drop(columns="struct")
        pev = self.evidence(query, hidden_rows, hidden_structs, cut)
        t = pev.table
        pc = (t["struct"].to_numpy() < 0) & (t["tier"].to_numpy() == 0)
        if not pc.any() or pev.fp is None:
            return None, stats
        own = ev.table["tier"].to_numpy() == 0
        best_own = np.nanmax(ev.fp[own]) if own.any() else -np.inf
        stats["gap"] = float((np.nanmax(pev.fp[pc]) - best_own) / FP_SCALE)
        stats["n"] = int(pc.sum())
        scores = {"fp": pev.fp[pc], "linear": score(pev, a, ppm)[pc]}
        if self.ranker is not None:
            from casmi26.ranker import features

            X, names = features(pev, a, ppm)
            scores["ranker"] = self.ranker.predict(X[pc], names)
        head = set(table["mkey"].head(METRIC_HEAD)) if "mkey" in table else set()
        rows = t[pc].reset_index(drop=True)
        ranked = {}
        for name, sc in scores.items():
            r = rows.iloc[np.argsort(-np.nan_to_num(sc, nan=-np.inf), kind="stable")]
            r = r[~r["key14"].where(r["key14"].notna(), r["smiles"]).duplicated()].head(20)
            mkey = [metric_key(str(x)) or str(k) for x, k in zip(r["smiles"], r["key14"])]
            r = r.assign(mkey=mkey)
            ranked[name] = r[~r["mkey"].isin(head) & ~r["mkey"].duplicated()].reset_index(drop=True)
        return ranked, stats

    def _insert(self, table: pd.DataFrame, ranked, stats: dict, lib: float, delta: float,
                slots: str, order_name: str, insert: bool, attr: str):  # fmt: skip
        """Our list with the best extra candidates at `slots` if the conditions hold (or, with
        insert=False, the list unchanged and the picks in table.attrs[attr])."""
        from casmi26.gate import insert_rows, parse_slots

        stats["open"] = bool(ranked is not None and stats["lib_max"] < lib and stats["gap"] > delta)
        if not stats["open"]:
            return table, stats
        picks = ranked.get(order_name)
        if picks is None:
            picks = ranked.get("ranker", ranked["linear"])
        slot_list = parse_slots(slots)
        if not insert:
            out = table.copy()
            out.attrs[attr] = picks["smiles"].head(len(slot_list)).tolist()
            out.attrs[attr + "_slots"] = slots
            return out, stats
        out = insert_rows(table, picks, slot_list)
        return out, stats

    def gated(self, query, ev: Evidence, table: pd.DataFrame, hidden_rows=None,
              hidden_structs=None, frame: pd.DataFrame | None = None):  # fmt: skip
        """(our list, with PubChem-only candidates inserted if the gate opens; statistics)."""
        a = self.analog
        ranked, stats = self.gate_pass(query, ev, table, hidden_rows, hidden_structs, frame)
        out, stats = self._insert(table, ranked, stats, a.gate_lib, a.gate_delta, a.gate_slots,
                                  a.gate_order, self.gate_insert, "gate_picks")  # fmt: skip
        if stats["open"]:
            out.attrs["gated"] = True
        return out, stats

    def denovo_gated(self, query, ev: Evidence, table: pd.DataFrame, hidden_rows=None,
                     hidden_structs=None):  # fmt: skip
        """(our list, with generated candidates inserted if the conditions hold; statistics)."""
        a = self.analog
        ranked, stats = self.denovo_pass(query, ev, table, hidden_rows, hidden_structs)
        lib, delta = a.denovo_lib, a.denovo_delta
        if a.denovo_p3 >= 0:  # the class-3 gate decides (casmi26.c3)
            is_open = stats.get("p3") is not None and stats["p3"] >= a.denovo_p3
            lib, delta = (np.inf, -np.inf) if is_open else (-np.inf, np.inf)
            stats["gap"] = 0.0 if not np.isfinite(stats.get("gap", np.nan)) else stats["gap"]
        if ranked is not None and a.denovo_order not in ranked:
            ranked = None  # the order asked for was not computed: no insertion
        out, stats = self._insert(table, ranked, stats, lib, delta, a.denovo_slots,
                                  a.denovo_order, self.gate_insert, "denovo_picks")  # fmt: skip
        if stats["open"]:
            out.attrs["denovo"] = True
        if stats.get("p3") is not None:  # logged per run: how often the test looks like class 3
            out.attrs["p3"] = float(stats["p3"])
        return out, stats


# ---- parallel ranking (fork: workers share the index and caches read-only) -------------------
_WORKER: dict = {}


def safe_rank(search: LibrarySearch, query: Query) -> tuple[pd.DataFrame | None, str, str | None]:
    """(ranked table, how, error): the full pipeline, else the hand-weighted score, else library
    search alone, so one failing molecule cannot push the whole submission onto a fallback."""
    import traceback

    try:
        return search.rank(query, details=True), "full", None
    except Exception:  # noqa: BLE001
        error = traceback.format_exc()
    ranker = getattr(search, "ranker", None)
    if ranker is not None:
        try:
            search.ranker = None
            return search.rank(query, details=True), "hand-weighted", error
        except Exception:  # noqa: BLE001, S110 - the first error is the one worth reporting
            pass
        finally:
            search.ranker = ranker
    try:
        return LibrarySearch.rank(search, query, details=True), "library only", error
    except Exception:  # noqa: BLE001
        return None, "none", error


POOLS = ("all", "train", "database", "pubchem")


def restrict_pool(table: pd.DataFrame, pool: str) -> pd.DataFrame:
    """Keep training structures only ("train"), database-only entries ("database"), or entries
    only PubChem lists ("pubchem"): the leaderboard probes that split the score by where the
    answers come from."""
    if pool == "all" or "struct" not in table:
        return table
    if pool == "pubchem":
        keep = table["source"].to_numpy(dtype=object) == "pubchem" if "source" in table else None
        return table[keep].reset_index(drop=True) if keep is not None else table.iloc[:0]
    keep = table["struct"].to_numpy() >= 0
    return table[keep if pool == "train" else ~keep].reset_index(drop=True)


DENOVO_ERROR = "DE NOVO "  # prefix: a class-3 error, the molecule's own list kept


def _rank_one(i: int):
    search, queries = _WORKER["search"], _WORKER["queries"]
    if _WORKER.get("strict"):
        table, how, error = search.rank(queries[i], details=True), "full", None
    else:
        table, how, error = safe_rank(search, queries[i])
    if table is None:
        return [], [], how, error, [], None
    if table.attrs.get("gated"):
        how += " + PubChem gate open"
    if table.attrs.get("denovo"):
        how += " + de novo"
    if table.attrs.get("denovo_error"):
        how += " (de novo error)"
        error = error or DENOVO_ERROR + table.attrs["denovo_error"]
    picks = [(p, table.attrs["gate_picks_slots"], "pubchem") for p in
             table.attrs.get("gate_picks", [])]  # fmt: skip
    picks += [(p, table.attrs["denovo_picks_slots"], "denovo") for p in
              table.attrs.get("denovo_picks", [])]  # fmt: skip
    p3 = table.attrs.get("p3")
    table = restrict_pool(table, _WORKER.get("pool", "all"))
    table = table.head(3 * search.params.k)
    keys = table["mkey"] if "mkey" in table else table["key14"]
    return table["smiles"].tolist(), keys.tolist(), how, error, picks, p3


def p3_summary(p3, threshold: float | None = None) -> str:
    """One line on the class-3 gate's P3 over a run (None where it was not computed)."""
    v = np.array([x for x in p3 if x is not None], float)
    if not len(v):
        return ""
    q = np.quantile(v, [0.1, 0.5, 0.9])
    text = (f"class-3 gate: P3 on {len(v)} of {len(p3)} molecules; median {q[1]:.2f} (10-90% "
            f"{q[0]:.2f}-{q[2]:.2f}); mean {v.mean():.2f} (expected class-3 share); "
            + ", ".join(f">= {t:g}: {(v >= t).mean():.0%}" for t in (0.2, 0.3, 0.5, 0.7)))  # fmt: skip
    if threshold is not None and threshold >= 0:
        text += f"; opened (>= {threshold:g}) {(v >= threshold).sum()}"
    return text


def rank_all(
    search: LibrarySearch,
    queries: list[Query],
    workers: int | None = None,
    log=print,
    strict: bool = False,
    pool: str = "all",
    extras: dict | None = None,
):
    """(SMILES, keys) per query, in order, using all CPU cores when possible. Logs how many
    molecules needed a per-molecule fallback (strict=True: raise instead). extras (a dict) gets
    "gate_picks": the PubChem gate's picks per query when the search does not insert them.

    pool: "all", or "train" / "database" to submit only that provenance (leaderboard probes).
    """
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, not {pool!r}")
    workers = min(workers or os.cpu_count() or 1, max(len(queries), 1))
    _WORKER.update(search=search, queries=queries, strict=strict, pool=pool)
    if hasattr(search, "denovo_strict"):
        search.denovo_strict = strict
    results = None
    if workers > 1 and "fork" in mp.get_all_start_methods():
        try:
            results = _pool_map(_rank_one, len(queries), workers, log)
        except Exception as exc:
            if strict:
                raise
            log(f"parallel ranking failed ({exc!r}); continuing in one process")
    if results is None:
        results = [_rank_one(i) for i in range(len(queries))]
    counts = pd.Series([r[2] for r in results]).value_counts().to_dict()
    log(f"ranking: {counts}")
    errors = [r[3] for r in results if r[3] and not r[3].startswith(DENOVO_ERROR)]
    if errors:
        log(f"{len(errors)} molecules fell back; first error:\n{errors[0]}")
    dn_errors = [r[3] for r in results if r[3] and r[3].startswith(DENOVO_ERROR)]
    if dn_errors:
        log(f"{len(dn_errors)} molecules without class 3 (their lists kept); first de novo error:"
            f"\n{dn_errors[0][len(DENOVO_ERROR):]}")  # fmt: skip
    a = getattr(search, "analog", None)
    line = p3_summary([r[5] for r in results], getattr(a, "denovo_p3", None))
    if line:
        log(line)
    if pool != "all":
        log(f"pool restricted to {pool} candidates")
    if extras is not None:
        extras["picks"] = [r[4] for r in results]  # (SMILES, slots, source) per query
    return [(r[0], r[1]) for r in results]


BLAS_THREAD_SETTERS = (  # numpy's bundled OpenBLAS (scipy-openblas), plain OpenBLAS, MKL, OpenMP
    "scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
    "openblas_set_num_threads64_", "openblas_set_num_threads", "MKL_Set_Num_Threads",
    "omp_set_num_threads",
)  # fmt: skip


def single_thread_blas() -> str:
    """Limit this process's BLAS / OpenMP thread pools to one thread; returns what was set.
    Forked workers inherit the parent's pools: 16 processes x 16 OpenBLAS threads made the
    decoder's many small matrix products 10x slower (all threads spinning on 16 cores)."""
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"  # libraries loaded from now on
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
        return "threadpoolctl"
    except Exception:  # noqa: BLE001, S110 - not installed: the loaded libraries directly
        pass
    import ctypes

    try:
        with open("/proc/self/maps") as fh:
            paths = {line.split()[-1] for line in fh
                     if ".so" in line and any(k in line.lower() for k in ("blas", "mkl", "omp"))}  # fmt: skip
    except OSError:
        return "none"
    done = []
    for path in sorted(paths):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for name in BLAS_THREAD_SETTERS:
            fn = getattr(lib, name, None)
            if fn is not None:
                try:
                    fn(1)
                    done.append(name)
                except Exception:  # noqa: BLE001, S110 - best effort
                    pass
    return ",".join(done) or "none"


def _pool_map(func, n: int, workers: int, log=print, every: int = 100) -> list:
    """func(0..n-1) in forked workers (children inherit the parent's loaded data read-only),
    each with single-threaded BLAS (see single_thread_blas)."""
    import multiprocessing as mp
    import warnings

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork after pyarrow started threads
        with mp.get_context("fork").Pool(workers, initializer=single_thread_blas) as pool:
            for i, res in enumerate(pool.imap(func, range(n), chunksize=2)):
                out.append(res)
                if (i + 1) % every == 0:
                    log(f"{i + 1}/{n} molecules done")
    return out


def params_record(p: AnalogParams) -> dict:
    return asdict(p)
