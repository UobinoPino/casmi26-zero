"""Spectral library search: rank the training structures in each molecule's mass window by how well
their reference spectra match the molecule's spectra (weighted spectral entropy similarity).

This only finds molecules that have spectra in the training libraries (class 1); it is the first
channel of the full pipeline and the reference the later channels must beat.

    uv run casmi26-library --data data --out outputs/submission.csv
    uv run casmi26-library --no-spectra        # popularity baseline, for comparison
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import paths, submission
from casmi26.data import (
    TEST,
    TRAIN,
    TRAIN_META,
    _map_values,
    ce_of,
    load_meta,
    load_peaks,
    load_queries,
    neutral_masses,
    normalise_adduct,
    polarity,
    unknown_adducts,
)
from casmi26.spectra import Spectra, entropy_similarity
from casmi26.structures import Structures


@dataclass
class SearchParams:
    ppm: float = 10.0  # candidate window around the neutral mass
    widen: float = 5.0  # widen the window by this factor when it holds fewer than k structures
    k: int = 25
    tol_da: float = 0.02  # fragment m/z matching tolerance
    max_peaks: int = 100
    noise: float = 0.01
    alpha: float = 0.5  # score = alpha * best + (1 - alpha) * mean over the molecule's spectra
    other_adduct: float = 1.0  # weight on references measured as a different adduct
    use_spectra: bool = True

    def clean_kwargs(self) -> dict:
        return {"tol_da": self.tol_da, "max_peaks": self.max_peaks, "noise": self.noise}


@dataclass
class Query:
    molecule_id: object
    mass: float  # neutral mass, median over the molecule's spectra
    spectra: Spectra  # cleaned
    polarity: np.ndarray  # per spectrum: +1 / -1 / 0 unknown
    adduct: np.ndarray  # per spectrum, normalised strings
    raw: Spectra | None = None  # uncleaned peaks, for channels that clean differently
    precursor: np.ndarray | None = None  # per spectrum
    ce: np.ndarray | None = None  # collision energy per spectrum (NaN if unknown)


def make_queries(
    meta: pd.DataFrame, spectra: Spectra, id_col: str = "molecule_id", raw: Spectra | None = None
) -> list[Query]:
    """Group cleaned spectra (and optionally the raw ones) into one Query per molecule."""
    masses, known = neutral_masses(meta)
    pol = polarity(meta)
    adducts = _map_values(meta["adduct"], normalise_adduct)
    precursor = meta["precursor_mz"].to_numpy(dtype=np.float64)
    ce = ce_of(meta)
    groups = meta.groupby(id_col, sort=False, observed=True).indices
    out = []
    for molecule_id, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        use = idx[known[idx]] if known[idx].any() else idx  # spectra with a known adduct first
        mass = masses[use][np.isfinite(masses[use])]
        mass = float(np.median(mass)) if len(mass) else float("nan")
        out.append(
            Query(
                molecule_id,
                mass,
                spectra.subset(idx),
                pol[idx],
                adducts[idx],
                raw.subset(idx) if raw is not None else None,
                precursor[idx],
                ce[idx],
            )
        )
    return out


class LibrarySearch:
    def __init__(
        self,
        train_path: str | Path,
        params: SearchParams | None = None,
        meta: pd.DataFrame | None = None,
        structures: Structures | None = None,
    ):
        self.path = Path(train_path)
        self.params = params or SearchParams()
        self.meta = load_meta(self.path, TRAIN_META) if meta is None else meta
        self.structures = structures or Structures.from_meta(self.meta)
        self.row_polarity = polarity(self.meta)
        self.row_adduct = _map_values(self.meta["adduct"], normalise_adduct)
        self.precursor = self.meta["precursor_mz"].to_numpy(dtype=np.float64)
        self.loaded_rows = np.zeros(0, dtype=np.int64)  # sorted training rows held in self.refs
        self.refs = Spectra.empty()  # their cleaned spectra
        self._cleaned_with = self.params.clean_kwargs()

    # ---- candidates -------------------------------------------------------------------------
    def candidates(self, mass: float, hidden_structs=None) -> tuple[np.ndarray, np.ndarray]:
        """(structure ids, tier). Tier 0: within ppm. Tier 1: within widen * ppm, only when tier 0
        has fewer than k structures. Tier 2: nearest masses, up to 3k candidates in total."""
        p, s = self.params, self.structures
        hidden = (
            np.zeros(0, np.int64)
            if hidden_structs is None
            else np.asarray(hidden_structs, np.int64)
        )
        tier0 = s.window(mass, p.ppm)
        tier0 = tier0[~np.isin(tier0, hidden)]
        ids, tiers = [tier0], [np.zeros(len(tier0), np.int8)]
        if len(tier0) < p.k:
            tier1 = s.window(mass, p.ppm * p.widen)
            tier1 = tier1[~np.isin(tier1, np.concatenate([tier0, hidden]))]
            ids.append(tier1)
            tiers.append(np.ones(len(tier1), np.int8))
        total = sum(len(i) for i in ids)
        if total < 3 * p.k:
            near = s.nearest(mass, 3 * p.k + total + len(hidden))
            near = near[~np.isin(near, np.concatenate([*ids, hidden]))][: 3 * p.k - total]
            ids.append(near)
            tiers.append(np.full(len(near), 2, np.int8))
        return np.concatenate(ids).astype(np.int64), np.concatenate(tiers)

    # ---- reference spectra ------------------------------------------------------------------
    def prepare(self, items) -> None:
        """Load and clean, in one pass over train.parquet, the references of every candidate that
        tiers 0-1 can hold for these molecules. `items`: masses, or (mass, hidden_structs) pairs."""
        if not self.params.use_spectra:
            return
        ids = []
        for item in items:
            mass, hidden = item if isinstance(item, tuple) else (item, None)
            cand, tier = self.candidates(mass, hidden)
            ids.append(cand[tier < 2])
        if ids:
            self._ensure_loaded(self.structures.rows_of(np.unique(np.concatenate(ids))))

    def _ensure_loaded(self, rows: np.ndarray) -> None:
        if self.params.clean_kwargs() != self._cleaned_with:  # cleaning settings changed: reload
            self.loaded_rows, self.refs = np.zeros(0, dtype=np.int64), Spectra.empty()
            self._cleaned_with = self.params.clean_kwargs()
        new = np.setdiff1d(np.asarray(rows, np.int64), self.loaded_rows)
        if len(new) == 0:
            return
        spectra = load_peaks(self.path, new, self.precursor[new], self.params.clean_kwargs())
        rows_all = np.concatenate([self.loaded_rows, new])
        order = np.argsort(rows_all, kind="stable")
        self.refs = Spectra.concat([self.refs, spectra]).subset(order)
        self.loaded_rows = rows_all[order]

    # ---- scoring ----------------------------------------------------------------------------
    def spectral_scores(self, query: Query, ids: np.ndarray, hidden_rows=None, parts=False):
        """Per candidate: alpha * best + (1 - alpha) * mean over the query spectra of the best
        similarity to any of the candidate's references (same polarity; other adducts weighted).
        With parts=True: (that score, the best alone, the mean alone)."""
        p = self.params
        scores = np.zeros(len(ids))
        informative = np.flatnonzero(query.spectra.lengths() > 0)
        if not p.use_spectra or len(ids) == 0 or len(informative) == 0:
            return (scores, scores.copy(), scores.copy()) if parts else scores
        s = self.structures
        rows = s.rows_of(ids)
        owner = np.repeat(np.arange(len(ids)), s.n_spectra[ids])
        if hidden_rows is not None and len(hidden_rows):
            keep = ~np.isin(rows, hidden_rows)
            rows, owner = rows[keep], owner[keep]
        if len(rows) == 0:
            return (scores, scores.copy(), scores.copy()) if parts else scores
        self._ensure_loaded(rows)
        refs = self.refs.subset(np.searchsorted(self.loaded_rows, rows))
        ref_pol, ref_adduct = self.row_polarity[rows], self.row_adduct[rows]

        best = np.zeros((len(informative), len(ids)))
        comparable = np.zeros((len(informative), len(ids)), dtype=bool)
        for j, q in enumerate(informative):
            sims = entropy_similarity(*query.spectra.peaks(q), refs, p.tol_da)
            q_pol = query.polarity[q]
            usable = (ref_pol == q_pol) | (ref_pol == 0) | (q_pol == 0)
            sims = np.where(usable, sims, 0.0)
            if p.other_adduct != 1.0:
                sims = np.where(ref_adduct == query.adduct[q], sims, p.other_adduct * sims)
            np.maximum.at(best[j], owner, sims)
            comparable[j, owner[usable]] = True
        # The mean runs over the query spectra the candidate has same-polarity references for,
        # so a structure measured in one polarity only is not penalised for the other.
        mean = best.sum(axis=0) / np.maximum(comparable.sum(axis=0), 1)
        combined = p.alpha * best.max(axis=0) + (1 - p.alpha) * mean
        return (combined, best.max(axis=0), mean) if parts else combined

    def rank(
        self,
        query: Query,
        hidden_rows=None,
        hidden_structs=None,
        extra: pd.DataFrame | None = None,
        details: bool = False,
    ):
        """Ranked SMILES for one molecule (up to 8k; submission.rank_list trims and dedupes).

        hidden_rows / hidden_structs remove training spectra / structures (validation scenarios).
        extra: spectrum-less candidates with columns smiles, mass and optionally key14 and is_x
        (database entries; is_x marks the answer in validation runs).
        Order: tier, spectral score, spectrum count (popularity), mass error.
        With details=True, returns the ranked candidates as a DataFrame instead.
        """
        p, s = self.params, self.structures
        ids, tier = self.candidates(query.mass, hidden_structs)
        score, lib_best, lib_mean = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
        scored = tier < 2
        score[scored], lib_best[scored], lib_mean[scored] = self.spectral_scores(
            query, ids[scored], hidden_rows, parts=True
        )

        n_spec = s.n_spectra[ids].copy()
        if hidden_rows is not None and len(hidden_rows):
            owners, counts = np.unique(
                s.row_struct[np.asarray(hidden_rows, np.int64)], return_counts=True
            )
            pos = np.searchsorted(owners, ids)
            hit = (pos < len(owners)) & (owners[np.minimum(pos, len(owners) - 1)] == ids)
            n_spec[hit] -= counts[pos[hit]]

        table = pd.DataFrame(
            {
                "smiles": s.smiles[ids],
                "key14": s.key14[ids],
                "struct": ids,
                "tier": tier,
                "score": score,
                "lib_best": lib_best,
                "lib_mean": lib_mean,
                "n_spectra": n_spec,
                "mass": s.mass[ids],
                "is_x": False,
                "source": "train",
            }
        )
        if extra is not None and len(extra):
            err = np.abs(extra["mass"].to_numpy(np.float64) - query.mass) / query.mass * 1e6
            n = len(extra)
            table = pd.concat(
                [
                    table,
                    pd.DataFrame(
                        {
                            "smiles": extra["smiles"].to_numpy(dtype=object),
                            "key14": extra["key14"].to_numpy(dtype=object)
                            if "key14" in extra
                            else np.full(n, None, dtype=object),
                            "struct": -1,
                            "tier": np.where(
                                err <= p.ppm, 0, np.where(err <= p.ppm * p.widen, 1, 2)
                            ),
                            "score": 0.0,
                            "lib_best": 0.0,
                            "lib_mean": 0.0,
                            "n_spectra": 0,
                            "mass": extra["mass"].to_numpy(np.float64),
                            "is_x": extra["is_x"].to_numpy(bool)
                            if "is_x" in extra
                            else np.zeros(n, bool),
                            "source": extra["source"].to_numpy(dtype=object)
                            if "source" in extra
                            else np.full(n, "database", dtype=object),
                        }
                    ),
                ],
                ignore_index=True,
            )
        table["err_ppm"] = (table["mass"] - query.mass) / query.mass * 1e6
        order = np.lexsort(
            (
                table["err_ppm"].abs().to_numpy(),
                -table["n_spectra"].to_numpy(),
                -table["score"].to_numpy(),
                table["tier"].to_numpy(),
            )
        )
        table = table.iloc[order].reset_index(drop=True)
        if details:
            return table
        return table["smiles"].head(8 * p.k).tolist()


def ranker_origin(ranker) -> str:
    """How the ranker was chosen (v0.16+ rankers were scored on shuffled rows; older ones on
    feature files whose ties favoured the answer, and their rank features were computed
    differently)."""
    if ranker is None:
        return "no ranker file"
    how = ranker.meta.get("evaluation")
    return (f"lab: {how}" if how else "WARNING: ranker from before v0.16 (tie leak): retrain it "
            "with casmi26-lab --scope database --write")  # fmt: skip


def apply_overrides(params, items: list[str]) -> None:
    """Set dataclass fields from NAME=VALUE strings, converting to each field's current type."""
    for item in items:
        name, _, value = item.partition("=")
        if not hasattr(params, name):
            raise SystemExit(f"unknown parameter {name!r}")
        current = getattr(params, name)
        if isinstance(current, bool):
            value = value.lower() in ("1", "true", "yes")
        elif isinstance(current, (int, float)):
            value = type(current)(float(value)) if isinstance(current, int) else float(value)
        setattr(params, name, value)


def log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Spectral library search for CASMI 2026")
    parser.add_argument("--data", type=Path, default=None, help="folder with train/test parquet")
    parser.add_argument("--out", type=Path, default=None, help="submission.csv path")
    parser.add_argument("--ppm", type=float, default=SearchParams.ppm)
    parser.add_argument(
        "--tol", type=float, default=SearchParams.tol_da, help="fragment tolerance (Da)"
    )
    parser.add_argument("--alpha", type=float, default=SearchParams.alpha)
    parser.add_argument("--other-adduct", type=float, default=SearchParams.other_adduct)
    parser.add_argument("--no-spectra", action="store_true", help="popularity baseline")
    parser.add_argument(
        "--database",
        type=Path,
        action="append",
        default=[],
        help="structure database (coconut.parquet); repeat to add pubchem_smiles.parquet, which "
        "is read only around the test's masses",
    )
    parser.add_argument(
        "--pubchem-gate",
        type=Path,
        default=None,
        help="pubchem_smiles.parquet used only through the gate (casmi26.gate): our list stays "
        "as it is unless the gate opens",
    )
    parser.add_argument(
        "--denovo",
        action="store_true",
        help="class 3: generate candidates by editing relatives (casmi26.denovo) and insert the "
        "best at denovo_slots when the conditions hold",
    )
    parser.add_argument(
        "--fpgen",
        type=Path,
        default=None,
        help="with --denovo: the fingerprint-conditioned decoder (casmi26-fpgen, fpgen.npz) adds "
        "its structures to the generated candidates",
    )
    parser.add_argument(
        "--fwdmodel",
        type=Path,
        default=None,
        help="with --denovo: forward model (default: the package's fwdmodel.json when present)",
    )
    parser.add_argument("--c3rank", type=Path, default=None,
                        help="with --denovo: C3 ranker (default: the package's c3rank.json)")  # fmt: skip
    parser.add_argument("--c3gate", type=Path, default=None,
                        help="with --denovo: class-3 gate (default: the package's c3gate.json)")  # fmt: skip
    parser.add_argument("--no-c3", action="store_true",
                        help="with --denovo: the older insertion only (no casmi26.c3 scoring)")  # fmt: skip
    parser.add_argument(
        "--picks",
        "--gate-picks",
        dest="picks",
        type=Path,
        default=None,
        help="with --pubchem-gate / --denovo: leave our list as it is and write their picks here "
        "(molecule_id, smiles, slots, source) for casmi26-fuse --insert (after fusion)",
    )
    parser.add_argument(
        "--analog", action="store_true", help="analog propagation even without --database"
    )
    parser.add_argument("--no-analog", action="store_true", help="skip analog propagation")
    parser.add_argument(
        "--no-ranker", action="store_true", help="ignore ranker.json (hand-weighted score)"
    )
    parser.add_argument(
        "--ranker",
        type=Path,
        default=None,
        help="ranker file instead of the package's ranker.json (e.g. ranker_mix.json; a bare "
        "file name is looked up next to ranker.json)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail on any error instead of falling back per molecule (diagnostics)",
    )
    parser.add_argument(
        "--fp-model",
        type=Path,
        action="append",
        default=[],
        help="spectrum -> fingerprint model (.npz); repeat to average several models",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override an AnalogParams value (repeatable), e.g. --set n_analogs=400",
    )
    parser.add_argument(
        "--pool",
        default="all",
        choices=("all", "train", "database", "pubchem"),
        help="leaderboard probe: submit only training structures, only database entries, or only "
        "entries that PubChem alone lists",
    )
    parser.add_argument("--workers", type=int, default=None, help="default: all CPU cores")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="rank only the first N molecules (smoke test); the others get a placeholder",
    )
    args = parser.parse_args(argv)

    start = time.time()
    data = args.data or paths.data_dir()
    out = args.out or paths.output_dir() / "submission.csv"
    params = SearchParams(
        ppm=args.ppm,
        tol_da=args.tol,
        alpha=args.alpha,
        other_adduct=args.other_adduct,
        use_spectra=not args.no_spectra,
    )
    log(f"data: {data}; params: {asdict(params)}", start)

    meta, spectra, raw = load_queries(Path(data) / TEST, params.clean_kwargs())
    queries = make_queries(meta, spectra, raw=raw)
    ids = [q.molecule_id for q in queries]
    log(f"test: {len(meta):,} spectra, {len(queries):,} molecules", start)
    if args.limit is not None:
        queries = queries[: args.limit]
        log(f"smoke test: ranking only {len(queries)} molecules", start)
    unknown = unknown_adducts(meta)
    if unknown:
        log(f"WARNING unknown adducts, masses taken from the other spectra: {unknown}", start)

    if not args.database and not args.analog and not args.fp_model:
        search = LibrarySearch(Path(data) / TRAIN, params)
    else:
        from casmi26.analog import AnalogParams, HybridSearch
        from casmi26.databases import open_databases

        database = open_databases(
            args.database, masses=[q.mass for q in queries], ppm=1.5 * params.ppm,
            log=lambda m: log(m, start),
        )  # fmt: skip
        if database is not None and len(args.database) > 1:
            log(f"databases combined: {len(database.mass):,} structures", start)
        analog = AnalogParams.from_defaults()
        apply_overrides(analog, args.set)
        log(f"analog params: {asdict(analog)}", start)
        from casmi26.fpmodel import describe, load_models

        fp_model = load_models(args.fp_model)
        if fp_model is not None:
            names = ", ".join(map(str, args.fp_model))
            log(f"fingerprint model: {names} ({describe(fp_model)})", start)
        instruments = meta["instrument_type"].dropna() if "instrument_type" in meta else []
        prefer = str(instruments.mode().iloc[0]) if len(instruments) else "timsTOF"
        search = HybridSearch(
            Path(data) / TRAIN,
            params,
            analog,
            database,
            prefer_instrument=prefer,
            log=lambda m: log(m, start),
            fp_model=fp_model,
        )
        if args.pubchem_gate is not None:
            search.gate_database = open_databases(
                [args.pubchem_gate], masses=[q.mass for q in queries], ppm=1.5 * params.ppm,
                log=lambda m: log(m, start),
            )  # fmt: skip
            a = search.analog
            log(f"PubChem gate: library < {a.gate_lib}, f.z gap > {a.gate_delta}, slots "
                f"{a.gate_slots}, order {a.gate_order}, stage one {a.gate_keep}", start)  # fmt: skip
        search.gate_insert = args.picks is None
        if args.denovo:
            search.denovo = True
            a = search.analog
            log(f"de novo: {a.denovo_analogs} analogs, {a.denovo_parents} parents per edit mass, "
                f"top {a.denovo_top}; library < {a.denovo_lib}, f.z gap > {a.denovo_delta}, "
                f"slots {a.denovo_slots}, order {a.denovo_order}", start)  # fmt: skip
            if not args.no_c3:
                from casmi26.c3 import GATE_FILE, RANK_FILE, attach
                from casmi26.fwdmodel import MODEL_FILE as FWD_FILE

                def pick(given, default):
                    return given if given is not None else (default if default.exists() else None)

                c3_paths = (args.fpgen, pick(args.fwdmodel, FWD_FILE), pick(args.c3rank, RANK_FILE),
                            pick(args.c3gate, GATE_FILE))  # fmt: skip
                if any(x is not None for x in c3_paths) or a.denovo_order == "c3":
                    log(attach(search, *c3_paths), start)
                    if a.denovo_p3 >= 0:
                        log(f"class-3 gate: insert the c3 order's best at {a.denovo_slots} when "
                            f"P3 >= {a.denovo_p3} (share {a.denovo_share})"
                            + ("" if search.c3gate is not None else
                               " -- MISSING c3gate.json: no insertion"), start)  # fmt: skip
        if args.no_analog:
            search.analog.n_analogs = 0
            search.analog.keep = 0
        elif args.ranker is not None:  # asked for explicitly: no silent fallback
            from casmi26.ranker import RANKER_FILE, Ranker

            path = args.ranker
            if not path.exists() and path.parent == Path("."):
                path = RANKER_FILE.with_name(path.name)
            ranker = Ranker.load(path)
            if ranker is None:
                raise FileNotFoundError(path)
            note = search.use_ranker(ranker)
            if search.ranker is None:
                raise RuntimeError(f"{path}: {note}")
            mix = ranker.meta.get("mix")
            if mix:
                note += (f"; blend: shipped ranker x{mix['best']['w']:.2f} + "
                         f"{mix['best']['variant']} (lab gain {mix['gain']:+.4f})")  # fmt: skip
            log(f"ranker file {path}: {note}; {ranker_origin(ranker)}", start)
        elif not args.no_ranker:
            try:
                from casmi26.ranker import Ranker

                ranker = Ranker.load()
                log(f"{search.use_ranker(ranker)}; {ranker_origin(ranker)}", start)
            except Exception as exc:  # noqa: BLE001 - e.g. LightGBM missing: hand-weighted score
                log(f"ranker unavailable ({exc!r}): hand-weighted score", start)
    log(f"train: {len(search.meta):,} spectra, {len(search.structures):,} structures", start)
    search.prepare([q.mass for q in queries])
    log(f"references loaded: {len(search.loaded_rows):,} spectra", start)

    from casmi26.analog import HybridSearch, rank_all

    if isinstance(search, HybridSearch):
        search.precompute_fp(queries, strict=args.strict)
    extras: dict = {}
    results = rank_all(
        search,
        queries,
        args.workers,
        log=lambda m: log(m, start),
        strict=args.strict,
        pool=args.pool,
        extras=extras,
    )
    if args.picks is not None:
        rows = []
        for q, picks in zip(queries, extras.get("picks", [[]] * len(queries))):
            for source in ("pubchem", "denovo"):  # PubChem first: its slots are the earlier ones
                mine = [(smi, slots) for smi, slots, src in picks if src == source]
                if mine:
                    rows.append((q.molecule_id, ";".join(m[0] for m in mine), mine[0][1], source))
        table = pd.DataFrame(rows, columns=["molecule_id", "smiles", "slots", "source"])
        args.picks.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.picks, index=False)
        counts = table["source"].value_counts().to_dict()
        log(f"wrote {args.picks}: picks per source {counts or 'none'}", start)
    ranked = {q.molecule_id: smiles for q, (smiles, _) in zip(queries, results)}
    keys = {q.molecule_id: key for q, (_, key) in zip(queries, results)}
    log("ranked all molecules", start)
    sub = submission.build(ranked, ids, keys=keys)
    submission.validate(sub, ids)
    submission.write(sub, out)
    log(f"wrote {out} ({len(sub)} molecules)", start)
    return out


def cli() -> None:
    """Console-script entry point (a non-None return value would become the exit status)."""
    main()


if __name__ == "__main__":
    cli()
