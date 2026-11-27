"""Local validation: simulate the hidden test's three novelty classes on training molecules measured
the way the test was (enveda-np-examples: same instrument and processing pipeline).

For each gold molecule X, queried with its own spectra from the query library (--lib):
  C1  X has public spectra: hide X's spectra from the query library (with --strict, from both
      Enveda libraries, leaving only other instruments). Skipped if no reference remains.
  C2  X is only in a structure database: hide every spectrum of X and drop X from the training
      structures. X is then reachable only through --database:
        none    (default) no database, X is unreachable: what a pipeline without one scores;
        FILE    a structure database (CSV or parquet with smiles and mass or formula columns):
                its entries near the query mass become spectrum-less candidates, and X is added
                to them if the file lacks it;
        oracle  X alone comes back as a spectrum-less candidate, with no database decoys. This
                is an upper bound, not a benchmark: use a real FILE to measure a database channel.
  C2h X is only in a structure database AND its close relatives lost their spectra too: every
      training structure with fingerprint Tanimoto >= --hard-tanimoto to X is hidden from the
      library and the analog index (its database entry, if any, stays). Hidden class-2
      molecules have no public spectra and are less studied than the validation molecules, so
      analogs are rarer for them; C2h measures what still works when analogs are weak.
  C3  X is novel: hidden everywhere, including from the database.
  C3h C3 and, as for C2h, its close relatives hidden too: training structures and database
      window entries with Tanimoto >= --hard-tanimoto, and generator parents that similar.
      Deleting a known compound leaves its relatives behind, which overstated what edits reach
      (~3x for us and a podium team); C3h is the honest class-3 simulation.
  C3R C3 on molecules that neither PubChem nor COCONUT lists (real class 3; --lib all
      --gold-keys src/casmi26/c3r_keys.txt from casmi26-db c3r-keys). The fingerprint models saw
      their spectra, so only the generator's reach is honest on them.
"X" means every training structure or database entry with X's metric key, not just its inchikey14.

To evaluate another method, subclass LibrarySearch and override `rank` (same arguments: the query,
hidden_rows, hidden_structs, extra, details) and pass it to `evaluate`.

    uv run casmi26-validate --data data                       # library search, all classes
    uv run casmi26-validate --data data --method popularity   # spectrum-blind baseline
    uv run casmi26-compare experiments/validate/A.csv experiments/validate/B.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import time
import zlib
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolHash
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi26 import paths
from casmi26.analog import DEFAULTS_FILE, AnalogParams, HybridSearch, _pool_map, order, score
from casmi26.chem import H
from casmi26.data import TRAIN, collision_energy, load_peaks
from casmi26.databases import Database, open_databases
from casmi26.kaggle_git import log_result
from casmi26.library import LibrarySearch, SearchParams, apply_overrides, make_queries
from casmi26.metric import metric_key
from casmi26.spectra import clean
from casmi26.structures import Structures

QUERY_LIB = "enveda-np-examples"
ENVEDA_LIBS = ("enveda-np-examples", "enveda-180")  # the test instrument (timsTOF)
CLASSES = ("C1", "C2", "C3")
SHOWN = ("C1", "C2", "C2h", "C3", "C3h", "C3R", "C3P")  # printed in this order when present
C3_LIKE = ("C3", "C3h", "C3R", "C3P")  # the answer is in no database the search reads
# C3P (with --pubchem-gate): the answer is not in the database but PubChem lists it (the PubChem
# gate's gain; C1 and C2 are its cost)
# Hidden-test class mixes (C1, C2, C3) worth keeping in view; see the playbook, section 1.
MIXES = {
    "15/55/30": (0.15, 0.55, 0.30),
    "15/45/40": (0.15, 0.45, 0.40),
    "15/35/50": (0.15, 0.35, 0.50),
}


@dataclass
class Gold:
    struct: int  # structure id whose spectra are the queries
    key: str  # metric key of the answer (from the query rows' own SMILES)
    smiles: str
    mass: float
    same: np.ndarray  # every structure id the metric counts as the answer (plus `struct`)
    rows: np.ndarray  # training rows used as queries
    all_rows: np.ndarray  # every training row of those structures
    key_mismatch: bool  # the structure table's SMILES has another metric key than the answer


def _element_graph(smiles) -> str | None:
    """Heavy-atom graph with element types, ignoring bond orders, charges, H, isotopes, stereo."""
    return _element_graph_cached(str(smiles)) if isinstance(smiles, str) else None


@lru_cache(maxsize=500_000)
def _element_graph_cached(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if "[" in smiles and any(a.GetIsotope() for a in mol.GetAtoms()):
        for atom in mol.GetAtoms():
            atom.SetIsotope(0)
    Chem.RemoveStereochemistry(mol)  # ElementGraph keeps stereo; the metric key ignores it
    return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)


def _near(masses_window, mass: float) -> np.ndarray:
    """Candidates the metric could equate with a molecule of this mass: same mass, or one
    hydrogen away (charged SMILES)."""
    return np.concatenate([masses_window(mass + d, 2.0) for d in (0.0, -H, H)])


def _same_key(smiles_of, candidates, graph: str | None, keys: set[str]) -> list[int]:
    # A shared metric key implies the same heavy-atom graph, so the slow tautomer-canonical key
    # only runs on candidates whose element graph matches.
    return [
        int(t)
        for t in candidates
        if _element_graph(smiles_of[t]) == graph and metric_key(smiles_of[t]) in keys
    ]


def same_answer(s: Structures, x: int, key: str, extra_keys=()) -> np.ndarray:
    """Structure ids the metric would count as X (same metric key, any inchikey14), plus x."""
    graph = _element_graph(s.smiles[x])
    near = _near(s.window, s.mass[x])
    return np.array(sorted({x, *_same_key(s.smiles, near, graph, {key, *extra_keys})}), np.int64)


def gold_set(
    search: LibrarySearch,
    lib: str = QUERY_LIB,
    limit: int | None = None,
    seed: int = 0,
    max_spectra: int = 16,
    keys: set[str] | None = None,
    np_like: bool = False,
    exclude_libs=(),
) -> tuple[list[Gold], int]:
    """Gold molecules from one library (one per inchikey14), and how many were unusable.
    keys: only these InChIKey first blocks (e.g. the C2P set). np_like: only structures with a
    positive RDKit NP-likeness score (the hidden test is natural products). exclude_libs: not the
    structures that also have spectra in these libraries (e.g. enveda-np-examples, when the
    features train a ranker that is then scored on those molecules)."""
    meta, s = search.meta, search.structures
    ingest = meta["ingest_lib"].to_numpy(dtype=object)
    lib_rows = np.arange(len(ingest)) if lib == "all" else np.flatnonzero(ingest == lib)
    lib_rows = lib_rows[s.row_struct[lib_rows] >= 0]
    structs = np.unique(s.row_struct[lib_rows])
    if keys is not None:
        structs = structs[np.isin(s.key14[structs].astype(str), list(keys))]
    if exclude_libs:
        rows = np.flatnonzero(np.isin(ingest, list(exclude_libs)))
        structs = structs[~np.isin(structs, s.row_struct[rows])]
    if np_like and len(structs):
        from casmi26.databases import _np_likeness

        structs = structs[np.nan_to_num(_np_likeness(s.smiles[structs]), nan=-1.0) > 0]
    rng = np.random.default_rng(seed)
    if limit and limit < len(structs):
        structs = np.sort(rng.choice(structs, limit, replace=False))
    smiles_col = next((c for c in ("normalized_smiles", "smiles") if c in meta), None)

    golds, skipped = [], 0
    for x in structs:
        rows = lib_rows[s.row_struct[lib_rows] == x]
        truth = s.smiles[x]
        if smiles_col is not None:  # the answer is what these spectra were labelled with
            labels = meta[smiles_col].iloc[rows].dropna().astype(str)
            truth = labels.mode().iloc[0] if len(labels) else truth
        key, table_key = metric_key(truth), metric_key(s.smiles[x])
        if key is None or not np.isfinite(s.mass[x]):
            skipped += 1
            continue
        same = same_answer(s, int(x), key, [table_key] if table_key else [])
        if len(rows) > max_spectra:
            rows = np.sort(rng.choice(rows, max_spectra, replace=False))
        golds.append(
            Gold(
                int(x), key, truth, float(s.mass[x]), same, rows, s.rows_of(same), key != table_key
            )
        )
    return golds, skipped


def scenario(
    gold: Gold,
    cls: str,
    query_mass: float,
    lib_of_row: np.ndarray,
    hide_libs,
    database: Database | str | None,
    window_ppm: float,
    gate_db: Database | None = None,
) -> dict:
    """Arguments for LibrarySearch.rank that hide X as class `cls` requires (plus "gate_extra",
    the PubChem window for the gate, when gate_db is given)."""
    if cls == "C1":
        hidden = gold.all_rows[np.isin(lib_of_row[gold.all_rows], list(hide_libs))]
        plan = {"hidden_rows": hidden, "hidden_structs": None, "extra": None}
    else:
        plan = {"hidden_rows": gold.all_rows, "hidden_structs": gold.same, "extra": None}
    x_entry = pd.DataFrame(
        {
            "smiles": [gold.smiles],
            "mass": [gold.mass],
            "key14": [_key14(gold.smiles)],
            "is_x": [True],
            "source": ["appended"],
        }
    )
    if database == "oracle":
        plan["extra"] = x_entry if cls.startswith("C2") else None
    elif isinstance(database, Database):
        entries = database.window(query_mass, window_ppm)
        x_in_db = (
            set()
            if cls == "C1"
            else set(
                _same_key(
                    database.smiles,
                    _near(database.window, gold.mass),
                    _element_graph(gold.smiles),
                    {gold.key},
                )
            )
        )
        if cls in C3_LIKE:
            entries = np.array([e for e in entries if e not in x_in_db], dtype=np.int64)
        extra = pd.DataFrame(
            {
                "smiles": database.smiles[entries],
                "mass": database.mass[entries],
                "key14": database.key14[entries] if database.key14 is not None else None,
                "is_x": [cls.startswith("C2") and e in x_in_db for e in entries],
                "source": database.source[entries] if database.source is not None else "database",
            }
        )
        if cls.startswith("C2") and not x_in_db.intersection(entries.tolist()):
            extra = pd.concat([extra, x_entry], ignore_index=True)
        # A random order (fixed per molecule): appended last, the answer came after its tied
        # isomers in every stable sort; in the database's own order it sits where the file put it.
        # The kernel's order among exact ties is arbitrary, so validation's must be too.
        seed = zlib.crc32(f"{gold.key}:{cls}".encode())
        extra = extra.sample(frac=1.0, random_state=seed % (2**32 - 1)).reset_index(drop=True)
        plan["extra"] = extra
    if gate_db is not None and cls not in ("C3", "C3h", "C3R"):
        entries = gate_db.window(query_mass, window_ppm)
        x_in_pc = set() if cls == "C1" else set(
            _same_key(gate_db.smiles, _near(gate_db.window, gold.mass),
                      _element_graph(gold.smiles), {gold.key})
        )  # fmt: skip
        # built in the worker (gate_frame): PubChem windows are large
        append = cls == "C3P" and not x_in_pc.intersection(entries.tolist())
        plan["gate_extra"] = {"entries": entries, "x": x_in_pc,
                              "append": x_entry.drop(columns="source") if append else None}  # fmt: skip
    return plan


def gate_frame(gate_db: Database, spec: dict) -> pd.DataFrame:
    entries = spec["entries"]
    frame = pd.DataFrame(
        {
            "smiles": gate_db.smiles[entries],
            "mass": gate_db.mass[entries],
            "key14": gate_db.key14[entries] if gate_db.key14 is not None else None,
            "is_x": [e in spec["x"] for e in entries.tolist()],
        }
    )
    if spec["append"] is not None:
        frame = pd.concat([frame, spec["append"]], ignore_index=True)
    return frame


def _key14(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def rank_of_answer(table: pd.DataFrame, same: np.ndarray) -> int | None:
    """1-based rank of the answer among distinct candidates (by metric key where the table has
    one, else by InChIKey first block), if any."""
    key = table["mkey"] if "mkey" in table else table["key14"]
    key = key.where(key.notna(), table["smiles"])
    t = table[~key.duplicated()]
    hit = np.flatnonzero(t["struct"].isin(same).to_numpy() | t["is_x"].to_numpy(bool))
    return int(hit[0]) + 1 if len(hit) else None


def fp_rank_of_answer(table: pd.DataFrame, same: np.ndarray) -> int | None:
    """Rank of the answer when the mass-window candidates (tier 0) are ordered by the
    fingerprint model alone (f.z): what the encoder contributes, without the other channels."""
    if "fp" not in table or not len(table):
        return None
    t = table[table["tier"].to_numpy() == 0] if "tier" in table else table
    t = t.sort_values("fp", ascending=False, kind="stable").reset_index(drop=True)
    return rank_of_answer(t, same)


def restrict_to_folds(search, golds, queries, log=print) -> None:
    """--oof: keep, for each molecule, only the fingerprint encoders of its own fold (those that
    never saw it; casmi26.folds)."""
    from casmi26.folds import fold_of, pool_hash, pool_structures

    model = search.fp_model
    models = model.models if hasattr(model, "models") else [model]
    folds = [m.config.get("fold") for m in models]
    sizes = {m.config.get("folds") for m in models}
    if any(f is None for f in folds) or len(sizes) != 1:
        raise SystemExit("--oof needs fold encoders of one K (casmi26-train-fp --fold k --folds K)")
    k = sizes.pop()
    lib = search.meta["ingest_lib"].astype(object).to_numpy()
    pool = pool_structures(search.structures, lib)
    hashes = {m.config.get("pool_hash") for m in models}
    now = pool_hash(search.structures.key14[pool].astype(str))
    if hashes != {now}:
        log(f"WARNING the fold encoders were trained on another evaluation pool ({hashes} vs {now}): "
            "molecules may be in-sample")  # fmt: skip
    missing = sorted(set(range(k)) - set(folds))
    if missing:
        raise SystemExit(f"--oof: no encoder for folds {missing}")
    for g, q in zip(golds, queries):
        f = fold_of(str(search.structures.key14[g.struct]), k)
        z = search.fp_logits.get(q.molecule_id)
        if z is not None:
            search.fp_logits[q.molecule_id] = z[[j for j, ff in enumerate(folds) if ff == f]]
    log(f"out of fold: each molecule scored by the encoder(s) of its fold ({k} folds)")


@lru_cache(maxsize=500_000)
def formula_of(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


def isomer_stats(table: pd.DataFrame, rank: int | None, truth: str, depth: int = 100):
    """(rank of the answer among the candidates that share its molecular formula; whether the
    top candidate, when it is not the answer, has the answer's formula). Most database-route
    misses are constitutional isomers; this separates them from formula / mass errors."""
    key = table["mkey"] if "mkey" in table else table["key14"]
    t = table[~key.where(key.notna(), table["smiles"]).duplicated()]
    target = formula_of(truth)
    upto = rank - 1 if rank else min(len(t), depth)
    same = np.array([formula_of(str(s)) == target for s in t["smiles"].iloc[:upto]], bool)
    iso_rank = int(same.sum()) + 1 if rank else None
    winner_same = float(same[0]) if rank != 1 and len(same) else np.nan
    return iso_rank, winner_same


_STATE: dict = {}


def hard_relatives(search, gold: Gold, query, tau: float) -> np.ndarray:
    """Training structures with fingerprint Tanimoto >= tau to X among its best analogs and its
    mass-window candidates (the only relatives that can influence its ranking)."""
    from casmi26.analog import _fp_matrix, fingerprint, tanimoto

    packed = fingerprint(gold.smiles)
    if packed is None or search.index is None:
        return np.zeros(0, np.int64)
    reps, _ = search.analogs(query, search.analog.mode)
    cand, _ = search.candidates(query.mass)
    pool = np.unique(np.concatenate([search.index.struct[reps[:1000]], cand])).astype(np.int64)
    pool = pool[~np.isin(pool, gold.same)]
    if len(pool) == 0:
        return pool
    fps, ok = _fp_matrix(search.structures.smiles[pool])
    x = np.unpackbits(packed).astype(np.float32)[None, : fps.shape[1]]
    tan = tanimoto(x, fps)[0]
    tan[~ok] = 0.0
    return pool[tan >= tau]


def drop_similar(extra: pd.DataFrame | None, smiles: str, tau: float) -> pd.DataFrame | None:
    """Database window entries less than tau similar (ECFP4 Tanimoto) to `smiles` (C3h)."""
    if extra is None or not len(extra):
        return extra
    from casmi26.denovo import _too_similar

    near = _too_similar(extra["smiles"].astype(str).tolist(), (smiles, tau))
    return extra[~near].reset_index(drop=True)


def gate_record(search, query, ev, table, plan, frame) -> dict:
    """What casmi26.gate needs to replay any gate setting on this molecule: best library match,
    f.z gap, and the answer's rank among the PubChem-only candidates in each order."""
    ranked, stats = search.gate_pass(query, ev, table, plan["hidden_rows"], plan["hidden_structs"],
                                     frame)  # fmt: skip
    out = {"gate_lib_max": stats["lib_max"], "gate_gap": stats["gap"], "gate_n_pc": stats["n"]}
    out.update(_answer_ranks(ranked, "gate"))
    out["gate_answer_listed"] = bool(frame["is_x"].any()) if "is_x" in frame else False
    return out


def _answer_ranks(ranked, prefix: str) -> dict:
    out = {}
    for name in ("ranker", "linear", "fp", "c3"):
        r = (ranked or {}).get(name)
        if r is None and name == "c3":
            continue
        hit = np.flatnonzero(r["is_x"].to_numpy(bool)) if r is not None and len(r) else []
        out[f"{prefix}_rank_{name}"] = float(hit[0] + 1) if len(hit) else np.nan
    return out


def denovo_record(search, query, ev, table, plan, gold, database, avoid=None,
                  c3_groups: list | None = None, cls: str = "") -> dict:  # fmt: skip
    """What casmi26.denovo needs to replay any insertion setting: best library match, f.z gap,
    how many structures were generated, whether the answer was among them, and its rank among
    the generated candidates (after stage one) in each order. With search.c3, also the class-3
    fields (casmi26.c3: dn_c3_*, dn_q_*, dn_rank_c3, dn_p3) and, into c3_groups, the generated
    pool with its features for casmi26-c3 fit."""
    keys = {k for k in [_key14(gold.smiles), *search.structures.key14[gold.same]] if k}

    def mark(frame):
        return frame["key14"].isin(keys).to_numpy()

    ranked, stats = search.denovo_pass(query, ev, table, plan["hidden_rows"],
                                       plan["hidden_structs"], database, mark, avoid)  # fmt: skip
    out = {"dn_lib_max": stats["lib_max"], "dn_gap": stats["gap"], "dn_n": stats["n"],
           "dn_generated": stats.get("generated", 0),
           "dn_answer_listed": bool(stats.get("generated_x", False))}  # fmt: skip
    out.update(_answer_ranks(ranked, "dn"))
    if getattr(search, "c3", False) and stats.get("scored") is not None:
        from casmi26.c3 import c3_record

        rec, group = c3_record(search, query, ev, table, stats["frame"], gold.smiles, keys,
                               stats["scored"], stats["qf"])  # fmt: skip
        out.update(rec)
        if stats.get("p3") is not None:
            out["dn_p3"] = stats["p3"]
        if group is not None and c3_groups is not None:
            group.update(molecule=str(search.structures.key14[gold.struct]), cls=cls)
            c3_groups.append(group)
    return out


def _evaluate_gold(i: int):
    """All classes for one gold molecule (runs in a worker process when parallel)."""
    s = _STATE
    search, gold, query, p = s["search"], s["golds"][i], s["queries"][i], s["search"].params
    records, evidence, feats, c3_groups = [], {}, [], []
    for cls in s["classes"]:
        plan = dict(s["plans"][cls][i])
        gate_extra = plan.pop("gate_extra", None)
        relatives = np.zeros(0, np.int64)
        avoid = None
        if cls in ("C2h", "C3h") and s["hybrid"]:
            relatives = hard_relatives(search, gold, query, s["hard_tau"])
            plan = {
                **plan,
                "hidden_rows": np.concatenate(
                    [plan["hidden_rows"], search.structures.rows_of(relatives)]
                ),
                "hidden_structs": np.concatenate([plan["hidden_structs"], relatives]),
            }
        if cls == "C3h":  # no relative in the database window, none as a generator parent
            plan["extra"] = drop_similar(plan["extra"], gold.smiles, s["hard_tau"])
            avoid = (gold.smiles, s["hard_tau"])
        remaining = len(gold.all_rows) - len(plan["hidden_rows"])
        if cls == "C1" and remaining == 0:
            continue  # no public spectra left: X cannot be class 1
        if s["hybrid"]:
            ev = search.evidence(
                query, modes=s["modes"], n_max=s["n_max"], fragments=s["fragments"], **plan
            )
            final, analog = search.final_scores(ev)
            table = order(ev, final, analog)
            if gate_extra is not None:
                frame = gate_frame(s["gate_db"], gate_extra)
                gate = gate_record(search, query, ev, table, plan, frame)
            if s.get("denovo") and cls != "C3P":
                gate = {**(gate if gate_extra is not None else {}),
                        **denovo_record(search, query, ev, table, plan, gold, s["database"], avoid,
                                        c3_groups, cls)}  # fmt: skip
                gate_extra = gate_extra if gate_extra is not None else {}
            if s["keep_evidence"] and cls not in C3_LIKE:
                evidence[cls] = ev
            if s["collect"] and cls not in C3_LIKE:
                from casmi26.ranker import collapse, features

                X, names = features(ev, search.analog, p.ppm)
                t = ev.table
                answer = t["struct"].isin(gold.same).to_numpy() | t["is_x"].to_numpy(bool)
                group = collapse(X, t, answer, score(ev, search.analog, p.ppm))
                group.update(cls=cls, gold=i)
                feats.append(group)
                s["names"] = names
        else:
            table = search.rank(query, details=True, **plan)
        rank = rank_of_answer(table, gold.same)
        rr = 1.0 / rank if rank is not None and rank <= p.k else 0.0
        iso_rank, winner_same = isomer_stats(table, rank, gold.smiles)
        extra = plan["extra"]
        in_db = extra is not None and "is_x" in extra and bool(extra["is_x"].any())
        kept = bool(table["is_x"].to_numpy(bool).any()) if "is_x" in table else False
        is_x = table["struct"].isin(gold.same).to_numpy() | table["is_x"].to_numpy(bool)
        lib_col = "library" if "library" in table else "score"
        records.append(
            {
                "class": cls,
                "molecule": search.structures.key14[gold.struct],
                "smiles": gold.smiles,
                "n_query_spectra": len(gold.rows),
                "n_references": remaining if cls == "C1" else 0,
                "n_database": 0 if plan["extra"] is None else len(plan["extra"]),
                "mass": gold.mass,
                "err_ppm": (query.mass - gold.mass) / gold.mass * 1e6,
                "in_window": abs(query.mass - gold.mass) / gold.mass * 1e6 <= p.ppm,
                "n_tier0": int((table["tier"] == 0).sum()),
                "rank": rank if rr > 0 else None,
                "rr": rr,
                "score_true": float(table.loc[is_x, "score"].max()) if is_x.any() else np.nan,
                "score_best_other": float(table.loc[~is_x, "score"].max())
                if (~is_x).any()
                else np.nan,
                "library_true": float(table.loc[is_x, lib_col].max()) if is_x.any() else np.nan,
                "key_mismatch": gold.key_mismatch,
                "n_relatives_hidden": len(relatives),
                "isomer_rank": iso_rank,
                "winner_same_formula": winner_same,
                "answer_in_database": in_db,
                "answer_after_stage_one": kept if in_db else None,
                "answer_source": str(
                    extra["source"].to_numpy(dtype=object)[extra["is_x"].to_numpy(bool)][0]
                )
                if in_db and "source" in extra
                else None,
                # the miss panel (casmi26-misses): what beat the answer
                "winner_smiles": str(table["smiles"].iloc[0]) if len(table) and not is_x[0]
                else None,
                "top_smiles": ";".join(map(str, table["smiles"].head(5))),
                "rank_fp": fp_rank_of_answer(table, gold.same),
                **(gate if gate_extra is not None else {}),
            }
        )
    return records, evidence, feats, s.get("names"), c3_groups


def evaluate(
    search: LibrarySearch,
    golds: list[Gold],
    classes=CLASSES,
    strict: bool = False,
    database: Database | str | None = None,
    log=print,
    lib: str = QUERY_LIB,
    workers: int | None = None,
    sweep: bool = False,
    collect: bool = False,
    hard_tau: float = 0.8,
    gate_db: Database | None = None,
    denovo: bool = False,
    c3: bool = False,
    oof: bool = False,
):
    """One row per (class, gold molecule): rank of the answer, reciprocal rank and diagnostics.

    With sweep=True, collect=True or c3=True (hybrid search only), returns (records, extras):
    extras "evidence" holds the per-molecule evidence needed to re-score C1/C2 under other
    weights, {(gold index, class): Evidence}; "features"/"names" hold learned-ranker training
    groups; "c3" the class-3 candidate groups (casmi26-c3 fit)."""
    meta, p = search.meta, search.params
    lib_of_row = meta["ingest_lib"].astype(object).to_numpy()
    hide_libs = {lib, *ENVEDA_LIBS} if strict else {lib}  # C1: the queries' own library at least

    query_rows = np.concatenate([g.rows for g in golds]) if golds else np.zeros(0, np.int64)
    raw = load_peaks(search.path, query_rows)
    spectra = clean(raw, search.precursor[query_rows], **p.clean_kwargs())
    columns = [c for c in ("precursor_mz", "adduct", "ionization_mode") if c in meta]
    qmeta = meta.iloc[query_rows][columns].reset_index(drop=True)
    qmeta["ce"] = collision_energy(search.path, query_rows)
    qmeta["molecule_id"] = np.repeat(np.arange(len(golds)), [len(g.rows) for g in golds])
    queries = sorted(make_queries(qmeta, spectra, raw=raw), key=lambda q: q.molecule_id)
    log(f"{len(golds)} gold molecules, {len(query_rows)} query spectra")

    window_ppm = p.ppm  # database entries: the same window as the submission (HybridSearch)
    plans = {
        cls: [
            scenario(g, cls, q.mass, lib_of_row, hide_libs, database, window_ppm, gate_db)
            for g, q in zip(golds, queries)
        ]
        for cls in classes
    }
    search.prepare(
        [
            (q.mass, plan["hidden_structs"])
            for cls in classes
            for q, plan in zip(queries, plans[cls])
        ]
    )
    log(f"references loaded: {len(search.loaded_rows):,} spectra")

    hybrid = isinstance(search, HybridSearch)
    a = search.analog if hybrid else None
    if hybrid:
        search.precompute_fp(queries)
        if oof:
            restrict_to_folds(search, golds, queries, log)
    collect = collect and hybrid
    modes = list(SWEEP_GRID["mode"]) if sweep else None
    n_max = max(SWEEP_GRID["n_analogs"]) if sweep else None  # evidence for every grid value
    if collect:
        from casmi26.ranker import MODES, N_MAX

        modes = sorted(set(modes or []) | set(MODES) | {a.mode})
        n_max = max(n_max or 0, N_MAX, a.n_analogs)
    _STATE.update(
        search=search,
        golds=golds,
        queries=queries,
        plans=plans,
        classes=classes,
        hybrid=hybrid,
        keep_evidence=sweep and hybrid,
        collect=collect,
        hard_tau=hard_tau,
        gate_db=gate_db,
        denovo=denovo,
        database=database if isinstance(database, Database) else None,
        modes=modes,
        n_max=n_max,
        fragments=True if (sweep or collect) else (a.frag_weight > 0 if a else False),
    )
    workers = min(workers or os.cpu_count() or 1, max(len(golds), 1))
    if workers > 1 and "fork" in mp.get_all_start_methods():
        log(f"scoring {len(golds)} molecules on {workers} processes")
        results = _pool_map(_evaluate_gold, len(golds), workers, log, every=50)
    else:
        results = [_evaluate_gold(i) for i in range(len(golds))]
    records = [r for recs, *_ in results for r in recs]
    frame = pd.DataFrame(records)
    log("scored all classes")
    if (sweep or collect or c3) and hybrid:
        evidence = {
            (i, cls): ev for i, (_, evs, *_) in enumerate(results) for cls, ev in evs.items()
        }
        feats = [g for r in results for g in r[2]]
        names = next((r[3] for r in results if r[3]), None)
        groups = [g for r in results for g in r[4]]
        return frame, {"evidence": evidence, "features": feats, "names": names, "c3": groups}
    return frame


# ---- weight tuning ------------------------------------------------------------------------------
SWEEP_GRID = {
    "mode": ["max", "hybrid"],
    "n_analogs": [100, 200, 400, 800, 1200, 1600],
    "sim_power": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
    "agg": ["max", "top3"],
    "exclude_self": [False, True],
    "unmatched_penalty": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
    "lib_weight": [0.0, 0.1, 0.25, 0.5, 1.0],
    "lib_threshold": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
    "frag_weight": [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2, 1.6],
    "mass_weight": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
}
FP_GRID = {  # only with a fingerprint model
    "fp_weight": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0],
    "fp_norm": ["z", "scaled"],
}


def sweep_grid(with_fp: bool) -> dict:
    return {**SWEEP_GRID, **FP_GRID} if with_fp else dict(SWEEP_GRID)


def grid_edges(p: AnalogParams, grid: dict) -> list[str]:
    """Tuned numeric values at the end of their range, where the optimum may lie beyond."""
    out = []
    for name, values in grid.items():
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numeric) < 3:
            continue
        value = getattr(p, name)
        if value == max(numeric) or (value == min(numeric) and min(numeric) > 0):
            out.append(f"{name}={value}")
    return out


class _Fast:
    """Pre-extracted arrays of one Evidence, so re-scoring is pure numpy."""

    def __init__(self, ev, same):
        t = ev.table
        self.ev = ev
        self.tier = t["tier"].to_numpy()
        self.nspec = t["n_spectra"].to_numpy()
        self.err = np.abs(t["err_ppm"].to_numpy())
        self.codes = pd.factorize(t["key14"].where(t["key14"].notna(), t["smiles"]))[0]
        self.is_x = t["struct"].isin(same).to_numpy() | t["is_x"].to_numpy(bool)

    def rr(self, p: AnalogParams, ppm: float, k: int) -> float:
        if not self.is_x.any():
            return 0.0
        final = score(self.ev, p, ppm)
        idx = np.lexsort((self.err, -self.nspec, -final, self.tier))
        _, first = np.unique(self.codes[idx], return_index=True)
        ranked = idx[np.sort(first)]
        hit = np.flatnonzero(self.is_x[ranked])
        return 1.0 / (hit[0] + 1) if len(hit) and hit[0] < k else 0.0


def _objective(items, p, weights, ppm, k) -> tuple[float, float, float]:
    c1 = [f.rr(p, ppm, k) for cls, f in items if cls == "C1"]
    c2 = [f.rr(p, ppm, k) for cls, f in items if cls == "C2"]
    m1 = float(np.mean(c1)) if c1 else 0.0
    m2 = float(np.mean(c2)) if c2 else 0.0
    return weights[0] * m1 + weights[1] * m2, m1, m2


def tune(
    items, base: AnalogParams, weights, ppm, k, rounds: int = 3, log=None, grid=None
) -> AnalogParams:
    """Coordinate descent over the grid (default SWEEP_GRID), one parameter at a time."""
    best = replace(base)
    best_obj = _objective(items, best, weights, ppm, k)[0]
    for _ in range(rounds):
        improved = False
        for name, values in (grid or SWEEP_GRID).items():
            for value in values:
                trial = replace(best, **{name: value})
                obj = _objective(items, trial, weights, ppm, k)[0]
                if obj > best_obj + 1e-6:
                    best, best_obj, improved = trial, obj, True
                    if log:
                        log(f"  {name}={value}: objective {obj:.4f}")
        if not improved:
            break
    return best


def run_sweep(evidence, golds, search, weights, log, seed: int = 0) -> tuple[AnalogParams, dict]:
    ppm, k, base = search.params.ppm, search.params.k, search.analog
    grid = sweep_grid(any(ev.fp is not None for ev in evidence.values()))
    items_all = [
        (i, cls, _Fast(ev, golds[i].same))
        for (i, cls), ev in evidence.items()
        if cls in ("C1", "C2")
    ]
    fold = np.random.default_rng(seed).permutation(len(golds)) % 2
    report = {}
    cv = {"default": [], "tuned": []}
    for f in (0, 1):
        train = [(c, x) for i, c, x in items_all if fold[i] != f]
        test = [(c, x) for i, c, x in items_all if fold[i] == f]
        tuned = tune(train, base, weights, ppm, k, grid=grid)
        cv["default"].append(_objective(test, base, weights, ppm, k))
        cv["tuned"].append(_objective(test, tuned, weights, ppm, k))
    for name, rows in cv.items():
        obj, c1, c2 = np.mean(rows, axis=0)
        report[f"cv_{name}"] = {"objective": obj, "C1": c1, "C2": c2}
        log(f"2-fold check, {name:>7} weights: C1 {c1:.3f}  C2 {c2:.3f}  objective {obj:.4f}")
    log("tuning on all molecules:")
    items = [(c, x) for _, c, x in items_all]
    best = tune(items, base, weights, ppm, k, log=log, grid=grid)
    for name, p in (("default", base), ("tuned", best)):
        obj, c1, c2 = _objective(items, p, weights, ppm, k)
        report[name] = {"objective": obj, "C1": c1, "C2": c2, "params": asdict(p)}
        log(f"{name:>7}: C1 {c1:.3f}  C2 {c2:.3f}  objective {obj:.4f}")
    edges = grid_edges(best, grid)
    report["at_grid_edge"] = edges
    if edges:
        log(f"at the edge of the tuning range (the best value may lie beyond): {', '.join(edges)}")
    return best, report


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarise(results: pd.DataFrame) -> dict:
    summary = {}
    for cls, group in results.groupby("class", sort=True):
        rr = group["rr"].to_numpy(dtype=float)
        rank = group["rank"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(rr)
        summary[cls] = {
            "n": len(group),
            "mrr": float(rr.mean()),
            "ci95": [lo, hi],
            "hit@1": float(np.mean(rank <= 1)),
            "hit@5": float(np.mean(rank <= 5)),
            "hit@25": float(np.mean(rank <= 25)),
            "in_window": float(group["in_window"].mean()),
        }
        if "isomer_rank" in group:
            iso = group["isomer_rank"].to_numpy(dtype=float)
            summary[cls]["isomer_mrr"] = float(np.mean(np.where(iso <= 25, 1.0 / iso, 0.0)))
            misses = group.loc[group["rank"] != 1, "winner_same_formula"].astype(float)
            summary[cls]["miss_same_formula"] = (
                float(misses.mean()) if misses.notna().any() else 0.0
            )
        if "answer_after_stage_one" in group and group["answer_in_database"].any():
            kept = group.loc[group["answer_in_database"], "answer_after_stage_one"].astype(bool)
            summary[cls]["stage_one_recall"] = float(kept.mean())
    if "rank_fp" in results:  # the encoder alone
        for cls, group in results.groupby("class", sort=True):
            r = group["rank_fp"].astype(float)
            summary[cls]["fp_mrr"] = float(np.where(r <= 25, 1.0 / r.fillna(1e9), 0.0).mean())
            summary[cls]["fp_hit1"] = float((r <= 1).mean())
    if "C1" in summary:  # answers whose own references include a near-copy of the query
        c1 = results[results["class"] == "C1"]
        summary["C1"]["near_identical"] = float((c1["library_true"] >= 0.99).mean())
    if len(results):
        summary["key_mismatch"] = int(results.drop_duplicates("molecule")["key_mismatch"].sum())
    if all(c in summary for c in CLASSES):
        summary["mixes"] = {
            name: float(sum(w * summary[c]["mrr"] for w, c in zip(weights, CLASSES)))
            for name, weights in MIXES.items()
        }
    return summary


def print_summary(summary: dict) -> None:
    header = f"{'class':<6}{'n':>5}{'MRR':>8}{'95% CI':>17}{'hit@1':>8}{'hit@5':>8}{'hit@25':>8}"
    print(header + f"{'in win':>8}")
    for cls in SHOWN:
        if cls in summary:
            r = summary[cls]
            ci = f"{r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}"
            print(
                f"{cls:<6}{r['n']:>5}{r['mrr']:>8.3f}{ci:>17}{r['hit@1']:>8.3f}"
                f"{r['hit@5']:>8.3f}{r['hit@25']:>8.3f}{r['in_window']:>8.3f}"
            )
    recall = {c: summary[c]["stage_one_recall"] for c in SHOWN
              if c in summary and "stage_one_recall" in summary[c]}  # fmt: skip
    if recall and min(recall.values()) < 1.0:
        print("stage one kept the answer: " + ", ".join(f"{c} {v:.1%}" for c, v in recall.items()))
    iso = [c for c in SHOWN if c in summary and "isomer_mrr" in summary[c]]
    if iso:
        print("isomers: MRR among the answer's own formula / misses whose winner has that formula")
        for cls in iso:
            r = summary[cls]
            print(f"  {cls:<6}{r['isomer_mrr']:>8.3f}{r['miss_same_formula']:>8.0%}")
    if "C1" in summary and summary["C1"]["near_identical"] > 0.2:
        share = summary["C1"]["near_identical"]
        print(
            f"note: {share:.0%} of C1 answers have a near-identical reference (similarity >= 0.99),"
            " probably the same measurement in another library; --strict is the safer C1 estimate."
        )
    if summary.get("key_mismatch"):
        print(
            f"note: for {summary['key_mismatch']} molecules the SMILES this pipeline outputs has a"
            " different metric key from the spectra's own label, so even a correct match scores 0."
        )
    fp = [c for c in SHOWN if c in summary and "fp_mrr" in summary[c]]
    if fp:
        print("fingerprint model alone (mass-window candidates ordered by f.z): "
              + "  ".join(f"{c} MRR {summary[c]['fp_mrr']:.3f} hit@1 {summary[c]['fp_hit1']:.3f}"
                          for c in fp))  # fmt: skip
    for name, value in summary.get("mixes", {}).items():
        print(f"expected score if the hidden mix is {name}: {value:.3f}")


def _print_c3_harness(results: pd.DataFrame) -> None:
    """Reach and rank of the answer among the generated candidates per class-3 class."""
    rows = []
    for cls in ("C3", "C3h", "C3R"):
        sub = results[results["class"] == cls]
        if not len(sub):
            continue
        r = sub["dn_rank_c3"].astype(float)
        rows.append({"class": cls, "n": len(sub),
                     "formula tried": sub.get("dn_c3_formula_tried", pd.Series(np.nan)).astype(float).mean(),
                     "reach": sub.get("dn_c3_reach", pd.Series(np.nan)).astype(float).mean(),
                     "reach edits": sub.get("dn_c3_reach_edit", pd.Series(np.nan)).astype(float).mean(),
                     "reach decoder": sub.get("dn_c3_reach_fpgen", pd.Series(np.nan)).astype(float).mean(),
                     "hit@1": float((r <= 1).mean()), "hit@10": float((r <= 10).mean()),
                     "MRR@25": float(np.where(r <= 25, 1.0 / r.fillna(1e9), 0.0).mean()),
                     "top-1 Tanimoto": sub.get("dn_c3_top1_tan", pd.Series(np.nan)).astype(float).mean()})  # fmt: skip
    if rows:
        print("\nclass-3 harness: the answer among the generated candidates (c3 order)")
        print(pd.DataFrame(rows).round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Class-simulation validation for CASMI 2026")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument(
        "--method",
        choices=["library", "popularity", "hybrid"],
        default="library",
        help="hybrid = library search + analog propagation (class 2)",
    )
    parser.add_argument("--classes", default="C1,C2,C3")
    parser.add_argument("--lib", default=QUERY_LIB,
                        help="library whose molecules are the queries (all: every library, e.g. "
                        "with --gold-keys src/casmi26/c3r_keys.txt)")  # fmt: skip
    parser.add_argument("--strict", action="store_true", help="C1: hide X's Enveda spectra too")
    parser.add_argument(
        "--database",
        action="append",
        default=[],
        help="C2/C3 structure database: oracle, or a CSV/parquet file; repeat to combine "
        "(COCONUT first, then pubchem_smiles.parquet, which is read around the molecules' masses)",
    )
    parser.add_argument(
        "--pubchem-gate",
        type=Path,
        default=None,
        help="pubchem_smiles.parquet: record the PubChem gate's inputs per molecule (with --fp-model"
        " and --database; add C3P to --classes for answers only PubChem lists), then replay every "
        "gate setting (casmi26.gate)",
    )
    parser.add_argument(
        "--cleavage",
        type=Path,
        default=None,
        help="bond-cleavage model (casmi26-cleavage): adds the connectivity features cx_* for the "
        "ranker (with --save-features)",
    )
    parser.add_argument(
        "--fragmodel",
        type=Path,
        default=None,
        help="fragment-probability model (casmi26-fragmodel): adds fl_* (learned fragmentation "
        "evidence) to the features",
    )
    parser.add_argument(
        "--isorank",
        type=Path,
        default=None,
        help="isomer re-ranker (casmi26-isorank, needs --fragmodel): adds iso_score",
    )
    parser.add_argument(
        "--denovo",
        action="store_true",
        help="record the class-3 generator's candidates per molecule (with --fp-model and "
        "--database; C3 hides the answer from train and the database), then replay every "
        "insertion setting (casmi26.denovo)",
    )
    parser.add_argument(
        "--fpgen",
        type=Path,
        default=None,
        help="denovo: the fingerprint-conditioned decoder (casmi26-fpgen train, fpgen.npz) adds "
        "its structures to the generated candidates; turns the class-3 records on",
    )
    parser.add_argument(
        "--fwdmodel",
        type=Path,
        default=None,
        help="denovo: the forward model (casmi26-fwdmodel) adds fw_* to the class-3 features",
    )
    parser.add_argument("--c3rank", type=Path, default=None,
                        help="denovo: score the generated pool with this C3 ranker (in-sample on "
                        "the molecules it was fitted on)")  # fmt: skip
    parser.add_argument("--c3gate", type=Path, default=None,
                        help="denovo: record the class-3 gate's P3 (dn_p3)")  # fmt: skip
    parser.add_argument(
        "--save-c3",
        type=Path,
        default=None,
        help="denovo: save the class-3 candidate groups (features, label) for casmi26-c3 fit, "
        "and add the class-3 records (dn_c3_*, dn_q_*, dn_rank_c3) to the CSV",
    )
    parser.add_argument(
        "--oof",
        action="store_true",
        help="fold encoders (--fp-model fp_model_fold*.npz): score each molecule with the encoder "
        "of its own fold only (casmi26.folds); molecules outside the evaluation pool are dropped",
    )
    parser.add_argument("--limit", type=int, default=None, help="random subset of gold molecules")
    parser.add_argument(
        "--gold-keys",
        type=Path,
        default=None,
        help="only these molecules (InChIKey first blocks, one per line), e.g. "
        "src/casmi26/c2p_keys.txt with --lib enveda-180: the realistic class-2 set",
    )
    parser.add_argument(
        "--np-like", action="store_true", help="only natural-product-like gold molecules"
    )
    parser.add_argument(
        "--exclude-lib",
        action="append",
        default=[],
        help="drop gold molecules that also have spectra in this library (repeatable)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ppm", type=float, default=SearchParams.ppm)
    parser.add_argument("--tol", type=float, default=SearchParams.tol_da)
    parser.add_argument("--alpha", type=float, default=SearchParams.alpha)
    parser.add_argument("--other-adduct", type=float, default=SearchParams.other_adduct)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="hybrid: override an AnalogParams value (repeatable), e.g. --set n_analogs=400",
    )
    parser.add_argument(
        "--sweep", action="store_true", help="hybrid: tune the scoring weights on C1 + C2"
    )
    parser.add_argument(
        "--objective",
        default="0.17,0.15",
        help="sweep: weights of local C1 and C2 MRR (leaderboard-calibrated: LB gain per unit)",
    )
    parser.add_argument(
        "--write-defaults",
        action="store_true",
        help="sweep: save the tuned values to hybrid_defaults.json (used by the submission)",
    )
    parser.add_argument(
        "--train-ranker",
        action="store_true",
        help="hybrid: fit the learned ranker on C1 + C2 and report its out-of-fold MRR",
    )
    parser.add_argument(
        "--write-ranker",
        action="store_true",
        help="train-ranker: save it to ranker.json (the submission then uses it)",
    )
    parser.add_argument(
        "--use-ranker",
        action="store_true",
        help="hybrid: score with ranker.json (in-sample on these molecules: optimistic)",
    )
    parser.add_argument("--ranker-rounds", type=int, default=300)
    parser.add_argument(
        "--save-features",
        type=Path,
        default=None,
        help="hybrid: save every candidate's ranker features for casmi26-lab",
    )
    parser.add_argument(
        "--hard-tanimoto",
        type=float,
        default=0.8,
        help="C2h: hide training structures at least this similar to X (fingerprint Tanimoto)",
    )
    parser.add_argument(
        "--hard-share",
        type=float,
        default=0.5,
        help="train-ranker: share of the C2 weight given to C2h groups when C2h is simulated",
    )
    parser.add_argument(
        "--class-weights",
        default="0.16,0.27",
        help="train-ranker: value of C1 and C2 MRR on the leaderboard (weights their groups)",
    )
    parser.add_argument(
        "--fp-model",
        type=Path,
        action="append",
        default=[],
        help="hybrid: spectrum -> fingerprint model (.npz); repeat to average several models",
    )
    parser.add_argument("--workers", type=int, default=None, help="default: all CPU cores")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: experiments/validate")
    parser.add_argument("--tag", default="", help="extra label for the output file names")
    parser.add_argument(
        "--log", action="store_true", help="also append to experiments/results.jsonl"
    )
    args = parser.parse_args(argv)

    start = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - start:7.1f}s] {message}", flush=True)

    params = SearchParams(
        ppm=args.ppm,
        tol_da=args.tol,
        alpha=args.alpha,
        other_adduct=args.other_adduct,
        use_spectra=args.method != "popularity",
    )
    db_paths = [d for d in args.database if d != "none"]
    database: Database | str | None = None
    if db_paths == ["oracle"]:
        database = "oracle"
    elif "oracle" in db_paths:
        raise SystemExit("--database oracle cannot be combined with database files")

    data = args.data or paths.data_dir()
    if args.method == "hybrid":
        analog = AnalogParams.from_defaults()
        apply_overrides(analog, args.set)
        log(f"analog params: {asdict(analog)}")
        from casmi26.fpmodel import describe, load_models

        fp_model = load_models(args.fp_model)
        if fp_model is not None:
            log(f"fingerprint model: {', '.join(map(str, args.fp_model))} ({describe(fp_model)})")
        search = HybridSearch(Path(data) / TRAIN, params, analog, log=log, fp_model=fp_model)
        if args.cleavage is not None:
            from casmi26.cleavage import CleavageModel

            search.cleavage = CleavageModel.load(args.cleavage)
            if search.cleavage is None:
                raise SystemExit(f"{args.cleavage} not found: train it with casmi26-cleavage")
            log(f"cleavage model: {args.cleavage} ({search.cleavage.meta})")
        search.fx = args.save_features is not None  # the lab sees fx_* only in saved features
        if args.fragmodel is not None:
            from casmi26.fragmodel import FragModel

            search.fragmodel = FragModel.load(args.fragmodel)
            if search.fragmodel is None:
                raise SystemExit(f"{args.fragmodel} not found: train it with casmi26-fragmodel")
            log(f"fragment model: {args.fragmodel} ({search.fragmodel.meta})")
        if args.isorank is not None:
            from casmi26.isorank import IsoRanker

            search.isorank = IsoRanker.load(args.isorank)
            if search.isorank is None:
                raise SystemExit(f"{args.isorank} not found: train it with casmi26-isorank")
            log(f"isomer re-ranker: {args.isorank} ({search.isorank.meta})")
        if args.use_ranker and not args.train_ranker:
            from casmi26.ranker import Ranker

            log(search.use_ranker(Ranker.load()) + " (in-sample: optimistic)")
        meta = search.meta
        if "instrument_type" in meta:  # analog representatives from the queries' instrument
            inst = meta.loc[meta["ingest_lib"] == args.lib, "instrument_type"].dropna()
            search.prefer_instrument = str(inst.mode().iloc[0]) if len(inst) else "timsTOF"
        params_record = {**asdict(params), "analog": asdict(analog)}
    else:
        search = LibrarySearch(Path(data) / TRAIN, params)
        params_record = asdict(params)
    log(f"train: {len(search.meta):,} spectra, {len(search.structures):,} structures")
    keys = None
    if args.gold_keys is not None:
        from casmi26.databases import read_keys

        keys = read_keys(args.gold_keys)
    golds, skipped = gold_set(search, args.lib, args.limit, args.seed, keys=keys,
                              np_like=args.np_like, exclude_libs=tuple(args.exclude_lib))  # fmt: skip
    if args.oof:  # only molecules some encoder never saw
        from casmi26.folds import pool_structures

        pool = set(pool_structures(search.structures,
                                   search.meta["ingest_lib"].astype(object).to_numpy()).tolist())  # fmt: skip
        before = len(golds)
        golds = [g for g in golds if g.struct in pool]
        if len(golds) < before:
            log(f"--oof: {before - len(golds)} molecules outside the evaluation pool dropped")
    log(f"{len(golds)} gold molecules from {args.lib}"
        + (" (NP-like)" if args.np_like else "")
        + (f", none also in {args.exclude_lib}" if args.exclude_lib else ""))  # fmt: skip
    if not golds:
        libs = sorted(search.meta["ingest_lib"].dropna().astype(str).unique())
        raise SystemExit(f"no usable molecules in library {args.lib!r}; libraries: {libs}")
    if db_paths and database is None:  # PubChem: windows around the answers (query mass +- ppm)
        database = open_databases(
            db_paths, masses=[g.mass for g in golds], ppm=2 * params.ppm, log=log
        )
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    gate_db = None
    if args.pubchem_gate is not None:
        if args.method != "hybrid" or not isinstance(database, Database) or not args.fp_model:
            raise SystemExit("--pubchem-gate needs --method hybrid, --database and --fp-model")
        gate_db = open_databases([args.pubchem_gate], masses=[g.mass for g in golds],
                                 ppm=2 * params.ppm, log=log)  # fmt: skip
    elif "C3P" in classes:
        raise SystemExit("class C3P needs --pubchem-gate")
    if args.denovo and (args.method != "hybrid" or not isinstance(database, Database)
                        or not args.fp_model):  # fmt: skip
        raise SystemExit("--denovo needs --method hybrid, --database and --fp-model")
    c3 = args.denovo and any(x is not None for x in (args.fpgen, args.fwdmodel, args.c3rank,
                                                      args.c3gate, args.save_c3))  # fmt: skip
    if any(x is not None for x in (args.fpgen, args.fwdmodel, args.c3rank, args.c3gate,
                                   args.save_c3)) and not args.denovo:  # fmt: skip
        raise SystemExit("--fpgen/--fwdmodel/--c3rank/--c3gate/--save-c3 need --denovo")
    if c3:
        from casmi26.c3 import attach

        log(attach(search, args.fpgen, args.fwdmodel, args.c3rank, args.c3gate))
    if any(c in classes for c in ("C3h", "C3R")) and not args.denovo:
        log("note: C3h/C3R measure the generators; without --denovo they only score our list")
    sweep = args.sweep and args.method == "hybrid"
    train_ranker = args.train_ranker and args.method == "hybrid"
    collect = (train_ranker or args.save_features is not None) and args.method == "hybrid"
    if sweep or train_ranker:
        classes = sorted(set(classes) | {"C1", "C2"})
    results = evaluate(
        search,
        golds,
        classes,
        args.strict,
        database,
        log,
        args.lib,
        args.workers,
        sweep,
        collect=collect,
        hard_tau=args.hard_tanimoto,
        gate_db=gate_db,
        denovo=args.denovo,
        c3=c3,
        oof=args.oof,
    )
    tuned_report, ranker_report = None, None
    extras = {}
    if sweep or collect or c3:
        results, extras = results
    if args.save_c3 is not None:
        import pickle

        args.save_c3.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_c3, "wb") as fh:
            pickle.dump(extras.get("c3", []), fh)
        log(f"saved {len(extras.get('c3', []))} class-3 candidate groups to {args.save_c3}")
    if args.save_features is not None and collect:
        from casmi26.fpmodel import describe
        from casmi26.lab import save_features

        feature_meta = {
            "uses_fp": search.fp_model is not None,
            "fp_models": describe(search.fp_model) if search.fp_model is not None else "",
            "fp_paths": [str(p) for p in args.fp_model],
            "analog_params": asdict(search.analog),
            "classes": classes,
            "hard_tanimoto": args.hard_tanimoto,
        }
        saved = save_features(args.save_features, extras["features"], extras["names"], feature_meta)
        log(f"saved {len(extras['features'])} feature groups to {saved}")
    if train_ranker:
        from casmi26.fpmodel import describe
        from casmi26.ranker import RANKER_FILE, train_and_save

        w1, w2 = (float(x) for x in args.class_weights.split(","))
        ranker_report = train_and_save(
            extras["features"],
            extras["names"],
            {"C1": w1, "C2": w2}
            if "C2h" not in classes
            else {"C1": w1, "C2": w2 * (1 - args.hard_share), "C2h": w2 * args.hard_share},
            search.analog,
            uses_fp=search.fp_model is not None,
            fp_models=describe(search.fp_model) if search.fp_model is not None else "",
            rounds=args.ranker_rounds,
            path=RANKER_FILE if args.write_ranker else None,
            log=log,
        )
    if sweep:
        evidence = extras["evidence"]
        weights = tuple(float(x) for x in args.objective.split(","))
        best, tuned_report = run_sweep(evidence, golds, search, weights, log)
        if args.write_defaults:
            DEFAULTS_FILE.write_text(json.dumps(asdict(best), indent=2) + "\n")
            log(f"wrote {DEFAULTS_FILE}")
    summary = summarise(results)
    print_summary(summary)
    gate_report = None
    if gate_db is not None:
        from casmi26.gate import report as replay_gate

        gate_report = replay_gate(results, log=log)
    denovo_report = None
    if args.denovo and not c3:  # with the class-3 records, casmi26-c3 fit chooses the policy
        from casmi26.gate import report as replay_gate

        present = set(results["class"])
        gain = next((c for c in ("C3h", "C3R", "C3") if c in present), "C3")
        denovo_report = replay_gate(results, log=log, prefix="dn", gain_class=gain,
                                    gain_share=0.25)  # fmt: skip
    if c3 and "dn_rank_c3" in results:
        _print_c3_harness(results)

    root = paths.repo_root() or Path.cwd()
    out_dir = args.out_dir or root / "experiments" / "validate"
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    db_flag = ("oracle" if db_paths == ["oracle"] else
               "db-" + "+".join(Path(d).stem for d in db_paths) if db_paths else "")  # fmt: skip
    flags = [
        "strict" if args.strict else "",
        db_flag,
        "fp" if args.fp_model else "",
        "gate" if args.pubchem_gate else "",
        "denovo" if args.denovo else "",
    ]
    name = "_".join(filter(None, [stamp, args.method, args.lib, *flags, args.tag]))
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / f"{name}.csv", index=False)
    record = {
        "name": name,
        "method": args.method,
        "lib": args.lib,
        "strict": args.strict,
        "database": args.database,
        "fp_model": [str(p) for p in args.fp_model],
        "limit": args.limit,
        "gold_keys": str(args.gold_keys) if args.gold_keys else None,
        "np_like": args.np_like,
        "exclude_lib": args.exclude_lib,
        "seed": args.seed,
        "skipped_gold": skipped,
        "params": params_record,
        "summary": summary,
        "sweep": tuned_report,
        "ranker": ranker_report,
        "gate": gate_report,
        "denovo": denovo_report,
        "cleavage": str(args.cleavage) if args.cleavage else None,
        "fragmodel": str(args.fragmodel) if args.fragmodel else None,
        "isorank": str(args.isorank) if args.isorank else None,
        "fpgen": str(args.fpgen) if args.fpgen else None,
        "fwdmodel": str(args.fwdmodel) if args.fwdmodel else None,
        "oof": args.oof,
        "csv": str(out_dir / f"{name}.csv"),
        "pubchem_gate": str(args.pubchem_gate) if args.pubchem_gate else None,
        "run_type": paths.run_type(),
        "seconds": round(time.time() - start, 1),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
    log(f"saved {out_dir / name}.csv and .json")
    if args.log:
        brief = {k: record[k] for k in ("name", "method", "lib", "strict", "database", "params")}
        brief["mrr"] = {c: summary[c]["mrr"] for c in CLASSES if c in summary}
        log(f"logged to {log_result({'exp': 'validate', **brief}, repo=root)}")
    return record


def compare(argv: list[str] | None = None) -> pd.DataFrame:
    """Paired comparison of two validation runs (per-query CSVs): mean RR difference B - A."""
    parser = argparse.ArgumentParser(description="Paired comparison of two validation runs")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args(argv)
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    both = a.merge(b, on=["class", "molecule"], suffixes=("_a", "_b"))
    rows = []
    for cls, group in both.groupby("class"):
        diff = (group["rr_b"] - group["rr_a"]).to_numpy()
        lo, hi = bootstrap_ci(diff)
        rows.append(
            {
                "class": cls,
                "n": len(group),
                "mrr_a": group["rr_a"].mean(),
                "mrr_b": group["rr_b"].mean(),
                "diff": diff.mean(),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "b_better": int((diff > 0).sum()),
                "a_better": int((diff < 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "rank_fp_a" in both and "rank_fp_b" in both:  # the encoders alone (f.z over the window)
        fp_rows = []
        for cls, group in both.groupby("class"):
            ra, rb = (group[c].astype(float) for c in ("rank_fp_a", "rank_fp_b"))
            diff = (_rr(rb) - _rr(ra)).to_numpy()
            lo, hi = bootstrap_ci(diff)
            fp_rows.append({"class": cls, "n": len(group), "fp_mrr_a": _rr(ra).mean(),
                            "fp_mrr_b": _rr(rb).mean(), "diff": diff.mean(), "ci95_lo": lo,
                            "ci95_hi": hi})  # fmt: skip
        print("fingerprint model alone (mass-window candidates ordered by f.z):")
        print(pd.DataFrame(fp_rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


def _rr(rank: pd.Series) -> pd.Series:
    return pd.Series(np.where(rank <= 25, 1.0 / rank.fillna(1e9), 0.0), index=rank.index)


def cli() -> None:
    """Console-script entry point (a non-None return value would become the exit status)."""
    main()


def compare_cli() -> None:
    compare()


if __name__ == "__main__":
    cli()
