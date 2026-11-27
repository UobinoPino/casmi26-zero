"""The new pipeline on a file of query spectra (Kaggle's test.parquet): at most 25 structures per molecule.

Every step is the one the bench measured, run by the same code, so that the rankers read on Kaggle what they read out
of fold:
  query    the molecule's spectra, held as the encoder's cache holds the training ones (casmi26.zero.encdata: the same
           cleaning, the same tokens for adduct, collision energy and instrument), at most 8 of them spread over adducts
           and energies
  encoder  the `all` copy: the fingerprint logits z, the embedding e, the query's neutral mass
  K        the known structures within 10 ppm (training file and COCONUT), one per InChIKey first block, the first 300 by
           the encoder (casmi26.zero.lanes, lane 2)
  P        the first 300 structures of the PubChem window by the encoder (lane 3), the ones K holds left out
  library  for the candidates the training file measured: how alike their reference spectra and the query's are
           (casmi26.zero.libev); on a real query the library hides nothing
  pieces   when the pack's rankers read them: how much of the query's spectra each candidate's own pieces explain
           (casmi26.zero.frag)
  columns  casmi26.zero.table.relative, and what the query looks like
  rankers  rank_K.txt and rank_P.txt (casmi26.zero.rank), each with its temperature
  gate     P(candidate) = P(the answer is in its set) x softmax inside its set; the list is the candidates by that
           probability, one per metric key
--list known gives the K set alone by its ranker, --list library the candidates with a reference spectrum by their
similarity: the two lists that tell, on the board, how much of the test each lane holds.

    python -m casmi26.zero.infer --test test.parquet --pack PACK --out submission.csv [--pubchem pubchem_smiles.parquet]
        [--list main|known|library] [--procs 4] [--limit N] [--errors molecule|raise|stage]
PACK (cluster/zero_pack.sh): enc_all.pt, rank_K.txt, rank_P.txt, rank.json, bench.json, molecules.parquet (the split's),
coconut.parquet and the training spectra (the cache of casmi26.zero.encdata, in PACK itself or in PACK/lib).
--errors says what an error may cost. molecule (the default, Kaggle's): a molecule that breaks a step loses that step
and is counted, a step that breaks as a whole stops the run, because a list that silently lacks a lane would be read on
the board as that lane's worth. raise: the first error stops the run. stage: a step that fails falls back on what the
steps before it gave and says so (FALLBACK). Next to the submission: zinfer_candidates.parquet (every candidate of every
molecule with its columns, in the list's order) and zinfer.json. The log ends with the lines to read (ZINFER).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.chem import ADDUCT_DELTA
from casmi26.data import collision_energy, load_meta, load_peaks, neutral_masses, normalise_adduct, polarity
from casmi26.spectra import Spectra, _offsets, _ranges
from casmi26.zero import bench, lanes, libev, table
from casmi26.zero import frag as zfrag
from casmi26.zero import fp as zfp
from casmi26.zero.encdata import ADDUCTS, CLEAN, instrument_family

LISTS = ("main", "known", "library")
ERRORS = ("molecule", "raise", "stage")
PPM, TOP, SHORT, GUESSES = 10.0, 300, 50, 25
N_TEST_ADDUCTS = len(ADDUCTS) - 2
LIB = ["lib_best", "lib_mean", "lib_same"]
STRONG = 0.7        # a library similarity that reads as "the training file measured this molecule" (for the log only)
FRAG = [*zfrag.COLUMNS, "cand_mass"]
_FRAG: dict = {}    # what the workers of fragment_evidence read (set before the pool forks)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _guard(failed: list | None, i: int, step: str, err: Exception) -> None:
    """A molecule broke a step: stop when nothing may fail (failed is None), else note it and go on without that step."""
    if failed is None:
        raise err
    failed.append((int(i), step, f"{type(err).__name__}: {err}"))


# ---- the query file ---------------------------------------------------------------------------------
class Store:
    """A file of query spectra held as casmi26.zero.encdata.build holds the training spectra (the same cleaning, the same
    codes), so that the encoder (casmi26.zero.encoder.Data.tokens) and the library read a query as they read a training
    spectrum. enveda: the file comes from Enveda's platform, the test's (every spectrum gets its instrument token)."""

    def __init__(self, path, enveda: bool = True):
        path = Path(path)
        meta = load_meta(path, ["molecule_id", "spectrum_id", "precursor_mz", "adduct", "ionization_mode", "instrument_type"])
        for need in ("molecule_id", "precursor_mz"):
            if need not in meta:
                raise KeyError(f"no column {need} in {path}: {list(meta.columns)}")
        self.path, self.n_file = path, len(meta)
        ids = meta["molecule_id"].astype(object).to_numpy()
        self.molecules = list(pd.unique(ids))                                # every molecule of the file, in its order
        prec = meta["precursor_mz"].to_numpy(np.float64)
        rows = np.flatnonzero(np.isfinite(prec) & (prec > 0))
        sp = load_peaks(path, rows, precursor_mz=prec[rows], clean_kwargs=CLEAN)
        lens = sp.lengths()
        filled = lens > 0
        base = np.zeros(len(lens), np.float32)
        if filled.any():
            base[filled] = np.maximum.reduceat(sp.intensity, sp.offsets[:-1][filled])
        rel = (sp.intensity / np.repeat(np.where(base > 0, base, 1), lens)).astype(np.float16)
        full = np.flatnonzero(filled)                                        # a spectrum left with no peak is dropped
        gather = _ranges(sp.offsets[:-1][full], lens[full])
        self.off, self.mz, self.it = _offsets(lens[full]), sp.mz[gather], rel[gather]
        rows = rows[full]
        m = meta.iloc[rows]
        self.file_row = rows
        self.row_molecule = ids[rows]
        self.row_prec = prec[rows]
        pol = polarity(m)
        self.row_pol = pol.astype(np.int8)
        self.row_mass, self.row_known = neutral_masses(m)
        energy = collision_energy(path, rows).astype(np.float32)
        self.energy_known = float(np.isfinite(energy).mean()) if len(rows) else 0.0
        self.row_energy = np.nan_to_num(energy, nan=-1.0)
        if "adduct" in m:
            a_codes, a_names = pd.factorize(m["adduct"].astype(object))
        else:
            a_codes, a_names = np.full(len(m), -1), []
        a_table = np.array([ADDUCTS.index(normalise_adduct(a)) if normalise_adduct(a) in ADDUCT_DELTA else -1 for a in a_names] + [-1])
        adduct = a_table[a_codes]
        self.row_adduct = np.where(adduct >= 0, adduct, np.where(pol >= 0, len(ADDUCTS) - 2, len(ADDUCTS) - 1)).astype(np.int64)
        said = np.array([normalise_adduct(a) or "none" for a in a_names] + ["none"], dtype=object)[a_codes]
        self.adducts = pd.Series(said, dtype=object).value_counts().to_dict()     # as the file writes them, for the log
        if enveda or "instrument_type" not in m:
            self.row_inst = np.zeros(len(m), np.int64)
        else:
            i_codes, i_names = pd.factorize(m["instrument_type"].astype(object))
            self.row_inst = np.array([instrument_family(v) for v in i_names] + [3], np.int64)[i_codes]
        code = pd.Series(self.row_molecule, dtype=object).map({x: i for i, x in enumerate(self.molecules)}).to_numpy(np.int64)
        self._rows = np.argsort(code, kind="stable")
        self._off = _offsets(np.bincount(code, minlength=len(self.molecules)))

    def rows_of(self, i: int) -> np.ndarray:
        return self._rows[self._off[i] : self._off[i + 1]]

    def query_rows(self, i: int, max_spec: int) -> np.ndarray:
        """The spectra that play the query (casmi26.zero.encoder.Data.query_rows; a query file is one library): the ones
        with one of the test's adducts when there are any, at most max_spec spread over adducts and energies."""
        rows = self.rows_of(i)
        if not len(rows):
            return rows
        like_test = self.row_adduct[rows] < N_TEST_ADDUCTS
        if like_test.any():
            rows = rows[like_test]
        if len(rows) > max_spec:
            rows = rows[np.lexsort((rows, self.row_energy[rows], self.row_adduct[rows]))]
            rows = rows[np.linspace(0, len(rows) - 1, max_spec).round().astype(np.int64)]
        return rows

    def tokens(self, rows: np.ndarray, cfg) -> dict:
        from casmi26.zero.encoder import Data

        return Data.tokens(self, rows, cfg)                                  # the very code that reads the cache

    def query(self, lib: libev.Library, rows: np.ndarray) -> libev.Query:
        """The query as the library compares it (casmi26.zero.libev.Library.query, on this file's spectra)."""
        rows = np.asarray(rows, np.int64)
        lens = self.off[rows + 1] - self.off[rows]
        gather = _ranges(self.off[rows], lens)
        sp = lib.ready(Spectra(_offsets(lens), np.asarray(self.mz[gather], np.float32), np.asarray(self.it[gather], np.float32)))
        return libev.Query(sp, self.row_adduct[rows], self.row_pol[rows], self.row_inst[rows])


# ---- the encoder ------------------------------------------------------------------------------------
def load_encoder(ckpt, device: str | None = None):
    """(model, its Config, the device, the checkpoint's own notes); refuses a model taught other conventions."""
    import torch

    from casmi26.zero.encoder import Config, build_model

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta = state.get("meta") or {}
    for name, here in (("adducts", ADDUCTS), ("clean", CLEAN), ("nbits", zfp.NBITS)):
        if name in meta and meta[name] != here:
            raise ValueError(f"{ckpt} was trained with {name} = {meta[name]}, this code has {here}")
    cfg = Config(**state["cfg"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), cfg, dev, {k: state.get(k) for k in ("step", "copy", "seed", "minutes")}


def encode(model, cfg, dev, toks: list, batch: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(z, e, the query's mass) of every query, given as its tokens (casmi26.zero.encoder.embed, on a query file). z and
    e are rounded to half precision, as the panel's predictions the rankers learnt on were."""
    import torch

    from casmi26.zero.encoder import collate, run_model, to_device

    order = np.argsort([len(t["mz"]) for t in toks], kind="stable")
    z = np.zeros((len(toks), cfg.nbits), np.float32)
    e = np.zeros((len(toks), cfg.emb), np.float32)
    amp = dev.type == "cuda"
    with torch.no_grad():
        for a in range(0, len(order), batch):
            idx = order[a : a + batch]
            b = to_device({k: torch.from_numpy(v) for k, v in collate([toks[j] for j in idx]).items()}, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                zz, ee, _ = run_model(model, b)
            z[idx], e[idx] = zz.float().cpu().numpy(), ee.float().cpu().numpy()
    return z.astype(np.float16).astype(np.float32), e.astype(np.float16).astype(np.float32), np.array([t["mass"] for t in toks], np.float64)


# ---- the two sets of candidates ---------------------------------------------------------------------
class _Open:
    """The panel of a real query: nothing is hidden from any lane (casmi26.zero.lanes._lane asks)."""

    def __init__(self, n: int):
        self.frame = pd.DataFrame({"mol": np.arange(n)})

    def hidden(self, i, world, source, fps, key14=None, mol=None) -> np.ndarray:
        return np.zeros(len(np.atleast_2d(fps)), bool)


_PLAN = {(2, "nothing"): ["T"], (3, "nothing"): ["T"]}


def propose_known(pack, coconut, tower, z, e, qmass, todo, order: str, top: int, ppm: float, procs: int, failed: list | None = None):
    """Lane 2 of casmi26.zero.lanes on real queries: (the proposals, the window's size per query, the known table)."""
    known = lanes.known_table(pack, coconut, qmass[todo], ppm, procs)
    emb = tower(known["fp"]) if len(known["fp"]) else np.zeros((0, tower.size), np.float32)
    panel, parts, n = _Open(len(qmass)), [], np.zeros(len(qmass), np.int64)
    for i in todo:
        try:
            lo, hi = np.searchsorted(known["mass"], [qmass[i] * (1 - ppm * 1e-6), qmass[i] * (1 + ppm * 1e-6)])
            if hi > lo:
                sl = slice(lo, hi)
                s = lanes.window_scores(known["fp"][sl], emb[sl], z[i], e[i], tower)
                rows, stat = lanes._lane(panel, int(i), 2, s, known["key14"][sl], known["mol"][sl], known["smiles"][sl], known["fp"][sl],
                                         _PLAN, top, order)
                parts += rows
                n[i] = stat["n"]
        except Exception as err:  # noqa: BLE001
            _guard(failed, i, "known structures", err)
    return parts, n, known


def propose_pubchem(pubchem, tower, z, e, qmass, todo, order: str, top: int, ppm: float, procs: int, chunk: int = 32, start: float = 0.0,
                    failed: list | None = None):
    """Lane 3 of casmi26.zero.lanes on real queries: (the proposals, the window's size per query, structures read)."""
    from casmi26.databases import load_windows

    panel, parts, n, n_read = _Open(len(qmass)), [], np.zeros(len(qmass), np.int64), 0
    by_mass = todo[np.argsort(qmass[todo], kind="stable")]
    for c in range(0, len(by_mass), chunk):
        ids = by_mass[c : c + chunk]
        try:
            db = load_windows(pubchem, qmass[ids], ppm)
            if not len(db.mass):
                continue
            fps, ok = zfp.packed_many(db.smiles.tolist(), procs)
            emb = tower(fps)
            keys = lanes._keys(db.key14 if db.key14 is not None else np.full(len(db.mass), None, dtype=object), db.smiles)
        except Exception as err:  # noqa: BLE001
            if failed is None or c == 0:                                     # the first chunk: the lane itself is broken
                raise
            for i in ids:
                _guard(failed, i, "PubChem (its chunk of windows)", err)
            continue
        n_read += len(fps)
        for i in ids:
            try:
                idx = db.window(qmass[i], ppm)
                idx = idx[ok[idx]]
                if len(idx):
                    s = lanes.window_scores(fps[idx], emb[idx], z[i], e[i], tower)
                    rows, stat = lanes._lane(panel, int(i), 3, s, keys[idx], None, db.smiles[idx], fps[idx], _PLAN, top, order)
                    parts += rows
                    n[i] = stat["n"]
            except Exception as err:  # noqa: BLE001
                _guard(failed, i, "PubChem", err)
        if (c // chunk) % 4 == 0:
            _log(f"PubChem: {min(c + chunk, len(by_mass)):,} of {len(by_mass):,} queries, {n_read:,} structures read", start)
    return parts, n, n_read


def sets(parts: list) -> pd.DataFrame:
    """The lanes' proposals as the two sets of the evidence table: K as lane 2 gave it, P = lane 3 without what K holds."""
    rows = lanes._frame(parts)
    rows["mol"] = rows["mol"].astype(np.int64)
    k = rows[rows["lane"] == 2].drop_duplicates(["mol", "key14"])
    p = rows[rows["lane"] == 3].drop_duplicates(["mol", "key14"])
    p = p.merge(k[["mol", "key14"]].assign(_known=True), on=["mol", "key14"], how="left")
    p = p[p["_known"].isna()].drop(columns="_known")
    return pd.concat([k.assign(set="K"), p.assign(set="P")], ignore_index=True)[["mol", "set", "lane", "key14", "smiles", "s_fp", "s_emb"]]


# ---- the library's evidence -------------------------------------------------------------------------
def evidence(lib: libev.Library, store: Store, queries: list, t: pd.DataFrame, of_key: dict, failed: list | None = None
             ) -> tuple[pd.DataFrame, int]:
    """lib_best, lib_mean, lib_same of every K candidate the training file measured (NaN elsewhere), aligned with t; and
    the pairs left out as copies of a query spectrum."""
    data = lib.data
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    out = np.full((len(t), len(LIB)), np.nan, np.float32)
    cand = t["key14"].map(of_key).map(index).to_numpy(np.float64)            # the candidate's molecule in the library
    use = np.flatnonzero((t["set"] == "K").to_numpy() & np.isfinite(cand))
    copies = 0
    for i, pos in pd.Series(use).groupby(t["mol"].to_numpy()[use]):
        pos = pos.to_numpy()
        try:
            q = store.query(lib, queries[int(i)])
            who = np.unique(cand[pos]).astype(np.int64)
            groups = [lib.pick(data.rows_of(int(c)), q) for c in who]
            got = [j for j, g in enumerate(groups) if len(g)]
            if not got or not len(q.spectra):
                continue
            ev, left = lib.evidence(q, [groups[j] for j in got])
            value = dict(zip(who[got].tolist(), ev[:, : len(LIB)]))
        except Exception as err:  # noqa: BLE001
            _guard(failed, i, "library", err)
            continue
        copies += left
        for r in pos:
            v = value.get(int(cand[r]))
            if v is not None:
                out[r] = v
    return pd.DataFrame(out, columns=LIB, index=t.index), copies


# ---- the fragments' evidence ------------------------------------------------------------------------
def _frag_one(job) -> tuple:
    i, smiles = job
    try:
        frs = [zfrag.pieces(x) for x in smiles]
        cols = zfrag.columns(frs, zfrag.spectra_of(_FRAG["store"], _FRAG["queries"][i]))
        return i, np.column_stack([cols, np.array([zfrag.mass_of(f) for f in frs], np.float64)]), None
    except Exception as err:  # noqa: BLE001
        return i, None, f"{type(err).__name__}: {err}"


def fragment_evidence(store: Store, queries: list, t: pd.DataFrame, procs: int = 1, failed: list | None = None) -> np.ndarray:
    """casmi26.zero.frag for every row of the table: [rows, FRAG] (the bench: casmi26.zero.frag.run, per structure as
    written). A molecule that breaks loses the fragments' evidence only."""
    out = np.full((len(t), len(FRAG)), np.nan)
    mol, smiles = t["mol"].to_numpy(), t["smiles"].to_numpy(dtype=object)
    jobs, where = [], {}
    for i, rows in pd.Series(np.arange(len(t))).groupby(mol, sort=True):
        rows = rows.to_numpy()
        uniq, inv = np.unique(smiles[rows].astype(str), return_inverse=True)
        jobs.append((int(i), uniq.tolist()))
        where[int(i)] = (rows, inv)
    _FRAG.update(store=store, queries=queries)
    try:
        if procs > 1 and len(jobs) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs) as pool:
                results = list(pool.imap_unordered(_frag_one, jobs, chunksize=2))
        else:
            results = [_frag_one(job) for job in jobs]
    finally:
        _FRAG.clear()
    for i, cols, err in sorted(results, key=lambda r: r[0]):
        if err is not None:
            _guard(failed, i, "fragments", RuntimeError(err))
            continue
        rows, inv = where[i]
        out[rows] = cols[inv]
    return out


# ---- the pack ---------------------------------------------------------------------------------------
def read_pack(pack: Path) -> dict:
    """What the bench fixed for Kaggle: the lanes' parameters (bench.json) and the rankers' (rank.json)."""
    out = {"order": "logit", "top": TOP, "top_known": TOP, "ppm": PPM, "features": dict(table.FEATURES),
           "kaggle": {"K": {"by": "encoder", "temperature": 1.0}, "P": {"by": "encoder", "temperature": 1.0}, "encoder_column": "logit",
                      "priors": {"K": bench.QUOTA["A"] + bench.QUOTA["B"], "P": bench.QUOTA["C"] * 0.5}}, "found": []}
    if (pack / "bench.json").exists():
        b = json.loads((pack / "bench.json").read_text())
        out["order"] = b.get("order", out["order"])
        for name in ("top", "top_known", "ppm"):
            out[name] = (b.get("params") or {}).get(name, out[name])
        out["fold_scales"] = (b.get("params") or {}).get("scales")
        out["found"].append("bench.json")
    if (pack / "rank.json").exists():
        r = json.loads((pack / "rank.json").read_text())
        out["kaggle"], out["features"] = r["kaggle"], r["features"]
        out["temperature"] = r.get("temperature", {})
        out["bench_board"] = {name: v.get("board") for name, v in (r.get("variants") or {}).items()}
        out["found"].append("rank.json")
    return out


def _softmax(s: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    from casmi26.zero.rank import softmax

    return softmax(s, starts, sizes)


# ---- the whole thing --------------------------------------------------------------------------------
def run(test, pack, out, pubchem=None, which: str = "main", procs: int = 4, limit: int = 0, errors: str = "molecule",
        device: str | None = None, enveda: bool = True) -> dict:
    if which not in LISTS:
        raise ValueError(f"--list is one of {LISTS}, not {which!r}")
    if errors not in ERRORS:
        raise ValueError(f"--errors is one of {ERRORS}, not {errors!r}")
    start = time.time()
    pack, out = Path(pack), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    info: dict = {"list": which, "errors": errors, "fallbacks": []}
    failed: list | None = None if errors == "raise" else []                 # (molecule, step, what happened)

    def fallback(step: str, err: Exception, instead: str) -> None:
        if errors != "stage":
            raise err
        traceback.print_exc()
        info["fallbacks"].append(step)
        print(f"ZINFER FALLBACK: {step} failed ({type(err).__name__}: {err}): {instead}", flush=True)

    cfgp = read_pack(pack)
    kag, order = cfgp["kaggle"], cfgp["order"]
    for name in ("bench.json", "rank.json"):
        if name not in cfgp["found"]:
            fallback(f"{name} of the pack", FileNotFoundError(str(pack / name)), "the code's defaults")

    # ---- the queries
    store = Store(test, enveda)
    names = store.molecules[:limit] if limit else store.molecules
    n = len(names)
    import torch

    torch.set_num_threads(max(1, procs))
    model, cfg, dev, note = load_encoder(pack / "enc_all.pt", device)
    queries = [store.query_rows(i, cfg.max_spec) for i in range(n)]            # what the encoder reads
    # what the library and the table read (the bench: casmi26.zero.libev.MAX_SPEC; the same spectra with the encoder as trained)
    asked_lib = queries if cfg.max_spec == libev.MAX_SPEC else [store.query_rows(i, libev.MAX_SPEC) for i in range(n)]
    asked = np.array([len(q) > 0 for q in queries], bool)
    n_spec = np.array([len(store.rows_of(i)) for i in range(n)], np.int64)
    _log(f"{store.n_file:,} spectra of {len(store.molecules):,} molecules in {test}; {len(store.file_row):,} spectra with peaks; "
         f"{int(asked.sum()):,} of {n:,} molecules have a query", start)
    z = np.zeros((n, cfg.nbits), np.float32)
    e = np.zeros((n, cfg.emb), np.float32)
    qmass = np.full(n, np.nan)
    toks = {}
    for i in np.flatnonzero(asked):
        try:
            toks[int(i)] = store.tokens(queries[i], cfg)
        except Exception as err:  # noqa: BLE001
            _guard(failed, i, "query", err)
    todo = np.array(sorted(toks), np.int64)
    if len(todo):
        z[todo], e[todo], qmass[todo] = encode(model, cfg, dev, [toks[int(i)] for i in todo])
    todo = todo[np.isfinite(qmass[todo])]
    del toks
    tower = lanes.Tower(pack / "enc_all.pt", str(dev))
    scales = {"fp": tower.scale_fp, "emb": tower.scale_emb}
    del model
    _log(f"encoder {note.get('copy')} copy, step {note.get('step')}, on {dev}: scales fp {scales['fp']:.3g}, emb {scales['emb']:.3g}"
         + (f" (the fold copy's: fp {cfgp['fold_scales']['fp']:.3g}, emb {cfgp['fold_scales']['emb']:.3g})" if cfgp.get("fold_scales") else ""),
         start)

    # ---- the two sets
    coconut = pack / "coconut.parquet"
    if not len(todo):
        raise RuntimeError(f"no molecule of {test} has a spectrum the encoder can read")
    parts, n2, known = propose_known(pack, coconut if coconut.exists() else None, tower, z, e, qmass, todo, order, cfgp["top_known"],
                                     cfgp["ppm"], procs, failed)
    _log(f"known structures in the queries' windows: {len(known['mass']):,} ({int(pd.notna(known['mol']).sum()):,} of the training file)"
         + ("" if coconut.exists() else "; NO COCONUT in the pack"), start)
    n3, n_read = np.zeros(n, np.int64), 0
    pubchem = Path(pubchem) if pubchem else pack / "pubchem_smiles.parquet"
    if which == "main":
        try:
            if not pubchem.exists():
                raise FileNotFoundError(str(pubchem))
            more, n3, n_read = propose_pubchem(pubchem, tower, z, e, qmass, todo, order, cfgp["top"], cfgp["ppm"], procs, start=start,
                                               failed=failed)
            parts += more
        except Exception as err:  # noqa: BLE001
            fallback("the PubChem lane", err, "the known structures only")
    t = sets(parts)
    del parts

    # ---- the library's evidence
    t[LIB] = np.float32(np.nan)
    copies = 0
    try:
        from casmi26.zero.encoder import Data

        lib = libev.Library(Data(pack / "lib" if (pack / "lib" / "meta.json").exists() else pack))
        st = pd.read_parquet(pack / "molecules.parquet", columns=["inchikey14", "mol"])
        ev, copies = evidence(lib, store, asked_lib, t, dict(zip(st["inchikey14"], st["mol"])), failed)
        t[LIB] = ev
    except Exception as err:  # noqa: BLE001
        fallback("the library's evidence", err, "no candidate has a reference spectrum")

    # ---- the columns
    peaks = np.array([int((store.off[q + 1] - store.off[q]).sum()) if len(q) else 0 for q in asked_lib], np.float32)
    tims = np.array([float(len(q) > 0 and (store.row_inst[q] == 0).all()) for q in asked_lib], np.float32)
    t = t.sort_values(["mol", "set", "key14"], kind="stable").reset_index(drop=True)
    t["gid"] = pd.factorize(pd.MultiIndex.from_frame(t[["mol", "set"]]))[0].astype(np.int32)
    rel = table.relative(t["gid"].to_numpy(), t["s_fp"].to_numpy(), t["s_emb"].to_numpy(), scales, {c: t[c].to_numpy() for c in LIB})
    for name, v in rel.items():
        t[name] = v
    mol = t["mol"].to_numpy()
    t["q_nspec"] = np.array([len(q) for q in asked_lib], np.float32)[mol]
    t["q_peaks"], t["q_tims"], t["q_mass"] = peaks[mol], tims[mol], qmass[mol].astype(np.float32)
    t["n_known"], t["n_pub"] = np.log1p(n2).astype(np.float32)[mol], np.log1p(n3).astype(np.float32)[mol]

    # ---- the fragments' evidence, when a ranker of the pack reads it
    if any(c in table.FRAG for kind in ("K", "P") for c in cfgp["features"].get(kind, [])):
        got = np.full((len(t), len(FRAG)), np.nan)
        try:
            got = fragment_evidence(store, asked_lib, t, procs, failed)
        except Exception as err:  # noqa: BLE001
            fallback("the fragments' evidence", err, "no candidate has it")
        for j, name in enumerate(FRAG):
            t[name] = got[:, j].astype(np.float64 if name == "cand_mass" else np.float32)
        for name, v in table.fragment_columns(t["gid"].to_numpy(), got[:, 0], got[:, len(FRAG) - 1], qmass[mol]).items():
            t[name] = v
        info["fragments"] = {"with_value": round(float(np.isfinite(got[:, 0]).mean()), 4) if len(t) else 0.0, "structures": int(len(t))}
        _log(f"fragments: {info['fragments']['with_value']:.1%} of {len(t):,} candidates have a value", start)

    # ---- the rankers and the gate
    base = kag.get("encoder_column", "logit")
    t["score"] = np.nan_to_num(t[base].to_numpy(np.float64), nan=-50.0)       # the encoder's own order, until a ranker speaks
    t["final"], t["prob"] = np.nan, np.nan
    by = {}
    for kind in ("K", "P"):
        sel = (t["set"] == kind).to_numpy()
        by[kind], temp = "encoder", float((cfgp.get("temperature") or {}).get(f"encoder_{kind}", 1.0) or 1.0)
        if sel.any() and kag[kind]["by"] == "ranker":
            try:
                import lightgbm as lgb

                booster = lgb.Booster(model_file=str(pack / f"rank_{kind}.txt"))
                feats = list(cfgp["features"][kind])
                if booster.feature_name() != feats:
                    raise ValueError(f"rank_{kind}.txt reads {booster.feature_name()}, rank.json says {feats}")
                t.loc[sel, "score"] = booster.predict(t.loc[sel, feats].to_numpy(np.float32), num_threads=max(1, procs))
                by[kind], temp = "ranker", float(kag[kind]["temperature"] or 1.0)
            except Exception as err:  # noqa: BLE001
                fallback(f"the {kind} ranker", err, "the encoder's order in that set")
        elif kag[kind]["by"] != "ranker":
            temp = float(kag[kind]["temperature"] or temp)
        if sel.any():
            starts, sizes = table.groups(t.loc[sel, "gid"].to_numpy())
            p = _softmax(t.loc[sel, "score"].to_numpy(np.float64) / temp, starts, sizes)
            t.loc[sel, "prob"] = float(kag["priors"][kind]) * p
        info[f"{kind}_by"], info[f"{kind}_temperature"] = by[kind], temp
    if which == "main":
        t["final"] = np.log(np.maximum(t["prob"].to_numpy(np.float64), 1e-300))
    elif which == "known":
        t["final"] = np.where(t["set"] == "K", t["score"], np.nan)
    else:
        t["final"] = np.where(t["set"] == "K", t["lib_best"].to_numpy(np.float64), np.nan)
    rows = t[np.isfinite(t["final"])].sort_values(["mol", "final"], ascending=[True, False], kind="stable").reset_index(drop=True)
    rows["r"] = rows.groupby("mol", sort=False).cumcount() + 1

    # ---- one structure per metric key, at most 25
    cache = bench.KeyCache()
    cache.seed(known["smiles"], known["metric_key"])
    total = rows.groupby("mol").size().to_dict()
    lists, need = {}, set(total)
    for depth in (SHORT, 4 * SHORT, None):
        part = rows[rows["mol"].isin(need)] if depth is None else rows[rows["mol"].isin(need) & (rows["r"] <= depth)]
        part = part.assign(metric_key=cache.get(part["smiles"], procs))
        for i, g in part[part["metric_key"].notna()].drop_duplicates(["mol", "metric_key"]).groupby("mol", sort=False):
            if len(g) >= GUESSES or depth is None or total[i] <= depth:
                lists[int(i)] = g.head(GUESSES)
                need.discard(i)
        need -= {i for i in need if depth is None or total[i] <= depth}       # nothing readable among all its candidates
        if not need:
            break
    _log(f"metric keys: {cache.new:,} computed", start)

    from casmi26.submission import build, validate, write

    cands = {names[i]: g["smiles"].tolist() for i, g in lists.items()}
    keys = {names[i]: g["metric_key"].tolist() for i, g in lists.items()}
    sub = build(cands, list(names), keys=keys)
    validate(sub, list(names))
    write(sub, out)

    # ---- what was done, for the log and for a later look
    best = rows[rows["r"] == 1].set_index("mol")
    length = np.array([len(lists[i]) if i in lists else 0 for i in range(n)])
    top_lib = t[t["set"] == "K"].groupby("mol")["lib_best"].max().reindex(range(n))
    measured = t[(t["set"] == "K") & t["lib_best"].notna()].groupby("mol").size().reindex(range(n)).fillna(0)
    info.update(
        molecules=n, spectra=int(store.n_file), spectra_with_peaks=int(len(store.file_row)), with_query=int(asked.sum()),
        more_than_max_spec=int((n_spec > cfg.max_spec).sum()), energy_known=round(store.energy_known, 4),
        adducts={str(k): int(v) for k, v in store.adducts.items()}, polarity={str(k): int(v) for k, v in
                                                                             pd.Series(store.row_pol).value_counts().items()},
        other_adduct_spectra=int((store.row_adduct >= N_TEST_ADDUCTS).sum()),
        query_mass={"min": float(np.nanmin(qmass)) if len(todo) else None, "median": float(np.nanmedian(qmass)) if len(todo) else None,
                    "max": float(np.nanmax(qmass)) if len(todo) else None},
        encoder=note, scales=scales, order=order, device=str(dev),
        known_window={"median": float(np.median(n2[todo])) if len(todo) else 0.0, "empty": int((n2[todo] == 0).sum())},
        pubchem_window={"median": float(np.median(n3[todo])) if len(todo) else 0.0, "empty": int((n3[todo] == 0).sum()), "read": int(n_read)},
        library={"molecules_with_a_measured_candidate": int((measured > 0).sum()), "strong_match": int((top_lib >= STRONG).sum()),
                 "strong": STRONG, "copies_left_out": int(copies)},
        first_from={str(k): int(v) for k, v in best["set"].value_counts().items()},
        first_probability={"median": float(best["prob"].median()) if len(best) else None,
                           "under_0.1": int((best["prob"] < 0.1).sum())} if which == "main" else None,
        list_length={"full": int((length == GUESSES).sum()), "empty": int((length == 0).sum()), "median": float(np.median(length)) if n else 0.0},
        priors=kag["priors"], pack=pack.name, pubchem=pubchem.name if n_read else None, seconds=round(time.time() - start, 1),
        failed=[{"molecule": str(names[i]), "step": step, "error": text} for i, step, text in (failed or [])])
    keep = rows.drop(columns=["gid"])
    keep.insert(0, "molecule_id", np.array(names, dtype=object)[keep["mol"].to_numpy()].astype(str))
    keep.to_parquet(out.with_name("zinfer_candidates.parquet"), index=False)
    out.with_name("zinfer.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    for line in lines(info):
        print(line, flush=True)
    for f in info["failed"][:10]:
        print(f"ZINFER molecule {f['molecule']}: {f['step']} failed ({f['error'][:200]})", flush=True)
    print(f"ZINFER molecules that broke a step: {len(info['failed'])} | steps that fell back: {len(info['fallbacks'])}", flush=True)
    print(f"ZINFER SUBMISSION written: {out.parent.name}/{out.name} ({n:,} molecules, list {which})", flush=True)
    return info


def lines(info: dict) -> list[str]:
    lib, kw, pw, ln = info["library"], info["known_window"], info["pubchem_window"], info["list_length"]
    n = max(info["molecules"], 1)
    out = [f"ZINFER {info['molecules']:,} molecules, {info['spectra']:,} spectra ({info['spectra_with_peaks']:,} with peaks); "
           f"{info['with_query']:,} molecules have a query, {info['more_than_max_spec']:,} more spectra than the encoder reads; collision "
           f"energy known for {info['energy_known']:.0%}; spectra with an adduct outside the test's ten: {info['other_adduct_spectra']:,}",
           "ZINFER adducts: " + ", ".join(f"{k} {v:,}" for k, v in sorted(info["adducts"].items(), key=lambda kv: -kv[1])[:12])
           + " | polarity: " + ", ".join(f"{k} {v:,}" for k, v in info["polarity"].items()),
           f"ZINFER windows: known structures median {kw['median']:.0f} ({kw['empty']:,} queries with none); "
           + (f"PubChem median {pw['median']:.0f} ({pw['empty']:,} with none; {pw['read']:,} structures read)" if info["list"] == "main"
              else f"PubChem is not read for the list {info['list']}"),
           f"ZINFER library: {lib['molecules_with_a_measured_candidate']:,} molecules have a candidate the training file measured "
           f"({lib['molecules_with_a_measured_candidate'] / n:.1%}); {lib['strong_match']:,} with a similarity of {lib['strong']} or more "
           f"({lib['strong_match'] / n:.1%}; the board's share of world A is read as {bench.QUOTA['A']:.0%}); {lib['copies_left_out']:,} pairs left "
           f"out as copies of a query spectrum",
           *([f"ZINFER fragments: {info['fragments']['with_value']:.1%} of the {info['fragments']['structures']:,} candidates have the "
              f"evidence of their own pieces"] if info.get("fragments") else []),
           f"ZINFER list {info['list']}: " + (f"K by its {info.get('K_by')}, P by its {info.get('P_by')}" if info["list"] == "main" else
                                              f"K by its {info.get('K_by')}" if info["list"] == "known" else "by the library's similarity")
           + "; the first candidate comes from "
           + (", ".join(f"{k} {v:,} ({v / n:.1%})" for k, v in info["first_from"].items()) or "nowhere")
           + (f"; its probability under the board's shares: median {info['first_probability']['median']:.3f}, under 0.1 for "
              f"{info['first_probability']['under_0.1']:,}" if info.get("first_probability") and info["first_probability"]["median"] is not None
              else ""),
           f"ZINFER lists: {ln['full']:,} with {GUESSES} structures, {ln['empty']:,} empty (a molecule without a list gets one carbon atom), "
           f"median length {ln['median']:.0f} | {info['seconds']:.0f} s on {info['device']}"]
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pubchem", default=None); ap.add_argument("--list", dest="which", choices=LISTS, default="main")
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--errors", choices=ERRORS, default="molecule"); ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    run(a.test, a.pack, a.out, a.pubchem, a.which, a.procs, a.limit, a.errors, a.device)


if __name__ == "__main__":
    cli()
