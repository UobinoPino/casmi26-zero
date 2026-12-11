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
           (casmi26.zero.frag), what the judge makes of it (casmi26.zero.judge, the pack's judge_all.pt) and how well
           the spectrum the simulator predicts for the candidate fits them (casmi26.zero.sim, the pack's sim_all.pt;
           when the bench's table was made of several simulators, casmi26.zero.table --sims, also sim_all_2.pt, ...:
           the columns are then the ones that table has, the mean of the simulators and what comes free with them)
  columns  casmi26.zero.table.relative, and what the query looks like
  rankers  rank_K.txt and rank_P.txt (casmi26.zero.rank), each with its temperature
  gate     P(candidate) = P(the answer is in its set) x softmax inside its set; the list is the candidates by that
           probability, one per metric key
--list known gives the K set alone by its ranker, --list library the candidates with a reference spectrum by their
similarity: the two lists that tell, on the board, how much of the test each lane holds.
--list derived is the main list with a third set through the same gate:
  D        the derivatives of the known structures nearest to the query (lane 4, casmi26.zero.lane4, with the parents
           chosen as the bench chose them), what K and P hold left out, by rank_D.txt
so that a submission of `derived` next to one of `main` says what lane 4 is worth on the board.
--list chain is the main list through a gate that reads the sets, when the pack holds a chain of casmi26.zero.gate
(cluster/zero_pack.sh with ZPACK_GATE): P(the answer is in the set) is then what the chain says of that query's sets,
at the pack's strength (the geometric mean with the constants), instead of the same constant for every query. --list
chain4 is `derived` through that gate. A pack that holds a chain makes every list that goes through the gate say what
the chain reads of the file (ZINFER gate); main and derived keep the constants, and are the lists they were.
--list pub is the main list with the public column, when the pack holds one (casmi26.zero.pubcol; cluster/zero_pack.sh
with ZPACK_PUB=1): the known candidates' scores take, after their ranker, how alike the query's [M+H]+ spectra and the
spectrum a public simulator predicted for the candidate are (the pack's store, read with numpy), with the three numbers
the bench fitted (the pack says on which role's sets). A pack that holds the column makes every list that goes through
the gate say what it would move (ZINFER public column); only pub and the two lists below follow it.
--list chainpub and --list chain4pub are chain and chain4 with that column, for a pack that holds both a chain and the
column: the column changes the known candidates' chances inside their set, the chain says what the sets are worth, as
it does without the column (it reads the sets as the lab did: by the encoder's order, or by the rankers' own scores).
--after names steps of casmi26.zero.after, which order the finished lists again by evidence no ranker reads: net (the
file as a network of related molecules), adducts (which adducts a molecule showed and which it did not), uniq (one
structure, one molecule) and synth (the training file's synthetic compounds go to the end). They need nothing the pack
does not hold. No structure enters or leaves a list. The list as the gate left it is written next to the submission
(submission_before.csv): it is the one the cluster rehearsed. The log says what every step moved (ZINFER after).

    python -m casmi26.zero.infer --test test.parquet --pack PACK --out submission.csv [--pubchem pubchem_smiles.parquet]
        [--list main|known|library|derived|chain|chain4|pub|chainpub|chain4pub] [--after net,uniq] [--procs 4] [--limit N] [--errors molecule|raise|stage] [--hours H]
--hours is the time the run may take (Kaggle stops a notebook at nine hours and gives no score). The two steps that
cost a query at a time are then held to it: the candidates' pieces, and lane 4 with the pieces of its derivatives,
which come last so that the main list is whole before any derivative is asked for. When the time is short, the
queries not reached (a random draw) lose that step and are counted (ZINFER TIME SHORT); the last 15% of the time is
kept for the rankers, the metric keys and the files. Under a limit a worker the system killed is seen at once (the
pool puts another in its place): the molecule it took with it is asked again, twice at most, and only then left out.
A step also stops waiting when no answer has come for a quarter of an hour (and for eight times the longest wait so
far), and asks once more for what is missing. Without a limit nothing is cut. A run that is not cut gives the same lists
with or without it.
PACK (cluster/zero_pack.sh): enc_all.pt, rank_K.txt, rank_P.txt, rank.json, bench.json, molecules.parquet (the split's),
coconut.parquet, the training spectra (the cache of casmi26.zero.encdata, in PACK itself or in PACK/lib) and, when the
rankers read the judge, judge_all.pt; when they read the simulator, sim_all.pt (and sim_all_2.pt, ... when the table
was made of several: table.json names them); for the list derived, rank_D.txt; for
the lists chain and chain4, gate.json and the chain's models (gate_LIST_BY_SET.txt).
--errors says what an error may cost. molecule (the default, Kaggle's): a molecule that breaks a step loses that step
and is counted, a step that breaks as a whole stops the run, because a list that silently lacks a lane would be read on
the board as that lane's worth. raise: the first error stops the run. stage: a step that fails falls back on what the
steps before it gave and says so (FALLBACK). Next to the submission: zinfer_candidates.parquet (every candidate of every
molecule with its columns, in the list's order) and zinfer.json. The log ends with the lines to read (ZINFER). Two of
them are about the file and change no list: ZINFER masses (how far apart the masses are that the adducts of one molecule
give, and the first structure's mass against the query's: whether the mass window could be narrower on this file) and
ZINFER expects (what the list, whichever it is, would score if the gate's probabilities were right: next to the score
the board gives, it says whether the shares the gate assumes hold for the file).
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
from casmi26.zero import after as zafter
from casmi26.zero import docs as zdocs
from casmi26.zero import evid as zevid
from casmi26.zero import isdb as zisdb
from casmi26.zero import nplike as znp
from casmi26.zero import bench, lanes, libev, table
from casmi26.zero import extlib as zext
from casmi26.zero import frag as zfrag
from casmi26.zero import fp as zfp
from casmi26.zero.encdata import ADDUCTS, CLEAN, instrument_family

LISTS = ("main", "known", "library", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub")
GATED = ("main", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub")   # the lists that read PubChem and go through the gate
FOLLOWS = {"chain": "main", "chain4": "derived"}             # the lists that follow the pack's chain, and the list whose sets each has
WITH_PUB = {"pub": "main", "chainpub": "chain", "chain4pub": "chain4"}   # the lists that follow the pack's public column, and the list each is without it
ERRORS = ("molecule", "raise", "stage")
PPM, TOP, SHORT, GUESSES = 10.0, 300, 50, 25
TAIL = 0.15         # the share of a run's time kept for what follows the steps that may be cut
DEARER = 1.25       # a derivative's pieces are counted this much dearer than a K or P candidate's were, when lane 4 is given its time
STALL = 900.0       # seconds without any answer after which a step that has a time limit stops waiting for the molecules still out
SLOWER = 8.0        # ... or this many times the longest wait between two answers so far, when that is longer
AGAIN = 2           # times the molecules a pool lost with a worker the system killed are asked again, in a pool of their own
N_TEST_ADDUCTS = len(ADDUCTS) - 2
LIB = ["lib_best", "lib_mean", "lib_same"]
BEFORE = "submission_before.csv"   # with --after: the list as the gate left it, next to the submission
STRONG = 0.7        # a library similarity that reads as "the training file measured this molecule" (for the log only)
FRAG = [*zfrag.COLUMNS, "cand_mass"]
SIM_STATS = [name for _, name in table.SIM_JOIN]     # what a pack whose table was made with --sims gives a candidate, per simulator's stat
_FRAG: dict = {}    # what the workers of fragment_evidence read (set before the pool forks)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


class Clock:
    """What every step of a run took and, when the run has a limit (hours), the room left for a step that may be cut."""

    def __init__(self, hours: float = 0.0, start: float | None = None):
        self.start = self.last = time.time() if start is None else start
        self.limit = 3600.0 * float(hours) if hours and hours > 0 else None
        self.steps: dict = {}

    def mark(self, step: str) -> float:
        """The time since the last mark goes to `step`; returns it."""
        now = time.time()
        took, self.last = now - self.last, now
        self.steps[step] = self.steps.get(step, 0.0) + took
        return took

    def room(self) -> float | None:
        """The seconds a step that may be cut can take from now on (None: all it needs)."""
        if self.limit is None:
            return None
        return max(0.0, (1.0 - TAIL) * self.limit - (time.time() - self.start))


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

    def pform_labels(self) -> dict:
        """The subformula of every peak (casmi26.zero.pform), read from the spectra as the training's were: Data.tokens
        asks for them when an encoder reads them (pform 1). One process: the file is a few hundred molecules."""
        from casmi26.zero import pform as zpf

        start = time.time()
        self.pf_peak, self.pf_hit, self.pf_row, info = zpf.label(self, procs=1, start=start)
        info["minutes"] = round((time.time() - start) / 60.0, 2)
        for line in zpf.lines(info, "query file"):
            print(line, flush=True)
        return info

    def query(self, lib: libev.Library, rows: np.ndarray) -> libev.Query:
        """The query as the library compares it (casmi26.zero.libev.Library.query, on this file's spectra)."""
        rows = np.asarray(rows, np.int64)
        lens = self.off[rows + 1] - self.off[rows]
        gather = _ranges(self.off[rows], lens)
        sp = lib.ready(Spectra(_offsets(lens), np.asarray(self.mz[gather], np.float32), np.asarray(self.it[gather], np.float32)))
        return libev.Query(sp, self.row_adduct[rows], self.row_pol[rows], self.row_inst[rows])


# ---- the encoder ------------------------------------------------------------------------------------
def load_encoder(ckpt, device: str | None = None, state: dict | None = None):
    """(model, its Config, the device, the checkpoint's own notes); refuses a model taught other conventions."""
    import torch

    from casmi26.zero.encoder import Config, build_model

    if state is None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "ensemble" in state:
        raise ValueError(f"{ckpt} holds {len(state['ensemble'])} encoders: load_encoders reads it")
    meta = state.get("meta") or {}
    for name, here in (("adducts", ADDUCTS), ("clean", CLEAN), ("nbits", zfp.NBITS)):
        if name in meta and meta[name] != here:
            raise ValueError(f"{ckpt} was trained with {name} = {meta[name]}, this code has {here}")
    cfg = Config(**state["cfg"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), cfg, dev, {k: state.get(k) for k in ("step", "copy", "seed", "minutes")}


def load_encoders(ckpt, device: str | None = None):
    """Every encoder of a checkpoint, the one it is or the several casmi26.zero.ensemble wrote as one:
    ([(model, its Config)], the device, the checkpoint's notes, their scales (a, b)). They must read the same spectra
    of a query and predict the same bits. A checkpoint of one encoder is read without that module."""
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    parts = [state]
    if "ensemble" in state:
        from casmi26.zero import ensemble

        parts = ensemble.leaves(state)
    members, a, b, dev = [], [], [], None
    for one in parts:
        model, cfg, dev, _ = load_encoder(ckpt, device, one)
        members.append((model, cfg))
        a.append(float(one["model"]["log_scale_fp"].detach().exp()))          # as casmi26.zero.lanes.Tower reads them
        b.append(float(one["model"]["log_scale_emb"].detach().exp().clamp(max=100.0)))
    first = members[0][1]
    for j, (_, cfg) in enumerate(members[1:], 2):
        for name in ("max_spec", "nbits"):
            if getattr(cfg, name) != getattr(first, name):
                raise ValueError(f"{ckpt}: encoder {j} has {name} = {getattr(cfg, name)}, the first {getattr(first, name)}: they cannot be read as one")
    note = {k: state.get(k) for k in ("step", "copy", "seed", "minutes")}
    if len(members) > 1:
        note.update(encoders=len(members), names=state.get("names"), copies=state.get("copies"))
    return members, dev, note, (a, b)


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


def encode_queries(store, queries: list, members: list, dev, ab, failed: list | None = None, parts: list | None = None):
    """(z, e, the query's mass, the molecules encoded) for the queries of a file (store.query_rows of each molecule),
    by the encoders of load_encoders read as one: the files casmi26.zero.ensemble writes for the bench, on a query.
    parts: a list the members' own bit predictions are appended to, one [n, bits] array each, in the order of
    `members` (casmi26.zero.lane5 makes a condition of a few members out of them)."""
    n, first = len(queries), members[0][1]
    z = np.zeros((n, first.nbits), np.float32)
    e = np.zeros((n, sum(c.emb for _, c in members)), np.float32)
    qmass = np.full(n, np.nan)
    reads = {c.max_tokens: c for _, c in reversed(members)}                    # the members' ways of reading a query
    if any(getattr(c, "pform", 0) for _, c in members):
        store.pf_always = True                         # every query carries its subformulas: a member without pform leaves them
    toks: dict = {cap: {} for cap in reads}
    for i in range(n):
        if not len(queries[i]):
            continue
        try:
            for cap, c in reads.items():
                toks[cap][i] = store.tokens(queries[i], c)
        except Exception as err:  # noqa: BLE001
            for cap in reads:
                toks[cap].pop(i, None)
            _guard(failed, i, "query", err)
    todo = np.array(sorted(toks[first.max_tokens]), np.int64)
    if len(todo):
        zs, es = [], []
        for model, c in members:
            zz, ee, mm = encode(model, c, dev, [toks[c.max_tokens][int(i)] for i in todo])
            zs.append(zz)
            es.append(ee)
            if len(zs) == 1:
                qmass[todo] = mm                                               # the mass is the spectra's: every member reads the same
        if len(members) == 1:
            z[todo], e[todo] = zs[0], es[0]
        else:
            from casmi26.zero import ensemble

            z[todo], e[todo] = ensemble.combine(zs, es, *ab)
        if parts is not None:
            for one in zs:
                whole = np.zeros_like(z)
                whole[todo] = one
                parts.append(whole)
    return z, e, qmass, todo


# ---- the two sets of candidates ---------------------------------------------------------------------
class _Open:
    """The panel of a real query: nothing is hidden from any lane (casmi26.zero.lanes._lane asks)."""

    def __init__(self, n: int):
        self.frame = pd.DataFrame({"mol": np.arange(n)})

    def hidden(self, i, world, source, fps, key14=None, mol=None) -> np.ndarray:
        return np.zeros(len(np.atleast_2d(fps)), bool)


_PLAN = {(2, "nothing"): ["T"], (3, "nothing"): ["T"]}


def propose_known(pack, coconut, tower, z, e, qmass, todo, order: str, top: int, ppm: float, procs: int, failed: list | None = None,
                  known: dict | None = None, emb=None, extra=None):
    """Lane 2 of casmi26.zero.lanes on real queries: (the proposals, the window's size per query, the known table).
    known, emb: the whole table of known structures and its embeddings, when the run already holds them (lane 4)."""
    if known is None:
        known = lanes.known_table(pack, coconut, qmass[todo], ppm, procs, extra=extra)
    if emb is None:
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


def propose_derived(known: dict, emb, pack, z, e, qmass, todo, made: dict, order: str, procs: int, failed: list | None = None,
                    room=None, row_seconds: float = 0.0, near=None) -> tuple[pd.DataFrame, dict]:
    """Lane 4 on real queries (casmi26.zero.lane4.propose_queries): (its rows, what was done). known, emb: the whole
    table of known structures and its embeddings; made: how the bench ran the lane (rank.json: kaggle.lane4). room: a
    function that gives the seconds the lane may take, asked once the parents stand (Clock.room); row_seconds: what a
    proposal will cost after the lane, counted in that time. near: the queries' neighbours by spectrum (the rows of
    casmi26.zero.specnb.of_queries), which the choices spec and mix3 read (casmi26.zero.lane4.uses_spec); without them
    such a choice takes the parents as mix does."""
    from casmi26.zero import lane4

    parents = lane4.Parents(known, lanes.Tower(pack / "enc_all.pt", "cpu"), emb, lane4.parent_forms(pack, known))   # the workers score on their core
    choice = made.get("choice") or lane4.CHOICES[0]
    spec = lane4.spec_of(near, parents) if near is not None and lane4.uses_spec(choice) else None
    rows, done, broke = lane4.propose_queries(
        parents, z, e, qmass, todo, choice, made.get("share"), made.get("order") or order,
        int(made.get("top") or lane4.TOP), float(made.get("ppm") or lane4.PPM), int(made.get("per_parent") or lane4.PER_PARENT), procs,
        seconds=room() if room is not None else None, row_seconds=row_seconds, spec=spec)
    for i, err in broke:
        _guard(failed, i, "derivatives", err)
    return rows, done


BASE = ["mol", "set", "lane", "key14", "smiles", "s_fp", "s_emb"]      # what sets() gives of a candidate


def derived_part(t: pd.DataFrame, rows: pd.DataFrame, parent: bool = False) -> pd.DataFrame:
    """The set D next to the sets K and P of t: lane 4's rows without what K and P hold, with the columns
    casmi26.zero.table.DER (as casmi26.zero.table.build makes the set on the bench). parent: the key of the parent a
    derivative comes from stays with it, for the column that reads the parent's spectra (casmi26.zero.table.PSPEC)."""
    d = table.derived_set(rows, t, ["mol", "key14"]).assign(set="D")
    for name, v in table.derived_columns(*(d[c].to_numpy() for c in table.LANE4)).items():
        d[name] = v
    return d[[*BASE, *table.DER, *(["parent"] if parent else [])]].reset_index(drop=True)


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
def _frag_start() -> None:
    import torch

    torch.set_num_threads(1)                                  # a worker among many keeps to its core


def sim_width(sim) -> int:
    """The columns fragment_evidence gives for the simulator: none without one, its cosine with one Scorer, and with
    a list of Scorers (a pack whose table was made with --sims) SIM_STATS and, with two or more, their disagreement."""
    return 0 if sim is None else 1 if not isinstance(sim, list) else len(SIM_STATS) + (len(sim) > 1)


def sim_names(sim) -> list:
    """The names of those columns."""
    return [] if sim is None else ["s"] if not isinstance(sim, list) else [*SIM_STATS, *(table.SDIS if len(sim) > 1 else [])]


def pack_sims(pack: Path) -> list:
    """The simulators of a pack whose table was made with --sims: sim_all.pt, then sim_all_2.pt, sim_all_3.pt, ..."""
    paths = [pack / "sim_all.pt"]
    while (pack / f"sim_all_{len(paths) + 1}.pt").exists():
        paths.append(pack / f"sim_all_{len(paths) + 1}.pt")
    return paths


def _frag_one(job) -> tuple:
    i, smiles = job
    try:
        sim, share = _FRAG.get("sim"), _FRAG.get("share")     # share: the simulator the judge reads (a place among `sim`, or its own Scorer)
        store, rows = _FRAG["store"], _FRAG["queries"][i]
        frs = [zfrag.pieces(x, sim is not None or share is not None) for x in smiles]
        spectra = zfrag.spectra_of(store, rows)
        rich = None
        if _FRAG.get("rich"):                                 # the pack's judge reads the richer codes: frag's are their first two bits
            from casmi26.zero import xrich

            rich = xrich.spectrum_codes(frs, spectra)
            got = [xrich.plain(r) for r in rich]
        else:
            got = zfrag.spectrum_codes(frs, spectra)
        cols = [zfrag.columns(frs, spectra, got), np.array([zfrag.mass_of(f) for f in frs], np.float64)]
        energy, inst = store.row_energy[rows], store.row_inst[rows]
        here = share if isinstance(share, int) else None      # the judge's simulator gives a column too: it runs once for both
        said, sim_cols = None, []
        if isinstance(sim, list):                             # as casmi26.zero.frag --sims and casmi26.zero.table --sims make them
            from casmi26.zero import sim as zsim

            cos, weight, some = zsim.peaks_scorers(sim, frs, smiles, spectra, energy, inst, want=() if here is None else (here,))
            said = some.get(here)
            st = zsim.spectrum_stats(cos, weight)             # [simulators, candidates, STATS]
            joined = table.sim_join({stat: [st[k][:, a] for k in range(len(sim))] for a, stat in enumerate(zsim.STATS)})
            sim_cols.append(np.column_stack([joined[name] for name in sim_names(sim)]))
        elif sim is not None and here is not None:
            from casmi26.zero import sim as zsim

            cos, _, some = zsim.peaks_scorers([sim], frs, smiles, spectra, energy, inst, want=(0,))
            said = some[0]
            sim_cols.append(cos[0].mean(1) if cos.shape[2] else np.full(len(frs), np.nan, np.float32))
        elif sim is not None:
            sim_cols.append(sim.score(frs, spectra, energy, inst, smiles=smiles))
        if share is not None and here is None:                # a simulator of the judge's own: no column, its bytes only
            from casmi26.zero import sim as zsim

            said = zsim.peaks_scorers([share], frs, smiles, spectra, energy, inst, want=(0,))[2][0]
        if _FRAG.get("values") is not None:
            sbytes = None
            if said is not None:
                from casmi26.zero import xrich

                sbytes = xrich.share_bytes(*said, [len(mz) for mz, *_ in spectra])
            cols.append(zfrag.judged(frs, got if rich is None else rich, _FRAG["values"][i], sbytes))
        cols += sim_cols
        return i, np.column_stack(cols), None
    except Exception as err:  # noqa: BLE001
        return i, None, f"{type(err).__name__}: {err}"


def _frag_pool(jobs: list, procs: int, start_fn, late) -> tuple[list, str | None]:
    """The jobs' answers from a pool of workers that is not waited for once late() says the time is over. A worker the
    system kills takes its molecule with it and the pool puts a new one in its place: when the answers still out are
    no more than the workers that died, they are not waited for. Nor is any when no answer has come for STALL seconds,
    or SLOWER times the longest wait so far. Returns the answers and, when some are missing for one of those two
    reasons, the reason."""
    import multiprocessing as mp

    results, why = [], None
    with mp.get_context("fork").Pool(min(procs, len(jobs)), initializer=start_fn) as pool:
        def pids() -> set:
            try:
                return {w.pid for w in pool._pool}
            except Exception:  # noqa: BLE001
                return set()

        seen, dead = pids(), 0
        answers = pool.imap_unordered(_frag_one, jobs, chunksize=1)
        last, gap = time.time(), 0.0
        while len(results) < len(jobs) and not late():
            try:
                results.append(answers.next(timeout=min(2.0, STALL)))
                gap, last = max(gap, time.time() - last), time.time()
            except mp.TimeoutError:                           # a molecule that takes long is not waited for past the time
                now = pids()
                dead, seen = dead + len(now - seen), seen | now
                if dead and len(jobs) - len(results) <= dead:
                    why = f"{dead} worker{'s' if dead > 1 else ''} died"
                    break
                if time.time() - last > max(STALL, SLOWER * gap):                  # (leaving the pool stops its workers)
                    why = f"no answer for {time.time() - last:.0f} s"
                    break
    return results, why


def fragment_evidence(store: Store, queries: list, t: pd.DataFrame, procs: int = 1, failed: list | None = None,
                      values: list | None = None, sim=None, seconds: float | None = None, left: list | None = None,
                      seed: int = 0, share=None) -> np.ndarray:
    """casmi26.zero.frag for every row of the table: [rows, FRAG] (the bench: casmi26.zero.frag.run, per structure as
    written); with the judge's values of every query's peaks (casmi26.zero.judge.Scorer.values), one more column, its
    score; with a simulator (casmi26.zero.sim.Scorer), one more, its cosine; with a list of simulators, the columns
    sim_names of them together. A molecule that breaks loses the fragments' evidence only.
    share: for a judge that reads what a simulator predicts on every peak (casmi26.zero.xshare), that simulator: its
    place among `sim` (0 for the one Scorer), or a Scorer of its own when it gives no column.
    seconds: the time the step may take (None: all it needs). The molecules are then taken in a random order, and the
    ones not done when the time is over keep NaN and are added to `left`; none is waited for beyond it. The molecules
    a pool lost (_frag_pool: a worker that died, or no answer for too long) are asked again in a pool of their own,
    AGAIN times after a death and once after a silence, and are left out only then."""
    out = np.full((len(t), len(FRAG) + (values is not None) + sim_width(sim)), np.nan)
    mol, smiles = t["mol"].to_numpy(), t["smiles"].to_numpy(dtype=object)
    jobs, where = [], {}
    for i, rows in pd.Series(np.arange(len(t))).groupby(mol, sort=True):
        rows = rows.to_numpy()
        uniq, inv = np.unique(smiles[rows].astype(str), return_inverse=True)
        jobs.append((int(i), uniq.tolist()))
        where[int(i)] = (rows, inv)
    start = time.time()
    results: list = []

    def over() -> bool:
        return seconds is not None and len(results) < len(jobs) and time.time() - start >= seconds

    _FRAG.update(store=store, queries=queries, values=values, sim=sim, share=share,
                 rich=values is not None and any(v.shape[1] != zfrag.N_CODES for v in values[:1]))
    threaded = _frag_start if sim is not None or share is not None else None   # a simulator in every worker: a core each
    try:
        if seconds is None:
            if procs > 1 and len(jobs) > 1:
                import multiprocessing as mp

                with mp.get_context("fork").Pool(procs, initializer=threaded) as pool:
                    results = list(pool.imap_unordered(_frag_one, jobs, chunksize=2))
            else:
                results = [_frag_one(job) for job in jobs]
        else:
            jobs = [jobs[k] for k in np.random.default_rng(seed).permutation(len(jobs))]
            if procs > 1 and len(jobs) > 1 and not over():
                def late() -> bool:
                    return time.time() - start >= seconds

                todo, asked = jobs, 0
                while todo and not late():
                    got, why = _frag_pool(todo, procs, threaded, late)
                    results += got
                    done = {r[0] for r in got}
                    todo = [job for job in todo if job[0] not in done]
                    if not todo or why is None:
                        break
                    names = ", ".join(str(job[0]) for job in todo[:8]) + (", ..." if len(todo) > 8 else "")
                    if asked >= (AGAIN if "died" in why else 1) or late():
                        print(f"the pieces STALLED: {why}, {len(todo):,} molecules are left out (a worker may have died): the queries "
                              f"at the places {names}", flush=True)
                        break
                    asked += 1
                    print(f"the pieces: {why}, {len(todo):,} molecules had no answer and are asked again (the queries at the places "
                          f"{names})", flush=True)
            else:
                for job in jobs:
                    if over():
                        break
                    results.append(_frag_one(job))
    finally:
        _FRAG.clear()
    for i, cols, err in sorted(results, key=lambda r: r[0]):
        if err is not None:
            _guard(failed, i, "fragments", RuntimeError(err))
            continue
        rows, inv = where[i]
        out[rows] = cols[inv]
    if left is not None:
        left += sorted(set(where) - {i for i, _, _ in results})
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
    if (pack / "gate.json").exists():                         # a chain of casmi26.zero.gate: the gate that reads the sets
        out["gate"] = json.loads((pack / "gate.json").read_text())
        out["found"].append("gate.json")
    if (pack / "pub_col.json").exists():                      # the public column of casmi26.zero.pubcol
        out["pub"] = json.loads((pack / "pub_col.json").read_text())
        out["found"].append("pub_col.json")
    return out


def open_pub(pack: Path, use: dict):
    """The store of the pack's public column (casmi26.zero.pub.Simulated), when the column is of the Phase 1 this pack
    holds and the store is the one the column was measured with."""
    from casmi26.zero import gate as zgate
    from casmi26.zero import pub as zpub

    if use.get("phase1") != zgate.mark(json.loads((pack / "rank.json").read_text())):
        raise ValueError(f"{pack / 'pub_col.json'} is not of the Phase 1 of this pack's rank.json: its numbers are for another ranker's score")
    sim = zpub.Simulated(pack)
    if sim.info.get("tag") != (use.get("store") or {}).get("tag"):
        raise ValueError(f"the store of {pack} ({sim.info.get('tag')}) is not the one the column was measured with ({(use.get('store') or {}).get('tag')})")
    return sim


def _softmax(s: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    from casmi26.zero.rank import softmax

    return softmax(s, starts, sizes)


# ---- what the file says of itself --------------------------------------------------------------------
def expectation(lists: dict, n: int) -> dict:
    """What the lists would score if the gate's probabilities were right: MRR@25, how often the answer is first, second
    and anywhere in the list (means over the n molecules of the file), and how often a first place is right, by the set
    it comes from. lists: {molecule: its list, best first, with the chance of every structure}."""
    mrr = first = second = held = 0.0
    by: dict = {}
    for g in lists.values():
        p = np.nan_to_num(g["chance"].to_numpy(np.float64), nan=0.0)
        if not len(p):
            continue
        mrr += float((p / np.arange(1, len(p) + 1)).sum())
        first += float(p[0])
        second += float(p[1]) if len(p) > 1 else 0.0
        held += float(p.sum())
        c = by.setdefault(str(g["set"].iloc[0]), [0, 0.0])
        c[0], c[1] = c[0] + 1, c[1] + float(p[0])
    n = max(int(n), 1)
    return {"mrr": round(mrr / n, 4), "first": round(first / n, 4), "second": round(second / n, 4), "in_the_list": round(held / n, 4),
            "first_by_set": {k: {"lists": int(c), "right": round(v / c, 4)} for k, (c, v) in sorted(by.items())}}


def _spread(x) -> dict:
    """Where the values stand: how many, the 5th, 50th and 95th percentile, the share within 0.1 of zero."""
    x = np.asarray(x, np.float64)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "p05": round(float(np.percentile(x, 5)), 3), "p50": round(float(np.median(x)), 3),
            "p95": round(float(np.percentile(x, 95)), 3), "under_0.1": round(float((np.abs(x) < 0.1).mean()), 4)}


def mass_facts(store: Store, n: int, qmass: np.ndarray, lists: dict, t: pd.DataFrame | None = None) -> dict:
    """What the file's masses look like, in parts per million. adducts: how far apart the neutral masses are that the
    adducts of one molecule give (measured precursors: some ppm; computed ones: nothing). first: the mass of every
    list's first structure minus the query's; strong: the same over the lists whose first structure has a strong
    library match, where it is most often the answer: the file's own error of mass. candidates (t: the table, when it
    holds mass_ppm): how many candidates stand within 2 and 5 ppm of that error's median."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi26.zero.keys import parent_mol

    apart = []
    for i in range(n):
        r = store.rows_of(i)
        r = r[store.row_known[r]]                                           # an adduct we cannot read gives no mass
        a = store.row_adduct[r]
        per = [float(np.median(store.row_mass[r][a == x])) for x in np.unique(a)]
        if len(per) > 1:
            apart.append((max(per) - min(per)) / float(np.mean(per)) * 1e6)
    first, strong = [], []
    for i, g in lists.items():
        if not len(g) or not np.isfinite(qmass[i]) or qmass[i] <= 0:
            continue
        mol = Chem.MolFromSmiles(str(g["smiles"].iloc[0]))
        if mol is None:
            continue
        ppm = (float(Descriptors.ExactMolWt(parent_mol(mol))) / float(qmass[i]) - 1.0) * 1e6
        first.append(ppm)
        lib = float(g["lib_best"].iloc[0]) if "lib_best" in g.columns else float("nan")
        if np.isfinite(lib) and lib >= STRONG:
            strong.append(ppm)
    out = {"molecules": int(n), "adducts": _spread(apart), "first": _spread(first), "strong": _spread(strong)}
    if t is not None and "mass_ppm" in t.columns:
        v = t["mass_ppm"].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        if len(v):
            centre = float(np.median(strong)) if len(strong) >= 10 else float(np.median(first)) if first else 0.0
            out["candidates"] = {"n": int(len(v)), "centre": round(centre, 3),
                                 **{f"within_{w}": round(float((np.abs(v - centre) <= w).mean()), 4) for w in (2, 5)}}
    return out


# ---- the whole thing --------------------------------------------------------------------------------
def run(test, pack, out, pubchem=None, which: str = "main", procs: int = 4, limit: int = 0, errors: str = "molecule",
        device: str | None = None, enveda: bool = True, hours: float = 0.0, writings=None, after=(), mass: float = 0.0,
        docs=None, docs_weight=None, np_weight=None, net_w: float = 0.0, extlib=None, isdb=None, isdb_weight: float = 0.0,
        fr=None, sims=None, iso="", iso_w: float = 0.0, stack=None, promo=None) -> dict:
    """hours: the time the run may take, from now (0: all it needs); the module's text says what is cut when it is short.
    after: steps of casmi26.zero.after ('net,uniq', 'adducts,synth', ...) that order the finished lists again by evidence
    no ranker reads; the list as the gate left it is then written next to the submission (submission_before.csv), and a
    step that breaks as a whole leaves the lists as they were before it and says so (FALLBACK), whatever `errors` is
    but raise: a list without a step after the gate is still the pipeline's list.
    mass, docs + docs_weight: evidence no ranker reads, weighed into every candidate's chance before the lists are cut
    (casmi26.zero.evid): the weight of the candidate's mass error (0: not read), and the table of casmi26.zero.docs with the
    weight of a candidate's documentation inside the sets K and P ('0.3', or 'K:0.2,P:0.4'). With either, the list without
    them is the one written next to the submission (submission_before.csv), and one that breaks as a whole leaves the
    chances as they were and says so (FALLBACK), as a step after the gate does.
    np_weight: how much a candidate looks like a natural product (casmi26.zero.nplike), weighed in the same way and at the
    same place: '0.5' inside every set, or 'P:1,K:0.5'; inside a set it adds to the documentation.
    isdb + isdb_weight: the bank of casmi26.zero.isdb (ISDB-LOTUS, spectra CFM-ID predicted for LOTUS's natural products)
    and its weight inside the set K: a known candidate takes weight x its best similarity to its predicted spectrum (0
    when LOTUS does not hold it), weighed in where the NP-likeness is.
    net_w: the weight of the step net after the gate (0: the module's own, casmi26.zero.after.NET_W).
    fr: the folder of the public FR 3-25 files (casmi26.zero.fr325), for the step fr325 of after.
    sims + iso + iso_w, for the step iso of after (casmi26.zero.isosim): the stores of the simulators ({'glacier': folder,
    'iceberg': folder}, casmi26.zero.pub), each K candidate's similarity to its predicted spectrum computed as the bench
    did (casmi26.zero.pubcol) into the column g_NAME the lists carry; iso names the simulators the step reads ('glacier',
    'glacier+iceberg+s', ...: s is our S3, the table's own) and iso_w their weight (0: casmi26.zero.isosim.SHIP_W).
    extlib: the folder of casmi26.zero.extlib (public libraries outside the training file): their structures join the
    known ones, and a K candidate the training file never measured takes its library columns from their spectra.
    writings: the file casmi26.zero.lane5.write left for the same query file (or its frame): the generator's writings
    join the set D of a list with lane 4, as on the bench (casmi26.zero.table --lane5)."""
    if which not in LISTS:
        raise ValueError(f"--list is one of {LISTS}, not {which!r}")
    if errors not in ERRORS:
        raise ValueError(f"--errors is one of {ERRORS}, not {errors!r}")
    after = zafter.parse(after)                               # (an unknown step stops the run here, before any lane)
    if after and which not in GATED:
        raise ValueError(f"--after is for a list that goes through the gate ({', '.join(GATED)}), not {which}: its steps add to the gate's "
                         "probabilities")
    net_w = zafter.check_net_w(net_w, after) or 0.0           # (a weight without its step stops the run here too)
    from casmi26.zero import isosim as ziso

    sims = {str(k): Path(v) for k, v in (sims or {}).items()}
    if "iso" in after:
        for x in ziso.sources(iso):
            if x != "s" and (x not in sims or not (sims[x] / "pub.json").exists()):
                raise FileNotFoundError(f"the step iso reads {x}: its store of predicted spectra (casmi26.zero.pub, pub.json) is not given "
                                        f"({sims.get(x)})")
        sims = {x: sims[x] for x in ziso.sources(iso) if x != "s"}
        iso_w = float(iso_w or 0.0)
        if iso_w < 0 or not np.isfinite(iso_w):
            raise ValueError(f"--iso-w is the weight of the step iso, above 0, not {iso_w}")
    elif iso or iso_w:
        raise ValueError("--iso and --iso-w are for the step iso of --after (like --after libx,iso --iso glacier)")
    else:
        sims = {}
    if "stack" in after:                                      # (a pack without its stack stops the run here, before any lane)
        from casmi26.zero import stack as zstack

        stack = Path(stack) if stack else Path(pack)
        zstack.load(stack)
    elif stack:
        raise ValueError("--stack names the folder of the step stack: --after does not name it (like --after stack,fr325)")
    promo_reads: list = []
    if "promo" in after:                                      # (a pack without its promotion stops the run here, before any lane)
        from casmi26.zero import promo as zpromo

        promo = Path(promo) if promo else Path(pack)
        promo_said = zpromo.load(promo)[1]
        if (Path(pack) / "rank.json").exists():               # ... and one of another Phase 1 too
            from casmi26.zero import gate as zgate

            zpromo.same_phase1(promo_said, promo, zgate.mark(json.loads((Path(pack) / "rank.json").read_text())))
        promo_reads = zpromo.reads(promo_said["features"])
    elif promo:
        raise ValueError("--promo names the folder of the step promo: --after does not name it (like --after promo,fr325)")
    if "fr325" in after:
        from casmi26.zero import fr325 as zfr

        if fr is None or zfr.find(fr) is None:
            raise FileNotFoundError(f"the step fr325 needs the public files of FR 3-25 ({zfr.SLUG}: fragfeat.py, model.py, fr_model.pt with "
                                    f"their pinned hashes): --fr names a folder that holds them, not {fr}")
        fr = zfr.find(fr)
    mass = float(mass or 0.0)
    docs_w = zevid.parse_docs(docs_weight)
    np_w = znp.parse(np_weight)
    isdb_w = float(isdb_weight or 0.0)
    if isdb_w < 0 or not np.isfinite(isdb_w):
        raise ValueError(f"--isdb-weight is the weight of ISDB-LOTUS inside the set K, 0 or more, not {isdb_w}")
    if isdb_w and isdb is None:
        raise ValueError("--isdb-weight needs the bank of ISDB-LOTUS (--isdb BANK, cluster/zero_isdb.sh)")
    if mass < 0 or not np.isfinite(mass):
        raise ValueError(f"--mass is the weight of the mass evidence, 0 or more, not {mass}")
    if docs_w and docs is None:
        raise ValueError("--docs-weight needs the table of the documentation (--docs docs.parquet, cluster/zero_docs.sh)")
    if "xdocs" in after and not docs_w:
        raise ValueError("the step xdocs of --after compares the documentation across the sets: it needs --docs-weight and --docs")
    if "promo" in after:
        if not docs_w:
            raise ValueError("the step promo of --after compares the documentation across the sets: it needs --docs-weight and --docs")
        if "np" in promo_reads and not {"K", "P"} <= set(np_w):
            raise ValueError("the promotion of the step promo reads the NP-likeness of K's and P's candidates: it needs --np-weight for both sets")
        fitted = float(promo_said.get("np_w", 1.0))           # (before it was said: the bench's lists of 10 Dec, np 1)
        if not np_w:
            raise ValueError(f"the promotion of the step promo was fitted on lists with the NP-likeness at {fitted:g} in every set: it needs "
                             f"--np-weight {fitted:g}, not none")
        if any(abs(float(np_w.get(k, 0.0)) - fitted) > 1e-9 for k in ("K", "P", "D")):   # asked: said, not refused
            print(f"ZINFER NOTE: the promotion of the step promo was fitted on lists with the NP-likeness at {fitted:g}; these lists weigh it "
                  f"at {np_w}: the gap and the order it reads are not the ones it learned", flush=True)
        import pyarrow.parquet as pq

        table_has = pq.ParquetFile(docs).schema_arrow.names
        lacks = [c for c in promo_reads if c in zdocs.MORE and zdocs.MORE[c] not in table_has]
        if lacks:
            raise ValueError(f"the promotion of the step promo reads {lacks} and the documentation's table {Path(docs).name} has no "
                             f"{[zdocs.MORE[c] for c in lacks]}: it was fitted on the table with the names and the patents (cluster/zero_docs2.sh)")
    if (mass or docs_w or np_w or isdb_w) and which not in GATED:
        raise ValueError(f"--mass, --docs, --np and --isdb are for a list that goes through the gate ({', '.join(GATED)}), not {which}: they weigh "
                         "the gate's chances")
    if extlib is not None and not zext.found(extlib):          # said before any lane runs, as the documentation is
        raise FileNotFoundError(f"{extlib}: no ext_meta.json there (the dataset casmi26-zero-extlib of cluster/zero_extlib.sh)")
    if isdb_w and not (Path(isdb) / "isdb_meta.parquet").is_file():   # said before any lane runs, as the documentation is
        raise FileNotFoundError(f"{isdb}: no isdb_meta.parquet there (the dataset casmi26-zero-isdb of cluster/zero_isdb.sh)")
    extra = Path(extlib) / "ext_known.parquet" if extlib is not None else None
    if docs_w and not Path(docs).is_file():                    # said before any lane runs: on Kaggle that is hours
        raise FileNotFoundError(f"{docs}: no table of the documentation there (the dataset casmi26-zero-docs of cluster/zero_docs.sh)")
    start = time.time()
    clock = Clock(hours, start)
    short: dict = {}                                                         # step -> (queries it did not reach, queries it had)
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
    plain = WITH_PUB.get(which, which)                        # the list this one is without the public column
    like = FOLLOWS.get(plain, plain)                          # the list whose lanes and sets this one has
    if plain in FOLLOWS and not cfgp.get("gate"):             # said before any lane runs: on Kaggle that is hours
        fallback("the gate's chain", FileNotFoundError(f"{pack / 'gate.json'}: the pack holds no chain (cluster/zero_pack.sh with ZPACK_GATE)"),
                 f"the constants: the list is {like}")
    for name in ("bench.json", "rank.json"):
        if name not in cfgp["found"]:
            fallback(f"{name} of the pack", FileNotFoundError(str(pack / name)), "the code's defaults")
    sim_pub = None                                            # the public column's store, opened before any lane runs
    if which in WITH_PUB and not cfgp.get("pub"):
        fallback("the public column", FileNotFoundError(f"{pack / 'pub_col.json'}: the pack holds no public column (cluster/zero_pack.sh "
                                                        "with ZPACK_PUB=1)"), f"the list is {plain}")
    elif cfgp.get("pub") and which in GATED:
        try:
            sim_pub = open_pub(pack, cfgp["pub"])
        except Exception as err:  # noqa: BLE001
            info["pub"] = {"error": f"{type(err).__name__}: {err}"}
            if which in WITH_PUB:
                fallback("the public column", err, f"the list is {plain}")

    # ---- the queries
    store = Store(test, enveda)
    names = store.molecules[:limit] if limit else store.molecules
    n = len(names)
    import torch

    torch.set_num_threads(max(1, procs))
    members, dev, note, ab = load_encoders(pack / "enc_all.pt", device)        # one encoder, or several read as one
    cfg = members[0][1]
    queries = [store.query_rows(i, cfg.max_spec) for i in range(n)]            # what the encoder reads
    # what the library and the table read (the bench: casmi26.zero.libev.MAX_SPEC; the same spectra with the encoder as trained)
    asked_lib = queries if cfg.max_spec == libev.MAX_SPEC else [store.query_rows(i, libev.MAX_SPEC) for i in range(n)]
    asked = np.array([len(q) > 0 for q in queries], bool)
    n_spec = np.array([len(store.rows_of(i)) for i in range(n)], np.int64)
    _log(f"{store.n_file:,} spectra of {len(store.molecules):,} molecules in {test}; {len(store.file_row):,} spectra with peaks; "
         f"{int(asked.sum()):,} of {n:,} molecules have a query", start)
    z, e, qmass, todo = encode_queries(store, queries, members, dev, ab, failed)
    todo = todo[np.isfinite(qmass[todo])]
    tower = lanes.Tower(pack / "enc_all.pt", str(dev))
    scales = {"fp": tower.scale_fp, "emb": tower.scale_emb}
    del members
    _log((f"{note['encoders']} encoders read as one ({_members(note)}), steps up to {note.get('step')}," if note.get("encoders") else
          f"encoder {note.get('copy')} copy, step {note.get('step')},")
         + f" on {dev}: scales fp {scales['fp']:.3g}, emb {scales['emb']:.3g}"
         + (f" (the fold copy's: fp {cfgp['fold_scales']['fp']:.3g}, emb {cfgp['fold_scales']['emb']:.3g})" if cfgp.get("fold_scales") else ""),
         start)

    clock.mark("queries")

    # ---- the sets K and P
    coconut = pack / "coconut.parquet"
    if not len(todo):
        raise RuntimeError(f"no molecule of {test} has a spectrum the encoder can read")
    whole, emb = None, None
    if like == "derived":                                     # lane 4 chooses its parents among every known structure
        try:
            if "D" not in kag:
                raise KeyError("rank.json has no set D: the bench ran without lane 4 (cluster/zero_lane4.sh, then cluster/zero_rank.sh)")
            whole = lanes.known_table(pack, coconut if coconut.exists() else None, None, cfgp["ppm"], procs, extra=extra)
            emb = tower(whole["fp"])
            _log(f"lane 4: {len(whole['mass']):,} known structures can be parents", start)
        except Exception as err:  # noqa: BLE001
            whole = emb = None
            fallback("lane 4 (the table of the parents)", err, "the list without the derivatives")
    parts, n2, known = propose_known(pack, coconut if coconut.exists() else None, tower, z, e, qmass, todo, order, cfgp["top_known"],
                                     cfgp["ppm"], procs, failed, whole, emb, extra)
    _log(("known structures: " if whole is not None else "known structures in the queries' windows: ")
         + f"{len(known['mass']):,} ({int(pd.notna(known['mol']).sum()):,} of the training file)"
         + ("" if coconut.exists() else "; NO COCONUT in the pack"), start)
    clock.mark("known")
    n3, n_read = np.zeros(n, np.int64), 0
    pubchem = Path(pubchem) if pubchem else pack / "pubchem_smiles.parquet"
    if which in GATED:
        try:
            if not pubchem.exists():
                raise FileNotFoundError(str(pubchem))
            more, n3, n_read = propose_pubchem(pubchem, tower, z, e, qmass, todo, order, cfgp["top"], cfgp["ppm"], procs, start=start,
                                               failed=failed)
            parts += more
        except Exception as err:  # noqa: BLE001
            fallback("the PubChem lane", err, "the known structures only")
    clock.mark("pubchem")
    t = sets(parts)
    del parts

    # ---- the library's evidence
    t[LIB] = np.float32(np.nan)
    copies = 0
    lib = None
    try:
        from casmi26.zero.encoder import Data

        lib = libev.Library(Data(pack / "lib" if (pack / "lib" / "meta.json").exists() else pack))
        st = pd.read_parquet(pack / "molecules.parquet", columns=["inchikey14", "mol"])
        ev, copies = evidence(lib, store, asked_lib, t, dict(zip(st["inchikey14"], st["mol"])), failed)
        t[LIB] = ev
    except Exception as err:  # noqa: BLE001
        fallback("the library's evidence", err, "no candidate has a reference spectrum")
    if extlib is not None:                                    # the public libraries, for the candidates the training file never measured
        try:
            ext = zext.library(extlib)
            ev2, copies2 = evidence(ext, store, asked_lib, t, ext.data.of_key, failed)
            bare = t[LIB].isna().all(axis=1).to_numpy() & ev2.notna().any(axis=1).to_numpy()
            t.loc[bare, LIB] = ev2.loc[bare, LIB].to_numpy()
            k = (t["set"] == "K").to_numpy()
            from_ext = np.array([key in ext.data.of_key for key in t["key14"]], bool) & k
            meta = ext.data.meta
            info["extlib"] = {"spectra": meta["spectra"], "molecules": meta["molecules"], "k_candidates": int(k.sum()),
                              "k_in_bank": int(from_ext.sum()), "k_with_evidence": int(bare.sum()), "copies": int(copies2),
                              "queries_with_one": int(pd.Series(bare).groupby(t["mol"].to_numpy()).any().sum())}
            print(f"ZINFER external library: {meta['spectra']:,} spectra of {meta['molecules']:,} molecules ({', '.join(meta['libs'])}); "
                  f"{int(from_ext.sum()):,} of {int(k.sum()):,} K candidates are in it, {int(bare.sum()):,} took its spectra "
                  f"({info['extlib']['queries_with_one']:,} queries have one); {copies2:,} pairs left out as copies", flush=True)
        except Exception as err:  # noqa: BLE001
            info["extlib"] = {"error": f"{type(err).__name__}: {err}"}
            if errors == "raise":
                raise
            traceback.print_exc()                             # (a kernel without these spectra still writes the list)
            info["fallbacks"].append("the external library's evidence")
            print(f"ZINFER FALLBACK: the external library's evidence failed ({type(err).__name__}: {err}): the training file's "
                  "references only", flush=True)
    clock.mark("library")

    # ---- the columns of a set's candidates, each against the others of its set: for K and P now, for D when lane 4 has spoken
    peaks = np.array([int((store.off[q + 1] - store.off[q]).sum()) if len(q) else 0 for q in asked_lib], np.float32)
    tims = np.array([float(len(q) > 0 and (store.row_inst[q] == 0).all()) for q in asked_lib], np.float32)

    def arrange(t: pd.DataFrame) -> pd.DataFrame:
        """The candidates by query, set and key, with the number of their set."""
        t = t.sort_values(["mol", "set", "key14"], kind="stable").reset_index(drop=True)
        t["gid"] = pd.factorize(pd.MultiIndex.from_frame(t[["mol", "set"]]))[0].astype(np.int32) if len(t) else np.zeros(0, np.int32)
        return t

    def columns(t: pd.DataFrame) -> pd.DataFrame:
        t = arrange(t)
        rel = table.relative(t["gid"].to_numpy(), t["s_fp"].to_numpy(), t["s_emb"].to_numpy(), scales, {c: t[c].to_numpy() for c in LIB})
        for name, v in rel.items():
            t[name] = v
        mol = t["mol"].to_numpy()
        t["q_nspec"] = np.array([len(q) for q in asked_lib], np.float32)[mol]
        t["q_peaks"], t["q_tims"], t["q_mass"] = peaks[mol], tims[mol], qmass[mol].astype(np.float32)
        t["n_known"], t["n_pub"] = np.log1p(n2).astype(np.float32)[mol], np.log1p(n3).astype(np.float32)[mol]
        return t

    # ---- the fragments' evidence and the judge's score, when a ranker of the pack reads them
    read = {c for kind in ("K", "P", *(["D"] if whole is not None else [])) for c in cfgp["features"].get(kind, [])}
    pieces_read = bool(read & (set(table.FRAG) | set(table.FEAS) | set(table.JUDGE) | set(table.SIM)))
    values, reads = None, None
    if read & set(table.JUDGE):                               # the judge speaks once per query, before any candidate
        try:
            from casmi26.zero import judge as zjudge

            scorer = zjudge.Scorer(pack / "judge_all.pt")       # on the CPU, as the bench ran its fold copy
            values = scorer.values(store, asked_lib)
            info["judge"] = dict(scorer.note)
            reads = scorer.shares                               # the simulator it was trained next to, when it reads one
            del scorer
        except Exception as err:  # noqa: BLE001
            fallback("the judge", err, "no candidate has its score")
    scorer_s = None
    sim_more = sorted(read & (set(table.SIM2) | set(table.SDIS)))   # the bench's table was made with --sims: what its simulators give together
    if read & set(table.SIM):                                 # the simulator reads every candidate: its model goes to the workers
        try:
            from casmi26.zero import sim as zsim

            if sim_more:
                paths = pack_sims(pack)
                made = (json.loads((pack / "table.json").read_text()).get("sim") or {}).get("simulators") if (pack / "table.json").exists() else None
                if made and len(made) != len(paths):
                    raise ValueError(f"the bench's table was made of {len(made)} simulators ({', '.join(made)}) and {pack} holds {len(paths)}")
                if "s_dis" in read and len(paths) < 2:
                    raise ValueError(f"the rankers read how far apart two simulators are, and {pack} holds one")
                scorer_s = [zsim.Scorer(p) for p in paths]    # on the CPU, as the bench ran their fold copies
                info["sim"] = {**scorer_s[0].note, "simulators": list(made or [p.stem for p in paths]), "steps": [sc.note.get("step") for sc in scorer_s],
                               **({"options": opts} if any(opts := [sc.note.get("options", "") for sc in scorer_s]) else {})}
            else:
                scorer_s = zsim.Scorer(pack / "sim_all.pt")   # on the CPU, as the bench ran its fold copy
                info["sim"] = dict(scorer_s.note)
        except Exception as err:  # noqa: BLE001
            scorer_s = None
            fallback("the simulator", err, "no candidate has its score")
    share = None
    if values is not None and reads:                          # the judge reads a simulator's shares: that simulator, by its weights
        try:
            from casmi26.zero import sim as zsim

            have = scorer_s if isinstance(scorer_s, list) else [] if scorer_s is None else [scorer_s]
            share = next((k for k, sc in enumerate(have) if zsim.fingerprint(sc.model) == reads.get("weights")), None)
            if share is None:                                 # not one of the columns' simulators: the pack holds it for the judge
                own = zsim.Scorer(pack / "judge_sim_all.pt")
                if zsim.fingerprint(own.model) != reads.get("weights"):
                    raise ValueError(f"judge_sim_all.pt of {pack} is not the simulator the judge was trained next to ({reads.get('name')}, "
                                     f"{reads.get('copy')} copy, step {reads.get('step')})")
                share = own
            info["judge"]["shares_from"] = "its own simulator in the pack" if not isinstance(share, int) else "the simulator of the column s"
        except Exception as err:  # noqa: BLE001
            values, share = None, None
            info["judge"] = {"shares": reads.get("name")}     # no copy named: the lines say there is no judge
            fallback("the judge's simulator", err, "no candidate has the judge's score")

    def pieces(t: pd.DataFrame, step: str) -> tuple[pd.DataFrame, float]:
        """The columns the candidates' own pieces give, in the time the run has for it; and the seconds one row took."""
        left: list = []
        got = np.full((len(t), len(FRAG) + (values is not None) + sim_width(scorer_s)), np.nan)
        began = time.time()
        try:
            got = fragment_evidence(store, asked_lib, t, procs, failed, values, scorer_s, seconds=clock.room(), left=left, share=share)
        except Exception as err:  # noqa: BLE001
            fallback("the fragments' evidence", err, "no candidate has it")
        took, asked_here = time.time() - began, int(t["mol"].nunique())
        if clock.limit is not None:
            short[step] = (len(left), asked_here)
        if left:
            _log(f"TIME SHORT, {step}: {len(left):,} of {asked_here:,} queries were not reached", start)
        gid, mol = t["gid"].to_numpy(), t["mol"].to_numpy()
        for j, name in enumerate(FRAG):
            t[name] = got[:, j].astype(np.float64 if name == "cand_mass" else np.float32)
        for name, v in table.fragment_columns(gid, got[:, 0], got[:, len(FRAG) - 1], qmass[mol],
                                              t["frag_one"].to_numpy(), t["frag_top"].to_numpy(), t["frag_cut"].to_numpy()).items():
            t[name] = v
        if read & set(table.JUDGE):
            t["x"] = (got[:, len(FRAG)] if values is not None else np.full(len(t), np.nan)).astype(np.float32)
            t["x_z"] = table.judge_columns(gid, t["x"].to_numpy())["x_z"]
        if read & set(table.SIM):
            first = len(FRAG) + (values is not None)
            for j, name in enumerate(sim_names(scorer_s)):
                t[name] = got[:, first + j].astype(np.float32)
            for name in ("s", *sim_more):                     # no simulator could be read: its columns are there, empty
                if name not in t.columns:
                    t[name] = np.float32(np.nan)
            t["s_z"] = table.sim_columns(gid, t["s"].to_numpy())["s_z"]
            if sim_more:
                for name, v in table.sim_more(gid, t["s"].to_numpy()).items():
                    t[name] = v
        done = int((~t["mol"].isin(left)).sum())
        return t, took / done if done else 0.0

    t = columns(t)
    row_seconds = 0.0
    if pieces_read:
        t, row_seconds = pieces(t, "the pieces of K and P")
    clock.mark("pieces")

    # ---- the query's neighbours by spectrum (casmi26.zero.specnb), found once for whatever reads them: lane 4's parents
    # when the bench chose them with the spectra, the columns of the analogues and of a derivative's parent
    found: dict = {}

    def by_spectrum() -> tuple[pd.DataFrame, dict]:
        """(the rows, what was done); a search that broke breaks again without being asked twice."""
        if "error" in found:
            raise found["error"]
        if "rows" not in found:
            try:
                from casmi26.zero import specnb
                from casmi26.zero.encoder import Data

                source = lib.data if lib is not None else Data(pack / "lib" if (pack / "lib" / "meta.json").exists() else pack)
                nb, near = specnb.of_queries(source, store, [store.query_rows(i, specnb.MAX_SPEC) for i in range(n)], procs, seconds=clock.room())
            except Exception as err:  # noqa: BLE001
                found["error"] = err
                raise
            for i, text in near.pop("failed"):
                _guard(failed, i, "neighbours", RuntimeError(text))
            left = near.pop("left")
            if clock.limit is not None:
                short["the neighbours by spectrum"] = (len(left), near["queries"])
            if left:
                _log(f"TIME SHORT, the neighbours by spectrum: {len(left):,} of {near['queries']:,} queries were not reached", start)
            near["left"] = len(left)
            _log(f"neighbours by spectrum: {near['with_a_neighbour']:,} of {near['queries']:,} queries have some among {near['references']:,} reference "
                 f"spectra, in {near['seconds']:.0f} s", start)
            info["neighbours"] = near
            found.update(rows=nb, near=near)
            clock.mark("neighbours")
        return found["rows"], found["near"]

    # ---- lane 4 and its set, when the main list's candidates are whole: what time is left goes to the derivatives
    kinds = ["K", "P"]
    if whole is not None:
        near4 = None
        made4 = kag.get("lane4") or {}
        try:
            from casmi26.zero import lane4 as _l4

            if _l4.uses_spec(made4.get("choice") or _l4.CHOICES[0]):     # the bench chose the parents with the spectra too
                near4 = by_spectrum()[0]
        except Exception as err:  # noqa: BLE001
            info["neighbours"] = {"error": f"{type(err).__name__}: {err}"}
            fallback("the neighbours by spectrum (lane 4's parents)", err, "lane 4 takes its parents as mix does, without the spectra")
        try:
            rows4, info["lane4"] = propose_derived(whole, emb, pack, z, e, qmass, todo, made4, order, procs, failed,
                                                   clock.room, DEARER * row_seconds, near4)
            del near4
            d = derived_part(t, rows4, bool(read & set(table.PSPEC)))
            del rows4
            kinds.append("D")
            l4 = info["lane4"]
            l4["in_the_set"] = int(len(d))
            if writings is not None:                          # lane 5: what the generator wrote for these queries, in the same set
                try:
                    from casmi26.zero import lane5

                    w = writings if isinstance(writings, pd.DataFrame) else pd.read_parquet(writings)
                    g = lane5.candidates(w[w["mol"] < n], tower, z, e, procs)
                    d = table.written_into(d, g, t, ["mol", "key14"])
                    in_p = table.written_too(t, g, ["mol", "key14"])     # a candidate of P the generator wrote too: its columns
                    own = d[d["lane"] == 5]
                    info["lane5"] = {"written": int(len(g)), "molecules": int(g["mol"].nunique()), "in_the_set": int(len(own)),
                                     "queries": int(own["mol"].nunique()), "derived_too": int(d["g_score"].notna().sum() - len(own)),
                                     "in_p": in_p}
                    _log(f"lane 5: {len(g):,} writings of {info['lane5']['molecules']:,} queries; {len(own):,} candidates K, P and the "
                         f"derivatives do not hold, {info['lane5']['derived_too']:,} derivatives and {in_p:,} candidates of P the generator "
                         "wrote too", start)
                    del w, g, own
                except Exception as err:  # noqa: BLE001
                    fallback("lane 5 (the writings in the set D)", err, "the set D without the generator's writings")
            if clock.limit is not None:
                short["lane 4"] = (l4["left"], l4["queries"])
            _log(f"lane 4: {l4['with_derivatives']:,} of {l4['asked']:,} queries have derivatives; {l4['in_the_set']:,} candidates K and P "
                 f"do not hold; {l4['core_seconds_per_query']} s of one core per query"
                 + (f"; TIME SHORT: {l4['left']:,} of {l4['queries']:,} queries were not asked" if l4["left"] else ""), start)
        except Exception as err:  # noqa: BLE001
            d = None
            fallback("lane 4", err, "the list without the derivatives")
        clock.mark("lane4")
        if d is not None:
            if len(d):
                d[LIB] = np.float32(np.nan)
                d = columns(d)
                if pieces_read:
                    d, _ = pieces(d, "the pieces of D")
                t = pd.concat([t, d], ignore_index=True)
            else:                                             # no derivative at all: the set's columns, empty
                for name in table.DER:
                    t[name] = np.float32(np.nan)
            t = arrange(t[[*BASE, *table.DER, *(c for c in t.columns if c not in BASE and c not in table.DER)]])
            del d
            clock.mark("pieces_d")
    del emb, whole
    if set(table.GEN) & {c for kind in ("P", "D") for c in cfgp["features"].get(kind, [])}:   # the bench's rankers read the generator's columns
        for name in table.GEN:
            if name not in t.columns:
                t[name] = np.float32(np.nan)
        if "lane5" not in info and "D" in kinds:
            info["lane5"] = {"missing": True}
            print("ZINFER warning: the rankers of P and D read what the generator says of a writing, and this run has no writings: "
                  "the set D is the derivatives alone", flush=True)
    if pieces_read:
        info["fragments"] = {"with_value": round(float(np.isfinite(t[FRAG[0]].to_numpy(np.float64)).mean()), 4) if len(t) else 0.0,
                             "structures": int(len(t))}
        _log(f"fragments: {info['fragments']['with_value']:.1%} of {len(t):,} candidates have a value", start)
        if read & set(table.JUDGE):
            info.setdefault("judge", {})["with_value"] = round(float(t["x"].notna().mean()), 4) if len(t) else 0.0
            _log(f"judge: {info['judge']['with_value']:.1%} of {len(t):,} candidates have its score", start)
        if read & set(table.SIM):
            info.setdefault("sim", {})["with_value"] = round(float(t["s"].notna().mean()), 4) if len(t) else 0.0
            _log(f"simulator: {info['sim']['with_value']:.1%} of {len(t):,} candidates have its score", start)

    # ---- the query's neighbours by spectrum, when a ranker of the pack reads them (casmi26.zero.specnb): how alike a
    # candidate and the library's molecules whose spectra look like the query's are, and the spectra of a derivative's parent
    near_read = sorted(read & (set(table.ANA) | set(table.PSPEC)))
    if near_read:
        for name in near_read:
            t[name] = np.float32(np.nan)
        try:
            nb, near = by_spectrum()
            got = table.neighbour_columns(t.assign(world="-"), nb, *table.library_structures(pack / "molecules.parquet"), procs)
            for name in near_read:
                t[name] = got[name]
            near.update(columns=near_read, with_value=round(float(t["a_best"].notna().mean()), 4) if "a_best" in t.columns and len(t) else None,
                        parents_with_value=round(float(t.loc[t["set"] == "D", "d_pspec"].notna().mean()), 4)
                        if "d_pspec" in t.columns and (t["set"] == "D").any() else None)
            info["neighbours"] = near
            del nb, got
        except Exception as err:  # noqa: BLE001
            for name in near_read:
                t[name] = np.float32(np.nan)
            info["neighbours"] = {"error": f"{type(err).__name__}: {err}"}
            fallback("the neighbours by spectrum", err, "no candidate has their columns")
        clock.mark("neighbours")
    # ---- the public second engine's trees on the set K (casmi26.zero.engine2), when the ranker of K reads their column:
    # the candidate against the query's neighbours by spectrum, the library, the pieces, the size of the set
    if "e2" in read:
        t["e2"] = np.float32(np.nan)
        try:
            from casmi26.zero import engine2

            nb, near = by_spectrum()
            sel = (t["set"] == "K").to_numpy()
            k_rows = t.loc[sel, [c for c in ("mol", "gid", "key14", "smiles", "lib_best", "frag_pars") if c in t.columns]]
            e2 = engine2.kernel_column(k_rows.reset_index(drop=True), nb, *table.library_structures(pack / "molecules.parquet"),
                                       pack / "e2_K.txt", procs)
            t.loc[sel, "e2"] = e2
            info["e2"] = {"rows": int(sel.sum()), "with_value": round(float(np.isfinite(e2).mean()), 4) if len(e2) else None,
                          "pieces": "frag_pars" in t.columns, "queries_with_neighbours": near.get("with_a_neighbour")}
            _log(f"second engine: {int(sel.sum()):,} candidates of K scored ({info['e2']['with_value']:.1%} with a value)"
                 if len(e2) else "second engine: no candidate of K", start)
            del nb
        except Exception as err:  # noqa: BLE001
            t["e2"] = np.float32(np.nan)
            info["e2"] = {"error": f"{type(err).__name__}: {err}"}
            fallback("the second engine's column", err, "the ranker of K reads it as missing")
        clock.mark("neighbours")
    if "parent" in t.columns:
        t = t.drop(columns="parent")

    # ---- the rankers and the gate
    base = kag.get("encoder_column", "logit")
    t["score"] = np.nan_to_num(t[base].to_numpy(np.float64), nan=-50.0)       # the encoder's own order, until a ranker speaks
    t["final"], t["prob"] = np.nan, np.nan
    by, within, inside = {}, {}, {}                           # (inside: what the softmax of a set reads)

    def ranked(kind: str, sel: np.ndarray) -> np.ndarray:
        """What the pack's ranker of a set gives the set's candidates."""
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(pack / f"rank_{kind}.txt"))
        feats = list(cfgp["features"][kind])
        if booster.feature_name() != feats:
            raise ValueError(f"rank_{kind}.txt reads {booster.feature_name()}, rank.json says {feats}")
        return booster.predict(t.loc[sel, feats].to_numpy(np.float32), num_threads=max(1, procs))

    for kind in kinds:
        sel = (t["set"] == kind).to_numpy()
        by[kind], temp = "encoder", float((cfgp.get("temperature") or {}).get(f"encoder_{kind}", 1.0) or 1.0)
        if sel.any() and kag[kind]["by"] == "ranker":
            try:
                t.loc[sel, "score"] = ranked(kind, sel)
                by[kind], temp = "ranker", float(kag[kind]["temperature"] or 1.0)
            except Exception as err:  # noqa: BLE001
                fallback(f"the {kind} ranker", err, "the encoder's order in that set")
        elif kag[kind]["by"] != "ranker":
            temp = float(kag[kind]["temperature"] or temp)
        if sel.any():
            starts, sizes = table.groups(t.loc[sel, "gid"].to_numpy())
            inside[kind] = t.loc[sel, "score"].to_numpy(np.float64) / temp
            p = _softmax(inside[kind], starts, sizes)
            t.loc[sel, "prob"] = float(kag["priors"][kind]) * p
            within[kind] = (sel, sizes, p)                    # the candidates' chances inside their set
        info[f"{kind}_by"], info[f"{kind}_temperature"] = by[kind], temp

    # ---- the public column, when the pack holds one (casmi26.zero.pubcol): every list that goes through the gate says
    # what it would move; the lists of WITH_PUB follow it, the others are the lists they were
    own: dict = {}                                            # a set's ranker's own scores, when the column has replaced them
    if sim_pub is not None:
        try:
            from casmi26.zero import pubcol

            if by.get("K") != "ranker":
                raise ValueError("the K ranker did not speak, and the column's numbers are for its score")
            sel = (t["set"] == "K").to_numpy()
            g, found = pubcol.file_values(sim_pub, store, asked_lib, t, failed)
            t["g"] = g.astype(np.float32)
            starts, sizes = table.groups(t.loc[sel, "gid"].to_numpy())
            th = cfgp["pub"]["theta"]
            new = pubcol.combine((th["a"], th["w"], th["w_z"]), t.loc[sel, "score"].to_numpy(np.float64), *pubcol.terms(g[sel], starts, sizes))
            p = _softmax(new, starts, sizes)
            prob = t["prob"].to_numpy(np.float64).copy()
            prob[sel] = float(kag["priors"]["K"]) * p
            mol = t["mol"].to_numpy()
            first0 = pd.Series(t["prob"].to_numpy(np.float64)).groupby(mol).idxmax().to_numpy()
            first1 = pd.Series(prob).groupby(mol).idxmax().to_numpy()
            info["pub"] = {**found, "theta": th, "fitted_on": cfgp["pub"].get("fitted_on"), "follows": which in WITH_PUB, "against": like,
                           "firsts": {"other": int((first0 != first1).sum()), "of": int(len(first0))}, "store": sim_pub.info.get("tag"),
                           "bench": (cfgp["pub"].get("bench") or {}).get("column")}
            if which in WITH_PUB:
                own["K"] = t.loc[sel, "score"].to_numpy(np.float64).copy()
                t.loc[sel, "score"] = new
                t["prob"] = prob
                within["K"] = (sel, sizes, p)
                inside["K"] = new
                info["K_temperature"] = round(1.0 / float(th["a"]), 4)
        except Exception as err:  # noqa: BLE001
            info["pub"] = {"error": f"{type(err).__name__}: {err}"}
            if which in WITH_PUB:
                fallback("the public column", err, f"the list is {plain}")
    del sim_pub

    # ---- the simulators of the step iso (casmi26.zero.isosim): every K candidate's similarity to the spectrum GLACIER or
    # ICEBERG predicted for it, computed as the bench did (casmi26.zero.pubcol), as the column g_NAME the lists carry
    for name, folder in sims.items():
        try:
            from casmi26.zero import pub as zpub
            from casmi26.zero import pubcol

            began = time.time()
            sim_x = zpub.Simulated(folder)
            if sim_x.info.get("adduct") != pubcol.ADDUCT:
                raise ValueError(f"the store of {folder} was predicted as {sim_x.info.get('adduct')}, the step iso compares {pubcol.ADDUCT} spectra")
            g, found = pubcol.file_values(sim_x, store, asked_lib, t, failed)
            t[ziso.column_of(name)] = g.astype(np.float32)
            info.setdefault("iso_sims", {})[name] = {**found, "structures": len(sim_x), "store": sim_x.info.get("tag"),
                                                     "seconds": round(time.time() - began, 1)}
            print(f"ZINFER iso {name}: {found['with_value']:.1%} of the known candidates have a value ({len(sim_x):,} structures in the "
                  f"store; {found['without_an_mh_spectrum']:,} of {found['molecules']:,} molecules without an [M+H]+ spectrum) in "
                  f"{time.time() - began:.0f} s", flush=True)
            del sim_x
        except Exception as err:  # noqa: BLE001
            info.setdefault("iso_sims", {})[name] = {"error": f"{type(err).__name__}: {err}"}
            if errors == "raise":
                raise
            traceback.print_exc()
            print(f"ZINFER iso {name}: FAILED ({type(err).__name__}: {err}): the step iso will fall back", flush=True)

    # ---- the gate that reads the sets, when the pack holds a chain of the lab (casmi26.zero.gate): every list that goes
    # through the gate says what the chain reads of the file; chain and chain4 (and the two of them with the public column)
    # follow it, the others keep the constants. The chain reads the sets as the lab did: never the public column's scores
    chain = cfgp.get("gate") if which in GATED else None
    rechain = None                                            # the chain's own way from the sets to the chances, once it is followed
    follows = plain in FOLLOWS and bool(chain)
    if chain:
        try:
            from casmi26.zero import gate as zgate

            def listed_by(kind: str) -> np.ndarray:           # what the chain summarises a set by: as the lab did
                sel = (t["set"] == kind).to_numpy()
                if chain.get("by") != "rankers":
                    return np.nan_to_num(t.loc[sel, base].to_numpy(np.float64), nan=-50.0)
                if kind in own:                               # the column replaced the ranker's scores in the list: the chain reads the ranker's
                    return own[kind]
                return t.loc[sel, "score"].to_numpy(np.float64) if by[kind] == "ranker" or not sel.any() else ranked(kind, sel)

            post, told, where, read_ = zgate.read_file(chain, pack, t, kinds, {kind: listed_by(kind) for kind in kinds}, kag["priors"], procs)

            def through(prior: dict) -> np.ndarray:           # every candidate's chance with these chances of the sets
                out = t["prob"].to_numpy(np.float64).copy()
                for kind, (sel, sizes, p) in within.items():
                    out[sel] = np.repeat(np.asarray(prior[kind], np.float64)[where[kind]], sizes) * p
                return out

            mol, kind_of = t["mol"].to_numpy(), t["set"].to_numpy()
            new = through(told)
            first0 = pd.Series(t["prob"].to_numpy(np.float64)).groupby(mol).idxmax().to_numpy()
            first1 = pd.Series(new).groupby(mol).idxmax().to_numpy()
            other = first0 != first1
            read_.update(follows=follows, firsts={"other": int(other.sum()), "of": int(len(first0)), **{
                str(k): int(v) for k, v in pd.Series([f"{a}>{b}" for a, b in zip(kind_of[first0[other]], kind_of[first1[other]])],
                                                     dtype=object).value_counts().items()}})
            belief = through(post) if follows else None
            info["gate"] = read_
            if follows:                                       # the list's order: the chain at the pack's strength; what it expects: the chain's own word
                t["prob"], t["belief"] = new, belief
                rechain = (through, told, post)
        except Exception as err:  # noqa: BLE001
            info["gate"] = {"error": f"{type(err).__name__}: {err}"}
            if follows:
                fallback("the gate's chain", err, f"the constants: the list is {like}")
    if which in GATED:
        t["final"] = np.log(np.maximum(t["prob"].to_numpy(np.float64), 1e-300))
        if "stack" in after:                                  # the ranker's word of every candidate, for the step (casmi26.zero.stack.OWN): what
            t["sc"] = np.nan                                  # its set's softmax read, its place in its set by that, its chance before the evidence
            for kind, v in inside.items():
                t.loc[(t["set"] == kind).to_numpy(), "sc"] = v
            t["set_place"] = t.groupby("gid", sort=False)["sc"].rank(method="first", ascending=False)
            t["f_ranker"] = t["final"].to_numpy(np.float64)
        if "xdocs" in after or "promo" in after:              # the ranker's word inside every whole set, two ways: the step's conditions
            t["set_z"], t["set_p"] = np.nan, np.nan           # (casmi26.zero.after.XDOCS_Z, XDOCS_P) read them of P's first candidate
            for kind, v in inside.items():
                sel = (t["set"] == kind).to_numpy()
                zz, pp = zafter.inside_marks(t.loc[sel, "gid"].to_numpy(), v)
                t.loc[sel, "set_z"], t.loc[sel, "set_p"] = zz, pp
    elif which == "known":
        t["final"] = np.where(t["set"] == "K", t["score"], np.nan)
    else:
        t["final"] = np.where(t["set"] == "K", t["lib_best"].to_numpy(np.float64), np.nan)
    clock.mark("rankers")
    cache = bench.KeyCache()
    cache.seed(known["smiles"], known["metric_key"])
    said = "belief" if "belief" in t.columns else "prob"      # a candidate's chance as the gate says it (a list that follows the chain: the chain's)

    def cut() -> tuple[pd.DataFrame, dict]:
        """The candidates in the order of `final`, and every molecule's list: one structure per metric key, at most 25."""
        rows = t[np.isfinite(t["final"])].sort_values(["mol", "final"], ascending=[True, False], kind="stable").reset_index(drop=True)
        rows["r"] = rows.groupby("mol", sort=False).cumcount() + 1
        total = rows.groupby("mol").size().to_dict()
        lists, need = {}, set(total)
        for depth in (SHORT, 4 * SHORT, None):
            part = rows[rows["mol"].isin(need)] if depth is None else rows[rows["mol"].isin(need) & (rows["r"] <= depth)]
            part = part.assign(metric_key=cache.get(part["smiles"], procs))
            part = part[part["metric_key"].notna()]
            # a structure's chance is that of every drawing of it among the candidates looked at (the list keeps the first)
            part = part.assign(chance=part.groupby(["mol", "metric_key"], sort=False)[said].transform("sum") if len(part) else np.float64(0.0))
            for i, g in part.drop_duplicates(["mol", "metric_key"]).groupby("mol", sort=False):
                if len(g) >= GUESSES or depth is None or total[i] <= depth:
                    lists[int(i)] = g.head(GUESSES)
                    need.discard(i)
            need -= {i for i in need if depth is None or total[i] <= depth}   # nothing readable among all its candidates
            if not need:
                break
        return rows, lists

    # ---- evidence no ranker reads, weighed in before the lists are cut (casmi26.zero.evid): how documented a candidate
    # of K or P is and how much a candidate looks like a natural product, inside its set; then every candidate's mass
    # against the query's. The list without them is made first: it is the one the cluster rehearsed, and it is written
    # next to the submission
    bare = None
    if which in GATED and (mass or docs_w or np_w or isdb_w):
        _, bare = cut()
        mol = t["mol"].to_numpy()
        added: dict = {}                                      # what the evidence adds inside a set, before its softmax

        def firsts(before: np.ndarray, now: np.ndarray) -> dict:
            a = pd.Series(before).groupby(mol).idxmax().to_numpy()
            b = pd.Series(now).groupby(mol).idxmax().to_numpy()
            return {"other": int((a != b).sum()), "of": int(len(a))}

        def lost(what: str, err: Exception) -> dict:          # the chances stand as they were, and the log says so
            if errors == "raise":
                raise err
            traceback.print_exception(type(err), err, err.__traceback__)
            info["fallbacks"].append(what)
            print(f"ZINFER FALLBACK: {what} failed ({type(err).__name__}: {err}): the chances are as they were before it", flush=True)
            return {"error": f"{type(err).__name__}: {err}"}

        def keep() -> tuple:
            return (dict(within), dict(added), t["prob"].to_numpy(np.float64).copy(),
                    t["belief"].to_numpy(np.float64).copy() if "belief" in t.columns else None)

        def back(kept: tuple) -> None:
            within.clear()
            within.update(kept[0])
            added.clear()
            added.update(kept[1])
            t["prob"] = kept[2]
            if kept[3] is not None:
                t["belief"] = kept[3]

        def into_sets(more: dict) -> None:
            """The sets' insides with `more` ({set: what each of its candidates takes}) on top of what was added before."""
            for kind, add in more.items():
                sel, sizes, _ = within[kind]
                starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
                added[kind] = added.get(kind, 0.0) + add
                p = _softmax(inside[kind] + added[kind], starts, sizes)
                within[kind] = (sel, sizes, p)
                if rechain is None:
                    t.loc[sel, "prob"] = float(kag["priors"][kind]) * p
            if rechain is not None:                           # the chain's chances of the sets, with the sets' new insides
                through, told, post = rechain
                t["prob"], t["belief"] = through(told), through(post)

        if docs_w:
            kept = keep()
            try:
                q = t["q_mass"].to_numpy(np.float64)
                found = zdocs.read(docs, np.unique(q[np.isfinite(q)]), zevid.DOCS_PPM)
                pop = zdocs.of(found, t["key14"].to_numpy(dtype=object))
                t["docs"] = np.where(t["set"].isin(zevid.DOCS_KINDS).to_numpy(), pop, np.nan)   # K and P only, as the bench: xdocs and the stack read it
                if "promo" in after:                          # the counts apart, for the learned promotion (casmi26.zero.promo.COUNTS)
                    for name, v in zdocs.more(found, t["key14"].to_numpy(dtype=object)).items():
                        t[name] = np.where(t["set"].isin(zevid.DOCS_KINDS).to_numpy(), v, np.nan)
                more, sets_said = {}, {}
                for kind, w in docs_w.items():
                    if kind not in within:
                        continue
                    sel = within[kind][0]
                    more[kind] = w * pop[sel]
                    sets_said[kind] = {"candidates": int(sel.sum()), "documented": round(float((pop[sel] > 0).mean()), 4)}
                into_sets(more)
                info["docs"] = {"weights": docs_w, "rows": int(len(found)), "sets": sets_said, "table": Path(docs).name,
                                "firsts": firsts(kept[2], t["prob"].to_numpy(np.float64))}
            except Exception as err:  # noqa: BLE001
                back(kept)
                info["docs"] = lost("the documentation", err)
        if np_w:
            kept = keep()
            try:
                began = time.time()
                rows = np.zeros(len(t), bool)
                for kind in np_w:
                    if kind in within:
                        rows |= within[kind][0]
                if not rows.any():
                    raise ValueError(f"the list {which} has none of the sets --np names ({', '.join(np_w)})")
                raw = np.full(len(t), np.nan)
                smiles = t.loc[rows, "smiles"].to_numpy(dtype=object)
                raw[rows] = znp.scores(smiles, procs)
                t["np"] = raw                                 # the stack's set docs reads it
                more, sets_said = {}, {}
                for kind, w in np_w.items():
                    if kind not in within:
                        continue
                    sel, sizes, _ = within[kind]
                    more[kind] = w * znp.evidence(raw[sel], np.repeat(np.arange(len(sizes)), sizes))
                    known = np.isfinite(raw[sel])
                    sets_said[kind] = {"candidates": int(sel.sum()), "scored": round(float(known.mean()), 4) if sel.any() else 0.0,
                                       "natural": round(float((raw[sel][known] > 0).mean()), 4) if known.any() else 0.0}
                if not np.isfinite(raw[rows]).any():
                    raise ValueError("no candidate has an NP-likeness: RDKit's scorer gave none")
                into_sets(more)
                info["np"] = {"weights": {k: w for k, w in np_w.items() if k in sets_said}, "structures": int(len(set(smiles.tolist()))),
                              "seconds": round(time.time() - began, 1), "clip": znp.CLIP, "sets": sets_said,
                              "firsts": firsts(kept[2], t["prob"].to_numpy(np.float64))}
            except Exception as err:  # noqa: BLE001
                back(kept)
                info["np"] = lost("the NP-likeness", err)
        if isdb_w:
            kept = keep()
            try:
                began = time.time()
                if "K" not in within:
                    raise ValueError(f"the list {which} has no set K: --isdb weighs the known structures")
                bank = zisdb.Bank(isdb)
                sel = within["K"][0]
                idx = np.flatnonzero(sel)
                keys = t["key14"].to_numpy(dtype=object)[idx]
                val = np.full(len(idx), np.nan)
                for m, j in pd.Series(np.arange(len(idx))).groupby(t["mol"].to_numpy()[idx]).indices.items():
                    q_rows = store.query_rows(int(m), zisdb.MAX_SPEC)
                    if not len(q_rows):
                        continue
                    lens = store.off[q_rows + 1] - store.off[q_rows]
                    g = _ranges(store.off[q_rows], lens)
                    q = zisdb.ready(Spectra(_offsets(lens), np.asarray(store.mz[g], np.float32), np.asarray(store.it[g], np.float32)))
                    val[j] = bank.best(q, store.row_pol[q_rows], keys[j])
                into_sets({"K": isdb_w * np.nan_to_num(val, nan=0.0)})
                info["isdb"] = {"weight": isdb_w, "candidates": int(len(idx)), "in_lotus": int(sum(k in bank.keys for k in keys)),
                                "with_a_spectrum": int(np.isfinite(val).sum()),
                                "median": round(float(np.nanmedian(val)), 4) if np.isfinite(val).any() else None,
                                "bank": int(len(bank.meta)), "seconds": round(time.time() - began, 1),
                                "firsts": firsts(kept[2], t["prob"].to_numpy(np.float64))}
            except Exception as err:  # noqa: BLE001
                back(kept)
                info["isdb"] = lost("ISDB-LOTUS", err)
        if mass:
            try:
                m = zevid.fit(t)
                ppm = zevid.ppm_of(t)
                ll = zevid.evidence(mol, ppm, m["mu"], m["sigma"])
                old = t["prob"].to_numpy(np.float64)
                now = zevid.weigh(old, mol, ll, mass)
                belief = zevid.weigh(t["belief"].to_numpy(np.float64), mol, ll, mass) if "belief" in t.columns else None
                info["mass"] = {**m, "weight": mass, "eps": zevid.EPS, "known": round(float(np.isfinite(ppm).mean()), 4) if len(ppm) else 0.0,
                                "firsts": firsts(old, now)}
                t["prob"] = now
                if belief is not None:
                    t["belief"] = belief
            except Exception as err:  # noqa: BLE001
                info["mass"] = lost("the mass evidence", err)
        t["final"] = np.log(np.maximum(t["prob"].to_numpy(np.float64), 1e-300))
        clock.mark("evidence")

    # ---- one structure per metric key, at most 25
    rows, lists = cut()
    _log(f"metric keys: {cache.new:,} computed", start)
    clock.mark("keys")

    from casmi26.submission import build, validate, write

    # ---- after the gate (casmi26.zero.after): the lists ordered again by evidence no ranker reads
    final = lists
    if bare is not None:                                      # the list as the rankers and the gate alone leave it: the cluster's
        write(build({names[i]: g["smiles"].tolist() for i, g in bare.items()}, list(names),
                    keys={names[i]: g["metric_key"].tolist() for i, g in bare.items()}), out.with_name(BEFORE))
    if after:
        try:
            if bare is None:
                write(build({names[i]: g["smiles"].tolist() for i, g in lists.items()}, list(names),
                            keys={names[i]: g["metric_key"].tolist() for i, g in lists.items()}), out.with_name(BEFORE))

            def broke(step: str, err: Exception) -> None:     # the lists stand as they were before the step, and the log says so
                if errors == "raise":
                    raise err
                traceback.print_exception(type(err), err, err.__traceback__)
                info["fallbacks"].append(f"after {step}")
                print(f"ZINFER FALLBACK: the step {step} after the gate failed ({type(err).__name__}: {err}): the lists are as they "
                      "were before it", flush=True)

            marked = zafter.mark_gate_first(lists, bare) if "keep1" in after else lists   # keep1: the gate's first, before the evidence
            final, info["after"] = zafter.apply(after, marked, store, pack, ADDUCTS, N_TEST_ADDUCTS, "final", procs, failed, start, broke,
                                                net_w=net_w or None, extlib=extlib, fr=fr, test=test,
                                                **({"iso": iso, "iso_w": iso_w or None} if "iso" in after else {}),
                                                **({"stack": stack} if "stack" in after else {}),
                                                **({"promo": promo} if "promo" in after else {}))
        except Exception as err:  # noqa: BLE001
            if errors == "raise":
                raise
            traceback.print_exc()
            final = lists
            info["fallbacks"].append("after the gate")
            info["after"] = {"steps": [], "error": f"{type(err).__name__}: {err}"}
            print(f"ZINFER FALLBACK: the steps after the gate failed ({type(err).__name__}: {err}): the lists are the gate's", flush=True)
        clock.mark("after")

    cands = {names[i]: g["smiles"].tolist() for i, g in final.items()}
    keys = {names[i]: g["metric_key"].tolist() for i, g in final.items()}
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
        first_probability={"median": float(best[said].median()) if len(best) else None,
                           "under_0.1": int((best[said] < 0.1).sum())} if which in GATED else None,
        list_length={"full": int((length == GUESSES).sum()), "empty": int((length == 0).sum()), "median": float(np.median(length)) if n else 0.0},
        priors=kag["priors"], pack=pack.name, pubchem=pubchem.name if n_read else None, seconds=round(time.time() - start, 1),
        failed=[{"molecule": str(names[i]), "step": step, "error": text} for i, step, text in (failed or [])])
    try:                                                      # the lists are written: a look at them may not stop a run
        info["expects"] = expectation(lists, n)               # of any list: the gate gives every candidate its chance
        info["masses"] = mass_facts(store, n, qmass, lists, t)
    except Exception as err:  # noqa: BLE001
        info["masses"] = {"error": f"{type(err).__name__}: {err}"}
    if "lane4" in info:                                       # where the derivatives ended up in the lists
        listed = pd.concat([g[["mol", "set"]].assign(place=np.arange(1, len(g) + 1)) for g in lists.values()], ignore_index=True) if lists \
            else pd.DataFrame({"mol": [], "set": [], "place": []})
        mine = listed[listed["set"] == "D"]
        info["lane4"].update(lists_with_a_derivative=int(mine["mol"].nunique()), derivatives_listed=int(len(mine)),
                             first_places=int((mine["place"] == 1).sum()), in_the_first_5=int((mine["place"] <= 5).sum()),
                             prior=float(kag["priors"].get("D", 0.0)))
    if info.get("lane5") and not info["lane5"].get("missing"):   # ... and the generator's writings
        try:
            wrote = pd.concat([g[["mol", "lane"]].assign(place=np.arange(1, len(g) + 1)) for g in lists.values()], ignore_index=True) if lists \
                else pd.DataFrame({"mol": [], "lane": [], "place": []})
            wrote = wrote[wrote["lane"] == 5]
            info["lane5"].update(lists_with_a_writing=int(wrote["mol"].nunique()), writings_listed=int(len(wrote)),
                                 first_places=int((wrote["place"] == 1).sum()), in_the_first_5=int((wrote["place"] <= 5).sum()))
        except Exception as err:  # noqa: BLE001
            info["lane5"]["error"] = f"{type(err).__name__}: {err}"
    keep = rows.drop(columns=["gid"])
    keep.insert(0, "molecule_id", np.array(names, dtype=object)[keep["mol"].to_numpy()].astype(str))
    keep.to_parquet(out.with_name("zinfer_candidates.parquet"), index=False)
    clock.mark("files")
    info["seconds"] = round(time.time() - start, 1)
    info["time"] = {"hours": clock.limit / 3600.0 if clock.limit is not None else None, "procs": int(procs),
                    "steps": {k: round(v, 1) for k, v in clock.steps.items()},
                    "short": {step: {"left": int(a), "of": int(b)} for step, (a, b) in short.items() if a}}
    out.with_name("zinfer.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    for line in lines(info):
        print(line, flush=True)
    for f in info["failed"][:10]:
        print(f"ZINFER molecule {f['molecule']}: {f['step']} failed ({f['error'][:200]})", flush=True)
    print(f"ZINFER molecules that broke a step: {len(info['failed'])} | steps that fell back: {len(info['fallbacks'])}", flush=True)
    print(f"ZINFER SUBMISSION written: {out.parent.name}/{out.name} ({n:,} molecules, list {which})", flush=True)
    return info


def _members(note: dict) -> str:
    """The encoders of a pack that holds several, each with the copy it is: 'base all, s1 fold'."""
    names, copies = note.get("names") or [], note.get("copies") or []
    return ", ".join(f"{name} {copy}" for name, copy in zip(names, copies)) or f"{note.get('copy')} copies"


STEPS = {"queries": "the queries", "known": "known structures", "pubchem": "PubChem", "library": "library", "pieces": "pieces of K and P",
         "lane4": "lane 4", "pieces_d": "pieces of D", "neighbours": "neighbours by spectrum", "rankers": "rankers", "evidence": "mass and documentation", "keys": "metric keys", "after": "after the gate", "files": "files"}
MANY = ("known", "pubchem", "pieces", "lane4", "pieces_d", "neighbours", "keys")     # the steps that use every core (for an estimate on other cores)


def on_cores(time_info: dict, cores: int) -> float:
    """About how many seconds the run would take on `cores` cores: the steps that use every core, by the cores."""
    have = max(int(time_info.get("procs") or 1), 1)
    return float(sum(v * (have / cores if k in MANY and cores < have else 1.0) for k, v in (time_info.get("steps") or {}).items()))


def span(seconds: float) -> str:
    """A length of time for a log line: 7.50 h, 12 min, 40 s."""
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


def time_lines(info: dict) -> list[str]:
    """What the run took, step by step; and, when it had a limit that was short, what was not reached."""
    tm = info.get("time")
    if not tm:
        return []
    steps = ", ".join(f"{STEPS.get(k, k)} {v:.0f}" for k, v in tm["steps"].items())
    limit = span(3600.0 * tm["hours"]) if tm["hours"] is not None else None
    out = [f"ZINFER time: {span(info['seconds'])} on {tm['procs']} cores (seconds: {steps}); "
           + ("no limit given" if limit is None else f"limit {limit}" + ("" if tm["short"] else ", every step had its time"))]
    if tm["short"]:
        out.append(f"ZINFER TIME SHORT (limit {limit}): "
                   + "; ".join(f"{step}: {v['left']:,} of {v['of']:,} queries not reached" for step, v in tm["short"].items())
                   + " | those queries are listed without that step")
    return out


def mass_line(m: dict) -> str:
    """mass_facts as a log line."""
    if "error" in m:
        return f"ZINFER masses: not looked at ({m['error'][:160]})"
    a, f, s, c = m["adducts"], m["first"], m["strong"], m.get("candidates")

    def cell(d: dict) -> str:
        return f"{d['p50']:+.2f} ({d['p05']:+.2f} to {d['p95']:+.2f}, within 0.1 for {d['under_0.1']:.0%}) over {d['n']:,}"

    out = "ZINFER masses, ppm: " + (
        f"{a['n']:,} of {m['molecules']:,} molecules were measured as two adducts or more, whose neutral masses are {a['p50']:.2f} apart "
        f"(median; 95th percentile {a['p95']:.2f}; under 0.1 for {a['under_0.1']:.0%})" if a["n"] else "no molecule was measured as two adducts")
    if f["n"]:
        out += (f" | the first structure's mass minus the query's, median (5th to 95th percentile): {cell(f)} lists; "
                + (f"{cell(s)} with a strong library match" if s["n"] else "none with a strong library match"))
    if c:
        out += f" | of {c['n']:,} candidates with a mass, {c['within_2']:.0%} are within 2 of {c['centre']:+.2f}, {c['within_5']:.0%} within 5"
    return out


def gate_lines(g: dict, which: str) -> list[str]:
    """What the pack's chain read of the file, then what the list does with it (two lines: scripts/ship_zero.sh shows
    400 characters of each)."""
    if "error" in g:
        return [f"ZINFER gate: the pack's chain was not read ({g['error'][:200]}): the list {which} keeps the constants"]
    name = {"K": "among the known structures", "P": "in PubChem's set", "D": "among the derivatives"}
    cells = []
    for k, v in g["one_by_one"].items():
        whole = g["as_a_whole"].get(k, 0.0) * (g.get("discount", 1.0) if k == "D" else 1.0)
        cells.append(f"{name.get(k, k)} for {v:.1%} read one by one, {whole:.1%} read as a whole"
                     + (f" (within {g['spread'][k]:.0%})" if g.get("spread", {}).get(k) else "") + f", the constants say {g['constants'].get(k, 0.0):.1%}")
    flat = [k for k, v in g["learnt"].items() if v != "model"]
    f, b = g["firsts"], (g.get("bench") or {}).get("change")
    moves = ", ".join(f"{k} {v:,}" for k, v in f.items() if ">" in k)
    return [f"ZINFER gate reads, by the {g['by']}, where the answers of this file's molecules are: " + " | ".join(cells),
            "ZINFER gate: "
            + (f"the list {which} follows it at strength {g['strength']:g}: its first structure is another than the constants' for "
               if g.get("follows") else f"the list {which} keeps the constants; at strength {g['strength']:g} the first structure would be another for ")
            + f"{f['other']:,} of {f['of']:,} molecules" + (f" ({moves})" if moves else "")
            + (f"; on the bench the chain was worth {b['board']:+.4f} ({b['board_calibrated']:+.4f} as September paid it)" if b else "")
            + (f"; no model for {', '.join(flat)}: the share of the bench stands for it" if flat else "")]


def pub_line(p: dict, which: str) -> str:
    """What the pack's public column found in the file, and what the list does with it."""
    if "error" in p:
        return f"ZINFER public column: not read ({p['error'][:200]}): the list {which} is what it is without it"
    th, f, b = p["theta"], p["firsts"], p.get("bench") or {}
    b = b.get(p.get("fitted_on")) or b.get("every")
    return (f"ZINFER public column: {p['with_value']:.1%} of the known candidates of {p['molecules']:,} molecules have a value "
            f"({p['without_an_mh_spectrum']:,} molecules have no [M+H]+ spectrum); a {th['a']:.3f}, w {th['w']:.2f}, w_z {th['w_z']:.3f}; "
            + (f"the list {which} follows it: {'' if which == 'pub' else 'with the constants, '}its first structure is another than "
               f"{p.get('against') or 'main'}'s for " if p.get("follows") else
               f"the list {which} does not read it; with it the first structure would be another for ")
            + f"{f['other']:,} of {f['of']:,} molecules"
            + (f"; on the bench it was worth {b['board']:+.4f} for {p.get('fitted_on')} ({b['board_calibrated']:+.4f} as September paid it)" if b else ""))


def expects_line(x: dict, which: str) -> str:
    """expectation as a log line."""
    by = ", ".join(f"from {k} for {v['right']:.1%} of its {v['lists']:,} lists" for k, v in x["first_by_set"].items())
    return (f"ZINFER expects, list {which}, if the gate's probabilities are right: MRR@25 {x['mrr']:.3f} on this file (the answer first for "
            f"{x['first']:.1%} of the molecules, second for {x['second']:.1%}, in the list for {x['in_the_list']:.1%}); a first place is right "
            + (by or "nowhere"))


def lines(info: dict) -> list[str]:
    lib, kw, pw, ln = info["library"], info["known_window"], info["pubchem_window"], info["list_length"]
    n = max(info["molecules"], 1)
    enc = info.get("encoder") or {}
    plain = WITH_PUB.get(info["list"], info["list"])            # the list this one is without the public column
    under = "the chain" if plain in FOLLOWS else "the board's shares"
    out = [*([f"ZINFER encoders: {enc['encoders']} read as one ({_members(enc)}; steps up to {enc.get('step')})"] if enc.get("encoders") else []),
           f"ZINFER {info['molecules']:,} molecules, {info['spectra']:,} spectra ({info['spectra_with_peaks']:,} with peaks); "
           f"{info['with_query']:,} molecules have a query, {info['more_than_max_spec']:,} more spectra than the encoder reads; collision "
           f"energy known for {info['energy_known']:.0%}; spectra with an adduct outside the test's ten: {info['other_adduct_spectra']:,}",
           "ZINFER adducts: " + ", ".join(f"{k} {v:,}" for k, v in sorted(info["adducts"].items(), key=lambda kv: -kv[1])[:12])
           + " | polarity: " + ", ".join(f"{k} {v:,}" for k, v in info["polarity"].items()),
           f"ZINFER windows: known structures median {kw['median']:.0f} ({kw['empty']:,} queries with none); "
           + (f"PubChem median {pw['median']:.0f} ({pw['empty']:,} with none; {pw['read']:,} structures read)" if info["list"] in GATED
              else f"PubChem is not read for the list {info['list']}"),
           *([mass_line(info["masses"])] if info.get("masses") else []),
           f"ZINFER library: {lib['molecules_with_a_measured_candidate']:,} molecules have a candidate the training file measured "
           f"({lib['molecules_with_a_measured_candidate'] / n:.1%}); {lib['strong_match']:,} with a similarity of {lib['strong']} or more "
           f"({lib['strong_match'] / n:.1%}; the board's share of world A is read as {bench.QUOTA['A']:.0%}); {lib['copies_left_out']:,} pairs left "
           f"out as copies of a query spectrum",
           *([f"ZINFER fragments: {info['fragments']['with_value']:.1%} of the {info['fragments']['structures']:,} candidates have the "
              f"evidence of their own pieces"
              + ("" if not info.get("judge") else "; NO judge: its score is missing for every candidate" if "copy" not in info["judge"]
                 else f"; the judge ({info['judge']['copy']} copy, step {info['judge'].get('step')}"
                      + (f", reading the simulator {info['judge']['shares']}: {info['judge'].get('shares_from')}" if info["judge"].get("shares") else "")
                      + f") scored {info['judge'].get('with_value', 0.0):.1%}")
              + ("" if not info.get("sim") else "; NO simulator: its score is missing for every candidate" if "copy" not in info["sim"]
                 else f"; the simulator{'s' if len(info['sim']['simulators']) > 1 else ''} {' + '.join(info['sim']['simulators'])} "
                      f"({info['sim']['copy']} cop{'ies' if len(info['sim']['simulators']) > 1 else 'y'}, step{'s' if len(info['sim']['steps']) > 1 else ''} "
                      f"{', '.join(str(s) for s in info['sim']['steps'])}) scored {info['sim'].get('with_value', 0.0):.1%}, with the columns of "
                      "a table of named simulators" if info["sim"].get("simulators")
                 else f"; the simulator ({info['sim']['copy']} copy, step {info['sim'].get('step')}) scored {info['sim'].get('with_value', 0.0):.1%}")]
             if info.get("fragments") else []),
           *([f"ZINFER neighbours by spectrum: NONE ({nbs['error'][:200]}): no candidate has their columns" if "error" in nbs else
              f"ZINFER neighbours by spectrum: {nbs['with_a_neighbour']:,} of {nbs['queries']:,} queries have some among {nbs['references']:,} "
              f"reference spectra of {nbs['molecules']:,} molecules ({nbs['seconds']:.0f} s)"
              + (f", {nbs['left']:,} queries were not reached" if nbs.get("left") else "")
              + ("" if nbs.get("with_value") is None else f"; {nbs['with_value']:.1%} of the candidates have a value")
              + ("" if nbs.get("parents_with_value") is None else f"; derivatives whose parent has one: {nbs['parents_with_value']:.1%}")]
             if (nbs := info.get("neighbours")) else []),
           *([f"ZINFER second engine: NONE ({e2i['error'][:200]}): the ranker of K read its column as missing" if "error" in e2i else
              f"ZINFER second engine: {e2i['rows']:,} candidates of K, {e2i['with_value'] or 0:.1%} with a value"
              + ("" if e2i.get("pieces") else " (no pieces: their columns were 0)")]
             if (e2i := info.get("e2")) else []),
           *([f"ZINFER lane 4: {l4['with_derivatives']:,} of {l4.get('asked', l4['queries']):,} queries have derivatives"
              + (f", {l4['left']:,} more were not asked" if l4.get("left") else "") + f" (median {l4['derivatives_median']:,.0f} "
              f"from {l4['parents_mean']} parents, chosen by {l4['choice']} among {l4['known']:,} known structures; {l4['core_seconds_per_query']} "
              f"s of one core per query); {l4.get('in_the_set', 0):,} candidates K and P do not hold; with the set's prior of "
              f"{l4.get('prior', 0.0):.4f}, {l4.get('lists_with_a_derivative', 0):,} lists hold a derivative, {l4.get('first_places', 0):,} in the "
              f"first place, {l4.get('in_the_first_5', 0):,} derivatives are among the first 5"] if (l4 := info.get("lane4")) else []),
           *([f"ZINFER lane 5 in the set D: {l5['written']:,} writings of {l5['molecules']:,} queries; {l5['in_the_set']:,} candidates K, P and "
              f"the derivatives do not hold, {l5['derived_too']:,} derivatives and {l5.get('in_p', 0):,} candidates of P the generator wrote too; "
              f"{l5.get('lists_with_a_writing', 0):,} "
              f"lists hold a writing, {l5.get('first_places', 0):,} in the first place, {l5.get('in_the_first_5', 0):,} writings are among the "
              "first 5"] if (l5 := info.get("lane5")) and not l5.get("missing") else []),
           f"ZINFER list {info['list']}: " + (f"K by its {info.get('K_by')}, P by its {info.get('P_by')}"
                                              + (f", D by its {info.get('D_by')}" if info.get("D_by") else
                                                 ", NO derivatives" if FOLLOWS.get(plain, plain) == "derived" else "")
                                              if info["list"] in GATED else
                                              f"K by its {info.get('K_by')}" if info["list"] == "known" else "by the library's similarity")
           + "; the first candidate comes from "
           + (", ".join(f"{k} {v:,} ({v / n:.1%})" for k, v in info["first_from"].items()) or "nowhere")
           + (f"; its probability under {under}: median {info['first_probability']['median']:.3f}, under 0.1 for "
              f"{info['first_probability']['under_0.1']:,}" if info.get("first_probability") and info["first_probability"]["median"] is not None
              else ""),
           *([pub_line(info["pub"], info["list"])] if info.get("pub") else []),
           *(gate_lines(info["gate"], info["list"]) if info.get("gate") else []),
           *([expects_line(info["expects"], info["list"])] if info.get("expects") else []),
           *([zevid.docs_line(info["docs"])] if info.get("docs") else []),
           *([znp.line(info["np"])] if info.get("np") else []),
           *([zisdb.line(info["isdb"])] if info.get("isdb") else []),
           *([zevid.mass_line(info["mass"])] if info.get("mass") else []),
           *(zafter.lines(info["after"]) if info.get("after") else []),
           f"ZINFER lists: {ln['full']:,} with {GUESSES} structures, {ln['empty']:,} empty (a molecule without a list gets one carbon atom), "
           f"median length {ln['median']:.0f} | {info['seconds']:.0f} s on {info['device']}",
           *time_lines(info)]
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pubchem", default=None); ap.add_argument("--list", dest="which", choices=LISTS, default="main")
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--errors", choices=ERRORS, default="molecule"); ap.add_argument("--device", default=None)
    ap.add_argument("--hours", type=float, default=0.0, help="the time the run may take (0: all it needs)")
    ap.add_argument("--writings", default=None, help="the generator's writings for the same file (casmi26.zero.lane5): they join the set D")
    ap.add_argument("--after", default="", help="steps of casmi26.zero.after that order the finished lists again: net,uniq / adducts,synth / keep1,swap,d2,lib")
    ap.add_argument("--mass", type=float, default=0.0, help="the weight of the mass evidence (casmi26.zero.evid; 0: not read)")
    ap.add_argument("--docs", default=None, help="docs.parquet of casmi26.zero.docs (cluster/zero_docs.sh)")
    ap.add_argument("--docs-weight", default="", help="the weight of the documentation inside the sets K and P: 0.3, or K:0.2,P:0.4")
    ap.add_argument("--np", dest="np_weight", default="", help="the weight of the NP-likeness inside the sets (casmi26.zero.nplike): 0.5, or P:1,K:0.5")
    ap.add_argument("--net-w", type=float, default=0.0, help="the weight of the step net of --after (0: casmi26.zero.after.NET_W)")
    ap.add_argument("--extlib", default=None, help="the folder of casmi26.zero.extlib: public libraries outside the training file")
    ap.add_argument("--isdb", default=None, help="the bank of casmi26.zero.isdb (ISDB-LOTUS, cluster/zero_isdb.sh)")
    ap.add_argument("--fr", default=None, help="the folder of the public FR 3-25 files (casmi26.zero.fr325), for --after ...,fr325")
    ap.add_argument("--stack", default=None, help="the folder of the step stack (stack.txt, stack.json of casmi26.zero.stack); left out: the pack")
    ap.add_argument("--promo", default=None, help="the folder of the step promo (promo.txt, promo.json of casmi26.zero.promo); left out: the pack")
    ap.add_argument("--isdb-weight", type=float, default=0.0, help="the weight of ISDB-LOTUS inside the set K (0: not read)")
    ap.add_argument("--sim", action="append", default=[], help="NAME=STORE, once per simulator of the step iso (glacier=..., iceberg=...)")
    ap.add_argument("--iso", default="", help="the simulators the step iso of --after reads: glacier, iceberg, s or a combination like glacier+s")
    ap.add_argument("--iso-w", type=float, default=0.0, help="the weight of the step iso (0: casmi26.zero.isosim.SHIP_W)")
    a = ap.parse_args(argv)
    run(a.test, a.pack, a.out, a.pubchem, a.which, a.procs, a.limit, a.errors, a.device, hours=a.hours, writings=a.writings, after=a.after, mass=a.mass, docs=a.docs,
        docs_weight=a.docs_weight, np_weight=a.np_weight, net_w=a.net_w, extlib=a.extlib, isdb=a.isdb, isdb_weight=a.isdb_weight,
        fr=a.fr, sims=dict(x.split("=", 1) for x in a.sim), iso=a.iso, iso_w=a.iso_w, stack=a.stack, promo=a.promo)


if __name__ == "__main__":
    cli()
