"""Lane 4: the derivatives of the known structures the encoder finds nearest to the query.

A query gets (1) its parents: among the known structures whose mass is one or two rules away from the query's
(casmi26.zero.derive), the ones the encoder scores highest, one per InChIKey first block, so many of each kind: one
rule away, two rules away, isomers of the query (a group moved); (2) every derivative of those parents that has the
query's mass; (3) the encoder's scores for the derivatives, as for any other candidate. A derivative several parents
give has that many votes. What the query's own mass window already holds among the known structures is left to lane 2.
A structure of the training file is derived from its parent (parent_forms): a salt as a library files it gives nothing.

On the bench (casmi26.zero.bench) the parents lose what the world hides: the answer itself in worlds C, D and E (a
molecule the databases do not hold cannot be its own parent), its relatives too in world E. So D and E, empty for the
database lanes, get their first candidates here, and this module measures them alone: how often the answer is among
the derivatives, where the encoder puts it, and which rules gave it, for every way of choosing the parents (CHOICES).
`--oracle` adds the count with the parents chosen by the true fingerprint of the answer: what these rules would
reach with a perfect choice.

`--specnb` gives the query's neighbours by spectrum (casmi26.zero.specnb): the molecules of the training file whose
spectra look like the query's when a group may have changed. With them two more ways of choosing the parents can be
measured: spec, the known structures one or two rules away by that similarity alone (only the ones that have it: often
fewer than the places); mix3, one from the spectra, one from the encoder's order, one from the Tanimoto, in turn. The
encoder guesses what the answer is like; a spectrum that shares the query's fragments, moved by a group, shows it.

    python -m casmi26.zero.lane4 --folds SPLIT --pred ENC/panel_pred_fold.npz --out OUT [--ckpt ENC/enc_fold.pt]
        [--coconut coconut.parquet] [--worlds D,E] [--parents 14,6,10] [--top 300] [--oracle 30] [--choices mix,enc,tani]
        [--specnb SPECNB] [--limit N] [--procs 28]
Writes in OUT: lane4_rows.parquet (every proposal: mol, world, lane, smiles, key14, s_fp, s_emb, score, and where it
comes from: parent, path, steps, votes, p_rank, p_score), lane4_reach.csv (per molecule, world and choice of parents),
lane4.json. The log ends with the lines to read (ZLANE4).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench, derive, lanes
from casmi26.zero import fp as zfp

PPM = 10.0
PER_PARENT = 300        # derivatives kept of one parent
TOP = 300               # proposals kept per query, as the database lanes
POOL = 20               # the parents of a kind are chosen among POOL times as many best-scoring structures (a world hides some of these)
STALL = 900.0           # seconds without any answer after which a lane that has a time limit stops waiting for the queries still out
SLOWER = 8.0            # ... or this many times the longest wait between two answers so far, when that is longer
VARIANT = {"A": "nothing", "B": "nothing", "C": "answer", "D": "answer", "E": "relatives"}
_G: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def sparse_bits(fps: np.ndarray):
    """Packed fingerprints [n, bytes] as a sparse 0/1 matrix [n, bits]: f . z for every structure in one product."""
    import scipy.sparse as sp

    n = len(fps)
    counts = np.zeros(n + 1, np.int64)
    parts = []
    for a in range(0, n, 32768):
        row, col = np.nonzero(np.unpackbits(fps[a : a + 32768], axis=1))
        counts[a + 1 : a + 1 + min(32768, n - a)] = np.bincount(row, minlength=min(32768, n - a))
        parts.append(col.astype(np.int32))
    indices = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    return sp.csr_matrix((np.ones(len(indices), np.float32), indices, np.cumsum(counts)), shape=(n, fps.shape[1] * 8 if n else zfp.NBITS))


class Parents:
    """The known structures as parents: sorted by mass, with what the encoder needs to score all of them at once."""

    def __init__(self, known: dict, tower=None, emb=None, draw=None):
        """known: casmi26.zero.lanes.known_table; tower: the encoder's molecule tower, on the CPU when workers will score
        with it; emb: the tower's embeddings of the known structures when something else already made them; draw: the
        structure each one is derived from (parent_forms), as written when left out."""
        order = np.argsort(known["mass"], kind="stable")
        if (np.diff(order) > 0).all():                                   # sorted already (known_table): no copy of the big arrays
            order = slice(None)
        self.mass = np.asarray(known["mass"], np.float64)[order]
        self.smiles = np.asarray(known["smiles"], dtype=object)[order]
        self.draw = self.smiles if draw is None else np.asarray(draw, dtype=object)[order]
        self.key14 = np.asarray(known["key14"], dtype=object)[order]
        mol = known.get("mol")
        self.mol = np.asarray(mol, dtype=object)[order] if mol is not None else np.full(len(self.mass), None, dtype=object)
        self.fp = np.asarray(known["fp"], np.uint8)[order]
        self.bits = sparse_bits(self.fp)
        self.n_bits = np.asarray(self.bits.sum(1)).ravel().astype(np.float32)
        self.tower = tower
        self.emb = None if tower is None else np.asarray(emb, np.float32)[order] if emb is not None else tower(self.fp)

    def __len__(self) -> int:
        return len(self.mass)

    def scores(self, z: np.ndarray, e: np.ndarray | None) -> dict:
        """The encoder's scores of every known structure for one query: fp (and emb, logit with a tower) as for any
        candidate, and tani, the Tanimoto of its fingerprint to the predicted bits taken as probabilities: a parent
        is not the answer, and tani also counts what the parent lacks."""
        z = np.asarray(z, np.float32)
        s = {"fp": np.asarray(self.bits @ z).ravel().astype(np.float32)}
        if self.emb is not None and e is not None:
            s["emb"] = (self.emb @ np.asarray(e, np.float32)).astype(np.float32)
            s["logit"] = self.tower.scale_fp * s["fp"] + self.tower.scale_emb * s["emb"]
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        inter = np.asarray(self.bits @ prob).ravel()
        s["tani"] = (inter / np.maximum(self.n_bits + prob.sum() - inter, 1e-6)).astype(np.float32)
        return s

    def kinds(self, mass: float, ppm: float = PPM) -> np.ndarray:
        """What every known structure can be to a query of mass `mass`: 0 nothing, derive.ONE a parent one rule away,
        derive.TWO two rules away, derive.SAME an isomer (a group moved)."""
        iv = derive.changes(mass, ppm)
        lo, hi = np.searchsorted(self.mass, iv["low"]), np.searchsorted(self.mass, iv["high"], side="right")
        out = np.zeros(len(self.mass), np.int8)
        for kind in (derive.TWO, derive.SAME, derive.ONE):               # where two changes meet, the nearer one stands
            sel = iv["kind"] == kind
            mark = np.zeros(len(self.mass) + 1, np.int32)
            np.add.at(mark, lo[sel], 1)
            np.add.at(mark, hi[sel], -1)
            out[np.cumsum(mark[:-1]) > 0] = kind
        return out

    def tanimoto(self, packed: np.ndarray) -> np.ndarray:
        """Tanimoto of every known structure to one packed fingerprint."""
        one = np.unpackbits(packed).astype(np.float32)
        inter = np.asarray(self.bits @ one).ravel()
        return inter / np.maximum(self.n_bits + one.sum() - inter, 1.0)

    def window(self, mass: float, ppm: float = PPM) -> slice:
        lo, hi = np.searchsorted(self.mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return slice(int(lo), int(hi))


def parent_forms(folds, known: dict) -> np.ndarray:
    """The structure each known one is derived from. A library files salts, labelled standards and ions; the split
    (folds/molecules.parquet) holds for each the parent its mass and its fingerprint are those of: the largest piece,
    neutral, without isotope labels (casmi26.zero.keys). The rules start from that one; a structure the training file
    does not hold starts as written."""
    s = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["smiles", "parent"])
    of = {a: b for a, b in zip(s["smiles"], s["parent"]) if isinstance(b, str) and b}
    return np.array([of.get(x, x) for x in known["smiles"]], dtype=object)


def first_per_key(keys, k: int) -> np.ndarray:
    """Positions of the first k different keys, in order."""
    seen, out = set(), []
    for j, key in enumerate(keys):
        if key not in seen:
            seen.add(key)
            out.append(j)
            if len(out) >= k:
                break
    return np.array(out, np.int64)


def gather(parents, derived: dict) -> dict:
    """The derivatives of some parents (in the order of their rank): {smiles: [rank of the first parent, its position
    in the table, path, votes]}."""
    out: dict = {}
    for rank, p in enumerate(parents, 1):
        for smi, path in derived[int(p)].items():
            got = out.get(smi)
            if got is None:
                out[smi] = [rank, int(p), path, 1]
            else:
                got[3] += 1
    return out


def score_products(smiles: list, z, e, tower, fps_of: dict) -> dict:
    """The encoder's scores of derivatives (fps_of: a cache of their packed fingerprints, filled here)."""
    for smi in smiles:
        if smi not in fps_of:
            fps_of[smi] = zfp.packed(smi)
    ok = np.array([fps_of[smi] is not None for smi in smiles], bool)
    fps = np.stack([fps_of[smi] if fps_of[smi] is not None else np.zeros(zfp.NBYTES, np.uint8) for smi in smiles]) if smiles else np.zeros((0, zfp.NBYTES), np.uint8)
    s = {"fp": lanes.fp_scores(fps, z) if len(fps) else np.zeros(0, np.float32), "ok": ok, "fps": fps}
    if tower is not None and e is not None and len(fps):
        s["emb"] = (tower(fps) @ np.asarray(e, np.float32)).astype(np.float32)
        s["logit"] = tower.scale_fp * s["fp"] + tower.scale_emb * s["emb"]
    return s


def derive_all(P: Parents, parents, mass: float, derived: dict, ppm: float = PPM, per_parent: int = PER_PARENT) -> dict:
    """The derivatives at `mass` of every parent not yet in the cache `derived` ({position in the table: {smiles: path}})."""
    for p in parents:
        if int(p) not in derived:
            derived[int(p)] = derive.derive(P.draw[int(p)], mass, ppm, limit=per_parent)
    return derived


def propose(P: Parents, z, e, mass: float, parents: np.ndarray, p_scores: np.ndarray, derived: dict, fps_of: dict, keys_of: dict,
            order: str = "logit", top: int = TOP, skip=frozenset(), ppm: float = PPM, per_parent: int = PER_PARENT) -> dict:
    """The lane's proposals for one query from the given parents (positions in the table, best first). derived, fps_of,
    keys_of: caches of the derivatives per parent, of their fingerprints and of their keys, filled here. skip: InChIKey
    first blocks another lane holds. The rows come best first, one per InChIKey first block."""
    got = gather(parents, derive_all(P, parents, mass, derived, ppm, per_parent))
    smiles = list(got)
    s = score_products(smiles, z, e, P.tower, fps_of)
    order = order if order in s else "fp"
    rank = np.argsort(-np.where(s["ok"], s[order], -np.inf), kind="stable")
    rows = {k: [] for k in ROW}
    seen = set(skip)
    n_skip = 0
    for j in rank:
        if not s["ok"][j] or len(rows["smiles"]) >= top:
            break
        smi = smiles[j]
        if smi not in keys_of:
            keys_of[smi] = derive.key_of(smi) or smi
        key = keys_of[smi]
        if key in seen:
            n_skip += key in skip
            continue
        seen.add(key)
        p_rank, p, path, votes = got[smi]
        for k, v in (("smiles", smi), ("key14", key), ("s_fp", float(s["fp"][j])), ("s_emb", float(s["emb"][j]) if "emb" in s else np.nan),
                     ("score", float(s[order][j])), ("parent", P.key14[p]), ("path", path), ("steps", path.count(">") + 1), ("votes", votes),
                     ("p_rank", p_rank), ("p_score", float(p_scores[p_rank - 1]))):
            rows[k].append(v)
    return {"rows": rows, "n": len(smiles), "skipped": n_skip, "products": got, "scores": s, "smiles": smiles, "order": order}


def choose(P: Parents, score: np.ndarray, ok: np.ndarray, k: int, hide=None, pool: int = POOL) -> np.ndarray:
    """The k best-scoring structures among `ok`, one per key, best first (hide: a function of positions in the table
    that says which to leave out)."""
    idx = np.flatnonzero(ok)
    n = min(len(idx), pool * k)
    if not n or k <= 0:
        return np.zeros(0, np.int64)
    best = idx[np.argpartition(-score[idx], n - 1)[:n]]
    best = best[np.argsort(-score[best], kind="stable")]
    if hide is not None:
        best = best[~hide(best)]
    return best[first_per_key(P.key14[best], k)]


CHOICES = ("mix", "enc", "tani")
SOURCES = {"enc": ("enc",), "tani": ("tani",), "mix": ("enc", "tani"), "spec": ("spec",), "mix3": ("spec", "enc", "tani")}   # what a choice takes in turn
SHARE = {derive.ONE: 14, derive.SAME: 6, derive.TWO: 10}    # parents per query by what they are to it (30 in all)
KIND = {derive.ONE: "one rule away", derive.SAME: "isomers", derive.TWO: "two rules away"}


def parents_of(P: Parents, s: dict, kinds: np.ndarray, choice: str = "mix", share=None, hide=None, order: str = "logit") -> tuple[np.ndarray, np.ndarray]:
    """The parents of one query, best first by the encoder's score as candidates, and that score. Each kind of parent
    (derive.ONE, SAME, TWO) has its own places (share), or the isomers of the query, which the encoder is taught to
    put first, would take them all. choice: enc, the encoder's order for candidates; tani, the Tanimoto to the predicted
    bits; mix, one from each in turn. With s["spec"], the similarity of a known structure's reference spectra to the
    query's (spec_scores; 0: none): spec, by that similarity, the structures that have one only; mix3, one from the
    spectra, one from the encoder's order, one from the Tanimoto, in turn."""
    order = order if order in s else "fp"
    got = []
    for kind, k in (share or SHARE).items():
        ok = kinds == kind
        picks = []
        for name in SOURCES.get(choice, SOURCES["mix"]):
            if name == "spec":
                if "spec" in s:
                    picks.append(choose(P, s["spec"], ok & (s["spec"] > 0), k, hide))
            else:
                picks.append(choose(P, s[order if name == "enc" else "tani"], ok, k, hide))
        if len(picks) == 1:
            got.append(picks[0])
        elif picks:
            turns = np.array([p[r] for r in range(max(len(p) for p in picks)) for p in picks if r < len(p)], np.int64)
            got.append(turns[first_per_key(P.key14[turns], k)] if len(turns) else turns)
    got = np.concatenate(got) if got else np.zeros(0, np.int64)
    got = got[np.argsort(-s[order][got], kind="stable")]
    return got, s[order][got].astype(np.float32)


def spec_scores(n: int, entry) -> np.ndarray:
    """The neighbours by spectrum of one query as a score of every known structure: entry is (positions in the table,
    similarities), None when the query has none."""
    out = np.zeros(n, np.float32)
    if entry is not None and len(entry[0]):
        np.maximum.at(out, np.asarray(entry[0], np.int64), np.asarray(entry[1], np.float32))
    return out


def uses_spec(choice: str) -> bool:
    """Whether a way of choosing the parents reads the query's neighbours by spectrum (spec, mix3)."""
    return "spec" in SOURCES.get(choice, ())


def spec_of(rows: pd.DataFrame, P: Parents) -> dict:
    """{query: (positions in the table, similarities)} from rows of casmi26.zero.specnb (mol: the query, nb: the
    neighbour, a molecule of the library by its name, sim; own when there: the query's own spectra, left out, for the
    answer is no parent of itself). A neighbour that is no known structure of the table has no place."""
    f = rows[~rows["own"].to_numpy(bool)] if "own" in rows.columns else rows
    where = {m: j for j, m in enumerate(P.mol) if isinstance(m, str)}
    pos = f["nb"].map(where)
    f = f[pos.notna().to_numpy()].assign(pos=pos.dropna().to_numpy(np.int64))
    return {m: (g["pos"].to_numpy(np.int64), g["sim"].to_numpy(np.float32)) for m, g in f.groupby("mol", sort=False)}


def read_specnb(folder, P: Parents) -> dict:
    """{panel molecule: (positions in the table, similarities)} from the bench's neighbours by spectrum
    (casmi26.zero.specnb), as spec_of reads them."""
    return spec_of(pd.read_parquet(Path(folder) / "specnb_rows.parquet", columns=["mol", "nb", "own", "sim"]), P)


# ---- real queries -----------------------------------------------------------------------------------------------
ROW = ("smiles", "key14", "s_fp", "s_emb", "score", "parent", "path", "steps", "votes", "p_rank", "p_score")


def _query(i: int) -> tuple:
    """One real query: (its position, its rows, what was done, the error if it broke)."""
    g = _G
    P = g["P"]
    start = time.time()
    try:
        z, e, q = g["z"][i], g["e"][i], float(g["qmass"][i])
        s = P.scores(z, e)
        if g.get("spec") is not None:                                 # the query's neighbours by spectrum, as on the bench
            s["spec"] = spec_scores(len(P), g["spec"].get(i))
        parents, p_scores = parents_of(P, s, P.kinds(q, g["ppm"]), g["choice"], g["share"], None, g["order"])
        skip = frozenset(P.key14[P.window(q, g["ppm"])])              # as on the bench: the window's known structures are lane 2's
        got = propose(P, z, e, q, parents, p_scores, {}, {}, {}, g["order"], g["top"], skip, g["ppm"], g["per_parent"])
        return i, got["rows"], {"parents": int(len(parents)), "derivatives": int(got["n"]), "seconds": time.time() - start}, None
    except Exception as err:  # noqa: BLE001  the caller decides what a broken molecule costs
        return i, None, {"parents": 0, "derivatives": 0, "seconds": time.time() - start}, err


def propose_queries(P: Parents, z, e, qmass, todo, choice: str = "mix", share=None, order: str = "logit", top: int = TOP,
                    ppm: float = PPM, per_parent: int = PER_PARENT, procs: int = 1, seconds: float | None = None,
                    row_seconds: float = 0.0, seed: int = 0, spec: dict | None = None) -> tuple[pd.DataFrame, dict, list]:
    """The lane on real queries (z, e, qmass by position; todo: the positions to ask), as the bench runs it on a panel
    molecule in a world that hides nothing. Returns (the rows: mol, lane, the columns of ROW; what was done; [(position,
    error)] of the queries that broke).
    spec: {position: (positions in the table, similarities)}, the queries' neighbours by spectrum (spec_of), which the
    choices spec and mix3 read; without it they choose as mix does (mix3) or find no parent (spec).
    seconds: the time the lane may take (None: all it needs). The queries are then asked in a random order and the
    lane stops asking when the time it took, plus row_seconds for every proposal it gave (what the steps after it
    will spend on one), reaches it: the queries not asked get nothing from this lane and are counted (left). No query
    is waited for beyond that time, nor when no answer at all has come for STALL seconds, or SLOWER times the longest
    wait so far (a worker that died takes its query with it). The rows of a query do not depend on which others were
    asked."""
    share = {int(kind): int(n) for kind, n in (share or SHARE).items()}
    _G.clear()
    _G.update(P=P, z=z, e=e, qmass=qmass, choice=choice, share=share, order=order, top=top, ppm=ppm, per_parent=per_parent,
              spec=spec if uses_spec(choice) else None)
    place = {int(i): k for k, i in enumerate(todo)}
    jobs = list(place)
    start = time.time()
    got, n_rows = [], 0

    def over() -> bool:
        return seconds is not None and len(got) < len(jobs) and time.time() - start + n_rows * row_seconds >= seconds

    def take(res) -> None:
        nonlocal n_rows
        got.append(res)
        n_rows += len(res[1]["smiles"]) if res[1] is not None else 0

    try:
        if seconds is None:                                           # all of them, in the order given
            if procs > 1 and len(jobs) > 1:
                from multiprocessing import get_context

                with get_context("fork").Pool(procs, initializer=_start) as pool:
                    got = list(pool.imap(_query, jobs, chunksize=1))
            else:
                from rdkit import RDLogger

                RDLogger.DisableLog("rdApp.*")
                got = [_query(i) for i in jobs]
        else:
            jobs = [jobs[k] for k in np.random.default_rng(seed).permutation(len(jobs))]
            if procs > 1 and len(jobs) > 1 and not over():
                from multiprocessing import TimeoutError as Late
                from multiprocessing import get_context

                with get_context("fork").Pool(procs, initializer=_start) as pool:
                    answers = pool.imap_unordered(_query, jobs, chunksize=1)
                    last, gap = time.time(), 0.0
                    while len(got) < len(jobs) and not over():
                        try:
                            take(answers.next(timeout=min(2.0, STALL)))
                            gap, last = max(gap, time.time() - last), time.time()
                        except Late:                                  # a query that takes long is not waited for past the time
                            if time.time() - last > max(STALL, SLOWER * gap):      # (leaving the pool stops its workers)
                                print(f"lane 4 STALLED: no answer for {time.time() - last:.0f} s, {len(jobs) - len(got):,} queries are left "
                                      "out (a worker may have died)", flush=True)
                                break
            else:
                from rdkit import RDLogger

                RDLogger.DisableLog("rdApp.*")
                for i in jobs:
                    if over():
                        break
                    take(_query(i))
    finally:
        _G.clear()
    got.sort(key=lambda res: place[res[0]])                           # whatever order they were asked in
    frame = _frame([{"mol": i, "world": "T", **rows} for i, rows, _, err in got if err is None]).drop(columns="world")
    frame["mol"] = frame["mol"].astype(np.int64)
    n = max(len(got), 1)
    info = {"queries": len(jobs), "asked": len(got), "left": len(jobs) - len(got),
            "with_derivatives": int(sum(1 for _, rows, _, err in got if err is None and len(rows["smiles"]))),
            "rows": int(len(frame)), "parents_mean": round(sum(st["parents"] for _, _, st, _ in got) / n, 1),
            "derivatives_median": float(np.median([st["derivatives"] for _, _, st, _ in got])) if got else 0.0,
            "core_seconds_per_query": round(sum(st["seconds"] for _, _, st, _ in got) / n, 2), "known": int(len(P)),
            "seconds": round(time.time() - start, 1),
            "choice": choice, "share": {str(k): int(v) for k, v in share.items()}, "top": top, "per_parent": per_parent, "order": order}
    if uses_spec(choice):                                             # the queries asked that had neighbours by spectrum among the parents
        info["by_spectrum"] = None if spec is None else int(sum(1 for i, *_ in got if i in spec and len(spec[i][0])))
    return frame, info, [(i, err) for i, _, _, err in got if err is not None]


# ---- the bench ------------------------------------------------------------------------------------------------
def _start() -> None:
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _answer(got: dict, panel, i: int) -> dict:
    """Where the answer of panel molecule i stands in a set of proposals (propose)."""
    own = panel.file_keys[i]
    rows = got["rows"]
    for r, key in enumerate(rows["key14"]):
        if key in own:
            return {"has": True, "rank": float(r + 1), "p_rank": int(rows["p_rank"][r]), "path": rows["path"][r], "votes": int(rows["votes"][r])}
    if got["n"]:                                                      # beyond the rows kept: by its fingerprint, then by its key
        sc = got["scores"][got["order"]]
        for j in np.flatnonzero((got["scores"]["fps"] == panel.fp[i]).all(1)):
            smi = got["smiles"][j]
            if (derive.key_of(smi) or smi) in own:
                p_rank, _, path, votes = got["products"][smi]
                return {"has": True, "rank": float((sc > sc[j]).sum() + 1), "p_rank": int(p_rank), "path": path, "votes": int(votes)}
    return {"has": False, "rank": np.inf, "p_rank": 0, "path": "", "votes": 0}


def _one(i: int) -> tuple[list, list]:
    """One panel molecule: its proposals in every world asked for, and what the lane reached with every choice of
    parents (the proposals are the first choice's)."""
    g = _G
    P, panel = g["P"], g["panel"]
    mol = panel.frame["mol"].iloc[i]
    j = g["at"][mol]
    z, e, q = g["pz"][j].astype(np.float32), g["pe"][j].astype(np.float32), float(g["qmass"][i])
    s = P.scores(z, e)
    if g.get("spec") is not None:
        s["spec"] = spec_scores(len(P), g["spec"].get(mol))
    kinds = P.kinds(q, g["ppm"])
    ok = kinds > 0
    hide = {"nothing": None,
            "answer": lambda idx: panel.hidden(i, "D", 2, P.fp[idx], key14=P.key14[idx], mol=P.mol[idx]),
            "relatives": lambda idx: panel.hidden(i, "E", 2, P.fp[idx], key14=P.key14[idx], mol=P.mol[idx])}
    w = P.window(q, g["ppm"])
    win = np.arange(w.start, w.stop)
    derived, fps_of, keys_of = {}, {}, {}
    rows, stats = [], []
    done: dict = {}
    for world in g["worlds"]:
        v = VARIANT[world]
        for c, choice in enumerate(g["choices"]):
            if (v, choice) not in done:
                parents, p_scores = parents_of(P, s, kinds, choice, g["share"], hide[v], g["order"])
                visible = win if hide[v] is None else win[~hide[v](win)]
                got = propose(P, z, e, q, parents, p_scores, derived, fps_of, keys_of, g["order"], g["top"], frozenset(P.key14[visible]), g["ppm"],
                              g["per_parent"])
                stat = {"n_can": int(ok.sum()), "n_parents": int(len(parents)), "n": int(got["n"]), "n_rows": len(got["rows"]["smiles"]),
                        "in_window": int(got["skipped"]), **_answer(got, panel, i)}
                stat["p_kind"] = int(kinds[parents[stat["p_rank"] - 1]]) if stat["has"] else 0
                done[(v, choice)] = (got["rows"], stat)
            r, stat = done[(v, choice)]
            if c == 0:
                rows.append({"mol": mol, "world": world, **r})
            stats.append({"mol": mol, "world": world, "choice": choice, **stat})
    if g["oracle"]:                                                    # the parents a perfect encoder would choose: the answer's nearest
        sim = P.tanimoto(panel.fp[i])
        parents = choose(P, sim, ok, g["oracle"], hide["answer"])
        got = gather(parents, derive_all(P, parents, q, derived, g["ppm"], g["per_parent"]))
        hit = None
        for smi, (p_rank, p, path, _) in got.items():
            fp = fps_of.get(smi)
            if fp is None:
                fp = fps_of[smi] = zfp.packed(smi)
            if fp is not None and (fp == panel.fp[i]).all() and (derive.key_of(smi) or smi) in panel.file_keys[i]:
                hit = (p_rank, path, float(sim[p]), int(kinds[p]))
                break
        stats.append({"mol": mol, "world": "D", "choice": "oracle", "n_can": int(ok.sum()), "n_parents": int(len(parents)), "n": len(got), "n_rows": 0,
                      "in_window": 0, "has": hit is not None, "rank": np.inf, "p_rank": hit[0] if hit else 0, "path": hit[1] if hit else "", "votes": 0,
                      "p_kind": hit[3] if hit else 0, "p_sim": hit[2] if hit else np.nan})
    return rows, stats


def _frame(parts: list) -> pd.DataFrame:
    n = np.array([len(r["smiles"]) for r in parts], np.int64)
    out = {k: np.repeat(np.array([r[k] for r in parts], dtype=object), n) for k in ("mol", "world")}
    out["lane"] = np.full(int(n.sum()), 4, np.int8)
    for k in ROW:
        flat = [x for r in parts for x in r[k]]
        if k in ("s_fp", "s_emb", "score", "p_score"):
            out[k] = np.array(flat, np.float32)
        elif k in ("steps", "votes", "p_rank"):
            out[k] = np.array(flat, np.int32)
        else:
            out[k] = np.array(flat, dtype=object)
    return pd.DataFrame(out)


def summary(reach: pd.DataFrame) -> dict:
    """{world: {choice of parents: what the lane reached}}."""
    out: dict = {}
    for (w, choice), r in reach.groupby(["world", "choice"], sort=False):
        has = r["has"].to_numpy(bool)
        rank = r["rank"].to_numpy(np.float64)
        steps = np.array([p.count(">") + 1 if isinstance(p, str) and p else 0 for p in r["path"]])
        p_rank = r["p_rank"].to_numpy()[has]
        d = {"n": int(len(r)), "has": float(has.mean()), "one_rule": float((has & (steps == 1)).mean()), "two_rules": float((has & (steps == 2)).mean()),
             "derivatives_median": float(np.median(r["n"])), "parents_median": float(np.median(r["n_parents"])),
             "can_be_parents_median": float(np.median(r["n_can"])),
             "parent_first": float((p_rank == 1).mean()) if has.any() else 0.0, "parent_first5": float((p_rank <= 5).mean()) if has.any() else 0.0,
             "parent_first10": float((p_rank <= 10).mean()) if has.any() else 0.0,
             "parent_kind": {name: float((r["p_kind"].to_numpy()[has] == kind).mean()) if has.any() else 0.0 for kind, name in KIND.items()}}
        if choice == "oracle":
            d["parent_similarity_median"] = float(np.nanmedian(r["p_sim"].to_numpy(np.float64)[has])) if has.any() and "p_sim" in r else float("nan")
        else:
            d.update({"top1": float((rank <= 1).mean()), "top5": float((rank <= 5).mean()), "top25": float((rank <= 25).mean()),
                      "top100": float((rank <= 100).mean()), "top300": float((rank <= 300).mean()),
                      "mrr25": float(np.where(rank <= bench.TOP, 1.0 / np.maximum(rank, 1.0), 0.0).mean()),
                      "in_window_median": float(np.median(r["in_window"]))})
        rules: dict = {}
        for p in r["path"].to_numpy(dtype=object)[has]:
            for name in p.split(">"):
                rules[name] = rules.get(name, 0) + 1
        d["rules"] = dict(sorted(rules.items(), key=lambda kv: (-kv[1], kv[0])))
        d["roles"] = {}
        if "role" in r:
            reciprocal = np.where(rank <= bench.TOP, 1.0 / np.maximum(rank, 1.0), 0.0)
            for role in ("gold", "silver", "bronze"):
                sel = (r["role"] == role).to_numpy()
                if sel.any():
                    d["roles"][role] = {"n": int(sel.sum()), "has": float(has[sel].mean()), "mrr25": float(reciprocal[sel].mean())}
        out.setdefault(w, {})[choice] = d
    return out


NAMES = {"mix": "the encoder's order and the Tanimoto to the predicted bits, in turn", "enc": "the encoder's order", "tani": "the Tanimoto to the predicted bits",
         "spec": "the similarity of their spectra to the query's, a group moved (the ones that have it only)",
         "mix3": "their spectra's similarity, the encoder's order and the Tanimoto to the predicted bits, in turn",
         "oracle": "the answer's own fingerprint (what these rules reach with a perfect choice of parents)"}


def report_lines(report: dict) -> list[str]:
    p = report["params"]
    share = ", ".join(f"{n} {KIND[int(kind)]}" for kind, n in p["share"].items())
    asked = int(report.get("asked", report["molecules"]))
    lines = [f"ZLANE4 panel: {report['molecules']:,} molecules"
             + (f" of the {asked:,} asked (the {p.get('minutes', 0):g} minutes given were over: the ones done are a random draw)"
                if asked > report["molecules"] else "")
             + f"; parents per molecule: {share}, among {report['known']:,} known structures "
             f"({report['rules']} rules, {report['changes']:,} changes in formula); a derivative is scored by the encoder's {report['order']}"]
    for w, by in report["worlds"].items():
        if VARIANT[w] == "nothing":                                   # the answer is a known structure here: the lane only adds rivals
            d = next(iter(by.values()))
            lines.append(f"ZLANE4 world {w}: the answer is among the known structures, the lane adds {d['derivatives_median']:,.0f} derivatives "
                         f"per molecule (median), {d['in_window_median']:,.0f} of them known structures of the window, left to lane 2")
            continue
        for choice, d in by.items():
            kinds = ", ".join(f"{name} {100 * v:.0f}%" for name, v in d["parent_kind"].items())
            head = f"ZLANE4 world {w}, parents by {NAMES[choice]}: the answer is among the derivatives for {100 * d['has']:.1f}% of {d['n']:,} (one rule " \
                   f"{100 * d['one_rule']:.1f}%, two {100 * d['two_rules']:.1f}%)"
            if choice == "oracle":
                lines.append(head + f"; its parent: {kinds}; Tanimoto to the answer, median {d['parent_similarity_median']:.2f}")
            else:
                lines.append(head + f" | where the encoder puts it: first {100 * d['top1']:.1f}%, in 5 {100 * d['top5']:.1f}%, in 25 {100 * d['top25']:.1f}%, "
                             f"in 100 {100 * d['top100']:.1f}%, in 300 {100 * d['top300']:.1f}%, "
                             f"MRR@25 {d['mrr25']:.4f} | derivatives per molecule: median {d['derivatives_median']:,.0f} | the parent of an answer "
                             f"found: {kinds}; the first of the parents for {100 * d['parent_first']:.0f}%, among the first 5 for "
                             f"{100 * d['parent_first5']:.0f}%, the first 10 for {100 * d['parent_first10']:.0f}%")
        first = next(iter(by.values()))
        if first["roles"]:
            lines.append(f"ZLANE4 world {w}, by role (the answer among the derivatives, MRR@25): "
                         + ", ".join(f"{role} {100 * v['has']:.1f}% {v['mrr25']:.4f} of {v['n']:,}" for role, v in first["roles"].items()))
        top = list(first["rules"].items())[:14]
        if top:
            lines.append(f"ZLANE4 world {w}, the rules that gave the answer: " + ", ".join(f"{k} {v}" for k, v in top))
    lines.append(f"ZLANE4 done in {report['seconds'] / 60:.1f} minutes ({report['seconds'] * p['procs'] / max(report['molecules'], 1):.1f} s of one "
                 f"core per molecule, {p['procs']} cores): {report['out']}")
    return lines


def run(folds, pred, out, coconut=None, ckpt=None, worlds=("D", "E"), share=None, top: int = TOP, order: str = "logit", ppm: float = PPM,
        procs: int = 1, oracle: int = 0, limit: int = 0, sealed: bool = False, per_parent: int = PER_PARENT, seed: int = 0,
        choices=CHOICES, only=None, minutes: float = 0.0, specnb=None) -> dict:
    """The lane on the panel (the module's text says what it writes). only: the panel molecules to run on, by name.
    minutes: the time the run may take; when it is over, the molecules done are written and reported and the others
    are left out. With it the molecules are taken in a random order, so that a run cut short is still a fair draw.
    specnb: the folder of casmi26.zero.specnb, for the choices spec and mix3."""
    start = time.time()
    unknown = [c for c in choices if c not in SOURCES]
    if unknown:
        raise ValueError(f"no such way of choosing the parents: {', '.join(unknown)} (there are {', '.join(SOURCES)})")
    if specnb is None and any("spec" in SOURCES[c] for c in choices):
        raise ValueError("the choices spec and mix3 read the query's neighbours by spectrum: give --specnb (cluster/zero_specnb.sh writes them)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = tuple(worlds)
    share = dict(share or SHARE)
    panel = bench.load_panel(folds, sealed=sealed)
    mols = panel.frame["mol"].to_numpy(dtype=object)
    p = np.load(pred, allow_pickle=False)
    at = {m: j for j, m in enumerate(p["mol"].astype(str))}
    qmass = np.array([float(p["mass"][at[m]]) if m in at else np.nan for m in mols])
    todo = np.flatnonzero(np.isfinite(qmass))
    if only is not None:
        todo = todo[np.isin(mols[todo], np.array(list(only), dtype=object))]
    if limit and limit < len(todo):
        todo = np.sort(np.random.default_rng(seed).choice(todo, limit, replace=False))
    tower = None
    if ckpt and Path(ckpt).exists():
        try:
            tower = lanes.Tower(ckpt, "cpu")
        except Exception as err:  # noqa: BLE001
            _log(f"the molecule tower of {ckpt} could not be loaded ({type(err).__name__}: {err}): the fingerprint score only", start)
    if tower is None:
        order = "fp"
    known = lanes.known_table(folds, coconut, None, ppm, procs)
    P = Parents(known, tower, draw=parent_forms(folds, known))
    c = derive.combos()
    spec = None
    if specnb is not None and any("spec" in SOURCES[c_] for c_ in choices):
        spec = read_specnb(specnb, P)
        have = [len(spec[m][0]) for m in mols[todo] if m in spec]
        _log(f"neighbours by spectrum ({specnb}): {len(have):,} of the {len(todo):,} molecules have some, "
             f"{float(np.median(have)) if have else 0:,.0f} known structures each (median)", start)
    _log(f"panel: {len(todo):,} molecules of {len(panel):,}; {len(P):,} known structures ({int(pd.notna(P.mol).sum()):,} of the training file, "
         f"{int((P.draw != P.smiles).sum()):,} of them derived from a parent that is not the structure as filed); "
         f"{len(derive.rules())} rules, {len(c['mass']):,} changes in formula; worlds {','.join(worlds)}, order {order}", start)
    _G.update(P=P, panel=panel, at=at, pz=p["z"], pe=p["e"], qmass=qmass, worlds=worlds, order=order, ppm=ppm, share=share, top=top, oracle=oracle,
              per_parent=per_parent, choices=tuple(choices), spec=spec)
    jobs = [int(i) for i in (np.random.default_rng(seed).permutation(todo) if minutes else todo)]
    got: dict = {}

    def over() -> bool:
        return bool(minutes) and len(got) < len(jobs) and time.time() - start > 60.0 * minutes

    if procs > 1 and len(jobs) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs, initializer=_start) as pool:
            for i, res in zip(jobs, pool.imap(_one, jobs, chunksize=1)):
                got[i] = res
                if len(got) % max(1, len(jobs) // 10) == 0:
                    _log(f"{len(got):,} of {len(jobs):,} molecules", start)
                if over():
                    break                                              # leaving the pool stops its workers
    else:
        _start()
        for i in jobs:
            got[i] = _one(i)
            if over():
                break
    if len(got) < len(jobs):
        _log(f"the {minutes:g} minutes given are over: {len(got):,} of {len(jobs):,} molecules are done, a random draw of them; "
             f"the others are left out", start)
    rows, stats = [], []
    for i in todo:                                                     # in the panel's order, whatever order they were done in
        if int(i) in got:
            rows += got[int(i)][0]
            stats += got[int(i)][1]
    frame = _frame(rows) if rows else pd.DataFrame()
    if len(frame):
        frame = frame.sort_values(["mol", "world", "score"], ascending=[True, True, False], kind="stable").reset_index(drop=True)
    frame.to_parquet(out / "lane4_rows.parquet", index=False)
    reach = pd.DataFrame(stats)
    info = panel.frame[["mol", "role", "fold", "mass"]]
    reach = reach.merge(info, on="mol", how="left")
    reach.to_csv(out / "lane4_reach.csv", index=False)
    report = {"worlds": summary(reach), "molecules": int(len(got)), "asked": int(len(todo)), "known": int(len(P)), "rules": len(derive.rules()),
              "changes": int(len(c["mass"])), "order": order, "out": str(out), "seconds": round(time.time() - start, 1),
              "params": {"share": {str(kind): int(n) for kind, n in share.items()}, "top": top, "ppm": ppm, "oracle": oracle, "limit": limit,
                         "per_parent": per_parent, "sealed": sealed, "choices": list(choices), "procs": procs, "worlds": list(worlds),
                         "minutes": minutes,
                         "pred": str(pred), "ckpt": str(ckpt) if ckpt else None, "coconut": str(coconut) if coconut else None,
                         "specnb": str(specnb) if specnb else None}}
    (out / "lane4.json").write_text(json.dumps(report, indent=1))
    for line in report_lines(report):
        print(line, flush=True)
    return report


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--coconut", default=None)
    ap.add_argument("--worlds", default="D,E")
    ap.add_argument("--parents", default=",".join(str(SHARE[k]) for k in (derive.ONE, derive.SAME, derive.TWO)),
                    help="parents per query: one rule away, isomers, two rules away")
    ap.add_argument("--top", type=int, default=TOP)
    ap.add_argument("--per-parent", type=int, default=PER_PARENT)
    ap.add_argument("--order", default="logit", choices=lanes.ORDERS)
    ap.add_argument("--ppm", type=float, default=PPM)
    ap.add_argument("--oracle", type=int, default=0, help="also count the answers reached from this many parents chosen by the true fingerprint")
    ap.add_argument("--choices", default=",".join(CHOICES), help="how the parents are chosen: the first gives the proposals, all are measured")
    ap.add_argument("--specnb", default=None, help="the folder of casmi26.zero.specnb: the choices spec and mix3 read it")
    ap.add_argument("--limit", type=int, default=0, help="only this many panel molecules, drawn at random")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="the time the run may take: when it is over, the molecules done (a random draw) are written and reported")
    a = ap.parse_args(argv)
    n = [int(x) for x in a.parents.split(",")]
    if len(n) != 3:
        ap.error("--parents takes three numbers: one rule away, isomers, two rules away")
    run(a.folds, a.pred, a.out, a.coconut, a.ckpt, tuple(w for w in a.worlds.split(",") if w), dict(zip((derive.ONE, derive.SAME, derive.TWO), n)),
        a.top, a.order, a.ppm, a.procs, a.oracle, a.limit, a.sealed, a.per_parent, choices=tuple(c for c in a.choices.split(",") if c),
        minutes=a.minutes, specnb=a.specnb)


if __name__ == "__main__":
    cli()
