"""The public column: what the spectra a public simulator predicts say of the known candidates, as evidence that
comes after the rankers. Optional from end to end: a bench or a pack without it gives the lists it gave.

Column   g, for a candidate of the set K whose structure is in the store of casmi26.zero.pub (the spectrum the public
         simulator predicts for it as [M+H]+, its energies as one peak list, as the test's spectra are filed): the mean,
         over the query's [M+H]+ spectra, of their entropy similarity (casmi26.spectra, 0.02 Da) to it. The query's
         spectra are held without the precursor's region (casmi26.zero.encdata), so the predicted one loses it too. A
         query without an [M+H]+ spectrum, a candidate without a predicted spectrum: no value, which is no evidence,
         not evidence against.
Use      not a column of the rankers. The simulator's weights are public and were trained on public spectra: of the
         panel, the gold and bronze molecules have public spectra it may have seen, so trees grown on the panel would
         trust it more than the test allows. Only silver (the molecules only Enveda measured) is to it what the test
         is. So the column enters after the K ranker, with three numbers fitted on silver's sets alone:
             score of a K candidate = a x the ranker's score + w x (g - the set's mean g) + w_z x (g's z in the set)
         (a candidate without a value: 0 for both terms), then the softmax inside the set and the same gate. a is the
         ranker's temperature fitted again, because with more evidence the same score has less to say; w, w_z >= 0. The
         loss is the rankers' own: the cross-entropy of the softmax over a set, on the sets that hold the answer.
Measure  out of fold: a panel molecule is listed with the three numbers of silver's sets of the other four folds.
         Lines (ZPUBCOL): the main list as Phase 1 wrote it; the same with a alone fitted on silver, so that what the
         column adds is not what a temperature adds; the list with the column; the column drawn again inside every set
         (the control: it has nothing to say and must change nothing); what the column changes by world, role by role.
         Silver's line is the one to read: gold's and bronze's flatter the simulator.
Fits     silver's sets are the easy ones (the K ranker has the answer first in nineteen of twenty), so numbers fitted
         there can only say that the column has little to add there. The same three numbers are therefore fitted on
         each other role too (FITS: gold, bronze, every role together), out of fold alike, and each fit is measured on
         every role: what the column gives where the ranker is weak and the simulator may remember, and what the
         same numbers cost on silver, where it remembers nothing. The bench cannot tell memory from skill on gold;
         a list sent to the board with gold's numbers can (--fit, when the column goes into a pack).

    python -m casmi26.zero.pubcol --rank RANK --cache CACHE --store STORE --folds SPLIT --lanes BENCH --out OUT [--procs 28]
RANK is the folder of casmi26.zero.rank (read, never written), CACHE the training spectra (casmi26.zero.encdata), STORE
the folder of casmi26.zero.pub. Writes OUT/pub_col.json (the three numbers for Kaggle, fitted on every fold; what was
measured) and OUT/pub_rows.parquet (mol, key, g: every pair asked).
    python -m casmi26.zero.pubcol --out OUT --pack PACK [--store STORE] [--fit silver|gold|bronze|every]
copies the column into a pack of cluster/zero_pack.sh (pub_col.json and, with --store, the store's files next to it:
a Kaggle dataset is one flat folder), when both are of the same Phase 1. --fit: the role whose numbers the pack takes
(silver's when left out).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.spectra import Spectra, _offsets, _ranges, clean, entropy_similarity
from casmi26.zero import gate, lanes, libev, rank, table
from casmi26.zero import pub as zpub
from casmi26.zero.encdata import ADDUCTS

SCHEMA = "zero-pubcol-1"
TOL = libev.TOL                 # Da, the matching tolerance of the similarity
ADDUCT = "[M+H]+"               # the adduct the store was predicted for, and the query spectra that are compared with it
MH = ADDUCTS.index(ADDUCT)
TERMS = ("a", "w", "w_z")
FIT_ROLE = "silver"             # the role the simulator has not seen: the numbers a pack takes unless told otherwise
FITS = ("silver", "gold", "bronze", "every")   # the roles the numbers are fitted on, each measured on every role
MIN_SETS = 30                   # with fewer sets of that role to fit on, every role is used (and the log says so)
BOUNDS = ((1e-3, 1e3), (0.0, 1e3), (0.0, 1e3))
ROLES = ("silver", "gold", "bronze", "every")
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the column -------------------------------------------------------------------------------------
def ready(raw: Spectra, precursor=None) -> Spectra:
    """Spectra as the similarity wants them (casmi26.zero.libev.Library.ready), without the precursor's region when
    the precursor is given."""
    return clean(raw, precursor, tol_da=TOL, noise=0.01, max_peaks=64, weighting=True, centroid="merge")


def query_of(source, rows) -> tuple[Spectra, float] | None:
    """The [M+H]+ spectra among the rows that play a query, ready for the similarity, and their precursor. source: the
    training spectra (casmi26.zero.encoder.Data) or a file of queries (casmi26.zero.infer.Store): both hold their
    spectra alike. None: the query has no such spectrum."""
    rows = np.asarray(rows, np.int64)
    rows = rows[source.row_adduct[rows] == MH] if len(rows) else rows
    if not len(rows):
        return None
    lens = source.off[rows + 1] - source.off[rows]
    gather = _ranges(source.off[rows], lens)
    q = ready(Spectra(_offsets(lens), np.asarray(source.mz[gather], np.float32), np.asarray(source.it[gather], np.float32)))
    if not (q.lengths() > 0).any():
        return None
    return q, float(np.median(source.row_prec[rows]))


def column(sim: zpub.Simulated, q: Spectra, precursor: float, keys) -> np.ndarray:
    """g of every key (NaN: no predicted spectrum, or none of its peaks lies under the precursor's region)."""
    keys = np.asarray(keys, dtype=object)
    out = np.full(len(keys), np.nan)
    places = sim.where(keys) if len(keys) else np.zeros(0, np.int64)
    have = np.flatnonzero(places >= 0)
    if not len(have):
        return out
    refs = ready(sim.merged(places[have]), np.full(len(have), precursor))
    filled = refs.lengths() > 0
    total, n = np.zeros(len(have)), 0
    for j in range(len(q)):
        mz, it = q.peaks(j)
        if len(mz):
            total += entropy_similarity(mz, it, refs, TOL)
            n += 1
    if n:
        out[have[filled]] = (total / n)[filled]
    return out


def terms(g: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(g against its set's mean, g's z in its set), 0 where a candidate has no value (the rows of a set contiguous)."""
    g = np.asarray(g, np.float64)
    if not len(g):
        return g, g
    has = np.isfinite(g)
    n = np.maximum(np.add.reduceat(has.astype(np.float64), starts), 1)
    mean = np.add.reduceat(np.where(has, g, 0.0), starts) / n
    return np.where(has, g - np.repeat(mean, sizes), 0.0), np.nan_to_num(table._spread(g, starts, sizes), nan=0.0)


def combine(theta, score, centred, z) -> np.ndarray:
    """The K candidates' score with the column: theta is (a, w, w_z), or one such line per candidate."""
    theta = np.asarray(theta, np.float64)
    return theta[..., 0] * np.asarray(score, np.float64) + theta[..., 1] * centred + theta[..., 2] * z


# ---- the three numbers --------------------------------------------------------------------------------
def fit(score, centred, z, y, starts, sizes, start=(1.0, 0.0, 0.0), free=(True, True, True)) -> tuple[np.ndarray, float]:
    """(a, w, w_z) that make the answer most likely in the sets given (all of them hold it), and the loss there. free:
    the numbers that may move (the others stay at `start`)."""
    from scipy.optimize import minimize

    x = np.column_stack([np.asarray(score, np.float64), centred, z])
    y = np.asarray(y, np.float64)
    owner = np.repeat(np.arange(len(starts)), sizes)
    n = max(len(starts), 1)

    def loss(theta):
        p = rank.softmax(x @ theta, starts, sizes)
        hit = np.maximum(np.add.reduceat(p * y, starts), 1e-300)
        right = p * y / hit[owner]                              # the answer's share among the right candidates of its set
        return float(-np.log(hit).sum() / n), ((p - right)[:, None] * x).sum(0) / n

    bounds = [b if f else (s, s) for b, f, s in zip(BOUNDS, free, start)]
    first = np.clip(np.asarray(start, np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
    if not len(starts):
        return first, float("nan")
    got = minimize(loss, first, jac=True, method="L-BFGS-B", bounds=bounds)
    return np.asarray(got.x, np.float64), float(got.fun)


class Column:
    """The K sets of Phase 1 with the column's two terms, and the fits on them."""

    def __init__(self, k: rank.Sets, score: np.ndarray, g: np.ndarray, temp: float):
        self.k, self.score, self.g, self.temp = k, np.asarray(score, np.float64), np.asarray(g, np.float64), float(temp)
        self.centred, self.z = terms(self.g, k.starts, k.sizes)
        mine = k.use & (k.role == FIT_ROLE)
        self.on = FIT_ROLE if int(mine.sum()) >= MIN_SETS else "every role"
        self.sets = mine if self.on == FIT_ROLE else k.use
        self.folds = sorted(set(k.fold[k.fold >= 0].tolist()))

    def fits(self) -> dict:
        """{name: the sets its numbers are fitted on}: the fit a pack takes by default first, then every other role of
        FITS that has sets enough."""
        out = {self.on: self.sets}
        for role in FITS:
            sets = self.k.use if role == "every" else self.k.use & (self.k.role == role)
            if role not in out and not (role == "every" and self.on != FIT_ROLE) and int(sets.sum()) >= MIN_SETS:
                out[role] = sets
        return out

    def fit(self, sets: np.ndarray, free=(True, True, True), g: tuple | None = None) -> tuple[np.ndarray, float]:
        centred, z = (self.centred, self.z) if g is None else g
        rows = self.k.rows(sets)
        y, starts, sizes, _ = self.k.targets(sets)
        return fit(self.score[rows], centred[rows], z[rows], y, starts, sizes, (1.0 / self.temp, 0.0, 0.0), free)

    def out_of_fold(self, free=(True, True, True), g: tuple | None = None, sets: np.ndarray | None = None) -> tuple[np.ndarray, dict, np.ndarray]:
        """(every K candidate's score from numbers fitted without its fold, the numbers by fold, the numbers on every
        fold: the ones for Kaggle, and for a molecule in no fold). sets: the sets to fit on (the default fit's)."""
        centred, z = (self.centred, self.z) if g is None else g
        sets = self.sets if sets is None else sets
        whole, _ = self.fit(sets, free, g)
        theta, by_fold = np.tile(whole, (len(self.k.starts), 1)), {}
        for f in self.folds:
            rest = sets & (self.k.fold != f)
            if rest.any():
                by_fold[f], _ = self.fit(rest, free, g)
                theta[self.k.fold == f] = by_fold[f]
        return combine(np.repeat(theta, self.k.sizes, axis=0), self.score, centred, z), by_fold, whole

    def shuffled(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """The column's terms with its values drawn again among the candidates of every set."""
        owner = np.repeat(np.arange(len(self.k.starts)), self.k.sizes)
        return terms(self.g[np.lexsort((rng.random(len(owner)), owner))], self.k.starts, self.k.sizes)

    def first(self, by: np.ndarray, world: str = "B") -> dict:
        """By role, how often the first candidate of a set of that world which holds the answer is the answer."""
        k = self.k
        if not len(k.starts):
            return {}
        by = np.where(np.isfinite(by), by, -np.inf)
        top = np.maximum.reduceat(by, k.starts)
        best = (by == np.repeat(top, k.sizes)) & np.isfinite(by)
        right = np.add.reduceat((best & (k.y > 0)).astype(np.float64), k.starts) / np.maximum(np.add.reduceat(best.astype(np.float64), k.starts), 1)
        out = {}
        for role in ROLES:
            sel = k.has & (k.world == world) & ((k.role == role) | (role == "every"))
            if sel.any():
                out[role] = {"sets": int(sel.sum()), "first": round(float(right[sel].mean()), 4)}
        return out


# ---- the panel's queries against the store ------------------------------------------------------------
def _one(task) -> tuple:
    mol, keys = task
    data, sim = _STATE["data"], _STATE["sim"]
    q = query_of(data, data.query_rows(mol, _STATE["max_spec"]))
    return (mol, None) if q is None else (mol, column(sim, q[0], q[1], keys))


def bench_values(data, sim: zpub.Simulated, k: rank.Sets, procs: int = 1, max_spec: int = libev.MAX_SPEC) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """(g of every row of the K sets, the pairs asked with their value, what was found)."""
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    key = lanes._keys(k.t["key14"].to_numpy(dtype=object), k.t["smiles"].to_numpy(dtype=object))
    pairs = pd.DataFrame({"mol": k.t["mol"].to_numpy(dtype=object), "key": key}).drop_duplicates(ignore_index=True)
    pairs = pairs[pairs["mol"].isin(index)].sort_values("mol", kind="stable").reset_index(drop=True)
    tasks = [(index[m], grp["key"].to_numpy(dtype=object)) for m, grp in pairs.groupby("mol", sort=False)]
    _STATE.update(data=data, sim=sim, max_spec=max_spec)
    sim.where(pairs["key"].to_numpy(dtype=object)[:1])          # the store's index is built once, before the workers are
    if procs > 1 and len(tasks) > 1:
        from multiprocessing import get_context

        with get_context("fork").Pool(procs) as pool:
            res = pool.map(_one, tasks, chunksize=max(1, len(tasks) // (procs * 8)))
    else:
        res = [_one(t) for t in tasks]
    no_query = sum(1 for _, v in res if v is None)
    pairs["g"] = np.concatenate([np.full(len(t[1]), np.nan) if v is None else v for t, (_, v) in zip(tasks, res)]) if tasks else np.zeros(0)
    value = dict(zip(zip(pairs["mol"], pairs["key"]), pairs["g"]))
    g = np.fromiter((value.get(mk, np.nan) for mk in zip(k.t["mol"].to_numpy(dtype=object), key)), np.float64, len(k.t))
    in_store = sim.where(pairs["key"].to_numpy(dtype=object)) >= 0 if len(pairs) else np.zeros(0, bool)
    found = {"molecules": len(tasks), "without_an_mh_spectrum": int(no_query), "pairs": int(len(pairs)),
             "in_the_store": round(float(in_store.mean()), 4) if len(pairs) else 0.0,
             "with_value": round(float(np.isfinite(pairs["g"]).mean()), 4) if len(pairs) else 0.0,
             "rows_with_value": round(float(np.isfinite(g).mean()), 4) if len(g) else 0.0}
    return g, pairs, found


# ---- the measure ----------------------------------------------------------------------------------------
def line(name: str, r: dict) -> str:
    return rank.line(name, r).replace(f"ZRANK {name:24}", f"ZPUBCOL {name:34}", 1)


def run(rank_dir, cache, store, folds, lanes_dir, out, procs: int = 1, seed: int = 0) -> dict:
    from casmi26.zero.encoder import Data

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    if "K" not in sets or kag["K"]["by"] != "ranker":
        raise SystemExit(f"ZPUBCOL FAILED: Phase 1 in {rank_dir} has no ranker of the set K: the column has no score to stand next to")
    sim = zpub.Simulated(store)
    if sim.info.get("adduct") != ADDUCT:
        raise SystemExit(f"ZPUBCOL FAILED: the store of {store} was predicted as {sim.info.get('adduct')}, the column compares {ADDUCT} spectra")
    k = sets["K"]
    kinds = [x for x in ("K", "P") if x in sets]
    parts = {x: (sets[x], scores[x][kag[x]["by"]], float(kag[x]["temperature"] or 1.0)) for x in kinds}
    priors = {x: float(kag["priors"].get(x, 0.0)) for x in kinds}
    judge = rank.Judge(folds, lanes_dir, t, procs)
    _log(f"table: {len(t):,} rows, {len(k.starts):,} sets K in the worlds {''.join(judge.worlds)}; store: {len(sim):,} structures as "
         f"{sim.info['adduct']} at {', '.join(f'{e:g}' for e in sim.energies)}", start)

    g, pairs, found = bench_values(Data(cache), sim, k, procs)
    pairs.to_parquet(out / "pub_rows.parquet", index=False)
    col = Column(k, parts["K"][1], g, parts["K"][2])
    _log(f"column: {found['with_value']:.1%} of {found['pairs']:,} candidates of {found['molecules']:,} molecules have a value "
         f"({found['in_the_store']:.1%} are in the store; {found['without_an_mh_spectrum']:,} molecules have no {ADDUCT} spectrum); "
         f"the numbers are fitted on {int(col.sets.sum()):,} sets of {col.on}", start)
    res = {"schema": SCHEMA, "variants": {}, "found": found, "fitted_on": col.on, "sets": int(col.sets.sum()), "store": dict(sim.info),
           "rank": str(rank_dir), "phase1": gate.mark(report), "tol": TOL, "adduct": ADDUCT, "max_spec": libev.MAX_SPEC,
           "temperature_phase1": col.temp, "priors": priors}

    def measure(name: str, score, temp: float) -> dict:
        rows = rank.gated([(k, score, temp), *(parts[x] for x in kinds if x != "K")], priors)
        r = judge(rows, name)
        res["variants"][name] = r
        print(line(name, r), flush=True)
        return r

    print("ZPUBCOL MRR@25 out of fold by role and world, then what the list would score on the board if the worlds' shares are right",
          flush=True)
    main = measure("main (phase 1)", col.score, col.temp)
    rng = np.random.default_rng(seed)
    fits = {}
    for on, sets in col.fits().items():                        # the default fit first, then the other roles' numbers
        s_a, _, a_all = col.out_of_fold(free=(True, False, False), sets=sets)
        alone = measure(f"main, a fitted on {on}", s_a, 1.0)
        s_c, c_fold, c_all = col.out_of_fold(sets=sets)
        with_c = measure("with the public column" if on == col.on else f"with the column, fitted on {on}", s_c, 1.0)
        held = col.fit(sets, (True, False, False))[1], col.fit(sets)[1]
        fits[on] = {"sets": int(sets.sum()), "theta": dict(zip(TERMS, (round(float(v), 6) for v in c_all))),
                    "theta_by_fold": {str(f): [round(float(v), 6) for v in th] for f, th in c_fold.items()},
                    "theta_without": dict(zip(TERMS, (round(float(v), 6) for v in a_all))),
                    "loss": {"without": round(held[0], 4), "with": round(held[1], 4)}, "first": col.first(s_c),
                    "changes": {"column": {role: rank.change(with_c, alone, role) for role in ROLES if role in with_c["board"]},
                                "against phase 1": {role: rank.change(with_c, main, role) for role in ROLES if role in with_c["board"]}}}
        if on == col.on:                                       # the control: the default fit's column drawn again
            s_x, _, x_all = col.out_of_fold(g=col.shuffled(rng), sets=sets)
            control = measure("control (the column redrawn)", s_x, 1.0)
            res["theta_control"] = dict(zip(TERMS, (round(float(v), 6) for v in x_all)))
            fits[on]["changes"]["control"] = {role: rank.change(control, alone, role) for role in ROLES if role in control["board"]}
    judge.cache.save()

    mine = fits[col.on]                                        # the default fit, where a reader of the first version looks for it
    res.update({name: mine[name] for name in ("theta", "theta_by_fold", "theta_without", "loss", "changes")})
    res["first"] = {"ranker": col.first(col.score), "column alone": col.first(col.g), "with the column": mine["first"]}
    res["fits"] = fits
    res.update(leaks=judge.leaks, worlds=list(judge.worlds), seconds=round(time.time() - start, 1), made=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "pub_col.json").write_text(json.dumps(res, indent=1) + "\n")
    for text in lines(res):
        print(text, flush=True)
    return res


def lines(res: dict) -> list[str]:
    f, th, on = res["found"], res["theta"], res["fitted_on"]
    out = [f"ZPUBCOL column: {f['with_value']:.1%} of the {f['pairs']:,} known candidates of {f['molecules']:,} panel molecules have a value "
           f"({f['in_the_store']:.1%} have a predicted spectrum; {f['without_an_mh_spectrum']:,} molecules have no {res['adduct']} spectrum "
           "and keep the main list)",
           f"ZPUBCOL numbers, fitted on {res['sets']:,} sets of {on}: a {th['a']:.3f} (Phase 1's temperature gives {1 / res['temperature_phase1']:.3f}; "
           f"alone on {on} {res['theta_without']['a']:.3f}), w {th['w']:.2f}, w_z {th['w_z']:.3f}; loss there {res['loss']['without']} without the "
           f"column, {res['loss']['with']} with it; by fold: "
           + " | ".join("a {:.3f} w {:.2f} w_z {:.3f}".format(*v) for v in res["theta_by_fold"].values())]
    if res["store"].get("finished") is False:
        out.append(f"ZPUBCOL WARNING: the store was not finished ({res['store'].get('share', 0):.1%} of the structures have their spectra): the "
                   "candidates without one have no value, and the column is worth less than it will be (cluster/zero_pub.sh again, then this job)")
    if on != FIT_ROLE:
        out.append(f"ZPUBCOL WARNING: fewer than {MIN_SETS} sets of {FIT_ROLE} hold their answer: the numbers are fitted on every role, and the "
                   "simulator may have seen the public spectra of gold and bronze: they say more than the test will")
    cells = []
    for role in ROLES:
        got = [(name, d[role]) for name, d in res["first"].items() if role in d]
        if got:
            cells.append(f"{role} ({got[0][1]['sets']:,} sets): " + ", ".join(f"{name} {v['first']:.3f}" for name, v in got))
    out.append("ZPUBCOL the answer is first in its K set, world B, out of fold: " + " | ".join(cells))
    said = {"column": "what the column changes (against the list with a alone)", "against phase 1": "the list with the column against Phase 1's",
            "control": "the control (must be about 0)"}
    for name, text in said.items():
        for role, c in res["changes"][name].items():
            if name != "column" and role not in (FIT_ROLE, "every"):
                continue
            note = "" if name != "column" else {"silver": " <- the line to read", "every": ""}.get(role, " (the simulator may have seen these molecules)")
            out.append(f"ZPUBCOL {text}, {role}: " + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items())
                       + f" > on the board {c['board']:+.4f} as the bench measures it, {c['board_calibrated']:+.4f} as September paid it{note}")
    others = {name: fit_ for name, fit_ in (res.get("fits") or {}).items() if name != on}
    for name, fit_ in others.items():                          # the same three numbers fitted on another role's sets
        t2 = fit_["theta"]
        out.append(f"ZPUBCOL fitted on {fit_['sets']:,} sets of {name}: a {t2['a']:.3f} (alone {fit_['theta_without']['a']:.3f}), w {t2['w']:.2f}, "
                   f"w_z {t2['w_z']:.3f}; loss there {fit_['loss']['without']} without the column, {fit_['loss']['with']} with it; by fold: "
                   + " | ".join("a {:.3f} w {:.2f} w_z {:.3f}".format(*v) for v in fit_["theta_by_fold"].values()))
        out.append(f"ZPUBCOL fitted on {name}, the answer is first in its K set, world B, out of fold: "
                   + " | ".join(f"{role} {v['first']:.3f}" for role, v in fit_["first"].items()))
        for role, c in fit_["changes"]["column"].items():
            note = {FIT_ROLE: " <- what these numbers cost where the simulator has seen nothing", name: " (out of fold; the simulator may "
                    "have seen these molecules)" if name != "every" else ""}.get(role, "")
            out.append(f"ZPUBCOL fitted on {name}, what the column changes, {role}: " + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items())
                       + f" > on the board {c['board']:+.4f} as the bench measures it, {c['board_calibrated']:+.4f} as September paid it{note}")
    worst = max((n for v in res["leaks"].values() for n in v.values()), default=0)
    out.append(f"ZPUBCOL leaks (must be 0): {worst} | store made by: {res['store'].get('tag')} | {res['seconds']:.0f} s")
    out.append("ZPUBCOL json " + json.dumps({"theta": th, "fitted_on": on, "sets": res["sets"],
                                             "silver": (res["changes"]["column"].get(FIT_ROLE) or {}).get("board"),
                                             "every": (res["changes"]["column"].get("every") or {}).get("board"),
                                             "control": (res["changes"]["control"].get("every") or {}).get("board"), "leaks": worst,
                                             "fits": {name: {"theta": fit_["theta"], **{role: c["board"] for role, c in fit_["changes"]["column"].items()}}
                                                      for name, fit_ in others.items()}}))
    if others:
        out.append("ZPUBCOL next: a pack takes silver's numbers; ZPUBCOL_FIT=" + "|".join(others) + " in front of cluster/zero_pack.sh (with "
                   "ZPACK_PUB=1) takes that role's, for a list the board is asked about")
    return out


# ---- into a pack, and out of one ------------------------------------------------------------------------
def pack(lab, to, store=None, fit: str | None = None) -> dict:
    """The column into a pack (cluster/zero_pack.sh, which has put Phase 1's files there): pub_col.json with the three
    numbers and what the bench said of them; with `store`, the store's files next to it. fit: the role whose numbers
    the pack takes (None: the default fit's, silver's)."""
    lab, to = Path(lab), Path(to)
    for folder, name, then in ((lab, "pub_col.json", "the column was not measured there (bash cluster/zero_pubcol.sh --submit)"),
                               (to, "rank.json", "it is no pack")):
        if not (folder / name).exists():
            raise SystemExit(f"ZPACK FAILED: no {name} in {folder}: {then}")
    res, report = json.loads((lab / "pub_col.json").read_text()), json.loads((to / "rank.json").read_text())
    if res.get("phase1") != gate.mark(report):
        raise SystemExit(f"ZPACK FAILED: the column of {lab} is not of the Phase 1 this pack holds (Phase 1 ran again after it): "
                         "bash cluster/zero_pubcol.sh --submit, then the pack again")
    if fit and fit != res["fitted_on"]:                        # another role's numbers, with what the bench said of them
        has = res.get("fits") or {}
        if fit not in has:
            raise SystemExit(f"ZPACK FAILED: the column of {lab} has no numbers fitted on {fit} (it has: {', '.join(has) or res['fitted_on']}): "
                             "bash cluster/zero_pubcol.sh --submit measures every role's (a measure made before 29 November has silver's alone)")
        res = {**res, "theta": has[fit]["theta"], "fitted_on": fit, "sets": has[fit]["sets"], "changes": {**res["changes"], **has[fit]["changes"]}}
    use = {name: res[name] for name in ("schema", "theta", "fitted_on", "sets", "phase1", "tol", "adduct", "max_spec", "store")}
    use.update(lab=str(lab), made=time.strftime("%Y-%m-%d %H:%M:%S"),
               bench={name: {role: {x: c[x] for x in ("board", "board_calibrated")} for role, c in by_role.items()}
                      for name, by_role in res["changes"].items()})
    if store:
        store = Path(store)
        tag = json.loads((store / "pub.json").read_text()).get("tag")
        if tag != res["store"].get("tag"):
            raise SystemExit(f"ZPACK FAILED: the store of {store} ({tag}) is not the one the column was measured with ({res['store'].get('tag')})")
        for name in zpub.FILES:
            shutil.copyfile(store / name, to / f"{name}.tmp")
            (to / f"{name}.tmp").replace(to / name)
    (to / "pub_col.json").write_text(json.dumps(use, indent=1) + "\n")
    th = use["theta"]
    print(f"ZPACK public column: a {th['a']:.3f}, w {th['w']:.2f}, w_z {th['w_z']:.3f} (fitted on {use['sets']:,} sets of {use['fitted_on']}); "
          "the lists that follow it: on the bench, against the list without it, "
          + ", ".join(f"{c['board']:+.4f} for {role}" for role, c in use["bench"].get("column", {}).items()) + "; "
          + (f"the store is in the pack ({res['store'].get('megabytes')} MB)" if store else "the store's files are not copied (--store)"),
          flush=True)
    return use


def file_values(sim: zpub.Simulated, store, queries: list, t: pd.DataFrame, failed: list | None = None) -> tuple[np.ndarray, dict]:
    """On a file of queries (casmi26.zero.infer): g of every row of t (NaN outside the set K), and what was found.
    store: the file's spectra (casmi26.zero.infer.Store); queries: per molecule, the rows that play its query."""
    g = np.full(len(t), np.nan)
    is_k = (t["set"] == "K").to_numpy()
    key = lanes._keys(t["key14"].to_numpy(dtype=object), t["smiles"].to_numpy(dtype=object))
    mol = t["mol"].to_numpy()
    asked = no_query = 0
    for i, pos in pd.Series(np.flatnonzero(is_k)).groupby(mol[is_k]):
        pos = pos.to_numpy()
        asked += 1
        try:
            q = query_of(store, queries[int(i)])
            if q is None:
                no_query += 1
                continue
            g[pos] = column(sim, q[0], q[1], key[pos])
        except Exception as err:  # noqa: BLE001
            if failed is None:
                raise
            failed.append((int(i), "public column", f"{type(err).__name__}: {err}"))
    return g, {"molecules": int(asked), "without_an_mh_spectrum": int(no_query),
               "with_value": round(float(np.isfinite(g[is_k]).mean()), 4) if is_k.any() else 0.0}


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", help="the folder of casmi26.zero.rank"); ap.add_argument("--cache"); ap.add_argument("--store")
    ap.add_argument("--folds"); ap.add_argument("--lanes"); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--pack", help="copy the column of OUT into this pack, for the kernel (nothing is measured)")
    ap.add_argument("--fit", default=None, help=f"with --pack: the role whose numbers the pack takes ({', '.join(FITS)}; {FIT_ROLE}'s when left out)")
    a = ap.parse_args(argv)
    if a.fit and not a.pack:
        ap.error("--fit chooses the numbers a pack takes (--pack): the measure fits every role's")
    if a.pack:
        pack(a.out, a.pack, a.store, a.fit)
        return
    if not (a.rank and a.cache and a.store and a.folds and a.lanes):
        ap.error("--rank, --cache, --store, --folds and --lanes say what to measure (or --pack PACK, to copy the column of --out into a pack)")
    run(a.rank, a.cache, a.store, a.folds, a.lanes, a.out, a.procs)


if __name__ == "__main__":
    cli()
