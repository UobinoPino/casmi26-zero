"""The evidence table: one row per candidate of a query, with the columns a ranker may read.

The candidates of a query stand in sets, each ranked on its own (casmi26.zero.rank), because where a candidate
comes from is a prior and not evidence:
  K  the known structures of the mass window (lane 2: training file and COCONUT)
  P  the first structures of the PubChem window by the encoder (lane 3), the known ones left out
  D  with --lane4: the derivatives of the known structures nearest to the query (lane 4, casmi26.zero.lane4), what K
     and P hold left out; with --lane5 as well, the structures the generator wrote for the query (lane 5,
     casmi26.zero.lane5 rows), what K and P hold left out: both are structures no database gave, and one ranker
     reads them together. A candidate of P the generator wrote too takes its columns (GEN); one of K does not: the
     generator learned the known structures, so on Kaggle it writes a known answer as readily as its neighbours,
     while on the bench the answer alone was hidden from it
No column says how well known a candidate is: no source, no count of sources or spectra, no flag for the lane. The
columns are what the spectra say about the candidate (the encoder's two scores; for a candidate the training file
measured, the similarity of its reference spectra, casmi26.zero.libev; where the bench ran casmi26.zero.frag, how much
of the spectra the candidate's own pieces explain, with a judge, casmi26.zero.judge, what it makes of that, and with a
simulator, casmi26.zero.sim, how well the spectrum it predicts for the candidate fits the measured ones), how it
stands among the others of its set (spread, gap to the best, rank), and what the query looks like (the same for every
candidate of the set). A derivative also has how it was made (DER): the rules between it and its parent, how many
parents give it, where the encoder puts its parent. A writing has what the generator says of it (GEN): the
log-probability it gave the writing and the log of its place among the query's writings; a derivative the generator
wrote too has both.
With --specnb (the folder of casmi26.zero.specnb: the molecules of the training file whose spectra look like the query's
when a group may have changed) a candidate also has how alike it is to those neighbours (ANA): a_best, the best of
similarity x Tanimoto over the query's first NB_TOP neighbours, a_mean, the mean Tanimoto weighted by the similarity
squared, a_z, a_best against the others of the set. A neighbour says nothing of itself as a candidate: that is the
library's evidence. And a derivative has d_pspec (PSPEC), the similarity of its parent's spectra to the query's: of the
parents the encoder chose, the one whose spectrum shares the query's fragments, moved by a group, is the likelier one.
In world A the molecule's own spectra are a neighbour too, as they will be on the test; in the others they are not.

Offline the table is built per world (casmi26.zero.bench): B, C and D as the lanes hid them, and A, which is B with
the library evidence of the molecule's own spectra, for the molecules that live in it. A candidate is the answer when
its InChIKey first block is one of the answer's in the training file, or its metric key (where a run already computed
it) is the answer's; an answer that a set may not hold in its world is dropped and counted.

    python -m casmi26.zero.table --folds SPLIT --lanes BENCH --lib LIB --cache CACHE --out OUT [--frag FRAG] [--lane4 LANE4]
        [--lane5 LANE5] [--specnb SPECNB]
    python -m casmi26.zero.table --from RANK --specnb SPECNB --folds SPLIT --out OUT [--lane4 LANE4] [--procs 28]
The second form adds the columns of --specnb to the table a run already has (RANK/table.parquet) and writes it to OUT:
nothing else of the table is made again, so the rankers of OUT against the ones of RANK say what the columns are worth.
--lane4 (the folder the table's set D came from) says which parent a derivative has: without it, no d_pspec.
Writes OUT/table.parquet (mol, world, set, lane, key14, smiles, y, role, fold, gid and the columns) and OUT/table.json.
With --frag (the folder of casmi26.zero.frag) the table also holds mass_ppm, the structure's mass against the query's:
it is not a ranker's column, because a library that files the computed precursor instead of the measured one makes it
say more than it will on the test (the ZTABLE lines tell which libraries do). It also holds the group `feas`, what the
pieces say read against the query's other candidates (FEAS): the ranker measures it as any other group, so the line
`ranker without feas` says what it is worth.
The log ends with the lines to read (ZTABLE).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench

SETS = {"K": "the known structures", "P": "PubChem, the known structures left out",
        "D": "the derivatives of the known structures, what K and P hold left out"}
ENC = ["fp", "emb", "logit", "fp_z", "emb_z", "fp_gap", "emb_gap", "logit_gap", "fp_lr", "emb_lr", "logit_lr"]
LIB = ["lib_best", "lib_mean", "lib_same", "lib_top", "lib_gap", "lib_lr"]
ABOUT = ["g_n", "n_known", "n_pub", "q_nspec", "q_peaks", "q_mass", "q_tims"]
# how a derivative was made (casmi26.zero.lane4): rules from its parent, log of the parents that give it, log of the rank
# of its first parent among the query's, that parent's score as a candidate, the derivative's score minus it, and where
# its rules stand among the usual ones (casmi26.zero.derive.LIKELY)
DER = ["d_steps", "d_votes", "d_prank", "d_pscore", "d_gain", "d_like"]
FEATURES = {"K": ENC + LIB + ABOUT, "P": ENC + ABOUT, "D": ENC + DER + ABOUT}
# what the generator says of a structure it wrote (casmi26.zero.lane5): the log-probability of the writing, and the log of
# its place among the query's writings by it; NaN for a derivative the generator did not write
GEN = ["g_score", "g_lr"]
FRAG = ["frag_pars", "frag_one", "frag_cut", "frag_z"]    # casmi26.zero.frag; frag_z: frag_pars against the others of the set
# The same evidence read against the query's other candidates, which is the form that pays (the audit of two-stage
# retrieval on MassSpecGym measures the gain in the candidate-relative features, not the absolute ones): frag_top, the
# share of the five strongest peaks explained, which casmi26.zero.frag computes and no ranker read; the explained
# share's distance from the best of the set and the log of its place in it; and the spread of the other three
# measurements over the set, as frag_z is the spread of frag_pars.
FEAS = ["frag_top", "frag_one_z", "frag_top_z", "frag_cut_z", "frag_gap", "frag_lr"]
JUDGE = ["x", "x_z"]                                      # casmi26.zero.judge's score; x_z: against the others of the set
SIM = ["s", "s_z"]                                        # casmi26.zero.sim's cosine; s_z: against the others of the set
# what the simulator says beyond its mean, in a table built with --sims: the best and the worst of the query's spectra,
# the mean weighted by their peaks, the distance from the best of the set and the log of the place in it
SIM2 = ["s_max", "s_min", "s_w", "s_gap", "s_lr"]
SDIS = ["s_dis"]                                          # with two simulators or more: how far apart their cosines are
ANA = ["a_best", "a_mean", "a_z"]                         # casmi26.zero.specnb: the candidate against the query's neighbours by spectrum
PSPEC = ["d_pspec"]                                       # ... and the spectra of a derivative's parent against the query's
# the public fingerprint model trained on split Z (casmi26.zero.fpn): its score f . z, its spread over the set, its distance
# from the best of the set, the log of its place; and the public second engine's trees on its 31 columns, refit on the
# panel's folds (casmi26.zero.engine2): the log-odds they give a known structure, read by the ranker of K alone
FPN = ["fpn", "fpn_z", "fpn_gap", "fpn_lr"]
E2 = ["e2"]
NB_TOP = 20                                               # the neighbours a candidate is compared with
# columns a table has only when the bench ran their job
OPTIONAL = {"frag": FRAG, "feas": FEAS, "judge": JUDGE, "sim": SIM, "sim2": SIM2, "sdis": SDIS, "gen": GEN, "ana": ANA, "pspec": PSPEC,
            "fpn": FPN, "e2": E2}
ONLY = {"gen": ("P", "D"), "pspec": ("D",), "e2": ("K",)}               # an optional group that only some sets have: the others' rankers do not read it
UP = {"fp", "emb", "logit", "fp_z", "emb_z", "fp_gap", "emb_gap", "logit_gap", "lib_best", "lib_mean", "lib_same", "lib_gap",
      "frag_pars", "frag_one", "frag_z", "x", "x_z", "s", "s_z", "d_votes", "s_max", "s_min", "s_w", "s_gap", "g_score",
      "a_best", "a_mean", "a_z", "d_pspec", "frag_top", "frag_one_z", "frag_top_z", "frag_gap", "fpn", "fpn_z", "fpn_gap", "e2"}
# log of the rank, cleavages a peak needs, rules from the parent, rank of the parent, place among the writings: the lower, the better
DOWN = {"fp_lr", "emb_lr", "logit_lr", "lib_lr", "frag_cut", "d_steps", "d_prank", "s_lr", "g_lr", "frag_cut_z", "frag_lr", "fpn_lr"}
LANE_OF = {"K": 2, "P": 3, "D": 4}
LANE4 = ["steps", "votes", "p_rank", "p_score", "score", "path"]   # what casmi26.zero.lane4 says of a derivative
LANE5 = ["g_score", "g_place"]                                     # what casmi26.zero.lane5 says of a writing


def features(kind: str, have, without=()) -> list[str]:
    """The columns the ranker of set `kind` reads in a table that has the columns `have`: the base ones and every
    optional group the table holds whole (without: groups to leave out by name)."""
    have = set(have)
    return FEATURES[kind] + [c for name, group in OPTIONAL.items()
                             if name not in without and kind in ONLY.get(name, (kind,)) and all(x in have for x in group) for c in group]


def monotone(features) -> list[int]:
    """+1 where more can only speak for the candidate, -1 where it can only speak against, 0 elsewhere."""
    return [1 if f in UP else -1 if f in DOWN else 0 for f in features]


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- columns that compare a candidate with the others of its set -----------------------------------
def groups(gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first row, size) of every set; the rows of a set must be contiguous."""
    gid = np.asarray(gid)
    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]]) if len(gid) else np.zeros(0, np.int64)
    return starts, np.diff(np.r_[starts, len(gid)])


def _spread(x, starts, sizes) -> np.ndarray:
    """(x - the set's mean) / the set's standard deviation, over the candidates that have a value."""
    has = np.isfinite(x)
    n = np.maximum(np.add.reduceat(has.astype(np.float64), starts), 1)
    mean = np.add.reduceat(np.where(has, x, 0.0), starts) / n
    dev = np.where(has, x - np.repeat(mean, sizes), 0.0)
    std = np.sqrt(np.add.reduceat(dev * dev, starts) / n)
    return np.where(has, dev / np.repeat(np.maximum(std, 1e-6), sizes), np.nan)


def _order(x, gid, starts, sizes):
    """(rank in the set, 1 = the highest; the best of the others) for every row; NaN where x has no value."""
    order = np.lexsort((-x, gid))                                       # a missing value goes last in its set
    rank = np.empty(len(x))
    rank[order] = np.arange(len(x)) - np.repeat(starts, sizes) + 1
    first = x[order[starts]]
    second = np.where(sizes > 1, x[order[np.minimum(starts + 1, len(x) - 1)]], np.nan)
    leads = np.zeros(len(x), bool)
    leads[order[starts]] = True
    other = np.where(leads, np.repeat(second, sizes), np.repeat(first, sizes))
    has = np.isfinite(x)
    return np.where(has, rank, np.nan), np.where(has, other, np.nan), np.repeat(first, sizes)


def relative(gid: np.ndarray, s_fp, s_emb, scales: dict | None, lib: dict | None = None) -> dict:
    """The encoder's and the library's columns of every row, from the raw scores of the candidates of each set (the
    rows of a set contiguous). scales: the encoder's learnt scales {"fp", "emb"}; lib: lib_best, lib_mean, lib_same."""
    starts, sizes = groups(gid)
    fp, emb = np.asarray(s_fp, np.float64), np.asarray(s_emb, np.float64)
    scales = scales or {"fp": 1.0, "emb": 1.0}
    out = {"fp": fp, "emb": emb, "logit": scales["fp"] * fp + scales["emb"] * emb}
    if not len(fp):
        return {k: np.zeros(0, np.float32) for k in [*ENC, "g_n", *(LIB if lib is not None else [])]}
    for name in ("fp", "emb", "logit"):
        rank, other, first = _order(out[name], gid, starts, sizes)
        out[f"{name}_gap"] = out[name] - first
        out[f"{name}_lr"] = np.log(rank)
    out["fp_z"], out["emb_z"] = _spread(fp, starts, sizes), _spread(emb, starts, sizes)
    out["g_n"] = np.repeat(np.log(sizes.astype(np.float64)), sizes)
    if lib is not None:
        best = np.asarray(lib["lib_best"], np.float64)
        rank, other, first = _order(best, gid, starts, sizes)
        out.update(lib_best=best, lib_mean=np.asarray(lib["lib_mean"], np.float64), lib_same=np.asarray(lib["lib_same"], np.float64),
                   lib_top=first, lib_gap=best - np.nan_to_num(other, nan=0.0), lib_lr=np.log(rank))
    return {k: v.astype(np.float32) for k, v in out.items()}


def fragment_columns(gid: np.ndarray, frag_pars, cand_mass, q_mass, frag_one=None, frag_top=None, frag_cut=None) -> dict:
    """frag_z, the explained share against the others of the set (the rows of a set contiguous), and mass_ppm, the
    structure's mass minus the query's in parts per million. Given the other three measurements of casmi26.zero.frag,
    the group FEAS as well: each of them read against the query's other candidates."""
    starts, sizes = groups(gid)
    pars = np.asarray(frag_pars, np.float64)
    ppm = (np.asarray(cand_mass, np.float64) / np.asarray(q_mass, np.float64) - 1.0) * 1e6
    out = {"frag_z": _spread(pars, starts, sizes) if len(pars) else pars, "mass_ppm": ppm}
    if frag_one is not None and frag_top is not None and frag_cut is not None:
        one, top, cut = (np.asarray(v, np.float64) for v in (frag_one, frag_top, frag_cut))
        if len(pars):
            rank, _, first = _order(pars, gid, starts, sizes)
            out["frag_gap"] = pars - first                        # 0 for the candidate that explains the most
            out["frag_lr"] = np.log(rank)
            out["frag_one_z"] = _spread(one, starts, sizes)
            out["frag_top_z"] = _spread(top, starts, sizes)
            out["frag_cut_z"] = _spread(cut, starts, sizes)
        else:
            out.update({name: pars for name in ("frag_gap", "frag_lr", "frag_one_z", "frag_top_z", "frag_cut_z")})
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def judge_columns(gid: np.ndarray, x) -> dict:
    """x_z, the judge's score against the others of the set (the rows of a set contiguous)."""
    starts, sizes = groups(gid)
    x = np.asarray(x, np.float64)
    return {"x_z": (_spread(x, starts, sizes) if len(x) else x).astype(np.float32)}


def sim_columns(gid: np.ndarray, s) -> dict:
    """s_z, the simulator's cosine against the others of the set (the rows of a set contiguous)."""
    starts, sizes = groups(gid)
    s = np.asarray(s, np.float64)
    return {"s_z": (_spread(s, starts, sizes) if len(s) else s).astype(np.float32)}


SIM_JOIN = (("", "s"), ("_max", "s_max"), ("_min", "s_min"), ("_w", "s_w"))   # casmi26.zero.sim.STATS, and the column each gives


def sim_join(by_stat: dict) -> dict:
    """What several simulators say of the same candidates, as one: {stat of casmi26.zero.sim.STATS: one array per
    simulator} gives s, s_max, s_min, s_w, the mean over the simulators, and with two or more s_dis, the standard
    deviation of their cosines. The bench (sim_made) and a query file (casmi26.zero.infer) both make them here."""
    out = {}
    for stat, name in SIM_JOIN:
        out[name] = np.stack([np.asarray(v, np.float64) for v in by_stat[stat]]).mean(0).astype(np.float32)
    if len(by_stat[""]) > 1:
        out["s_dis"] = np.stack([np.asarray(v, np.float64) for v in by_stat[""]]).std(0).astype(np.float32)
    return out


def sim_made(fr: pd.DataFrame, sims) -> pd.DataFrame:
    """The simulator's columns of the pieces' rows, from the simulators named (the columns sim_NAME... of
    casmi26.zero.frag --sims): s, s_max, s_min, s_w the mean over the simulators, and with two or more s_dis, the
    standard deviation of their cosines."""
    sims = list(sims)
    missing = [n for n in sims if f"sim_{n}" not in fr.columns]
    if missing or not sims:
        have = sorted(c[4:] for c in fr.columns if c.startswith("sim_") and not c.endswith(("_max", "_min", "_w")))
        raise ValueError(f"the pieces' rows have no simulator {', '.join(missing) or '(none asked)'}: they have {', '.join(have) or 'none'}")
    out = sim_join({stat: [fr[f"sim_{n}{stat}"].to_numpy(np.float64) for n in sims] for stat, _ in SIM_JOIN})
    return fr[[c for c in fr.columns if not c.startswith("sim_") and c != "s"]].assign(**out)


def sim_more(gid: np.ndarray, s) -> dict:
    """s_gap, the cosine minus the best of the set, and s_lr, the log of the place in the set (the rows of a set
    contiguous); NaN where the candidate has no value."""
    starts, sizes = groups(gid)
    s = np.asarray(s, np.float64)
    if not len(s):
        return {"s_gap": s.astype(np.float32), "s_lr": s.astype(np.float32)}
    rank, _, first = _order(s, gid, starts, sizes)                         # as the encoder's columns are made (relative)
    return {"s_gap": (s - first).astype(np.float32), "s_lr": np.log(rank).astype(np.float32)}


def analog_columns(fps: np.ndarray, nb_fps: np.ndarray, nb_sim, same=None) -> dict:
    """a_best and a_mean of candidates (packed fingerprints [n, bytes]) against a query's neighbours by spectrum (their
    packed fingerprints [m, bytes] and similarities [m]). same [n, m]: True where the neighbour is the candidate
    itself, which says nothing of itself. NaN for a candidate no neighbour is left for."""
    n, m = len(fps), len(nb_fps)
    if not n or not m:
        return {"a_best": np.full(n, np.nan, np.float32), "a_mean": np.full(n, np.nan, np.float32)}
    a, b = np.unpackbits(fps, axis=1).astype(np.float32), np.unpackbits(nb_fps, axis=1).astype(np.float32)
    inter = a @ b.T
    tani = inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1.0)
    w = np.repeat(np.asarray(nb_sim, np.float64)[None, :], n, axis=0)
    if same is not None:
        w[np.asarray(same, bool)] = 0.0
    has = (w > 0).any(1)
    best = (w * tani).max(1)
    mean = (w * w * tani).sum(1) / np.maximum((w * w).sum(1), 1e-12)
    return {"a_best": np.where(has, best, np.nan).astype(np.float32), "a_mean": np.where(has, mean, np.nan).astype(np.float32)}


def library_structures(molecules) -> tuple[dict, dict]:
    """(smiles_of, key_of) of the training file's molecules, from the split's molecules.parquet (the pack holds the same
    file): the structure a neighbour is compared by (its parent form, where the split has one) and its InChIKey first
    block. The bench and a query file both read them here."""
    m = pd.read_parquet(molecules, columns=["mol", "smiles", "parent", "inchikey14"])
    smiles_of = {x: (b if isinstance(b, str) and b else a) for x, a, b in zip(m["mol"], m["smiles"], m["parent"])}
    return smiles_of, dict(zip(m["mol"], m["inchikey14"]))


def neighbour_columns(t: pd.DataFrame, nb: pd.DataFrame, smiles_of: dict, key_of: dict, procs: int = 1, top: int = NB_TOP) -> dict:
    """ANA and PSPEC of every row of a table (mol, world, set, key14, smiles, gid; parent, the key of a derivative's
    parent, where the table has the set D) from the neighbours by spectrum (casmi26.zero.specnb: mol, nb, own, sim).
    smiles_of, key_of: the structure and the InChIKey first block of a molecule of the training file. The molecule's
    own spectra are a neighbour in world A only."""
    from casmi26.zero import fp as zfp

    n = len(t)
    out = {c: np.full(n, np.nan, np.float32) for c in (*ANA, *PSPEC)}
    nb = nb[nb["mol"].isin(set(t["mol"]))]
    if not n or not len(nb):
        return out
    nb = nb.sort_values(["mol", "sim"], ascending=[True, False], kind="stable")
    own, near = nb[nb["own"].to_numpy(bool)], nb[~nb["own"].to_numpy(bool)]
    near = near[near.groupby("mol", sort=False).cumcount() < top]
    used = pd.concat([near, own], ignore_index=True)
    names = sorted(set(used["nb"]))
    nfp, nok = zfp.packed_many([smiles_of.get(x, "") or "" for x in names], procs)
    place = {x: j for j, x in enumerate(names) if nok[j]}
    code, uniq = pd.factorize(t["smiles"])
    cfp, cok = zfp.packed_many([x if isinstance(x, str) else "" for x in uniq], procs)
    world, key = t["world"].to_numpy(dtype=object), t["key14"].to_numpy(dtype=object)
    rows_of = t.groupby("mol", sort=False).indices
    for mol, g in used.groupby("mol", sort=False):
        g = g[g["nb"].isin(place)]
        rows = rows_of.get(mol)
        if rows is None or not len(g):
            continue
        fps, sim, is_own = nfp[[place[x] for x in g["nb"]]], g["sim"].to_numpy(np.float64), g["own"].to_numpy(bool)
        keys = np.array([key_of.get(x) for x in g["nb"]], dtype=object)
        u, inv = np.unique(code[rows], return_inverse=True)
        first = np.zeros(len(u), np.int64)
        first[inv] = np.arange(len(rows))                                # a row of each structure: its key
        same = key[rows][first][:, None] == keys[None, :]
        for in_a in (False, True):                                       # world A reads the molecule's own spectra too
            sel = rows[(world[rows] == "A") == in_a]
            if not len(sel):
                continue
            got = analog_columns(cfp[u], fps, np.where(is_own & (not in_a), 0.0, sim), same)
            at = inv[(world[rows] == "A") == in_a]
            for c in ("a_best", "a_mean"):
                out[c][sel] = np.where(cok[u][at], got[c][at], np.nan)
    starts, sizes = groups(t["gid"].to_numpy())
    out["a_z"] = (_spread(out["a_best"].astype(np.float64), starts, sizes) if n else out["a_best"]).astype(np.float32)
    if "parent" in t.columns:                                            # the parent's spectra against the query's
        mol_of = {k: m for m, k in key_of.items()}
        d = pd.DataFrame({"mol": t["mol"].to_numpy(dtype=object), "nb": t["parent"].map(mol_of).to_numpy(dtype=object)})
        seen = d.merge(nb.loc[~nb["own"].to_numpy(bool), ["mol", "nb", "sim"]].drop_duplicates(["mol", "nb"]), on=["mol", "nb"], how="left")["sim"]
        mine = d.merge(own[["mol", "nb", "sim"]].drop_duplicates(["mol", "nb"]), on=["mol", "nb"], how="left")["sim"]
        value = np.where((world == "A") & mine.notna().to_numpy(), mine.to_numpy(np.float64), seen.to_numpy(np.float64))
        out["d_pspec"] = np.where((t["set"] == "D").to_numpy(), value, np.nan).astype(np.float32)
    return out


def _analog_info(t: pd.DataFrame, nb: pd.DataFrame, specnb, panel_size: int) -> dict:
    return {"dir": str(specnb), "molecules": int(nb.loc[nb["mol"].isin(set(t["mol"])), "mol"].nunique()), "panel": int(panel_size),
            "with_value": {kind: round(float(t.loc[t["set"] == kind, "a_best"].notna().mean()), 4) for kind in sorted(set(t["set"]))},
            "parents_with_value": round(float(t.loc[t["set"] == "D", "d_pspec"].notna().mean()), 4) if (t["set"] == "D").any() else None,
            "sets": {"a_best": first_place(t, "a_best")}}


def add_neighbours(rank_dir, specnb, folds, out, lane4=None, procs: int = 1) -> pd.DataFrame:
    """The table of a run (rank_dir/table.parquet) with the columns of the neighbours by spectrum added (ANA, and PSPEC
    when lane4, the folder the table's derivatives came from, says which parent each has), written to `out` with the
    table's note. The rows, their order and every other column are the run's."""
    start = time.time()
    rank_dir, folds = Path(rank_dir), Path(folds)
    t = pd.read_parquet(rank_dir / "table.parquet")
    info = json.loads((rank_dir / "table.json").read_text())
    t = t.drop(columns=[c for c in (*ANA, *PSPEC) if c in t.columns])
    nb = pd.read_parquet(Path(specnb) / "specnb_rows.parquet", columns=["mol", "nb", "own", "sim"])
    if lane4 and (t["set"] == "D").any():
        d = pd.read_parquet(Path(lane4) / "lane4_rows.parquet", columns=["mol", "world", "key14", "parent"]).drop_duplicates(["mol", "world", "key14"])
        d = pd.concat([d, d[d["world"] == "B"].assign(world="A")], ignore_index=True)        # world A is B with the molecule's own spectra
        n = len(t)
        t = t.merge(d, on=["mol", "world", "key14"], how="left")
        assert len(t) == n
        t["parent"] = t["parent"].where(t["set"] == "D")
    for name, v in neighbour_columns(t, nb, *library_structures(folds / "molecules.parquet"), procs).items():
        t[name] = v
    t = t.drop(columns=[c for c in ("parent",) if c in t.columns])
    info["analog"] = _analog_info(t, nb, specnb, int((pd.read_csv(folds / "panel.csv", usecols=["mol", "fold"])["fold"] != -1).sum()))
    if not lane4:                                                        # nobody said which parent a derivative has: no column, not an empty one
        t = t.drop(columns=PSPEC)
    info["analog"]["from"] = str(rank_dir)
    info["analog"]["seconds"] = round(time.time() - start, 1)
    t.attrs["info"] = info
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "table.parquet", index=False)
    (out / "table.json").write_text(json.dumps(info, indent=1) + "\n")
    return t


def derived_columns(steps, votes, p_rank, p_score, score, path) -> dict:
    """The columns DER of derivatives, from what casmi26.zero.lane4 says of them (LANE4); NaN where it says nothing."""
    from casmi26.zero import derive

    steps, votes, p_rank = (np.asarray(v, np.float64) for v in (steps, votes, p_rank))
    p_score, score = np.asarray(p_score, np.float64), np.asarray(score, np.float64)
    like = np.fromiter((derive.path_rank(x) for x in path), np.float64, len(steps))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"d_steps": steps, "d_votes": np.log1p(votes), "d_prank": np.log(p_rank), "d_pscore": p_score, "d_gain": score - p_score,
               "d_like": like}
    return {k: v.astype(np.float32) for k, v in out.items()}


def derived_set(d: pd.DataFrame, held: pd.DataFrame, by: list) -> pd.DataFrame:
    """The set D: the rows of casmi26.zero.lane4, one per key, without what the other sets hold of the same query
    (held: their rows; by: the columns that say which query, with key14)."""
    d = d.drop_duplicates(by)
    d = d.merge(held[by].drop_duplicates().assign(_held=True), on=by, how="left")
    return d[d["_held"].isna()].drop(columns="_held")


def written_columns(g_score, g_place) -> dict:
    """The columns GEN of writings, from what casmi26.zero.lane5 says of them (LANE5); NaN where it says nothing."""
    score, place = np.asarray(g_score, np.float64), np.asarray(g_place, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"g_score": score.astype(np.float32), "g_lr": np.log(place).astype(np.float32)}


def written_into(d: pd.DataFrame, g: pd.DataFrame, held: pd.DataFrame, by: list) -> pd.DataFrame:
    """The set D with the generator's writings in it. d: the derivatives' rows (the set as derived_set left it, with its
    columns); g: the writings' rows, with the columns GEN and every column of d they have a value for; held: the rows
    of K and P; by: the columns that say which query, with key14. A writing K or P hold is left out; a derivative the
    generator wrote too keeps its row and takes the columns GEN; the other writings are rows of their own, with no
    value in the columns only a derivative has. The bench (build) and a query file (casmi26.zero.infer) both make the
    set here."""
    g = g.drop_duplicates(by)
    g = g.merge(held[by].drop_duplicates().assign(_held=True), on=by, how="left")
    g = g[g["_held"].isna()].drop(columns="_held")
    cols = [c for c in d.columns if c not in GEN]
    d = d[cols].merge(g[[*by, *GEN]], on=by, how="left")
    new = g.merge(d[by].assign(_in=True), on=by, how="left")
    new = new[new["_in"].isna()].drop(columns="_in").reindex(columns=[*cols, *GEN])
    out = pd.concat([d, new], ignore_index=True) if len(new) else d
    for c in (*DER, *GEN):
        if c in out.columns:
            out[c] = out[c].astype(np.float32)
    return out


def written_too(t: pd.DataFrame, g: pd.DataFrame, by: list, kinds=("P",)) -> int:
    """The columns GEN on the rows of t, in place: what the generator says of a candidate of the sets `kinds` it wrote
    too (g: the writings' rows with GEN; by: the columns that say which query, with key14), NaN on every other row.
    Returns how many rows took a value. The bench and a query file both mark their rows here."""
    g = g.drop_duplicates(by)
    rows = np.flatnonzero(t["set"].isin(kinds).to_numpy())
    at = np.full(len(rows), -1, np.int64)
    if len(rows) and len(g):
        at = pd.MultiIndex.from_frame(g[by].astype(object)).get_indexer(pd.MultiIndex.from_frame(t.iloc[rows][by].astype(object)))
    hit = at >= 0
    for c in GEN:
        v = np.full(len(t), np.nan, np.float32)
        v[rows[hit]] = g[c].to_numpy(np.float32)[at[hit]]
        t[c] = v
    return int(hit.sum())


# ---- the table of the bench -------------------------------------------------------------------------
def query_facts(data, mols: list, max_spec: int = 8) -> pd.DataFrame:
    """What the query of a panel molecule looks like: number of spectra, of peaks, whether the test's instrument family
    measured it."""
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    rows = []
    for m in mols:
        q = data.query_rows(index[m], max_spec) if m in index else np.zeros(0, np.int64)
        peaks = int((data.off[q + 1] - data.off[q]).sum()) if len(q) else 0
        rows.append({"mol": m, "q_nspec": len(q), "q_peaks": peaks, "q_tims": float(len(q) > 0 and (data.row_inst[q] == 0).all())})
    return pd.DataFrame(rows)


def build(folds, lanes, lib, cache, out=None, max_spec: int = 8, frag=None, lane4=None, sims=None, judge=None, lane5=None, specnb=None,
          procs: int = 1) -> pd.DataFrame:
    from casmi26.zero.encoder import Data

    start = time.time()
    folds, lanes = Path(folds), Path(lanes)
    panel = bench.load_panel(folds)
    at = panel.index()
    rows = pd.read_parquet(lanes / "lane_rows.parquet")
    rows = rows[rows["mol"].isin(at)]
    worlds = sorted(set(rows["world"]))
    report = json.loads((lanes / "bench.json").read_text()) if (lanes / "bench.json").exists() else {}
    scales = (report.get("params") or {}).get("scales")

    # ---- the sets: K as lane 2 gave it, P = lane 3 without what K holds in the same world
    k = rows[rows["lane"] == 2].drop_duplicates(["mol", "world", "key14"])
    p = rows[rows["lane"] == 3].drop_duplicates(["mol", "world", "key14"])
    p = p.merge(k[["mol", "world", "key14"]].assign(_known=True), on=["mol", "world", "key14"], how="left")
    p = p[p["_known"].isna()].drop(columns="_known")
    base = ["mol", "world", "set", "key14", "smiles", "s_fp", "s_emb"]
    t = pd.concat([k.assign(set="K"), p.assign(set="P")], ignore_index=True)[base]
    made, wrote, extra_keys = None, None, {}
    if lane5 and not lane4:
        raise ValueError("--lane5 puts the generator's writings in the set D, next to the derivatives: it needs --lane4")
    if lane4:                                                            # D = lane 4 without what K or P hold in the same world
        made = lane4_facts(lane4, panel, worlds)
        d = pd.read_parquet(Path(lane4) / "lane4_rows.parquet")
        d = d[d["mol"].isin(at) & d["world"].isin(worlds)] if len(d) else pd.DataFrame(columns=[*base, *LANE4])
        d = derived_set(d, t, ["mol", "world", "key14"]).assign(set="D")[[*base, *LANE4, *(["parent"] if specnb else [])]]
        for name, v in derived_columns(*(d[c].to_numpy() for c in LANE4)).items():
            d[name] = v
        d = d[[*base, *DER, *(["parent"] if specnb else [])]]
        if lane5:                                                        # ... and what the generator wrote for the query, in every world
            g = pd.read_parquet(Path(lane5) / "lane5_rows.parquet")
            g = g[g["mol"].isin(at) & g["world"].isin(worlds)].assign(set="D")
            for name, v in written_columns(*(g[c].to_numpy() for c in LANE5)).items():
                g[name] = v
            if "metric_key" in g.columns:                                # the keys lane 5 computed: a writing is no database's
                extra_keys = dict(zip(g["smiles"], g["metric_key"]))
            n_d = len(d)
            d = written_into(d, g, t, ["mol", "world", "key14"])
            in_p = written_too(t, g, ["mol", "world", "key14"])
            note = Path(lane5) / "lane5.json"
            wrote = {"dir": str(lane5), "molecules": int(g["mol"].nunique()), "panel": int(len(panel)), "rows": int(len(d) - n_d), "in_p": in_p,
                     "derived_too": int(d["g_score"].notna().sum() - (len(d) - n_d)),
                     **{k: v for k, v in (json.loads(note.read_text()) if note.exists() else {}).items() if k in ("generator", "width", "files")}}
            del g
        t = pd.concat([t, d], ignore_index=True)
        del d
    del rows, k, p

    # ---- the library's evidence; world A = B with what the library holds of the molecule itself
    st = pd.read_parquet(folds / "molecules.parquet", columns=["inchikey14", "mol", "metric_key"])
    t["cand"] = t["key14"].map(dict(zip(st["inchikey14"], st["mol"])))
    ev = pd.read_parquet(Path(lib) / "lib_rows.parquet") if lib else pd.DataFrame(columns=["mol", "cand", "own", "lib_best", "lib_mean", "lib_same"])
    own = ev[ev["own"]]
    lives_a = set(own["mol"])
    if "B" in worlds and lives_a:
        t = pd.concat([t, t[(t["world"] == "B") & t["mol"].isin(lives_a)].assign(world="A")], ignore_index=True)
    cols = ["lib_best", "lib_mean", "lib_same"]
    t = t.merge(ev.loc[~ev["own"], ["mol", "cand", *cols]], on=["mol", "cand"], how="left")
    mine = t.merge(own[["mol", "cand", *cols]], on=["mol", "cand"], how="left", suffixes=("", "_own"))
    is_own = (t["cand"] == t["mol"]).to_numpy()
    for c in cols:                                                       # of itself a molecule finds nothing, except in world A
        t[c] = np.where(is_own, np.where(t["world"] == "A", mine[f"{c}_own"], np.nan), t[c]).astype(np.float32)
    t.loc[t["set"] != "K", cols] = np.nan
    del mine

    # ---- the answer, and what a set may not hold of it
    ans = {m: panel.answers[i] for m, i in at.items()}
    st = st[st["mol"].isin(at)]
    right = st[[k in ans[m] for m, k in zip(st["mol"], st["metric_key"])]][["mol", "inchikey14"]].rename(columns={"inchikey14": "key14"})
    t = t.merge(right.drop_duplicates().assign(y=True), on=["mol", "key14"], how="left")
    known_keys = bench.KeyCache(lanes / "keycache.parquet").keys
    mk = t["smiles"].map(known_keys)
    if extra_keys:
        mk = mk.where(mk.notna(), t["smiles"].map(extra_keys))
    by_metric = np.fromiter((isinstance(k, str) and k in ans[m] for m, k in zip(t["mol"], mk)), bool, len(t))
    t["y"] = t["y"].notna().to_numpy() | by_metric
    lane = t["set"].map(LANE_OF).to_numpy()
    allowed = np.fromiter((ln in bench.ANSWER_FROM[w] for w, ln in zip(t["world"], lane)), bool, len(t))
    slipped = t[t["y"] & ~allowed].groupby(["world", "set"]).size()
    t = t[~(t["y"] & ~allowed)].reset_index(drop=True)
    t["lane"] = t["set"].map(LANE_OF).astype(np.int8)

    # ---- what the query looks like, the sets in order, the columns
    data = Data(cache)
    facts = query_facts(data, sorted(set(t["mol"])), max_spec)
    reach = pd.read_csv(lanes / "reach.csv", usecols=["mol", "query_mass", "n2", "n3", "in_pubchem"])
    facts = facts.merge(reach, on="mol", how="left")
    facts["q_mass"], facts["n_known"], facts["n_pub"] = facts["query_mass"], np.log1p(facts["n2"]), np.log1p(facts["n3"])
    t = t.merge(facts[["mol", "q_nspec", "q_peaks", "q_tims", "q_mass", "n_known", "n_pub"]], on="mol", how="left")
    t["role"] = t["mol"].map(dict(zip(panel.frame["mol"], panel.frame["role"])))
    t["fold"] = t["mol"].map(dict(zip(panel.frame["mol"], panel.frame["fold"]))).astype(np.int8)
    # inside a set the rows go by key, an order no score and no source decides: a ranker that says nothing lists at random
    t = t.sort_values(["mol", "world", "set", "key14"], kind="stable").reset_index(drop=True)
    t["gid"] = pd.factorize(pd.MultiIndex.from_frame(t[["mol", "world", "set"]]))[0].astype(np.int32)
    rel = relative(t["gid"].to_numpy(), t["s_fp"].to_numpy(), t["s_emb"].to_numpy(), scales, {c: t[c].to_numpy() for c in cols})
    for name, v in rel.items():
        t[name] = v
    analog = None
    if specnb:                                                           # the query's neighbours by spectrum
        nb = pd.read_parquet(Path(specnb) / "specnb_rows.parquet", columns=["mol", "nb", "own", "sim"])
        for name, v in neighbour_columns(t, nb, *library_structures(folds / "molecules.parquet"), procs).items():
            t[name] = v
        analog = _analog_info(t, nb, specnb, len(panel))
        t = t.drop(columns=[c for c in ("parent",) if c in t.columns])
        del nb
    judged = simulated = False
    if frag:                                                             # the same structure, the same values in every world
        fr = pd.read_parquet(Path(frag) / "frag_rows.parquet")
        more = []
        if sims:                                                         # s is the mean of the simulators named
            fr = sim_made(fr, sims)
            more = ["s_max", "s_min", "s_w", *(["s_dis"] if len(list(sims)) > 1 else [])]
        if judge:                                                        # x is the score of the judge named
            if f"x_{judge}" not in fr.columns:
                raise ValueError(f"--judge {judge}: the pieces' rows hold no column x_{judge} (casmi26.zero.frag --judges {judge}=CHECKPOINT); "
                                 f"they hold {sorted(c[2:] for c in fr.columns if c.startswith('x_'))}")
            fr = fr.assign(x=fr[f"x_{judge}"])
        judged, simulated = "x" in fr.columns, "s" in fr.columns         # the job ran with a judge, with a simulator
        fr = fr[["mol", "smiles", "frag_pars", "frag_one", "frag_top", "frag_cut", "cand_mass", *(["x"] if judged else []),
                 *(["s"] if simulated else []), *more]]
        t = t.merge(fr.drop_duplicates(["mol", "smiles"]), on=["mol", "smiles"], how="left")
        for name, v in fragment_columns(t["gid"].to_numpy(), t["frag_pars"].to_numpy(), t["cand_mass"].to_numpy(), t["q_mass"].to_numpy(),
                                        t["frag_one"].to_numpy(), t["frag_top"].to_numpy(), t["frag_cut"].to_numpy()).items():
            t[name] = v
        if judged:
            t["x_z"] = judge_columns(t["gid"].to_numpy(), t["x"].to_numpy())["x_z"]
        if simulated:
            t["s_z"] = sim_columns(t["gid"].to_numpy(), t["s"].to_numpy())["s_z"]
        if sims:
            for name, v in sim_more(t["gid"].to_numpy(), t["s"].to_numpy()).items():
                t[name] = v
    elif sims:
        raise ValueError("--sims names simulators of the pieces' rows: it needs --frag")
    elif judge:
        raise ValueError("--judge names a judge of the pieces' rows: it needs --frag")
    for name in ("q_nspec", "q_peaks", "q_tims", "q_mass", "n_known", "n_pub"):
        t[name] = t[name].astype(np.float32)
    t = t.drop(columns=["s_fp", "s_emb", "cand"])

    info = describe(t, panel, reach, lives_a)
    if frag:
        info["frag"] = describe_frag(t)
    if judged:
        info["judge"] = {**({"name": judge} if judge else {}), "with_value": round(float(t["x"].notna().mean()), 4) if len(t) else 0.0,
                         "sets": {by: first_place(t, by) for by in ("x", "frag_pars", "logit")}}
    if simulated:
        info["sim"] = {"with_value": round(float(t["s"].notna().mean()), 4) if len(t) else 0.0,
                       "sets": {by: first_place(t, by) for by in ("s", "frag_pars", "logit")}}
        if sims:
            info["sim"]["simulators"] = list(sims)
    if analog is not None:
        info["analog"] = analog
    if made is not None:
        made["with_fragments"] = round(float(t.loc[t["set"] == "D", "frag_pars"].notna().mean()), 4) if frag and (t["set"] == "D").any() else None
        info["lane4"] = made
    if wrote is not None:
        w = t[(t["set"] == "D") & t["g_score"].notna()]
        wrote["with_fragments"] = round(float(w["frag_pars"].notna().mean()), 4) if frag and len(w) else None
        wrote["answers"] = {str(k): int(v) for k, v in w[w["y"]].groupby("world")["mol"].nunique().items()}
        info["lane5"] = wrote
    info.update(slipped={f"{w}{s}": int(n) for (w, s), n in slipped.items()}, scales=scales, worlds=sorted(set(t["world"])),
                lanes=str(lanes), lib=str(lib) if lib else None, seconds=round(time.time() - start, 1))
    t.attrs["info"] = info
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        t.to_parquet(out / "table.parquet", index=False)
        (out / "table.json").write_text(json.dumps(info, indent=1) + "\n")
    return t


def lane4_facts(lane4, panel, worlds) -> dict:
    """What the run of casmi26.zero.lane4 behind a table was: how its parents were chosen (the same on Kaggle), and
    whether it covers the panel and the table's worlds."""
    path = Path(lane4) / "lane4.json"
    r = json.loads(path.read_text()) if path.exists() else {}
    p = r.get("params") or {}
    ran = list(p.get("worlds") or [])
    return {"dir": str(lane4), "molecules": int(r.get("molecules", 0)), "panel": int(len(panel)), "choice": (p.get("choices") or ["mix"])[0],
            "share": p.get("share"), "top": p.get("top"), "per_parent": p.get("per_parent"), "ppm": p.get("ppm"), "order": r.get("order"),
            "worlds": ran, "worlds_missing": [w for w in worlds if w not in ran], "known": r.get("known")}


def describe(t: pd.DataFrame, panel, reach: pd.DataFrame, lives_a: set) -> dict:
    """Sets, rows and answers by world; the query's mass against the structure's (is the precursor measured?)."""
    out = {"rows": int(len(t)), "sets": {}, "world_a": {}}
    g = t.groupby(["world", "set"]).agg(sets=("gid", "nunique"), rows=("y", "size"))
    held = t[t["y"]].groupby(["world", "set"])["gid"].nunique()
    for (w, s), r in g.iterrows():
        out["sets"][f"{w}{s}"] = {"sets": int(r["sets"]), "rows": int(r["rows"]), "median_size": float(t[(t["world"] == w) & (t["set"] == s)]
                                  .groupby("gid").size().median()), "hold_the_answer": int(held.get((w, s), 0))}
    role = dict(zip(panel.frame["mol"], panel.frame["role"]))
    for r in ("gold", "silver", "bronze"):
        out["world_a"][r] = {"molecules": int((panel.frame["role"] == r).sum()), "in_world_a": int(sum(1 for m in lives_a if role.get(m) == r))}
    true_mass = dict(zip(panel.frame["mol"], panel.frame["mass"]))
    err = {}
    for r in ("gold", "silver", "bronze"):
        d = reach[reach["mol"].map(role) == r]
        ppm = ((d["query_mass"] - d["mol"].map(true_mass)) / d["mol"].map(true_mass) * 1e6).dropna().to_numpy()
        if len(ppm):
            err[r] = {"n": int(len(ppm)), "p05": round(float(np.percentile(ppm, 5)), 2), "p50": round(float(np.median(ppm)), 2),
                      "p95": round(float(np.percentile(ppm, 95)), 2), "abs_p50": round(float(np.median(np.abs(ppm))), 2),
                      "under_0.01": round(float((np.abs(ppm) < 0.01).mean()), 3)}
    out["query_mass_error_ppm"] = err
    return out


def first_place(t: pd.DataFrame, by: str) -> dict:
    """By world and set, over the sets that hold the answer: how often the column `by` alone puts the answer first (a
    tie at the top counts as its share of the first place, so a column that says nothing scores chance)."""
    out = {}
    held = t[t.groupby("gid")["y"].transform("any").to_numpy()]
    for (w, s), g in held.groupby(["world", "set"]):
        v = g[by].astype(np.float64).fillna(-np.inf)
        best = v.groupby(g["gid"]).transform("max")
        tied = (v == best).groupby(g["gid"]).transform("sum")
        y = g["y"].to_numpy()
        first = np.where((v == best).to_numpy()[y], 1.0 / tied.to_numpy()[y], 0.0)
        size = g.groupby("gid")["y"].transform("size").to_numpy()[y]
        out[f"{w}{s}"] = {"sets": int(g["gid"].nunique()), "first": round(float(first.mean()), 4), "chance": round(float((1.0 / size).mean()), 4)}
    return out


def describe_frag(t: pd.DataFrame) -> dict:
    """The fragments' columns in the sets that hold the answer: how often frag_pars alone puts the answer first, and
    the answer's mass against the query's next to the other candidates' (by role: a computed precursor shows as an
    answer at 0)."""
    out = {"with_value": round(float(t["frag_pars"].notna().mean()), 4) if len(t) else 0.0, "sets": first_place(t, "frag_pars"),
           "sets_top": first_place(t, "frag_top") if "frag_top" in t.columns else {},
           "sets_gap": first_place(t, "frag_gap") if "frag_gap" in t.columns else {}, "mass_ppm": {}}
    held = t[t.groupby("gid")["y"].transform("any").to_numpy()]
    for r, g in held.groupby("role"):
        a, o = g.loc[g["y"], "mass_ppm"].dropna().abs(), g.loc[~g["y"], "mass_ppm"].dropna().abs()
        if len(a) and len(o):
            out["mass_ppm"][r] = {"answer_p50": round(float(a.median()), 3), "answer_under_0.01": round(float((a < 0.01).mean()), 3),
                                  "others_p50": round(float(o.median()), 3), "others_under_0.01": round(float((o < 0.01).mean()), 3)}
    return out


def lines(info: dict) -> list[str]:
    made = info.get("lane4")
    out = ["ZTABLE sets by world (K known structures, P PubChem without them" + (", D derivatives without both" if made else "")
           + "): sets / rows / median size / sets that hold the answer"]
    for name, d in info["sets"].items():
        out.append(f"ZTABLE {name} | {d['sets']:>6,} | {d['rows']:>9,} | {d['median_size']:>5.0f} | {d['hold_the_answer']:>6,}")
    if made:
        out.append(f"ZTABLE lane 4: {made['molecules']:,} of {made['panel']:,} panel molecules, parents by {made['choice']}"
                   + (f"; NOT run for the worlds {','.join(made['worlds_missing'])}, which have no derivative" if made["worlds_missing"] else "")
                   + ("; a molecule the lane did not run on counts as a miss of world D" if made["molecules"] < made["panel"] else "")
                   + ("" if made.get("with_fragments") is None else f"; {made['with_fragments']:.1%} of the derivatives have the pieces' evidence"))
    if info.get("lane5"):
        w = info["lane5"]
        out.append(f"ZTABLE lane 5: the generator's writings of {w['molecules']:,} of {w['panel']:,} panel molecules are in the set D: "
                   f"{w['rows']:,} rows K, P and the derivatives do not hold, {w['derived_too']:,} derivatives it wrote too"
                   + ("" if w.get("in_p") is None else f", and {w['in_p']:,} candidates of P it wrote too take its columns") + "; the answer is "
                   "among a molecule's writings in D for " + (", ".join(f"{n:,} molecules of world {k}" for k, n in w["answers"].items()) or "no molecule")
                   + ("" if w.get("with_fragments") is None else f"; {w['with_fragments']:.1%} of the writings have the pieces' evidence"))
    if info.get("analog"):
        a = info["analog"]
        out.append(f"ZTABLE neighbours by spectrum ({a['dir']}): {a['molecules']:,} of {a['panel']:,} panel molecules have some; candidates with "
                   "a value: " + ", ".join(f"{k} {v:.1%}" for k, v in a["with_value"].items())
                   + ("" if a.get("parents_with_value") is None else f"; derivatives whose parent has one: {a['parents_with_value']:.1%}")
                   + " | a_best alone puts the answer first (chance): "
                   + ", ".join(f"{name} {d['first']:.3f} ({d['chance']:.3f})" for name, d in a["sets"]["a_best"].items()))
    out.append("ZTABLE world A: " + ", ".join(f"{r} {d['in_world_a']:,} of {d['molecules']:,}" for r, d in info["world_a"].items()))
    for r, d in info["query_mass_error_ppm"].items():
        out.append(f"ZTABLE query mass minus the structure's, ppm, {r} ({d['n']:,}): p05 {d['p05']:+.2f}, median {d['p50']:+.2f}, "
                   f"p95 {d['p95']:+.2f}; median size {d['abs_p50']:.2f}; under 0.01 ppm {d['under_0.01']:.3f}")
    if info.get("frag"):
        f = info["frag"]
        out.append(f"ZTABLE fragments: {f['with_value']:.1%} of the rows have a value; the answer first by frag_pars alone (chance): "
                   + ", ".join(f"{name} {d['first']:.1%} ({d['chance']:.1%})" for name, d in f["sets"].items()))
        if f.get("sets_top"):
            out.append("ZTABLE the five strongest peaks explained (frag_top) and the distance from the best of the set (frag_gap), "
                       "the answer first by one of them alone: "
                       + ", ".join(f"{name} {d['first']:.1%} | {f['sets_gap'].get(name, {}).get('first', float('nan')):.1%}"
                                   for name, d in f["sets_top"].items()))
        out.append("ZTABLE mass of the structure against the query's, ppm, median size, answer | others (share under 0.01): "
                   + ", ".join(f"{r} {d['answer_p50']:.2f} ({d['answer_under_0.01']:.2f}) | {d['others_p50']:.2f} ({d['others_under_0.01']:.2f})"
                               for r, d in f["mass_ppm"].items()))
    if info.get("judge"):
        j = info["judge"]
        out.append(f"ZTABLE judge{' (' + j['name'] + ')' if j.get('name') else ''}: {j['with_value']:.1%} of the rows have its score; the answer first by one column alone, "
                   "judge | pieces by intensity | encoder (chance): "
                   + ", ".join(f"{name} {d['first']:.1%} | {j['sets']['frag_pars'][name]['first']:.1%} | {j['sets']['logit'][name]['first']:.1%} "
                               f"({d['chance']:.1%})" for name, d in j["sets"]["x"].items()))
    if info.get("sim"):
        j = info["sim"]
        out.append(f"ZTABLE simulator{' (' + ' + '.join(j['simulators']) + ')' if j.get('simulators') else ''}: "
                   f"{j['with_value']:.1%} of the rows have its score; the answer first by one column alone, "
                   "simulator | pieces by intensity | encoder (chance): "
                   + ", ".join(f"{name} {d['first']:.1%} | {j['sets']['frag_pars'][name]['first']:.1%} | {j['sets']['logit'][name]['first']:.1%} "
                               f"({d['chance']:.1%})" for name, d in j["sets"]["s"].items()))
    out.append(f"ZTABLE answers a set may not hold in its world, dropped: {info['slipped'] or 'none'} | {info['rows']:,} rows | "
               f"{info['seconds']:.0f} s")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", required=True); ap.add_argument("--lanes", default=None); ap.add_argument("--lib", default=None)
    ap.add_argument("--cache", default=None); ap.add_argument("--out", required=True); ap.add_argument("--frag", default=None)
    ap.add_argument("--from", dest="start", default=None, metavar="RANK",
                    help="a run's folder: its table.parquet gets the columns of --specnb and is written to --out; nothing else is made again")
    ap.add_argument("--lane4", default=None, help="the folder of casmi26.zero.lane4 run on the table's worlds: adds the set D")
    ap.add_argument("--lane5", default=None, help="the folder of casmi26.zero.lane5 rows (lane5_rows.parquet): the generator's writings "
                                                  "join the set D (needs --lane4)")
    ap.add_argument("--sims", nargs="+", default=None, metavar="NAME",
                    help="simulators of casmi26.zero.frag --sims: s is the mean of their cosines, and the table also holds what they "
                         "say beyond it (s_max, s_min, s_w, s_gap, s_lr; s_dis with two or more)")
    ap.add_argument("--judge", default=None, metavar="NAME",
                    help="a judge of casmi26.zero.frag --judges: x is its score (without it, the score of the job's one judge)")
    ap.add_argument("--specnb", default=None, help="the folder of casmi26.zero.specnb: the candidates against the query's neighbours by "
                                                   "spectrum (a_best, a_mean, a_z) and a derivative's parent against the query (d_pspec)")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.start:
        if not a.specnb:
            ap.error("--from adds the columns of --specnb to a run's table: it needs --specnb")
        t = add_neighbours(a.start, a.specnb, a.folds, a.out, a.lane4, a.procs)
    else:
        if not a.lanes or not a.cache:
            ap.error("the table is built from --lanes and --cache (or, with --from, from a run's table)")
        t = build(a.folds, a.lanes, a.lib, a.cache, a.out, frag=a.frag, lane4=a.lane4, sims=a.sims, judge=a.judge, lane5=a.lane5, specnb=a.specnb,
                  procs=a.procs)
    for line in lines(t.attrs["info"]):
        print(line, flush=True)


if __name__ == "__main__":
    cli()
