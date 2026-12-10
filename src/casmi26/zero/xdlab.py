"""The promotion of PubChem's first candidate (the step xdocs of casmi26.zero.after), with every condition a rule may ask.

The kernel's step moves the first candidate of P to the first place of a list whose first comes from K when it is more
documented by more than T. The public pipeline's own promotion asks other things: that the library does not recognise the
molecule (its strongest match under 0.9), that the spectrum singles the proposal out among PubChem's candidates (a
z-score of its fingerprint score, with the documentation: S > 6) and that it is documented in itself (pop >= 5). This
module measures, on the lists of Phase 1 as casmi26.zero.errs makes them (every set by its ranker out of fold, the gate,
mass 1, docs 0.2, np 1), what every such condition is worth on our own scale, alone and together:

  over   the sets a first place may be taken from: K alone (the step's own), or K and D
  T      the candidate's documentation minus the first's, above T (the step's own rule; none: not asked)
  pop    the candidate's own documentation, POP or more
  z      the candidate's score by the ranker P as a z-score inside its whole set P, Z or more
  p      the candidate's chance inside its set P by the ranker alone (the set's softmax), P or more
  lib    the library's guard: no promotion when the first candidate's own match (first), or the strongest match among
         the list's first 25 (top), is LIB or more

Every promotion is replayed exactly: the candidate goes first, what stood before it moves down by one, the answer's place
changes by that and nothing else. A cell's worth is the board's change for gold and silver (the worlds by bench.QUOTA).
The thresholds are read on the molecules they are chosen on: a cell is to be believed when its neighbours say the same.

What the log says (every line starts with ZXDLAB):
  base      the step as the kernel has it (over K, T 3)
  strong    the public notebooks' strong library match on our lists: at every threshold, how many lists have a match
            that strong, how often their first is right, how many are of the world A (the spectrum is in the library)
  sweeps    one condition at a time on top of the base rule, at every threshold
  theirs    the public rule's shape on our scale: no lead asked, pop 5 or more, the library under 0.9, z at every value
  best      the cells of the whole grid that gain most (with the silver not below where it was, and without that)

    python -m casmi26.zero.xdlab --rank RANK --folds SPLIT --lanes BENCH --out OUT --docs docs.parquet
                                 [--gate columns|rankers:STRENGTH] [--procs N]
Writes OUT/xdlab.txt (the lines), xdlab.json and xdlab_cells.parquet (every cell of the grid).
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import errs

OVER = ("K", "K+D")
T_BASE = 3.0
TS = (None, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
POPS = (None, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
ZS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
PS = (0.2, 0.4, 0.6, 0.8)
LIBS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.825, 0.85, 0.9, 0.95)
SAFE = -0.0002                       # a cell leaves the silver where it was when it loses less than this
SHOWN = 12


def marks(a: pd.DataFrame) -> pd.DataFrame:
    """`a` with every candidate's ranker score as a z-score inside its whole set (sc_z) and its chance inside its set
    by the ranker alone (sc_p). A set of one candidate, or of one value, has z 0."""
    sid = a["sid"].to_numpy(np.int64)
    sc = a["sc"].to_numpy(np.float64)
    ok = np.isfinite(sc)
    n = int(sid.max()) + 1 if len(sid) else 0
    cnt = np.bincount(sid[ok], minlength=n).astype(np.float64)
    mean = np.bincount(sid[ok], sc[ok], minlength=n) / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.bincount(sid[ok], (sc[ok] - mean[sid[ok]]) ** 2, minlength=n) / np.maximum(cnt, 1.0))
    wide = sd[sid] > 1e-8
    z = np.where(ok, np.where(wide, (np.where(ok, sc, 0.0) - mean[sid]) / np.where(wide, sd[sid], 1.0), 0.0), np.nan)
    top = np.full(n, -np.inf)
    np.maximum.at(top, sid[ok], sc[ok])
    e = np.where(ok, np.exp(np.where(ok, sc, 0.0) - np.where(np.isfinite(top[sid]), top[sid], 0.0)), 0.0)
    total = np.bincount(sid, e, minlength=n)
    a = a.copy()
    a["sc_z"] = z
    a["sc_p"] = np.where(ok, e / np.maximum(total[sid], 1e-300), np.nan)
    return a


def events(L: pd.DataFrame, a: pd.DataFrame, depth: int = errs.TOP) -> pd.DataFrame:
    """One row per list that has a candidate of P among its first `depth` places and a first of another set: the list,
    the first candidate's row and set, P's first candidate (row, place), what a rule may ask of the two, and the
    answer's place before and after the promotion."""
    n = len(L)
    g = a["lid"].to_numpy(np.int64)
    final = a["final"].to_numpy(np.float64)
    o, pos, _ = errs.ordered(g, final)
    go = g[o]
    kind = a["set"].to_numpy(dtype=object)
    at, row = errs.first_flag(go, pos, (kind[o] == "P") & (pos < depth), n)
    frow = L["first_row"].to_numpy(np.int64)
    lists = np.flatnonzero((at >= 0) & (frow >= 0))
    ch, fr, pos_ch = o[row[lists]], frow[lists], at[lists]
    keep = kind[fr] != "P"
    lists, ch, fr, pos_ch = lists[keep], ch[keep], fr[keep], pos_ch[keep]
    lib = a["lib_best"].to_numpy(np.float64) if "lib_best" in a.columns else np.full(len(a), np.nan)
    near = pos < depth
    top = np.zeros(n)
    best = pd.Series(lib[o][near]).groupby(go[near]).max()                # the strongest match among the first places
    top[best.index.to_numpy()] = np.nan_to_num(best.to_numpy(), nan=0.0)
    docs = a["docs"].to_numpy(np.float64)
    place = L["place"].to_numpy(np.int64)[lists]
    won = a["y"].to_numpy(bool)[ch]
    new = np.where(won, 1, np.where((place >= 1) & (place <= pos_ch), place + 1, place))
    return pd.DataFrame({
        "lid": lists, "role": L["role"].to_numpy(dtype=object)[lists], "world": L["world"].to_numpy(dtype=object)[lists],
        "first_row": fr, "first_set": kind[fr], "cand_row": ch, "cand_place": pos_ch + 1,
        "lead": docs[ch] - docs[fr], "pop": docs[ch], "z": a["sc_z"].to_numpy(np.float64)[ch], "p": a["sc_p"].to_numpy(np.float64)[ch],
        "lib_first": np.nan_to_num(lib[fr], nan=0.0), "lib_top": top[lists],
        "place": place, "new_place": new, "first_right": place == 1, "now_right": won})


def name_of(over, t, pop, spec, lib) -> str:
    said = [f"over {over}", "T " + ("-" if t is None else f"{t:g}"), "pop " + ("-" if pop is None else f"{pop:g}"),
            "spectrum " + ("-" if spec is None else f"{spec[0]} {spec[1]:g}"), "library " + ("-" if lib is None else f"{lib[0]} under {lib[1]:g}")]
    return " | ".join(said)


class Lab:
    """The events with what each is worth on the board, and the cells of the grid."""

    def __init__(self, E: pd.DataFrame, board, n_lists: int):
        self.E, self.board = E, board
        self.role = E["role"].to_numpy(dtype=object)
        self.world = E["world"].to_numpy(dtype=object)
        lid = E["lid"].to_numpy(np.int64)
        d = errs.rr(E["new_place"].to_numpy()) - errs.rr(E["place"].to_numpy())
        self.d = d
        self.dw = {}
        for r in errs.READ:
            wt = np.zeros(n_lists)
            for (w, role), idx in board.cell.items():
                if role == r and len(idx):
                    wt[idx] = board.quota[w] / len(idx)
            self.dw[r] = wt[lid] * d
        self.first_right = E["first_right"].to_numpy(bool)
        self.now_right = E["now_right"].to_numpy(bool)
        fs = E["first_set"].to_numpy(dtype=object)
        fin = lambda v: np.where(np.isfinite(v), v, -np.inf)  # a value that is not a number passes no threshold
        lead, pop, z, p = (fin(E[c].to_numpy(np.float64)) for c in ("lead", "pop", "z", "p"))
        every = np.ones(len(E), bool)
        self.m_over = {"K": fs == "K", "K+D": np.isin(fs, ["K", "D"])}
        self.m_t = {t: every if t is None else lead > t for t in TS}
        self.m_pop = {v: every if v is None else pop >= v for v in POPS}
        self.m_spec = {None: every, **{("z", v): z >= v for v in ZS}, **{("p", v): p >= v for v in PS}}
        self.m_lib = {None: every, **{("first", v): E["lib_first"].to_numpy() < v for v in LIBS}, **{("top", v): E["lib_top"].to_numpy() < v for v in LIBS}}

    def take(self, over="K", t=T_BASE, pop=None, spec=None, lib=None) -> np.ndarray:
        return self.m_over[over] & self.m_t[t] & self.m_pop[pop] & self.m_spec[spec] & self.m_lib[lib]

    def cell(self, take: np.ndarray, worlds: bool = False) -> dict:
        out = {}
        for r in errs.READ:
            m = take & (self.role == r)
            out[r] = float(self.dw[r][take].sum())
            out[f"moved_{r}"] = int(m.sum())
            out[f"was_{r}"] = int((m & self.first_right).sum())
            out[f"now_{r}"] = int((m & self.now_right).sum())
            if worlds:                                        # the change of each world's own mean, where it moved
                out[f"worlds_{r}"] = {w: round(float(self.d[m & (self.world == w)].sum() / len(self.board.cell[(w, r)])), 4)
                                      for w in self.board.quota if len(self.board.cell[(w, r)]) and (m & (self.world == w)).any()}
        return out

    def grid(self) -> pd.DataFrame:
        rows = []
        for over, t, pop, spec, lib in product(OVER, TS, POPS, self.m_spec, self.m_lib):
            if t is None and pop is None and spec is None:    # a rule that asks nothing of the candidate is no rule
                continue
            c = self.cell(self.take(over, t, pop, spec, lib))
            rows.append({"over": over, "t": np.nan if t is None else t, "pop": np.nan if pop is None else pop,
                         "spec": "" if spec is None else spec[0], "spec_at": np.nan if spec is None else spec[1],
                         "lib": "" if lib is None else lib[0], "lib_at": np.nan if lib is None else lib[1],
                         "name": name_of(over, t, pop, spec, lib), **c})
        return pd.DataFrame(rows)


def line(name: str, c: dict) -> str:
    said = f"{name}: board " + ", ".join(f"{r} {c[r]:+.4f}" for r in errs.READ) + " | " + "; ".join(
        f"{r} {c[f'moved_{r}']:,} lists moved (the first was right in {c[f'was_{r}']:,}, now right in {c[f'now_{r}']:,})" for r in errs.READ)
    for r in errs.READ:
        if c.get(f"worlds_{r}"):
            said += f" | {r} by world: " + " ".join(f"{w} {v:+.3f}" for w, v in c[f"worlds_{r}"].items())
    return said


def strong(L: pd.DataFrame, a: pd.DataFrame, depth: int = errs.TOP) -> list[dict]:
    """The strong library match on our lists: at every threshold, the lists whose strongest match among the first
    `depth` places is that or more, by role: how many, how often their first is right, how many are of the world A."""
    n = len(L)
    g = a["lid"].to_numpy(np.int64)
    o, pos, _ = errs.ordered(g, a["final"].to_numpy(np.float64))
    lib = a["lib_best"].to_numpy(np.float64) if "lib_best" in a.columns else np.full(len(a), np.nan)
    near = pos < depth
    top = np.zeros(n)
    best = pd.Series(lib[o][near]).groupby(g[o][near]).max()
    top[best.index.to_numpy()] = np.nan_to_num(best.to_numpy(), nan=0.0)
    role, world, place = L["role"].to_numpy(dtype=object), L["world"].to_numpy(dtype=object), L["place"].to_numpy()
    out = []
    for v in LIBS:
        row = {"lib": v}
        for r in errs.READ:
            of = role == r
            hi, lo = of & (top >= v), of & (top < v)
            row[r] = {"lists": int(hi.sum()), "share": round(float(hi.sum() / max(of.sum(), 1)), 4),
                      "first_right": round(float((place[hi] == 1).mean()), 4) if hi.any() else None,
                      "first_right_under": round(float((place[lo] == 1).mean()), 4) if lo.any() else None,
                      "world_a": round(float((world[hi] == "A").mean()), 4) if hi.any() else None,
                      "world_a_caught": round(float(hi[of & (world == "A")].mean()), 4) if (of & (world == "A")).any() else None}
        out.append(row)
    return out


def run(rank_dir, folds, lanes, out, docs, procs: int = 1, chain=None) -> dict:
    from casmi26.zero import rank

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(text: str) -> None:
        lines.append("ZXDLAB " + text)
        print("ZXDLAB " + text, flush=True)

    a, _, kinds, _, with_docs, _, told = errs.candidates(rank_dir, docs, procs, None, start, chain, folds, lanes)
    if not with_docs or "P" not in kinds:
        raise SystemExit("ZXDLAB FAILED: the promotion compares the documentation of K's and P's candidates: it needs --docs and a set P")
    a = marks(a)
    judge = rank.Judge(folds, lanes, a, procs)
    L, a, _ = errs.lists_of(a, judge, kinds, procs)
    board = errs.Board(L, judge.worlds)
    E = events(L, a)
    lab = Lab(E, board, len(L))
    base = {r: board(errs.rr(L["place"].to_numpy()), r) for r in errs.READ}
    say("the gate: " + ("the constants of rank.json" if told["by"] == "constants" else f"the chain by the {told['by']} at strength {told['strength']:g}"))
    say(f"{len(L):,} lists, board " + ", ".join(f"{r} {base[r]:.4f}" for r in errs.READ) + f"; {len(E):,} lists have a first of K or D and a candidate "
        f"of P in the first {errs.TOP} (first of K {int((E['first_set'] == 'K').sum()):,}, of D {int((E['first_set'] == 'D').sum()):,})")
    res: dict = {"rank": str(rank_dir), "gate": told, "lists": int(len(L)), "events": int(len(E)), "board": base}

    say("== base: the step as the kernel has it")
    res["base"] = lab.cell(lab.take(), worlds=True)
    say(line(name_of("K", T_BASE, None, None, None), res["base"]))

    say("== strong: the library's strongest match among a list's first 25, at every threshold")
    res["strong"] = strong(L, a)
    for row in res["strong"]:
        said = []
        for r in errs.READ:
            d = row[r]
            if not d["lists"]:
                said.append(f"{r} no list")
                continue
            under = "-" if d["first_right_under"] is None else f"{d['first_right_under']:.1%}"
            caught = "-" if d["world_a_caught"] is None else f"{d['world_a_caught']:.1%}"
            said.append(f"{r} {d['lists']:,} lists ({d['share']:.1%}), first right {d['first_right']:.1%} (under it {under}), "
                        f"of the world A {d['world_a']:.1%} (the world A caught: {caught})")
        say(f"match {row['lib']:g} or more: " + " | ".join(said))

    say("== sweeps: one condition at a time on top of the base rule (over K, T 3)")
    res["sweeps"] = {}
    sweeps = [("library, the first candidate's own match", [{"lib": ("first", v)} for v in LIBS]),
              ("library, the strongest match of the first 25", [{"lib": ("top", v)} for v in LIBS]),
              ("spectrum, the z-score inside the set P", [{"spec": ("z", v)} for v in ZS]),
              ("spectrum, the chance inside the set P", [{"spec": ("p", v)} for v in PS]),
              ("the candidate's own documentation", [{"pop": v} for v in POPS if v is not None]),
              ("the lead in documentation (nothing else asked)", [{"t": v} for v in TS if v is not None]),
              ("the sets a first may be taken from", [{"over": "K+D"}])]
    for title, cells in sweeps:
        say(f"-- {title}")
        for kw in cells:
            full = {"over": "K", "t": T_BASE, "pop": None, "spec": None, "lib": None, **kw}
            c = lab.cell(lab.take(**full), worlds=True)
            name = name_of(**full)
            res["sweeps"][name] = c
            say(line(name, c))

    say("== theirs: the public rule's shape on our scale (no lead asked, pop 5 or more, the library's strongest match under 0.9)")
    res["theirs"] = {}
    for over in OVER:
        for spec in (None, *(("z", v) for v in ZS)):
            full = {"over": over, "t": None, "pop": 5.0, "spec": spec, "lib": ("top", 0.9)}
            c = lab.cell(lab.take(**full), worlds=True)
            res["theirs"][name_of(**full)] = c
            say(line(name_of(**full), c))

    say("== best: the cells of the whole grid")
    G = lab.grid()
    G["both"] = G["gold"] + G["silver"]
    G.to_parquet(out / "xdlab_cells.parquet", index=False)
    safe = G[G["silver"] >= SAFE].sort_values(["both", "silver"], ascending=False).head(SHOWN)
    free = G.sort_values(["both", "silver"], ascending=False).head(SHOWN)
    res["best"] = {"safe": json.loads(safe.drop(columns=["both"]).to_json(orient="records")),
                   "any": json.loads(free.drop(columns=["both"]).to_json(orient="records")), "cells": int(len(G))}
    say(f"{len(G):,} cells; the {SHOWN} that gain most with the silver where it was (it loses under {-SAFE:g}):")
    for _, c in safe.iterrows():
        say(line(c["name"], c))
    say(f"the {SHOWN} that gain most, whatever the silver does:")
    for _, c in free.iterrows():
        say(line(c["name"], c))
    said_base = G[(G["name"] == name_of("K", T_BASE, None, None, None))]
    if len(said_base):
        ahead = int((G["both"] > float(said_base["both"].iloc[0]) + 1e-9).sum())
        say(f"the base rule stands at place {ahead + 1:,} of {len(G):,} by gold + silver")
        res["best"]["base_place"] = ahead + 1
    say(f"done in {time.time() - start:.0f}s")
    (out / "xdlab.txt").write_text("\n".join(lines) + "\n")
    (out / "xdlab.json").write_text(json.dumps(res, indent=1, default=lambda v: float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else str(v)))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="the folder of casmi26.zero.rank (table.parquet, oof.parquet, rank.json)")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True, help="the bench's folder (reach.csv, keycache.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", required=True, help="docs.parquet of casmi26.zero.docs")
    ap.add_argument("--gate", default=None, help="BY:STRENGTH (columns:0.5, rankers:1, ...), as casmi26.zero.errs; left out: the constants of rank.json")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZXDLAB FAILED: --gate is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1, not {a.gate}")
        chain = (by, float(strength or 1))
    run(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, chain)


if __name__ == "__main__":
    main()
