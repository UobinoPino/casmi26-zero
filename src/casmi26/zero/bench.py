"""The bench: where an offline number of the new pipeline comes from, and what it may be trusted for.

A panel molecule (split Z) is asked with the spectra of its query library, to models that never saw it nor its margin
(the `fold` copies). A world says what the lanes may know about it; a lane that may not know the answer has it hidden
before it ranks anything, and hidden again, exactly, when the metric key of what it proposes is known.

  world                 its own spectra    among known structures    in PubChem    relatives (Tanimoto >= 0.8)
  A  library            the public ones    yes                       yes           stay
  B  known structure    none               yes                       yes           stay
  C  only PubChem       none               no                        yes           stay
  D  new, relatives     none               no                        no            stay
  E  new, alone         none               no                        no            hidden too

So the answer may reach a list only through these lanes (1 library, 2 known structures, 3 PubChem, 4 derivatives,
5 decoder): A any, B 2-5, C 3-5, D and E 4-5. An answer that reaches a list through another lane is a leak: `enforce`
removes it and counts it, and after `enforce` the count must be 0 (`leaks`).

The score of a world is MRR@25 on the metric key over its panel molecules, as Kaggle computes it; the bench score is
the worlds' mean weighted by QUOTA, the shares the board suggests for the test (deductions, not measurements: see
docs/LEZIONI_BOARD.md). A bench number is believed only once three submissions of the new pipeline come out in the
order it predicted.

    from casmi26.zero import bench
    panel = bench.load_panel(SPLIT)                       # the panel, the answers, what to hide
    hide = panel.hidden(i, "C", 2, fps, key14=..., mol=...)   # in a lane, before it ranks its database
    rows = bench.enforce(rows, panel)                     # on the lanes' proposals, once their metric keys are known
    lists = bench.merge(rows)                             # one line per (molecule, world, metric key), best score first
    report = bench.score(lists, panel)                    # MRR@25 by world and role, the weighted score
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import fp as zfp

WORLDS = ("A", "B", "C", "D", "E")
QUOTA = {"A": 0.15, "B": 0.34, "C": 0.13, "D": 0.19, "E": 0.19}   # D and E share 0.38 until the board tells them apart
LANES = {1: "library", 2: "known", 3: "pubchem", 4: "derivatives", 5: "decoder"}
ANSWER_FROM = {"A": (1, 2, 3, 4, 5), "B": (2, 3, 4, 5), "C": (3, 4, 5), "D": (4, 5), "E": (4, 5)}
RELATIVE = 0.8
TOP = 25
_POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)


def tanimoto(fps: np.ndarray, one: np.ndarray) -> np.ndarray:
    """Tanimoto of packed fingerprints [n, bytes] to one packed fingerprint."""
    fps = np.atleast_2d(fps)
    inter = _POP[fps & one].sum(1)
    union = _POP[fps | one].sum(1)
    return inter / np.maximum(union, 1)


@dataclass
class Panel:
    """The panel's molecules in a fixed order, with what the bench needs of each."""

    frame: pd.DataFrame          # mol, role, fold, group, mass, formula, query_lib, smiles (the structure asked for)
    answers: list                # per molecule: the metric keys that count as right
    file_keys: list              # per molecule: the inchikey14 of all its structures in the training file
    fp: np.ndarray               # packed fingerprints (casmi26.zero.fp) of the molecules' parents

    def __len__(self) -> int:
        return len(self.frame)

    def index(self) -> dict:
        return {m: i for i, m in enumerate(self.frame["mol"])}

    def hidden(self, i: int, world: str, source: int, fps: np.ndarray, key14=None, mol=None) -> np.ndarray:
        """Which structures of a database a lane must not see for molecule i in `world` (True = hide). source: the
        database they come from, by the number of its lane (1 library, 2 known structures, 3 PubChem); a generating
        lane passes the database its parents come from. fps: packed fingerprints; key14, mol: the structures' file
        keys and molecule ids (wide keys), where they have them."""
        fps = np.atleast_2d(fps)
        hide = np.zeros(len(fps), bool)
        if source not in ANSWER_FROM[world]:                 # this database does not hold the answer in this world
            hide |= (fps == self.fp[i]).all(1)
            if key14 is not None:
                hide |= np.isin(np.asarray(key14, dtype=object), list(self.file_keys[i]))
            if mol is not None:
                hide |= np.asarray(mol, dtype=object) == self.frame["mol"].iloc[i]
        if world == "E" and len(fps):
            hide |= tanimoto(fps, self.fp[i]) >= RELATIVE
        return hide


def load_panel(folds, sealed: bool = False, roles=("gold", "silver", "bronze")) -> Panel:
    """The panel of split Z (its sealed part only when asked for)."""
    folds = Path(folds)
    s = pd.read_parquet(folds / "molecules.parquet")
    p = pd.read_csv(folds / "panel.csv")
    p = p[p["role"].isin(roles) & ((p["fold"] == -1) if sealed else (p["fold"] != -1))].sort_values("mol").reset_index(drop=True)
    by_mol = {m: g for m, g in s[s["mol"].isin(set(p["mol"]))].groupby("mol")}
    answers, file_keys, smiles, parents = [], [], [], []
    for m, lib in zip(p["mol"], p["query_lib"]):
        g = by_mol[m]
        asked = g[[lib in str(x).split(";") for x in g["libs"]]]            # the structures the query library files it under
        asked = asked if len(asked) else g
        asked = asked.sort_values(["n_spec", "inchikey14"], ascending=[False, True])
        answers.append(frozenset(k for k in asked["metric_key"] if isinstance(k, str)))
        file_keys.append(frozenset(g["inchikey14"]))
        smiles.append(asked["smiles"].iloc[0])
        parents.append(asked["parent"].iloc[0])
    fps, ok = zfp.packed_many(parents)
    frame = p[["mol", "role", "fold", "group", "mass", "formula", "query_lib"]].copy()
    frame["smiles"] = smiles
    frame["readable"] = ok
    return Panel(frame, answers, file_keys, fps)


# ---- metric keys of what the lanes propose ---------------------------------------------------------
class KeyCache:
    """smiles -> metric key, kept in a parquet file: the tautomer canonicalisation costs tens of milliseconds a
    structure, and the same candidates come back at every run."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.keys: dict = {}
        self.new = 0
        if self.path and self.path.exists():
            t = pd.read_parquet(self.path)
            self.keys = dict(zip(t["smiles"], t["metric_key"]))

    def seed(self, smiles, keys) -> None:
        for s, k in zip(smiles, keys):
            if isinstance(s, str) and isinstance(k, str):
                self.keys.setdefault(s, k)

    def get(self, smiles, procs: int = 1) -> np.ndarray:
        """Metric keys of `smiles` (None where RDKit cannot read one), computing only the ones never seen."""
        from casmi26.zero.folds import _metric_keys

        smiles = list(smiles)
        todo = sorted({s for s in smiles if isinstance(s, str) and s not in self.keys})
        if todo:
            for s, k in zip(todo, _metric_keys(todo, procs)):
                self.keys[s] = k
            self.new += len(todo)
        return np.array([self.keys.get(s) if isinstance(s, str) else None for s in smiles], dtype=object)

    def save(self) -> None:
        if self.path and self.new:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            pd.DataFrame({"smiles": list(self.keys), "metric_key": list(self.keys.values())}).to_parquet(tmp, index=False)
            tmp.replace(self.path)
            self.new = 0


# ---- from the lanes' proposals to lists and a score ------------------------------------------------
def enforce(rows: pd.DataFrame, panel: Panel) -> tuple[pd.DataFrame, dict]:
    """Drop every proposal that is the answer and comes from a lane that may not know it in its world (rows: mol, world,
    lane, metric_key, ...). Returns the rows left and how many were dropped by world and lane: answers that the cheap
    hiding let through (another drawing of the molecule, a tautomer under another file key)."""
    at = panel.index()
    is_answer = np.fromiter((k in panel.answers[at[m]] for m, k in zip(rows["mol"], rows["metric_key"])), bool, len(rows))
    allowed = np.fromiter((lane in ANSWER_FROM[w] for w, lane in zip(rows["world"], rows["lane"])), bool, len(rows))
    bad = is_answer & ~allowed
    slipped = rows[bad].groupby(["world", "lane"]).size()
    return rows[~bad].reset_index(drop=True), {f"{w}{lane}": int(n) for (w, lane), n in slipped.items()}


def _lanes(by) -> np.ndarray:
    """For every group of proposals, in the order the groups first appear, the lanes that made them as one string,
    lowest first ("23": lanes 2 and 3). The lanes are small whole numbers, so a group's are kept as the bits of one
    number and no function is called group by group: on the real lists that was minutes of every call."""
    lane = by.obj["lane"].to_numpy()
    if not len(lane) or not np.issubdtype(lane.dtype, np.integer) or lane.min() < 0 or lane.max() > 60:
        return by["lane"].agg(lambda x: "".join(str(v) for v in sorted(set(x)))).to_numpy()
    pairs = np.unique(by.ngroup().to_numpy().astype(np.int64) * 64 + lane)             # every (group, lane) once
    bits = np.zeros(by.ngroups, np.int64)
    np.add.at(bits, pairs // 64, np.int64(1) << (pairs % 64))
    seen, at = np.unique(bits, return_inverse=True)
    return np.array(["".join(str(b) for b in range(61) if m >> b & 1) for m in seen.tolist()], dtype=object)[at]


def merge(rows: pd.DataFrame, score: str = "score") -> pd.DataFrame:
    """One line per (mol, world, metric key): the best score any lane gave it, the lanes that proposed it, its rank in
    the molecule's list (1 = first). Proposals RDKit cannot read are dropped."""
    rows = rows[rows["metric_key"].notna()]
    rows = rows.sort_values(["mol", "world", score], ascending=[True, True, False], kind="stable")
    best = rows.drop_duplicates(["mol", "world", "metric_key"]).drop(columns=["lane"]).copy()
    best["lanes"] = _lanes(rows.groupby(["mol", "world", "metric_key"], sort=False))
    best["rank"] = best.groupby(["mol", "world"], sort=False).cumcount() + 1
    return best.reset_index(drop=True)


def leaks(lists: pd.DataFrame, panel: Panel) -> dict:
    """Answers that sit in a list although no lane allowed to know them proposed them, by world: must be all 0."""
    at = panel.index()
    out = {}
    for w, g in lists.groupby("world"):
        hit = np.fromiter((k in panel.answers[at[m]] for m, k in zip(g["mol"], g["metric_key"])), bool, len(g))
        ok = np.fromiter((any(int(c) in ANSWER_FROM[w] for c in str(x)) for x in g["lanes"]), bool, len(g))
        out[w] = int((hit & ~ok).sum())
    return out


def score(lists: pd.DataFrame, panel: Panel, worlds=None, top: int = TOP, eligible=None) -> dict:
    """MRR@top by world and role over every panel molecule (a molecule without a list scores 0), and the bench score:
    the worlds' MRR weighted by QUOTA (over the worlds present). eligible: {world: one flag per panel molecule}, the
    molecules that can live in that world (in world C only the ones PubChem holds); the others are left out of it."""
    at = panel.index()
    rr = {}
    head = lists[lists["rank"] <= top]
    hit = np.fromiter((k in panel.answers[at[m]] for m, k in zip(head["mol"], head["metric_key"])), bool, len(head))
    for (m, w), r in head[hit].groupby(["mol", "world"])["rank"].min().items():
        rr[(m, w)] = 1.0 / r
    worlds = list(worlds) if worlds else sorted(set(lists["world"]))
    out = {"worlds": {}, "top": top}
    for w in worlds:
        per = np.array([rr.get((m, w), 0.0) for m in panel.frame["mol"]])
        lives = np.asarray(eligible[w], bool) if eligible and w in eligible else np.ones(len(panel), bool)
        d = {}
        for role in [*sorted(set(panel.frame["role"])), "every"]:
            sel = lives & (np.ones(len(panel), bool) if role == "every" else (panel.frame["role"] == role).to_numpy())
            if sel.any():
                d[role] = {"n": int(sel.sum()), "mrr": round(float(per[sel].mean()), 4), "top1": round(float((per[sel] == 1).mean()), 4),
                           "found": round(float((per[sel] > 0).mean()), 4)}
        out["worlds"][w] = d
    for role in ("gold", "silver", "bronze", "every"):
        have = [w for w in worlds if role in out["worlds"][w]]
        if have:
            out[f"bench_{role}"] = round(sum(QUOTA[w] * out["worlds"][w][role]["mrr"] for w in have) / sum(QUOTA[w] for w in have), 4)
    out["quota_covered"] = round(sum(QUOTA[w] for w in worlds), 2)
    return out


def lines(report: dict, title: str) -> list[str]:
    """The report as log lines (each starts with ZBENCH)."""
    out = [f"ZBENCH {title}: MRR@{report['top']} / first / found in the list, by world and role"]
    for w, d in report["worlds"].items():
        cells = " | ".join(f"{role} {v['n']:>5}: {v['mrr']:.3f} {v['top1']:.3f} {v['found']:.3f}" for role, v in d.items())
        out.append(f"ZBENCH world {w} (quota {QUOTA[w]:.2f}) | {cells}")
    out.append("ZBENCH weighted over worlds " + "".join(report["worlds"]) + f" (quota covered {report['quota_covered']:.2f}): "
               + ", ".join(f"{r} {report[f'bench_{r}']:.3f}" for r in ("gold", "silver", "bronze", "every") if f"bench_{r}" in report))
    return out


def save(report: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=1) + "\n")
