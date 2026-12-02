"""Several runs of the rankers side by side: the same candidates, the same folds, one thing changed.

cluster/zero_rank.sh with ZRANK_SIMS builds one table per choice of simulators and runs casmi26.zero.rank on each, every
run in a folder of its own under ROOT. This module reads their rank.json and prints, for each, what the list would
score on the board if the worlds' shares are right, next to the first one named (the reference): the list of the
rankers, the same without each group of columns the table holds beyond today's (so the worth of the columns that come
free with a simulator is on the page), and with lane 4 when the tables hold the derivatives.

    python -m casmi26.zero.variants --root ROOT --names base wide base-base_s1 [--out FILE]
The log lines start with ZVAR. Nothing is fitted here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MAIN = "ranker K and P"
LISTS = (MAIN, "ranker without sim2", "ranker without sdis", "ranker without sim", "ranker without judge", "ranker without gen",
         "lane 4 by its ranker")
SHORT = {MAIN: "the rankers", "ranker without sim2": "without the simulator's extra columns", "ranker without sdis": "without the simulators' disagreement",
         "ranker without sim": "without the simulator", "ranker without judge": "without the judge", "ranker without gen": "without what the generator wrote",
         "lane 4 by its ranker": "with lane 4"}
ROLES = ("gold", "every")


def read(root, names) -> dict:
    """{name: the variants of its rank.json} for the runs that finished; a run without a rank.json is left out."""
    out = {}
    for name in names:
        path = Path(root) / name / "rank.json"
        if path.exists():
            out[name] = json.loads(path.read_text())["variants"]
    return out


def compare(runs: dict) -> dict:
    """For every run and every list it has: the board's score by role, the worlds of gold, and the difference from the
    reference (the first run) on the same list."""
    names = list(runs)
    if not names:
        return {"reference": None, "runs": {}}
    ref = runs[names[0]]
    out = {"reference": names[0], "runs": {}}
    for name in names:
        rows = {}
        for which in LISTS:
            r = runs[name].get(which)
            if not r:
                continue
            board = {role: r["board"].get(role) for role in ROLES if r["board"].get(role) is not None}
            base = ref.get(which) or ref.get(MAIN) or {}
            rows[which] = {"board": board,
                           "against": {role: round(v - base["board"][role], 4) for role, v in board.items() if base.get("board", {}).get(role) is not None},
                           "gold": {w: d["gold"]["mrr"] for w, d in r["worlds"].items() if "gold" in d},
                           "every": {w: d["every"]["mrr"] for w, d in r["worlds"].items() if "every" in d}}
        out["runs"][name] = rows
    return out


def lines(res: dict, missing=()) -> list[str]:
    if not res["runs"]:
        return ["ZVAR no run of the rankers to compare" + (f" (not finished: {', '.join(missing)})" if missing else "")]
    out = [f"ZVAR the same candidates and folds, the simulators or the judge changed; on the board if the worlds' shares are right, as gold | every, and in "
           f"brackets the difference from {res['reference']} on the same list"]
    for name, rows in res["runs"].items():
        for which, d in rows.items():
            cells = []
            for role in ROLES:
                if role not in d["board"]:
                    continue
                diff = d["against"].get(role)
                cells.append(f"{d['board'][role]:.4f}" + ("" if name == res["reference"] or diff is None else f" ({diff:+.4f})"))
            worlds = " ".join(f"{w} {v:.3f}" for w, v in d["gold"].items())
            out.append(f"ZVAR {name:24} | {SHORT[which]:38} | " + " | ".join(cells) + f" | gold by world: {worlds}")
    best = max(((rows[MAIN]["board"].get("gold", 0.0), name) for name, rows in res["runs"].items() if MAIN in rows), default=None)
    if best:
        out.append(f"ZVAR the highest on gold, by the rankers' list: {best[1]} ({best[0]:.4f}); the plan keeps a change that adds at least 0.003 on "
                   f"every and 0.005 on gold")
    if missing:
        out.append(f"ZVAR not finished, left out: {', '.join(missing)}")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--names", nargs="+", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs = read(a.root, a.names)
    res = compare(runs)
    missing = [n for n in a.names if n not in runs]
    if a.out:
        Path(a.out).write_text(json.dumps({**res, "missing": missing}, indent=1) + "\n")
    for line in lines(res, missing):
        print(line, flush=True)


if __name__ == "__main__":
    cli()
