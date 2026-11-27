"""Recall of every candidate list a finished offline run left (the engines' own lists, the PubChem channel, the stage
lists, the final submission) and of their union: the share of molecules whose answer is in the list at all, in its
first 25 / 50 / 100, per case (c2e, c2, c2pe, c2p) and role. Membership is a fact about sets: no model's taste and no
leak can inflate it. This is today's candidate recall, the number the new generators have to raise.
    uv run python cluster/k3_recall.py RUN_DIR [RUN_DIR ...] [--out recall.csv]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from casmi26 import kagglenb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    parts = []
    for r in map(Path, a.runs):
        if not (r / "truth.csv").is_file():
            continue
        s = kagglenb.score(r, r / "truth.csv", depth=10 ** 6)
        if s.empty:
            continue
        m = re.search(r"-(c[12][pe]*)-f", r.name)
        s["case"] = m.group(1) if m else "?"
        parts.append(s)
    d = pd.concat(parts, ignore_index=True)
    d["key"] = d.case + "|" + d.molecule_id.astype(str)
    union = d.groupby(["case", "role", "key"])["rank"].apply(lambda x: x.notna().any()).reset_index(name="hit")
    rows = []
    for (case, role, name), g in d.groupby(["case", "role", "list"]):
        rows.append(dict(case=case, role=role, list=name, molecules=len(g), at25=(g["rank"] <= 25).mean(), at50=(g["rank"] <= 50).mean(),
                         at100=(g["rank"] <= 100).mean(), anywhere=g["rank"].notna().mean(), mean_len=g.list_len.mean()))
    for (case, role), g in union.groupby(["case", "role"]):
        rows.append(dict(case=case, role=role, list="UNION of all lists", molecules=len(g), anywhere=g.hit.mean()))
    t = pd.DataFrame(rows).round(3)
    keep = t.list.str.contains("UNION|^submission$|baseline0465|stage_|eng_lists|pc_lists")
    print(t[keep].sort_values(["case", "role", "anywhere"], ascending=[True, True, False]).to_string(index=False))
    if a.out:
        t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
