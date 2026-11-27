"""Build a separate 0.492 + trained-public MIST/FRIGID notebook, with strict anchors.

The input notebook is never written. Only COMMIT_MODE is changed in existing
cell sources; the two new cells are inserted before the pipeline and after APEX.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

RUN = "BUNDLE = materialise_sources()"
APEX = "_apex_extlib_overlay()\nexcept"
FAST, SMOKE = "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'"
HERE = Path(__file__).resolve().parent
NOTE = """# CASMI26: 0.492 + public trained MIST / FRIGID

Separate experiment using public Coley-group trained checkpoints, not the
initialized public demo. The baseline supplies estimated neutral formulas.
Generation runs on the second GPU; qualifying candidates enter rank 2, while
rank 1 stays fixed. Smoke execution must demonstrate successful model loading
and generation before this notebook can finish. No leaderboard benefit is claimed.

Sources: https://github.com/coleygroup/FRIGID and https://github.com/coleygroup/MIST.
"""


def _one(cells, predicate, name):
    found = [i for i, cell in enumerate(cells)
             if cell["cell_type"] == "code" and predicate("".join(cell["source"]))]
    if len(found) != 1:
        raise ValueError(f"{name}: expected exactly one matching cell, found {len(found)}")
    return found[0]


def _cell(text, kind="code"):
    cell = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    return cell


AT_OLD = "FRIGID_PUBLIC_AT = 2\n"


def build(base, out, at=2):
    base, out = Path(base), Path(out)
    if base.resolve() == out.resolve():
        raise ValueError("The generated notebook must have a different path from the base")
    nb = copy.deepcopy(json.loads(base.read_text(encoding="utf-8")))
    cells = nb["cells"]
    if any("FRIGID_PUBLIC" in "".join(c.get("source", [])) for c in cells):
        raise ValueError("The base already contains the trained-public FRIGID experiment")
    ci = _one(cells, lambda s: FAST in s, "COMMIT_MODE")
    text = "".join(cells[ci]["source"])
    if text.count(FAST) != 1:
        raise ValueError("COMMIT_MODE occurs more than once in its cell")
    cells[ci]["source"] = text.replace(FAST, SMOKE).splitlines(True)
    run = _one(cells, lambda s: s.startswith(RUN), "pipeline run")
    apex = _one(cells, lambda s: APEX in s, "APEX overlay")
    if apex <= run:
        raise ValueError("The APEX overlay must follow the pipeline")
    launch = (HERE / "cells/frigid_public_launch.py").read_text(encoding="utf-8")
    merge = (HERE / "cells/frigid_public_merge.py").read_text(encoding="utf-8")
    if not 2 <= at <= 25 or merge.count(AT_OLD) != 1:
        raise ValueError("The insertion rank must be 2..25 and its constant must occur once in the merge cell")
    merge = merge.replace(AT_OLD, f"FRIGID_PUBLIC_AT = {at}\n")
    compile(launch, "frigid_public_launch", "exec")
    compile(merge, "frigid_public_merge", "exec")
    cells.insert(apex + 1, _cell(merge))
    cells.insert(run, _cell(launch))
    cells.insert(0, _cell(NOTE, "markdown"))
    for i, cell in enumerate(cells):
        key = f"{i}:{cell['cell_type']}:" + "".join(cell["source"])
        cell["id"] = "frpub-" + hashlib.sha256(key.encode()).hexdigest()[:16]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return dict(cells=len(cells), smoke=True, launch_before=run, merge_after=apex, at=at)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="experiments/kaggle/nb/base_0492.ipynb")
    ap.add_argument("--out", default="experiments/kaggle/nb/base_0492_frigid_public.ipynb")
    ap.add_argument("--at", type=int, default=2, help="the rank the candidate takes (3: ranks 1 and 2 stay fixed)")
    args = ap.parse_args()
    print(args.out, json.dumps(build(args.base, args.out, args.at)))


if __name__ == "__main__":
    main()
