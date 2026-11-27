"""The 0.492 notebook + heliosli's FRIGID + E1 cells (from the 0.495 public demo), nothing else changed:
  - his launcher (FRIGID + E1 on the second T4, in the background, from the pipeline's rank-1 formulas) goes right
    before the run cell (`BUNDLE = materialise_sources()`), with one guard added: two GPUs or it does not start;
  - his merge (FRIGID's first structure to rank 2 when its similarity to the predicted fingerprint is >= 0.7 and it
    has <= 30 heavy atoms; rank 1 never changes) goes right after the 0.492's last answer-changing cell (APEX);
  - the commit run becomes the smoke run (12 visible molecules) so the FRIGID log shows it working before the
    submission (--fast keeps the 0.492's fast commit), and FRIGID gets 0.75 h of it instead of 0.4 h. The scoring
    rerun is the same either way (8.2 h deadline, as his).
Every anchor must occur exactly once, so a changed notebook fails here instead of on Kaggle.
    python scripts/nb_frigid.py --base experiments/kaggle/nb/base_0492.ipynb --helios <0.495 demo .ipynb> --out NB [--fast]
"""
import argparse
import json
from pathlib import Path

LAUNCH = "# ===== heliosli: FRIGID + E1 on the second T4"
MERGE = "# ===== heliosli: merge the FRIGID + E1 candidates"
RUN = "BUNDLE = materialise_sources()"
APEX = "_apex_extlib_overlay()\nexcept"
GUARD_OLD = "try:\n    _src = next("
GUARD_NEW = ("try:\n    assert len(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip().splitlines()) >= 2, \\\n"
             "        'one GPU only: FRIGID needs the second T4'\n    _src = next(")
DL_OLD, DL_NEW = "(8.2 if IS_RERUN else 0.4)", "(8.2 if IS_RERUN else 0.75)"
FAST, SMOKE = "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'"
NOTE = ("# CASMI26 · the 0.492 notebook + FRIGID / E1 (heliosli's two cells from the 0.495 public demo)\n\n"
        "Only change against the 0.492: FRIGID + E1 run on the second T4 in the background from the pipeline's rank-1 "
        "formulas, and at the end FRIGID's first structure goes to rank 2 when its similarity to the predicted "
        "fingerprint is >= 0.7 and it has <= 30 heavy atoms (rank 1 never changes). Credit: heliosli "
        "(casmi26-0.495-public demo, dataset heliosli/casmi26-frigid-e1); FRIGID: Coley group (Apache 2.0).")


def src(c):
    return "".join(c["source"])


def one(cells, pred, what):
    idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(src(c))]
    assert len(idx) == 1, f"{what}: {len(idx)} cells match"
    return idx[0]


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": text.splitlines(True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--helios", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    nb = json.loads(Path(a.base).read_text(encoding="utf-8"))
    hc = json.loads(Path(a.helios).read_text(encoding="utf-8"))["cells"]
    launch = src(hc[one(hc, lambda s: s.startswith(LAUNCH), "heliosli launcher")])
    merge = src(hc[one(hc, lambda s: s.startswith(MERGE), "heliosli merge")])
    assert launch.count(GUARD_OLD) == 1, "launcher: the try line moved"
    launch = launch.replace(GUARD_OLD, GUARD_NEW)
    assert launch.count(DL_OLD) == 1, "launcher: the deadline line moved"
    launch = launch.replace(DL_OLD, DL_NEW)          # the smoke run: time for FRIGID after the pipeline's export
    cells = nb["cells"]
    assert not any(LAUNCH in src(c) for c in cells), "the base already has the FRIGID cells"
    if not a.fast:
        k = one(cells, lambda s: FAST in s, "COMMIT_MODE")
        s = src(cells[k]); assert s.count(FAST) == 1
        cells[k]["source"] = s.replace(FAST, SMOKE).splitlines(True)
    r = one(cells, lambda s: s.startswith(RUN), "run cell")
    x = one(cells, lambda s: APEX in s, "APEX cell")
    assert x > r
    cells.insert(x + 1, code_cell(merge))
    cells.insert(r, code_cell(launch))
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": NOTE.splitlines(True)})
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: launcher before cell {r} (run), merge after cell {x} (APEX), commit {'fast' if a.fast else 'smoke'}; "
          f"{len(cells)} cells")


if __name__ == "__main__":
    main()
