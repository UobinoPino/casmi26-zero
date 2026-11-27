#!/usr/bin/env python3
"""The public NPF step on our 0.509 base.

Two edits of a copy of experiments/kaggle/nb/base_0509s.ipynb. Both come from kozykappa's public notebook
"casmi 0509 vt plus npf c1 125" (kozykappa/casmi-0509-vt-plus-npf-c1-125), which differs from the public 0.509
notebook in exactly these two places:

  1. NPF, scripts/cells/npf_prior.py (kozykappa's cell, byte for byte): a prior on the natural-product FAMILY
     (alkaloids, terpenoids, shikimates and phenylpropanoids, ...). The family mix of the 250 enveda-np-examples
     answers is compared with the mix of the whole natural-product table; ranks 2-25 are re-ordered by
     -1.5 ln(rank) + 0.35 * family score. Rank 1 never moves. The cell goes after NPX and before E180X, so the tier's
     inserts are not re-ordered. Gate: >= 100 examples with a known family, family-model accuracy >= 0.6, a mix that
     is not flat; otherwise, and on any error, the answer file keeps its bytes.
  2. the virtual tier's rank-1 margin, VT_RULE['c1'], 1.5 -> 1.25: a derivative takes rank 1 with a smaller margin.

--npf 0 or --c1 1.5 leaves one of them out, so that each can be scored alone against 0.509.
--against FILE.ipynb compares the cells from NPX to the tier with a pulled copy of the public notebook.

  uv run python scripts/nb_npf.py --base experiments/kaggle/nb/base_0509s.ipynb --out /tmp/npf.ipynb
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPF_CELL = HERE / "cells" / "npf_prior.py"
NPF_MD5 = "801966fb75b9065720ca121267357a24"          # kozykappa's cell as published on 2026-11-25
TIER_MD5_C125 = "60a09375fae1943606d6615fa79184fc"    # the tier cell of the same notebook (c1 1.25)
NPX_START = "# ===== ours: NPX"
NPF_START = "# ===== ours: NPF"
E180X_START = "# ===== Ours: E180X"
TIER_START = "# ===== VIRTUAL NATURAL-PRODUCT TIER"
RULE_BASE = ("VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', "
             "'fill': [3, 8], 'cmp1': True}\n")
RULE_C125 = ("VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.25,  # c1 1.5 -> 1.25: rank-1 inserts need a smaller margin\n"
             "            'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}\n")
NPF_MD = """## NPF: natural-product family prior (kozykappa's public cell)

The next cell is kozykappa's NPF cell, byte for byte, from the public notebook
[casmi 0509 vt plus npf c1 125](https://www.kaggle.com/code/kozykappa/casmi-0509-vt-plus-npf-c1-125). It re-orders ranks
2-25 by how common each natural-product family (alkaloids, phenylpropanoids, terpenoids, ...) is among the 250
enveda-np-examples answers, compared with the whole natural-product table. Rank 1 never moves. It runs after NPX and
before E180X and the virtual tier, so the tier's inserts are not re-ordered. It is gated (at least 100 examples with a
known family, family-model accuracy of 0.6 or more, a family mix that is not flat) and it fails closed.
"""


def src(cell):
    return "".join(cell["source"])


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def find(cells, start):
    return [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(c).startswith(start)]


def rule_for(c1):
    """The VT_RULE line(s) for a rank-1 margin: the public notebook's own two lines at 1.25."""
    if abs(c1 - 1.25) < 1e-12:
        return RULE_C125
    return RULE_BASE.replace("'c1': 1.5,", "'c1': %r," % float(c1))


def build(nb, npf=True, c1=1.25):
    cells = nb["cells"]
    info = {}
    npx, ex, tier = find(cells, NPX_START), find(cells, E180X_START), find(cells, TIER_START)
    assert len(npx) == 1 and len(ex) == 1 and len(tier) == 1, f"expected one NPX, E180X and tier cell: {npx} {ex} {tier}"
    assert ex[0] == npx[0] + 1, f"E180X (cell {ex[0]}) does not follow NPX (cell {npx[0]}): not the 0.509 base"
    assert tier[0] == len(cells) - 1, "the tier cell is not the last one"
    assert not find(cells, NPF_START), "this notebook already has an NPF cell"
    assert "def npx_featurizer(" in src(cells[npx[0]]), "the NPX cell does not define npx_featurizer, which NPF calls"

    if abs(c1 - 1.5) > 1e-12:
        t = src(cells[tier[0]])
        assert t.count(RULE_BASE) == 1, "the tier cell's VT_RULE line is not the published one (c1 1.5)"
        t = t.replace(RULE_BASE, rule_for(c1))
        scope = {}
        exec(rule_for(c1), scope)                                           # the dict the cell will hold
        want = dict(mode="score", c=1.0, c1=float(c1), pmin=1, kmax=10, strat="notrestpos", fill=[3, 8], cmp1=True)
        assert scope["VT_RULE"] == want, scope["VT_RULE"]
        cells[tier[0]]["source"] = t.splitlines(True)
        info["tier_c1"] = float(c1)
        info["tier_cell_is_public_c125"] = md5(t) == TIER_MD5_C125
    else:
        info["tier_c1"] = 1.5

    if npf:
        code = NPF_CELL.read_text(encoding="utf-8")
        assert md5(code) == NPF_MD5, f"{NPF_CELL} is not the published NPF cell (md5 {md5(code)})"
        assert code.startswith(NPF_START), "scripts/cells/npf_prior.py does not start like the NPF cell"
        cells[ex[0]:ex[0]] = [
            {"cell_type": "markdown", "id": "npf-prior-md", "metadata": {}, "source": NPF_MD.splitlines(True)},
            {"cell_type": "code", "id": "npf-prior", "metadata": {}, "outputs": [], "execution_count": None,
             "source": code.splitlines(True)},
        ]
        info["npf_cell"] = ex[0] + 1
        order = [src(c) for c in cells[npx[0]:] if c["cell_type"] == "code"]
        starts = (NPX_START, NPF_START, E180X_START, TIER_START)
        assert len(order) == 4 and all(o.startswith(s) for o, s in zip(order, starts)), [o[:24] for o in order]
    ids = [c.get("id") for c in cells if c.get("id")]
    assert len(ids) == len(set(ids)), "duplicate cell ids"
    info["cells"] = len(cells)
    return nb, info


def against(nb, other_path):
    """Compare the code cells from NPX to the tier with a pulled copy of the public notebook."""
    other = json.load(open(other_path, encoding="utf-8"))["cells"]
    out = {}
    for name, start in (("NPX", NPX_START), ("NPF", NPF_START), ("E180X", E180X_START), ("tier", TIER_START)):
        a, b = find(nb["cells"], start), find(other, start)
        out[name] = bool(a and b and src(nb["cells"][a[0]]) == src(other[b[0]]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="experiments/kaggle/nb/base_0509s.ipynb")
    p.add_argument("--out", required=True)
    p.add_argument("--npf", type=int, default=1, choices=(0, 1))
    p.add_argument("--c1", type=float, default=1.25)
    p.add_argument("--against", default="", help="a pulled copy of the public NPF notebook to compare with")
    a = p.parse_args()
    assert a.npf or abs(a.c1 - 1.5) > 1e-12, "--npf 0 with --c1 1.5 is the base itself"
    assert 0.5 <= a.c1 <= 3.0, f"--c1 {a.c1}: a margin between 0.5 and 3 is expected"
    nb = json.load(open(a.base, encoding="utf-8"))
    base_code = [src(c) for c in nb["cells"] if c["cell_type"] == "code"]
    nb, info = build(nb, npf=bool(a.npf), c1=a.c1)
    new_code = [src(c) for c in nb["cells"] if c["cell_type"] == "code"]
    kept = [s for s in new_code if s in base_code]
    info["code_cells_unchanged"] = f"{len(kept)} of {len(base_code)}"
    assert len(kept) == len(base_code) - (0 if abs(a.c1 - 1.5) < 1e-12 else 1), "more than the tier cell changed"
    if a.against:
        info["same_as_public"] = against(nb, a.against)
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    size = os.path.getsize(a.out)
    info["bytes"] = size
    assert size < 1_000_000, f"{size:,} bytes: over Kaggle's 1 MB source limit"
    json.load(open(a.out, encoding="utf-8"))
    print("NPF notebook", json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
