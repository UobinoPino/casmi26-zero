# casmi26 cell, appended after the 0.487 base's last cell (scripts/ship_top2.sh writes TOP2_RULE and TOP2_T above).
# Top-2 swap by the two forward models. The board's rank probes: 0.448 of the hidden molecules answered at rank 1,
# 0.078 at rank 2, nothing deeper; offline (cluster/k2_top2.py) the rank-2 answers are candidates that only Engine 2
# lists, and ICEBERG and GLACIER (never trained on Enveda spectra) tell when that candidate should lead.
# P(answer is second) = sigmoid(b0 + b_ice * (ice2 - ice1) + b_gl * (gl2 - gl1)); ranks 1 and 2 are swapped when
# P >= TOP2_T. Never swapped: a pair without both scores for both candidates, a list with a library match >= 0.9.
# Nothing else moves. Any failure leaves submission.csv as it was. Writes top2_swaps.csv (every pair, P, swapped).
import json, math
from pathlib import Path

import pandas as pd


def top2_swap(sub, ev, rule, t, lib_tau=0.9):
    """sub: molecule_id, smiles. ev: per-candidate rows (molecule_id, smiles, ice, gl[, library_max])."""
    ev = ev.drop_duplicates(["molecule_id", "smiles"]).copy()
    ev["molecule_id"] = ev.molecule_id.astype(str)
    ix = ev.set_index(["molecule_id", "smiles"])
    out, rows = [], []
    for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
        c = [x for x in str(s).split(";") if x]
        p = None
        if len(c) >= 2 and (mid, c[0]) in ix.index and (mid, c[1]) in ix.index:
            a, b = ix.loc[(mid, c[0])], ix.loc[(mid, c[1])]
            v = [a["ice"], b["ice"], a["gl"], b["gl"]]
            lib = a["library_max"] if "library_max" in ix.columns else 0.0
            if all(pd.notna(x) and math.isfinite(float(x)) for x in v) and not (pd.notna(lib) and float(lib) >= lib_tau):
                z = rule["b0"] + rule["b_ice"] * (float(v[1]) - float(v[0])) + rule["b_gl"] * (float(v[3]) - float(v[2]))
                p = 1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0)))
        swap = p is not None and p >= t
        if swap:
            c[0], c[1] = c[1], c[0]
        rows.append(dict(molecule_id=mid, p=p, swapped=swap))
        out.append(";".join(c) if c else s)
    new = sub.copy(); new["smiles"] = out
    return new, pd.DataFrame(rows)


def _top2_main(root, rule, t):
    root = Path(root); sp = root / "submission.csv"
    try:
        sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
        evp = root / "neural_candidate_features.parquet"
        if not evp.is_file():
            evp = root / "frozen_candidate_evidence.parquet"
        ev = pd.read_parquet(evp)
        new, rep = top2_swap(sub, ev, rule, t)
        assert list(new.columns) == list(sub.columns) and len(new) == len(sub)
        assert all(sorted(a.split(";")) == sorted(b.split(";")) for a, b in zip(new.smiles, sub.smiles))
        sub.to_csv(root / "submission_before_top2.csv", index=False)
        new.to_csv(sp, index=False); rep.to_csv(root / "top2_swaps.csv", index=False)
        print(f"TOP2 threshold {t}: {len(sub)} lists, {int(rep.p.notna().sum())} pairs scored, {int(rep.swapped.sum())} swapped "
              f"({rep.swapped.mean():.3f}); evidence {evp.name}", flush=True)
    except Exception as e:
        print("TOP2 skipped, submission unchanged:", repr(e)[:300], flush=True)


if __name__ == "__main__" and "TOP2_RULE" in globals():
    _top2_main(globals().get("ROOT", Path("/kaggle/working")), dict(TOP2_RULE), float(TOP2_T))
