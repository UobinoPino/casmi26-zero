"""Phase 3: the PubChem gate.

Adding PubChem to the candidate list costs more than it wins (a naive union took local C2 from
0.63 to 0.36; the PubChem-only probe is worth 0.044 on the leaderboard in total). The gate keeps
our list exactly as it is and lets PubChem-only candidates in only where our evidence is weak:

  * no library match at or above gate_lib (a confident class-1 identification stays untouched),
  * and the best PubChem-only candidate fits the fingerprint model's prediction better than every
    tier-0 candidate of ours: (best PubChem f.z - best own f.z) / 80 > gate_delta.

Then the best PubChem-only candidates (their own evidence pass, ordered by gate_order) take the
1-based list positions gate_slots, e.g. "2,4,6"; everything of ours moves down one place per
insertion above it.

`casmi26-validate --pubchem-gate pubchem_smiles.parquet` records, per molecule, what the gate
needs (best library match, f.z gap, the answer's rank in our list and among the PubChem-only
candidates); `report` then replays every gate setting on those records and converts the class
changes into an expected leaderboard change. Class C3P simulates an answer that only PubChem lists
(removed from COCONUT, present among the PubChem-only candidates): the gate's gain. C1 and C2 are
its cost.

    uv run casmi26-gate experiments/validate/<run>.csv
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

FP_SCALE = 80.0  # f.z units per gate_delta unit (the scale of the ranker's g_fp_gap12)
ORDERS = ("ranker", "linear", "fp")
# leaderboard value of one unit of MRR per class: C1 and COCONUT-reachable C2 from the earlier
# calibration; C3P from the PubChem-only probe (0.044) divided by our local MRR on those answers
SHARES = {"C1": 0.16, "C2": 0.30}
PROBE_PUBCHEM = 0.044


def parse_slots(slots: str) -> list[int]:
    out = sorted({int(x) for x in str(slots).replace(" ", "").split(",") if x})
    if not out or out[0] < 1:
        raise ValueError(f"gate_slots must be 1-based positions, not {slots!r}")
    return out


def insert_rows(table: pd.DataFrame, rows: pd.DataFrame, slots: list[int]) -> pd.DataFrame:
    """`table` with `rows` (in order) at the 1-based positions `slots` of the result (past the
    end: appended)."""
    n_b, n_e = len(table), min(len(rows), len(slots))
    if n_e == 0:
        return table
    base = table.reset_index(drop=True)
    extra = rows.head(n_e).reset_index(drop=True).reindex(columns=base.columns)
    where = [min(s - 1, n_b + k) for k, s in enumerate(slots[:n_e])]
    mask = np.zeros(n_b + n_e, bool)
    mask[where] = True
    final = np.empty(n_b + n_e, np.int64)
    final[mask] = n_b + np.arange(n_e)
    final[~mask] = np.arange(n_b)
    out = pd.concat([base, extra], ignore_index=True).iloc[final].reset_index(drop=True)
    out.attrs.update(table.attrs)
    return out


def _known(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def final_rank(base_rank, pc_rank, n_pc: int, slots: list[int], is_open: bool) -> float:
    """1-based rank of the answer after the gate (nan: not listed). base_rank: in our list;
    pc_rank: among the PubChem-only candidates in gate order; n_pc: how many there are."""
    if not is_open:
        return base_rank
    used = slots[: max(0, min(int(n_pc), len(slots)))]
    if _known(pc_rank) and pc_rank <= len(used):
        return float(used[int(pc_rank) - 1])
    if not _known(base_rank):
        return np.nan
    pos = float(base_rank)
    for s in used:  # ascending: each insertion at or above the answer pushes it down one place
        if s <= pos:
            pos += 1
    return pos


SOURCES = {  # column prefix in validation records -> AnalogParams prefix, constant, kernel
    "gate": ("gate", "GATE_SET", "kaggle/submit-fusion-gate"),
    "dn": ("denovo", "DENOVO_SET", "kaggle/submit-fusion-denovo"),
}


def _col_n(prefix: str) -> str:
    return "gate_n_pc" if prefix == "gate" else f"{prefix}_n"


def replay(frame: pd.DataFrame, lib: float, delta: float, slots: list[int], order: str,
           k: int = 25, prefix: str = "gate") -> pd.Series:  # fmt: skip
    """Reciprocal rank per record under one insertion setting."""
    col, n_col = f"{prefix}_rank_{order}", _col_n(prefix)
    is_open = (frame[f"{prefix}_lib_max"] < lib) & (frame[f"{prefix}_gap"] > delta) & (
        frame[n_col] > 0)
    ranks = [
        final_rank(b, p, n, slots, o)
        for b, p, n, o in zip(frame["rank"], frame[col], frame[n_col], is_open)
    ]
    r = np.asarray(ranks, np.float64)
    return pd.Series(np.where(np.isfinite(r) & (r <= k), 1.0 / np.where(np.isfinite(r), r, 1), 0.0),
                     index=frame.index)  # fmt: skip


GRID = {
    "lib": (0.3, 0.5, 0.7, 0.8, 1.01),
    "delta": (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
    "slots": ("1", "2", "3", "2,4", "3,6", "2,4,6", "5,10", "10,15,20", "8,16", "15,20,25",
              "20,25", "25"),
}


def report(frame: pd.DataFrame, probe: float = PROBE_PUBCHEM, log=print, top: int = 12,
           prefix: str = "gate", gain_class: str = "C3P", gain_share: float | None = None
           ) -> dict:  # fmt: skip
    """Replay the insertion grid on validation records; the best setting by expected leaderboard
    change: C1 and C2 at the calibrated shares; the gain class (C3P: PubChem-only answers, at the
    probe / our local MRR of the PubChem-only list; C3: generated answers, at gain_share)."""
    n_col = _col_n(prefix)
    need = {f"{prefix}_lib_max", f"{prefix}_gap", n_col}
    if not need <= set(frame.columns):
        flag = "--pubchem-gate" if prefix == "gate" else "--denovo"
        raise SystemExit(f"no {prefix} columns: run casmi26-validate with {flag}")
    frame = frame[frame["class"].isin(["C1", "C2", gain_class])].copy()
    frame[f"{prefix}_gap"] = frame[f"{prefix}_gap"].astype(float).fillna(-np.inf)
    frame[n_col] = frame[n_col].fillna(0)
    orders = [o for o in ORDERS
              if f"{prefix}_rank_{o}" in frame and frame[f"{prefix}_rank_{o}"].notna().any()]  # fmt: skip
    if gain_class in set(frame["class"]):
        gain = frame[frame["class"] == gain_class]
        # what the extra list alone scores on those answers (for C3P: the probe's local twin)
        alone = {o: float(np.mean(np.where(gain[f"{prefix}_rank_{o}"] <= 25,
                                           1.0 / gain[f"{prefix}_rank_{o}"].fillna(1e9), 0.0)))
                 for o in orders}  # fmt: skip
        listed = f"{prefix}_answer_listed"
        if listed in gain:
            log(f"{gain_class}: answer among the candidates in {gain[listed].mean():.1%} of "
                f"{len(gain)} molecules")  # fmt: skip
    else:
        alone = {}
    shares = dict(SHARES)
    ref_order = "ranker" if "ranker" in alone else (orders[0] if orders else None)
    if gain_share is not None:
        shares[gain_class] = gain_share
    elif ref_order and alone.get(ref_order, 0) > 0:
        shares[gain_class] = probe / alone[ref_order]
    base = frame.groupby("class")["rr"].mean().to_dict()
    log("our list alone: " + "  ".join(f"{c} {v:.3f}" for c, v in sorted(base.items()))
        + f"  | the {prefix} list alone on {gain_class}: "
        + "  ".join(f"{o} {v:.3f}" for o, v in alone.items()))  # fmt: skip
    log(f"leaderboard value per unit of MRR: {shares}")
    rows = []
    for lib, delta, slots, order in itertools.product(GRID["lib"], GRID["delta"], GRID["slots"],
                                                      orders):  # fmt: skip
        rr = replay(frame, lib, delta, parse_slots(slots), order, prefix=prefix)
        mrr = rr.groupby(frame["class"]).mean().to_dict()
        opened = (frame[f"{prefix}_lib_max"] < lib) & (frame[f"{prefix}_gap"] > delta) & (
            frame[n_col] > 0)
        change = sum(shares.get(c, 0.0) * (mrr[c] - base[c]) for c in mrr)
        rows.append({"lib": lib, "delta": delta, "slots": slots, "order": order,
                     "change": change, **{f"mrr_{c}": v for c, v in mrr.items()},
                     **{f"open_{c}": float(opened[frame["class"] == c].mean()) for c in mrr}})  # fmt: skip
    table = pd.DataFrame(rows).sort_values("change", ascending=False)
    classes = sorted(base)
    print(f"\n{'lib':>5}{'delta':>7}{'slots':>10}{'order':>8}{'LB change':>11}"
          + "".join(f"{'MRR ' + c:>10}" for c in classes)
          + "".join(f"{'open ' + c:>9}" for c in classes))  # fmt: skip
    for r in table.head(top).itertuples():
        d = r._asdict()
        print(f"{r.lib:>5.2f}{r.delta:>7.2f}{r.slots:>10}{r.order:>8}"
              f"{r.change:>+11.4f}" + "".join(f"{d['mrr_' + c]:>10.3f}" for c in classes)
              + "".join(f"{d['open_' + c]:>9.0%}" for c in classes))  # fmt: skip
    best = table.iloc[0].to_dict() if len(table) else {}
    worth = bool(best) and best["change"] >= 0.002
    if best:
        param, const, kernel = SOURCES[prefix]
        sets = [f"{param}_lib={best['lib']}", f"{param}_delta={best['delta']}",
                f"{param}_slots={best['slots']}", f"{param}_order={best['order']}"]  # fmt: skip
        print("\nVERDICT: " + (f"expected leaderboard change {best['change']:+.4f}: put\n  "
                                f"{const} = {sets}\nin scripts/make_kernels.py, run it, push "
                                f"{kernel}" if worth else
                                f"no reliable gain: skip the {prefix} submission"))  # fmt: skip
    return {"base": base, "alone": alone, "shares": shares, "best": best, "worth": worth,
            "grid": table.head(50).to_dict("records")}  # fmt: skip


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Replay PubChem gate settings on a validation run")
    parser.add_argument("results", type=Path, help="experiments/validate/<run>.csv")
    parser.add_argument("--probe", type=float, default=PROBE_PUBCHEM,
                        help="leaderboard score of the PubChem-only probe")  # fmt: skip
    args = parser.parse_args(argv)
    return report(pd.read_csv(args.results), args.probe)


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
