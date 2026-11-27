"""Calibrate the offline harness against the leaderboard (the plan's Gate 1).

Each offline test stands for one kind of hidden-test molecule ("case"), for example
  lib  gold:c1        public spectra elsewhere (Engine 1's library finds them)
  db   gold+silver:c2 in Engine 1's database, no spectrum anywhere
  pc   silver:c2p     in PubChem only
and molecules found nowhere count 0 for every list. A leaderboard score of list j is modelled as
    LB_j = sum_c w_c * MRR_c(j),    w_c >= 0,  sum_c w_c <= 1  (the rest: found nowhere)
where MRR_c(j) is list j's offline MRR@25 on case c, read from that run's scores.csv (E006's final
list, its merge-grid variants, its channel lists...). The leaderboard file names the lists that
were also submitted (calibration/leaderboard.csv: list, lb, note). The fit gives the test's class
mix; leave-one-out predictions say whether the calibrated score predicts a submission it did not
see, and the rank agreement whether it orders them the way the board did. Lists the leaderboard
never saw get a calibrated score too, which is the offline metric every later change is judged on.

    uv run python -m casmi26.calibrate --case lib=RUN --case db=RUN --case pc=RUN[:silver] \\
        [--leaderboard calibration/leaderboard.csv] [--lists submission stage_base_tail ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sliced(sc: pd.DataFrame, name: str) -> pd.Series | None:
    """A board probe that submitted only ranks A-B of a list ("LIST@A-B", e.g. stage_pubchem@26-50):
    per molecule, the reciprocal rank the answer gets when that slice is the whole list."""
    base, _, rng = name.partition("@")
    a, _, b = rng.partition("-")
    if not (a.isdigit() and b.isdigit()):
        return None
    a, b = int(a), int(b)
    d = sc[sc["list"] == base]
    pos = d["rank"] - a + 1
    rr = np.where(d["rank"].between(a, b) & (pos <= 25), 1.0 / pos.where(pos > 0, 1), 0.0)
    return pd.Series(rr, index=d.index)


def offline(cases: dict[str, str], derived=()) -> pd.DataFrame:
    """MRR@25 per list (rows) and case (columns). A case is RUN[+RUN...][:role[,role]] (several runs,
    e.g. one per splitK fold, pooled molecule by molecule). `derived` adds sliced lists (LIST@A-B)."""
    cols = {}
    for name, spec in cases.items():
        run, _, roles = str(spec).partition(":")
        sc = pd.concat([pd.read_csv(Path(r) / "scores.csv") for r in run.split("+")], ignore_index=True)
        if roles:
            sc = sc[sc["role"].isin(roles.split(","))]
        col = sc.groupby("list")["rr"].mean()
        for dname in derived:
            rr = sliced(sc, dname)
            if rr is not None and len(rr):
                col[dname] = float(rr.mean())
        cols[name] = col
    return pd.DataFrame(cols)


def fit(M: np.ndarray, y: np.ndarray, fixed: dict[int, float] | None = None) -> np.ndarray:
    """w >= 0, sum(w) <= 1 minimising ||M w - y||^2 (M: lists x cases); `fixed` {column: weight}
    pins some shares (e.g. the library-hit share a probe measured) and fits the rest."""
    from scipy.optimize import minimize

    fixed = fixed or {}
    k = M.shape[1]
    free = [j for j in range(k) if j not in fixed]
    wf = np.zeros(k)
    for j, v in fixed.items():
        wf[j] = v
    r = y - M @ wf
    room = 1.0 - wf.sum()
    w = wf.copy()
    if free:
        Mf = M[:, free]
        res = minimize(lambda v: float(((Mf @ v - r) ** 2).sum()), np.full(len(free), 0.5 * room / len(free)),
                       method="SLSQP", bounds=[(0.0, 1.0)] * len(free),
                       constraints=[{"type": "ineq", "fun": lambda v: room - v.sum()}],
                       options={"ftol": 1e-12, "maxiter": 500})
        w[free] = np.clip(res.x, 0.0, 1.0)
    return w


def calibrate(cases: dict[str, str], leaderboard, lists=(), fixed: dict[str, float] | None = None) -> dict:
    lb0 = pd.read_csv(leaderboard, dtype={"list": str, "lb": str})
    off = offline(cases, [x for x in list(lb0["list"]) + list(lists) if "@" in str(x)])
    fx = {list(off.columns).index(k): float(v) for k, v in (fixed or {}).items()}
    lb = pd.read_csv(leaderboard, dtype={"list": str, "lb": str})
    val = pd.to_numeric(lb["lb"], errors="coerce")
    bad = lb.loc[val.isna(), "list"].tolist()
    if bad:
        raise ValueError(f"leaderboard rows without a numeric score (placeholders?): {bad}")
    dup = lb.loc[lb["list"].duplicated(), "list"].tolist()
    if dup:
        raise ValueError(f"leaderboard lists given twice: {dup}")
    lb["lb"] = val
    miss = [x for x in lb["list"] if x not in off.index]
    if miss:
        raise KeyError(f"leaderboard lists without offline scores: {miss}")
    off = off.fillna(0.0)
    M, y = off.loc[lb["list"]].to_numpy(), lb["lb"].to_numpy(float)
    w = fit(M, y, fx)
    t = lb[["list", "lb"]].copy()
    t["calibrated"] = M @ w
    loo = []
    for i in range(len(y)):                       # each point predicted by a fit that never saw it
        keep = np.arange(len(y)) != i
        loo.append(float(M[i] @ fit(M[keep], y[keep], fx)) if keep.sum() >= 2 else np.nan)
    t["leave_one_out"] = loo
    t["error"] = t["leave_one_out"] - t["lb"]
    for c in off.columns:
        t[f"offline_{c}"] = off.loc[lb["list"], c].to_numpy()
    from scipy.stats import spearmanr

    rho = spearmanr(t["lb"], t["leave_one_out"]).statistic if len(t) > 2 else np.nan
    extra = [x for x in lists if x in off.index]
    other = pd.DataFrame({"list": extra, "calibrated": off.loc[extra].to_numpy() @ w}) if extra else pd.DataFrame()
    return {"weights": dict(zip(off.columns, np.round(w, 3))), "nowhere": round(float(1 - w.sum()), 3),
            "rmse": float(np.sqrt(((t["calibrated"] - t["lb"]) ** 2).mean())),
            "loo_rmse": float(np.sqrt((t["error"] ** 2).mean())), "rank_agreement": float(rho),
            "table": t.round(4), "other": other.round(4) if len(other) else other}


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", action="append", required=True, help="NAME=RUN[+RUN...][:roles]")
    ap.add_argument("--leaderboard", default="calibration/leaderboard.csv")
    ap.add_argument("--fix", action="append", default=[], help="NAME=SHARE: a case's share, measured elsewhere (a probe)")
    ap.add_argument("--lists", nargs="*", default=["submission", "stage_base_tail", "stage_engine2", "stage_pubchem",
                                                   "stage_prefusion", "baseline_submission"])
    a = ap.parse_args(argv)
    cases = dict(c.split("=", 1) for c in a.case)
    r = calibrate(cases, a.leaderboard, a.lists, dict(f.split("=", 1) for f in a.fix))
    pd.set_option("display.width", 220)
    print("class mix:", r["weights"], "| found nowhere:", r["nowhere"])
    print(f"fit RMSE {r['rmse']:.4f} | leave-one-out RMSE {r['loo_rmse']:.4f} | rank agreement (leave-one-out) {r['rank_agreement']:.2f}")
    print(r["table"].to_string(index=False))
    if len(r["other"]):
        print("\ncalibrated scores of other lists:")
        print(r["other"].to_string(index=False))


if __name__ == "__main__":
    cli()
