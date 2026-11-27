#!/usr/bin/env bash
# Step 3's verdict on the extended Engine 1 pool (cluster/pool_ext_cases.sh): each honest case with the extended pool
# against the same molecules on the shipped pool (V16's runs), per list and role, molecule by molecule, and the board
# score both predict through V16's calibration (class shares fitted on the shipped-pool runs). Engine-2-only test
# molecules (the e2only class) have answers in the extended pool by construction, so a second prediction scores
# that class with the extended "both" case.
#   bash cluster/submit.sh --name extrep --cpus 8 --mem 32 --hours 1 --no-stage --wait -- bash cluster/ext_report.sh [SUFFIX]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
sfx="${1:--ext}"
R="$CASMI_RESULTS/runs"
lib=$(ls -d "$R"/e006-gold-c1 "$R"/e006-gold-silver-c1 "$R"/e006*-c1 2>/dev/null | head -1)
uv run python - "$R" "$sfx" "$lib" <<'PY'
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from casmi26.calibrate import calibrate, offline
R, sfx, lib = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cases = {"both": "c2e", "e1only": "c2", "e2only": "c2pe", "pc": "c2p"}
def runs(tag, c):
    return sorted(str(Path(p).parent) for p in glob.glob(str(R / f"dg16chk-full1ABDpc{tag}-gold-silver-{c}-f*/scores.csv")))
def load(rs):
    return pd.concat([pd.read_csv(Path(r) / "scores.csv") for r in rs], ignore_index=True) if rs else None
LISTS = ["submission", "stage_base_tail", "stage_prefusion", "stage_engine2", "stage_pubchem"]
spec = {}
for cls, c in cases.items():
    b, e = runs("", c), runs(sfx, c)
    print(f"{c} ({cls}): shipped pool {len(b)} folds, extended {len(e)} folds")
    if not b or not e:
        continue
    folds = sorted({Path(r).name[-2:] for r in e} & {Path(r).name[-2:] for r in b})
    b = [r for r in b if r[-2:] in folds]; e = [r for r in e if r[-2:] in folds]
    spec[cls] = ("+".join(b), "+".join(e))
    sb, se = load(b), load(e)
    m = sb.merge(se, on=["list", "molecule_id", "role"], suffixes=("_b", "_e"))
    m = m[m["list"].isin(LISTS)]
    t = m.groupby(["list", "role"]).agg(molecules=("rr_b", "size"), mrr_shipped=("rr_b", "mean"), mrr_ext=("rr_e", "mean"),
                                        better=("rr_e", lambda s: 0), worse=("rr_e", lambda s: 0))
    t["change"] = t["mrr_ext"] - t["mrr_shipped"]
    t["better"] = m.assign(x=m.rr_e > m.rr_b + 1e-9).groupby(["list", "role"])["x"].sum()
    t["worse"] = m.assign(x=m.rr_e < m.rr_b - 1e-9).groupby(["list", "role"])["x"].sum()
    print(t.round(4).to_string()); print()
    s = m[m["list"] == "submission"]
    lost = s[s.rr_e < s.rr_b - 1e-9]
    if len(lost):
        print(f"  submission: answers that dropped, rank shipped -> extended (first 15 of {len(lost)}):")
        print("  " + ", ".join(f"{int(a) if a == a else '-'}->{int(b_) if b_ == b_ else '-'}" for a, b_ in zip(lost.rank_b.head(15), lost.rank_e.head(15))))
        print()
if "both" not in spec:
    sys.exit("no finished c2e pair")
base = {k: v[0] for k, v in spec.items()}; ext = {k: v[1] for k, v in spec.items()}
fix = {}
if lib and Path(lib, "scores.csv").is_file():
    base["lib"] = ext["lib"] = lib; fix = {"lib": 0.024}
cal = calibrate(base, "calibration/leaderboard_dg16.csv", fixed=fix)
w = cal["weights"]
print("== V16 calibration (shipped-pool runs, folds paired with the extended runs):", w, "nowhere", cal["nowhere"],
      f"rmse {cal['rmse']:.4f} loo {cal['loo_rmse']:.4f} rank {cal['rank_agreement']:.2f}")
ob, oe = offline(base).fillna(0.0), offline(ext).fillna(0.0)
for L in ["submission", "stage_base_tail", "stage_engine2"]:
    pb = sum(w[c] * ob.loc[L, c] for c in w if c in ob.columns)
    pe_ = sum(w[c] * oe.loc[L, c] for c in w if c in oe.columns)
    pp = pe_ - w.get("e2only", 0) * oe.loc[L].get("e2only", 0) + w.get("e2only", 0) * oe.loc[L, "both"]
    print(f"{L:16s} calibrated: shipped pool {pb:.4f} | extended, classes as now {pe_:.4f} ({pe_ - pb:+.4f}) | "
          f"extended, e2only answers now in Engine 1's pool {pp:.4f} ({pp - pb:+.4f})")
print("\noffline submission MRR per class (shipped / extended):")
print(pd.DataFrame({"shipped": ob.loc["submission"], "extended": oe.loc["submission"]}).round(4).to_string())
PY
