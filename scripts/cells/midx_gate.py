# casmi26 probe cell, appended after midx's last cell (scripts/ship_midx_blank.sh writes BLANK_FRAC above this line).
# Gate confidence per molecule, from the evidence midx's own run wrote (neural_candidate_features.parquet; falls
# back to frozen_candidate_evidence.parquet): the mean percentile, over the processed molecules, of
#   lib     the molecule's best spectral-library similarity (library_max)
#   fwd     the forward-model score of the submitted rank-1 candidate (GLACIER, else ICEBERG)
#   margin  neural score of the submitted rank 1 minus the best other candidate's (0 when the neural model failed)
# A missing feature counts as the lowest. The BLANK_FRAC least confident molecules get the single answer "C"
# (methane, never a right answer): the board drop = what midx earns on them. BLANK_FRAC = 0 changes nothing.
# Writes gate_conf.csv (features, confidence, blanked) next to submission.csv.
import numpy as np, pandas as pd
from pathlib import Path


def gate_confidence(sub, ev):
    """sub: molecule_id, smiles (';'-joined). ev: per-candidate rows (molecule_id, smiles, baseline_rank, processed,
    library_max, gl, ice[, neural_score, neural_ok]). Returns one row per processed molecule."""
    ev = ev.copy()
    ev["molecule_id"] = ev["molecule_id"].astype(str)
    has_neural = "neural_score" in ev.columns
    rows = []
    for mid, g in ev.groupby("molecule_id", sort=False):
        if not bool(g["processed"].iloc[0]):
            continue
        top = sub.get(mid, "").split(";")[0]
        hit = g[g["smiles"].astype(str) == top]
        r1 = hit.iloc[0] if len(hit) else g.sort_values("baseline_rank").iloc[0]
        fwd = r1["gl"] if pd.notna(r1.get("gl")) else r1.get("ice")
        margin = np.nan
        if has_neural and "neural_ok" in g.columns and bool(g["neural_ok"].astype(bool).any()):
            others = g.loc[g["smiles"] != r1["smiles"], "neural_score"]
            margin = float(r1["neural_score"]) - (float(others.max()) if len(others) else 0.0)
        rows.append(dict(molecule_id=mid, top_in_evidence=bool(len(hit)), lib=float(g["library_max"].max()),
                         fwd=float(fwd) if pd.notna(fwd) else np.nan, margin=margin))
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    for f in ("lib", "fwd", "margin"):
        c["p_" + f] = c[f].rank(pct=True, method="average").fillna(0.0)
    c["conf"] = c[["p_lib", "p_fwd", "p_margin"]].mean(axis=1)
    return c


def blank_least_confident(sub_df, conf, frac):
    """sub_df: molecule_id, smiles. The frac least confident molecules (ties: molecule_id) -> 'C'."""
    n = int(round(frac * len(conf)))
    order = conf.sort_values(["conf", "molecule_id"], kind="stable")
    low = set(order["molecule_id"].head(n))
    out = sub_df.copy()
    out.loc[out["molecule_id"].astype(str).isin(low), "smiles"] = "C"
    return out, low


def _gate_main(root, frac):
    root = Path(root)
    sp = root / "submission.csv"
    sub_df = pd.read_csv(sp, dtype=str, keep_default_na=False)
    evp = root / "neural_candidate_features.parquet"
    if not evp.is_file():
        evp = root / "frozen_candidate_evidence.parquet"
    ev = pd.read_parquet(evp)
    conf = gate_confidence(dict(zip(sub_df.molecule_id.astype(str), sub_df.smiles)), ev)
    assert len(conf), "gate: no processed molecules in the evidence"
    out, low = blank_least_confident(sub_df, conf, frac)
    conf["blanked"] = conf["molecule_id"].isin(low)
    conf.to_csv(root / "gate_conf.csv", index=False)
    assert list(out.columns) == ["molecule_id", "smiles"] and len(out) == len(sub_df)
    out.to_csv(sp, index=False)
    print(f"GATE frac {frac}: evidence {evp.name}, {len(conf)} processed molecules, {len(low)} blanked; "
          f"rank 1 found in evidence {conf.top_in_evidence.mean():.2f}; missing lib/fwd/margin "
          f"{conf.lib.isna().sum()}/{conf.fwd.isna().sum()}/{conf.margin.isna().sum()}")
    print(conf.describe().round(3).to_string())


def keep_top(root, k):
    """Every answer list cut to its first k candidates (k = 1: the board score = share of rank-1 hits)."""
    sp = Path(root) / "submission.csv"
    s = pd.read_csv(sp, dtype=str, keep_default_na=False)
    s["smiles"] = [";".join(x.split(";")[:k]) for x in s.smiles]
    s.to_csv(sp, index=False)
    print(f"KEEP_TOP {k}: {len(s)} lists cut, mean length {s.smiles.str.count(';').mean() + 1:.2f}")


if __name__ == "__main__" and "BLANK_FRAC" in globals():
    _gate_main(globals().get("ROOT", Path("/kaggle/working")), float(BLANK_FRAC))
if __name__ == "__main__" and "KEEP_TOP" in globals():
    keep_top(globals().get("ROOT", Path("/kaggle/working")), int(KEEP_TOP))
