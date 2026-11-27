"""Held-out isomer panels: every connectivity scorer on molecules none of our models saw, per library.

The 5th- and 72nd-placed teams' thread: tuning a fragmentation scorer on the panel it is judged on
inflated its gain 2.8x (+0.065 on the tuning panel, +0.023 on four held-out ones), and a change is
only believed when it holds on panels built from several datasets. This command builds them:

  * molecules: the panel structures (fragmodel.is_panel: 1 in 5 by a stable hash, never seen by
    the fragment model or the isomer re-ranker since v0.17) and the enveda-np-examples answers
    (held out from every model), one spectrum each, grouped by library into panels (enveda,
    gnps, massbank, mona, ...; libraries with fewer than --min molecules are pooled as "other");
  * rivals: the answer's same-formula isomers from COCONUT and the training structures, capped at
    --cap, the most similar to the answer first (ECFP4): the "truth plus its best-scoring rivals"
    panel, which drops the easy decoys that dilute differences between scorers;
  * scorers: MetFrag-lite (the baseline: 1-2 cuts, sqrt intensity, 0.01 Da), its MetFrag-weighted
    version, every casmi26.fragtree score (fx_*, with the parsimony scores fx_pars*), the fragment
    model's (fl_*) and each --isorank model's iso_score;
  * report: MRR of the answer within its panel for each scorer and library, and the paired
    difference to the baseline (mean, t) per library and pooled.

    uv run casmi26-panel --database ~/casmi-db/coconut.parquet \
        --isorank src/casmi26/isorank.json --isorank experiments/isorank_v2.json

Models trained before v0.17 saw the panel structures: their numbers are marked in-sample.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd

LOWER_IS_BETTER = {"fx_cost", "fx_ncut", "fl_miss"}
BASELINE = "metfrag"
PANEL_LIBS = {"enveda-np-examples": "enveda", "enveda-180": "enveda"}


def panel_rows(train_path, per_panel: int, min_n: int, seed: int, log=print):
    """(rows, panel name per row, meta, structures): one spectrum per held-out structure."""
    from casmi26.cleavage import adduct_group
    from casmi26.data import TRAIN_META, load_meta
    from casmi26.fragmodel import is_panel
    from casmi26.structures import Structures

    meta = load_meta(train_path, TRAIN_META)
    s = Structures.from_meta(meta)
    lib = meta["ingest_lib"].astype(object).to_numpy()
    held = np.array([is_panel(k) for k in s.key14], bool)
    answers = np.unique(s.row_struct[(lib == "enveda-np-examples") & (s.row_struct >= 0)])
    held[answers] = True
    ok = (s.row_struct >= 0) & held[np.maximum(s.row_struct, 0)]
    ok &= np.array([adduct_group(a) < 5 for a in meta["adduct"].astype(object)])
    name = np.array([PANEL_LIBS.get(str(x), str(x)) for x in lib], dtype=object)
    rng = np.random.default_rng(seed)
    rows, names = [], []
    counts = pd.Series(name[ok]).groupby(pd.Series(name[ok])).size()
    small = set(counts[counts < min_n].index)
    for panel in sorted(set(name[ok])):
        idx = np.flatnonzero(ok & (name == panel))
        seen: set = set()
        take = []
        for r in rng.permutation(idx):
            st = int(s.row_struct[r])
            if st not in seen:
                seen.add(st)
                take.append(r)
            if len(take) >= per_panel:
                break
        rows += take
        names += ["other" if panel in small else panel] * len(take)
    order = np.argsort(rows)
    rows = np.array(rows, np.int64)[order]
    names = np.array(names, dtype=object)[order]
    log(f"panel molecules: {len(rows):,} held-out structures; " + ", ".join(
        f"{k} {v}" for k, v in pd.Series(names).value_counts().items()))  # fmt: skip
    return rows, names, meta, s


def _rr(scores: np.ndarray, label: np.ndarray) -> float:
    from casmi26.ranker import group_rr

    n = len(label)
    g = {"y": label, "tier": np.zeros(n), "err": np.zeros(n), "nspec": np.zeros(n)}
    return group_rr(np.nan_to_num(np.asarray(scores, np.float64), nan=-1e9), g)


def score_groups(groups: list[dict], spectra, model, isoranks: dict, workers: int, log=print):
    """(DataFrame: one row per group, one column per scorer's reciprocal rank)."""
    from casmi26.fragments import explained, explained_weighted, fragment_masses
    from casmi26.isorank import featurise

    feats = featurise(groups, spectra, model, workers, log)
    out = []
    for g, (_, sc) in zip(groups, feats):
        mz, it = spectra.peaks(g["k"])
        pol = g["polarity"]
        frags = [fragment_masses(x) for x in g["smiles"]]
        scores = {
            BASELINE: np.array([explained(f, mz, it, pol, 0.01) for f in frags]),
            "frag_mw": np.array([explained_weighted(f, mz, it, pol, 0.01) for f in frags]),
        }
        for name, v in sc.items():
            scores[name] = -np.asarray(v) if name in LOWER_IS_BETTER else np.asarray(v)
        for tag, iso in isoranks.items():
            scores[f"iso_score@{tag}"] = iso.scores(sc, g["smiles"])["iso_score"]
        row = {"panel": g["panel"], "n": len(g["smiles"])}
        row.update({k: _rr(v, g["label"]) for k, v in scores.items()})
        out.append(row)
    return pd.DataFrame(out)


def report(frame: pd.DataFrame, baseline: str = BASELINE, log=print) -> pd.DataFrame:
    """Per scorer and panel: MRR, and the paired difference to the baseline (mean, t)."""
    scorers = [c for c in frame.columns if c not in ("panel", "n")]
    panels = sorted(frame["panel"].unique()) + ["pooled", "pooled w/o enveda"]
    rows = []
    for panel in panels:
        if panel == "pooled":
            sub = frame
        elif panel == "pooled w/o enveda":
            sub = frame[frame["panel"] != "enveda"]
        else:
            sub = frame[frame["panel"] == panel]
        if not len(sub):
            continue
        for sc in scorers:
            d = sub[sc] - sub[baseline]
            sd = d.std(ddof=1)
            t = d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
            rows.append({"panel": panel, "scorer": sc, "n": len(sub), "mrr": sub[sc].mean(),
                         "d_vs_base": d.mean(), "t": t})  # fmt: skip
    table = pd.DataFrame(rows)
    wide = table.pivot(index="scorer", columns="panel", values="mrr")
    wide = wide[[p for p in panels if p in wide.columns]]
    wide = wide.sort_values("pooled w/o enveda" if "pooled w/o enveda" in wide else "pooled",
                            ascending=False)  # fmt: skip
    chance = frame.assign(c=[np.mean(1 / np.arange(1, k + 1)) for k in frame["n"]])
    log("chance MRR per panel: " + ", ".join(
        f"{p} {v:.3f}" for p, v in chance.groupby("panel")["c"].mean().items()))  # fmt: skip
    print("\nMRR of the answer within its isomer panel (held-out molecules):")
    print(wide.round(3).to_string())
    pooled = table[table["panel"] == "pooled w/o enveda"].set_index("scorer")
    env = table[table["panel"] == "enveda"].set_index("scorer")
    print(f"\npaired difference to {baseline} (mean, t): enveda (timsTOF NP) | pooled other panels")
    for sc in wide.index:
        a = env.loc[sc] if sc in env.index else None
        b = pooled.loc[sc] if sc in pooled.index else None
        fa = f"{a['d_vs_base']:+.3f} (t {a['t']:+.1f})" if a is not None else "-"
        fb = f"{b['d_vs_base']:+.3f} (t {b['t']:+.1f})" if b is not None else "-"
        print(f"  {sc:<22}{fa:>20} | {fb:>20}")
    return table


def main(argv: list[str] | None = None) -> pd.DataFrame:
    from casmi26 import paths
    from casmi26.data import TRAIN, load_peaks
    from casmi26.fragmodel import MODEL_FILE as FL_FILE
    from casmi26.fragmodel import FragModel
    from casmi26.isorank import MODEL_FILE as ISO_FILE
    from casmi26.isorank import IsoRanker, groups_for_rows
    from casmi26.spectra import clean

    parser = argparse.ArgumentParser(description="Held-out isomer panels per library")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--database", type=Path, action="append", default=[])
    parser.add_argument("--fragmodel", type=Path, default=FL_FILE)
    parser.add_argument("--isorank", type=Path, action="append", default=None,
                        help="isomer re-ranker(s) to compare (default: the package's)")  # fmt: skip
    parser.add_argument("--per-panel", type=int, default=250)
    parser.add_argument("--min", type=int, default=100, help="smaller libraries pool as 'other'")
    parser.add_argument("--cap", type=int, default=30, help="rivals per molecule")
    parser.add_argument("--hard", type=float, default=1.0,
                        help="share of the rivals that are the most similar isomers (rest random)")  # fmt: skip
    parser.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    start = time.time()

    def log(m):
        print(f"[{time.time() - start:7.1f}s] {m}", flush=True)

    data = Path(args.data or paths.data_dir()) / TRAIN
    model = FragModel.load(args.fragmodel)
    if model is None:
        raise SystemExit(f"{args.fragmodel} not found: run casmi26-fragmodel first")
    notes = [] if model.meta.get("panel_holdout") else ["fragment model IN-SAMPLE (pre-v0.17)"]
    isoranks = {}
    for path in args.isorank or [ISO_FILE]:
        iso = IsoRanker.load(path)
        if iso is None:
            raise SystemExit(f"{path} not found")
        tag = Path(path).stem
        isoranks[tag] = iso
        if not iso.meta.get("panel_holdout"):
            notes.append(f"iso_score@{tag} IN-SAMPLE (pre-v0.17)")
    for note in notes:
        log(f"WARNING: {note}: its numbers on the non-enveda panels are optimistic")
    rows, names, meta, s = panel_rows(data, args.per_panel, args.min, args.seed, log)
    groups = groups_for_rows(data, rows, meta, s, args.database, args.cap, args.seed,
                             hard=args.hard, log=log)  # fmt: skip
    panel_of = dict(zip(rows.tolist(), names.tolist()))
    for g in groups:
        g["panel"] = panel_of[g["row"]]
    use = np.array([g["row"] for g in groups], np.int64)
    spectra = clean(load_peaks(data, use), meta["precursor_mz"].to_numpy(np.float64)[use],
                    tol_da=0.01, noise=0.005, max_peaks=128, centroid="merge")  # fmt: skip
    for i, g in enumerate(groups):
        g["k"] = i
    frame = score_groups(groups, spectra, model, isoranks, args.workers, log)
    table = report(frame, log=log)
    root = paths.repo_root() or Path.cwd()
    out = args.out or root / "experiments" / "panel" / (
        dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S") + ".csv")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    table.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    log(f"wrote {out} (per molecule) and its _summary.csv")
    return table


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
