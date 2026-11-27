"""Why does Engine 1 rank the answer first with none of its spectra left? Per evaluation molecule of
one or more E006 runs, the candidate window Engine 1 sees (Ahmed's pool, +-10 ppm) and the signals
that need no spectrum at all:

  window       pool structures within 10 ppm of the answer's mass (and how many are training
               structures, i.e. structures with spectra in Ahmed's data)
  pop_rank     the answer's rank in its window by E006's pool popularity (pool_lsid + pool_lpmid,
               the v19 re-rank), 1 = the most popular; ties count against the answer
  train_rank   1 if the answer is the only training structure of its window, else how many
               training structures share the window
  e1_rank      the answer's rank in Engine 1's own list (stage_base_tail) in that run

If popularity alone, or "being a training structure", already puts the answer first about as often
as Engine 1 does, the offline answers are findable without any spectrum: the evaluation molecules
are well-known structures in a pool that marks them, which the hidden test's answers need not be.

    uv run python -m casmi26.e1diag --master M RUN [RUN ...] --out diag.csv

`features` reads the per-molecule dumps of Engine 1's ranker inputs (E006 run with CASMI_DUMP_E1,
see kagglenb's e1-dump patch and engine1_check.sh ... dump) and asks, feature by feature, how often
that one feature alone puts the answer above every other candidate (top1_high: largest value,
top1_low: smallest) and in what share of pairs it orders the answer above a candidate (auc_high).
A feature that alone ranks the answer first nearly every time, with no spectrum of it anywhere,
is where the answer leaks in.

    uv run python -m casmi26.e1diag features --dump DIR [DIR ...] --truth RUN/truth.csv [...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _find(master: Path, name: str) -> Path:
    hits = sorted((master / "datasets").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def diagnose(master, runs, ppm: float = 10.0) -> pd.DataFrame:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi26.metric import metric_key

    master = Path(master)
    pm_path = _find(master, "pool_meta.parquet")
    import pyarrow.parquet as pq

    have = set(pq.read_schema(pm_path).names)
    pm = pd.read_parquet(pm_path, columns=[c for c in ("mass", "smiles", "train_sid") if c in have])
    mass = pm["mass"].to_numpy(np.float64)
    tsid = pm["train_sid"].to_numpy(np.int64) if "train_sid" in pm else np.full(len(pm), -1)
    pop = np.load(_find(master, "pool_lsid.npy")).astype(np.float64) + np.load(_find(master, "pool_lpmid.npy")).astype(np.float64)
    assert len(pop) == len(pm), (len(pop), len(pm))
    rows = []
    for run in runs:
        run = Path(run)
        t = pd.read_csv(run / "truth.csv")
        sc = pd.read_csv(run / "scores.csv")
        e1 = dict(zip(sc.loc[sc["list"] == "stage_base_tail", "molecule_id"], sc.loc[sc["list"] == "stage_base_tail", "rank"]))
        for mid, smi, key, role, fold in zip(t["molecule_id"], t["smiles"], t["metric_key"], t["role"], t["fold"]):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            m = ExactMolWt(mol)
            a, b = np.searchsorted(mass, m * (1 - ppm * 1e-6)), np.searchsorted(mass, m * (1 + ppm * 1e-6))
            win = np.arange(a, b)
            is_ans = np.array([metric_key(str(pm["smiles"].iat[j])) == key for j in win], bool)
            r = {"run": run.name, "molecule_id": mid, "role": role, "fold": fold, "window": len(win),
                 "answer_in_window": bool(is_ans.any()), "e1_rank": e1.get(mid)}
            if is_ans.any():
                pa = pop[win][is_ans].max()
                others = pop[win][~is_ans]
                r["pop_rank"] = int((others >= pa).sum()) + 1
                tr = tsid[win] >= 0
                r["answer_is_train"] = bool(tr[is_ans].any())
                r["train_in_window"] = int(tr.sum())
                r["train_rank"] = int(tr[~is_ans].sum()) + 1 if tr[is_ans].any() else None
            rows.append(r)
    return pd.DataFrame(rows)


def report(d: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        e1 = g["e1_rank"]
        return pd.Series({
            "molecules": len(g),
            "answer_in_window": g["answer_in_window"].mean(),
            "window_median": g["window"].median(),
            "window_1": (g["window"] == 1).mean(),
            "e1_top1": (e1 == 1).mean(),
            "pop_top1": (g["pop_rank"] == 1).mean(),
            "answer_is_train": g["answer_is_train"].mean(),
            "only_train_in_window": (g["train_rank"] == 1).mean(),
            "e1_top1_and_pop_top1": ((e1 == 1) & (g["pop_rank"] == 1)).mean(),
            "e1_top1_and_only_train": ((e1 == 1) & (g["train_rank"] == 1)).mean(),
        })
    return d.groupby("role").apply(agg, include_groups=False).round(3)


def features(dumps, truths) -> pd.DataFrame:
    from casmi26.metric import metric_key

    key_of = {}
    for t in truths:
        tt = pd.read_csv(t)
        key_of.update(zip(tt["molecule_id"].astype(str), tt["metric_key"]))
    stats, names, n_mol, n_cand, score_top1 = {}, None, 0, [], []
    for d in dumps:
        for f in sorted(Path(d).glob("*.npz")):
            mid = f.stem
            if mid not in key_of:
                continue
            z = np.load(f, allow_pickle=False)
            X, nm = z["X"], [str(x) for x in z["names"]]
            ans = np.array([metric_key(str(s_)) == key_of[mid] for s_ in z["smiles"]], bool)
            if not ans.any() or ans.all():
                continue
            if names is None:
                names = nm
            if nm != names:
                continue
            n_mol += 1
            n_cand.append(len(ans))
            sc = z["score"]
            score_top1.append(float(sc[ans].max() > sc[~ans].max()))
            for j, name in enumerate(names):
                v = X[:, j]
                t, o = v[ans].max(), v[~ans]
                st = stats.setdefault(name, [0.0, 0.0, 0.0])
                st[0] += float(t > o.max())
                st[1] += float(v[ans].min() < o.min())
                st[2] += float((t > o).mean() + 0.5 * (t == o).mean())
    rows = [{"feature": k, "top1_high": v[0] / n_mol, "top1_low": v[1] / n_mol, "auc_high": v[2] / n_mol}
            for k, v in stats.items()] if n_mol else []
    out = pd.DataFrame(rows)
    if len(out):
        out["top1_best"] = out[["top1_high", "top1_low"]].max(axis=1)
        out = out.sort_values("top1_best", ascending=False).round(3)
    out.attrs.update(molecules=n_mol, candidates_median=float(np.median(n_cand)) if n_cand else 0.0,
                     ranker_top1=float(np.mean(score_top1)) if score_top1 else 0.0)
    return out


def cli(argv=None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "features":
        fp = argparse.ArgumentParser(prog="e1diag features")
        fp.add_argument("--dump", nargs="+", required=True)
        fp.add_argument("--truth", nargs="+", required=True)
        fp.add_argument("--top", type=int, default=30)
        b = fp.parse_args(argv[1:])
        t = features(b.dump, b.truth)
        pd.set_option("display.width", 220)
        print(f"molecules {t.attrs['molecules']}, candidates per molecule (median) {t.attrs['candidates_median']}, "
              f"Engine 1's ranker puts the answer first {t.attrs['ranker_top1']:.3f}")
        print(t.head(b.top).to_string(index=False))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--master", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = diagnose(a.master, a.runs)
    if a.out:
        d.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(report(d).to_string())


if __name__ == "__main__":
    cli()
