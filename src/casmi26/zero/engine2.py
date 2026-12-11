"""The public second engine on our bench: its 31 columns rebuilt on the rows of the set K, its trees refit on the panel's
folds, and the log-odds they give a known structure as one column of the ranker of K (casmi26.zero.table E2).

The public notebook ranks a query's mass window with boosted trees (depth 6) on 31 columns made of five channels:
  the library (5)   the best cosine of the candidate's reference spectra with the query, its place in the window, the
                    best of the window, the distance from it, whether there is a reference at all
  the analogs (9)   the molecules whose spectra look like the query's (here casmi26.zero.specnb, the query's neighbours by
                    spectrum, the NB first): the best Tanimoto x similarity^3 over them, its place, the best of the
                    window, the distance from it; the best Tanimoto x similarity; the best Tanimoto; the Tanimoto with
                    the first neighbour; the mean Tanimoto weighted by similarity^3; the first neighbour's similarity
  the window (1)    the log of the candidates
  FPNet (6)         f . z (casmi26.zero.fpn) against the window (spread, place, distance from the best), the same divided
                    by the square root of the bits set (spread, place), whether it is the best of the window
  the pieces (4)    the share of the spectra the candidate's pieces explain (casmi26.zero.frag frag_pars) against the window
  the crosses (6)   the library and the analogs each times FPNet's place, how high FPNet puts the library's best and the
                    analogs' best, the first of these times the library's best, the correlation of the library with
                    FPNet's place
Fingerprints are FPNet's bits (casmi26.zero.fpn writes them), as in the notebook. A neighbour that is the candidate itself
counts as no analog of it (that is the library's evidence), and the molecule's own spectra are a neighbour in world A
only, as in casmi26.zero.table.neighbour_columns.

The window is our set K of a query in a world. The trees train on the sets K the ranker of K trains on (worlds A and B,
the set holds the answer, each set weighing what it weighs for the ranker: casmi26.zero.rank.Sets), with the panel's
folds: the score of a fold's rows comes from trees that never saw that fold (rounds chosen on the next fold, then refit
on the four others, as the rankers do), so the column the ranker reads is out of fold one level down. Kaggle's trees are
refit on all five folds (OUT/e2_K.txt); the kernel would need FPNet's logits and the neighbours to use them.

    python -m casmi26.zero.engine2 --table TABLE [--rows FPN/fpn_rows.parquet --fps FPN] --specnb SPECNB --folds SPLIT
        --out OUT [--procs 28] [--checks]
Without --rows the columns are the kernel's: our own fingerprints (casmi26.zero.fp) for the analogs and no FPNet (its six
columns and the crosses are 0); casmi26.zero.infer makes the same with kernel_column and the pack's e2_K.txt.
Writes OUT/table.parquet (the table with the column e2, NaN outside K), OUT/table.json, OUT/e2.json (rounds, columns by
gain, the trees alone against the library and FPNet alone), OUT/e2_K.txt and OUT/e2_rows.parquet (the 31 columns of every
row of K). The log ends with the lines to read (ZE2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["lib", "lib_rank", "lib_max", "lib_gap", "lib_has",
         "ana", "ana_rank", "ana_max", "ana_gap", "ana1", "tan_best", "tan_top", "tan_mean", "top_sim",
         "log_n",
         "m_z", "m_rank", "m_gap", "mn_z", "mn_rank", "m_first",
         "fr", "fr_rank", "fr_gap", "fr_z",
         "x_lib", "x_ana", "agree", "agree_a", "agree_lmax", "corr"]
P_SIM = 3.0
NB = 80                                       # the analogs a query keeps (the notebook's N_ANALOG)
GBM = {"objective": "binary", "learning_rate": 0.03, "max_depth": 6, "num_leaves": 63, "min_data_in_leaf": 80, "lambda_l2": 1.0,
       "max_bin": 255, "verbosity": -1, "metric": "binary_logloss", "deterministic": True, "force_row_wise": True, "seed": 0}
ROUNDS, PATIENCE = 500, 20                    # the notebook's max_iter; its early stopping by its own 10% held out
FOLDS = 5


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def rank_norm(x) -> np.ndarray:
    """0 for the highest, 1 for the lowest (ties in order), as the notebook's _rank_norm."""
    x = np.asarray(x, np.float64)
    o = np.argsort(-x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def zs(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    s = x.std() if len(x) else 0.0
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def window(lib, tan, sim, raw, bits, frag) -> np.ndarray:
    """The 31 columns of one window: lib [n] (0 where no reference), tan [n, m] the candidates' Tanimoto with the analogs
    (best first), sim [m] their similarities, raw [n] FPNet's f . z or None, bits [n] the bits set, frag [n] or None."""
    lv = np.asarray(lib, np.float64)
    n = len(lv)
    if n == 0:
        return np.zeros((0, len(NAMES)), np.float32)
    lvmax = float(lv.max())
    m = tan.shape[1] if tan is not None and tan.ndim == 2 else 0
    if m:
        w = np.clip(np.asarray(sim, np.float64), 0, None)
        ap = (tan * (w ** P_SIM)[None, :]).max(1)
        a1 = (tan * w[None, :]).max(1)
        best, top, top_sim = tan.max(1), tan[:, 0], float(w[0])
        mean = (tan * (w ** P_SIM)[None, :]).sum(1) / ((w ** P_SIM).sum() + 1e-9)
    else:
        ap = a1 = best = top = mean = np.zeros(n)
        top_sim = 0.0
    apmax = float(ap.max())
    zero = np.zeros(n)
    if raw is not None:
        raw = np.asarray(raw, np.float64)
        nrm = raw / np.sqrt(np.maximum(np.asarray(bits, np.float64), 1.0))
        mr = rank_norm(raw)
        model = [zs(raw), mr, raw - raw.max(), zs(nrm), rank_norm(nrm), (raw == raw.max()).astype(np.float64)]
        agree = float(1.0 - mr[int(np.argmax(lv))]) if lvmax > 0 else 0.0
        agree_a = float(1.0 - mr[int(np.argmax(ap))]) if apmax > 0 else 0.0
        corr = float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 and mr.std() > 1e-9 else 0.0
        cross = [lv * (1.0 - mr), ap * (1.0 - mr), np.full(n, agree), np.full(n, agree_a), np.full(n, agree * lvmax), np.full(n, corr)]
    else:
        model, cross = [zero] * 6, [zero] * 6
    if frag is not None:
        fr = np.nan_to_num(np.asarray(frag, np.float64), nan=0.0)
        pieces = [fr, rank_norm(fr), fr - fr.max(), zs(fr)]
    else:
        pieces = [zero] * 4
    return np.column_stack([lv, rank_norm(lv), np.full(n, lvmax), lv - lvmax, (lv > 0).astype(np.float64),
                            ap, rank_norm(ap), np.full(n, apmax), ap - apmax, a1, best, top, mean, np.full(n, top_sim),
                            np.full(n, np.log(max(n, 1))), *model, *pieces, *cross]).astype(np.float32)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto of the rows of a [n, bits] with the rows of b [m, bits] (0/1 floats)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    inter = a @ b.T
    return (inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)).astype(np.float32)


def columns(k: pd.DataFrame, nb: pd.DataFrame, fps: np.ndarray, row_of: dict, smiles_of: dict, key_of: dict, top: int = NB) -> np.ndarray:
    """The 31 columns of every row of the set K (k: mol, world, gid, key14, smiles, lib_best, fpn, fpn_bits and, where
    the table has it, frag_pars; the rows of a window contiguous), in k's order. nb: the neighbours by spectrum (mol,
    nb, own, sim); fps: packed fingerprints, row_of: smiles -> row of fps; smiles_of, key_of: a library molecule's
    structure and InChIKey first block."""
    X = np.zeros((len(k), len(NAMES)), np.float32)
    if not len(k):
        return X
    nb = nb[nb["mol"].isin(set(k["mol"]))].sort_values(["mol", "sim"], ascending=[True, False], kind="stable")
    nb_of = nb.groupby("mol", sort=False).indices
    nb_name, nb_sim, nb_own = nb["nb"].to_numpy(dtype=object), nb["sim"].to_numpy(np.float64), nb["own"].to_numpy(bool)
    frag = k["frag_pars"].to_numpy(np.float64) if "frag_pars" in k.columns else None
    lib = np.nan_to_num(k["lib_best"].to_numpy(np.float64), nan=0.0)
    raw, bits = k["fpn"].to_numpy(np.float64), k["fpn_bits"].to_numpy(np.float64)
    smiles, keys, world = k["smiles"].to_numpy(dtype=object), k["key14"].to_numpy(dtype=object), k["world"].to_numpy(dtype=object)
    gid = k["gid"].to_numpy()

    def unpacked(names) -> np.ndarray:
        rows = np.array([row_of.get(s, -1) if isinstance(s, str) else -1 for s in names], np.int64)
        u = np.unpackbits(fps[np.maximum(rows, 0)], axis=1).astype(np.float32) if len(rows) else np.zeros((0, fps.shape[1] * 8), np.float32)
        u[rows < 0] = 0.0
        return u

    for mol, idx in k.groupby("mol", sort=False).indices.items():
        code, uniq = pd.factorize(pd.Series(smiles[idx]))
        at = nb_of.get(mol, np.zeros(0, np.int64))
        names = nb_name[at]
        tan = tanimoto(unpacked(uniq), unpacked([smiles_of.get(x) for x in names]))
        first = np.zeros(len(uniq), np.int64)
        first[code] = np.arange(len(idx))
        same = keys[idx][first][:, None] == np.array([key_of.get(x) for x in names], dtype=object)[None, :]
        tan[same] = 0.0                                                # a candidate is no analog of itself
        for g in pd.unique(gid[idx]):
            rows = idx[gid[idx] == g]
            in_a = world[rows[0]] == "A"
            use = np.flatnonzero(~nb_own[at] | in_a)[:top]              # best first: the molecule's own spectra in world A only
            c = code[gid[idx] == g]
            r = raw[rows]
            has = np.isfinite(r)
            X[rows] = window(lib[rows], tan[c][:, use], nb_sim[at][use], np.where(has, r, np.nanmin(r) if has.any() else 0.0)
                             if has.any() else None, bits[rows], None if frag is None else frag[rows])
    return X


# ---- the trees ---------------------------------------------------------------------------------------------------------
def _fit(X, y, w, rounds: int, valid=None, procs: int = 1, seed: int = 0):
    import lightgbm as lgb

    params = {**GBM, "num_threads": procs, "seed": seed}
    train = lgb.Dataset(X, y, weight=w, free_raw_data=False)
    if valid is None:
        return lgb.train(params, train, num_boost_round=rounds), rounds
    v = lgb.Dataset(valid[0], valid[1], weight=valid[2], reference=train)
    model = lgb.train(params, train, num_boost_round=rounds, valid_sets=[v], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return model, max(1, int(model.best_iteration or rounds))


def cross_fit(X: np.ndarray, sets, procs: int = 1) -> tuple[np.ndarray, list, np.ndarray]:
    """Every row's log-odds from trees that did not see its fold (sets: casmi26.zero.rank.Sets of K, X in its row
    order); the rounds each fold chose; the columns' mean gain."""
    y = sets.y
    w = np.repeat(sets.weight, sets.sizes)
    out, chosen, gain = np.full(len(y), np.nan), [], np.zeros(X.shape[1])
    models = []
    for f in sorted(set(sets.fold[sets.fold >= 0])):
        test = sets.fold == f
        if not test.any() or not (sets.use & ~test).any():
            continue
        inner = sets.use & (sets.fold == (f + 1) % FOLDS)
        rest = sets.use & ~test & ~inner
        n = 100
        if inner.any() and rest.any():
            a, b = sets.rows(rest), sets.rows(inner)
            n = _fit(X[a], y[a], w[a], ROUNDS, (X[b], y[b], w[b]), procs)[1]
        chosen.append(n)
        r = sets.rows(sets.use & ~test)
        model, _ = _fit(X[r], y[r], w[r], n, procs=procs)
        models.append(model)
        rows = sets.rows(test)
        out[rows] = model.predict(X[rows], raw_score=True)
        gain += model.feature_importance("gain")
    rest = ~np.isfinite(out)
    if rest.any() and models:                                          # a set of no fold: the mean of the folds' trees
        out[rest] = np.mean([m.predict(X[rest], raw_score=True) for m in models], axis=0)
    return out, chosen, gain / max(1, len(models))


# the columns each check leaves out (zeroed): the analogs, and FPNet with the crosses it takes part in
WITHOUT = {"noana": ["ana", "ana_rank", "ana_max", "ana_gap", "ana1", "tan_best", "tan_top", "tan_mean", "top_sim", "x_ana", "agree_a"],
           "nofpn": ["m_z", "m_rank", "m_gap", "mn_z", "mn_rank", "m_first", "x_lib", "x_ana", "agree", "agree_a", "agree_lmax", "corr"]}


def nested(X: np.ndarray, sets, e2: np.ndarray, rounds: int, procs: int = 1) -> np.ndarray:
    """[FOLDS, rows]: for the ranker's outer fold f, the column as it must be to be honest two levels down: the rows of
    fold f keep e2 (trees without f), the rows of every other fold g come from trees that saw neither f nor g."""
    y, w = sets.y, np.repeat(sets.weight, sets.sizes)
    out = np.tile(np.asarray(e2, np.float64), (FOLDS, 1))
    present = sorted(set(sets.fold[sets.fold >= 0]))
    for f in present:
        for g in present:
            if g == f:
                continue
            train = sets.use & (sets.fold != f) & (sets.fold != g)
            if not train.any():
                continue
            r = sets.rows(train)
            model, _ = _fit(X[r], y[r], w[r], rounds, procs=procs)
            rows = sets.rows(sets.fold == g)
            out[f, rows] = model.predict(X[rows], raw_score=True)
    return out


def checks(X: np.ndarray, sets, e2: np.ndarray, rounds: int, procs: int = 1) -> dict:
    """The columns the rankers measure instead of e2 (casmi26.zero.rank: `ranker, e2 as NAME`): e2alt_noana and
    e2alt_nofpn, the trees without the analogs or without FPNet; and e2n_0 ... e2n_4, the column nested two levels."""
    out = {}
    for name, cols in WITHOUT.items():
        Z = X.copy()
        Z[:, [NAMES.index(c) for c in cols]] = 0.0
        out[f"e2alt_{name}"] = cross_fit(Z, sets, procs)[0]
    for f, v in enumerate(nested(X, sets, e2, rounds, procs)):
        out[f"e2n_{f}"] = v
    return out


def ours(smiles, nb: pd.DataFrame, smiles_of: dict, procs: int = 1) -> tuple[np.ndarray, dict]:
    """(packed fingerprints, smiles -> row) by our own fingerprint (casmi26.zero.fp) of the candidates and of the
    neighbours: the form the kernel can make, without FPNet."""
    from casmi26.zero import fp as zfp

    names = [smiles_of.get(x) for x in pd.unique(nb["nb"])]
    uniq = pd.unique(pd.Series([*(x for x in smiles if isinstance(x, str)), *(x for x in names if isinstance(x, str))], dtype=object))
    fps, ok = zfp.packed_many(list(uniq), procs)
    return fps, {s: i for i, s in enumerate(uniq) if ok[i]}


def kernel_column(k: pd.DataFrame, nb: pd.DataFrame, smiles_of: dict, key_of: dict, model_path, procs: int = 1) -> np.ndarray:
    """e2 of the rows of the set K of a query file (casmi26.zero.infer: mol, gid, key14, smiles, lib_best, frag_pars where
    the pieces ran; nb: casmi26.zero.specnb.of_queries rows), by the trees of the pack (e2_K.txt): our fingerprints, no
    FPNet, as the bench's Phase 1 made the column the ranker reads."""
    import lightgbm as lgb

    k = k.assign(world="-", fpn=np.nan, fpn_bits=0.0)
    fps, row_of = ours(k["smiles"], nb, smiles_of, procs)
    X = columns(k, nb, fps, row_of, smiles_of, key_of)
    model = lgb.Booster(model_file=str(model_path))
    if model.num_feature() != len(NAMES):
        raise ValueError(f"{model_path} reads {model.num_feature()} columns, the second engine makes {len(NAMES)}")
    return model.predict(X, raw_score=True, num_threads=max(1, procs)).astype(np.float32)


def run(table_dir, rows, fps_dir, specnb, folds, out, procs: int = 1, check: bool = False) -> dict:
    from casmi26.zero import fpn, rank, table

    start = time.time()
    table_dir, folds, out = Path(table_dir), Path(folds), Path(out)
    t = pd.read_parquet(table_dir / "table.parquet")
    info = json.loads((table_dir / "table.json").read_text()) if (table_dir / "table.json").exists() else {}
    t = t.drop(columns=[c for c in t.columns if c in (*table.E2, "fpn_bits") or c.startswith(("e2alt_", "e2n_"))])
    k = rank.Sets(t, "K")
    nb = pd.read_parquet(Path(specnb) / "specnb_rows.parquet", columns=["mol", "nb", "own", "sim"])
    smiles_of, key_of = table.library_structures(folds / "molecules.parquet")
    if rows is not None:                                               # FPNet's scores and fingerprints (casmi26.zero.fpn)
        r = pd.read_parquet(rows, columns=["mol", "smiles", "fpn", "fpn_bits"]).drop_duplicates(["mol", "smiles"])
        kt = k.t.drop(columns=[c for c in ("fpn",) if c in k.t.columns]).merge(r, on=["mol", "smiles"], how="left")
        assert len(kt) == len(k.t)
        kt["fpn_bits"] = kt["fpn_bits"].fillna(0)
        fx = pd.read_parquet(Path(fps_dir) / "fpn_fps.parquet")
        fps = np.load(Path(fps_dir) / "fpn_fps.npy", mmap_mode="r")
        row_of = {s: i for i, (s, ok) in enumerate(zip(fx["smiles"], fx["ok"])) if ok}
    else:                                                              # the kernel's form: our fingerprints, no FPNet
        kt = k.t.assign(fpn=np.nan, fpn_bits=0.0)
        fps, row_of = ours(kt["smiles"], nb, smiles_of, procs)
    _log(f"set K: {len(kt):,} rows in {len(k.starts):,} windows, {int(k.use.sum()):,} for the trees; FPNet on "
         f"{kt['fpn'].notna().mean():.1%} of the rows; neighbours of {nb['mol'].nunique():,} molecules", start)
    X = columns(kt, nb, np.asarray(fps), row_of, smiles_of, key_of)
    _log("the 31 columns", start)
    e2, chosen, gain = cross_fit(X, k, procs)
    _log(f"the trees: rounds by fold {chosen}", start)
    final = int(np.median(chosen)) if chosen else 100
    use = k.rows(k.use)
    w = np.repeat(k.weight, k.sizes)
    model, _ = _fit(X[use], k.y[use], w[use], final, procs=procs)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "e2_K.txt"))
    pd.concat([kt[["mol", "world", "gid", "key14"]].reset_index(drop=True), pd.DataFrame(X, columns=NAMES)], axis=1).to_parquet(
        out / "e2_rows.parquet", index=False)
    col = np.full(len(t), np.nan, np.float32)
    col[np.flatnonzero((t["set"] == "K").to_numpy())] = e2
    t["e2"] = col
    kt["e2"] = e2
    if check:                                                          # the checks: the rankers read them instead of e2
        for name, v in checks(X, k, e2, final, procs).items():
            c = np.full(len(t), np.nan, np.float32)
            c[np.flatnonzero((t["set"] == "K").to_numpy())] = v
            t[name] = c
        _log("the checks: e2 without the analogs, without FPNet, nested two levels", start)
    res = {"rounds": chosen, "final_rounds": final, "gain": dict(sorted(zip(NAMES, np.round(gain, 1).tolist()), key=lambda x: -x[1])),
           "frag": "frag_pars" in kt.columns, "rows": len(kt), "fpn_share": round(float(kt["fpn"].notna().mean()), 4),
           "alone": {name: fpn.alone(kt.assign(**{name: kt[c]}), name) for name, c in (("e2", "e2"), ("library", "lib_best"), ("fpnet", "fpn"))},
           "params": GBM, "seconds": round(time.time() - start, 1)}
    info["e2"] = {k_: res[k_] for k_ in ("final_rounds", "frag", "fpn_share")}
    t.to_parquet(out / "table.parquet", index=False)
    (out / "table.json").write_text(json.dumps(info, indent=1) + "\n")
    (out / "e2.json").write_text(json.dumps(res, indent=1) + "\n")
    for line in lines(res):
        print(line, flush=True)
    return res


def lines(res: dict) -> list[str]:
    out = [f"ZE2 the second engine's trees on the set K: rounds by fold {res['rounds']}, for Kaggle {res['final_rounds']}; FPNet on "
           f"{res['fpn_share']:.1%} of the rows; the pieces {'read' if res['frag'] else 'MISSING (zeros)'}; columns by gain: "
           + ", ".join(f"{n} {v:.0f}" for n, v in list(res["gain"].items())[:10])]
    a = res["alone"]
    for key in sorted(a["e2"]):
        out.append(f"ZE2 alone, set {key}: the trees {a['e2'][key]['mrr']:.3f} | the library {a['library'].get(key, {}).get('mrr', float('nan')):.3f} | "
                   f"FPNet {a['fpnet'].get(key, {}).get('mrr', float('nan')):.3f} (MRR@25 out of fold over the {a['e2'][key]['n']:,} sets that hold the answer)")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("table", "specnb", "folds", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--rows", default=None, help="FPNet's rows (casmi26.zero.fpn); without them, our fingerprints and no FPNet")
    ap.add_argument("--fps", default=None, help="FPNet's fingerprints (the folder of fpn_fps.npy), with --rows")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--checks", action="store_true", help="the columns of the checks too (e2alt_noana, e2alt_nofpn, e2n_0..4)")
    a = ap.parse_args(argv)
    run(a.table, a.rows, a.fps, a.specnb, a.folds, a.out, a.procs, a.checks)


if __name__ == "__main__":
    cli()
