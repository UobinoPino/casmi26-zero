"""FPNet on split Z: the public fingerprint model (casmi26.fpnet2, the `dec` recipe) trained as our encoder's fold copy
is, and its score of every candidate of the bench's table as one more group of the rankers' columns.

The fold copy of every base model trains on the molecules of role `train` only: never on a panel molecule, never on its
margin, so one training is honest for the whole panel (casmi26.zero.folds). FPNet trains the same way: `splits` writes
the split in the form casmi26.fpnet2 reads (splitk_assignment.parquet, splitk_eval.csv) so that its model for "fold -1"
holds out every structure that is not `train` (they are fold -1 of the assignment) and checks its checkpoints on the
panel's gold and silver molecules (fold 0 of the evaluation molecules: one choice among a dozen checkpoints, by the mean
over all of them, never by a molecule the ranker is scored on alone). The sealed molecules are fold -1 of the
assignment as well, and no evaluation molecule.

`score` (the notebook's environment: torch, RDKit and Ahmed's casmi code) gives every panel molecule of the table its
logits from the models named (the mean over them: two seeds of the recipe are one member), from the spectra of the
library that plays its query (panel.csv query_lib, at most MAX_SPEC, merged per polarity as FPNet's own bench does), and
every candidate its score f . z (f the candidate's fingerprint bits by Ahmed's code, z the logits: the log-likelihood
of the structure up to the query's constant). It writes OUT/fpn_rows.parquet (mol, smiles, fpn, fpn_bits),
OUT/fpn_fps.npy with OUT/fpn_fps.parquet (the packed fingerprints of the candidates and of every molecule of the training
file: casmi26.zero.engine2 compares candidates with the query's neighbours by them), OUT/fpn_logits.npz,
OUT/fpn_query.parquet and OUT/fpn.json. The log ends with FPNet alone against the encoder's fingerprint score on the same
sets (ZFPN).

`add` writes the table of a run with the group FPN (casmi26.zero.table.OPTIONAL["fpn"]): the score, its spread over the
set, its distance from the best of the set and the log of its place. Rows of a molecule FPNet has no spectrum for are
NaN. The rankers (casmi26.zero.rank) read the group like any other and print what the list scores without it.

    python -m casmi26.zero.fpn splits --folds SPLIT --out SPL
    python -m casmi26.zero.fpn score --table RANK/table.parquet --folds SPLIT --code CODE --pool POOL --train TRAIN
        --shared SHARED --work WORK --models M1.pt [M2.pt ...] --out OUT [--procs 30]
    python -m casmi26.zero.fpn add --from RANK --rows OUT/fpn_rows.parquet --out TABLE
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MAX_SPEC = 8                                  # the query's spectra, as the bench's table reads them
ROLE_LIB = {"gold": "enveda-np-examples", "silver": "enveda-180"}   # FPNet's own bench, where panel.csv says nothing


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the split in casmi26.fpnet2's form -----------------------------------------------------------------
def splits(folds, out) -> dict:
    """OUT/splitk_assignment.parquet: every training structure, fold 0 when the fold copy may train on it (role
    `train`), -1 otherwise (panel, margin, sealed); OUT/splitk_eval.csv: one structure per unsealed gold or silver panel
    molecule, all of them fold 0 (the checkpoint's choice)."""
    folds, out = Path(folds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(folds / "molecules.parquet", columns=["inchikey14", "metric_key", "mol", "role", "fold", "trainable"])
    m = m.dropna(subset=["inchikey14"])
    ik = m["inchikey14"].astype(str)
    key = m["metric_key"].astype(object).where(m["metric_key"].notna() & (m["metric_key"].astype(str) != ""), ik).astype(str)
    train = m["trainable"].fillna(False).astype(bool).to_numpy()
    a = pd.DataFrame({"inchikey14": ik.to_numpy(), "metric_key": key.to_numpy(), "fold": np.where(train, 0, -1).astype(np.int64)})
    a.to_parquet(out / "splitk_assignment.parquet", index=False)
    p = pd.read_csv(folds / "panel.csv", usecols=["mol", "role", "fold"])
    p = p[p["role"].isin(list(ROLE_LIB)) & (p["fold"] >= 0)]
    first = m.assign(inchikey14=ik).sort_values("inchikey14").drop_duplicates("mol")[["mol", "inchikey14"]]
    ev = p.merge(first, on="mol", how="inner")
    ev = pd.DataFrame({"metric_key": "zmol:" + ev["mol"].astype(str), "inchikey14": ev["inchikey14"].to_numpy(),
                       "role": ev["role"].to_numpy(), "fold": 0})
    ev.to_csv(out / "splitk_eval.csv", index=False)
    shared = set(a.loc[train, "metric_key"]) & set(a.loc[~train, "metric_key"])
    info = {"structures": len(a), "trainable": int(train.sum()), "held": int((~train).sum()),
            "trainable_held_for_a_shared_key": int(a.loc[train, "metric_key"].isin(shared).sum()),
            "validation": ev["role"].value_counts().to_dict()}
    (out / "splits.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


# ---- scores of the candidates ---------------------------------------------------------------------------------
def unpack(packed: np.ndarray, nbits: int) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, np.uint8), axis=1)[:, :nbits].astype(np.float32)


def score_rows(cand: pd.DataFrame, logits: dict, fps: np.ndarray, row_of: dict) -> pd.DataFrame:
    """fpn = f . z of every (mol, smiles) of `cand`: z = logits[mol], f the candidate's packed fingerprint (fps[row_of[
    smiles]]); fpn_bits its bits set. NaN where the molecule has no logits or the structure no fingerprint."""
    cand = cand[["mol", "smiles"]].drop_duplicates().reset_index(drop=True)
    fpn = np.full(len(cand), np.nan, np.float32)
    bits = np.full(len(cand), -1, np.int32)
    rows = np.array([row_of.get(s, -1) if isinstance(s, str) else -1 for s in cand["smiles"]], np.int64)
    ok = rows >= 0
    if ok.any():
        bits[ok] = np.unpackbits(fps[rows[ok]], axis=1).sum(1)
    for mol, idx in cand.groupby("mol", sort=False).indices.items():
        z = logits.get(mol)
        if z is None:
            continue
        idx = idx[ok[idx]]
        if len(idx):
            fpn[idx] = unpack(fps[rows[idx]], len(z)) @ np.asarray(z, np.float32)
    return cand.assign(fpn=fpn, fpn_bits=bits)


def alone(t: pd.DataFrame, column: str) -> dict:
    """MRR@25 of `column` alone over the sets that hold the answer (rows of a set contiguous; NaN goes last), by set,
    world and role, and the sets counted."""
    x = t[column].to_numpy(np.float64)
    x = np.where(np.isfinite(x), x, -np.inf)
    d = pd.DataFrame({"gid": t["gid"].to_numpy(), "x": x, "y": t["y"].to_numpy(np.float64)})
    best = d[d["y"] > 0].groupby("gid")["x"].max()
    d = d.merge(best.rename("xa"), left_on="gid", right_index=True, how="inner")
    rank = (d["x"] > d["xa"]).groupby(d["gid"]).sum() + 1
    rr = np.where(rank <= 25, 1.0 / rank, 0.0)
    first = t.drop_duplicates("gid").set_index("gid").loc[rank.index]
    f = pd.DataFrame({"set": first["set"].to_numpy(), "world": first["world"].to_numpy(), "role": first["role"].to_numpy(), "rr": rr})
    return {f"{s} {w} {r}": {"mrr": round(float(g["rr"].mean()), 4), "n": len(g)} for (s, w, r), g in f.groupby(["set", "world", "role"])}


def _lib_ids() -> dict:
    """{library name: the index Ahmed's data code gives it} from casmi.build.LIBS, whichever form it has."""
    try:
        from casmi import build
    except Exception:  # noqa: BLE001
        return {}
    libs = getattr(build, "LIBS", None)
    if isinstance(libs, dict):
        if all(isinstance(v, (int, np.integer)) for v in libs.values()):
            return {str(k): int(v) for k, v in libs.items()}
        return {str(v): int(k) for k, v in libs.items()}
    if isinstance(libs, (list, tuple)):
        return {str(n): i for i, n in enumerate(libs)}
    return {}


def queries(D, panel: pd.DataFrame, sid_of: dict, lib_ids: dict, max_spec: int = MAX_SPEC) -> tuple[list, pd.DataFrame]:
    """The query of every molecule of `panel` (mol, role, query_lib), as FPNet's bench builds one: its spectra of the
    query's library (any library where the name is unknown and the role names none), grouped by polarity."""
    by_sid = pd.Series(np.arange(len(D.sid))).groupby(np.asarray(D.sid)).indices
    out, rows = [], []
    for mol, role, qlib in zip(panel["mol"], panel["role"], panel["query_lib"]):
        name = qlib if isinstance(qlib, str) and qlib in lib_ids else ROLE_LIB.get(role)
        want = lib_ids.get(name) if name else None
        ids = [int(i) for s in sid_of.get(mol, []) for i in by_sid.get(int(s), [])]
        if want is not None:
            ids = [i for i in ids if int(D.lib[i]) == want]
        ids = sorted(set(ids))[:max_spec]
        groups: dict = {}
        for i in ids:
            groups.setdefault(int(D.mode[i] > 0), []).append(i)
        out.append(list(groups.values()))
        rows.append({"mol": mol, "role": role, "lib": name if want is not None else "any", "spectra": len(ids)})
    return out, pd.DataFrame(rows)


def score(table, folds, code, pool, train, shared, work, models, out, procs: int = 8, max_spec: int = MAX_SPEC) -> dict:
    from multiprocessing import Pool

    import torch

    from casmi26 import fpnet2

    start = time.time()
    table, folds, code, pool, train, shared, work, out = (Path(x).resolve() for x in (table, folds, code, pool, train, shared, work, out))
    models = [str(Path(m).resolve()) for m in models]
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(code))
    t = pd.read_parquet(table, columns=["mol", "world", "set", "gid", "y", "role", "smiles", "fp"])
    mols = pd.unique(t["mol"])
    m = pd.read_parquet(folds / "molecules.parquet", columns=["mol", "smiles", "parent", "inchikey14"])
    panel = pd.read_csv(folds / "panel.csv", usecols=["mol", "role", "query_lib"])
    panel = panel[panel["mol"].isin(set(mols))].drop_duplicates("mol").reset_index(drop=True)
    _log(f"table {table}: {len(t):,} rows, {len(mols):,} molecules ({len(panel):,} in the panel)", start)

    # ---- fingerprints: the table's candidates and every molecule of the training file (the neighbours of engine 2)
    lib_smiles = [b if isinstance(b, str) and b else a for a, b in zip(m["smiles"], m["parent"])]
    uniq = pd.unique(pd.Series([*t["smiles"].dropna().astype(str), *[s for s in lib_smiles if isinstance(s, str)]]))
    bits_path = pool / "fp_bits.npy"
    with Pool(procs, initializer=fpnet2._fp_worker_init, initargs=(str(code), None, str(bits_path))) as ex:
        got = ex.map(fpnet2._packed, list(uniq), chunksize=256)
    nbytes = (len(np.load(bits_path)) + 7) // 8
    ok = np.array([g is not None for g in got])
    fps = np.zeros((len(uniq), nbytes), np.uint8)
    if ok.any():
        fps[ok] = np.stack([g for g in got if g is not None])
    np.save(out / "fpn_fps.npy", fps)
    pd.DataFrame({"smiles": uniq, "ok": ok}).to_parquet(out / "fpn_fps.parquet", index=False)
    row_of = {s: i for i, s in enumerate(uniq) if ok[i]}
    _log(f"fingerprints: {int(ok.sum()):,} of {len(uniq):,} structures", start)

    # ---- the logits of every query
    fpnet2.setup_work(work, shared, pool, train, set())
    here = os.getcwd()
    os.chdir(work)
    try:
        from casmi import fpnet, traindata

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        D = traindata.Data("cpu", K=63, ppm=10.0, seed=0, holdout_folds=("np",))
        st = pd.read_parquet("work/train_structs.parquet", columns=["inchikey14", "sid"])
        sid_by_ik = st.groupby(st["inchikey14"].astype(str))["sid"].apply(list).to_dict()
        sid_of: dict = {}
        for mol, ik in zip(m["mol"], m["inchikey14"].astype(str)):
            sid_of.setdefault(mol, []).extend(sid_by_ik.get(ik, []))
        lib_ids = _lib_ids()
        qs, qinfo = queries(D, panel, sid_of, lib_ids, max_spec)
        ms = [fpnet.load_model(p, dev) for p in models]
        for x in ms:
            x.eval()
        b = fpnet2.Bench.__new__(fpnet2.Bench)
        b.D, b.dev, b.tokens, b.queries = D, dev, None, qs
        zs = b.logits(ms)
    finally:
        os.chdir(here)
    logits = {mol: z.float().cpu().numpy() for mol, z in zip(panel["mol"], zs) if z is not None}
    _log(f"logits: {len(logits):,} of {len(panel):,} molecules ({len(models)} models; libraries "
         + ", ".join(f"{k} {v}" for k, v in qinfo["lib"].value_counts().items()) + ")", start)
    nb = len(next(iter(logits.values()))) if logits else 0
    np.savez_compressed(out / "fpn_logits.npz", mol=np.array(list(logits), dtype=object).astype(str),
                        logits=np.stack(list(logits.values())).astype(np.float16) if logits else np.zeros((0, nb), np.float16))
    qinfo.to_parquet(out / "fpn_query.parquet", index=False)

    rows = score_rows(t, logits, fps, row_of)
    rows.to_parquet(out / "fpn_rows.parquet", index=False)
    t = t.merge(rows[["mol", "smiles", "fpn"]], on=["mol", "smiles"], how="left")
    info = {"models": models, "molecules": len(panel), "with_logits": len(logits), "rows": len(rows),
            "rows_scored": int(np.isfinite(rows["fpn"]).sum()), "libraries": qinfo["lib"].value_counts().to_dict(),
            "lib_ids_known": bool(lib_ids), "alone": {"fpn": alone(t, "fpn"), "fp": alone(t, "fp")}, "seconds": round(time.time() - start, 1)}
    (out / "fpn.json").write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def lines(info: dict) -> list[str]:
    out = [f"ZFPN {info['with_logits']:,} of {info['molecules']:,} molecules have FPNet's logits; {info['rows_scored']:,} of "
           f"{info['rows']:,} candidates scored" + ("" if info.get("lib_ids_known") else " (the library names were not found in "
                                                     "casmi.build.LIBS: gold and silver read FPNet's own libraries, bronze any)")]
    a, b = info["alone"]["fpn"], info["alone"]["fp"]
    for key in sorted(a):
        if key in b:
            out.append(f"ZFPN alone, set {key}: FPNet {a[key]['mrr']:.3f} | our encoder's fingerprint score {b[key]['mrr']:.3f} "
                       f"(MRR@25 over the {a[key]['n']:,} sets that hold the answer)")
    return out


# ---- the group of the table ----------------------------------------------------------------------------------
def columns(gid: np.ndarray, raw) -> dict:
    """FPN of every row (the rows of a set contiguous): fpn, its spread over the set, its distance from the best of the
    set, the log of its place; NaN where the row has no score."""
    from casmi26.zero import table

    starts, sizes = table.groups(gid)
    x = np.asarray(raw, np.float64)
    if not len(x):
        return {c: x.astype(np.float32) for c in table.FPN}
    rank, _, first = table._order(x, gid, starts, sizes)
    out = {"fpn": x, "fpn_z": table._spread(x, starts, sizes), "fpn_gap": x - first, "fpn_lr": np.log(rank)}
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def add(src, rows, out) -> pd.DataFrame:
    """The table of a run (src/table.parquet) with the group FPN, written to `out` with the table's note."""
    from casmi26.zero import table

    src, out = Path(src), Path(out)
    t = pd.read_parquet(src / "table.parquet")
    info = json.loads((src / "table.json").read_text()) if (src / "table.json").exists() else {}
    t = t.drop(columns=[c for c in table.FPN if c in t.columns])
    r = pd.read_parquet(rows, columns=["mol", "smiles", "fpn"]).drop_duplicates(["mol", "smiles"])
    n = len(t)
    raw = t[["mol", "smiles"]].merge(r, on=["mol", "smiles"], how="left")["fpn"].to_numpy(np.float64)
    assert len(raw) == n
    for name, v in columns(t["gid"].to_numpy(), raw).items():
        t[name] = v
    info["fpn"] = {"rows": str(rows), "from": str(src), "with_value": {k: round(float(g["fpn"].notna().mean()), 4) for k, g in t.groupby("set")}}
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "table.parquet", index=False)
    (out / "table.json").write_text(json.dumps(info, indent=1) + "\n")
    print("ZFPN table: " + ", ".join(f"set {k} {v:.1%} of the rows scored" for k, v in info["fpn"]["with_value"].items()), flush=True)
    return t


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("splits")
    s.add_argument("--folds", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    for x in ("table", "folds", "code", "pool", "train", "shared", "work", "out"):
        c.add_argument(f"--{x}", required=True)
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--procs", type=int, default=8)
    c.add_argument("--max-spec", type=int, default=MAX_SPEC)
    d = sub.add_parser("add")
    d.add_argument("--from", dest="src", required=True)
    d.add_argument("--rows", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "splits":
        print("ZFPN split: " + json.dumps(splits(a.folds, a.out)), flush=True)
    elif a.cmd == "score":
        score(a.table, a.folds, a.code, a.pool, a.train, a.shared, a.work, a.models, a.out, a.procs, a.max_spec)
    else:
        add(a.src, a.rows, a.out)


if __name__ == "__main__":
    cli()
