"""A simulator read only inside a list's block of one formula (the isomers), measured on the bench's lists.

A simulator trained for the isomers alone (cluster/zero_recipes.sh sim:iso: casmi26.zero.sim --c-same 1) is not asked
to be good on the whole list: it orders the candidates that have the formula of the list's first, inside the places
they already hold (casmi26.zero.isosim.order: -place + W z, z its value as a z-score among the block's). Here, on the
bench's lists as the stack reads them (casmi26.zero.stack.bench_lists: the sets merged by the pack's chain, with the
shipped evidence, the first DEPTH places), out of fold:

score    every candidate that shares its formula with another of its list's first DEPTH gets each named simulator's
         cosine (--sim NAME=DIR: the fold copy DIR/sim_fold.pt, which never saw the panel or its margin), the mean over
         the query's spectra as the bench reads them (casmi26.zero.frag). OUT/iso_rows.parquet (mol, key14, one column
         a simulator); kept when it was written by the same checkpoints for the same candidates.
measure  two bases: `list`, the list as it is (no stack, no xdocs), and `stack`, the list as the stack orders it (the
         set, the bonus and the lists of its stack.json, --stack; the model grown out of fold by molecule, as the
         stack's own measure). In each, the isomers of the first are ordered again by every source (the simulators
         scored, the table's column s of the run's own simulator, the columns of files: --col glacier=FILE:g) and by
         every two together, with keep 0 (the first itself may give its place to an isomer) and 1, and W of WEIGHTS.
         The gold and silver change against the list and against the base. Before that, the block's own count: in the
         lists whose answer is an isomer of the first, how often each source gives the answer its block's best value.
seen     with --seen FILE (MassSpecGym.tsv, or any table with a column smiles and/or inchikey, or a text file of keys):
         every list is `seen` when its answer is a structure of FILE (its metric key, or its InChIKey first block), in
         the folds of --seen-folds when FILE has a column fold (default train,val: the molecules GLACIER's and
         ICEBERG's public checkpoints were trained on), `unseen` otherwise. Every change is then also split in two:
         what the seen lists and what the unseen ones add to it (the two add up to the whole; a list without the answer
         in its first DEPTH adds 0 to both). A simulator that remembers what it was trained on gains on the seen lists
         only; the test's molecules of public libraries may be seen, the ones PubChem or COCONUT alone knows are not.

    python -m casmi26.zero.isocol --rank RANK --folds SPLIT --lanes BENCH --cache CACHE --out OUT --sim iso=SIMDIR
                                  [--sim NAME=DIR ...] [--col NAME=FILE:COL ...] [--stack stack.json] [--docs docs.parquet]
                                  [--gate rankers:1] [--seen MassSpecGym.tsv [--seen-folds train,val]] [--procs N]
Writes OUT/iso_rows.parquet, OUT/isocol.json. The lines to read start with ZISOCOL.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

DEPTH = 25
KEEPS = (0, 1)
WEIGHTS = (1.0, 3.0, 5.0, 8.0)
READ = ("gold", "silver")
SEEN_FOLDS = ("train", "val")                                         # the folds of MassSpecGym its simulators were trained on
STACK_DEFAULT = {"set": "docs", "bonus": 0.0, "skip_strong": False}   # the stack of 10 Dec (ZSTACK_SET=docs: every list, bonus 0)
_W: dict = {}


def _log(message: str, start: float) -> None:
    print(f"ZISOCOL [{time.time() - start:6.0f}s] {message}", flush=True)


def blocks(f: pd.DataFrame, depth: int = DEPTH) -> np.ndarray:
    """One per row of f (sorted by list and place): True for a candidate of the first `depth` places that shares its
    formula with another of them, in the same list. Whatever the order inside the first places, the isomers of the
    first are among them."""
    first = f.groupby("li", sort=False).cumcount().to_numpy() < depth
    fo = f["formula"]
    ok = fo.notna().to_numpy() & first
    n = pd.Series(np.where(ok, 1, 0)).groupby([f["li"].to_numpy(), fo.fillna("").to_numpy(dtype=object)], sort=False).transform("sum").to_numpy()
    return ok & (n >= 2)


# ---- the simulators' cosine on the candidates of the blocks ------------------------------------------------------
def _start(cache, ckpts) -> None:
    import torch

    from casmi26.zero import sim as zsim
    from casmi26.zero.encoder import Data

    torch.set_num_threads(1)                                  # a worker among many keeps to its core
    _W["data"] = Data(cache)
    _W["index"] = {m: i for i, m in enumerate(_W["data"].mols["mol"])}
    _W["scorers"] = [zsim.Scorer(p, "cpu") for p in ckpts]


def _one(job) -> tuple:
    from casmi26.zero import frag

    mol, smiles = job
    out = np.full((len(smiles), len(_W["scorers"])), np.nan, np.float32)
    try:
        data = _W["data"]
        i = _W["index"].get(mol)
        if i is None:
            return mol, out, "not in the cache"
        rows = data.query_rows(i, frag.MAX_SPEC)
        if not len(rows):
            return mol, out, "no spectrum"
        frs = [frag.pieces(s, atoms=True) for s in smiles]
        spectra, energy, inst = frag.spectra_of(data, rows), data.row_energy[rows], data.row_inst[rows]
        for k, sc in enumerate(_W["scorers"]):
            out[:, k] = sc.score(frs, spectra, energy, inst, smiles=list(smiles))
        return mol, out, None
    except Exception as err:  # noqa: BLE001  (a molecule that breaks loses its own values, not the job's)
        return mol, out, f"{type(err).__name__}: {err}"


def _ident(path) -> list:
    st = Path(path).stat()
    return [str(path), int(st.st_size), int(st.st_mtime)]


def score(f: pd.DataFrame, mask: np.ndarray, cache, sims: dict, out, procs: int = 1, start: float | None = None) -> pd.DataFrame:
    """sims {name: checkpoint}: the cosine of every candidate of the blocks (mol, key14), one column a simulator.
    Kept in OUT/iso_rows.parquet; written again when the checkpoints or the candidates differ."""
    start = time.time() if start is None else start
    out = Path(out)
    want = f.loc[mask, ["mol", "key14", "smiles"]].drop_duplicates(["mol", "key14"]).reset_index(drop=True)
    sig = {"sims": {n: _ident(p) for n, p in sims.items()}, "rows": len(want), "cache": str(cache)}
    path, meta = out / "iso_rows.parquet", out / "iso_rows.json"
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == sig:
        got = pd.read_parquet(path)
        if len(got) == len(want) and set(map(tuple, got[["mol", "key14"]].to_numpy(dtype=object))) == set(map(tuple, want[["mol", "key14"]].to_numpy(dtype=object))):
            _log(f"the cosine of {len(got):,} candidates kept from {path}: the same checkpoints, the same candidates", start)
            return got
    names = list(sims)
    jobs = [(m, g["smiles"].tolist()) for m, g in want.groupby("mol", sort=False)]
    _log(f"the cosine of {', '.join(names)} on {len(want):,} candidates of {len(jobs):,} molecules (the isomer blocks of the first {DEPTH}), {procs} workers", start)
    vals, broke, done, last = {}, {}, 0, time.time()
    if procs > 1 and len(jobs) > 1:
        with get_context("fork").Pool(procs, _start, (str(cache), [str(sims[n]) for n in names])) as pool:
            for mol, v, why in pool.imap_unordered(_one, jobs, chunksize=4):
                vals[mol] = v
                if why:
                    broke[mol] = why
                done += 1
                if time.time() - last > 120:
                    _log(f"  {done:,} of {len(jobs):,} molecules", start)
                    last = time.time()
    else:
        _start(str(cache), [str(sims[n]) for n in names])
        try:
            for job in jobs:
                mol, v, why = _one(job)
                vals[mol] = v
                if why:
                    broke[mol] = why
        finally:
            _W.clear()
    parts = []
    for m, g in want.groupby("mol", sort=False):
        part = g[["mol", "key14"]].copy()
        for k, n in enumerate(names):
            part[n] = vals[m][:, k]
        parts.append(part)
    got = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["mol", "key14", *names])
    if broke:
        first = next(iter(broke.items()))
        _log(f"{len(broke):,} molecules gave no cosine (the first: {first[0]}, {first[1]})", start)
    out.mkdir(parents=True, exist_ok=True)
    got.to_parquet(path, index=False)
    meta.write_text(json.dumps(sig, indent=1) + "\n")
    _log(f"written {path}: " + ", ".join(f"{n} known for {np.isfinite(got[n].to_numpy(np.float64)).mean():.1%}" for n in names), start)
    return got


# ---- seen: the answers a public simulator was trained on ---------------------------------------------------------
def _mk(smiles) -> list:
    from casmi26.metric import metric_key

    return [metric_key(x) for x in smiles]


def seen_keys(path, folds=SEEN_FOLDS, procs: int = 1) -> dict:
    """The structures of a table: {"metric": metric keys of its SMILES, "key14": InChIKey first blocks, "rows",
    "structures", "folds"}. A table (tsv, csv or parquet) needs a column smiles or inchikey (any case); with a column
    fold, only the rows of `folds`. A text file (.txt): one key a line, taken as both."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        keys = {x.strip() for x in path.read_text().split() if x.strip()}
        k14 = {k[:14] for k in keys}
        return {"metric": k14, "key14": k14, "rows": len(keys), "structures": len(k14), "folds": None}
    if path.suffix.lower() == ".parquet":
        t = pd.read_parquet(path)
    else:
        t = pd.read_csv(path, sep="\t" if path.suffix.lower() in (".tsv", ".tab") else ",", dtype=str, keep_default_na=False,
                        usecols=lambda c: c.lower() in ("smiles", "inchikey", "fold"))
    t.columns = [c.lower() for c in t.columns]
    if "smiles" not in t.columns and "inchikey" not in t.columns:
        raise SystemExit(f"ZISOCOL FAILED: {path} has neither a column smiles nor a column inchikey")
    kept = None
    if "fold" in t.columns and folds:
        t = t[t["fold"].astype(str).isin(set(folds))]
        kept = sorted(set(folds))
    k14 = {str(k)[:14] for k in t["inchikey"].tolist() if isinstance(k, str) and len(k) >= 14} if "inchikey" in t.columns else set()
    metric = set()
    if "smiles" in t.columns:
        smi = sorted({x for x in t["smiles"].tolist() if isinstance(x, str) and x})
        if procs > 1 and len(smi) > 1000:
            parts = [smi[i::procs] for i in range(procs)]
            with get_context("fork").Pool(procs) as pool:
                metric = {k for got in pool.map(_mk, parts) for k in got if k}
        else:
            metric = {k for k in _mk(smi) if k}
    return {"metric": metric, "key14": k14, "rows": len(t), "structures": len(metric | k14), "folds": kept}


def seen_lists(f: pd.DataFrame, n_lists: int, keys: dict) -> np.ndarray:
    """One per list: True when the answer stands in its first rows (f) and is a structure of `keys`."""
    hit = f["hit"].to_numpy(bool)
    mk = f["metric_key"].to_numpy(dtype=object)[hit] if "metric_key" in f.columns else np.full(int(hit.sum()), None, dtype=object)
    k14 = f["key14"].to_numpy(dtype=object)[hit]
    yes = np.array([(isinstance(a, str) and a in keys["metric"]) or (isinstance(b, str) and b in keys["key14"]) for a, b in zip(mk, k14)], bool)
    out = np.zeros(n_lists, bool)
    out[f["li"].to_numpy()[hit][yes]] = True
    return out


def parse(specs, what: str) -> dict:
    """'NAME=WHERE' -> {name: where}, each name once."""
    out = {}
    for spec in specs or []:
        name, _, where = str(spec).partition("=")
        if not name or not where or not name.replace("_", "").isalnum():
            raise SystemExit(f"ZISOCOL FAILED: {what} is NAME=..., not {spec!r}")
        if name in out:
            raise SystemExit(f"ZISOCOL FAILED: {what} names {name} twice")
        out[name] = where
    return out


def values(f: pd.DataFrame, rows: pd.DataFrame, cols: dict) -> dict:
    """{source: one value per row of f}: the simulators of rows (mol, key14), the table's column s (when the lists have
    it), and the columns of files ({name: FILE:COL}, by mol and key14 or key)."""
    from casmi26.zero import lanes

    idx = pd.MultiIndex.from_arrays([f["mol"].to_numpy(dtype=object), f["key14"].to_numpy(dtype=object)])
    got = {}
    by = rows.drop_duplicates(["mol", "key14"]).set_index(["mol", "key14"])
    for n in [c for c in rows.columns if c not in ("mol", "key14")]:
        got[n] = by[n].reindex(idx).to_numpy(np.float64)
    if "s" in f.columns and "s" not in got:
        got["s"] = f["s"].to_numpy(np.float64)
    for n, where in cols.items():
        path, _, col = where.rpartition(":")
        ev = pd.read_parquet(path)
        if col not in ev.columns:
            raise SystemExit(f"ZISOCOL FAILED: {path} has no column {col} (it has {', '.join(ev.columns)})")
        key = "key14" if "key14" in ev.columns else "key"
        ev = ev.drop_duplicates(["mol", key]).set_index(["mol", key])[col]
        k = f["key14"].to_numpy(dtype=object) if key == "key14" else lanes._keys(f["key14"].to_numpy(dtype=object), f["smiles"].to_numpy(dtype=object))
        got[n] = ev.reindex(pd.MultiIndex.from_arrays([f["mol"].to_numpy(dtype=object), np.asarray(k, dtype=object)])).to_numpy(np.float64)
    return got


# ---- the measure ---------------------------------------------------------------------------------------------------
def stack_order(f: pd.DataFrame, L: pd.DataFrame, use: dict, procs: int = 1, rounds: int | None = None) -> np.ndarray:
    """Every row's place in its list (0-based) after the stack of `use` (set, bonus, skip_strong), the model grown out of
    fold by molecule as casmi26.zero.stack.fit measures it."""
    from casmi26.zero import stack

    s = stack.setup(f, L)
    cols = stack.names(use["set"])
    X = stack.features(f, cols)
    pred = stack.oof(X, cols, s, procs, stack.ROUNDS if rounds is None else rounds)
    scored = np.isfinite(pred)
    touch = scored & ~(np.repeat(s["strong"], s["size"]) & bool(use.get("skip_strong")))
    return stack.ordered(np.where(scored, pred, 0.0), s["g"], float(use.get("bonus", 0.0)), touch)


def answer_places(f: pd.DataFrame, n_lists: int, place: np.ndarray, value: np.ndarray | None = None, w: float = 0.0, keep: int = 0) -> np.ndarray:
    """The answer's place in every list (0-based; -1 when the first DEPTH do not hold it): the rows in the order `place`
    gives, then, with value ([rows] or [rows, sources]), the isomers of the first past `keep` ordered again
    (casmi26.zero.isosim.order with W w)."""
    from casmi26.zero import isosim

    g = f["li"].to_numpy()
    hit = f["hit"].to_numpy(bool)
    out = np.full(n_lists, -1, np.int64)
    if value is None:
        low = pd.Series(place[hit]).groupby(g[hit]).min()
        out[low.index.to_numpy()] = low.to_numpy()
        return out
    form = f["formula"].to_numpy(dtype=object)
    v = np.asarray(value, np.float64).reshape(len(f), -1)
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, np.int64)
    ends = np.r_[start[1:], len(g)]
    for a, b in zip(start, ends):
        h = hit[a:b]
        if not h.any():
            continue
        p = place[a:b]
        o = np.argsort(p, kind="stable")                      # the list's rows in the base's order
        fo = [x if isinstance(x, str) else None for x in form[a:b][o]]
        idx = isosim.order(fo, v[a:b][o], w, keep, iso=True)
        new = np.empty(len(idx), np.int64)
        new[idx] = np.arange(len(idx))                        # where each base position ends
        out[g[a]] = int(new[np.flatnonzero(h[o])].min())
    return out


def block_count(f: pd.DataFrame, place: np.ndarray, vals: dict, keep: int = 0, only: np.ndarray | None = None) -> dict:
    """In the lists whose answer is an isomer of the first past `keep` (in the base's order, with at least one other
    isomer there): how often the base itself puts the answer first among them, and how often each source gives it the
    block's best value (ties count as shared; a candidate without a value is never the best); then the same in the lists
    where another isomer stands first in the block (`wrong`: the errors a source could mend). only: one flag per list,
    the lists counted (left out: every list)."""
    g = f["li"].to_numpy()
    hit = f["hit"].to_numpy(bool)
    form = f["formula"].to_numpy(dtype=object)
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, np.int64)
    ends = np.r_[start[1:], len(g)]
    n, base_first, best, known = 0, 0.0, {k: 0.0 for k in vals}, {k: 0 for k in vals}
    wrong, best_wrong = 0, {k: 0.0 for k in vals}
    for a, b in zip(start, ends):
        if not hit[a:b].any() or (only is not None and not only[g[a]]):
            continue
        o = a + np.argsort(place[a:b], kind="stable")
        f0 = form[o[0]]
        if not isinstance(f0, str):
            continue
        blk = [r for j, r in enumerate(o) if j >= keep and form[r] == f0]
        ans = [r for r in blk if hit[r]]
        if len(blk) < 2 or not ans:
            continue
        n += 1
        base_first += float(hit[blk[0]])
        wrong += int(not hit[blk[0]])
        for k, v in vals.items():
            x = v[blk]
            if not np.isfinite(x).any():
                continue
            known[k] += 1
            top = np.nanmax(x)
            tied = np.isfinite(x) & (x >= top - 1e-9)
            a_best = any(np.isfinite(v[r]) and v[r] >= top - 1e-9 for r in ans)
            best[k] += (1.0 / tied.sum()) if a_best else 0.0
            if not hit[blk[0]]:
                best_wrong[k] += (1.0 / tied.sum()) if a_best else 0.0
    return {"lists": n, "base_first": round(base_first / max(n, 1), 4), "best": {k: round(best[k] / max(n, 1), 4) for k in vals},
            "known": {k: known[k] for k in vals}, "wrong": wrong, "best_wrong": {k: round(best_wrong[k] / max(wrong, 1), 4) for k in vals}}


def run(rank_dir, folds, lanes, cache, out, sims: dict, cols: dict | None = None, stack_json=None, docs=None, procs: int = 1, chain=None,
        weights=WEIGHTS, keeps=KEEPS, rounds: int | None = None, seen=None, seen_folds=SEEN_FOLDS) -> dict:
    from casmi26.zero import errs, stack

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = cols or {}
    for n, p in sims.items():
        if not Path(p).is_file():
            raise SystemExit(f"ZISOCOL FAILED: no checkpoint {p} for the simulator {n}")
    if seen is not None and not Path(seen).is_file():
        raise SystemExit(f"ZISOCOL FAILED: --seen {seen} is not there")
    use = dict(STACK_DEFAULT)
    if stack_json:
        got = json.loads(Path(stack_json).read_text())
        use = {k: got.get(k, use[k]) for k in use}
    f, L, board, now, _, told = stack.bench_lists(rank_dir, folds, lanes, docs, procs, chain, start)
    if use["set"] == "docs" and not told["docs"]:
        raise SystemExit("ZISOCOL FAILED: the stack reads the documentation (set docs): it needs --docs")
    mask = blocks(f)
    _log(f"the lists: {len(L):,}, {len(f):,} rows in their first {DEPTH}; {mask.mean():.1%} of them share their formula with another of their list", start)
    rows = score(f, mask, cache, sims, out, procs, start) if sims else pd.DataFrame(columns=["mol", "key14"])
    vals = values(f, rows, cols)
    vals = {k: np.where(mask, v, np.nan) for k, v in vals.items()}   # a value is read inside a block only
    names = list(vals)
    official = errs.rr(now + 1)
    rank_place = f["rank"].to_numpy(np.int64) - 1
    bases = {"list": rank_place}
    _log(f"the stack: the set {use['set']}, bonus {float(use['bonus']):g}, {'the weak lists only' if use['skip_strong'] else 'every list'}"
         f"{' (of ' + str(stack_json) + ')' if stack_json else ' (the one of 10 Dec)'}, grown out of fold", start)
    bases["stack"] = stack_order(f, L, use, procs, rounds)
    res = {"rank": str(rank_dir), "lists": int(len(L)), "rows": int(len(f)), "in_blocks": float(mask.mean()), "stack": use, "sims": {n: str(p) for n, p in sims.items()},
           "cols": cols, "sources": names, "bases": {}, "blocks": {}, "grid": {}}
    parts = {}
    if seen is not None:
        sk = seen_keys(seen, seen_folds, procs)
        seen_l = seen_lists(f, len(L), sk)
        parts = {"seen": seen_l, "unseen": ~seen_l}
        found = np.zeros(len(L), bool)
        found[f["li"].to_numpy()[f["hit"].to_numpy(bool)]] = True
        role = L["role"].to_numpy(dtype=object)
        res["seen"] = {"file": str(seen), "folds": sk["folds"], "rows": sk["rows"], "structures": sk["structures"],
                       "lists": {r: {"answer_listed": int((found & (role == r)).sum()), "seen": int((seen_l & (role == r)).sum())} for r in READ}}
        _log(f"seen: {sk['structures']:,} structures of {seen} ({sk['rows']:,} rows" + (f", folds {','.join(sk['folds'])}" if sk["folds"] else "")
             + "); the lists whose answer is in their first rows and is one of them: "
             + ", ".join(f"{r} {v['seen']:,} of {v['answer_listed']:,}" for r, v in res["seen"]["lists"].items()), start)

    def cell(place) -> dict:
        d = errs.rr(place + 1) - official
        c = {r: {"change": round(board(d, r), 4), "worlds": {k: round(v, 4) for k, v in board.worlds(d, r).items()}} for r in READ}
        for p, m in parts.items():
            for r in READ:
                c[r][p] = round(board(d, r, only=m), 4)
        return c

    def split(c, d_base=None) -> str:
        """' || seen gold .. silver .. | unseen ..': the part of each change the seen and the unseen lists add."""
        if not parts:
            return ""
        return " || " + " | ".join(p + " " + " ".join(f"{r} {(board(d_base, r, only=m) if d_base is not None else c[r][p]):+.4f}" for r in READ)
                                   for p, m in parts.items())

    print("ZISOCOL the bases, against the list as it is (no stack, no xdocs): gold and silver on the board as the bench measures it", flush=True)
    base_rr = {}
    for b, place in bases.items():
        ap = answer_places(f, len(L), place)
        base_rr[b] = errs.rr(ap + 1)
        res["bases"][b] = c = cell(ap)
        print(f"ZISOCOL base {b:<5}: " + " | ".join(f"{r} {c[r]['change']:+.4f} (" + " ".join(f"{k} {v:+.3f}" for k, v in c[r]["worlds"].items()) + ")" for r in READ)
              + split(c), flush=True)
    for b, place in bases.items():
        for keep in keeps:
            for p, m in [("", None)] + [(f" ({p} lists)", m) for p, m in parts.items()]:
                res["blocks"][f"{b}, keep {keep}{p}"] = bc = block_count(f, place, vals, keep, m)
                print(f"ZISOCOL the blocks, base {b}, keep {keep}{p}: in {bc['lists']:,} lists the answer is an isomer of the first at the places {keep + 1}-{DEPTH} "
                      f"with another isomer there; the base puts it first among them in {bc['base_first']:.1%}; it has the block's best value by "
                      + ", ".join(f"{k} in {bc['best'][k]:.1%} (a value in {bc['known'][k]:,})" for k in names)
                      + f"; in the {bc['wrong']:,} where another isomer stands first among them, by " + ", ".join(f"{k} in {bc['best_wrong'][k]:.1%}" for k in names), flush=True)
    groups = {n: (n,) for n in names}
    for a, b in combinations(names, 2):
        groups[f"{a}+{b}"] = (a, b)
    print("ZISOCOL the isomers of the first ordered again inside their block by -place + W z: the change against the list as it is "
          "(and, after `|`, against the base)", flush=True)
    for b, place in bases.items():
        best = {}
        for label, srcs in groups.items():
            v = np.column_stack([vals[s] for s in srcs])
            for keep in keeps:
                for w in weights:
                    ap = answer_places(f, len(L), place, v, w, keep)
                    c = cell(ap)
                    d_base = errs.rr(ap + 1) - base_rr[b]
                    for r in READ:
                        c[r]["vs_base"] = round(board(d_base, r), 4)
                        for p, m in parts.items():
                            c[r][f"vs_base_{p}"] = round(board(d_base, r, only=m), 4)
                    c["moved_up"] = int((errs.rr(ap + 1) > base_rr[b]).sum())
                    c["moved_down"] = int((errs.rr(ap + 1) < base_rr[b]).sum())
                    key = f"{b} | {label} | keep {keep} | W {w:g}"
                    res["grid"][key] = c
                    if label not in best or (c["gold"]["vs_base"], c["silver"]["vs_base"]) > (best[label][1]["gold"]["vs_base"], best[label][1]["silver"]["vs_base"]):
                        best[label] = (key, c)
                    if len(srcs) == 1:
                        print(f"ZISOCOL {key:<34}: " + " | ".join(f"{r} {c[r]['change']:+.4f} | {c[r]['vs_base']:+.4f}" for r in READ)
                              + f" | answers up {c['moved_up']:,}, down {c['moved_down']:,}" + split(c, d_base), flush=True)
        for label, (key, c) in best.items():
            print(f"ZISOCOL best of {label} on the base {b}: {key.split(' | ', 2)[2]}: " + ", ".join(f"{r} {c[r]['vs_base']:+.4f} against the base" for r in READ)
                  + ("" if not parts else " || " + " | ".join(p + " " + " ".join(f"{r} {c[r]['vs_base_' + p]:+.4f}" for r in READ) for p in parts)), flush=True)
    res["seconds"] = round(time.time() - start, 1)
    (out / "isocol.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    _log(f"done: {out / 'isocol.json'}", start)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim", action="append", default=[], help="NAME=DIR: the simulator of DIR/sim_fold.pt (or NAME=FILE.pt)")
    ap.add_argument("--col", action="append", default=[], help="NAME=FILE:COL: a file's column (mol, key14 or key, COL), like GLACIER's")
    ap.add_argument("--stack", default=None, help="the stack.json whose set, bonus and lists the base `stack` takes (left out: docs, bonus 0, every list)")
    ap.add_argument("--docs", default=None)
    ap.add_argument("--gate", default=None, help="BY:STRENGTH, the pack's chain (left out: the constants of rank.json)")
    ap.add_argument("--seen", default=None, help="a table of the structures a simulator was trained on (MassSpecGym.tsv): every change split by seen and unseen answers")
    ap.add_argument("--seen-folds", default=",".join(SEEN_FOLDS), help="with a column fold in --seen, the folds kept (empty: every row)")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    sims = {n: (Path(p) / "sim_fold.pt" if Path(p).is_dir() else Path(p)) for n, p in parse(a.sim, "--sim").items()}
    cols = parse(a.col, "--col")
    for n, where in cols.items():
        if ":" not in where or n in sims:
            raise SystemExit(f"ZISOCOL FAILED: --col is NAME=FILE:COL with a name of its own, not {n}={where}")
    chain = None
    if a.gate:
        by, _, strength = a.gate.partition(":")
        if by not in ("columns", "rankers") or not 0 < float(strength or 1) <= 1:
            raise SystemExit(f"ZISOCOL FAILED: --gate is BY:STRENGTH, BY columns or rankers, not {a.gate}")
        chain = (by, float(strength or 1))
    run(a.rank, a.folds, a.lanes, a.cache, a.out, sims, cols, a.stack, a.docs, a.procs, chain,
        seen=a.seen, seen_folds=tuple(x for x in a.seen_folds.split(",") if x))


if __name__ == "__main__":
    main()
