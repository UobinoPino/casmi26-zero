"""The simulator S specialised on the query's neighbours (the plan's S1 of 6 December): what SPARC does at test time,
with the last layers of S only.

S reads a candidate's structure and the conditions of a spectrum; it never sees what was measured for molecules like
the query. Here, for each query, the molecules of the training file most like its likely answers lend their measured
spectra. Likely answers: the first candidates by S itself (--top of them), the likeness the Tanimoto of the pipeline's
fingerprint (casmi26.zero.fp), the best over those candidates. A neighbour needs a spectrum with one of the query's
adducts; with --inst-first those with a spectrum of the query's instrument come first. Of each neighbour, the spectra
of the query's adducts and instrument, at the energies nearest the query's, at most k_spec of them.
The part of S after its transformer (the conditions, the scale and shift they give the pieces, the head that shares the
intensity) takes a few steps of Adam on them, each neighbour weighted by softmax(likeness / tau), and the query's
candidates are scored by S so updated. One neighbour in four (by rank) is held out of the steps: when the update does
not raise their cosine, S stays as it was for that query (the measure also says what S would give without this check). The structure side (graph network and transformer) never
moves, so every neighbour and every candidate is read once, and the steps cost little.

The measure (this module's command): on the margin's molecules with their hard negatives (casmi26.zero.mine), the very
judge the simulator's training reports (the same draw of molecules for the same --select, --rank-select and seed), S as
it is against S specialised, for every setting asked (--steps x --lr). With --by truth as well, the neighbours of the
answer itself: not a thing the test allows, the most neighbours can give. A neighbour is never a molecule with the
answer's own fingerprint. Every query runs on one core, so the time per query is what a Kaggle core would take.

    python -m casmi26.zero.sadapt --cache CACHE --folds SPLIT --neg MINE --ckpt SIM_FOLD.PT --structs DIR --out OUT
        [--select 2000] [--rank-select 600] [--seed 0] [--by top,truth] [--top 5] [--k 64] [--steps 5,20]
        [--lr 3e-4,1e-3,3e-3] [--tau 0.1] [--inst-first 1] [--procs 28] [--limit N]
DIR is where the training file's structures are cut (casmi26.zero.sim structures; cut here when missing). Writes
OUT/sadapt.json and OUT/sadapt_queries.parquet; the log ends with the lines to read (ZSADAPT). Nothing is changed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import fp, frag, sim
from casmi26.zero.encoder import Data

HEAD = ("adduct", "inst", "energy", "film", "head")   # the modules of S after its transformer: the ones that move
HOLD = 4                    # one neighbour in HOLD (by rank) is held out of the steps
MIN_NEIGHBOURS = 8          # fewer neighbours than this: S stays as it was
SAME = 0.999                # a molecule this alike to the answer is never its neighbour
BINS = (0.0, 0.4, 0.6, 0.8, 1.01)
POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
_S: dict = {}


def log(message: str) -> None:
    print(f"[zsadapt {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---- neighbours -------------------------------------------------------------------------------------------------
def popcount(packed: np.ndarray) -> np.ndarray:
    return POP[packed].sum(1, dtype=np.int32)


def tanimoto(q: np.ndarray, bank: np.ndarray, bank_pop: np.ndarray) -> np.ndarray:
    """[len(q), len(bank)] float32: the Tanimoto of packed fingerprints (casmi26.zero.fp)."""
    q = np.atleast_2d(np.asarray(q, np.uint8))
    out = np.empty((len(q), len(bank)), np.float32)
    qp = popcount(q)
    for i, x in enumerate(q):
        inter = POP[np.bitwise_and(bank, x)].sum(1, dtype=np.int32)
        out[i] = inter / np.maximum(qp[i] + bank_pop - inter, 1)
    return out


def masks(data: Data, mols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([mols] int64, [mols] int64): the adducts and the instruments of the spectra each molecule lends (rows_for), as bits."""
    ad, ins = np.zeros(len(data.mols), np.int64), np.zeros(len(data.mols), np.int64)
    for m in mols:
        r = sim.rows_for(data, int(m))
        ad[m] = np.bitwise_or.reduce(np.left_shift(1, data.row_adduct[r].astype(np.int64))) if len(r) else 0
        ins[m] = np.bitwise_or.reduce(np.left_shift(1, data.row_inst[r].astype(np.int64))) if len(r) else 0
    return ad[mols], ins[mols]


def choose(likeness: np.ndarray, ad_ok: np.ndarray, inst_ok: np.ndarray, k: int, inst_first: bool) -> np.ndarray:
    """The positions in the pool of the query's k neighbours, the first first: the most alike among those with one of
    the query's adducts, those with its instrument before the others when inst_first. likeness < 0: never."""
    ok = ad_ok & (likeness >= 0)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return idx
    key = likeness[idx] + (2.0 * inst_ok[idx] if inst_first else 0.0)
    take = min(k, len(idx))
    top = np.argpartition(-key, take - 1)[:take]
    return idx[top[np.lexsort((idx[top], -key[top]))]]


def support_rows(data: Data, mol: int, adducts: np.ndarray, inst: int, energy: float, k: int) -> np.ndarray:
    """The spectra a neighbour lends: of the query's adducts (when it has any), of its instrument first, at the energies
    nearest the query's; at most k."""
    rows = sim.rows_for(data, mol)
    if not len(rows):
        return rows
    ok = np.isin(data.row_adduct[rows], adducts)
    if ok.any():
        rows = rows[ok]
    en = data.row_energy[rows]
    far = np.where(en >= 0, np.abs(en - energy), 1e4) if energy >= 0 else np.zeros(len(rows))
    return rows[np.lexsort((rows, far, data.row_inst[rows] != inst))[:k]]


# ---- S read once, its last layers moved ----------------------------------------------------------------------------
def head_params(model) -> list:
    """The parameters that move (HEAD); every other one is frozen."""
    model.requires_grad_(False)
    out = []
    for name, p in model.named_parameters():
        if name.split(".")[0] in HEAD:
            p.requires_grad_(True)
            out.append(p)
    return out


def specs_of(spectra: list, energy, inst) -> list:
    out = []
    for (mz, it, adduct, prec), en, ins in zip(spectra, energy, inst):
        pmz, sq = sim.peaks_of(mz, it, prec)
        if len(pmz):
            out.append((pmz, sq, int(adduct), float(prec), float(en), int(ins)))
    return out


def read_candidates(model, structs: list, specs: list, batch: int = 64) -> list:
    """[(positions, batch, piece states)]: every candidate against every spectrum of the query, its structure read once
    (what casmi26.zero.sim.score_structs does, with the states kept)."""
    import torch

    cfg = model.cfg
    order = sorted((i for i, s in enumerate(structs) if s is not None), key=lambda i: len(structs[i].mask))
    out = []
    with torch.no_grad():
        for a in range(0, len(order), batch):
            part = order[a : a + batch]
            exs = [sim.expand(structs[i], cfg) for i in part]
            sb, um = sim.collate_structs(exs)
            b = sim.to_torch({**sb, **sim.collate_pairs(exs, [(j, *s) for j in range(len(part)) for s in specs], um, cfg)})
            out.append((np.asarray(part, np.int64), b, model.pieces(b).float()))
    return out


def score_read(model, read: list, n: int, n_spec: int) -> np.ndarray:
    """[candidates] float32: the mean cosine over the query's spectra, from the states read_candidates kept."""
    import torch

    out = np.full(n, np.nan, np.float32)
    with torch.no_grad():
        for part, b, h in read:
            cos = sim.similarity(model.shares(h, b), b["sp_slot"], b["pk"], bool(model.cfg.entropy))
            out[part] = cos.float().view(len(part), n_spec).mean(1).numpy()
    return out


def read_supports(model, structs: list, rows: list, weights: np.ndarray, data: Data, batch: int = 32) -> list:
    """[(batch, piece states, weight of every pair)]: the neighbours, each with its own spectra."""
    import torch

    out = []
    for a in range(0, len(structs), batch):
        b = sim.make_batch(structs[a : a + batch], rows[a : a + batch], data, model.cfg)
        if b is None:
            continue
        bt = sim.to_torch(b)
        with torch.no_grad():
            h = model.pieces(bt).float()
        out.append((bt, h, torch.as_tensor(np.asarray(weights[a : a + batch], np.float32))[bt["p_mol"]]))
    return out


def _cos(model, b, h):
    return sim.similarity(model.shares(h, b), b["sp_slot"], b["pk"], bool(model.cfg.entropy))


def mean_cos(model, items: list) -> float:
    import torch

    num = den = 0.0
    with torch.no_grad():
        for b, h, w in items:
            num += float((w * _cos(model, b, h)).sum())
            den += float(w.sum())
    return num / den if den > 0 else float("nan")


def adapt(model, params: list, train: list, steps: int, lr: float) -> list:
    """Steps of Adam on the weighted 1 - cosine of the neighbours' spectra. Returns the parameters as they were."""
    import torch

    start = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr)
    den = float(sum(float(w.sum()) for _, _, w in train))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = sum((w * (1.0 - _cos(model, b, h))).sum() for b, h, w in train) / max(den, 1e-12)
        if not bool(torch.isfinite(loss)):
            break
        loss.backward()
        opt.step()
    return start


def restore(params: list, start: list) -> None:
    import torch

    with torch.no_grad():
        for p, s in zip(params, start):
            p.copy_(s)


# ---- the judge's queries -------------------------------------------------------------------------------------------
def judged_mols(data: Data, st, select: int, rank_select: int, seed: int) -> np.ndarray:
    """The margin's molecules the simulator's fold copy is judged on (casmi26.zero.sim.train draws them so)."""
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero((data.mol_role == "margin") & st.has() & (np.diff(data.mol_off) > 0))
    if not len(margin):
        return margin
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False))
    return np.sort(rng.choice(sel, min(rank_select, len(sel)), replace=False))


def _set_one(job) -> dict | None:
    i, smiles, kind = job
    data, cfg = _S["data"], _S["cfg"]
    frs = [frag.pieces(s, atoms=True) for s in smiles]
    keep = np.array([len(f) > 0 for f in frs], bool)
    rows = data.query_rows(i, frag.MAX_SPEC)
    if not keep[0] or keep.sum() < 2 or not len(rows):
        return None
    kept = [s for s, k in zip(smiles, keep) if k]
    return {"mol": int(i), "smiles": kept, "structs": [sim.struct(sim.pieces_for(s, cfg, f), cfg) for s, f in zip(kept, (f for f, k in zip(frs, keep) if k))],
            "spectra": frag.spectra_of(data, rows), "energy": data.row_energy[rows], "inst": data.row_inst[rows],
            "adduct": data.row_adduct[rows], "kind": np.asarray(kind)[keep]}


def query_sets(data: Data, folds, neg, mols: np.ndarray, cfg, procs: int = 1) -> list:
    """For molecules of the cache: their own structure and their hard negatives (those a fold copy may see), cut, with
    the query the bench asks (casmi26.zero.sim.rank_sets, with the structures as written)."""
    names = data.mols["mol"].to_numpy(dtype=object)
    truth = sim.truths(folds).reindex(names[mols]).to_numpy(dtype=object)
    ng = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles", "blocked"])
    ng = ng[~ng["blocked"].to_numpy(bool) & ng["mol"].isin(set(names[mols]))]
    by = {m: g for m, g in ng.groupby("mol", sort=False)}
    jobs = [(int(i), [t, *by[names[i]]["smiles"].tolist()], np.r_[0, by[names[i]]["kind"].to_numpy(np.int64)])
            for i, t in zip(mols, truth) if isinstance(t, str) and names[i] in by]
    _S.update(data=data, cfg=cfg)
    try:
        if procs > 1 and len(jobs) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs) as pool:
                got = pool.map(_set_one, jobs, chunksize=4)
        else:
            got = [_set_one(j) for j in jobs]
    finally:
        _S.pop("cfg", None)
    return [g for g in got if g is not None]


# ---- one query ---------------------------------------------------------------------------------------------------
def _init(ckpt: str, threads: int) -> None:
    import torch

    torch.set_num_threads(max(1, threads))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = sim.build_model(sim.Config(**state["cfg"]))
    model.load_state_dict(state["model"])
    model.eval()
    _S.update(model=model, params=head_params(model))


def settings_of(steps: list, lrs: list) -> list:
    return [(int(s), float(lr)) for s in steps for lr in lrs]


def name_of(by: str, steps: int, lr: float) -> str:
    return f"{by}|{steps}|{lr:g}"


def run_query(s: dict) -> dict:
    """S as it is and S specialised, for every way of choosing the neighbours and every setting, on one query."""
    model, params, data, opt = _S["model"], _S["params"], _S["data"], _S["opt"]
    t0 = time.time()
    specs = specs_of(s["spectra"], s["energy"], s["inst"])
    n = len(s["structs"])
    out: dict = {"mol": s["mol"], "candidates": n}
    if not specs:
        return out
    read = read_candidates(model, s["structs"], specs)
    base = score_read(model, read, n, len(specs))
    out["base"] = sim._standing(np.nan_to_num(base, nan=-1.0))
    out["t_read"] = time.time() - t0
    pool, pool_fp, pool_pop, pool_ad, pool_inst = (_S[k] for k in ("pool", "pool_fp", "pool_pop", "pool_ad", "pool_inst"))
    fps = [fp.packed(x) for x in s["smiles"]]
    if fps[0] is None:
        return out
    same = tanimoto(fps[0], pool_fp, pool_pop)[0] >= SAME           # the answer's own fingerprint: never a neighbour
    adducts = np.unique(s["adduct"])
    q_ad = int(np.bitwise_or.reduce(np.left_shift(1, adducts.astype(np.int64))))
    insts, counts = np.unique(s["inst"], return_counts=True)
    inst = int(insts[np.argmax(counts)])
    known = s["energy"][s["energy"] >= 0]
    energy = float(np.median(known)) if len(known) else -1.0
    ad_ok, inst_ok = (pool_ad & q_ad) != 0, ((pool_inst >> inst) & 1).astype(bool)
    for by in opt["by"]:
        t1 = time.time()
        if by == "top":
            order = np.argsort(-np.nan_to_num(base, nan=-np.inf), kind="stable")[: opt["top"]]
        else:
            order = np.array([0])
        q = [fps[j] for j in order if fps[j] is not None]
        if not q:
            continue
        like = tanimoto(np.stack(q), pool_fp, pool_pop).max(0)
        like[same] = -1.0
        pick = choose(like, ad_ok, inst_ok, opt["k"], opt["inst_first"])
        out[f"{by}|near"] = float(like[pick[0]]) if len(pick) else 0.0
        out[f"{by}|neighbours"] = int(len(pick))
        out[f"{by}|same_inst"] = float(inst_ok[pick].mean()) if len(pick) else 0.0
        if len(pick) < MIN_NEIGHBOURS:
            for steps, lr in opt["settings"]:
                out[name_of(by, steps, lr)] = (*out["base"], 0, float("nan"), float("nan"), *out["base"])
            continue
        mols = pool[pick]
        a = np.exp((like[pick] - like[pick].max()) / opt["tau"])
        a = a / a.sum()
        structs = [_S["st"].get(int(m)) for m in mols]
        rows = [support_rows(data, int(m), adducts, inst, energy, model.cfg.k_spec) for m in mols]
        held = (np.arange(len(mols)) % HOLD) == HOLD - 1
        train = read_supports(model, [x for x, h in zip(structs, held) if not h], [r for r, h in zip(rows, held) if not h], a[~held], data)
        val = read_supports(model, [x for x, h in zip(structs, held) if h], [r for r, h in zip(rows, held) if h], a[held], data)
        out[f"{by}|t_neighbours"] = time.time() - t1
        before = mean_cos(model, val)
        for steps, lr in opt["settings"]:
            t2 = time.time()
            start = adapt(model, params, train, steps, lr)
            after = mean_cos(model, val)
            kept = bool(np.isfinite(after) and np.isfinite(before) and after > before)
            moved = score_read(model, read, n, len(specs))
            restore(params, start)
            free = sim._standing(np.nan_to_num(moved, nan=-1.0))         # what S would say without the check
            out[name_of(by, steps, lr)] = (*(free if kept else out["base"]), int(kept), before, after, *free)
            out[f"{name_of(by, steps, lr)}|t"] = time.time() - t2
    out["t"] = time.time() - t0
    return out


def _run_one(i: int) -> dict:
    return run_query(_S["sets"][i])


# ---- the measure ---------------------------------------------------------------------------------------------------
def summarise(got: list, opt: dict) -> dict:
    ok = [g for g in got if "base" in g]
    res: dict = {"queries": len(ok)}
    if not ok:
        return res
    base = np.array([g["base"] for g in ok], np.float64)
    res["base"] = {"mrr": float(base[:, 0].mean()), "first": float(base[:, 1].mean())}
    res["settings"] = {}
    for by in opt["by"]:
        near = np.array([g.get(f"{by}|near", 0.0) for g in ok])
        res[f"{by}|near"] = {"mean": float(near.mean()), "share_over_0.6": float((near >= 0.6).mean()),
                             "neighbours": float(np.mean([g.get(f"{by}|neighbours", 0) for g in ok])),
                             "same_inst": float(np.mean([g.get(f"{by}|same_inst", 0.0) for g in ok]))}
        for steps, lr in opt["settings"]:
            key = name_of(by, steps, lr)
            v = np.array([g.get(key, (*g["base"], 0, np.nan, np.nan, *g["base"])) for g in ok], np.float64)
            gain = v[:, 4] - v[:, 3]
            bins = {}
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                sel = (near >= lo) & (near < hi)
                if sel.any():
                    bins[f"{lo:g}-{min(hi, 1):g}"] = {"queries": int(sel.sum()), "mrr_base": float(base[sel, 0].mean()), "mrr": float(v[sel, 0].mean()),
                                                     "first_base": float(base[sel, 1].mean()), "first": float(v[sel, 1].mean())}
            res["settings"][key] = {"by": by, "steps": steps, "lr": lr, "mrr": float(v[:, 0].mean()), "first": float(v[:, 1].mean()),
                                    "mrr_unchecked": float(v[:, 5].mean()), "first_unchecked": float(v[:, 6].mean()),
                                    "kept": float(v[:, 2].mean()), "held_before": float(np.nanmean(v[:, 3])) if np.isfinite(v[:, 3]).any() else None,
                                    "held_after": float(np.nanmean(v[:, 4])) if np.isfinite(v[:, 4]).any() else None,
                                    "held_gain": float(np.nanmean(gain)) if np.isfinite(gain).any() else None,
                                    "better": int((v[:, 0] > base[:, 0] + 1e-9).sum()), "worse": int((v[:, 0] < base[:, 0] - 1e-9).sum()),
                                    "by_nearest": bins, "seconds": float(np.mean([g.get(f"{key}|t", 0.0) for g in ok]))}
    res["seconds"] = {"read": float(np.mean([g.get("t_read", 0.0) for g in ok])),
                      **{f"{by}|neighbours": float(np.mean([g.get(f"{by}|t_neighbours", 0.0) for g in ok])) for by in opt["by"]},
                      "query": float(np.mean([g.get("t", 0.0) for g in ok]))}
    return res


def lines(res: dict) -> list[str]:
    out = []
    if not res.get("queries"):
        return ["ZSADAPT no query could be judged"]
    b = res["base"]
    out.append(f"ZSADAPT judge: {res['queries']:,} margin molecules against their hard negatives; S as it is: the answer first "
               f"{b['first']:.1%}, MRR {b['mrr']:.4f}")
    best = None
    for key, r in res["settings"].items():
        d_first, d_mrr = r["first"] - b["first"], r["mrr"] - b["mrr"]
        held = (f"; the held-out neighbours' cosine {r['held_before']:.4f} -> {r['held_after']:.4f}" if r["held_before"] is not None else "")
        out.append(f"ZSADAPT neighbours of the {'first candidates' if r['by'] == 'top' else 'answer (not for the test)'}, {r['steps']} steps at "
                   f"{r['lr']:g}: first {r['first']:.1%} ({d_first:+.1%}), MRR {r['mrr']:.4f} ({d_mrr:+.4f}); kept for {r['kept']:.0%} of the "
                   f"queries{held}; better on {r['better']}, worse on {r['worse']}; without the check MRR {r['mrr_unchecked']:.4f}; {r['seconds']:.2f} s a query")
        if r["by"] == "top" and (best is None or r["mrr"] > res["settings"][best]["mrr"]):
            best = key
    for by in ("top", "truth"):
        nr = res.get(f"{by}|near")
        if nr:
            out.append(f"ZSADAPT the neighbours of the {'first candidates' if by == 'top' else 'answer'}: the nearest at Tanimoto {nr['mean']:.3f} "
                       f"on average, at 0.6 or more for {nr['share_over_0.6']:.0%} of the queries; {nr['neighbours']:.0f} neighbours, "
                       f"{nr['same_inst']:.0%} of them with a spectrum of the query's instrument")
    if best:
        r = res["settings"][best]
        out.append(f"ZSADAPT the best setting by the first candidates ({r['steps']} steps at {r['lr']:g}), by the nearest neighbour's likeness: "
                   + "; ".join(f"{k}: {v['queries']} queries, MRR {v['mrr_base']:.3f} -> {v['mrr']:.3f}" for k, v in r["by_nearest"].items()))
    s = res["seconds"]
    out.append(f"ZSADAPT time on one core, a query: {s['query']:.2f} s in all, of which reading the candidates {s['read']:.2f} s and the "
               "neighbours " + ", ".join(f"{k.split('|')[0]} {v:.2f} s" for k, v in s.items() if k.endswith("|neighbours")))
    return out


def run(cache, folds, neg, ckpt, structs, out, select: int = 2000, rank_select: int = 600, seed: int = 0, by=("top", "truth"), top: int = 5,
        k: int = 64, steps=(5, 20), lrs=(3e-4, 1e-3, 3e-3), tau: float = 0.1, inst_first: bool = True, procs: int = 1, limit: int = 0,
        copy: str = "fold") -> dict:
    import torch

    start = time.time()
    by = tuple(by)
    if not by or set(by) - {"top", "truth"}:
        raise ValueError(f"the neighbours are those of the first candidates (top) or of the answer (truth), not {', '.join(by)}")
    if k < MIN_NEIGHBOURS or top < 1 or tau <= 0 or not steps or not lrs:
        raise ValueError(f"at least {MIN_NEIGHBOURS} neighbours, 1 candidate, a temperature above 0 and a setting are needed")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if state.get("schema") != sim.SCHEMA:
        raise ValueError(f"{ckpt} was written as {state.get('schema')}, this code reads {sim.SCHEMA}")
    if copy == "fold" and state.get("copy") != "fold":
        raise ValueError(f"{ckpt} is the {state.get('copy')} copy: it has seen the margin, and judging it there says nothing")
    cfg = sim.Config(**state["cfg"])
    del state
    data = Data(cache)
    sim.structures(folds, structs, max(1, procs), 0, cfg)
    st = sim.Structs(structs, data, cfg)
    # the pool of neighbours: the molecules the copy may see, with a structure, spectra and a fingerprint
    pool = np.flatnonzero(st.has() & (np.diff(data.mol_off) > 0) & (data.mol_trainable if copy == "fold" else True))
    names = data.mols["mol"].to_numpy(dtype=object)
    smiles = sim.truths(folds).reindex(names[pool]).to_numpy(dtype=object)
    pool_fp, ok = fp.packed_many(list(smiles), max(1, procs))
    pool, pool_fp = pool[ok], pool_fp[ok]
    pool_ad, pool_inst = masks(data, pool)
    log(f"neighbours drawn from {len(pool):,} molecules of the training file ({copy} copy)")
    mols = judged_mols(data, st, select, rank_select, seed)
    if limit:
        mols = mols[:limit]
    sets = query_sets(data, folds, neg, mols, cfg, max(1, procs))
    log(f"the judge: {len(sets):,} margin molecules with their hard negatives ({sum(len(s['structs']) for s in sets):,} structures)")
    opt = {"by": by, "top": int(top), "k": int(k), "tau": float(tau), "inst_first": bool(inst_first), "settings": settings_of(steps, lrs)}
    _S.update(data=data, st=st, sets=sets, pool=pool, pool_fp=pool_fp, pool_pop=popcount(pool_fp), pool_ad=pool_ad, pool_inst=pool_inst, opt=opt)
    try:
        if procs > 1 and len(sets) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs, initializer=_init, initargs=(str(ckpt), 1)) as pool_:
                got = pool_.map(_run_one, range(len(sets)), chunksize=2)
        else:
            _init(str(ckpt), 1)
            got = [_run_one(i) for i in range(len(sets))]
    finally:
        _S.clear()
    res = summarise(got, opt)
    res.update(ckpt=str(ckpt), copy=copy, select=select, rank_select=rank_select, seed=seed, top=top, k=k, tau=tau, inst_first=bool(inst_first),
               held_one_in=HOLD, min_neighbours=MIN_NEIGHBOURS, minutes=round((time.time() - start) / 60, 1))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sadapt.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    flat = [{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in g.items()} for g in got]
    pd.DataFrame(flat).to_parquet(out / "sadapt_queries.parquet", index=False)
    for line in lines(res):
        print(line, flush=True)
    return res


def _floats(text: str) -> list:
    return [float(x) for x in str(text).split(",") if x.strip()]


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--neg", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--structs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--select", type=int, default=2000); ap.add_argument("--rank-select", type=int, default=600); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by", default="top,truth"); ap.add_argument("--top", type=int, default=5); ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps", default="5,20"); ap.add_argument("--lr", default="3e-4,1e-3,3e-3"); ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--inst-first", type=int, default=1, choices=(0, 1)); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.neg, a.ckpt, a.structs, a.out, a.select, a.rank_select, a.seed, [x.strip() for x in a.by.split(",") if x.strip()],
        a.top, a.k, [int(x) for x in _floats(a.steps)], _floats(a.lr), a.tau, bool(a.inst_first), a.procs, a.limit)


if __name__ == "__main__":
    cli()
