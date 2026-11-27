"""List assembly of the three public notebooks, as plain functions (casmi26.v29).

Every function mirrors a notebook cell; the cell is named in its docstring. The model calls (the
ICEBERG / GLACIER re-rankers, the scorer key, the molecular formula) are passed in, so the logic is
tested here with stand-ins and runs on Kaggle with the real ones.

  A = v29 (multi-engine fusion): FPNet full1 main list, popularity in the PubChem channel,
      forward models at weight 1 with GLACIER on [M+H]+ spectra, fusion with the second engine for
      every molecule.
  B = enveda-casmi-2026: A with the PubChem list ordered by raw f.z (no popularity prior).
  C = From Spectra to Structures (v21): FPNet A main list, forward models at 0.5 with GLACIER on
      every adduct, fusion only without a strong library match, one SMILES per scorer key.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import numpy as np

LIB_TAU, REL_TH = 0.9, 600.0
SLOTS_AGG, SLOTS_GENTLE = (2, 4, 6, 8, 10), (4, 8, 12, 16, 20)
ALPHA, KRR, FUSE_N = 0.6, 3.0, 40
FALLBACK = "CCO"


# ---- shared: the gated PubChem merge ----------------------------------------------------------
def merge(base, base_keys, pc, pc_keys, slots, n=25):
    """PubChem proposals at fixed positions of the main list (v29 cell 10, v21 cell 98)."""
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
        elif bi < len(base):
            out.append(base[bi])
            bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
    return out


def merge_lists(smis, keys, lib_max, p, lib_tau=LIB_TAU, rel_th=REL_TH):
    """(merged list, branch): untouched with a strong library match, else PubChem at 2,4,6,8,10
    when its best raw f.z beats the pool's by more than rel_th, at 4,8,...,20 otherwise (v21 cell
    98 merge_lists; the same rule as v29 cell 10)."""
    if not p or not p.get("pc"):
        return smis, "no_pc"
    if lib_max >= lib_tau:
        return smis, "untouched"
    bp = p.get("best_pool_fz")
    top = p["fz_top"] if p.get("fz_top") is not None else p["pc_fz"][0]
    rel = top - bp if (bp is not None and np.isfinite(bp)) else 1e9
    early = rel > rel_th
    slots = SLOTS_AGG if early else SLOTS_GENTLE
    return merge(smis, keys, p["pc"], p["pc_keys"], slots), "aggressive" if early else "gentle"


# ---- shared: the forward-model re-ordering inside same-formula groups -------------------------
def has_scores(d) -> bool:
    return isinstance(d, dict) and any(v is not None for v in d.values())


def forward_base(base, pc, ice_scores, gl_scores, ice_lam, gl_lam, ice_fuse, gl_fuse,
                 top_n=60, log=print):  # fmt: skip
    """Main lists and PubChem lists re-ordered by z(score) + ice_lam z(ICEBERG) + gl_lam z(GLACIER)
    inside same-formula groups (v29 cell 9 / v21 cell 97, the loop after the forward models).

    base: {mid: (smiles, keys, lib_max, scores, formulas)}; pc: {mid: PubChem entry} with
    'pc_form' set where the forward models scored its list. Returns new ({mid: (smiles[:25],
    keys[:25], lib_max)}, pc, stats); the inputs are not changed."""
    pc = copy.deepcopy(pc) if pc else {}
    out, stats = {}, {"molecules": 0, "changed_top25": 0, "changed_top1": 0, "gl": 0, "pc_changed": 0}

    def gl_rerank(order0, smis, keys, scs, forms, ice, gl, n):
        if not gl:
            return order0
        try:
            o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ice_lam, gl_lam], top_n=n)
        except Exception as e:  # noqa: BLE001 - as in the notebooks: keep the ICEBERG order
            log(f"gl rerank failed {e!r}")
            return order0
        stats["gl"] += 1
        return o

    for m, (smis, keys, lib_max, scs, forms) in base.items():
        ice = (ice_scores or {}).get(str(m), {})
        gl = (gl_scores or {}).get(str(m), {})
        gl = gl if has_scores(gl) else {}
        if ice and has_scores(ice):
            try:
                order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ice_lam, top_n=top_n)
                order = gl_rerank(order, smis, keys, scs, forms, ice, gl, top_n)
                s2 = [smis[i] for i in order]
                k2 = [keys[i] for i in order]
                stats["molecules"] += 1
                stats["changed_top25"] += int(s2[:25] != smis[:25])
                stats["changed_top1"] += int(bool(s2) and s2[0] != smis[0])
                smis, keys = s2, k2
            except Exception as e:  # noqa: BLE001
                log(f"rerank failed {m} {e!r}")
        out[m] = (list(smis[:25]), list(keys[:25]), lib_max)
        p = pc.get(m)
        if p and p.get("pc_form") and ice:
            try:
                o = ice_fuse.rerank(p["pc"], p["pc_keys"], p["pc_fz"], p["pc_form"], ice,
                                    lam=ice_lam, top_n=25)  # fmt: skip
                o = gl_rerank(o, p["pc"], p["pc_keys"], p["pc_fz"], p["pc_form"], ice, gl, 25)
                fz0 = p["pc_fz"][0]
                p["pc"] = [p["pc"][i] for i in o]
                p["pc_keys"] = [p["pc_keys"][i] for i in o]
                p["pc_fz"] = [fz0] + [p["pc_fz"][i] for i in o][1:]
                stats["pc_changed"] += int(list(o[:1]) != [0])
            except Exception as e:  # noqa: BLE001
                log(f"pc rerank failed {m} {e!r}")
    return out, pc, stats


# ---- A (v29) and B (enveda-casmi-2026): fusion for every molecule ----------------------------
def fuse2(v_smis, e_smis, e_keys, key_fn, alpha=ALPHA, krr=KRR, n=FUSE_N):
    """v29 cell 11: weighted reciprocal-rank fusion of our list and the second engine's."""
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = key_fn(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (krr + r)
        smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + alpha / (krr + r)
        smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]


def final_a(base, pc, eng, mids, key_fn, forward: Callable | None, lib_tau=LIB_TAU,
            rel_th=REL_TH):  # fmt: skip
    """v29 cells 10-11: the gated merge, then (when the second engine produced lists) fusion of
    every molecule's list with the engine's and a forward re-ordering of the fused list.
    forward(mid, smiles, keys, scores) -> order or None. Returns ({mid: list}, stats)."""
    stats = {"untouched": 0, "gentle": 0, "aggressive": 0, "no_pc": 0, "fused": 0, "top1_changed": 0}
    out = {}
    for mid in mids:
        smis, keys, lib_max = base.get(mid, ([], [], 0.0))
        final, branch = merge_lists(smis, keys, lib_max, pc.get(mid) if pc else None, lib_tau, rel_th)
        stats[branch] += 1
        vs = [x for x in (final or [FALLBACK])[:25] if x and x != FALLBACK]
        e = eng.get(str(mid)) if eng else None
        if eng and e and e.get("smiles"):
            fsm, fk, fsc = fuse2(vs, e["smiles"], e["keys"], key_fn)
            if forward is not None:
                o = forward(mid, fsm, fk, fsc)
                if o is not None:
                    fsm = [fsm[i] for i in o]
            stats["fused"] += 1
            stats["top1_changed"] += int(bool(vs) and fsm[:1] != vs[:1])
            vs = fsm[:25]
        out[mid] = vs[:25] if vs else [FALLBACK]
    return out, stats


# ---- C (v21): fusion only without a strong library match --------------------------------------
def fuse_rrf(v_smis, v_keys, e_smis, e_keys, alpha=ALPHA, krr=KRR, n=FUSE_N):
    """v21 cell 98: one entry per scorer key, 1/(krr + rank) + alpha/(krr + engine rank)."""
    sc, smi_of = {}, {}
    for r, (s, k) in enumerate(zip(v_smis, v_keys), 1):
        if k:
            sc[k] = sc.get(k, 0.0) + 1.0 / (krr + r)
            smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if k:
            sc[k] = sc.get(k, 0.0) + alpha / (krr + r)
            smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]


def distinct(smiles_list, key_fn):
    """One SMILES per scorer key, order kept; structures the scorer cannot key are dropped."""
    out, seen = [], set()
    for s in smiles_list:
        k = key_fn(s)
        if k is not None and k not in seen:
            seen.add(k)
            out.append(s)
    return out


def final_c(base, pc, eng, mids, key_fn, forward: Callable | None, lib_tau=LIB_TAU,
            rel_th=REL_TH, log=print):  # fmt: skip
    """v21 cell 98: the gated merge, then fusion with the second engine for molecules without a
    strong library match, a forward re-ordering, one SMILES per key. Returns ({mid: list}, stats)."""
    stats = {"untouched": 0, "gentle": 0, "aggressive": 0, "no_pc": 0, "fused": 0,
             "top1_changed": 0, "errors": 0}  # fmt: skip
    out = {}
    for mid in mids:
        smis, keys, lib_max = base.get(mid, ([], [], 0.0))
        p = pc.get(mid) if pc else None
        plain, branch = merge_lists(smis, keys, lib_max, p, lib_tau, rel_th)
        final = plain
        e = eng.get(str(mid)) if eng else None
        try:
            if e and e.get("smiles") and plain and lib_max < lib_tau:
                key_of = dict(zip(p["pc"], p["pc_keys"])) if (p and p.get("pc")) else {}
                key_of.update(zip(smis, keys))
                fkeys = [key_of.get(s) or key_fn(s) for s in plain]
                fs, fk, fsc = fuse_rrf(plain, fkeys, e["smiles"], e.get("keys") or [])
                if forward is not None:
                    o = forward(mid, fs, fk, fsc)
                    if o is not None:
                        fs = [fs[i] for i in o]
                fused = distinct(fs, key_fn)[:25]
                if fused:
                    final = fused
                    stats["fused"] += 1
                    stats["top1_changed"] += int(final[:1] != plain[:1])
        except Exception as ex:  # noqa: BLE001 - any fusion problem keeps the single-engine list
            log(f"fusion failed {mid} {ex!r}")
            final = plain
            stats["errors"] += 1
        stats[branch] += 1
        out[mid] = list(final[:25]) if final else [FALLBACK]
    return out, stats


# ---- ours on top: popularity for the second engine, consensus of the lists --------------------
def pop_rerank_engine(eng, keypop: dict, mu: float):
    """The second engine's lists re-ordered by z(blend score) + mu * popularity, the prior the v29
    notebook applies to the main list (mu 0.15) but not to the engine's. Structures without a
    popularity value (not in the pool, e.g. ChEBI / LIPID MAPS) keep their positions. Needs the
    engine's 'scores' (eng_runner.py, casmi26 addition); a list without them is left as it is."""
    if not eng or mu <= 0:
        return eng
    out = {}
    for mid, e in eng.items():
        sm, ks, sc = e.get("smiles") or [], e.get("keys") or [], e.get("scores") or []
        if len(sc) != len(sm) or len(sm) < 2:
            out[mid] = e
            continue
        s = np.asarray(sc, np.float64)
        z = (s - s.mean()) / (s.std() + 1e-9)
        pop = np.array([keypop.get(k, np.nan) for k in ks], np.float64)
        known = np.isfinite(pop)
        f = z + mu * np.where(known, pop, 0.0)
        idx = np.flatnonzero(known)
        order = np.arange(len(sm))
        order[idx] = idx[np.argsort(-f[idx], kind="stable")]
        out[mid] = dict(e, smiles=[sm[i] for i in order], keys=[ks[i] for i in order],
                        scores=[float(f[i]) for i in order])  # fmt: skip
    return out


def merge_engines(eng, extra: dict | None, weight: float, key_fn, krr=KRR, n=FUSE_N):
    """One more engine's lists folded into the second engine's: reciprocal-rank fusion on the
    scorer key, 1 / (krr + rank) for the second engine and weight / (krr + rank) for the extra
    one, best `n` kept as {mid: {smiles, keys}}. The result takes the second engine's place, so
    the extra engine's candidates are scored by the forward models and fused like its own.
    extra: {mid: [smiles]}; a structure the scorer cannot key is dropped."""
    if not extra or weight <= 0:
        return eng
    out = {}
    for mid in sorted(set(eng or {}) | {str(m) for m in extra}):
        e = (eng or {}).get(mid) or {}
        sc, smi_of = {}, {}
        for r, (s, k) in enumerate(zip(e.get("smiles") or [], e.get("keys") or []), 1):
            if k:
                sc[k] = sc.get(k, 0.0) + 1.0 / (krr + r)
                smi_of.setdefault(k, s)
        for r, s in enumerate((extra.get(mid) or [])[:n], 1):
            k = key_fn(s) if s and s != FALLBACK else None
            if k:
                sc[k] = sc.get(k, 0.0) + weight / (krr + r)
                smi_of.setdefault(k, s)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        out[mid] = {"smiles": [smi_of[k] for k in order], "keys": order, "scores": [sc[k] for k in order]}
    return out


def consensus(lists: dict, weights: dict, mids, key_fn, krr=KRR, n=25):
    """Weighted reciprocal-rank fusion of whole final lists on the scorer key: w / (krr + rank)
    per list; the first list named in `weights` breaks ties and gives the SMILES spelling.
    lists: {name: {mid: [smiles]} or None}. Returns {mid: list}."""
    names = [k for k, w in weights.items() if w > 0 and lists.get(k)]
    out = {}
    for mid in mids:
        sc, smi_of = {}, {}
        for name in names:
            for r, s in enumerate((lists[name].get(mid) or [])[:25], 1):
                if not s or s == FALLBACK:
                    continue
                k = key_fn(s) or s
                sc[k] = sc.get(k, 0.0) + weights[name] / (krr + r)
                smi_of.setdefault(k, s)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        out[mid] = [smi_of[k] for k in order] or [FALLBACK]
    return out


def agreement(a: dict, b: dict, key_fn) -> dict:
    """How two final lists compare: same top-1 share, mean overlap of the top 10."""
    common = [m for m in a if m in b]
    if not common:
        return {"molecules": 0}
    top1 = sum((key_fn(a[m][0]) if a[m] else None) == (key_fn(b[m][0]) if b[m] else None)
               for m in common)  # fmt: skip
    ov = [len({key_fn(s) for s in a[m][:10]} & {key_fn(s) for s in b[m][:10]}) / 10 for m in common]
    return {"molecules": len(common), "same_top1": top1 / len(common),
            "top10_overlap": float(np.mean(ov)) if ov else math.nan}  # fmt: skip
