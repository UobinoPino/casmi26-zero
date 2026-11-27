# casmi26 decision cell, version 0 of the new pipeline's last stage (the plan's "one score for every lane, one gate").
# scripts/ship_np2.sh appends it after the 0.509 base's last cell, the virtual tier, together with
# scripts/cells/vtgl_probe.py (the GLACIER worker) and scripts/cells/gl_lib_probe.py (the library search), and writes
# NP2_CFG above them. The 0.509 block is untouched: this cell only decides whether ONE new candidate deserves rank 1
# or rank 2 of its list.
#   lanes     tier  the tier's candidates that the list given to the tier did not hold (first NP2 n_tier, tier order;
#                   the tier's own rule already put some of them at ranks 3-10)
#             lib   the simulated COCONUT library searched by mass (first n_lib; dataset casmi26-glsim)
#             pc    the pinned pipeline's PubChem lane: its 25 candidates per molecule (e004_candidate_inputs.json),
#                   which the pipeline orders by the fingerprint product (and popularity) and never shows to GLACIER.
#                   Gold, 2026-11-27 (cluster/gl_pc_gate.sh v2, the whole PubChem window, held-out fingerprint): the
#                   answer is first of the lane's 25 in 16% of the molecules by fingerprint, in 42% by GLACIER.
#   judge     GLACIER as the pinned pipeline runs it (gl_fuse.run_gl, [M+H]+ spectra), ONE run for the list's first
#             two answers and every challenger of every lane: the scores are on one scale
#   gate      d = judge(best challenger) - judge(the list's first)
#             d >= m1        the challenger goes to rank 1
#             m2 <= d < m1   the challenger goes to rank 2
#             otherwise      the list stays as it is
#             m1 and m2 come from cluster/gl_lib_gate.py margins (gold) and from the board shares: a new candidate is
#             worth rank 2 when it is right with probability over 7%, rank 1 over 32%.
#   a list whose first answer is a placeholder (no candidates; every list of a fast commit) takes the judge's best
#   challenger as its first answer
# Identity of a structure here: stereo removed, first block of the InChIKey (the library's key). The metric also
# merges tautomers; a challenger that is a tautomer of a listed answer is treated as new (a wasted slot, never a loss
# at rank 1 or 2 unless it is promoted over its own tautomer).
#   rule      'gate' (above), 'inplace' or 'inplacef': ONE lane; its candidates that the list holds from rank 2 down
#             keep the slots they have, but among themselves they are ordered by the judge ('inplacef': by the mean of
#             the lane's rank and the judge's rank). Nothing enters or leaves the list and rank 1 is not touched.
#             Gold, 2026-11-27 (cluster/gl_pc_gate.sh, folder v2, held-out fingerprint, the lane's first 25): MRR
#             0.294 in the lane's order, 0.516 in GLACIER's, 0.441 by the mean of the two ranks.
#   NP2_CFG   lanes, m1, m2, n_tier, n_lib, n_pc, probe, rule
#   probe     ''      the real list
#             only1   only the challengers promoted to rank 1, alone in their list: the board shows how many are right
#             only2   the challengers promoted to rank 1 or 2, alone in their list
#             best    the judge's best challenger of every molecule, whatever its margin (the lanes' ceiling at rank 1)
#             ranked  the lanes' candidates in the JUDGE's order (nothing excluded, the list's own answers too), top 25,
#                     alone. With lanes pc: against 0.060, the same 25 candidates in the lane's own order (board).
#                     A molecule the judge has no [M+H]+ spectrum for keeps the lanes' order.
#             rankedf the same candidates by the mean of the lane's rank and the judge's rank (ONE lane), top 25, alone
#             libnew  no judge, no gate: the library's candidates that the 0.509 list does NOT hold, in the library's
#                     order (the search of the probe gll, every adduct it searches), top 25, alone in their list.
#                     Against gll (the same search, nothing removed): what the library brings that the list lacks.
#             libnew1 only the first of them: the share of molecules a promotion from the library could win
# Commit run: any problem raises (nothing is submitted). Scoring run: on any failure the 0.509 list is left exactly
# as it was (a probe then answers the placeholder everywhere: 0.000 reads "did not run").
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

NP2_DEFAULTS = dict(lanes=["tier", "lib"], m1=0.25, m2=0.10, n_tier=30, n_lib=15, n_pc=25, probe="", rule="gate")
NP2_EMPTY = ("C", "CO", "CCO")                  # placeholders (a fast commit lists CO, CCO, CCCO, ...): not answers to defend
NP2_PROBES = ("", "only1", "only2", "best", "ranked", "rankedf", "libnew", "libnew1")


def np2_keys(smiles):
    """Stereo removed, first block of the InChIKey (the library's identity); None when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                out.append(None); continue
            Chem.RemoveStereochemistry(m)
            out.append(Chem.MolToInchiKey(m)[:14] or None)
        except Exception:
            out.append(None)
    return out


def np2_challengers(F, Fk, lanes, guard=True):
    """F: the list; Fk: its keys; lanes: [(name, [smiles], [keys])] in order of preference.
    -> [dict(smiles, key, lanes, at)]: one entry per structure, never the list's first two (guard False: those too);
    at = its place in F (0-based) when the list already holds it. A listed structure is written as the list writes it."""
    guard = ({k for k in Fk[:2] if k} | set(F[:2])) if guard else set()
    where = {}
    for i, (s, k) in enumerate(zip(F, Fk)):
        where.setdefault(k or s, i)
    out, seen = [], {}
    for name, smis, keys in lanes:
        for s, k in zip(smis, keys):
            if not s or " " in s or ";" in s or s in NP2_EMPTY or k in guard or s in guard:
                continue
            ident = k or s
            if ident in seen:
                if name not in seen[ident]["lanes"]:
                    seen[ident]["lanes"].append(name)
                continue
            at = where.get(ident)
            d = dict(smiles=F[at] if at is not None else s, key=k, lanes=[name], at=at)
            seen[ident] = d; out.append(d)
    return out


def np2_gate(F, ch, g, m1, m2):
    """F: the list; ch: np2_challengers; g: {smiles: judge score or None}.
    -> (new list, dict(act, d, smiles, lanes)); act: 'r1', 'r2', 'empty' (placeholder list), or the reason nothing moved."""
    scored = [c for c in ch if g.get(c["smiles"]) is not None]
    empty = not F or F[0] in NP2_EMPTY                    # no real first answer (no candidates, or a fast commit)
    if not ch:
        return list(F), dict(act="no challenger")
    if empty:                                             # nothing to defend: the judge's best, else the lanes' first
        b = max(scored, key=lambda c: g[c["smiles"]]) if scored else ch[0]
        return ([b["smiles"]] + [x for x in F if x != b["smiles"]])[:25], dict(act="empty", d=None, smiles=b["smiles"], lanes=b["lanes"])
    if not scored:
        return list(F), dict(act="challengers not judged")
    b = scored[0]
    for c in scored[1:]:                                  # ties: the first in lane order
        if g[c["smiles"]] > g[b["smiles"]]:
            b = c
    g1 = g.get(F[0])
    if g1 is None:
        return list(F), dict(act="first not judged", smiles=b["smiles"], lanes=b["lanes"])
    d = float(g[b["smiles"]]) - float(g1)
    rest = [x for x in F if x != b["smiles"]]
    if d >= m1:
        return ([b["smiles"]] + rest)[:25], dict(act="r1", d=d, smiles=b["smiles"], lanes=b["lanes"])
    if d >= m2:
        return ([rest[0], b["smiles"]] + rest[1:])[:25], dict(act="r2", d=d, smiles=b["smiles"], lanes=b["lanes"])
    return list(F), dict(act="below the margin", d=d, smiles=b["smiles"], lanes=b["lanes"])


def np2_new_only(F, Fk, smis, keys, top=25):
    """The candidates (smis, keys: best first) whose structure the list F (keys Fk) does not hold, one per structure."""
    have = {k for k in Fk if k} | set(F)
    out, seen = [], set()
    for s, k in zip(smis, keys):
        if not s or s in have or k in have or (k or s) in seen:
            continue
        seen.add(k or s); out.append(s)
    return out[:top]


def np2_lib(lib_dir):
    if lib_dir is None:
        hit = next((h for pat in ("/kaggle/input/*/", "/kaggle/input/*/*/", "/kaggle/input/*/*/*/", "/kaggle/input/**/")
                    for h in [gll_find(pat + "gl_lib_mass.npy")] if h), None)
        assert hit, "the library (gl_lib_mass.npy) is not under /kaggle/input: is the dataset casmi26-glsim attached?"
        lib_dir = os.path.dirname(hit)
    lib = gll_load(lib_dir)
    assert "ik14" in lib, "the library has no gl_lib_ik14.npy"
    return lib


def np2_spectra(te):
    rows = {}
    for r in te[["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]].itertuples(index=False):
        rows.setdefault(str(r.molecule_id), []).append((r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct))
    return rows


def np2_libnew(cfg, rerun, ids, lists, test_path, lib_dir):
    """The probes libnew / libnew1: the library's candidates that the list does not hold."""
    t0 = time.time(); one = cfg["probe"] == "libnew1"
    lib = np2_lib(lib_dir); rows = np2_spectra(pd.read_parquet(test_path))
    need = list(dict.fromkeys(s for m in ids for s in lists[m][:25]))
    key = dict(zip(need, np2_keys(need)))
    out, searched, found, held_first, n_new = {}, 0, 0, 0, []
    for m in ids:
        idx = []
        for ad in GLL_USE:                                    # as the probe gll: the first adduct the molecule has
            sp = [(r[0], r[1], r[2], GLL_ADDUCTS[ad]) for r in rows.get(m, []) if r[3] == ad]
            if sp:
                searched += 1
                idx = gll_search(lib, sp, top=100)[0]
                break
        F = lists[m][:25]; Fk = [key.get(s) for s in F]
        smis = [lib["smiles"][i] for i in idx]; keys = [lib["ik14"][i].decode() for i in idx]
        new = np2_new_only(F, Fk, smis, keys, 1 if one else 25)
        found += bool(idx); held_first += bool(idx) and (keys[0] in {k for k in Fk if k} or smis[0] in F)
        if idx:
            n_new.append(len(np2_new_only(F, Fk, smis[:25], keys[:25], 25)))
        out[m] = new or ["C"]
    rep = dict(cfg=cfg, run="scoring" if rerun else "commit", molecules=len(ids), library=int(lib["mass"].size),
               searched=searched, with_candidates=found, answered=sum(v != ["C"] for v in out.values()),
               library_first_already_listed=held_first, new_among_library_top25_mean=round(float(np.mean(n_new)), 1) if n_new else None,
               seconds=round(time.time() - t0))
    if not rerun:
        assert rep["answered"] >= 1, f"no library candidate for any of the {searched} molecules searched"
    return out, rep


def np2_ranked(ch, g):
    """The probe 'ranked': the challengers in the judge's order (unscored last, lane order among equals), top 25."""
    v = [g.get(c["smiles"]) for c in ch]
    o = sorted(range(len(ch)), key=lambda i: (v[i] is None, -(v[i] or 0.0), i))
    return [ch[i]["smiles"] for i in o][:25] or ["C"]


def np2_fused(ch, g):
    """The challengers of ONE lane (in the lane's order) by the mean of the lane's rank and the judge's rank; equal
    judge scores share a rank, an unscored challenger takes the judge's last rank, the lane's order breaks ties.
    No score at all: the lane's order."""
    v = [g.get(c["smiles"]) for c in ch]
    if all(x is None for x in v):
        return list(ch)
    have = [x for x in v if x is not None]
    gr = [len(ch) if x is None else 1 + sum(y > x for y in have) for x in v]
    return [ch[i] for i in sorted(range(len(ch)), key=lambda i: (i + 1 + gr[i], i))]


def np2_inplace(F, ch, g, first=1, fused=False):
    """F with the lane's candidates it holds at index >= first (rank 2 down) written again in the judge's order
    (unscored last, the lane's order among equals; fused: np2_fused order), in the same slots. No score at all: F.
    -> (new list, slots that changed)."""
    held = sorted(c["at"] for c in ch if c["at"] is not None and c["at"] >= first)
    v = [g.get(c["smiles"]) for c in ch]
    if all(x is None for x in v):
        return list(F), 0
    by = np2_fused(ch, g) if fused else [ch[i] for i in sorted(range(len(ch)), key=lambda i: (v[i] is None, -(v[i] or 0.0), i))]
    order = [c for c in by if c["at"] is not None and c["at"] >= first]
    new = list(F)
    for slot, c in zip(held, order):
        new[slot] = F[c["at"]]
    return new, sum(a != b for a, b in zip(new, F))


def np2_pc(root, ids, n, rerun, rep):
    """The pinned pipeline's PubChem lane, {molecule: [SMILES]}. A fast commit skips the pipeline and has no lane file:
    the tier's candidates stand in for it there, so that the judge runs for real on something."""
    f = Path(root) / "e004_candidate_inputs.json"
    if f.is_file():
        payload = json.load(open(f)).get("pubchem") or {}
        pc = {m: [s for s in (str(x).strip() for x in ((payload.get(m) or {}).get("pc") or [])) if s and s not in NP2_EMPTY][:n]
              for m in ids if m in payload}
        pc = {m: v for m, v in pc.items() if v}
        assert len(pc) >= (0.5 * len(ids) if rerun else 1), f"PubChem lane lists for {len(pc)} of {len(ids)} molecules"
        rep.update(pc_lists=len(pc), pc_mean=round(sum(len(v) for v in pc.values()) / len(pc), 1))
        return pc
    assert not rerun, f"{f.name} is missing: the pinned pipeline did not write its candidate lists"
    rec = json.load(open(Path(root) / "vt_lists.json"))
    pc = {m: [s for s in dict.fromkeys(rec[m]["smiles"]) if s and " " not in s and ";" not in s][:n] for m in ids if m in rec}
    rep.update(pc_lists=len(pc), pc_stand_in="the tier's candidates (fast commit: no lane file)")
    return pc


def np2_probe(new, act, probe):
    if not probe:
        return new
    hit = {"only1": ("r1", "empty"), "only2": ("r1", "r2", "empty"), "best": ("r1", "r2", "empty", "below the margin", "first not judged")}[probe]
    return [act["smiles"]] if act.get("act") in hit and act.get("smiles") else ["C"]


def np2_self_test():
    F = ["A", "B", "T2", "D"]; Fk = ["ka", "kb", "kt2", "kd"]
    lanes = [("tier", ["T1", "T2", "B", "A"], ["kt1", "kt2", "kb", "ka"]), ("lib", ["L1", "T1x", "CCO"], ["kl1", "kt1", "kc"])]
    ch = np2_challengers(F, Fk, lanes)
    assert [c["smiles"] for c in ch] == ["T1", "T2", "L1"], ch
    assert ch[0]["lanes"] == ["tier", "lib"] and ch[1]["at"] == 2 and ch[0]["at"] is None and ch[2]["lanes"] == ["lib"]
    g = {"A": 0.50, "B": 0.40, "T1": 0.80, "T2": 0.60, "L1": None}
    assert np2_gate(F, ch, g, 0.25, 0.10) == (["T1", "A", "B", "T2", "D"], dict(act="r1", d=0.30000000000000004, smiles="T1", lanes=["tier", "lib"]))
    new, a = np2_gate(F, ch, dict(g, T1=0.65), 0.25, 0.10)
    assert new == ["A", "T1", "B", "T2", "D"] and a["act"] == "r2"
    new, a = np2_gate(F, ch, dict(g, T1=0.10, T2=0.62), 0.25, 0.10)              # a challenger already at rank 3 moves up
    assert new == ["A", "T2", "B", "D"] and a["act"] == "r2" and a["smiles"] == "T2"
    assert np2_gate(F, ch, dict(g, T1=0.55, T2=0.2), 0.25, 0.10)[0] == F
    assert np2_gate(F, ch, dict(g, A=None), 0.25, 0.10)[1]["act"] == "first not judged"
    assert np2_gate(F, ch, {"A": 0.5}, 0.25, 0.10)[1]["act"] == "challengers not judged"
    assert np2_gate(F, [], g, 0.25, 0.10) == (F, dict(act="no challenger"))
    che = np2_challengers(["CO", "CCO"], [None, None], lanes)
    assert np2_gate(["CO", "CCO"], che, {"T2": 0.3, "T1": 0.1}, 0.25, 0.10)[0] == ["T2", "CO", "CCO"]
    assert np2_gate(["C"], che, {}, 0.25, 0.10)[0][0] == "T1"
    assert np2_gate(["CO", "CCO", "CCCO", "X"], che, {"T2": 0.3, "L1": 0.4}, 0.25, 0.10)[0] == ["L1", "CO", "CCO", "CCCO", "X"]
    long = [f"X{i}" for i in range(25)]
    assert len(np2_gate(["CO"] + long[1:], che, {"T1": 0.5}, 0.25, 0.10)[0]) == 25
    new, a = np2_gate(long, [dict(smiles="N", key="kn", lanes=["lib"], at=None)], {"X0": 0.1, "N": 0.9}, 0.25, 0.10)
    assert len(new) == 25 and new[0] == "N" and new[1] == "X0" and "X24" not in new
    assert np2_probe(["T1", "A"], dict(act="r1", smiles="T1"), "only1") == ["T1"] and np2_probe(F, dict(act="r2", smiles="T1"), "only1") == ["C"]
    assert np2_probe(F, dict(act="r2", smiles="T1"), "only2") == ["T1"] and np2_probe(F, dict(act="below the margin", smiles="T1"), "best") == ["T1"]
    assert np2_probe(F, dict(act="no challenger"), "best") == ["C"] and np2_probe(F, dict(act="r1", smiles="T1"), "") == F
    assert [c["smiles"] for c in np2_challengers(F, Fk, lanes, guard=False)] == ["T1", "T2", "B", "A", "L1"]
    chr_ = np2_challengers(F, Fk, lanes, guard=False)
    assert np2_ranked(chr_, {"T1": 0.2, "B": 0.9, "A": 0.9, "L1": None}) == ["B", "A", "T1", "T2", "L1"] and np2_ranked([], {}) == ["C"]
    assert np2_ranked(chr_, {}) == ["T1", "T2", "B", "A", "L1"]
    P = ["P1", "P2", "P3", "P4", "P5"]; L = ["Z", "P1", "Q", "P3", "P4", "R"]
    cp = np2_challengers(L, ["kz", "k1", "kq", "k3", "k4", "kr"], [("pc", P, ["k1", "k2", "k3", "k4", "k5"])], guard=False)
    assert [c["at"] for c in cp] == [1, None, 3, 4, None]
    gp = {"P1": 0.1, "P2": 0.9, "P3": 0.2, "P4": 0.8, "P5": None}            # judge ranks 4 1 3 2 5 -> sums 5 3 6 6 10
    assert [c["smiles"] for c in np2_fused(cp, gp)] == ["P2", "P1", "P3", "P4", "P5"]
    g2 = {"P1": None, "P2": 0.9, "P3": 0.2, "P4": 0.95}                      # judge ranks 5 2 3 1 5 -> sums 6 4 6 5 10
    assert [c["smiles"] for c in np2_fused(cp, g2)] == ["P2", "P4", "P1", "P3", "P5"]
    assert [c["smiles"] for c in np2_fused(cp, {})] == P
    assert np2_inplace(L, cp, g2, fused=True) == (["Z", "P4", "Q", "P1", "P3", "R"], 3)
    assert np2_inplace(L, cp, gp, fused=True) == (L, 0) and np2_inplace(L, cp, {}) == (L, 0) and np2_inplace(L, [], gp) == (L, 0)
    assert np2_inplace(L, cp, gp) == (["Z", "P4", "Q", "P3", "P1", "R"], 2)       # the judge alone: P4 0.8, P3 0.2, P1 0.1
    assert np2_inplace(L, cp, g2) == (["Z", "P4", "Q", "P3", "P1", "R"], 2)       # P1 unscored: last
    assert np2_inplace(L, cp, {"P2": 0.9}) == (L, 0)                             # none of the held ones scored: lane order
    L1 = ["P3", "P1", "Q", "P4"]                                             # the list's first is the lane's: it stays
    c1 = np2_challengers(L1, ["k3", "k1", "kq", "k4"], [("pc", P, ["k1", "k2", "k3", "k4", "k5"])], guard=False)
    assert np2_inplace(L1, c1, g2) == (["P3", "P4", "Q", "P1"], 2) and np2_inplace(L1, c1, g2, fused=True) == (["P3", "P4", "Q", "P1"], 2)
    assert sorted(np2_inplace(L1, c1, gp)[0]) == sorted(L1)
    assert np2_new_only(["A", "B"], ["ka", None], ["A", "X", "Y", "X2", "B", "Z"], ["k1", "ka", "ky", "ky", "kb", None]) == ["Y", "Z"]
    assert np2_new_only([], [], ["X", "Y"], ["kx", "ky"], 1) == ["X"] and np2_new_only(["CO"], [None], [], []) == []
    k = np2_keys(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "not a smiles"])
    assert k[0] == k[1] and k[0] and k[2] is None, k


def np2_run(root, cfg, rerun, ids, lists, t_start, test_path, lib_dir):
    strict = not rerun; t0 = time.time()
    np2_self_test(); vg_self_test(); gll_self_test()
    assert cfg["probe"] in NP2_PROBES and cfg["m2"] <= cfg["m1"] and set(cfg["lanes"]) <= {"tier", "lib", "pc"} and cfg["lanes"], cfg
    inplace = cfg.get("rule", "gate") in ("inplace", "inplacef")
    assert cfg.get("rule", "gate") in ("gate", "inplace", "inplacef") and not (inplace and cfg["probe"]), cfg
    assert len(cfg["lanes"]) == 1 or not (inplace or cfg["probe"] == "rankedf"), "the rules inplace and the probe rankedf need ONE lane"
    if cfg["probe"] in ("libnew", "libnew1"):
        return np2_libnew(cfg, rerun, ids, lists, test_path, lib_dir)
    rep = dict(cfg=cfg, run="scoring" if rerun else "commit", molecules=len(ids))
    tier, libc, libk = {}, {}, {}
    pc = np2_pc(root, ids, cfg["n_pc"], rerun, rep) if "pc" in cfg["lanes"] else {}
    if "tier" in cfg["lanes"]:
        f = root / "vt_lists.json"
        assert f.is_file() and (root / "submission_before_vt.csv").is_file(), "the virtual tier did not run: this is not the 0.509 list"
        rec = json.load(open(f))
        tier = {m: vg_new(rec[m], cfg["n_tier"]) for m in ids if m in rec}
        rep["tier_records"] = len(tier)
    te = pd.read_parquet(test_path)
    if "lib" in cfg["lanes"]:
        lib = np2_lib(lib_dir); rows = np2_spectra(te)
        for m in ids:
            sp = [(r[0], r[1], r[2], GLL_ADDUCTS["[M+H]+"]) for r in rows.get(m, []) if r[3] == "[M+H]+"]   # the judge's adduct
            if sp:
                idx = gll_search(lib, sp, top=cfg["n_lib"])[0]
                libc[m] = [lib["smiles"][i] for i in idx]; libk[m] = [lib["ik14"][i].decode() for i in idx]
        rep.update(library=int(lib["mass"].size), lib_lists=len(libc))
    need = list(dict.fromkeys([s for m in ids for s in lists[m][:25]] + [s for v in tier.values() for s in v] + [s for v in pc.values() for s in v]))
    key = dict(zip(need, np2_keys(need)))
    rep["key_seconds"] = round(time.time() - t0, 1)
    ch, cands = {}, {}
    for m in ids:
        F = lists[m]
        lanes = []
        if m in pc:
            lanes.append(("pc", pc[m], [key.get(s) for s in pc[m]]))
        if m in tier:
            lanes.append(("tier", tier[m], [key.get(s) for s in tier[m]]))
        if m in libc:
            lanes.append(("lib", libc[m], libk[m]))
        ranked = cfg["probe"] in ("ranked", "rankedf") or inplace
        ch[m] = np2_challengers(F, [key.get(s) for s in F], lanes, guard=not ranked) if lanes else []
        if ch[m]:
            cands[m] = ([] if ranked else [s for s in F[:2] if s not in NP2_EMPTY]) + [c["smiles"] for c in ch[m]]
    rep.update(with_challengers=len(cands), challengers_mean=round(sum(len(v) for v in ch.values()) / max(1, len(cands)), 1),
               in_both_lanes=sum(len(c["lanes"]) > 1 for v in ch.values() for c in v),
               already_listed=sum(c["at"] is not None for v in ch.values() for c in v))
    if not os.path.exists("/kaggle/working/ice_site/.ice_site_ok") and "VTGL_SITE" not in os.environ:
        os.environ["VTGL_SITE"] = "/tmp/np2_ice_site"        # a fast commit: the site is built outside the output folder
    budget = vg_budget(t_start)
    w = vg_glacier(root, cands, test_path, budget, strict)
    sc = w.get("scores") or {}
    mh = [m for m in (w.get("mh") or []) if m in cands]
    scored = [m for m in mh if any(v is not None for v in (sc.get(m) or {}).values())]
    valid = len(mh) >= 1 and len(scored) >= 0.8 * len(mh) and w.get("status") == "ok"
    rep.update(mh=len(mh), scored=len(scored), worker=w.get("status"), site=w.get("site"), budget=round(budget),
               gl_seconds=w.get("gl_seconds"), structures=w.get("structures"), valid=bool(valid))
    if strict:
        print("[np2] GLACIER meta:", str(w.get("meta"))[:1200], flush=True)
        assert valid, f"GLACIER: status {w.get('status')}, scored {len(scored)} of {len(mh)} molecules with an [M+H]+ spectrum"
        n_struct = max(1, w.get("structures") or 1); pure = None
        try:
            mt = json.loads(w.get("meta") or "")
            pure = float(mt["t_pred"]) if "t_pred" in mt else (float(mt["n_pred"]) / float(mt["pred_per_s"]) if mt.get("pred_per_s") else None)
        except Exception:
            pure = None
        per = 2 + ("tier" in cfg["lanes"]) * cfg["n_tier"] + ("lib" in cfg["lanes"]) * cfg["n_lib"] + ("pc" in cfg["lanes"]) * cfg["n_pc"]
        rep["projected_s_predictions"] = None if pure is None else round(pure / n_struct * 400 * per)
        assert pure is None or pure / n_struct * 400 * per <= 0.8 * 5400, \
            f"GLACIER on 400 molecules x {per} structures would need {pure / n_struct * 400 * per:.0f} s: over the budget"
    assert valid, f"GLACIER did not judge enough molecules ({len(scored)} of {len(mh)}, status {w.get('status')})"
    if inplace:
        out, moved = {}, {}
        for m in ids:
            out[m], moved[m] = np2_inplace(lists[m], ch[m], sc.get(m) or {}, fused=cfg["rule"] == "inplacef") if m in scored else (list(lists[m]), 0)
        held = [sum(c["at"] is not None and c["at"] >= 1 for c in ch[m]) for m in scored]
        rep.update(judged=len(scored), lists_reordered=sum(v > 0 for v in moved.values()), slots_changed=sum(moved.values()),
                   lane_candidates_held_mean=round(float(np.mean(held)), 1) if held else None,
                   second_changed=sum(len(out[m]) > 1 and out[m][1] != lists[m][1] for m in scored), seconds=round(time.time() - t0))
        return out, rep
    if cfg["probe"] in ("ranked", "rankedf"):
        fused = cfg["probe"] == "rankedf"
        out = {m: ([c["smiles"] for c in np2_fused(ch[m], sc.get(m) or {})][:25] or ["C"]) if fused and m in scored
               else np2_ranked(ch[m], (sc.get(m) or {}) if m in scored else {}) for m in ids}
        rep.update(answered=sum(v != ["C"] for v in out.values()), judged=len(scored),
                   first_changed_by_judge=sum(out[m][0] != ch[m][0]["smiles"] for m in scored if ch[m]), seconds=round(time.time() - t0))
        return out, rep
    new, acts = {}, {}
    for m in ids:
        if m in scored:
            new[m], acts[m] = np2_gate(lists[m], ch[m], sc.get(m) or {}, cfg["m1"], cfg["m2"])
        else:
            new[m], acts[m] = list(lists[m]), dict(act="not judged" if m in cands else "no challenger")
    count = {}
    for a in acts.values():
        count[a["act"]] = count.get(a["act"], 0) + 1
    ds = [a["d"] for a in acts.values() if a.get("d") is not None]
    moved = [a for a in acts.values() if a["act"] in ("r1", "r2", "empty")]
    rep.update(acts=count, by_lane={n: sum(n in a["lanes"] for a in moved) for n in cfg["lanes"]},
               margin_quantiles=[round(float(x), 3) for x in np.quantile(ds, [0.1, 0.5, 0.9, 0.99])] if ds else None,
               seconds=round(time.time() - t0))
    if strict:
        share = [sum((sc.get(m) or {}).get(c["smiles"]) is not None for c in ch[m]) / len(ch[m]) for m in scored]
        rep["challengers_judged"] = round(sum(share) / len(share), 3)
        best = [max(v for c in ch[m] for v in [(sc.get(m) or {}).get(c["smiles"])] if v is not None) for m in scored
                if any((sc.get(m) or {}).get(c["smiles"]) is not None for c in ch[m])]
        rep["best_challenger_quantiles"] = [round(float(x), 3) for x in np.quantile(best, [0.1, 0.5, 0.9])] if best else None
        assert rep["challengers_judged"] >= 0.5, f"GLACIER judged only {rep['challengers_judged']} of the challengers"
    return {m: np2_probe(new[m], acts[m], cfg["probe"]) for m in ids}, rep


def np2_main(root, cfg=None, rerun=False, t_start=None, test_path=None, lib_dir=None):
    cfg = dict(NP2_DEFAULTS, **(cfg or {}))
    root = Path(root); sp = root / "submission.csv"
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"] and sub.molecule_id.is_unique and len(sub) > 0, list(sub.columns)
    ids = sub.molecule_id.astype(str).tolist()
    lists = {m: [x.strip() for x in str(s).split(";") if x.strip()] for m, s in zip(ids, sub.smiles)}
    if test_path is None:
        test_path = globals().get("TEST_PATH") or (Path(str(globals()["COMP"])) / "test.parquet" if "COMP" in globals() else "")
        if not os.path.isfile(str(test_path)):
            test_path = gll_find("/kaggle/input/**/test.parquet", "mass-spectra")
            assert test_path, "test.parquet not found"
    try:
        out_lists, rep = np2_run(root, cfg, rerun, ids, lists, t_start, test_path, lib_dir)
    except Exception as e:
        if not rerun:
            raise
        print("[np2] FAILED in the scoring run:", repr(e)[:500], flush=True)
        rep = dict(cfg=cfg, run="scoring", failed=repr(e)[:300])
        if not cfg["probe"]:                               # the real list: left exactly as the 0.509 block wrote it
            (root / "np2.json").write_text(json.dumps(rep)); print("NP2", json.dumps(rep), flush=True)
            return rep
        out_lists = {m: ["C"] for m in ids}
    out = sub.copy()
    out["smiles"] = [";".join(out_lists[m]) for m in ids]
    n = out.smiles.str.count(";") + 1
    assert len(out) == len(sub) and (out.molecule_id == sub.molecule_id).all() and int(n.max()) <= 25 and (out.smiles != "").all()
    assert all(x and " " not in x for s in out.smiles for x in s.split(";"))
    rep.update(changed=int((out.smiles != sub.smiles).sum()), first_changed=int(sum(a.split(";")[0] != b.split(";")[0] for a, b in zip(out.smiles, sub.smiles))),
               mean_len=round(float(n.mean()), 2))
    sub.to_csv(root / "submission_before_np2.csv", index=False)
    out.to_csv(str(sp) + ".np2_tmp", index=False); os.replace(str(sp) + ".np2_tmp", sp)
    (root / "np2.json").write_text(json.dumps(rep))
    print("NP2", json.dumps(rep), flush=True)
    return rep


if __name__ == "__main__" and "NP2_CFG" in globals():
    np2_main(globals().get("ROOT", Path("/kaggle/working")), dict(NP2_CFG),
             bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False)),
             globals().get("NB_T0"), globals().get("TEST_PATH"), globals().get("GLL_LIB_DIR"))
