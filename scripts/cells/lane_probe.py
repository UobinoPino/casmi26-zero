# casmi26 probe cell, appended after the 0.509 base's last cell, the virtual tier (scripts/ship_0509_lane_probes.sh
# writes PROBE_MODE above this line). The final submission.csv is rewritten so that the board score measures ONE
# candidate lane of the pipeline. Already measured, and therefore not repeated here:
#   the PubChem lane's own top 25   0.060 (its ranks 26-50: 0.001)                calibration/leaderboard_dg16.csv
#   the tier's own top 25           0.024 outside the weak group, 0.000 inside    the 0.509 notebook's first cell
# What those two numbers do not say is how much of each lane the final list already earns:
#   pcin   the final list as it is, but only the candidates that are also in the PubChem lane's top 25 keep their
#          slot; every other slot gets a filler that is never an answer
#          -> score = what the 0.509 list earns from structures outside the pool that the lane found.
#             0.060 minus this is what the lane holds and the list does not cash in.
#   pcout  the PubChem lane's top 25 without the candidates that the final list holds, lane order
#          -> score = answers the lane found and the final list does not show at all.
#   vtnew  the tier's candidates whose key is not in the list the tier was given (the tier's own rule 'vnew')
#   vtnew1 only the first of those: the share of molecules where the tier's first new candidate is the answer
#          -> score = the most any merge rule could add from the tier's lists; the present rule adds 0.004.
# "The same structure" in pcin and pcout is the competition metric's identity: stereo removed, RDKit canonical
# tautomer, first 14 characters of the InChIKey. It is computed in a pool of worker processes with a time budget; a
# molecule the pool does not finish is compared without the tautomer step.
# Commit run (fast commit: the pipeline is skipped, the tier runs on 12 molecules): vtnew is run for real on those 12;
# pcin and pcout have no lane file and run on a stand-in built from the tier's candidates. Any problem raises there,
# so a broken probe never reaches the submission. In the scoring run a missing lane file, a tier that did not run or
# lists for too few molecules stop the notebook: a probe of the wrong list must never be scored.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PLACEHOLDER = "C"                               # methane, the whole answer of a molecule with nothing to list
FILLERS = ["C" * n for n in range(2, 27)]       # ethane ... : 25 different alkanes for the slots that are blanked
LANE_MODES = ("pcin", "pcout", "vtnew", "vtnew1")
EMPTY_ANSWERS = ("CCO", "C")                    # the pipeline's own placeholders: never lane candidates

# One source for the kernel and for the worker script: the identity function and the pool around it.
LP_KEYS_SRC = r'''
import json, sys, time


def lp_setup():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    return Chem, rdMolStandardize.TautomerEnumerator()


def lp_key(s, chem, taut=None):
    """The metric's identity of a SMILES (stereo removed, canonical tautomer, InChIKey14); None if it cannot be
    computed. taut None leaves the tautomer step out."""
    try:
        m = chem.MolFromSmiles(str(s))
        if m is None:
            return None
        chem.RemoveStereochemistry(m)
        if taut is not None:
            m = taut.Canonicalize(m)
        return chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


_S = {}


def lp_init():
    _S["chem"], _S["taut"] = lp_setup()


def lp_one(task):
    mid, smis = task
    return mid, [lp_key(s, _S["chem"], _S["taut"]) for s in smis]


if __name__ == "__main__":
    src, out, nw, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    tasks = json.load(open(src)); t0 = time.time(); res = {}
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(nw, initializer=lp_init)
    it = pool.imap_unordered(lp_one, tasks, chunksize=1)
    for _ in range(len(tasks)):
        try:                                    # past the budget, or 4 minutes without a result: what is finished is kept
            mid, keys = it.next(timeout=max(1.0, min(240.0, budget - (time.time() - t0))))
        except mp.TimeoutError:
            break
        res[mid] = keys
    pool.terminate()
    json.dump(res, open(out, "w"))
    print(f"lane probe keys: {len(res)} of {len(tasks)} molecules in {time.time() - t0:.0f}s", flush=True)
'''
_LP = {"__name__": "lane_probe_keys"}
exec(compile(LP_KEYS_SRC, "lane_probe_keys", "exec"), _LP)


def lp_split(s):
    return [x.strip() for x in str(s).split(";") if x.strip()]


def probe_pcin(final, final_keys, lane_keys):
    """The final list in place: a candidate whose identity is in lane_keys keeps its slot, the others get a filler.
    Fillers after the last kept candidate are dropped. Returns (answers, 1-based slots kept)."""
    keep = [i for i, k in enumerate(final_keys[:25]) if k is not None and k in lane_keys]
    if not keep:
        return [PLACEHOLDER], []
    keep_set = set(keep)
    return [s if i in keep_set else FILLERS[i] for i, s in enumerate(final[:keep[-1] + 1])], [i + 1 for i in keep]


def probe_pcout(lane, lane_keys, final_keys):
    """The lane's candidates that the final list does not hold, lane order. Returns (answers, 1-based lane ranks)."""
    have = {k for k in final_keys if k is not None}
    out, ranks, seen = [], [], set()
    for r, (s, k) in enumerate(zip(lane, lane_keys), 1):
        if k is None or k in have or k in seen:     # no identity: never an answer
            continue
        seen.add(k); out.append(s); ranks.append(r)
    return (out[:25] or [PLACEHOLDER]), ranks[:25]


def probe_vtnew(d, top=25):
    """The tier's own rule 'vnew' (vt_core.merge): its candidates whose key is not in the list it was given.
    top=1 (probe vtnew1): only the first of them, the one a promotion to rank 1 would move."""
    have = {k for k in (d.get("tower_keys") or []) if k}
    return [s for s, k in zip(d["smiles"], d["keys"]) if k not in have][:top] or [PLACEHOLDER]


def lp_self_test():
    f, fk = ["A", "B", "X", "D", "Y", "E"], ["ka", "kb", "kx", "kd", "ky", "ke"]
    assert probe_pcin(f, fk, {"kx", "ky", "kz"}) == (["CC", "CCC", "X", "CCCCC", "Y"], [3, 5])
    assert probe_pcin(f, fk, {"ka"}) == (["A"], [1])
    assert probe_pcin(f, fk, {"kq"}) == ([PLACEHOLDER], [])
    assert probe_pcin(f, [None] * 6, {None}) == ([PLACEHOLDER], [])
    assert probe_pcout(["X", "Q", "Y", "Q2", "N"], ["kx", "kq", "ky", "kq", None], fk) == (["Q"], [2])
    assert probe_pcout(["X", "Y"], ["kx", "ky"], fk) == ([PLACEHOLDER], [])
    assert probe_pcout([str(i) for i in range(40)], list(range(40)), [0, 1])[1] == list(range(3, 28))
    d = dict(smiles=["P", "Q", "R"], keys=["kp", "kq", "kr"], tower_keys=["kq", None, "ka"])
    assert probe_vtnew(d) == ["P", "R"] and probe_vtnew(dict(smiles=["Q"], keys=["kq"], tower_keys=["kq"])) == [PLACEHOLDER]
    assert probe_vtnew(d, 1) == ["P"] and probe_vtnew(dict(smiles=["Q"], keys=["kq"], tower_keys=["kq"]), 1) == [PLACEHOLDER]
    assert len(set(FILLERS)) == 25 and PLACEHOLDER not in FILLERS and lp_split(" A; ;B;") == ["A", "B"]


def lp_identities(root, tasks, budget, strict, nw=None):
    """tasks {molecule: [SMILES]} -> ({molecule: {SMILES: identity}}, molecules with the full identity, seconds).
    The worker pool gets `budget` seconds; a molecule it does not finish gets the identity without the tautomer step.
    strict (commit run): any failure of the pool raises."""
    root = Path(root); t0 = time.time(); done = {}
    script, src, out = root / "lane_probe_keys.py", root / "lane_probe_tasks.json", root / "lane_probe_keys.json"
    if budget >= 60 and tasks:
        try:
            script.write_text(LP_KEYS_SRC); out.unlink(missing_ok=True)
            src.write_text(json.dumps([[m, v] for m, v in tasks.items()]))
            p = subprocess.run([sys.executable, str(script), str(src), str(out), str(nw or os.cpu_count() or 4), str(budget)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=budget + 300)
            print("[lane probe]", (p.stdout or "").strip()[-600:], flush=True)
            assert p.returncode == 0, f"key worker exit {p.returncode}"
            done = json.load(open(out))
        except Exception as e:
            if strict:
                raise
            print("[lane probe] key worker failed, identities without the tautomer step:", repr(e)[:300], flush=True); done = {}
    if strict:
        assert set(done) == set(tasks), f"key worker finished {len(done)} of {len(tasks)} molecules"
    keys, full = {}, 0
    chem = None
    for m, smis in tasks.items():
        got = done.get(m)
        if got is not None and len(got) == len(smis):
            keys[m] = dict(zip(smis, got)); full += 1
            continue
        if chem is None:
            chem, _ = _LP["lp_setup"]()
        keys[m] = {s: _LP["lp_key"](s, chem) for s in smis}
    return keys, full, time.time() - t0


def lp_budget(t_start, limit_h=8.75, cap=2400.0, reserve=600.0):
    """Seconds the key worker may use: the cap, or less when the session is close to Kaggle's 9 hours."""
    if not t_start:
        return cap
    return max(0.0, min(cap, limit_h * 3600 - (time.time() - float(t_start)) - reserve))


def lp_pubchem(final_lists, lane_lists, mode, root, budget, strict, nw=None):
    """final_lists, lane_lists: {molecule: [SMILES]}. Returns ({molecule: answers}, report)."""
    tasks = {}
    for m, f in final_lists.items():
        lane = lane_lists.get(m) or []
        if lane:
            tasks[m] = list(dict.fromkeys(f[:25] + lane[:25]))
    keys, full, secs = lp_identities(root, tasks, budget, strict, nw)
    new, first, n_in, n_out = {}, [], [], []
    for m, f in final_lists.items():
        lane = (lane_lists.get(m) or [])[:25]
        if not lane:
            new[m] = [PLACEHOLDER]; continue
        k = keys[m]; fk = [k.get(s) for s in f[:25]]; lk = [k.get(s) for s in lane]
        inside = {x for x in lk if x is not None} & {x for x in fk if x is not None}
        n_in.append(len(inside))
        if mode == "pcin":
            new[m], slots = probe_pcin(f, fk, {x for x in lk if x is not None})
        else:
            new[m], slots = probe_pcout(lane, lk, fk)
        first.append(slots[0] if slots else 0); n_out.append(len(slots))
    rep = dict(lane_lists=len(tasks), identities_full=full, identities_no_tautomer=len(tasks) - full,
               key_smiles=sum(len(v) for v in tasks.values()), key_seconds=round(secs),
               lane_candidates_in_final_list_mean=round(sum(n_in) / max(1, len(n_in)), 2),
               listed_mean=round(sum(n_out) / max(1, len(n_out)), 2),
               first_at_1=sum(x == 1 for x in first), first_at_2=sum(x == 2 for x in first),
               first_at_3_10=sum(3 <= x <= 10 for x in first), first_at_11_25=sum(x >= 11 for x in first),
               nothing=sum(x == 0 for x in first))
    return new, rep


def lp_tier(ids, records, top=25):
    """ids: the submission's molecules; records: vt_lists.json. Returns ({molecule: answers}, report)."""
    new, n_new, n_all = {}, [], []
    for m in ids:
        d = records.get(str(m))
        if d is None:                          # not scored by the tier (budget, error)
            new[m] = [PLACEHOLDER]; continue
        assert len(d["smiles"]) == len(d["keys"]), (m, len(d["smiles"]), len(d["keys"]))
        have = {k for k in (d.get("tower_keys") or []) if k}
        n_all.append(len(d["smiles"])); n_new.append(sum(k not in have for k in d["keys"]))
        new[m] = probe_vtnew(d, top)
    rep = dict(top=top, tier_records=len(n_all), tier_candidates_mean=round(sum(n_all) / max(1, len(n_all)), 1),
               new_candidates_mean=round(sum(n_new) / max(1, len(n_new)), 1), nothing_new=sum(x == 0 for x in n_new))
    return new, rep


def lp_stand_in(records):
    """Commit run without the lane file: final lists and lane lists cut from the tier's candidates (real structures of
    the right mass), with a known overlap. Returns (final_lists, lane_lists, expected overlap per molecule)."""
    final, lane, want = {}, {}, {}
    for m, d in records.items():
        s = list(dict.fromkeys(d.get("smiles") or []))
        if len(s) < 12:
            continue
        h = min(25, len(s) // 2); o = max(1, h // 5)
        lane[m] = s[:h]; final[m] = (s[h - o:2 * h - o])[::-1]; want[m] = o
    return final, lane, want


def lane_probe_main(root, mode, rerun, t_start=None, nw=None):
    assert mode in LANE_MODES, f"PROBE_MODE {mode!r}: one of {LANE_MODES}"
    root = Path(root); strict = not rerun
    lp_self_test()
    sp = root / "submission.csv"
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    assert sub.molecule_id.is_unique and len(sub) > 0
    ids = sub.molecule_id.astype(str).tolist()
    tier_file, before_file, lane_file = root / "vt_lists.json", root / "submission_before_vt.csv", root / "e004_candidate_inputs.json"
    # the tier writes both files only when its overlay went through: without them submission.csv is not the 0.509 list
    assert tier_file.is_file() and before_file.is_file(), "the virtual tier did not run: this is not the 0.509 list"
    records = json.load(open(tier_file))
    rep = dict(mode=mode, run="scoring" if rerun else "commit", molecules=len(ids))
    if mode in ("vtnew", "vtnew1"):
        new, more = lp_tier(ids, records, 1 if mode == "vtnew1" else 25)
        rep.update(more)
        assert more["tier_records"] >= (0.9 * len(ids) if rerun else 1), f"tier lists for {more['tier_records']} of {len(ids)} molecules"
    elif lane_file.is_file():
        payload = json.load(open(lane_file))["pubchem"]
        lane = {str(m): [s for s in (str(x).strip() for x in ((v or {}).get("pc") or [])) if s and s not in EMPTY_ANSWERS]
                for m, v in payload.items()}
        final = {m: lp_split(x) for m, x in zip(ids, sub.smiles)}
        have = sum(bool(lane.get(m)) for m in ids)
        assert have >= (0.5 * len(ids) if rerun else 1), f"PubChem lane lists for {have} of {len(ids)} molecules"
        new, more = lp_pubchem(final, lane, mode, root, lp_budget(t_start), strict, nw)
        rep.update(more)
    else:
        assert not rerun, f"{lane_file.name} is missing: the pinned pipeline did not write its candidate lists"
        final, lane, want = lp_stand_in(records)
        assert final, "commit dry run: the tier's lists are too short for a stand-in"
        for m in (None, "pcin", "pcout"):      # None: the worker's own check, a keto and an enol form are one structure
            if m is None:
                k, full, _ = lp_identities(root, {"t": ["O=C1CCCCC1", "OC1=CCCCC1", "not a smiles"]}, 120.0, True, nw)
                assert full == 1 and k["t"]["O=C1CCCCC1"] == k["t"]["OC1=CCCCC1"] and k["t"]["not a smiles"] is None, k
                continue
            new, more = lp_pubchem(final, lane, m, root, 600.0, True, nw)
            for mid, o in want.items():        # the overlap that was built in is found, slot by slot
                if m == "pcin":
                    kept = [x for x in new[mid] if x not in FILLERS and x != PLACEHOLDER]
                    assert len(kept) >= o and all(final[mid][i] == x for i, x in enumerate(new[mid]) if x in kept), (mid, new[mid][:6])
                else:
                    assert 1 <= len(new[mid]) <= len(lane[mid]) - o and not set(new[mid]) & set(final[mid]), (mid, new[mid][:6])
            if m == mode:
                rep.update(more)
        rep.update(run="commit dry run on a stand-in cut from the tier's lists", stand_in_molecules=len(final))
        print("LANE PROBE", json.dumps(rep), flush=True)
        return rep
    out = sub.copy()
    out["smiles"] = [";".join(new[m]) for m in ids]
    n = out.smiles.str.count(";") + 1
    assert len(out) == len(sub) and (out.molecule_id == sub.molecule_id).all() and int(n.max()) <= 25 and (out.smiles != "").all()
    assert all(x and " " not in x for s in out.smiles for x in s.split(";"))
    rep.update(blank=int((out.smiles == PLACEHOLDER).sum()), mean_len=round(float(n.mean()), 2), max_len=int(n.max()))
    sub.to_csv(root / "submission_full.csv", index=False)
    out.to_csv(str(sp) + ".lp_tmp", index=False); os.replace(str(sp) + ".lp_tmp", sp)
    (root / "probe_lane.json").write_text(json.dumps(rep))
    print("LANE PROBE", json.dumps(rep), flush=True)
    return rep


if __name__ == "__main__" and "PROBE_MODE" in globals():
    lane_probe_main(globals().get("ROOT", Path("/kaggle/working")), str(PROBE_MODE),
                    bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False)),
                    globals().get("NB_T0"))
