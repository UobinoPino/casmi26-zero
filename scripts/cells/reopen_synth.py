# casmi26 "reopen" cell, appended after the 0.509 base's last cell (scripts/ship_0509_reopen.sh may write REOPEN_*
# settings above this line).
# Why. `library_max >= 0.9` (Engine 1's best match in the train library) closes three gates of the pipeline: the PubChem
# channel adds no candidate, the external-library overlay is skipped and the mass rule is off. E180X then moves the
# leader to the end of the list when it is an enveda-180 structure that is no natural product (the test is made of
# natural products). For those molecules the list was built as if the molecule were solved, and then loses its leader.
# What. Molecules whose rank 1 was moved by E180X (submission_pre_e180x.csv against the list E180X wrote) AND whose
# library_max is at least REOPEN_LIB get the two things the gates withheld:
#   1. the external-library overlay of the notebook (_apex_extlib_overlay, unchanged) run on them without the
#      protection: its rank-1 promotion or its rank-2 hedge is taken, unless the matched structure is itself an
#      enveda-180 non-natural structure (the one E180X moved, or any of tier A);
#   2. the first PubChem-only proposals of pc_lists.json at REOPEN_SLOTS (default ranks 2, 4, 6; one place lower when
#      step 1 changed the list). With REOPEN_PROMOTE the first proposal leads when the channel's own promotion rule
#      holds (S > 6 and popularity >= 5). Nothing else moves; the list is cut at 25.
# Every other molecule keeps its bytes. In the scoring run an error stops the notebook on purpose: a silent fallback
# would read on the board as "no such molecules". No E180X change, or none with library_max >= REOPEN_LIB, is a
# regular no-op. The list before this cell is kept in submission_pre_reopen.csv; reopen_audit.json records every row.
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

REOPEN_LIB = float(globals().get("REOPEN_LIB", 0.9))
REOPEN_SLOTS = tuple(int(x) for x in globals().get("REOPEN_SLOTS", (2, 4, 6)))
REOPEN_PROMOTE = bool(globals().get("REOPEN_PROMOTE", False))
REOPEN_EXTLIB = bool(globals().get("REOPEN_EXTLIB", True))
REOPEN_S_TAU, REOPEN_POP_TAU = 6.0, 5.0      # the pipeline's own promotion rule (frozen cell 43)
REOPEN_CAP = 25


def reopen_keys():
    """(metric identity, plain InChIKey first block) of a SMILES, both cached; None when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    taut, c1, c2 = rdMolStandardize.TautomerEnumerator(), {}, {}

    def ident(s):
        if s not in c1:
            k = None
            try:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    Chem.RemoveStereochemistry(m)
                    k = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None
            except Exception:
                k = None
            c1[s] = k
        return c1[s]

    def plain(s):
        if s not in c2:
            k = None
            try:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            c2[s] = k
        return c2[s]
    return ident, plain


def reopen_merge(cur, lead=None, hedge=None, pc=(), slots=(2, 4, 6), ident=str, cap=REOPEN_CAP):
    """One molecule. cur: the final list, best first. lead: a structure that takes rank 1 (the others move down);
    hedge: a structure that takes rank 2 (ignored when lead is given). pc: PubChem-only proposals, best first; the
    first len(slots) of them that are not in the list yet are inserted so that they end at the 1-based ranks `slots`.
    A structure already in the list (same identity) is moved, never doubled. Returns (new list, inserted proposals)."""
    def same(a, b):
        ka, kb = ident(a), ident(b)
        return a == b or (ka is not None and ka == kb)

    out = list(cur)
    top = lead if lead is not None else hedge
    if top is not None:
        out = [s for s in out if not same(s, top)]
        out.insert(0 if lead is not None else min(1, len(out)), top)
    fresh = []
    for p in pc:
        if len(fresh) >= len(slots):
            break
        if p and not any(same(p, s) for s in out) and not any(same(p, s) for s in fresh):
            fresh.append(p)
    used = []
    for pos, p in zip(sorted(slots), fresh):
        out.insert(min(pos - 1, len(out)), p)
        used.append(p)
    out = out[:cap]
    return out, [p for p in used if p in out]


def _reopen_read(path):
    f = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(f.columns) == ["molecule_id", "smiles"], (str(path), list(f.columns))
    return f


def _reopen_main(root, inp, comp=None):
    root, t0 = Path(root), time.time()
    sp = root / "submission.csv"
    final = _reopen_read(sp)
    rep = dict(status="started", lib=REOPEN_LIB, slots=list(REOPEN_SLOTS), promote=REOPEN_PROMOTE, extlib=REOPEN_EXTLIB,
               molecules=len(final), e180x_leader_moves=0, reopened=0, changed=0, rows=[])

    def done(status):
        rep["status"] = status
        rep["seconds"] = round(time.time() - t0, 1)
        (root / "reopen_audit.json").write_text(json.dumps(rep, indent=1))
        print("REOPEN", json.dumps({k: v for k, v in rep.items() if k != "rows"}), flush=True)
        return rep

    pre_p = root / "submission_pre_e180x.csv"
    if not pre_p.is_file():
        return done("no-op: E180X changed no list")
    pre = dict(_reopen_read(pre_p).values)
    post_p = root / "submission_before_vt.csv"                # the tier's input = what E180X wrote
    post = dict(_reopen_read(post_p).values) if post_p.is_file() else dict(final.values)
    rep["post_e180x"] = post_p.name if post_p.is_file() else "submission.csv"
    ev = pd.read_parquet(root / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id").library_max.max().items()}
    moved = {}
    for m in final.molecule_id:
        a, b = pre.get(m, "").split(";")[0], post.get(m, "").split(";")[0]
        if a and b and a != b:
            moved[m] = a
    rep["e180x_leader_moves"] = len(moved)
    todo = [m for m in final.molecule_id if m in moved and lib.get(str(m), 0.0) >= REOPEN_LIB]
    rep["reopened"] = len(todo)
    rep["moved_lib"] = sorted(round(lib.get(str(m), 0.0), 3) for m in moved)[-40:]
    if not todo:
        return done("no-op: no moved leader with library_max >= %.2f" % REOPEN_LIB)

    ident, plain = reopen_keys()
    cur = {m: [s for s in x.split(";") if s] for m, x in final.values}
    tier_a = set()
    if callable(globals().get("ex_sets")):                     # E180X's own sets: a reopened match must not bring one back
        tier_a = set(ex_sets(Path(comp) / "train.parquet", str(inp))[0])
    rep["tier_a"] = len(tier_a)

    ext = {}
    if REOPEN_EXTLIB:
        overlay = globals().get("_apex_extlib_overlay")
        assert callable(overlay), "the external-library overlay function is not defined in this notebook"
        tmp = Path(tempfile.mkdtemp(prefix="reopen_", dir=str(root)))
        try:
            final[final.molecule_id.isin(todo)].to_csv(tmp / "submission.csv", index=False)   # no evidence file: no protection
            overlay(work=str(tmp), inp=str(inp))
            got = dict(_reopen_read(tmp / "submission.csv").values)
            assert set(got) == set(todo), "the overlay returned other molecules"
            ext = {m: [s for s in x.split(";") if s] for m, x in got.items()}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    pc_all = json.loads((root / "pc_lists.json").read_text())
    new = dict(final.values)
    for m in todo:
        a, row = cur[m], dict(molecule_id=str(m), library_max=round(lib.get(str(m), 0.0), 4), n=len(cur[m]))
        gone = plain(moved[m])
        lead = hedge = None
        b = ext.get(m)
        if b and a:
            cand = kind = None
            if b[0] != a[0]:
                cand, kind = b[0], "lead"
            elif len(b) > 1 and (len(a) < 2 or b[1] != a[1]):
                cand, kind = b[1], "hedge"
            if cand is not None:
                k = plain(cand)
                if k is not None and (k == gone or k in tier_a):
                    row["extlib"] = "rejected: enveda-180 structure"
                elif kind == "lead":
                    lead, row["extlib"] = cand, "rank 1"
                else:
                    hedge, row["extlib"] = cand, "rank 2"
        p = pc_all.get(str(m)) or {}
        pcs = [s for s in (p.get("pc") or []) if isinstance(s, str) and s and s != "CCO"]
        slots = list(REOPEN_SLOTS)
        strong = False
        if REOPEN_PROMOTE and lead is None and pcs:
            try:
                strong = float(p.get("S") or 0.0) > REOPEN_S_TAU and float(p.get("top_pop") or 0.0) >= REOPEN_POP_TAU
            except (TypeError, ValueError):
                strong = False
        if lead is not None or hedge is not None:
            slots = [s + 1 for s in slots]
        if strong:
            slots = [1] + slots[1:]
        out, used = reopen_merge(a, lead, hedge, pcs, slots, ident)
        assert 1 <= len(out) <= REOPEN_CAP and len(set(out)) == len(out) and all(s and ";" not in s for s in out), (m, out[:3])
        row.update(pc_listed=len(pcs), pc_inserted=len(used), pc_promoted=bool(strong and used), n_after=len(out),
                   rank1_changed=out[0] != a[0])
        rep["rows"].append(row)
        new[m] = ";".join(out)
    res = final.copy()
    res["smiles"] = [new[m] for m in final.molecule_id]
    assert res.molecule_id.tolist() == final.molecule_id.tolist() and (res.smiles != "").all()
    assert all(x == y for m, x, y in zip(final.molecule_id, final.smiles, res.smiles) if m not in set(todo)), "another row changed"
    rep["changed"] = int((res.smiles != final.smiles).sum())
    rep["rank1_changed"] = int(sum(r["rank1_changed"] for r in rep["rows"]))
    rep["pc_inserted"] = int(sum(r["pc_inserted"] for r in rep["rows"]))
    rep["extlib_taken"] = int(sum(r.get("extlib") in ("rank 1", "rank 2") for r in rep["rows"]))
    shutil.copyfile(sp, root / "submission_pre_reopen.csv")
    res.to_csv(str(sp) + ".reopen_tmp", index=False)
    os.replace(str(sp) + ".reopen_tmp", sp)
    return done("applied")


def _reopen_selftest():
    ident = {"a": "KA", "a2": "KA", "x2": "KX"}.get
    L = list("abcdefg")
    assert reopen_merge(L, pc=["x", "y", "z", "w"], ident=ident) == (["a", "x", "b", "y", "c", "z", "d", "e", "f", "g"], ["x", "y", "z"])
    assert reopen_merge(L, pc=["a2", "x"], ident=ident)[0] == ["a", "x", "b", "c", "d", "e", "f", "g"]          # a2 = a: not doubled
    assert reopen_merge(L, lead="q", pc=["x"], slots=(3, 5, 7), ident=ident)[0] == ["q", "a", "x", "b", "c", "d", "e", "f", "g"]
    assert reopen_merge(L, lead="c", ident=ident)[0] == ["c", "a", "b", "d", "e", "f", "g"]                    # a listed match moves up
    assert reopen_merge(L, hedge="q", pc=["x"], slots=(3, 5, 7), ident=ident)[0] == ["a", "q", "x", "b", "c", "d", "e", "f", "g"]
    assert reopen_merge(L, pc=["x", "y"], slots=(1, 4, 6), ident=ident)[0] == ["x", "a", "b", "y", "c", "d", "e", "f", "g"]
    assert reopen_merge(["a"], pc=["x", "y"], ident=ident)[0] == ["a", "x", "y"]
    assert reopen_merge(L, ident=ident) == (L, [])
    long = [f"s{i}" for i in range(25)]
    out, used = reopen_merge(long, pc=["x", "y", "z"], ident=ident)
    assert len(out) == 25 and out[1] == "x" and out[3] == "y" and out[5] == "z" and used == ["x", "y", "z"] and out[-1] == "s21"


if "ROOT" in globals():
    _reopen_selftest()
    if bool(globals().get("PIPELINE_DONE")):
        _reopen_left = 8.85 * 3600 - (time.time() - float(globals().get("NB_T0", time.time())))
        if _reopen_left < 300:
            print("REOPEN skipped: session time guard, %.0f s left" % _reopen_left, flush=True)
        else:
            _reopen_main(ROOT, INPUT, COMP)          # no try: in the scoring run an error must stop the notebook
    else:
        assert callable(globals().get("_apex_extlib_overlay")), "the external-library overlay function is not defined"
        assert callable(globals().get("ex_sets")), "E180X's ex_sets is not defined"
        _ri, _rp = reopen_keys()
        assert _rp("CC(=O)Oc1ccccc1C(=O)O") == "BSYNRYMUTXBXSQ" and _ri("CC(=O)Oc1ccccc1C(=O)O") is not None
        print("REOPEN commit run: self-test ok, lib", REOPEN_LIB, "slots", REOPEN_SLOTS, "promote", REOPEN_PROMOTE,
              "extlib", REOPEN_EXTLIB, flush=True)
