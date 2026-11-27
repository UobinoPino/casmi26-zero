"""List assembly of the three public notebooks (casmi26.v29.assemble), on synthetic lists."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi26.v29 import assemble as A


def key_fn(s):
    """B3 -> kb3, P0 -> kp0, E1 -> ke1; '?x' has no key."""
    return None if s.startswith("?") else "k" + s[0].lower() + s[1:]


B = [f"B{i}" for i in range(30)]
BK = [key_fn(s) for s in B]
PC = {"pc": [f"P{i}" for i in range(25)], "pc_keys": [f"kp{i}" for i in range(25)], "pc_fz": [7.0] * 25,
          "fz_top": 200.0, "best_pool_fz": 100.0}  # fmt: skip


def test_merge_and_gate_branches():
    f, br = A.merge_lists(B, BK, 0.5, PC)  # small raw-score gap: positions 4, 8, 12, 16, 20
    assert br == "gentle" and f[:8] == ["B0", "B1", "B2", "P0", "B3", "B4", "B5", "P1"]
    assert len(f) == 25 and len(set(f)) == 25
    f, br = A.merge_lists(B, BK, 0.5, dict(PC, fz_top=900.0))  # large gap: 2, 4, 6, 8, 10
    assert br == "aggressive" and f[:4] == ["B0", "P0", "B1", "P1"]
    assert A.merge_lists(B, BK, 0.5, dict(PC, best_pool_fz=float("nan")))[1] == "aggressive"
    assert A.merge_lists(B, BK, 0.5, dict(PC, best_pool_fz=None))[1] == "aggressive"
    assert A.merge_lists(B, BK, 0.5, dict(PC, fz_top=None, pc_fz=[800.0] * 25))[1] == "aggressive"
    f, _ = A.merge_lists(B, BK, 0.5, dict(PC, pc=["Q2", *PC["pc"][1:]], pc_keys=["kb2", *PC["pc_keys"][1:]]))
    assert "Q2" not in f and f[:4] == ["B0", "B1", "B2", "P1"]  # a proposal already in the list
    assert A.merge_lists(B, BK, 0.95, PC) == (B, "untouched")
    assert A.merge_lists(B, BK, 0.5, None) == (B, "no_pc")
    assert A.merge_lists(B, BK, 0.5, dict(PC, pc=[], pc_keys=[])) == (B, "no_pc")
    assert A.merge_lists(B[:1], BK[:1], 0.5, dict(PC, pc=["P0"], pc_keys=["kp0"]))[0] == ["B0", "P0"]


def base_of(lib_max=0.5, n=30):
    return {"m1": (B[:n], BK[:n], lib_max)}


ENG = {"m1": {"smiles": ["E0", "B1"], "keys": ["ke0", "kb1"], "scores": [0.9, 0.8]}}


def test_final_c_is_the_v21_rule():
    out, st = A.final_c(base_of(), {"m1": PC}, ENG, ["m1"], key_fn, None)
    assert out["m1"][:5] == ["B1", "B0", "B2", "E0", "P0"] and len(out["m1"]) == 25  # the notebook's self-test
    assert st["fused"] == 1 and st["gentle"] == 1 and st["top1_changed"] == 1
    out, st = A.final_c(base_of(0.95), {"m1": PC}, ENG, ["m1"], key_fn, None)  # strong library match
    assert out["m1"] == B[:25] and st["fused"] == 0 and st["untouched"] == 1
    out, _ = A.final_c(base_of(), {}, ENG, ["m1"], key_fn, None)  # no PubChem: fusion still applies
    assert out["m1"][:4] == ["B1", "B0", "B2", "E0"]
    out, _ = A.final_c(base_of(), {"m1": PC}, None, ["m1"], key_fn, None)
    assert out["m1"] == A.merge_lists(B, BK, 0.5, PC)[0]
    eng = {"m1": {"smiles": ["E0", "E1"], "keys": [None, "kb0"]}}  # an engine entry without a key
    assert A.final_c(base_of(), {"m1": PC}, eng, ["m1"], key_fn, None)[0]["m1"][0] == "B0"
    # forward order applied, then one SMILES per key (a key-less structure is dropped)
    base = {"m1": (["?x", *B[:5]], [None, *BK[:5]], 0.5)}
    out, _ = A.final_c(base, {}, ENG, ["m1"], key_fn, lambda m, s, k, sc: list(range(len(s)))[::-1])
    assert "?x" not in out["m1"] and out["m1"][0] == "B4"


def test_final_a_fuses_every_molecule():
    out, st = A.final_a(base_of(0.95), {"m1": PC}, ENG, ["m1"], key_fn, None)
    assert st["untouched"] == 1 and st["fused"] == 1  # v29 fuses strong library matches too
    assert out["m1"][:3] == ["B1", "B0", "B2"] and len(out["m1"]) == 25
    out, st = A.final_a(base_of(), {"m1": PC}, {}, ["m1"], key_fn, None)  # no engine lists at all
    assert out["m1"] == A.merge_lists(B, BK, 0.5, PC)[0] and st["fused"] == 0
    out, _ = A.final_a({"m1": ([], [], 0.0)}, {}, {}, ["m1", "m2"], key_fn, None)
    assert out == {"m1": ["CCO"], "m2": ["CCO"]}
    out, _ = A.final_a({"m1": ([], [], 0.0)}, {}, ENG, ["m1"], key_fn, None)
    assert out["m1"] == ["E0", "B1"]
    rev = A.final_a(base_of(), {}, ENG, ["m1"], key_fn, lambda m, s, k, sc: list(range(len(s)))[::-1])
    assert rev[0]["m1"][0] == "B24"  # 25 merged + E0 fused; reversed, the last (B24) comes first


def fake_fuse():
    """ICEBERG / GLACIER stand-ins: order by the forward score where there is one."""

    def rerank(smis, keys, scs, forms, ice, lam=1.0, top_n=60):
        n = min(top_n, len(smis))
        head = sorted(range(n), key=lambda i: -ice.get(smis[i], -1e9))
        return head + list(range(n, len(smis)))

    def rerank_multi(smis, keys, scs, forms, scores, lams, top_n=60):
        n = min(top_n, len(smis))
        tot = [sum(lm * d.get(smis[i], 0.0) for d, lm in zip(scores, lams)) for i in range(n)]
        return sorted(range(n), key=lambda i: -tot[i]) + list(range(n, len(smis)))

    return SimpleNamespace(rerank=rerank), SimpleNamespace(rerank_multi=rerank_multi)


def test_forward_base_reorders_lists_and_keeps_the_gate_value():
    ice_fuse, gl_fuse = fake_fuse()
    base = {"m1": (B[:5], BK[:5], 0.5, [5, 4, 3, 2, 1], ["F"] * 5),
            "m2": (B[:3], BK[:3], 0.5, [3, 2, 1], ["F"] * 3)}  # fmt: skip
    pc = {"m1": dict(PC, pc=PC["pc"][:3], pc_keys=PC["pc_keys"][:3], pc_fz=[9.0, 8.0, 7.0],
                     pc_form=["F"] * 3)}  # fmt: skip
    ice = {"m1": {"B3": 2.0, "B0": 1.0, "P2": 5.0}}
    out, pc2, st = A.forward_base(base, pc, ice, {}, 1.0, 1.0, ice_fuse, gl_fuse)
    assert out["m1"][0][:2] == ["B3", "B0"] and out["m1"][2] == 0.5 and out["m2"][0] == B[:3]
    assert pc2["m1"]["pc"][0] == "P2" and pc2["m1"]["pc_fz"][0] == 9.0  # the gate keeps the top f.z
    assert pc["m1"]["pc"][0] == "P0"  # the input is not changed
    assert st["molecules"] == 1 and st["pc_changed"] == 1 and st["gl"] == 0
    gl = {"m1": {"B4": 10.0}}
    out, _, st = A.forward_base(base, pc, ice, gl, 1.0, 1.0, ice_fuse, gl_fuse)
    assert out["m1"][0][0] == "B4" and st["gl"] == 2  # main list and PubChem list


def test_engine_popularity_and_consensus():
    eng = {"m1": {"smiles": ["E0", "E1", "E2", "E3"], "keys": ["ke0", "ke1", "ke2", "ke3"],
                      "scores": [0.9, 0.8, 0.7, 0.6]}}  # fmt: skip
    keypop = {"ke0": 0.0, "ke2": 0.0, "ke3": 40.0}  # E1 unknown (not in the pool): keeps slot 2
    out = A.pop_rerank_engine(eng, keypop, 0.15)
    assert out["m1"]["smiles"] == ["E3", "E1", "E0", "E2"]
    assert A.pop_rerank_engine(eng, keypop, 0.0) is eng
    assert A.pop_rerank_engine({"m1": {"smiles": ["E0"], "keys": ["ke0"]}}, keypop, 0.15)["m1"]["smiles"] == ["E0"]

    lists = {"A": {"m1": ["B0", "B1", "B2"]}, "B": {"m1": ["B0", "B1", "B2"]},
             "C": {"m1": ["B1", "B0", "CCO"]}, "ours": None}  # fmt: skip
    out = A.consensus(lists, {"A": 1.0, "B": 0.5, "C": 1.0, "ours": 0.4}, ["m1", "m2"], key_fn)
    assert out["m1"] == ["B0", "B1", "B2"] and out["m2"] == ["CCO"]  # B tips the tie to A's order
    out = A.consensus(lists, {"C": 1.0, "A": 1.0}, ["m1"], key_fn)
    assert out["m1"][0] == "B1"  # a tie goes to the first list named
    ag = A.agreement(lists["A"], lists["C"], key_fn)
    assert ag["molecules"] == 1 and ag["same_top1"] == 0.0 and ag["top10_overlap"] == pytest.approx(0.2)
    assert np.isnan(A.agreement({}, {}, key_fn).get("top10_overlap", np.nan))


def test_runtime_files_are_packaged_and_marked(tmp_path):
    from casmi26 import v29

    files = v29.copy_files(v29.ENGINE_FILES + v29.PUBCHEM_FILES, tmp_path)
    assert [f.name for f in files] == list(v29.ENGINE_FILES + v29.PUBCHEM_FILES)
    for f in files:
        compile(f.read_text(), str(f), "exec")
    runner = (tmp_path / "eng_runner.py").read_text()
    assert "scores=scores" in runner and "casmi26:" in runner  # the blend scores (engine popularity)
    probe = (tmp_path / "probe_core2.py").read_text()
    assert probe.count("def probe_one") == 2 and "diag['raw']" in probe  # CORE + the v17 patch
    assert "pc_raw=raw.get('pc', [])" in (tmp_path / "pc_runner.py").read_text()


def test_merge_engines_folds_a_third_engine_into_the_second():
    eng = {"m1": {"smiles": ["E0", "E1", "E2"], "keys": ["ke0", "ke1", "ke2"]}}
    ours = {"m1": ["E1", "X9", "?x", "CCO"], "m2": ["X1"]}
    out = A.merge_engines(eng, ours, 0.6, key_fn)
    assert out["m1"]["smiles"] == ["E1", "E0", "E2", "X9"]  # E1: 1/5 + 0.6/4; E2: 1/6; X9: 0.6/5
    assert out["m1"]["keys"] == ["ke1", "ke0", "ke2", "kx9"] and len(out["m1"]["scores"]) == 4
    assert out["m2"]["smiles"] == ["X1"]  # a molecule the second engine has no list for
    assert A.merge_engines(eng, None, 0.6, key_fn) is eng and A.merge_engines(eng, ours, 0.0, key_fn) is eng
    assert len(A.merge_engines(eng, {"m1": [f"X{i}" for i in range(60)]}, 0.6, key_fn)["m1"]["smiles"]) == 40


# ---- fusion_core: the stages ported from the V30 and Forensics Lab V10 notebooks (off by default) ----
def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9) if len(x) else x


def z_fuse():
    """Forward-model stand-ins that work as the real ones: z(list score) + weighted forward scores."""

    def total(smis, scs, terms, lams, n):
        return _z(scs[:n]) + sum(lm * np.array([d.get(s) or 0.0 for s in smis[:n]]) for d, lm in zip(terms, lams))

    def rerank(smis, keys, scs, forms, ice, lam=1.0, top_n=60):
        n = min(top_n, len(smis))
        return [int(i) for i in np.argsort(-total(smis, scs, [ice], [lam], n), kind="stable")] + list(range(n, len(smis)))

    def rerank_multi(smis, keys, scs, forms, scores, lams, top_n=60):
        n = min(top_n, len(smis))
        return [int(i) for i in np.argsort(-total(smis, scs, scores, lams, n), kind="stable")] + list(range(n, len(smis)))

    return SimpleNamespace(rerank=rerank), SimpleNamespace(rerank_multi=rerank_multi)


def fc_build(cfg, lib_max=0.5, eng=None, ice=None, gl=None, frag=None, **kw):
    from casmi26.v29 import fusion_core as FC

    base = {"m1": [B[:6], BK[:6], lib_max, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0], ["F"] * 6, list(range(6))]}
    eng = {"m1": {"smiles": ["B1", "E0"], "keys": ["kb1", "ke0"]}} if eng is None else eng
    ice_fuse, gl_fuse = z_fuse()
    sub, st = FC.build_submission(base, {}, eng, {"m1": ice} if ice else {}, {"m1": gl} if gl else {}, cfg, ["m1"], ["m1"],
                                  ice_fuse=ice_fuse, gl_fuse=gl_fuse, score_key=key_fn, formula=lambda s: "F",
                                  log=lambda *a: None, frag_scores={"m1": frag} if frag else None, **kw)  # fmt: skip
    return sub.smiles[0].split(";"), st


def test_extlib_bonus_and_library_rule():
    from casmi26.v29 import fusion_core as FC

    # the reference library: B2 under its own key, E0 under a key that is not the metric's, B5 100 ppm away
    lib = {"[M+H]+": (np.array([200.0, 200.001, 200.02]), np.array(["E0", "B2", "B5"]), np.array(["other", "kb2", "kb5"])),
           "[M+Na]+": (np.array([222.0]), np.array(["B4"]), np.array(["kb4"]))}  # fmt: skip
    info = {"m1": [(200.0, "[M+H]+")]}
    keys, smis = FC.ext_window(lib, info["m1"], 15.0)
    assert keys == {"other", "kb2"} and smis == ["E0", "B2"]
    assert FC.ext_window(lib, (200.0, "[M+H]+"), 15.0) == (keys, smis)  # the V30 form: one pair per molecule
    assert FC.ext_window(lib, [(200.0, "[M+H]+"), (222.0, "[M+Na]+"), (float("nan"), "[M+H]+"), (300.0, "[M-H]-")])[1] == ["E0", "B2", "B4"]
    assert FC.ext_window(lib, None) == (set(), []) and FC.ext_window(lib, []) == (set(), [])

    plain, st0 = fc_build({})
    # rank fusion, 1 / (3 + rank) + 0.6 / (3 + engine rank): B1 0.35, B0 0.25, B2 0.167, B3, B4, E0 0.12, B5
    assert plain == ["B1", "B0", "B2", "B3", "B4", "E0", "B5"] and "ext" not in st0
    same, st = fc_build({}, mol_info=info, ext_lib=lib)  # passed but not switched on
    assert same == plain and st == st0
    out, st = fc_build({"USE_EXTLIB": True}, mol_info=info, ext_lib=lib)
    # + 0.05 for B2 (the library's key) and E0 (the metric's key): E0 0.17 passes B3 and B4
    assert out == ["B1", "B0", "B2", "E0", "B3", "B4", "B5"]
    assert st["ext"] == {"molecules": 1, "structures": 2, "bonus": 2, "top1_changed": 0}
    out, st = fc_build({"USE_EXTLIB": True, "EXT_BONUS": 0.3}, mol_info=info, ext_lib=lib)
    assert out[:4] == ["B2", "E0", "B1", "B0"] and st["ext"]["top1_changed"] == 1
    assert fc_build({"USE_EXTLIB": True, "EXT_BONUS": 0.3}, mol_info={"m1": [(200.0, "[M-H]-")]}, ext_lib=lib)[0] == plain
    assert fc_build({"USE_EXTLIB": True, "EXT_BONUS": 0.3}, mol_info=info, ext_lib=None)[0] == plain
    # a candidate whose standard InChIKey14 is the library's ("STD-B3" for B3): matched through plain_key only
    lib3 = {"[M+H]+": (np.array([200.0]), np.array(["b3-as-the-library-writes-it"]), np.array(["STD-B3"]))}
    assert fc_build({"USE_EXTLIB": True, "EXT_BONUS": 0.3}, mol_info=info, ext_lib=lib3)[0] == plain
    out, st = fc_build({"USE_EXTLIB": True, "EXT_BONUS": 0.3}, mol_info=info, ext_lib=lib3, plain_key=lambda x: "STD-" + x)
    assert out[:3] == ["B3", "B1", "B0"] and st["ext"]["bonus"] == 1

    # a library hit: the fusion moved B1 over B0, LIB_PROTECT puts the main list's first candidate back
    hit, st = fc_build({}, lib_max=0.95)
    assert hit[0] == "B1" and st["fuse"]["top1_changed"] == 1
    kept, st = fc_build({"LIB_PROTECT": True}, lib_max=0.95)
    assert kept[:3] == ["B0", "B1", "B2"] and st["fuse"] == {"top1_changed": 0, "ice_reordered": 0, "protected": 1}
    assert sorted(kept) == sorted(hit)  # nothing lost, nothing listed twice
    assert fc_build({"LIB_PROTECT": True})[0] == plain  # not a library hit: the fusion decides
    out, st = fc_build({"LIB_PROTECT": True, "USE_EXTLIB": True, "EXT_BONUS": 0.3}, lib_max=0.95, mol_info=info, ext_lib=lib)
    assert out[:4] == ["B0", "B2", "E0", "B1"] and st["fuse"]["protected"] == 1  # also against the bonus ...
    ice = {"B0": 0.0, "B3": 9.0}
    out, _ = fc_build({"LIB_PROTECT": True, "ICE_LAM_LIB": 1.0}, lib_max=0.95, ice=ice)
    assert out[0] == "B3"  # ... but the main list's own first candidate is the forward models' to choose
    assert fc_build({"LIB_PROTECT": True, "ICE_LAM_LIB": 0.0}, lib_max=0.95, ice=ice)[0][0] == "B0"

    # FILL_25: reference structures top up a short list, after the engine's
    short, st = fc_build({"USE_EXTLIB": True, "FILL_25": True}, eng={}, mol_info=info, ext_lib=lib)
    assert short == [*B[:6], "E0"] and st["fill"] == {"molecules": 1, "added": 1}
    assert fc_build({"USE_EXTLIB": True, "FILL_25": True, "EXT_FILL": False}, eng={}, mol_info=info, ext_lib=lib)[0] == B[:6]


def test_extlib_index_from_parquet(tmp_path):
    import pandas as pd

    from casmi26.v29 import fusion_core as FC

    pd.DataFrame({"adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"], "precursor_mz": [300.0, 100.0, 98.0, None],
                  "normalized_smiles": ["B1", "B0", None, "B3"], "inchikey14": ["kb1", "kb0", "kx", None],
                  "peaks": ["..", "..", "..", ".."]}).to_parquet(tmp_path / "ext_meta.parquet")  # fmt: skip
    lib, n = FC.load_extlib(tmp_path / "ext_meta.parquet")
    assert n == 3 and sorted(lib) == ["[M+H]+", "[M-H]-"]
    assert lib["[M+H]+"][0].tolist() == [100.0, 300.0] and lib["[M+H]+"][1].tolist() == ["B0", "B1"]
    assert FC.ext_window(lib, [(98.0, "[M-H]-")]) == ({"kx"}, [])  # a spectrum without a structure still names its key


def test_fiora_is_a_third_forward_term():
    ice, fio = {"B0": 0.0, "B1": 0.1}, {"B4": 9.0, "E0": 5.0}
    plain, st0 = fc_build({}, ice=ice)
    same, st = fc_build({}, ice=ice, fiora_scores={"m1": fio})  # passed but not switched on
    assert same == plain and st == st0 and plain[0] == "B1"
    out, st = fc_build({"USE_FIORA": True, "FIORA_LAM": 0.5}, ice=ice, fiora_scores={"m1": fio})
    assert out[0] == "B4" and st["fiora"] == {"molecules": 1, "changed_top1": 1, "pc": 0, "fused": 1}
    # a molecule ICEBERG cannot score (negative mode): FIORA alone re-ranks it
    assert fc_build({}, fiora_scores={"m1": fio})[0][0] == "B1"
    assert fc_build({"USE_FIORA": True}, fiora_scores={"m1": fio})[0][0] == "B4"
    # the fragment score fills the gap the forward models leave: with FIORA there is none
    frag = {"B5": 9.0}
    gap = {"FRAG_LAM": 0.5, "FRAG_MODE": "gap"}
    assert fc_build(gap, frag=frag)[0][0] == "B5" and fc_build(gap, frag=frag)[1]["frag"]["molecules"] == 2
    out, st = fc_build(dict(gap, USE_FIORA=True), frag=frag, fiora_scores={"m1": fio})
    assert out[0] == "B4" and "frag" not in st
    out, st = fc_build({"FRAG_LAM": 9.0, "FRAG_MODE": "all", "USE_FIORA": True}, frag=frag, fiora_scores={"m1": fio})
    assert out[0] == "B5" and st["frag"]["molecules"] == 2  # "all": one sum with the forward terms
    # a library hit with FIORA_LAM_LIB 0: exactly the list without FIORA, the fragment score included
    lib0, st0 = fc_build(gap, lib_max=0.95, frag=frag)
    lib1, st1 = fc_build(dict(gap, USE_FIORA=True, FIORA_LAM_LIB=0.0), lib_max=0.95, frag=frag, fiora_scores={"m1": fio})
    assert lib1 == lib0 and st1["fiora"] == {"molecules": 0, "changed_top1": 0, "pc": 0, "fused": 0}
    assert fc_build(dict(gap, USE_FIORA=True), lib_max=0.95, frag=frag, fiora_scores={"m1": fio})[0] != lib0
    # scores that are all None, or no scores at all, are no coverage
    assert fc_build({"USE_FIORA": True}, ice=ice, fiora_scores={"m1": {"B4": None}})[0] == plain
    assert fc_build({"USE_FIORA": True}, ice=ice, fiora_scores=None)[0] == plain


def test_promotion_puts_a_documented_pubchem_outlier_first():
    """V18's rule in stage B: the popularity channel's first structure leads when S and its popularity pass."""
    from casmi26.v29 import fusion_core as FC

    def run(cfg, lib_max=0.5, promo=None, eng=None):
        base = {"m1": [B[:6], BK[:6], lib_max, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0], ["F"] * 6, list(range(6))]}
        pc = {"m1": {"pc": ["P0", "P1"], "pc_keys": ["kp0", "kp1"], "pc_fz": [9.0, 8.0], "best_pool_fz": 5.0}}
        if promo:
            pc["m1"]["promo"] = promo
        sub, st = FC.build_submission(base, pc, eng or {}, {}, {}, cfg, ["m1"], ["m1"], score_key=key_fn,
                                      formula=lambda s: "F", log=lambda *a: None)  # fmt: skip
        return sub.smiles[0].split(";"), st["merge"]

    slots = ["B0", "B1", "B2", "P0", "B3", "B4", "B5", "P1"]  # the base notebook: PubChem at 4 and 8
    strong = {"smiles": "P1", "key": "kp1", "S": 7.5, "pop": 9.0}
    assert run({})[0] == slots and run({}, promo=strong)[0] == slots  # off unless PC_PROMOTE_S is set
    out, st = run({"PC_PROMOTE_S": 6.0}, promo=strong)
    assert out == ["P1", "B0", "B1", "B2", "P0", "B3", "B4", "B5"] and st["promoted"] == 1  # the others keep their order
    for weak in ({"S": 5.9, "pop": 9.0}, {"S": 7.5, "pop": 4.9}, {"S": None, "pop": 9.0}, {"S": 7.5, "pop": None}):
        out, st = run({"PC_PROMOTE_S": 6.0}, promo=dict(strong, **weak))
        assert out == slots and "promoted" not in st
    out, st = run({"PC_PROMOTE_S": 6.0}, lib_max=0.95, promo=strong)  # a library hit: the list is left alone
    assert out == B[:6] and st == {"untouched": 1, "gentle": 0, "aggressive": 0, "no_pc": 0}
    # a structure the list already holds (with the join) moves up under its key, in the PubChem spelling
    out, st = run({"PC_PROMOTE_S": 6.0}, promo={"smiles": "b2", "key": "kb2", "S": 7.5, "pop": 9.0})
    assert out[:4] == ["b2", "B0", "B1", "P0"] and "B2" not in out and st["promoted"] == 1
    out, st = run({"PC_PROMOTE_S": 6.0}, promo={"smiles": "B0", "key": "kb0", "S": 7.5, "pop": 9.0})
    assert out == slots and st["promoted_already_first"] == 1
    # V18's second trigger, the f.z gap to the best pool candidate (9 - 5 = 4 here)
    assert run({"PC_PROMOTE_REL": 3.0}, promo=dict(strong, S=0.0, pop=0.0))[0][0] == "P1"
    assert run({"PC_PROMOTE_REL": 5.0}, promo=dict(strong, S=0.0, pop=0.0))[0] == slots
    # the second engine's fusion comes after it, as in V18: a promoted structure it does not list can lose the place
    out, _ = run({"PC_PROMOTE_S": 6.0}, promo=strong, eng={"m1": {"smiles": ["B0"], "keys": ["kb0"]}})
    assert out[:2] == ["B0", "P1"]


def test_pc_join_helpers():
    """The join module is the 0.420 notebook's, copied; its pure helpers work in this package."""
    from casmi26.v29 import pc_join as J

    pc = {"pc": ["P0", "P1", "P2"], "pc_keys": ["kp0", "kp1", "kp2"], "pc_fz": [9.0, 7.0, 5.0], "best_pool_fz": 6.0}
    assert J.select_injection(pc, 2) == [0, 1] and J.select_injection(pc, 0) == [] and J.select_injection(None, 5) == []
    assert J.select_injection(pc, 5, lib_max=0.8, max_lib=0.7) == [] and J.select_injection(pc, 5, lib_max=0.6, max_lib=0.7) == [0, 1, 2]
    assert J.select_injection(pc, 5, min_rel=0.5) == [0, 1]
    recs = [{"key": "kp0"}, {"key": "kb1"}, {"key": "kg"}, {"key": "kp0"}, {"key": "kp1"}]
    out = J.inject_last([{"key": "kg"}], recs, {"kb1"})  # not a pool key of the window, not generated, not twice
    assert [r["key"] for r in out] == ["kg", "kp0", "kp1"]
    assert J.split_for_slots(pc, [0], "rest")["pc"] == ["P1", "P2"] and J.split_for_slots(pc, [0], "none") is None
    assert J.rank_two_tier(np.array([3.0, 3.0, 1.0]), np.array([1, 0, 0])).tolist() == [0.5, 0.0, 1.0]
