"""Variant v4b-ours-glmh-join-titan-fuse: the 0.421 kernel + Titan's fusion: adaptive weight, two locks, formula diversity. Written by scripts/make_kernels.py from kaggle/v4b.

The public "v4n Fusion + Popularity Prior + Library Gate [LB 0.409]" notebook, with this
repository's own list as a third engine (casmi26.v29; GPU, internet off).

The pipeline is the notebook's, stage by stage: second engine (two-ranker, ChEBI / LIPID MAPS) ->
PubChem channel (raw f.z order: the notebook found the popularity prior there worth nothing with
the public arrays) -> main engine (FPNet full1) -> ICEBERG + GLACIER on the union of all
candidates -> fragment score for molecules the forward models cannot score -> fusion_core:
popularity prior on the main list (POP_MU 0.25), forward models switched off for library hits,
gated PubChem merge, reciprocal-rank fusion with the second engine, forward re-rank of the fused
list. With OURS_W = 0 it is that notebook.

Our list (library search + analog propagation + class-2 ranker + PubChem gate; +0.007 on the
board when added to the combined notebooks, 0.398 -> 0.407 and 0.401 -> 0.405) enters one of two
ways:
  OURS_MODE "consensus"  rank-fused with the final list, weight OURS_W against 1 for the
                         notebook's list (the 0.407 run had 0.35 against three lists worth 2.5,
                         i.e. 0.14 here);
  OURS_MODE "engine"     folded into the second engine's list (weight OURS_W against it), so its
                         candidates are scored by ICEBERG / GLACIER and fused in the notebook's
                         stage C like the second engine's own.
GL_MH restricts GLACIER to [M+H]+ spectra (the v29 notebook's change, +0.006 there). NO_GEN leaves
the main engine's generated candidates (pool id < 0, its only answers for molecules in no database)
out of the main list: the score difference is what they are worth on the board. SET overrides
any CFG value. The save-version run ranks 12 molecules and also forces the gate and the fusion on
all of them; the log ends with "SUBMISSION: v4b ..." and "AUDIT: complete". Variants are written
by scripts/make_kernels.py from this file.

Three stages of two public notebooks built on this one are in the template, off unless SET turns
them on (casmi26.v29.fusion_core has the details):
  USE_EXTLIB   "V30 ExtLib Provenance": a candidate with an experimental reference spectrum in the
               external library takumuhata/casmi26-extlib (same adduct, precursor within 15 ppm)
               gets EXT_BONUS in the rank fusion with the second engine; with FILL_25 those
               structures also fill short lists.
  LIB_PROTECT  the same notebook's rule that the fusion never moves the first candidate of a
               library hit.
  USE_FIORA    "Forensics Lab V10": FIORA (ahmedberatozer/casmi26-fiora-os-v1) as a third forward
               model, which also scores negative-mode spectra.
Two changes of two further notebooks let a structure that only PubChem lists reach the first place
(in the base notebook it is written into slots 4, 8, 12, ... of the finished list):
  PC_JOIN_N    "v4n Fusion + PubChem Join [LB 0.420]", by the authors of the base notebook: the best
               N structures of the PubChem channel enter the main engine as ordinary candidates
               (casmi26.v29.pc_join, their module): same features, same ranker, same forward models.
               PC_JOIN_MAX_LIB keeps molecules the library answers as they are.
  PC_PROMOTE_S "V18 Sovereign Zenith": the first structure of the PubChem channel run *with* the
               popularity prior leads the list when it is a strong outlier (S > PC_PROMOTE_S) and
               well documented (popularity >= PC_PROMOTE_POP); never for a library hit.
  PC_JOIN_OURS our own pipeline's best PubChem-only structures (its evidence pass over the PubChem
               window; alone, that ordering was worth 0.044 on the board) join as well: a second
               proposer next to the PubChem channel's fingerprint score. Our pipeline then runs
               before the main engine.
  ICE_SURROGATE (in the 0.420 notebook, switched off there) ICEBERG only knows [M+H]+ and [M+Na]+:
               "gap" scores a molecule measured only as [M+NH4]+ or after water loss against the
               [M+H]+ prediction (casmi26.v29.surrogate).
PROBE names one provenance class ("train", "pool", "pubchem", "generated"): the submission keeps
the structures of that class at their ranks and puts placeholders that cannot be an answer
everywhere else, so its score is the part of the kernel's score that class earns (the classes add
up to the whole). Not a candidate for the best score.
With SET, the save-version run also builds the list without it and reports the visible library hits
whose first candidate differs ("LIBRARY HITS: ..."): scripts/ship.sh submits only when none does.
The visible molecules are library hits, which the join's gate leaves alone, so the save-version run
also joins every one of them in a second engine pass (the exercise) and sends those lists through
the forward models and the forced fusion: a fault in the join fails that run, not the hidden one.
"""

import gc
import glob
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

VARIANT = "ours-glmh-join-titan-fuse"
OURS_W = 0.14
OURS_MODE = "consensus"
GL_MH = True
NO_GEN = False  # probe: leave the generated (class-3) candidates out of the main list
PROBE = ""  # "train" | "pool" | "pubchem" | "generated": submit that provenance class alone, at its ranks
SET: dict = {"PC_JOIN_N": 50, "PC_JOIN_MAX_LIB": 0.7, "FUSE_ALPHA_LOWLIB": 0.7, "CONSENSUS_LOCK": True, "LIB_PROTECT": True, "DIVERSIFY": True}
KERNEL_START = time.time()
INPUT = os.environ.get("CASMI_KAGGLE_INPUT", "/kaggle/input")  # overridden only by the tests
WORK = os.environ.get("CASMI_KAGGLE_WORKING", "/kaggle/working")
DEADLINE = KERNEL_START + 8.75 * 3600  # Kaggle stops a notebook at 9 h

# every knob of the public notebook (its config cell, verbatim) ...
CFG = dict(  # noqa: C408
    VERSION="ours-v1-baseline",
    TOPN=60, FP_BANK="full1",
    LIB_TAU=0.9, REL_TH=600.0, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
    USE_PC=True, PC_N1=5000, PC_WORKERS=4,
    USE_ICE=True, ICE_LAM=1.0, ICE_BUDGET=5400, ICE_PC=True, ICE_UNION=True, ICE_UNION_K=40,
    USE_GL=True, GL_LAM=1.0, GL_BUDGET=4000,
    USE_ENG=True, FUSE_ALPHA=0.6, FUSE_KRR=3.0, FUSE_N=40, FUSE_ENG_K=40,
    POP_MU=0.0, FRAG_LAM=0.0, FRAG_MODE="all",
    POST_ICE_LAM=None, POST_GL_LAM=None, ICE_LAM_LIB=None, GL_LAM_LIB=None, FUSE_SKIP_LIB=None,
    FILL_25=False, POP_LIB_OFF=False, FRAG_LIB_OFF=False,
    SMOKE_N=12, SMOKE_ICE_BUDGET=300, STAGE_TIMEOUT_S=4 * 3600,
)  # fmt: skip
# ... and the five values that make its 0.409 version
CFG.update({"VERSION": "v4b-libgate-pop025", "POP_MU": 0.25, "FRAG_LAM": 0.5, "FRAG_MODE": "gap",
            "ICE_LAM_LIB": 0.0, "GL_LAM_LIB": 0.0})  # fmt: skip
# ... and the stages of the notebooks built on it (V30 ExtLib, Forensics Lab V10 FIORA): off here
CFG.update({"USE_EXTLIB": False, "EXT_BONUS": 0.05, "EXT_PPM": 15.0, "EXT_FILL": True, "LIB_PROTECT": False,
            "USE_FIORA": False, "FIORA_LAM": 0.5, "FIORA_LAM_LIB": None, "POST_FIORA_LAM": None,
            "FIORA_BUDGET": 2000, "SMOKE_FIORA_BUDGET": 600})  # fmt: skip
# ... and the two ways a PubChem-only structure can reach the first place (0.420 notebook, V18): off here
CFG.update({"PC_JOIN_N": 0, "PC_JOIN_ORDER": "first", "PC_JOIN_MAX_LIB": None, "PC_JOIN_MIN_REL": None,
            "PC_PROMOTE_S": None, "PC_PROMOTE_POP": 5.0, "PC_PROMOTE_REL": None,
            "PC_POP_LAM": 0.25, "PC_POP_UNION": 200,
            "PC_JOIN_OURS": 0, "ICE_SURROGATE": False, "GL_SURROGATE": False})  # fmt: skip
# ... and the breadth of the engine's class-3 generator (reactions applied to the spectral analogs): its own values.
# scripts/c3_reach.py, 150 hidden gold molecules: the answer is generated for 38% with 6 parents, 48% with 20
CFG.update({"GEN_PARENTS": 6, "GEN_MIN_SIM": 0.3, "GEN_PER_PARENT": 60, "GEN_TOTAL": 150})
# ... and what three more notebooks on this base change (off here): "Apex v180 Sovereign Titan" (engine 2 with four
# ranker seeds and 250 analogs, adduct reconciliation, engine-2 weight 0.70 without a near library match, the
# main/engine-2 consensus kept first, formula diversity in ranks 8-25) and "V1.1 metric audit and safe tail"
# (lists rewritten in the metric's identity, freed slots filled with further ranked and then mass-matched structures)
CFG.update({"ENG_SEEDS": 2, "ENG_N_ANALOG": 200, "ADDUCT_RECON": False,
            "FUSE_ALPHA_LOWLIB": None, "LOWLIB_TAU": 0.7, "CONSENSUS_LOCK": False, "DIVERSIFY": False,
            "SAFE_TAIL": False})  # fmt: skip
CFG0 = dict(CFG)  # the configuration without SET
unknown = set(SET) - set(CFG)
assert not unknown, f"SET names no CFG value: {unknown}"
CFG.update(SET)
assert PROBE in ("", "train", "pool", "pubchem", "generated"), PROBE
assert CFG["PC_JOIN_OURS"] <= 0 or (CFG["PC_JOIN_N"] > 0 and OURS_W > 0), "PC_JOIN_OURS needs the join and our list"
assert CFG["ICE_SURROGATE"] in (False, "gap", "all"), CFG["ICE_SURROGATE"]

# ---- our wheels (the casmi26 package and RDKit 2026.03.3, the metric's version) ---------------
OUR_DATASETS = ("casmi26-code", "casmi26-wheels")
_roots = [p for p in Path(INPUT).rglob("casmi26-*") if p.is_dir() and p.name in OUR_DATASETS]
_wheels = sorted({str(w) for r in _roots for w in r.rglob("*.whl")})
if not _wheels:
    sys.exit("No wheels found: attach casmi26-code and casmi26-wheels.")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *_wheels],
               check=True)  # fmt: skip
print("casmi26", version("casmi26"), "| rdkit", version("rdkit"), "| variant", VARIANT, flush=True)
import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

from casmi26 import v29 as V29
from casmi26.v29 import assemble as AS
from casmi26.v29 import adducts, fusion_core, safe_tail

assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion  # the derivation priors need it
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def left() -> float:
    return DEADLINE - time.time()


# ---- inputs -------------------------------------------------------------------------------------
_required = {
    "v4b engine": "casmi26-v4b-models/**/casmi/engine.py",
    "v4b manifest": "casmi26-v4b-models/**/MANIFEST.json",
    "v3 engine": "casmi26-v3-models/**/casmi/engine.py",
    "v3 ranker": "casmi26-v3-models/**/ranker_0.pkl",
    "v2 pool": "pool_meta.parquet",
    "PubChem tier": "pc_smiles.npy",
    "ICEBERG": "casmi26-iceberg/**/ice_runner.py",
    "GLACIER": "casmi26-glacier/**/gl_runner.py",
    "full1 FPNet": "casmi26-fpnet-full1/**/fpnet_full1.pt",
    "second-engine FP models": "casmi26-fp-models-v2/**/fp_*.pt",
    "second-engine ranker rows": "sim_rank_rows_nofp.npz",
    "reference ranker rows": "rank_train.npz",
    "BIO fingerprints": "bio_fp.npy",
    "COCONUT fingerprints": "coco_fp.npy",
    "pool SID prior": "casmi26-pubchem-popularity-prior/**/pool_lsid.npy",
    "pool PMID prior": "casmi26-pubchem-popularity-prior/**/pool_lpmid.npy",
    "train": "train.parquet",
    "test": "test.parquet",
    "submission template": "sample_submission.csv",
}
if CFG["USE_EXTLIB"]:
    _required["ExtLib reference spectra"] = "ext_meta.parquet"
if CFG["USE_FIORA"]:
    _required["FIORA"] = "casmi26-fiora-os-v1/**/fiora_runner.py"
PROMOTE = CFG["PC_PROMOTE_S"] is not None or CFG["PC_PROMOTE_REL"] is not None
if PROMOTE:
    _required["PubChem popularity arrays"] = "casmi26-pubchem-popularity-prior/**/pc_lsid.npy"
_missing = [f"{k}: {v}" for k, v in _required.items() if not glob.glob(f"{INPUT}/**/{v}", recursive=True)]
if _missing:
    raise FileNotFoundError("Missing inputs:\n  " + "\n  ".join(_missing))
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator and rerun.")
print("Inputs ready; GPU:", torch.cuda.get_device_name(0), flush=True)

os.makedirs(f"{WORK}/numba_cache", exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = f"{WORK}/numba_cache"
for _k in ("CASMI_POP_DIR", "CASMI_POP_LAM", "CASMI_POP_UNION"):  # no popularity in the PubChem channel
    os.environ.pop(_k, None)
V4CODE = os.path.dirname(os.path.dirname(find("casmi26-v4b-models/**/casmi/engine.py")))
V4MOD = os.path.dirname(find("casmi26-v4b-models/**/MANIFEST.json"))
V3CODE = os.path.dirname(os.path.dirname(find("casmi26-v3-models/**/casmi/engine.py")))
V3MOD = os.path.dirname(find("casmi26-v3-models/**/ranker_0.pkl"))
POOL_DIR = os.path.dirname(find("pool_meta.parquet"))
PC_DIR = os.path.dirname(find("pc_smiles.npy"))
COMP = os.path.dirname(find("test.parquet"))
MAN = json.loads(Path(V4MOD, "MANIFEST.json").read_text())
bad = []
for rel, h in sorted(MAN["files"].items()):
    p = os.path.join(V4CODE, rel[len("code/"):]) if rel.startswith("code/") else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f"dataset files differ from MANIFEST.json: {bad}"
log(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}")
AUDIT = {"variant": VARIANT, "ours_w": OURS_W, "ours_mode": OURS_MODE, "gl_mh": GL_MH, "no_gen": NO_GEN, "set": SET,
         "probe": PROBE}

# ---- smoke switch: the save-version run ranks SMOKE_N molecules --------------------------------
_te = pd.read_parquet(os.path.join(COMP, "test.parquet"), columns=["molecule_id", "spectrum_id"])
_sig = hashlib.md5(",".join(sorted(_te.spectrum_id.astype(str))).encode()).hexdigest()
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or _sig != "654e030e4173780e945252b4a5adf70b"
ICE_BUDGET = CFG["ICE_BUDGET"]
if not IS_RERUN:
    SM = f"{WORK}/smoke_comp"
    os.makedirs(SM, exist_ok=True)
    _full = pd.read_parquet(os.path.join(COMP, "test.parquet"))
    _keep = sorted(_full.molecule_id.unique())[: CFG["SMOKE_N"]]
    _full[_full.molecule_id.isin(_keep)].to_parquet(os.path.join(SM, "test.parquet"))
    for _f in ["train.parquet", "sample_submission.csv"]:
        if not os.path.exists(os.path.join(SM, _f)):
            os.symlink(os.path.join(COMP, _f), os.path.join(SM, _f))
    COMP = SM
    ICE_BUDGET = CFG["SMOKE_ICE_BUDGET"]
log("RERUN", IS_RERUN, "| sig", _sig, "| COMP", COMP, "| ICE_BUDGET", ICE_BUDGET)

# ---- engine 2 in its own process ----------------------------------------------------------------
ENG_DIR = f"{WORK}/eng"
V29.copy_files(V29.ENGINE_FILES, ENG_DIR)
ENG = {}
if CFG["USE_ENG"]:
    try:
        _t0 = time.time()
        _env = dict(os.environ, CASMI_ENG_SEEDS=str(int(CFG["ENG_SEEDS"])), CASMI_ENG_N_ANALOG=str(int(CFG["ENG_N_ANALOG"])))
        rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, "eng_runner.py"), os.path.join(COMP, "test.parquet"),
                             os.path.join(COMP, "train.parquet"), os.path.join(COMP, "sample_submission.csv"),
                             f"{WORK}/eng_lists.json"], capture_output=True, text=True, cwd=ENG_DIR, check=False, env=_env,
                            timeout=max(600, min(CFG["STAGE_TIMEOUT_S"], left() - 4.5 * 3600)))
        print(rr.stdout[-3000:])
        print(rr.stderr[-3000:])
        _es = [ln for ln in rr.stdout.splitlines() if ln.startswith("engine 2: seeds")]
        log(_es[0] if _es else "engine 2: no settings line")
        ENG = json.loads(Path(WORK, "eng_lists.json").read_text())
        log("engine lists", len(ENG), f"{time.time() - _t0:.0f}s")
    except Exception as e:  # noqa: BLE001
        print("ENGINE-2 FAILED -> v4 lists kept:", repr(e), flush=True)
AUDIT["engine_lists"] = len(ENG)

# ---- PubChem-only channel in its own process (raw f.z order) -----------------------------------
V29.copy_files(V29.PUBCHEM_FILES, WORK)
PC, PC_DEEP = {}, {}
_pc_env = dict(os.environ, CASMI_PC_K=str(max(25, CFG["PC_JOIN_N"])))  # the join reads a deeper list
if PROMOTE:  # V18: the same pass also ranks with the popularity prior; the lists the fusion uses stay in raw f.z order
    _pc_env.update(CASMI_POP_DIR=os.path.dirname(find("casmi26-pubchem-popularity-prior/**/pc_lsid.npy")),
                   CASMI_POP_LAM=str(CFG["PC_POP_LAM"]), CASMI_POP_UNION=str(CFG["PC_POP_UNION"]))
if CFG["USE_PC"]:
    try:
        rr = subprocess.run([sys.executable, f"{WORK}/pc_runner.py", V3CODE, V3MOD, POOL_DIR, PC_DIR,
                             os.path.join(COMP, "test.parquet"), f"{WORK}/pc_lists.json", str(CFG["PC_WORKERS"])],
                            capture_output=True, text=True, check=False, env=_pc_env,
                            timeout=max(600, min(CFG["STAGE_TIMEOUT_S"], left() - 3.5 * 3600)))
        print(rr.stdout[-3000:])
        print(rr.stderr[-3000:])
        _pc = json.loads(Path(WORK, "pc_lists.json").read_text())
        assert all("pc_raw" in p for p in _pc.values()), "the PubChem runner returned no raw f.z lists"
        # the notebook's fields: the list in raw f.z order with its f.z values (the gate reads pc_fz[0])
        PC = {m: {"pc": p.get("pc_raw") or [], "pc_fz": p.get("pc_raw_fz") or [], "pc_keys": p.get("pc_raw_keys") or [],
                  "best_pool_fz": p.get("best_pool_fz"), "target": p.get("target")} for m, p in _pc.items()}
        if PROMOTE:  # the first structure of the popularity-ordered list, with its score S and its popularity
            for m, p in _pc.items():
                if p.get("pc"):
                    PC[m]["promo"] = {"smiles": p["pc"][0], "key": (p.get("pc_keys") or [None])[0], "S": p.get("S"), "pop": p.get("top_pop")}
            _pr = [q["promo"] for q in PC.values() if q.get("promo")]
            _hit = [q for q in _pr if CFG["PC_PROMOTE_S"] is not None and q["S"] is not None and q["S"] > CFG["PC_PROMOTE_S"]
                    and (q["pop"] or 0.0) >= CFG["PC_PROMOTE_POP"]]
            log(f"PubChem promotion: S > {CFG['PC_PROMOTE_S']} and popularity >= {CFG['PC_PROMOTE_POP']} for {len(_hit)} of {len(_pr)} molecules;",
                "median S", round(float(np.median([q["S"] for q in _pr if q["S"] is not None] or [np.nan])), 2),
                "| median popularity", round(float(np.median([q["pop"] or 0.0 for q in _pr] or [np.nan])), 2))
            if not any((q["pop"] or 0.0) > 0 for q in _pr):
                print("PROMOTION UNAVAILABLE (FAILED): the PubChem channel returned no popularity", flush=True)
        for m, p in PC.items():  # the fusion sees the first 25 as before; the join reads the deep list
            if CFG["PC_JOIN_N"] > 0:
                PC_DEEP[m] = {"pc": list(p["pc"]), "pc_fz": list(p["pc_fz"]), "pc_keys": list(p["pc_keys"]), "best_pool_fz": p.get("best_pool_fz")}
            for _k in ("pc", "pc_fz", "pc_keys"):
                p[_k] = p[_k][:25]
    except Exception as e:  # noqa: BLE001
        print("PUBCHEM CHANNEL FAILED -> base lists only:", repr(e), flush=True)
log("pubchem lists", len(PC), "| deep lists for the join", len(PC_DEEP))
AUDIT["pubchem_lists"] = len(PC)

# ---- our own list ----------------------------------------------------------------------------------
OURS, OURS_PICKS = None, {}
OURS_FIRST = CFG["PC_JOIN_OURS"] > 0  # its PubChem picks join the main engine's candidates: it runs before that engine


def run_ours(reserve_h):
    """Our pipeline in its own process -> ({molecule: list}, {molecule: its PubChem-only picks, best first}) or
    (None, {}). reserve_h: the hours the stages after it keep."""
    try:
        import casmi26
        from casmi26.fpmodel import ranker_order
        from casmi26.fuse import main as fuse_main

        budget = min(3.5 * 3600, left() - reserve_h * 3600)
        if budget < 1800:
            raise TimeoutError(f"{left() / 3600:.1f} h left")
        ids = [str(m) for m in pd.read_parquet(os.path.join(COMP, "test.parquet"), columns=["molecule_id"]).molecule_id.unique()]
        coconut = sorted(Path(INPUT).rglob("coconut*.parquet"), key=lambda p: ("/casmi26-" not in str(p), str(p)))
        pubchem = sorted(Path(INPUT).rglob("pubchem_smiles*.parquet"), key=lambda p: ("/casmi26-" not in str(p), str(p)))
        models = ranker_order(Path(INPUT).rglob("fp_model*.npz"))
        ranker = Path(casmi26.__file__).with_name("ranker_c2.json")
        assert coconut and models and pubchem and ranker.exists(), (coconut, models, pubchem, ranker)
        ours_csv, picks, ours_final = f"{WORK}/ours.csv", f"{WORK}/ours_picks.csv", f"{WORK}/ours_final.csv"
        # the first two picks go into our list at 3 and 6, as always; with PC_JOIN_OURS the pipeline also reports
        # the next ones (slots beyond the list: only reported), which the join hands to the main engine
        slots = [3, 6] + [101 + i for i in range(max(0, CFG["PC_JOIN_OURS"] - 2))]
        args = ["--data", COMP, "--out", ours_csv, "--database", str(coconut[0]), "--ranker", str(ranker)]
        args += [x for m in models for x in ("--fp-model", str(m))]
        args += ["--pubchem-gate", str(pubchem[0]), "--picks", picks]
        args += [x for s in ["gate_lib=1.01", "gate_delta=-1.0", "gate_slots=" + ",".join(map(str, slots)), "gate_order=linear"]
                 for x in ("--set", s)]  # fmt: skip
        log("ours:", " ".join(args))
        _t = time.time()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        rr = subprocess.run([sys.executable, "-c", "import sys; from casmi26.library import main; main(sys.argv[1:])", *args],
                            capture_output=True, text=True, timeout=budget, check=False, env=env)
        print(rr.stdout[-2500:])
        print(rr.stderr[-2500:])
        assert rr.returncode == 0 and Path(ours_csv).exists(), f"our pipeline exited with {rr.returncode}"
        fuse_args, picked = ["--sub", f"{ours_csv}=1.0", "--k", "2.0", "--out", ours_final], {}
        if Path(picks).exists():
            if len(slots) > 2 and Path(picks).stat().st_size:
                _pk = pd.read_csv(picks)
                for r in _pk[_pk.source == "pubchem"].itertuples():
                    picked[str(r.molecule_id)] = [x for x in str(r.smiles).split(";") if x]
                _pc2 = _pk.source == "pubchem"  # our own list takes the first two, at 3 and 6
                _pk.loc[_pc2, "smiles"] = [";".join(str(x).split(";")[:2]) for x in _pk.loc[_pc2, "smiles"]]
                _pk.loc[_pc2, "slots"] = "3,6"
                picks = f"{WORK}/ours_picks_3_6.csv"
                _pk.to_csv(picks, index=False)
            fuse_args += ["--insert", picks]
        fuse_main(fuse_args)
        sub_o = pd.read_csv(ours_final)
        _o = {str(m): [x for x in str(s).split(";") if x] for m, s in zip(sub_o.molecule_id, sub_o.smiles)}
        n_ours = sum(len(_o.get(m, [])) > 1 for m in ids)  # a real list, not a one-structure placeholder
        assert n_ours >= 0.9 * len(ids), f"our pipeline ranked only {n_ours} of {len(ids)} molecules"
        log(f"OURS: done, lists for {n_ours} of {len(ids)} molecules, {time.time() - _t:.0f}s")
        if len(slots) > 2:
            log(f"OURS: PubChem picks for the join: {sum(map(len, picked.values()))} for {len(picked)} of {len(ids)} molecules")
            if not picked:
                print("OURS PICKS FAILED: our pipeline reported no PubChem pick", flush=True)
        return _o, picked
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print("OURS FAILED -> the notebook's lists alone:", repr(e), flush=True)
        return None, {}


if OURS_W > 0 and OURS_FIRST:
    OURS, OURS_PICKS = run_ours(4.5)  # the main engine, the forward models and the fusion keep 4.5 h

# ---- main engine --------------------------------------------------------------------------------
sys.path.insert(0, V4CODE)
os.chdir(WORK)  # the engine's cache folder "work" is relative, as in the notebook
os.makedirs("work", exist_ok=True)
for f in ["pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy", "train_structs.parquet", "train_fp_sel.npy"]:
    if not os.path.exists(f"work/{f}"):
        os.symlink(os.path.join(POOL_DIR, f), f"work/{f}")
from casmi.build import build_spec_cache

build_spec_cache(os.path.join(COMP, "train.parquet"), "work")
import casmi

log("casmi from", casmi.__file__)
sys.path.insert(1, os.path.join(V4CODE, "fe_v4"))

import lightgbm as lgb
import v1engine
from casmi import chem, fpnet
from casmi.engine import FEATURES, Engine, EngineCfg
from casmi.library import Library
from casmi.pool import Pool

dev = "cuda" if torch.cuda.is_available() else "cpu"
L = Library("work")
P = Pool("work")
POOL_KEYS = set(P.key) if PROBE else set()
TRAIN_KEYS = {k for k, sid in zip(P.key, P.train_sid) if sid >= 0} if PROBE else set()
tfp = np.load("work/train_fp_sel.npy")
_FULL = glob.glob(f"{INPUT}/**/casmi26-fpnet-full1/**/fpnet_full1.pt", recursive=True)
_A = os.path.join(V4MOD, "fpnet_0.pt")
if CFG["FP_BANK"] == "ens" and _FULL:
    _fp = [_FULL[0], _A]
elif CFG["FP_BANK"] == "full1" and _FULL:
    _fp = [_FULL[0]]
else:
    _fp = [_A]
bank = fpnet.ModelBank(_fp, device=dev)
log("engine FP bank:", _fp)
_GEN_CFG = dict(gen_n_analog=int(CFG["GEN_PARENTS"]), gen_min_sim=float(CFG["GEN_MIN_SIM"]),
                gen_max_per_parent=int(CFG["GEN_PER_PARENT"]), gen_max_total=int(CFG["GEN_TOTAL"]))
E = Engine(L, P, tfp, EngineCfg(generate=True, **_GEN_CFG), bank)
assert all(getattr(E.cfg, k) == v for k, v in _GEN_CFG.items()), "the engine does not hold the generator settings"
log("generator settings: parents {gen_n_analog}, similarity {gen_min_sim}, per parent {gen_max_per_parent}, total {gen_max_total}".format(**_GEN_CFG))
V = v1engine.V1FE(E, [os.path.join(V4MOD, m["file"]) for m in MAN["fe_models"]], MAN["families"], device=dev)
if "derivation" in MAN["families"]:
    n_bad = V.mods["derivation"].self_test()
    log("derivation prior self-test mismatches:", n_bad)
    assert n_bad == 0, "RDKit build differs from the one the derivation priors were built with"
RK = pickle.loads(Path(V4MOD, MAN["ranker"]["file"]).read_bytes())
RK_FEATS = list(RK["features"])
RK_B = [lgb.Booster(model_str=s) for s in RK["boosters"]]


def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f"ranker features not produced (would be zero-filled): {miss}"
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)


_KEYS = {}


def score_key(s):
    if s not in _KEYS:
        try:
            _KEYS[s] = chem.score_key(s)
        except Exception:  # noqa: BLE001
            _KEYS[s] = None
    return _KEYS[s]


# ---- the PubChem join (the 0.420 notebook): PubChem-only structures as candidates of the main engine
JOIN = {"injected": 0, "molecules": 0, "top25": 0, "first": 0, "ours": 0, "ours_top25": 0, "failures": 0, "gate_mismatch": 0}
JOIN_X = {"injected": 0, "molecules": 0, "top25": 0, "first": 0, "ours": 0, "ours_top25": 0}  # forced on every visible molecule
if CFG["PC_JOIN_N"] > 0:
    from casmi import frag as fragmod

    from casmi26.v29 import pc_join

    pc_join.install(E, V, CFG["PC_JOIN_ORDER"])
    log("PubChem join: N", CFG["PC_JOIN_N"], "order", CFG["PC_JOIN_ORDER"], "max lib", CFG["PC_JOIN_MAX_LIB"])
    for _p in PC_DEEP.values():  # the join's proposals: the PubChem channel's best N ...
        for _k in ("pc", "pc_fz", "pc_keys"):
            _p[_k] = _p[_k][: CFG["PC_JOIN_N"]]
    if CFG["PC_JOIN_OURS"] > 0:  # ... and our pipeline's picks that are not among them (no f.z: nan marks them)
        _new = _mols = 0
        for _m, _smis in OURS_PICKS.items():
            _p = PC_DEEP.setdefault(_m, {"pc": [], "pc_fz": [], "pc_keys": [], "best_pool_fz": None})
            _have, _n0 = set(_p["pc_keys"]), len(_p["pc"])
            for _s in _smis[: CFG["PC_JOIN_OURS"]]:
                _k = score_key(_s)
                if _k and _k not in _have:
                    _have.add(_k)
                    _p["pc"].append(_s); _p["pc_fz"].append(float("nan")); _p["pc_keys"].append(_k)
            _new += len(_p["pc"]) - _n0
            _mols += len(_p["pc"]) > _n0
        log(f"join proposals: + our pipeline's picks: {_new} structures the PubChem channel's best {CFG['PC_JOIN_N']} do not hold,",
            f"for {_mols} of {len(OURS_PICKS)} molecules with picks")
        AUDIT["join_ours"] = {"new": _new, "molecules": _mols, "with_picks": len(OURS_PICKS)}


def engine_pass(mid, spectra, target, gate, stats, count=True):
    """One pass of the main engine for one molecule -> [smiles, keys, lib_max, ranker scores, formulas, pool ids],
    the best TOPN by the ranker. With PC_JOIN_N the PubChem channel's best structures join the candidates
    first, unless the library answers (the engine's library similarity >= gate; None = no gate). On the hidden
    run a fault in the join costs that molecule its joined candidates and nothing else; on the save-version
    run it is raised."""
    recs, lib0 = [], None
    if CFG["PC_JOIN_N"] > 0:
        try:
            _p = PC_DEEP.get(mid) or PC_DEEP.get(str(mid))
            has_deep = bool(_p and _p.get("pc"))
            if has_deep and gate is not None:  # the engine's library similarity, before its one pass
                lib0 = pc_join.library_max(E, spectra, target)
            if has_deep and (gate is None or lib0 < gate):
                _ix = pc_join.select_injection(_p, len(_p["pc"]), min_rel=CFG["PC_JOIN_MIN_REL"])
                recs = pc_join.build_records([_p["pc"][i] for i in _ix], [_p["pc_keys"][i] for i in _ix], chem, fragmod,
                                             P.bits, fz=[_p["pc_fz"][i] for i in _ix])
                recs = [r for r in recs if abs(r["mass"] - target) <= target * 30e-6]  # never the 'CCO' fallback
        except Exception as e:
            if not IS_RERUN:
                raise
            print("PC JOIN FAILED -> no injection", mid, repr(e), flush=True)
            recs = []
            stats["failures"] = stats.get("failures", 0) + 1

    def attempt(recs):
        smis, keys, scs, forms, pids, inj, out, mine = [], [], [], [], [], None, {}, set()
        new = {"injected": 0, "molecules": 0, "top25": 0, "first": 0, "ours": 0, "ours_top25": 0}
        gen = {"top25": 0, "top60": 0, "molecules": 0, "left_out": 0}
        if CFG["PC_JOIN_N"] > 0:
            pc_join.set_injection(E, recs)
        try:
            C, X, F, names, info = V.run(spectra, target)
            if CFG["PC_JOIN_N"] > 0:
                inj = pc_join.injected_mask(E, C)
                _ji = pc_join.injected_info(E)
                out = {len(C.pid) - len(_ji) + t: d["pc_smiles"] for t, d in enumerate(_ji)}  # the PubChem spelling: one forward-model job per structure
                new["injected"], new["molecules"] = len(_ji), int(len(_ji) > 0)
                mine = {len(C.pid) - len(_ji) + t for t, d in enumerate(_ji) if d["pc_fz"] != d["pc_fz"]}  # our picks
                new["ours"] = len(mine)
        finally:
            if CFG["PC_JOIN_N"] > 0:
                pc_join.set_injection(E, [])
        lib_max = float(info.get("lib_max", 0.0))
        if len(C.pid):
            score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
            order = np.argsort(-score, kind="stable")
            seen = set()
            for i in order:
                k = C.key[i]
                if k in seen:
                    continue
                joined = inj is not None and bool(inj[i])
                if C.pid[i] < 0 and not joined:  # a generated structure
                    gen["molecules"] = 1
                    gen["top25"] += len(smis) < 25
                    gen["top60"] += 1
                    if NO_GEN:
                        gen["left_out"] += 1
                        continue
                if joined:
                    new["top25"] += len(smis) < 25
                    new["first"] += len(smis) == 0
                    new["ours_top25"] += len(smis) < 25 and int(i) in mine
                seen.add(k)
                smis.append(out.get(int(i), C.smiles[i])); keys.append(k); scs.append(float(score[i])); forms.append(C.formula[i]); pids.append(int(C.pid[i]))
                if len(smis) >= CFG["TOPN"]:
                    break
        return [smis, keys, lib_max, scs, forms, pids], new, gen

    try:
        row, new, gen = attempt(recs)
    except Exception as e:
        if not recs or not IS_RERUN:
            raise
        print("JOINED RUN FAILED -> run without injection", mid, repr(e), flush=True)
        stats["failures"] = stats.get("failures", 0) + 1
        recs = []
        row, new, gen = attempt(recs)
    for k, v in new.items():
        stats[k] += v
    if count:
        for k, v in gen.items():
            GEN[k] += v
    if lib0 is not None and "gate_mismatch" in stats:
        stats["gate_mismatch"] += (lib0 < gate) != (row[2] < gate)
    return row


# ---- base lists: BASE[mid] = [smiles, keys, lib_max, ranker scores, formulas, pool ids] ---------
te = pd.read_parquet(os.path.join(COMP, "test.parquet"))
te["nm"] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby("molecule_id", sort=False))
BASE, BASE_X, n_err = {}, {}, 0
N_RECON = 0  # molecules whose target the adduct reconciliation moved (ADDUCT_RECON)
GEN = {"top25": 0, "top60": 0, "molecules": 0, "left_out": 0}  # generated candidates met in the main lists
for gi, (mid, sub) in enumerate(mols):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    row = [[], [], 0.0, [], [], []]
    if len(nms):
        target = float(np.median(nms))
        if CFG["ADDUCT_RECON"]:  # Titan: spectra whose adduct disagrees with the others get the closest one
            _rt = adducts.reconcile_targets(sub.precursor_mz.values, sub.adduct.values, sub.nm.values)
            if _rt and abs(_rt[0] - target) > 1e-4:
                target = _rt[0]
                N_RECON += 1
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),  # noqa: C408 - verbatim
                                mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=len(ce_arr) if len(ce_arr) else 1))
        try:
            row = engine_pass(mid, spectra, target, CFG["PC_JOIN_MAX_LIB"], JOIN)
            if CFG["PC_JOIN_N"] > 0 and not IS_RERUN:  # the exercise: the join without its library gate
                BASE_X[mid] = engine_pass(mid, spectra, target, None, JOIN_X, count=False)
        except Exception as e:  # noqa: BLE001
            print("ERROR", mid, repr(e))
            n_err += 1
    BASE[mid] = row
    if CFG["PC_JOIN_N"] > 0 and (gi + 1) % 50 == 0:  # per-SMILES caches of the rows without a pool id (33 MB per molecule at N 50)
        for _fm, _c in (("fragnet", "_GEN"), ("frag2", "_GF"), ("frag2", "_GC")):
            if _fm in V.mods and hasattr(V.mods[_fm], _c):
                getattr(V.mods[_fm], _c).clear()
    if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
        log(f"  {gi + 1}/{len(mols)} molecules")
log(f"base lists done, errors {n_err}" + (f"; adduct reconciliation moved the target of {N_RECON} molecules" if CFG["ADDUCT_RECON"] else ""))
AUDIT["main_errors"] = n_err
AUDIT["generated"] = GEN
AUDIT["lib_max"] = {str(m): round(float(v[2]), 4) for m, v in BASE.items()}
if CFG["PC_JOIN_N"] > 0:
    AUDIT["pc_join"] = JOIN
    log(f"PC join: N {CFG['PC_JOIN_N']}, library gate {CFG['PC_JOIN_MAX_LIB']}: {JOIN['injected']} structures joined in {JOIN['molecules']} of {len(mols)} molecules;",
        f"{JOIN['top25']} of them among the best 25, first in {JOIN['first']} lists; from our picks {JOIN['ours']} ({JOIN['ours_top25']} among the best 25);",
        f"failures {JOIN['failures']};",
        f"gate and engine disagree on the library match for {JOIN['gate_mismatch']} molecules")
    if not IS_RERUN:
        AUDIT["pc_join_exercise"] = JOIN_X
        log(f"PC join exercise (no library gate): {JOIN_X['injected']} structures joined in {JOIN_X['molecules']} of {len(mols)} molecules;",
            f"{JOIN_X['top25']} of them among the best 25, first in {JOIN_X['first']} lists; from our picks {JOIN_X['ours']}",
            f"({JOIN_X['ours_top25']} among the best 25) (the visible molecules are library hits)")
        if JOIN_X["injected"] == 0:
            print("PC JOIN EXERCISE FAILED: no structure was joined", flush=True)
log(f"generated candidates: {GEN['top60']} among the best 60 ({GEN['top25']} among the best 25) of {GEN['molecules']} molecules"
    + (f"; left out: {GEN['left_out']}" if NO_GEN else ""))
MOL_ORDER = list(te.molecule_id.unique())
# every (precursor m/z, adduct) a molecule was measured with: the ExtLib stage looks these up
MOL_INFO = {str(m): sorted({(float(p), str(a)) for p, a in zip(g.precursor_mz, g.adduct) if np.isfinite(p)})
            for m, g in te.groupby("molecule_id", sort=False)}  # fmt: skip
samp = pd.read_csv(os.path.join(COMP, "sample_submission.csv"))
V = E = bank = None  # (not del: engine_pass names them)
L = P = tfp = mols = C = X = F = None  # nothing large stays while our pipeline and the forward models run
gc.collect()
torch.cuda.empty_cache()

# ---- our own list, before the forward models (they score its candidates in "engine" mode) -------
if OURS_W > 0 and not OURS_FIRST:
    OURS, OURS_PICKS = run_ours(3.0)  # the forward models and the fusion keep 3 h
AUDIT["ours"] = (OURS is not None) if OURS_W > 0 else "off"
ENG_F = ENG  # the second-engine lists the forward models and the fusion see
if OURS and OURS_MODE == "engine":
    try:
        ENG_F = AS.merge_engines(ENG, OURS, OURS_W, score_key, krr=CFG["FUSE_KRR"], n=CFG["FUSE_ENG_K"])
        n_new = sum(len(set(ENG_F[m]["keys"]) - set((ENG.get(m) or {}).get("keys", []))) for m in ENG_F)
        log(f"our list folded into the second engine's: {n_new} new candidates in {len(ENG_F)} lists")
        AUDIT["ours_new_candidates"] = n_new
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        ENG_F = ENG
        AUDIT["ours"] = False
        print("OURS ENGINE MERGE FAILED -> the second engine alone:", repr(e), flush=True)

# ---- forward-model scores (ICEBERG, GLACIER) and the fragment score -----------------------------
from rdkit import Chem as _Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF


def formula_of(s):
    try:
        return _CMF(_Chem.MolFromSmiles(s))
    except Exception:  # noqa: BLE001
        return s


_PLAIN = {}


def plain_key(s):
    """The standard InChIKey14 of a structure (the ExtLib stage compares it with the library's)."""
    if s not in _PLAIN:
        try:
            _PLAIN[s] = _Chem.MolToInchiKey(_Chem.MolFromSmiles(s))[:14] or None
        except Exception:  # noqa: BLE001
            _PLAIN[s] = None
    return _PLAIN[s]


ICE_SCORES, GL_SCORES, items, items_native, ice_fuse, gl_fuse = {}, {}, None, None, None, None
FIORA_SCORES, cands = {}, {}
TOPN, LIB_TAU = CFG["TOPN"], CFG["LIB_TAU"]
if CFG["USE_ICE"]:
    try:
        ICE_PKG = os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
        sys.path.append(ICE_PKG)
        import fuse as ice_fuse

        mids = sorted(BASE, key=lambda m: BASE[m][2])  # molecules without a library match first
        cands = {m: ice_fuse.ice_candidates(BASE[m][0], BASE[m][4], TOPN) for m in mids}
        if ENG_F and CFG["ICE_UNION"]:
            K, n_add = CFG["ICE_UNION_K"], 0
            for m in mids:
                e = ENG_F.get(str(m))
                if not e or not e.get("smiles"):
                    continue
                bs, bk, bf = list(BASE[m][0][:TOPN]), set(BASE[m][1][:TOPN]), list(BASE[m][4][:TOPN])
                es = [s for s, k in zip(e["smiles"][:K], e["keys"][:K]) if k not in bk]
                extra = ice_fuse.ice_candidates(bs + es, bf + [formula_of(s) for s in es], len(bs) + len(es))
                before = len(cands.get(m, []))
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + list(extra)))
                n_add += len(cands[m]) - before
            log("ICE_UNION: engine-2 candidates added:", n_add)
        if CFG["ICE_PC"]:
            for m in mids:
                p = PC.get(m) if isinstance(PC, dict) else None
                if p and p.get("pc") and BASE[m][2] < LIB_TAU:
                    p["pc_form"] = [formula_of(x) for x in p["pc"]]
                    extra = ice_fuse.ice_candidates(p["pc"], p["pc_form"], 25)
                    cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + list(extra)))
        for m in mids:  # the promotion candidate (V18) and, on the save-version run, the lists of the join exercise
            _more = []
            if BASE_X.get(m):
                _more += list(ice_fuse.ice_candidates(BASE_X[m][0], BASE_X[m][4], TOPN))
            _q = (PC.get(m) or {}).get("promo") if isinstance(PC, dict) else None
            if _q and BASE[m][2] < LIB_TAU:
                _more.append(_q["smiles"])
            if _more:
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + _more))
        cands = {m: c for m, c in cands.items() if c}
        items = items_native = ice_fuse.build_ice_input(te, cands)
        if CFG["ICE_SURROGATE"]:  # [M+NH4]+ / water-loss spectra scored against the [M+H]+ prediction
            from casmi26.v29 import surrogate

            _native = sum(bool(it["spectra"]) for it in items_native)
            items, _n = surrogate.extend_items(items_native, ice_fuse.build_ice_input(surrogate.rewrite(te), cands),
                                               CFG["ICE_SURROGATE"])  # fmt: skip
            log(f"ICE_SURROGATE {CFG['ICE_SURROGATE']}: {_n} molecules get surrogate spectra;",
                f"molecules ICEBERG can score: {_native} -> {sum(bool(it['spectra']) for it in items)} of {len(items)}")
            AUDIT["ice_surrogate"] = _n
        log("ICE input molecules", len(items), "candidates", sum(len(it["cands"]) for it in items))
        ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir=f"{WORK}/ice_work", device="cuda",
                                      budget_s=min(ICE_BUDGET, max(300, left() - 1.6 * 3600)), site=f"{WORK}/ice_site")
        meta_f = f"{WORK}/ice_work/ice_out.json.meta.json"
        if os.path.exists(meta_f):
            print("ICE meta", Path(meta_f).read_text()[:1500], flush=True)
    except Exception as e:  # noqa: BLE001
        ICE_SCORES = {}
        print("ICE FAILED -> ranker order kept:", repr(e), flush=True)
if CFG["USE_GL"] and items:
    try:
        GL_PKG = os.path.dirname(find("casmi26-glacier/**/gl_runner.py"))
        sys.path.append(GL_PKG)
        import gl_fuse

        gc.collect()
        torch.cuda.empty_cache()
        gl_items = items if CFG["GL_SURROGATE"] else items_native  # surrogate spectra are untested with GLACIER
        if GL_MH:  # the v29 notebook: GLACIER on [M+H]+ spectra only
            gl_items = [it for it in (dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in gl_items) if it["spectra"]]
            log("GLACIER [M+H]+ only: molecules", len(gl_items), "of", len(items))
        GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir=f"{WORK}/gl_work", device="cuda",
                                   budget_s=min(CFG["GL_BUDGET"], max(300, left() - 0.5 * 3600)), site=f"{WORK}/ice_site",
                                   wheels=os.path.join(ICE_PKG, "wheels")) if gl_items else {}
        meta_f = f"{WORK}/gl_work/gl_out.json.meta.json"
        print("GL meta", Path(meta_f).read_text()[:1500] if os.path.exists(meta_f) else "missing", flush=True)
    except Exception as e:  # noqa: BLE001
        GL_SCORES = {}
        print("GL FAILED -> ICE only:", repr(e), flush=True)
if CFG["USE_FIORA"] and cands:  # Forensics Lab V10: a third forward model, on the candidates ICEBERG was given
    try:
        from casmi26.v29 import fiora_fuse

        FIORA_PKG = os.path.dirname(find("casmi26-fiora-os-v1/**/fiora_runner.py"))
        if left() < 2400:
            raise TimeoutError(f"{left() / 60:.0f} min left")
        gc.collect()
        torch.cuda.empty_cache()
        _fb = CFG["FIORA_BUDGET"] if IS_RERUN else CFG["SMOKE_FIORA_BUDGET"]
        _fb = float(min(_fb, left() - 1500))  # its 180 s of grace, the fragment score and the fusion come after
        te.to_parquet(f"{WORK}/fiora_query.parquet")
        log("FIORA: molecules", len(cands), "candidates", sum(len(c) for c in cands.values()), f"budget {_fb:.0f}s")
        _t0 = time.time()
        FIORA_SCORES = fiora_fuse.run_fiora(FIORA_PKG, f"{WORK}/fiora_query.parquet", {str(m): list(c) for m, c in cands.items()},
                                            workdir=f"{WORK}/fiora_work", budget_s=_fb)
        FIORA_SCORES = {str(m): d for m, d in (FIORA_SCORES or {}).items()
                        if isinstance(d, dict) and any(v is not None for v in d.values())}
        _nf = sum(v is not None for d in FIORA_SCORES.values() for v in d.values())
        log(f"FIORA: scored {len(FIORA_SCORES)} molecules, {_nf} candidates, {time.time() - _t0:.0f}s")
        _neg = set(te[te.ionization_mode != "positive"].molecule_id.astype(str)) - set(te[te.ionization_mode == "positive"].molecule_id.astype(str))
        log("FIORA: negative-mode-only molecules scored:", len(_neg & set(FIORA_SCORES)), "of", len(_neg),
            "| molecules ICEBERG did not score:", len(set(FIORA_SCORES) - {str(m) for m, d in ICE_SCORES.items() if d and any(v is not None for v in d.values())}))
        if not FIORA_SCORES:
            print("FIORA FAILED -> ICEBERG and GLACIER only: no molecule scored", flush=True)
    except Exception as e:  # noqa: BLE001
        FIORA_SCORES = {}
        print("FIORA FAILED -> ICEBERG and GLACIER only:", repr(e), flush=True)
FRAG = {}  # MetFrag-style score (frag_rescore.py), CPU, ~1 ms per candidate
if CFG["FRAG_LAM"] > 0:
    try:
        from casmi26.v29 import frag_rescore

        _t0 = time.time()
        for mid, _sub in te.groupby("molecule_id", sort=False):
            if mid not in BASE:
                continue
            _spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),  # noqa: C408 - verbatim
                          adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == "positive" else -1)
                     for r in _sub.itertuples()][:16]
            _c = list(dict.fromkeys(list(BASE[mid][0]) + list((ENG_F.get(str(mid)) or {}).get("smiles", [])) +
                                    list((PC.get(mid) or {}).get("pc", [])) + list((BASE_X.get(mid) or [[]])[0]) +
                                    [q["smiles"] for q in [(PC.get(mid) or {}).get("promo")] if q]))
            FRAG[mid] = dict(zip(_c, frag_rescore.score_molecule(_spec, _c)))
        log("frag scores", len(FRAG), "molecules", f"{time.time() - _t0:.0f}s")
    except Exception as e:  # noqa: BLE001
        FRAG = {}
        print("FRAG FAILED -> off:", repr(e), flush=True)
log("ICE molecules", len(ICE_SCORES), "| GL molecules", len(GL_SCORES), "| FRAG molecules", len(FRAG),
    "| FIORA molecules", len(FIORA_SCORES) if CFG["USE_FIORA"] else "off")
AUDIT.update(iceberg=len(ICE_SCORES), glacier=len(GL_SCORES), frag=len(FRAG),
             fiora=len(FIORA_SCORES) if CFG["USE_FIORA"] else "off")

# ---- fusion_core: popularity + ICE/GL re-rank -> gated PubChem merge -> engine fusion -----------
POOL_POP = None
if CFG["POP_MU"] > 0:
    try:
        _pp = os.path.dirname(find("casmi26-pubchem-popularity-prior/**/pool_lsid.npy"))
        POOL_POP = np.load(os.path.join(_pp, "pool_lsid.npy")).astype(np.float64) + \
            np.load(os.path.join(_pp, "pool_lpmid.npy")).astype(np.float64)
        log("popularity prior loaded", _pp, POOL_POP.shape)
    except Exception as e:  # noqa: BLE001
        print("POPULARITY PRIOR UNAVAILABLE (FAILED) -> off:", repr(e), flush=True)


EXT_LIB = None  # V30: experimental reference spectra of an external library, by adduct and precursor m/z
if CFG["USE_EXTLIB"]:
    try:
        _ext = find("ext_meta.parquet")
        import pyarrow.parquet as _pq

        _files = [f for f in sorted(Path(_ext).parent.rglob("*")) if f.is_file()]
        log("ExtLib dataset:", {f.name: f.stat().st_size for f in _files[:30]}, f"({len(_files)} files)",
            "| columns", _pq.ParquetFile(_ext).schema_arrow.names)
        EXT_LIB, _n = fusion_core.load_extlib(_ext)
        _hit = {m: fusion_core.ext_window(EXT_LIB, MOL_INFO.get(str(m)), CFG["EXT_PPM"])[1] for m in MOL_ORDER}
        _adducts = {a for v in MOL_INFO.values() for _, a in v}
        log(f"ExtLib loaded: {_n:,} reference spectra, {len(EXT_LIB)} adducts ({len(_adducts & set(EXT_LIB))} of the test set's {len(_adducts)});",
            f"{sum(bool(v) for v in _hit.values())} of {len(MOL_ORDER)} molecules have a reference structure at their precursor,",
            f"median {int(np.median([len(v) for v in _hit.values()]))}")
        assert _n > 0 and _adducts & set(EXT_LIB), "no reference spectrum with an adduct of the test set"
    except Exception as e:  # noqa: BLE001
        EXT_LIB = None
        print("EXTLIB FAILED -> no provenance bonus:", repr(e), flush=True)
AUDIT["extlib"] = (EXT_LIB is not None) if CFG["USE_EXTLIB"] else "off"

SOFT = []  # fusion_core reports a molecule whose re-rank raised and keeps its previous order


def soft_log(*a):
    print(*a, flush=True)
    if "failed" in " ".join(map(str, a)):
        SOFT.append(a)


def build(cfg, base=None):
    return fusion_core.build_submission(
        base or BASE, PC, ENG_F, ICE_SCORES, GL_SCORES, cfg, MOL_ORDER, list(samp.molecule_id),
        ice_fuse=ice_fuse, gl_fuse=gl_fuse, score_key=score_key, formula=formula_of, log=soft_log,
        pool_pop=POOL_POP, frag_scores=FRAG, mol_info=MOL_INFO, ext_lib=EXT_LIB, fiora_scores=FIORA_SCORES,
        plain_key=plain_key)  # fmt: skip


def with_ours(d):
    """The notebook's list rank-fused with ours (OURS_MODE "consensus"), else the list itself."""
    if OURS and OURS_MODE == "consensus":
        return AS.consensus({"D": d, "ours": OURS}, {"D": 1.0, "ours": OURS_W}, list(samp.molecule_id), score_key)
    return d


final, how = None, ""
try:
    sub, FSTATS = build(CFG)
    fusion_core.validate(sub, list(samp.molecule_id))
    log("fusion stats", FSTATS)
    AUDIT["fusion"] = FSTATS
    D = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    final, how = D, "the notebook's list" + (" with our list as an engine" if ENG_F is not ENG else "")
except Exception:  # noqa: BLE001
    traceback.print_exc()
    print("FUSION FAILED", flush=True)
if final is not None and OURS and OURS_MODE == "consensus":
    try:
        D = final
        final = with_ours(D)
        how = f"consensus D 1 ours {OURS_W:g}"
        log("final vs the notebook's list:", AS.agreement(D, final, score_key))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        final, how = D, "the notebook's list (consensus FALLBACK)"
        print("CONSENSUS FAILED", flush=True)
if SOFT:
    print(f"FUSION: {len(SOFT)} per-molecule re-rank steps FAILED (previous order kept)", flush=True)
AUDIT["soft_failures"] = len(SOFT)
if final is None:
    final = {m: list(BASE.get(m, [[]])[0][:25]) or ["CCO"] for m in samp.molecule_id}
    how = "main list without fusion (FALLBACK)"
if not IS_RERUN and SET and "FALLBACK" not in how:  # what SET does to the visible library hits (they are the truth)
    try:
        _s, _ = build(CFG0)
        _ref = with_ours({m: [x for x in s.split(";") if x] for m, s in zip(_s.molecule_id, _s.smiles)})
        _lib = [m for m in MOL_ORDER if BASE[m][2] >= CFG["LIB_TAU"] and _ref.get(m)]
        _moved = [m for m in _lib if score_key(_ref[m][0]) != score_key((final.get(m) or [""])[0])]
        AUDIT["library_hits"] = {"molecules": len(_lib), "first_moved": len(_moved)}
        log(f"LIBRARY HITS: {len(_lib) - len(_moved)} of {len(_lib)} keep the first candidate they have without SET")
        if _moved:
            print("LIBRARY HITS: first candidate MOVED for", _moved[:20], flush=True)
        log("final vs the list without SET:", AS.agreement(_ref, final, score_key))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print("LIBRARY HIT CHECK FAILED:", repr(e), flush=True)
if not IS_RERUN:  # the visible molecules all match the library: force the gate and fusion branches
    try:
        _s, _st = build(dict(CFG, LIB_TAU=1.01), BASE_X or None)  # with the join: the lists of its exercise
        fusion_core.validate(_s, list(samp.molecule_id))
        AUDIT["exercise"] = "ok"
        log("exercise: gate and fusion forced on every molecule:", _st["merge"], _st["fuse"])
        if PROMOTE:
            log("exercise: PubChem promotion:", _st["merge"].get("promoted", 0), "promoted,",
                _st["merge"].get("promoted_already_first", 0), "already first")
        if CFG["USE_EXTLIB"] or CFG["USE_FIORA"]:
            AUDIT["exercise_stages"] = {k: _st.get(k) for k in ("ext", "fiora", "fill")}
            log("exercise: ExtLib", _st.get("ext"), "| FIORA", _st.get("fiora"), "| fill", _st.get("fill"))
            assert not CFG["USE_FIORA"] or _st["fiora"]["molecules"] > 0, "FIORA re-ranked no list"
            assert EXT_LIB is None or _st.get("ext") is not None, "the ExtLib stage did not run"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        AUDIT["exercise"] = "failed"
        print("EXERCISE FAILED:", repr(e), flush=True)

if CFG["SAFE_TAIL"] and "FALLBACK" not in how:  # V1.1: the metric's identity, freed slots filled (never a rank lost)
    try:
        _tails = {}
        for m in samp.molecule_id:
            _b = BASE.get(m) or [[]]
            _tails[m] = (list(_b[0]) + list((ENG.get(str(m)) or {}).get("smiles", [])) +
                         list((PC.get(m) or PC.get(str(m)) or {}).get("pc", [])))
        _tg = te.groupby("molecule_id").nm.median().to_dict()
        _tg.update({str(k): v for k, v in list(_tg.items())})
        _dm = sorted(glob.glob(f"{INPUT}/**/dreams_np_mass.npy", recursive=True))
        _mass = _msmi = None
        if _dm:
            _mass = np.load(_dm[0]).astype(np.float64)
            _msmi = np.load(os.path.join(os.path.dirname(_dm[0]), "dreams_np_smiles.npy"), allow_pickle=True)
            assert len(_mass) == len(_msmi)
        final, _tst = safe_tail.apply(final, _tails, _tg, _mass, _msmi)
        AUDIT["safe_tail"] = dict(_tst, mass_list=len(_mass) if _mass is not None else 0)
        log("SAFE TAIL:", ", ".join(f"{k} {v}" for k, v in AUDIT["safe_tail"].items()))
        how += "; safe tail"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print("SAFE TAIL FAILED (lists kept):", repr(e), flush=True)

if PROBE:  # the structures of one provenance class at their ranks, placeholders that cannot be an answer elsewhere
    FILLERS = ["C", "CC", "CCC", "CCCC", "CO", "CN", "CS", "CCS", "C=C", "C#C", "CC=C", "CC#C", "C=O", "CC=O", "OC=O", "CC(C)C",
               "CCl", "CBr", "CF", "C#N", "CC#N", "NC=O", "C1CC1", "CC(=O)O", "CC(C)=O"]  # small molecules: valid, never an answer
    _pck = {k for p in list(PC.values()) + list(PC_DEEP.values()) for k in p.get("pc_keys", []) if k}
    _pck |= {q["key"] for q in (p.get("promo") for p in PC.values()) if q and q.get("key")}
    _pck |= {score_key(x) for v in OURS_PICKS.values() for x in v} - {None}
    _genk = {k for v in BASE.values() for k, pid in zip(v[1], v[5]) if pid < 0} - _pck

    def provenance(x):
        k = score_key(x)
        if k in TRAIN_KEYS:
            return "train"
        if k in POOL_KEYS:
            return "pool"
        return "pubchem" if k in _pck else ("generated" if k in _genk else "other")

    _cnt, _first, _probe = {}, {}, {}
    for m in samp.molecule_id:
        lst = [x for x in (final.get(m) or [])[:25] if x != "CCO"]
        cls = [provenance(x) for x in lst]
        for c in cls:
            _cnt[c] = _cnt.get(c, 0) + 1
        if cls:
            _first[cls[0]] = _first.get(cls[0], 0) + 1
        _probe[m] = [x if c == PROBE else FILLERS[i] for i, (x, c) in enumerate(zip(lst, cls))] or ["CCO"]
    log(f"PROBE {PROBE}: structures by provenance among the best 25: {dict(sorted(_cnt.items()))}; first places: {dict(sorted(_first.items()))}")
    AUDIT["probe_counts"] = {"listed": _cnt, "first": _first}
    if not IS_RERUN:  # the classes are read off the pool: a visible library hit must come out as a training structure
        _lib = [m for m in MOL_ORDER if BASE[m][2] >= CFG["LIB_TAU"] and final.get(m)]
        _ok = sum(provenance(final[m][0]) == "train" for m in _lib)
        log(f"PROBE check: {_ok} of {len(_lib)} visible library hits have a training structure first")
        AUDIT["probe_check"] = [_ok, len(_lib)]
    final, how = _probe, how + f"; PROBE {PROBE}"
rows = [(m, ";".join((final.get(m) or ["CCO"])[:25])) for m in samp.molecule_id]
out = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
fusion_core.validate(out, list(samp.molecule_id))
out.to_csv(f"{WORK}/submission.csv", index=False)
print(f"SUBMISSION: v4b {VARIANT}: {how}; {len(out)} rows, {time.time() - KERNEL_START:.0f}s", flush=True)

# ---- audit: the log says whether every stage delivered ------------------------------------------
try:
    with_mass = int(te.groupby("molecule_id").nm.apply(lambda v: np.isfinite(v).any()).sum())
    complete = (AUDIT["engine_lists"] == with_mass and AUDIT["pubchem_lists"] == with_mass and n_err == 0
                and AUDIT["iceberg"] > 0 and AUDIT["glacier"] > 0 and (CFG["FRAG_LAM"] <= 0 or AUDIT["frag"] > 0)
                and (CFG["POP_MU"] <= 0 or POOL_POP is not None) and AUDIT["ours"] in ("off", True)
                and AUDIT.get("exercise", "ok") == "ok" and AUDIT["soft_failures"] == 0 and "FALLBACK" not in how
                and AUDIT["extlib"] in ("off", True) and (AUDIT["fiora"] == "off" or AUDIT["fiora"] > 0)
                and JOIN["failures"] == 0 and (IS_RERUN or CFG["PC_JOIN_N"] <= 0 or JOIN_X["injected"] > 0))
    AUDIT.update(molecules=len(MOL_ORDER), with_mass=with_mass, how=how, seconds=round(time.time() - KERNEL_START),
                 status="complete" if complete else "degraded")
    Path(WORK, "v4b_audit.json").write_text(json.dumps(AUDIT, indent=1, default=str))
    print(json.dumps(AUDIT, default=str), flush=True)
    print("AUDIT:", AUDIT["status"], flush=True)
except Exception:  # noqa: BLE001 - the submission is written: never fail the run after it
    traceback.print_exc()
    print("AUDIT: degraded (the audit itself FAILED)", flush=True)
for _f in ("fiora_query.parquet",):
    Path(WORK, _f).unlink(missing_ok=True)
for _d in ("work", "ice_site", "ice_work", "gl_work", "smoke_comp", "numba_cache", "eng", "fiora_work", "fiora_site"):
    shutil.rmtree(Path(WORK, _d), ignore_errors=True)  # keep the notebook output small
