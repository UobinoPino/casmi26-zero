"""Variant v29-abc-epop: A, B, C with the popularity prior on the second engine's lists. Written by scripts/make_kernels.py from kaggle/v29.

The three public notebooks above 0.40, run once and combined (casmi26.v29; GPU, internet off).

  A  "CASMI26 multi-engine fusion + spectral re-ranking" (wangpenghua's v29, adapted): main engine
     with FPNet full1, popularity in the PubChem channel, ICEBERG + GLACIER ([M+H]+) at weight 1,
     fusion with the second engine for every molecule.
  B  "enveda-casmi-2026": A with the PubChem list ordered by raw f.z (no popularity prior).
  C  "CASMI 26: From Spectra to Structures" (v21): main engine with FPNet A, ICEBERG + GLACIER (every
     adduct) at 0.5, fusion only without a strong library match, one SMILES per scorer key.

The expensive parts run once: the PubChem channel, the second engine, the main engine (twice: one
pass per FPNet bank), ICEBERG on the union of every list's candidates, GLACIER twice ([M+H]+ only,
and every adduct). Then the three final lists are built as each notebook builds its own, and the
submission is FINAL: "A" (the v29 notebook as it is), or "consensus" = weighted reciprocal-rank
fusion of the lists in WEIGHTS ("ours" = this repository's own class-2 list, run last if its
weight is > 0). ENGINE_POP_MU > 0 re-orders the second engine's lists with the popularity prior
before they are fused (the notebooks apply it to the main list only).

The save-version run (visible test) ranks 12 molecules, as the v29 notebook does, and also runs
the gated merge and the fusion with every molecule forced through them (the visible molecules all
have strong library matches, which would leave those branches untested). The log ends with
"SUBMISSION: v29 ..." and "AUDIT: complete" when every stage produced its lists. Variants are
written by scripts/make_kernels.py from this file (edit here, then run it).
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

VARIANT = "abc-epop"
FINAL = "consensus"  # "A": the v29 notebook's own list
WEIGHTS = {'A': 1.0, 'B': 0.5, 'C': 1.0, 'ours': 0.0}
ENGINE_POP_MU = 0.15
KERNEL_START = time.time()
INPUT = os.environ.get("CASMI_KAGGLE_INPUT", "/kaggle/input")  # overridden only by tests/test_v29.py
WORK = os.environ.get("CASMI_KAGGLE_WORKING", "/kaggle/working")
DEADLINE = KERNEL_START + 8.75 * 3600  # Kaggle stops a notebook at 9 h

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

assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion  # the derivation priors need it

# ---- inputs (v29 cell 1) -----------------------------------------------------------------------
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
    "popularity manifest": "casmi26-pubchem-popularity-prior/**/MANIFEST.json",
    "PubChem SID prior": "casmi26-pubchem-popularity-prior/**/pc_lsid.npy",
    "PubChem PMID prior": "casmi26-pubchem-popularity-prior/**/pc_lpmid.npy",
    "pool SID prior": "casmi26-pubchem-popularity-prior/**/pool_lsid.npy",
    "pool PMID prior": "casmi26-pubchem-popularity-prior/**/pool_lpmid.npy",
    "train": "train.parquet",
    "test": "test.parquet",
    "submission template": "sample_submission.csv",
}
_hits = {label: sorted(glob.glob(INPUT + "/**/" + pat, recursive=True)) for label, pat in _required.items()}
_missing = [f"{label}: {_required[label]}" for label, hits in _hits.items() if not hits]
if _missing:
    raise FileNotFoundError("Missing inputs:\n  " + "\n  ".join(_missing))
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator and rerun.")
_pc_rows = len(np.load(_hits["PubChem tier"][0].replace("pc_smiles.npy", "pc_mass.npy"), mmap_mode="r"))
_pool_rows = len(pd.read_parquet(_hits["v2 pool"][0], columns=["mass"]))
assert all(len(np.load(_hits[k][0], mmap_mode="r")) == _pc_rows for k in ("PubChem SID prior", "PubChem PMID prior")), "PubChem popularity alignment mismatch"
assert all(len(np.load(_hits[k][0], mmap_mode="r")) == _pool_rows for k in ("pool SID prior", "pool PMID prior")), "Pool popularity alignment mismatch"
print("Inputs ready; GPU:", torch.cuda.get_device_name(0), "PubChem rows:", _pc_rows, "pool rows:", _pool_rows, flush=True)

# ---- settings and paths (v29 cell 2) -----------------------------------------------------------
T0 = time.time()
LIB_TAU, REL_TH = AS.LIB_TAU, AS.REL_TH
TOPN, ICE_BUDGET, ICE_PC = 60, 5400, True
LAM = {"A": (1.0, 1.0), "C": (0.5, 0.5)}  # (ICEBERG, GLACIER) weights: v29 / v21
GL_BUDGET = {"mh": 4000, "all": 3000}
os.makedirs(f"{WORK}/numba_cache", exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = f"{WORK}/numba_cache"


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


POP_LAM, POP_UNION, POOLPOP_MU = 0.25, 200, 0.15
os.environ["CASMI_POP_DIR"] = os.path.dirname(find("casmi26-pubchem-popularity-prior/**/pc_lsid.npy"))
os.environ["CASMI_POP_LAM"] = str(POP_LAM)
os.environ["CASMI_POP_UNION"] = str(POP_UNION)
V4CODE = os.path.dirname(os.path.dirname(find("casmi26-v4b-models/**/casmi/engine.py")))
V4MOD = os.path.dirname(find("casmi26-v4b-models/**/MANIFEST.json"))
V3CODE = os.path.dirname(os.path.dirname(find("casmi26-v3-models/**/casmi/engine.py")))
V3MOD = os.path.dirname(find("casmi26-v3-models/**/ranker_0.pkl"))
POOL_DIR = os.path.dirname(find("pool_meta.parquet"))
PC_DIR = os.path.dirname(find("pc_smiles.npy"))
COMP = os.path.dirname(find("test.parquet"))
DATA = COMP  # the competition folder (our own pipeline reads it too)
MAN = json.loads(Path(V4MOD, "MANIFEST.json").read_text())
bad = []
for rel, h in sorted(MAN["files"].items()):
    p = os.path.join(V4CODE, rel[len("code/"):]) if rel.startswith("code/") else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f"dataset files differ from MANIFEST.json: {bad}"
print("V4CODE", V4CODE, "\nV4MOD", V4MOD, "\nV3CODE", V3CODE, "\nPOOL", POOL_DIR, "\nPC", PC_DIR, "\nCOMP", COMP)
print(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}", f"{time.time()-T0:.0f}s", flush=True)

# ---- smoke switch (v29 cell 3): the save-version run ranks 12 molecules -----------------------
_te = pd.read_parquet(os.path.join(COMP, "test.parquet"), columns=["molecule_id", "spectrum_id"])
_sig = hashlib.md5(",".join(sorted(_te.spectrum_id.astype(str))).encode()).hexdigest()
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or _sig != "654e030e4173780e945252b4a5adf70b"
SMOKE_N = 12
if not IS_RERUN:
    SM = f"{WORK}/smoke_comp"
    os.makedirs(SM, exist_ok=True)
    _full = pd.read_parquet(os.path.join(COMP, "test.parquet"))
    _keep = sorted(_full.molecule_id.unique())[:SMOKE_N]
    _full[_full.molecule_id.isin(_keep)].to_parquet(os.path.join(SM, "test.parquet"))
    for _f in ["train.parquet", "sample_submission.csv"]:
        if not os.path.exists(os.path.join(SM, _f)):
            os.symlink(os.path.join(COMP, _f), os.path.join(SM, _f))
    COMP = SM
    ICE_BUDGET = 300
print("RERUN", IS_RERUN, "| sig", _sig, "| COMP", COMP, "| ICE_BUDGET", ICE_BUDGET, flush=True)
AUDIT = {"variant": VARIANT, "final": FINAL, "weights": WEIGHTS, "engine_pop_mu": ENGINE_POP_MU}

# ---- second engine in its own process (v29 cell 4) ---------------------------------------------
ENG_DIR = f"{WORK}/eng"
V29.copy_files(V29.ENGINE_FILES, ENG_DIR)
ENG = {}
try:
    _t0 = time.time()
    _timeout = max(600, min(4 * 3600, left() - 4.5 * 3600))  # leave the rest of the pipeline its time
    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, "eng_runner.py"), os.path.join(COMP, "test.parquet"),
                         os.path.join(COMP, "train.parquet"), os.path.join(COMP, "sample_submission.csv"),
                         f"{WORK}/eng_lists.json"], capture_output=True, text=True, timeout=_timeout, cwd=ENG_DIR,
                        check=False)
    print(rr.stdout[-3000:])
    print(rr.stderr[-3000:])
    ENG = json.loads(Path(f"{WORK}/eng_lists.json").read_text())
    print("engine lists", len(ENG), f"{time.time()-_t0:.0f}s", flush=True)
except Exception as e:  # noqa: BLE001
    print("ENGINE FAILED -> v4g lists kept:", repr(e), flush=True)
AUDIT["engine_lists"] = len(ENG)

# ---- PubChem channel in its own process (v29 cell 5) -------------------------------------------
V29.copy_files(V29.PUBCHEM_FILES, WORK)
PC = {}
try:
    rr = subprocess.run([sys.executable, f"{WORK}/pc_runner.py", V3CODE, V3MOD, POOL_DIR, PC_DIR,
                         os.path.join(COMP, "test.parquet"), f"{WORK}/pc_lists.json", "4"],
                        capture_output=True, text=True, timeout=max(600, min(4 * 3600, left() - 3.5 * 3600)),
                        check=False)
    print(rr.stdout[-3000:])
    print(rr.stderr[-3000:])
    PC = json.loads(Path(f"{WORK}/pc_lists.json").read_text())
except Exception as e:  # noqa: BLE001
    print("PUBCHEM CHANNEL FAILED -> base lists only:", repr(e), flush=True)
print("pubchem lists", len(PC), "| with a raw f.z list", sum(bool(p.get("pc_raw")) for p in PC.values()),
      f"{time.time()-T0:.0f}s", flush=True)  # fmt: skip
AUDIT["pubchem_lists"] = len(PC)

# ---- v1 engine code + fe_v4; pool symlinks; spectrum cache (v29 cell 6) ------------------------
sys.path.insert(0, V4CODE)
os.chdir(WORK)  # the engine's cache folder "work" is relative, as in the notebooks
os.makedirs("work", exist_ok=True)
for f in ["pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy", "train_structs.parquet", "train_fp_sel.npy"]:
    src = os.path.join(POOL_DIR, f)
    dst = f"work/{f}"
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache

build_spec_cache(os.path.join(COMP, "train.parquet"), "work")
import casmi

print("casmi from", casmi.__file__)
sys.path.insert(1, os.path.join(V4CODE, "fe_v4"))
print(f"cache built {time.time()-T0:.0f}s", flush=True)

# ---- the main engine (v29 cell 7), one pass per FPNet bank (v29 cell 8) ------------------------
import lightgbm as lgb
import v1engine
from casmi import chem, fpnet
from casmi.engine import FEATURES, Engine, EngineCfg
from casmi.library import Library
from casmi.pool import Pool

dev = "cuda" if torch.cuda.is_available() else "cpu"
L = Library("work")
P = Pool("work")
tfp = np.load("work/train_fp_sel.npy")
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


te = pd.read_parquet(os.path.join(COMP, "test.parquet"))
te["nm"] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby("molecule_id", sort=False))
MIDS = list(te.molecule_id.unique())
POOL_POP = np.load(find("casmi26-pubchem-popularity-prior/**/pool_lsid.npy")).astype(np.float64) + np.load(find("casmi26-pubchem-popularity-prior/**/pool_lpmid.npy")).astype(np.float64)
assert len(POOL_POP) == len(P.key), (len(POOL_POP), len(P.key))


def build_engine(model_file):
    bank = fpnet.ModelBank([model_file], device=dev)
    E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
    V = v1engine.V1FE(E, [os.path.join(V4MOD, m["file"]) for m in MAN["fe_models"]], MAN["families"], device=dev)
    if "derivation" in MAN["families"]:
        n_bad = V.mods["derivation"].self_test()
        print("derivation prior self-test mismatches:", n_bad)
        assert n_bad == 0, "RDKit build differs from the one the derivation priors were built with"
    return bank, E, V


def main_lists(V, tag):
    """v29 cell 8: ranker order of the main candidates, then the pool popularity re-rank."""
    BASE, n_err, n_pp = {}, 0, 0
    errored = set()
    for gi, (mid, sub) in enumerate(mols):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        smis, keys, lib_max, scs, forms = [], [], 0.0, [], []
        pids_ = []
        if len(nms):
            target = float(np.median(nms))
            spectra = []
            for r in sub.itertuples():
                ce = r.collision_energy_ev
                ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),  # noqa: C408 - verbatim (v29 cell 8)
                                    mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct,
                                    prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                    ce_n=len(ce_arr) if len(ce_arr) else 1))
            try:
                C, X, F, names, info = V.run(spectra, target)
                lib_max = float(info.get("lib_max", 0.0))
                if len(C.pid):
                    score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
                    order = np.argsort(-score, kind="stable")
                    seen = set()
                    for i in order:
                        k = C.key[i]
                        if k in seen:
                            continue
                        seen.add(k)
                        smis.append(C.smiles[i]); keys.append(k); scs.append(float(score[i])); forms.append(C.formula[i]); pids_.append(int(C.pid[i]))
                        if len(smis) >= TOPN:
                            break
            except Exception as e:  # noqa: BLE001
                print("ERROR", tag, mid, repr(e))
                n_err += 1
                errored.add(mid)
        if POOLPOP_MU > 0 and len(scs) > 1:
            try:
                s_ = np.asarray(scs, np.float64)
                z_ = (s_ - s_.mean()) / (s_.std() + 1e-9)
                pid_ = np.asarray(pids_)
                isg_ = pid_ < 0
                f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
                pool_i = np.where(~isg_)[0]
                o_ = np.empty(len(pid_), np.int64)
                o_[isg_] = np.where(isg_)[0]
                o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind="stable")]
                smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]
                forms = [forms[i] + ("|gen" if isg_[i] else "") for i in o_]
                n_pp += 1
            except Exception as e:  # noqa: BLE001
                print("poolpop failed", tag, mid, repr(e))
        BASE[mid] = (smis, keys, lib_max, scs, forms)
        if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
            print(f"  [{tag}] {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s", flush=True)
    print(f"main pass {tag}: errors {n_err} | popularity re-ranked lists {n_pp}", flush=True)
    return BASE, n_err, n_pp, errored


_FULL = glob.glob(f"{INPUT}/**/casmi26-fpnet-full1/**/fpnet_full1.pt", recursive=True)
BANK_A = _FULL[0] if _FULL else os.path.join(V4MOD, "fpnet_0.pt")
BANK_C = os.path.join(V4MOD, "fpnet_0.pt")  # FPNet A, the v21 notebook's main-engine bank
print("engine FP bank A:", BANK_A, "| bank C:", BANK_C, flush=True)
_t = time.time()
bank, E, V = build_engine(BANK_A)
BASE_A, n_err, n_pp, _ = main_lists(V, "A")
pass_a = time.time() - _t
AUDIT.update(main_errors=n_err, popularity_lists=n_pp)
del V, E, bank
gc.collect()
torch.cuda.empty_cache()
print(f"GPU memory after pass A: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated", flush=True)
BASE_C = None
need_c = WEIGHTS.get("C", 0) > 0 and FINAL != "A"
if need_c and left() > 1.3 * pass_a + 3.5 * 3600:
    try:
        bank, E, V = build_engine(BANK_C)
        BASE_C, n_err_c, _, errored_c = main_lists(V, "C")
        AUDIT["main_errors_c"] = n_err_c
        del V, E, bank
        differ = sum(BASE_C[m][1][:25] != BASE_A[m][1][:25] for m in BASE_A if m in BASE_C)
        AUDIT["pass_c_differs"] = differ
        print(f"pass C differs from pass A (top-25 order) in {differ} of {len(BASE_A)} molecules", flush=True)
        if differ == 0 and len(BASE_A) >= 5:
            print("PASS C IDENTICAL to pass A (the second FPNet bank did not take effect) -> list C FAILED", flush=True)
            BASE_C = None
        elif n_err_c > 0.1 * len(mols):
            print(f"MAIN PASS C FAILED for {n_err_c} molecules -> list C left out", flush=True)
            BASE_C = None
        else:  # a molecule pass C could not rank keeps pass A's list in list C
            for m in errored_c:
                BASE_C[m] = BASE_A[m]
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("MAIN PASS C FAILED -> list C left out", flush=True)
        BASE_C = None
    gc.collect()
    torch.cuda.empty_cache()
elif need_c:
    print(f"main pass C skipped: {left()/3600:.1f} h left", flush=True)
AUDIT["main_pass_c"] = BASE_C is not None
L = None  # the library cache is not needed after the main passes
gc.collect()

# ---- ICEBERG on the union of every list's candidates (v29 / v21 cell 9 / 97) ------------------
from rdkit import Chem as _Ch
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF


def formula(s):
    try:
        return _CMF(_Ch.MolFromSmiles(s))
    except Exception:  # noqa: BLE001
        return s


ICE_SCORES, GL = {}, {"mh": {}, "all": {}}
ice_fuse = gl_fuse = None
items = []
BASES = {"A": BASE_A, "C": BASE_C} if BASE_C is not None else {"A": BASE_A}
try:
    ICE_PKG = os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
    sys.path.append(ICE_PKG)
    import fuse as ice_fuse

    lib_of = {m: min(b[m][2] for b in BASES.values() if m in b) for m in BASE_A}
    mids = sorted(BASE_A, key=lambda m: lib_of[m])  # molecules without a library-level match first
    cands = {}
    for b in BASES.values():
        for m in mids:
            if m in b:
                cands[m] = list(dict.fromkeys(cands.get(m, []) + list(ice_fuse.ice_candidates(b[m][0], b[m][4], TOPN))))
    if ENG:  # second-engine candidates join the same-formula groups
        n_add = 0
        for b in BASES.values():
            for m in mids:
                e = ENG.get(str(m))
                if not e or not e.get("smiles") or m not in b:
                    continue
                bs, bk, bf = list(b[m][0][:TOPN]), set(b[m][1][:TOPN]), list(b[m][4][:TOPN])
                es = [s for s, k in zip(e["smiles"][:40], e["keys"][:40]) if k not in bk]
                ef = [formula(s) for s in es]
                extra = ice_fuse.ice_candidates(bs + es, bf + ef, len(bs) + len(es))
                before = len(cands.get(m, []))
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + list(extra)))
                n_add += len(cands[m]) - before
        print("ICE_UNION: engine candidates added to ICE input:", n_add, flush=True)
    if ICE_PC:  # both PubChem orders (popularity, raw f.z) of molecules the gate may use
        for m in mids:
            p = PC.get(m)
            if p and lib_of[m] < LIB_TAU:
                for lk, fk in (("pc", "pc_form"), ("pc_raw", "pc_raw_form")):
                    if p.get(lk):
                        p[fk] = [formula(x) for x in p[lk]]
                        extra = ice_fuse.ice_candidates(p[lk], p[fk], 25)
                        cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + list(extra)))
    cands = {m: c for m, c in cands.items() if c}
    items = ice_fuse.build_ice_input(te, cands)
    print("ICE input molecules", len(items), "candidates", sum(len(it["cands"]) for it in items), f"{time.time()-T0:.0f}s", flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir=f"{WORK}/ice_work", device="cuda",
                                  budget_s=min(ICE_BUDGET, max(300, left() - 3 * 3600)), site=f"{WORK}/ice_site")
    meta_f = f"{WORK}/ice_work/ice_out.json.meta.json"
    if os.path.exists(meta_f):
        print("ICE meta", Path(meta_f).read_text()[:1500], flush=True)
except Exception as e:  # noqa: BLE001
    print("ICE FAILED -> ranker order kept:", repr(e), flush=True)
AUDIT["iceberg"] = len(ICE_SCORES)

# ---- GLACIER: [M+H]+ spectra only (v29) and every adduct (v21) --------------------------------
GL_ITEMS = {"mh": [it for it in (dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items) if it["spectra"]],
            "all": items}
GL_NEED = {"mh": FINAL == "A" or WEIGHTS.get("A", 0) > 0 or WEIGHTS.get("B", 0) > 0,
           "all": BASE_C is not None}
try:
    GL_PKG = os.path.dirname(find("casmi26-glacier/**/gl_runner.py"))
    sys.path.append(GL_PKG)
    import gl_fuse

    for name in ("mh", "all"):
        if not GL_NEED[name] or not GL_ITEMS[name]:
            continue
        if left() < 2 * 3600:
            print(f"GLACIER {name} skipped: {left()/3600:.1f} h left", flush=True)
            continue
        try:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"GLACIER {name}: molecules", len(GL_ITEMS[name]), "of", len(items), flush=True)
            GL[name] = gl_fuse.run_gl(GL_PKG, GL_ITEMS[name], workdir=f"{WORK}/gl_work_{name}", device="cuda",
                                      budget_s=GL_BUDGET[name], site=f"{WORK}/ice_site",
                                      wheels=os.path.join(ICE_PKG, "wheels"))
            meta_f = f"{WORK}/gl_work_{name}/gl_out.json.meta.json"
            print(f"GL {name} meta", Path(meta_f).read_text()[:800] if os.path.exists(meta_f) else "missing", flush=True)
        except Exception as e:  # noqa: BLE001
            GL[name] = {}
            print(f"GL {name} FAILED -> ICEBERG only:", repr(e), flush=True)
except Exception as e:  # noqa: BLE001
    print("GL FAILED -> ICEBERG only:", repr(e), flush=True)
AUDIT["glacier"] = {k: len(v) for k, v in GL.items()}


def make_forward(ice_lam, gl_lam, gl_scores):
    """The fused list re-ordered inside same-formula groups (v29 cell 11, v21 forward_rerank)."""

    def forward(mid, smis, keys, scores):
        ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
        if not ice or ice_fuse is None:
            return None
        try:
            forms = [formula(x) for x in smis]
            o = ice_fuse.rerank(smis, keys, scores, forms, ice, lam=ice_lam, top_n=len(smis))
            g = (gl_scores or {}).get(str(mid), {})
            if AS.has_scores(g) and gl_fuse is not None:
                o = gl_fuse.rerank_multi(smis, keys, scores, forms, [ice, g], [ice_lam, gl_lam], top_n=len(smis))
            o = list(o)
            assert sorted(o) == list(range(len(smis)))
            return o
        except Exception as ex:  # noqa: BLE001
            print("fused forward rerank failed", mid, repr(ex))
            return None

    return forward


def pubchem_raw(pc):
    """The raw f.z PubChem lists (enveda-casmi-2026) in the fields the merge reads."""
    out = {}
    for m, p in pc.items():
        q = dict(p, pc=p.get("pc_raw") or [], pc_keys=p.get("pc_raw_keys") or [], pc_fz=p.get("pc_raw_fz") or [])
        q["fz_top"] = None  # notebook B's gate reads pc_fz[0], the best raw f.z of its own list
        q.pop("pc_form", None)
        if p.get("pc_raw_form"):
            q["pc_form"] = p["pc_raw_form"]
        out[m] = q
    return out


KEYPOP = {}
if ENGINE_POP_MU > 0:
    for k, v in zip(P.key, POOL_POP):
        if k is not None and (k not in KEYPOP or v > KEYPOP[k]):
            KEYPOP[k] = float(v)
    print("popularity of", len(KEYPOP), "pool keys for the second engine", flush=True)
ENG_X = AS.pop_rerank_engine(ENG, KEYPOP, ENGINE_POP_MU) if ENGINE_POP_MU > 0 else ENG
if ENGINE_POP_MU > 0 and ENG:
    AUDIT["engine_pop_top1_changed"] = sum(ENG_X[m]["smiles"][:1] != ENG[m]["smiles"][:1] for m in ENG)


def build_lists(lib_tau, tag=""):
    """Lists A, B, C as the three notebooks build theirs; a failing list is None."""
    lists, stats = {}, {}
    specs = {"A": ("A", PC, "mh", AS.final_a), "B": ("A", pubchem_raw(PC), "mh", AS.final_a),
             "C": ("C", PC, "all", AS.final_c)}
    for name, (base_name, pc, gl_name, final_fn) in specs.items():
        if name != "A" and WEIGHTS.get(name, 0) <= 0:
            continue
        base = BASES.get(base_name)
        if base is None:
            lists[name] = None
            continue
        try:
            ice_lam, gl_lam = LAM[base_name]
            b2, pc2, fst = AS.forward_base(base, pc, ICE_SCORES, GL[gl_name], ice_lam, gl_lam, ice_fuse, gl_fuse, TOPN)
            lists[name], st = final_fn(b2, pc2, ENG_X, MIDS, score_key, make_forward(ice_lam, gl_lam, GL[gl_name]), lib_tau=lib_tau)
            stats[name] = dict(st, forward=fst)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print(f"LIST {name}{tag} FAILED", flush=True)
            lists[name] = None
    return lists, stats


LISTS, LSTATS = build_lists(LIB_TAU)
for name, st in LSTATS.items():
    print(f"list {name}:", st, flush=True)
AUDIT["lists"] = {k: v is not None for k, v in LISTS.items()}
for a_, b_ in (("A", "B"), ("A", "C")):
    if LISTS.get(a_) and LISTS.get(b_):
        print(f"agreement {a_}/{b_}:", AS.agreement(LISTS[a_], LISTS[b_], score_key), flush=True)
if not IS_RERUN:  # the visible molecules all match the library: force the gate and fusion branches
    try:
        forced, fstats = build_lists(1.01, " (forced)")
        assert all(v is not None for v in forced.values()), "a forced list failed"
        AUDIT["exercise"] = "ok"
        print("exercise: gate and fusion forced on every molecule:", {k: (v["gentle"] + v["aggressive"], v["fused"]) for k, v in fstats.items()}, flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        AUDIT["exercise"] = "failed"
        print("EXERCISE FAILED:", repr(e), flush=True)

# ---- this repository's own list (optional, last: it only adds a voice) ------------------------
OURS = None
if WEIGHTS.get("ours", 0) > 0 and FINAL != "A":
    del P
    gc.collect()
    try:
        import casmi26
        from casmi26.fpmodel import ranker_order

        budget = min(3.5 * 3600, left() - 1800)
        if budget < 1800:
            raise TimeoutError(f"{left()/3600:.1f} h left")
        coconut = sorted(Path(INPUT).rglob("coconut*.parquet"), key=lambda p: ("/casmi26-" not in str(p), str(p)))
        pubchem = sorted(Path(INPUT).rglob("pubchem_smiles*.parquet"), key=lambda p: ("/casmi26-" not in str(p), str(p)))
        models = ranker_order(Path(INPUT).rglob("fp_model*.npz"))
        ranker = Path(casmi26.__file__).with_name("ranker_c2.json")
        assert coconut and models and ranker.exists(), (coconut, models, ranker)
        ours_csv, picks, ours_final = f"{WORK}/ours.csv", f"{WORK}/ours_picks.csv", f"{WORK}/ours_final.csv"
        args = ["--data", COMP, "--out", ours_csv, "--database", str(coconut[0]), "--ranker", str(ranker)]
        args += [x for m in models for x in ("--fp-model", str(m))]
        if pubchem:
            args += ["--pubchem-gate", str(pubchem[0]), "--picks", picks]
        args += [x for s in ["gate_lib=1.01", "gate_delta=-1.0", "gate_slots=3,6", "gate_order=linear"] for x in ("--set", s)]
        print("ours:", " ".join(args), flush=True)
        _t = time.time()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # never the forward models' RDKit
        rr = subprocess.run([sys.executable, "-c", "import sys; from casmi26.library import main; main(sys.argv[1:])", *args],
                            capture_output=True, text=True, timeout=budget, check=False, env=env)
        print(rr.stdout[-2500:])
        print(rr.stderr[-2500:])
        assert rr.returncode == 0 and Path(ours_csv).exists(), f"our pipeline exited with {rr.returncode}"
        fuse_args = ["--sub", f"{ours_csv}=1.0", "--k", "2.0", "--out", ours_final]
        if Path(picks).exists():
            fuse_args += ["--insert", picks]
        from casmi26.fuse import main as fuse_main

        fuse_main(fuse_args)
        sub_o = pd.read_csv(ours_final)
        OURS = {m: [x for x in str(s).split(";") if x] for m, s in zip(sub_o.molecule_id, sub_o.smiles)}
        print(f"OURS: done, lists for {sum(m in OURS for m in MIDS)} of {len(MIDS)} molecules, {time.time()-_t:.0f}s", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print("OURS FAILED -> consensus without our list:", repr(e), flush=True)
LISTS["ours"] = OURS
AUDIT["ours"] = OURS is not None if WEIGHTS.get("ours", 0) > 0 else "off"
if OURS and LISTS.get("A"):
    print("agreement A/ours:", AS.agreement(LISTS["A"], {m: OURS.get(m) or ["CCO"] for m in MIDS}, score_key), flush=True)

# ---- the submission -----------------------------------------------------------------------------
final, how = None, ""
try:
    if FINAL == "A" and LISTS.get("A"):
        final, how = LISTS["A"], "list A (the v29 notebook)"
    elif FINAL == "consensus":
        used = {k: w for k, w in WEIGHTS.items() if w > 0 and LISTS.get(k)}
        if len(used) >= 2:
            final = AS.consensus(LISTS, used, MIDS, score_key)
            how = "consensus " + " ".join(f"{k} {w:g}" for k, w in used.items())
        elif LISTS.get("A"):
            final, how = LISTS["A"], "list A (the other lists FAILED)"
except Exception:  # noqa: BLE001
    traceback.print_exc()
    print("CONSENSUS FAILED", flush=True)
if final is None:
    for name in ("A", "C", "B"):
        if LISTS.get(name):
            final, how = LISTS[name], f"list {name} alone (FALLBACK)"
            break
if final is None:
    final, how = {m: [x for x in BASE_A.get(m, ([],))[0][:25]] or ["CCO"] for m in MIDS}, "main list A without merge (FALLBACK)"
if LISTS.get("A") and final is not LISTS["A"]:
    print("final vs list A:", AS.agreement(LISTS["A"], final, score_key), flush=True)
rows = [(m, ";".join((final.get(m) or ["CCO"])[:25])) for m in MIDS]
sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
samp = pd.read_csv(os.path.join(COMP, "sample_submission.csv"))
sub = samp[["molecule_id"]].merge(sub, on="molecule_id", how="left")
sub["smiles"] = sub["smiles"].fillna("CCO")
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(";"))).max() <= 25
sub.to_csv(f"{WORK}/submission.csv", index=False)
print(f"SUBMISSION: v29 {VARIANT}: {how}; {len(sub)} rows, {time.time()-KERNEL_START:.0f}s", flush=True)

# ---- audit (v29 cell 12): the log says whether every stage delivered ----------------------------
expected = len(MIDS)
with_mass = int(te.groupby("molecule_id").nm.apply(lambda v: np.isfinite(v).any()).sum())  # the channels skip the rest
need_lists = [k for k in ("A", "B", "C") if (k == "A" or WEIGHTS.get(k, 0) > 0) and (FINAL != "A" or k == "A")]
complete = (AUDIT["engine_lists"] == with_mass and AUDIT["pubchem_lists"] == with_mass and AUDIT["main_errors"] == 0
            and AUDIT.get("main_errors_c", 0) == 0 and AUDIT.get("exercise", "ok") == "ok"
            and AUDIT["popularity_lists"] > 0 and AUDIT["iceberg"] > 0
            and (not GL_NEED["mh"] or AUDIT["glacier"]["mh"] > 0 or not GL_ITEMS["mh"])
            and (not GL_NEED["all"] or AUDIT["glacier"]["all"] > 0 or not GL_ITEMS["all"])
            and all(LISTS.get(k) for k in need_lists)
            and (AUDIT["ours"] in ("off", True)) and "FALLBACK" not in how)
AUDIT.update(molecules=expected, with_mass=with_mass, submission_rows=len(sub), how=how, seconds=round(time.time() - KERNEL_START),
             status="complete" if complete else "degraded")
Path(WORK, "v29_audit.json").write_text(json.dumps(AUDIT, indent=1, default=str))
print(json.dumps(AUDIT, default=str), flush=True)
print("AUDIT:", AUDIT["status"], flush=True)

# ---- keep the notebook output small (submission, lists, audit): the caches are gigabytes ---------
for _d in ("work", "ice_site", "ice_work", "gl_work_mh", "gl_work_all", "smoke_comp", "numba_cache", "eng"):
    shutil.rmtree(Path(WORK, _d), ignore_errors=True)  # symlinks are removed, never their targets
