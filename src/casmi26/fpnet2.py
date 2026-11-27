"""FPNet-2: the PubChem channel's fingerprint model, retrained with the playbook's cheap fixes, one
switch at a time, and measured on the channel's own task.

Variants (each is the baseline plus one change, so each can be judged alone):
  base   our FPNet-1 recipe (fpnet_retrain), on the faster pipeline below
  cal    base + per-bit calibration z' = a*z + b fitted on held-out gold spectra and folded into
         the last layer (reliability-weighted, prior-shifted bits; f.z already is the Bernoulli
         log-likelihood up to a constant, so calibration is the part of "Bernoulli scoring" left)
  dec    decoys that match the task: 127 pool decoys instead of 63, never sharing the answer's
         key, plus 12 PubChem decoys from the same +-10 ppm window (the population the channel ranks)
  aug    timsTOF-like augmentation: low noise peaks, chimeric peaks from another spectrum, random
         top-k truncation, precursor peak removed, merge probability 0.6
  meta   instrument-family and source-library tokens (timsTOF / enveda-180 at test), centre-of-
         mass collision energy, m/z Fourier features down to 1e-4 Da
  wt     sampling reweighted toward timsTOF spectra and natural-product-like structures, with
         heavily measured structures capped
  rare   per-bit positive weights from bit frequency (rare bits count more) and a focal factor
  aux    auxiliary head: RDBE, sugar-ring count and 20 natural-product substructure flags
  nps    sampling weighted by the structure's natural-product likeness alone, for the spectrum half and the structure
         half of the batch: weight clip(1 + s, 0.5, 4), s = RDKit's NP-likeness score (Ertl 2008) computed here from the
         training structures' SMILES (cached in the shared folder). nps2 is the stronger dose: clip(2 ** s, 0.25, 8).
         The training stops if the scores are missing or the weights are all equal.
         (npw, 25 Nov, read the pool's np_likeness column, which is empty for the training structures: every weight was
         1 and the two npw models are plain trainings of the recipe they were joined to. wt's natural-product factor
         read the same column and never acted either.)
  con    contrast between spectra: a quarter of the batch are pairs of two spectra of one structure (any energy, adduct
         or polarity; a structure with one spectrum gives two augmented views of it), and a fourth loss term pulls the
         embeddings of a structure's spectra together against every other structure of the batch (supervised
         contrastive, temperature 0.1, weight 0.5). The model and its checkpoint are unchanged.
  sel    three fold models (each without another third of the structures), each kept at its best
         checkpoint by gold retrieval MRR, used together as the ensemble: sel.0, sel.1, sel.2

Faster training: batches are built by worker processes (forked before CUDA starts) while the GPU
trains; fused AdamW, TF32, batch 256 and a 4-hour budget (FPNet-1 used one process and 8 hours).

The benchmark ("bench") is the channel's task on the evaluation molecules: for each, the query
spectra (its own Enveda spectra, merged per polarity, logits averaged) score its PubChem window
(up to 1,500 PubChem structures within +-10 ppm, from Ahmed's PubChem tier) plus the true
structure; reported: MRR@25 and recall@25, silver (class 2) and gold, out of fold only. The holdout
stays sealed. Ahmed's shipped models and FPNet-1 are scored on the same bench as references.

splitK folds (Engine 1's fingerprint model, retrained by fold for the unified pipeline): with
--splitk-fold k a model trains on every structure except fold k, the sealed holdout (fold -1) and
the evaluation molecules of one other fold v (default k+1 mod 5), which are its inner validation:
the bench on fold v picks the checkpoint (mean of gold and silver MRR@25), the bench on fold k is
its out-of-fold score, and the fold-k molecules' fingerprint logits are written next to the model
(<model>.oof.npz / .oof.csv) for the later stages. --splitk-fold -1 is the model for the real
test: everything but the holdout and the validation fold's evaluation molecules. `predict`
averages several models over any folds (e.g. the five fold models on the holdout, at the end).

All of it runs in the notebook's environment (kenv: torch, numba, rdkit) with Ahmed's casmi code
plus casmi26/assets/casmi_fpnet_override.py (see `code`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # before torch: less fragmentation on a shared GPU

OVERRIDE = Path(__file__).with_name("assets") / "casmi_fpnet_override.py"
VARIANTS = {
    "base": {},
    "cal": {"calibrate": True},
    "dec": {"K": 127, "pc_decoys": True},
    "aug": {"aug2": True, "merge_p": 0.6},
    "meta": {"meta": True},
    "mz": {"mz": True},          # meta's finer m/z encoding and centre-of-mass energy, without its tokens
    "inst": {"inst": True},      # meta's instrument token alone (the test's instrument is known, its library is not)
    "multi": {"multi": True},    # C1: every spectrum of the molecule (one polarity) in one sequence, not one merged peak list
    "bkt": {"bucket": 8},        # batches of similar length (8 batches drawn, sorted by peaks, cut): less padding, same samples
    "c2": {"mdiff": True},       # C2: mass differences between peaks as a bias of the attention
    "all": {"full": True},       # the model for the notebook: trained on every structure, the evaluation molecules too
                                 # (but one in 2,000, the held-out set the data code expects); the last step is kept, and
                                 # its scores on the evaluation molecules measure nothing (it has seen them)
    "s1": {"seed": 1},           # another seed in the variant's name (a second model of one recipe, trained beside the first)
    "s2": {"seed": 2},
    "wt": {"reweight": True},
    "nps": {"np_weight": "lin"},   # sampling by natural-product likeness alone (RDKit NP score of the training structures)
    "nps2": {"np_weight": "exp"},  # the stronger dose
    "con": {"contrast": 0.5, "pairs": 0.25, "tau": 0.1},   # contrast between spectra of one structure: weight, share of the batch that are pairs
    "rare": {"rare": True},
    "aux": {"aux": True},
    "sel": {"select": True, "folds": 3},
}
NP_SMARTS = {
    "pyranose": "[C;R1]1[C;R1]([OX2])[C;R1]([OX2])[C;R1]([OX2])[C;R1][O;R1]1",
    "furanose": "[C;R1]1[C;R1]([OX2])[C;R1]([OX2])[C;R1][O;R1]1",
    "glycoside": "[C;R1]1([OX2][#6])[O;R1][C;R1][C;R1][C;R1][C;R1]1",
    "methoxy_aryl": "c[OX2][CH3]",
    "catechol": "c([OX2H1])c[OX2H1]",
    "phenol": "c[OX2H1]",
    "prenyl": "[CH2][CH]=C([CH3])[CH3]",
    "lactone": "[#6;R][CX3;R](=O)[OX2;R]",
    "ester": "[#6][CX3](=O)[OX2][#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "flavone": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "isoflavone": "O=c1c(-c2ccccc2)coc2ccccc12",
    "coumarin": "O=c1ccc2ccccc2o1",
    "indole": "c1ccc2[nH]ccc2c1",
    "steroid": "C1CCC2C(C1)CCC1C2CCC2CCCC12",
    "amine": "[NX3;!$(N-C=[O,S,N]);!$(N-a)]",
    "amide": "[CX3](=O)[NX3]",
    "sulfate": "[SX4](=O)(=O)[OX2]",
    "phosphate": "[PX4](=O)([OX2])[OX2]",
    "halogen": "[Cl,Br,I]",
}


def log(m: str) -> None:
    print(f"[fpn2 {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------------------------------ code
def code(v3code: str | Path, dest: str | Path) -> Path:
    """dest/casmi: Ahmed's casmi package with fpnet.py -> fpnet_base.py and our override as fpnet.py."""
    src, dest = Path(v3code) / "casmi", Path(dest)
    out = dest / "casmi"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
    for f in out.iterdir():
        f.chmod(0o644)
    (out / "fpnet.py").rename(out / "fpnet_base.py")
    shutil.copy(OVERRIDE, out / "fpnet.py")
    return dest


# ------------------------------------------------------------------------------------- PubChem tier
class Tier:
    """Ahmed's PubChem tier: masses sorted ascending, SMILES as one byte buffer with offsets."""

    def __init__(self, pc_dir):
        d = Path(pc_dir)
        self.mass = np.load(d / "pc_mass.npy", mmap_mode="r")
        self.off = np.load(d / "pc_off.npy", mmap_mode="r")
        self.buf = np.load(d / "pc_smiles.npy", mmap_mode="r")

    def window(self, m: float, ppm: float = 10.0):
        tol = m * ppm * 1e-6
        a, b = int(np.searchsorted(self.mass, m - tol)), int(np.searchsorted(self.mass, m + tol, "right"))
        return a, b

    def smiles(self, i: int) -> str:
        return bytes(self.buf[int(self.off[i]):int(self.off[i + 1])]).decode("ascii", "replace")


_G: dict = {}


def _fp_worker_init(code_dir, pc_dir, bits_path):
    sys.path.insert(0, str(code_dir))
    from casmi import chem

    _G.update(chem=chem, tier=Tier(pc_dir) if pc_dir else None, bits=np.load(bits_path))
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    _G["Chem"] = Chem


def _ik14(smi):
    m = _G["Chem"].MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return _G["Chem"].MolToInchiKey(m)[:14]
    except Exception:  # noqa: BLE001
        return None


def _packed(smi):
    fp = _G["chem"].raw_fingerprint(smi)
    return None if fp is None else np.packbits(fp[_G["bits"]])


def _window_fps(task):
    """task = (mass, avoid inchikey14, n, seed): up to n packed fingerprints from the PubChem window,
    never the avoided key."""
    m, avoid, n, seed = task
    t = _G["tier"]
    a, b = t.window(m)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(a, b))
    out = []
    for i in idx:
        if len(out) >= n:
            break
        s = t.smiles(int(i))
        if _ik14(s) == avoid:
            continue
        p = _packed(s)
        if p is not None:
            out.append(p)
    return out


def _true_fp(smi):
    return _packed(smi)


def prepare(work, code_dir, pool_dir, pc_dir, splits, procs: int, bank_n: int = 12, bench_n: int = 1500,
            max_struct: int | None = None) -> dict:
    """The bench (eval molecules' PubChem windows) and the PubChem decoy bank (bank_n decoys from
    each training structure's window, for `dec`), cached in `work`."""
    from multiprocessing import Pool

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    bits_path = Path(pool_dir) / "fp_bits.npy"
    st = pd.read_parquet(Path(pool_dir) / "train_structs.parquet", columns=["sid", "inchikey14", "key"])
    pm = pd.read_parquet(Path(pool_dir) / "pool_meta.parquet", columns=["key", "mass", "smiles"])
    k2p = dict(zip(pm.key, range(len(pm))))
    st["pid"] = [k2p.get(k, -1) for k in st.key]
    report = {}
    with Pool(procs, initializer=_fp_worker_init, initargs=(str(code_dir), str(pc_dir), str(bits_path))) as pool:
        if not (work / "bench_meta.csv").exists():
            ev = pd.read_csv(Path(splits) / "splitk_eval.csv")
            ev = ev.merge(st, on="inchikey14", how="inner").drop_duplicates("metric_key")  # holdout included
            ev = ev[ev.pid >= 0].reset_index(drop=True)
            ev["mass"] = pm.mass.values[ev.pid]
            ev["smiles"] = pm.smiles.values[ev.pid]
            tasks = [(float(m), ik, bench_n, zlib.crc32(ik.encode())) for m, ik in zip(ev.mass, ev.inchikey14)]
            fps = pool.map(_window_fps, tasks, chunksize=4)
            truth = pool.map(_true_fp, list(ev.smiles), chunksize=16)
            keep = np.array([t is not None for t in truth])
            rows, off = [], [0]
            for f, t, k in zip(fps, truth, keep):
                if k:
                    rows.append(t[None])           # the true structure is row 0 of its window
                    rows.extend(x[None] for x in f)
                    off.append(off[-1] + 1 + len(f))
            np.save(work / "bench_fp.npy", np.concatenate(rows))
            np.save(work / "bench_off.npy", np.array(off, np.int64))
            ev = ev[keep].reset_index(drop=True)
            ev[["metric_key", "inchikey14", "role", "fold", "sid", "pid", "mass"]].to_csv(work / "bench_meta.csv", index=False)
        b = pd.read_csv(work / "bench_meta.csv")
        report["bench"] = {"molecules": len(b), "by_role": b.role.value_counts().to_dict(),
                           "candidates": int(np.load(work / "bench_off.npy")[-1])}
        if not (work / "bank_fp.npy").exists():
            s2 = st[st.pid >= 0].drop_duplicates("pid")
            if max_struct:
                s2 = s2.head(max_struct)
            tasks = [(float(pm.mass.values[p]), ik, bank_n, zlib.crc32(f"bank:{ik}".encode()))
                     for p, ik in zip(s2.pid, s2.inchikey14)]
            fps = pool.map(_window_fps, tasks, chunksize=64)
            nbytes = (len(np.load(bits_path)) + 7) // 8
            bank = np.zeros((len(s2), bank_n, nbytes), np.uint8)       # one row per training structure
            have = np.zeros(len(s2), np.int16)
            for r, f in enumerate(fps):
                if f:
                    bank[r, :len(f)] = np.stack(f)
                    have[r] = len(f)
            row = np.full(len(pm), -1, np.int64)                        # pool pid -> bank row
            row[s2.pid.values] = np.arange(len(s2))
            np.save(work / "bank_fp.npy", bank)
            np.save(work / "bank_n.npy", have)
            np.save(work / "bank_row.npy", row)
        have = np.load(work / "bank_n.npy")
        report["bank"] = {"structures": len(have), "with_decoys": int((have > 0).sum()),
                          "mean_decoys": round(float(have[have > 0].mean()), 2) if (have > 0).any() else 0.0}
    (work / "prepare.json").write_text(json.dumps(report, indent=1))
    log(f"prepare {report}")
    return report


# ------------------------------------------------------------------------------------- training
def aux_targets(code_dir, pool_dir, pids, procs) -> np.ndarray:
    """(n_pool, 2 + len(NP_SMARTS)) float32: RDBE/10, sugar rings/3, substructure flags; NaN = unknown."""
    from multiprocessing import Pool

    pm = pd.read_parquet(Path(pool_dir) / "pool_meta.parquet", columns=["smiles"])
    out = np.full((len(pm), 2 + len(NP_SMARTS)), np.nan, np.float32)
    smiles = [pm.smiles.values[p] for p in pids]
    with Pool(procs) as pool:
        res = pool.map(_aux_one, smiles, chunksize=256)
    for p, r in zip(pids, res):
        if r is not None:
            out[p] = r
    return out


_PATS: dict = {}


def _aux_one(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    if not _PATS:
        _PATS.update({k: Chem.MolFromSmarts(v) for k, v in NP_SMARTS.items()})
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    f = rdMolDescriptors.CalcMolFormula(m)
    c = {}
    import re

    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f.split("+")[0].split("-")[0]):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    hal = sum(c.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    rdbe = c.get("C", 0) - (c.get("H", 0) + hal) / 2 + c.get("N", 0) / 2 + c.get("P", 0) / 2 + 1
    sugars = len(m.GetSubstructMatches(_PATS["pyranose"])) + len(m.GetSubstructMatches(_PATS["furanose"]))
    flags = [float(m.HasSubstructMatch(p)) for p in _PATS.values()]
    return np.array([rdbe / 10.0, min(sugars, 6) / 3.0, *flags], np.float32)


def np_weights(npl, kind="lin") -> np.ndarray:
    """Sampling weight of a structure from its natural-product likeness (NaN = unknown = 1):
    lin clip(1 + npl, 0.5, 4), exp clip(2 ** npl, 0.25, 8)."""
    x = np.nan_to_num(np.asarray(npl, np.float64), nan=0.0)
    if kind == "exp":
        return np.clip(np.exp2(np.clip(x, -10.0, 10.0)), 0.25, 8.0)
    assert kind == "lin", kind
    return np.clip(1.0 + x, 0.5, 4.0)


def _np_score_chunk(smiles) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Contrib.NP_Score import npscorer

    RDLogger.DisableLog("rdApp.*")
    if "m" not in _NP_MODEL:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _NP_MODEL["m"] = npscorer.readNPModel()
    out = np.full(len(smiles), np.nan)
    for i, x in enumerate(smiles):
        try:
            mol = Chem.MolFromSmiles(x) if isinstance(x, str) else None
            if mol is not None:
                out[i] = npscorer.scoreMol(mol, _NP_MODEL["m"])
        except Exception:
            pass
    return out


_NP_MODEL: dict = {}


def train_np_scores(structs: Path, cache: Path, procs: int) -> np.ndarray:
    """RDKit NP-likeness score (Ertl 2008; > 0 looks like a natural product) of every training structure, indexed by sid.
    Computed once from the SMILES of train_structs.parquet and kept in `cache`."""
    st = pd.read_parquet(structs, columns=["sid", "smiles"])
    n = int(st.sid.max()) + 1
    if cache.exists():
        v = np.load(cache)
        if len(v) == n and np.isfinite(v).mean() > 0.9:
            return v
    try:
        from rdkit.Contrib.NP_Score import npscorer  # noqa: F401
    except Exception as e:
        raise SystemExit(f"nps needs RDKit's NP_Score (rdkit.Contrib.NP_Score), not in this environment: {e!r}")
    smi = st.smiles.to_numpy(dtype=object)
    chunks = [smi[i:i + 2000] for i in range(0, len(smi), 2000)]
    t0 = time.time()
    if procs > 1 and len(chunks) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(procs, len(chunks))) as pool:
            parts = pool.map(_np_score_chunk, chunks)
    else:
        parts = [_np_score_chunk(c) for c in chunks]
    v = np.full(n, np.nan)
    v[st.sid.values.astype(np.int64)] = np.concatenate(parts)
    log(f"nps: NP-likeness score of {len(smi):,} training structures in {time.time() - t0:.0f}s ({100 * np.isfinite(v).mean():.1f}% scored)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npy")       # two trainings may start together
    np.save(tmp, v)
    os.replace(tmp, cache)
    return v


def supcon_loss(emb, kid, tau: float = 0.1):
    """Supervised contrastive loss on embeddings (n, d): for every sample that has another sample of the same key in the
    batch, minus the mean log-probability of those among all the other samples (cosine similarity / tau).
    Returns (loss, number of samples with a positive); the loss is a zero that carries no gradient when there is none."""
    import torch
    import torch.nn.functional as F

    e = F.normalize(emb.float(), dim=1)
    n = len(e)
    eye = torch.eye(n, dtype=torch.bool, device=e.device)
    pos = (kid[:, None] == kid[None]) & ~eye
    has = pos.any(1)
    if not bool(has.any()):
        return e.sum() * 0.0, 0
    sim = (e @ e.T / tau).masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    per = -(logp * pos).sum(1)[has] / pos.sum(1)[has]
    return per.mean(), int(has.sum())


class Batches:
    """Iterable of training batches, built in worker processes from Ahmed's traindata.Data (CPU).

    With the `con` variant (opts["pairs"] > 0) a batch is npair pairs (anchor, partner, anchor, partner, ...) followed by
    single samples: B - npair distinct draws in all, each pair two spectra of one structure."""

    def __init__(self, D, opts, B, sample_p=None, group_p=None, bank_n=None, instr=None):
        self.D, self.o, self.B = D, opts, B
        self.sample_p, self.group_p, self.bank_n, self.instr = sample_p, group_p, bank_n, instr
        self.npair = int(B * float(opts.get("pairs") or 0)) if opts.get("contrast") else 0
        assert 0 <= 2 * self.npair <= B

    def __iter__(self):
        import torch

        wi = torch.utils.data.get_worker_info()
        D = self.D
        D.rng = np.random.default_rng(self.o["seed"] * 1009 + (wi.id if wi else 0) + int(time.time()) % 997)
        rng = D.rng
        W = int(self.o.get("bucket") or 1)
        while True:
            ids = np.concatenate([self.sample(rng) for _ in range(W)]) if W > 1 else self.sample(rng)
            items = [self.item(int(i), rng) for i in ids]
            if W == 1:
                yield self.batch(ids, items, rng)
                continue
            lens = np.array([len(x["mz"]) for x in items])
            if self.npair:                               # pairs stay together: sorted by the longer of the two, singles apart
                B, n2 = self.B, 2 * self.npair
                P = np.concatenate([np.arange(w * B, w * B + n2, 2) for w in range(W)])
                S = np.concatenate([np.arange(w * B + n2, (w + 1) * B) for w in range(W)])
                P = P[np.argsort(np.maximum(lens[P], lens[P + 1]), kind="stable")]
                S = S[np.argsort(lens[S], kind="stable")]
                cuts = []
                for j in range(W):
                    pj = P[j * self.npair:(j + 1) * self.npair]
                    cuts.append(np.concatenate([np.stack([pj, pj + 1], 1).reshape(-1), S[j * (B - n2):(j + 1) * (B - n2)]]))
            else:
                order = np.argsort(lens, kind="stable")                           # a batch is padded to its longest item
                cuts = [order[k:k + self.B] for k in range(0, len(order), self.B)]
            for j in rng.permutation(len(cuts)):
                yield self.batch(ids[cuts[j]], [items[k] for k in cuts[j]], rng)

    def batch(self, ids, items, rng):
        from casmi import fpnet

        D = self.D
        inp = fpnet.collate(items, "cpu")
        pos = D.sid2pid[D.sid[ids]]
        negs = D.negatives(pos) if self.o["K"] == D.K else self.negatives(pos, self.o["K"], rng)
        pcn = None
        if self.o.get("pc_decoys"):                     # (bank row, n decoys) per sample; -1: none
            row = self.bank_n[0][pos]
            pcn = np.stack([row, np.where(row >= 0, self.bank_n[1][np.maximum(row, 0)], 0)], 1)
        extra = {}
        if self.o.get("multi"):
            extra.update(fpnet.collate_pk(items))
        if self.instr is not None:
            extra["instr"] = self.instr[ids]
            extra["lib"] = D.lib[ids].astype(np.int64) if self.o.get("meta") else np.zeros(len(ids), np.int64)
        return inp, pos, negs, pcn, extra

    def sample(self, rng):
        if not self.npair:
            return self.draw(rng, self.B)
        ids = rng.permutation(self.draw(rng, self.B - self.npair))        # distinct draws: npair anchors, the rest singles
        a = ids[:self.npair]
        p = np.array([self.partner(int(i), rng) for i in a])
        return np.concatenate([np.stack([a, p], 1).reshape(-1), ids[self.npair:]])

    def partner(self, i, rng):
        """Another spectrum of i's structure, either polarity; i itself when it is the only one (two augmented views)."""
        D = self.D
        s = int(D.sid[i])
        mem = [D.grp_order[D.gs[g]:D.ge[g]] for g in (D.key2g.get(2 * s), D.key2g.get(2 * s + 1)) if g is not None]
        mem = np.concatenate(mem) if mem else np.array([i])
        if len(mem) <= 1:
            return i
        j = int(mem[rng.integers(len(mem))])
        return j if j != i else int(mem[(int(np.flatnonzero(mem == i)[0]) + 1 + rng.integers(len(mem) - 1)) % len(mem)])

    def draw(self, rng, B):
        D = self.D
        h = B // 2
        if self.sample_p is None:
            a = rng.choice(D.tr, size=h, replace=False)
        else:
            a = D.tr[np.minimum(np.searchsorted(self.sample_p, rng.random(h)), len(D.tr) - 1)]
        if self.group_p is None:
            gs = rng.choice(D.tr_groups, size=B - h, replace=False)
        else:
            gs = D.tr_groups[np.minimum(np.searchsorted(self.group_p, rng.random(B - h)), len(D.tr_groups) - 1)]
        b = np.array([rng.choice(D.grp_order[D.gs[g]:D.ge[g]]) for g in gs])
        return np.concatenate([a, b])

    def negatives(self, pos, K, rng):
        D = self.D
        m = D.pmass[pos]
        tol = m * D.ppm * 1e-6
        lo = np.searchsorted(D.pmass, m - tol, "left")
        hi = np.searchsorted(D.pmass, m + tol, "right")
        out = np.empty((len(pos), K), np.int64)
        for r in range(len(pos)):
            n = hi[r] - lo[r]
            if n <= 1:
                out[r] = rng.integers(0, len(D.pmass), K)
            else:
                c = rng.integers(lo[r], hi[r], K)
                if n < 8:
                    c[K // 2:] = rng.integers(0, len(D.pmass), K - K // 2)
                out[r] = c
        return out

    def item_multi(self, i, rng):
        """The sample's spectrum alone or with 1-5 others of its structure and polarity, each augmented as D.item
        augments one (peaks dropped, intensity and m/z jitter, the energy hidden 1 time in 10), then one sequence."""
        from casmi import fpnet

        D = self.D
        idxs = [i]
        if rng.random() < self.o.get("multi_p", 0.7):
            g = D.key2g[int(D.sid[i]) * 2 + int(D.mode[i] > 0)]
            mem = D.grp_order[D.gs[g]:D.ge[g]]
            if len(mem) > 1:
                pick = rng.choice(mem, size=int(rng.integers(2, min(fpnet.MAX_SPEC, len(mem)) + 1)), replace=False)
                if i not in pick:
                    pick[0] = i
                idxs = [int(j) for j in pick]
        specs = []
        for j in idxs:
            mz = D.mz[D.off[j]:D.off[j + 1]].astype(np.float64)
            it = D.it[D.off[j]:D.off[j + 1]].astype(np.float64)
            if len(mz) > 4:
                keep = rng.random(len(mz)) > rng.uniform(0.0, 0.3)
                if keep.sum() >= 3:
                    mz, it = mz[keep], it[keep]
            it = it * np.exp(rng.normal(0.0, 0.3, size=len(it)))
            mz = mz * (1.0 + rng.normal(0.0, 4e-6, size=len(mz)))
            ce = float(D.ce[j])
            if not np.isnan(ce) and rng.random() < 0.1:
                ce = float("nan")
            specs.append({"mz": mz, "it": it, "prec": float(D.prec[j]), "adduct_ix": int(D.adduct[j]), "ce": ce, "n": max(1, int(D.ce_n[j]))})
        return fpnet.multi_item(specs, float(D.mode[i]))

    def item(self, i, rng):
        D, o = self.D, self.o
        if o.get("multi"):
            return self.item_multi(i, rng)
        x = D.item(i, o["merge_p"], aug=True)
        if not o.get("aug2"):
            return x
        mz, it, prec = x["mz"], x["it"], x["prec"]
        if rng.random() < 0.3 and len(mz):            # chimeric contamination from another spectrum
            j = int(rng.choice(D.tr))
            y = D.item(j, 0.0, aug=False)
            keep = y["mz"] < prec
            k = max(1, int(len(mz) * rng.uniform(0.05, 0.2)))
            sel = rng.permutation(np.flatnonzero(keep))[:k]
            mz = np.concatenate([mz, y["mz"][sel]])
            it = np.concatenate([it, y["it"][sel] * rng.uniform(0.1, 0.5)])
        n_noise = int(rng.poisson(15))                 # timsTOF-like low-intensity noise peaks
        if n_noise:
            mz = np.concatenate([mz, rng.uniform(50.0, max(60.0, prec), n_noise).astype(np.float32)])
            it = np.concatenate([it, np.sqrt(rng.uniform(1e-3, 2e-2, n_noise)).astype(np.float32)])
        if rng.random() < 0.2:                         # precursor peak absent
            keep = np.abs(mz - prec) > 0.02
            mz, it = mz[keep], it[keep]
        if rng.random() < 0.3 and len(mz) > 20:        # random top-k truncation
            k = int(rng.integers(20, len(mz) + 1))
            sel = np.argsort(-it)[:k]
            mz, it = mz[sel], it[sel]
        from casmi import fpnet

        if len(mz) > fpnet.MAX_PEAKS:
            sel = np.argsort(-it)[:fpnet.MAX_PEAKS]
            mz, it = mz[sel], it[sel]
        o_ = np.argsort(mz)
        x["mz"], x["it"] = mz[o_].astype(np.float32), it[o_].astype(np.float32)
        return x


def setup_work(work: Path, shared: Path, pool: Path, train: Path, exclude_iks: set, fold=None) -> dict:
    """work/work: the shared spectrum cache and pool files linked; split.parquet = excluded
    structures (fold 'np') plus, for fold models, the structures of that fold."""
    w = work / "work"
    w.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)
    for f in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "train_structs.parquet"):
        if not (w / f).exists():
            (w / f).symlink_to((pool / f).resolve())
    if not (shared / "spec_meta.parquet").exists():
        cwd = os.getcwd()
        (shared / "work").mkdir(exist_ok=True)
        for f in ("train_structs.parquet",):
            if not (shared / "work" / f).exists():
                (shared / "work" / f).symlink_to((pool / f).resolve())
        os.chdir(shared)
        from casmi import build

        build.build_spec_cache(str(train), "work")
        os.chdir(cwd)
        for f in ("spec_meta.parquet", "spec_off.npy", "spec_mz.npy", "spec_it.npy"):
            (shared / "work" / f).replace(shared / f)
    for f in ("spec_meta.parquet", "spec_off.npy", "spec_mz.npy", "spec_it.npy"):
        if not (w / f).exists():
            (w / f).symlink_to(shared / f)
    st = pd.read_parquet(w / "train_structs.parquet", columns=["inchikey14", "sid", "key"])
    held = np.array(st.inchikey14.astype(str).isin(exclude_iks))
    if fold is not None:
        k, n = fold
        held |= np.array([zlib.crc32(str(x).encode()) % n == k for x in st.key])
    pd.DataFrame({"sid": st.sid[held].astype(np.int64), "fold": "np"}).to_parquet(w / "split.parquet", index=False)
    return {"held_structures": int(held.sum())}


def exclude_iks(splits, assignment) -> set:
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv")
    a = pd.read_parquet(assignment, columns=["inchikey14", "metric_key"])
    return set(ev.inchikey14.astype(str)) | set(a.loc[a.metric_key.isin(set(ev.metric_key)), "inchikey14"].astype(str))


def splitk_held(splits, assignment, k: int, val: int) -> tuple[set, dict]:
    """InChIKey14s a splitK model must not train on: fold k (k >= 0), the holdout (fold -1) and the
    evaluation molecules of fold `val` (its inner validation)."""
    a = pd.read_parquet(assignment, columns=["inchikey14", "metric_key", "fold"])
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv")
    keys = set(a.loc[(a.fold == -1) | ((a.fold == k) if k >= 0 else False), "metric_key"])
    keys |= set(ev.loc[ev.fold == -1, "metric_key"]) | set(ev.loc[ev.fold == val, "metric_key"])
    if k >= 0:
        keys |= set(ev.loc[ev.fold == k, "metric_key"])
    iks = set(a.loc[a.metric_key.isin(keys), "inchikey14"].astype(str))
    iks |= set(ev.loc[ev.metric_key.isin(keys), "inchikey14"].astype(str))
    return iks, {"fold": k, "val_fold": val, "held_metric_keys": len(keys), "held_inchikey14": len(iks)}


def write_predictions(bench, models, path) -> dict:
    """Fingerprint logits (float16, averaged over models and polarity groups) of the bench's
    molecules, and where each one's answer ranks in its PubChem window: <path>.npz and <path>.csv."""
    from casmi import fpnet

    zs = bench.logits(models)
    nb = bench.D.nbits
    L = np.full((len(zs), nb), np.nan, np.float16)
    ranks, ncand = [], []
    for j, z in enumerate(zs):
        if z is None:
            ranks.append(-1)
            ncand.append(0)
            continue
        L[j] = z.cpu().numpy().astype(np.float16)
        r0 = bench.idx[j]
        f = fpnet.unpack_gpu(bench.fp[bench.off[r0]:bench.off[r0 + 1]].to(bench.dev), nb)
        s = f @ z
        ranks.append(int((s > s[0]).sum().item()) + 1)
        ncand.append(len(s))
    m = bench.meta.copy()
    m["rank"] = ranks
    m["window"] = ncand
    m["mrr25"] = [1.0 / r if 0 < r <= 25 else 0.0 for r in ranks]
    np.savez_compressed(f"{path}.npz", logits=L)        # path keeps its own dots (fold0.oof -> fold0.oof.npz)
    m.to_csv(f"{path}.csv", index=False)
    ok = m[m["rank"] > 0]
    return {r: round(float(g.mrr25.mean()), 4) for r, g in ok.groupby("role")} | {"n": len(ok)}


def _cpu_slice() -> None:
    """Two trainings share a node: CASMI_CPU_SLICE=i/n pins this one (and its loader workers) to
    the i-th of n equal parts of the job's cores, so neither starves the other."""
    import torch

    sl = os.environ.get("CASMI_CPU_SLICE")
    if sl and hasattr(os, "sched_setaffinity"):
        i, n = (int(x) for x in sl.split("/"))
        cpus = sorted(os.sched_getaffinity(0))
        part = cpus[i * len(cpus) // n:(i + 1) * len(cpus) // n] or cpus
        os.sched_setaffinity(0, part)
    torch.set_num_threads(max(2, len(os.sched_getaffinity(0)) // 4) if hasattr(os, "sched_getaffinity") else 4)


class Bench:
    """The PubChem-channel task on the evaluation molecules (see the module docstring)."""

    def __init__(self, data_dir, D, dev, max_spectra: int = 6, folds=None):
        import torch

        d = Path(data_dir)
        meta = pd.read_csv(d / "bench_meta.csv")
        keep = (meta.fold >= 0) if folds is None else meta.fold.isin(list(folds))   # the holdout stays sealed
        self.idx = np.flatnonzero(keep.values)               # rows of bench_off / bench_fp
        self.meta = meta[keep.values].reset_index(drop=True)
        self.off = np.load(d / "bench_off.npy")
        # The full K3 candidate table takes several GiB. Keep it on the host;
        # each query only needs its own candidate window on the GPU.
        self.fp = torch.from_numpy(np.load(d / "bench_fp.npy", mmap_mode="c"))
        self.dev, self.D = dev, D
        self.tokens = None                          # (instrument, library) per spectrum, None each: the models' test tokens
        lib_q = {"gold": 9, "silver": 0}            # build.LIBS: enveda-np-examples 9, enveda-180 0
        by_sid = pd.Series(np.arange(len(D.sid))).groupby(D.sid).indices
        self.queries = []
        for sid, role in zip(self.meta.sid, self.meta.role):
            ids = [int(i) for i in by_sid.get(int(sid), []) if role not in lib_q or D.lib[i] == lib_q[role]][:max_spectra]   # K3's bronze: any library
            groups = {}
            for i in ids:
                groups.setdefault(int(D.mode[i] > 0), []).append(i)
            self.queries.append(list(groups.values()))

    def logits(self, models, extra_fn=None):
        """Averaged (over models and polarity groups) logits per molecule; None if no spectra."""
        import torch
        from casmi import fpnet
        from casmi.spectra import merge_spectra

        D = self.D
        multi = [bool(getattr(m, "ext", {}).get("multi")) for m in models]
        assert all(multi) or not any(multi), "multi-spectrum models and merged-spectrum models cannot be averaged in one call"
        out = []
        for groups in self.queries:
            if not groups:
                out.append(None)
                continue
            items = []
            for idxs in groups:
                i = idxs[0]
                if multi[0]:                        # every spectrum of the group in one sequence
                    items.append(fpnet.multi_item([{"mz": D.mz[D.off[j]:D.off[j + 1]], "it": D.it[D.off[j]:D.off[j + 1]],
                                                    "prec": float(D.prec[j]), "adduct_ix": int(D.adduct[j]), "ce": float(D.ce[j]),
                                                    "n": max(1, int(D.ce_n[j]))} for j in idxs], float(D.mode[i])))
                    continue
                if len(idxs) == 1:
                    mz, it = D.mz[D.off[i]:D.off[i + 1]], D.it[D.off[i]:D.off[i + 1]]
                    ce = D.ce[i]
                    nm = max(1, D.ce_n[i])
                else:
                    mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                    ces = D.ce[idxs]
                    ces = ces[~np.isnan(ces)]
                    ce = ces.mean() if len(ces) else np.nan
                    nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
                items.append({"mz": pm, "it": pi, "prec": float(D.prec[i]), "adduct_ix": int(D.adduct[i]),
                              "ce": 0.0 if np.isnan(ce) else float(ce), "ce_known": 0.0 if np.isnan(ce) else 1.0,
                              "n_merged": min(nm, 8), "mode": float(D.mode[i])})
            inp = fpnet.collate(items, self.dev)
            kw = {}
            if multi[0]:
                kw = {k_: torch.as_tensor(v, device=self.dev) for k_, v in fpnet.collate_pk(items).items()}
            tokens = getattr(self, "tokens", None)      # the spectra's own instrument / library instead of the test's
            if tokens is not None:
                first = [idxs[0] for idxs in groups]
                for k_, arr in zip(("instr", "lib"), tokens):
                    if arr is not None:
                        kw[k_] = torch.as_tensor(np.asarray(arr)[first].astype(np.int64), device=self.dev)
            with torch.no_grad(), torch.autocast(self.dev if self.dev != "cpu" else "cpu", dtype=torch.bfloat16,
                                                 enabled=self.dev != "cpu"):
                z = torch.stack([(m(*inp, **kw) if kw and (multi[0] or getattr(m, "ext", {}).get("n_instr")) else m(*inp))[0].float()
                                 for m in models]).mean(0).mean(0)
            out.append(z)
        return out

    def score(self, models, roles=("silver", "gold"), calib=None) -> dict:

        from casmi import fpnet

        zs = self.logits(models)
        res = {}
        rr = {r: [] for r in roles}
        rec = {r: [] for r in roles}
        nb = self.D.nbits
        for j, (z, role) in enumerate(zip(zs, self.meta.role)):
            if role not in rr or z is None:
                continue
            if calib is not None:
                z = calib[0] * z + calib[1]
            r0 = self.idx[j]
            fp = fpnet.unpack_gpu(self.fp[self.off[r0]:self.off[r0 + 1]].to(self.dev), nb)
            s = fp @ z
            rank = int((s > s[0]).sum().item()) + 1
            rr[role].append(1.0 / rank if rank <= 25 else 0.0)
            rec[role].append(float(rank <= 25))
        for r in roles:
            if rr[r]:
                res[r] = {"mrr25": round(float(np.mean(rr[r])), 4), "recall25": round(float(np.mean(rec[r])), 4), "n": len(rr[r])}
        return res


def calibrate(models, bench, D, dev, steps=300, lam=1.0) -> tuple:
    """Per-bit a, b with z' = a*z + b fitted by BCE on gold queries' true fingerprints (L2 toward
    a=1, b=0); returns (a, b) tensors."""
    import torch
    import torch.nn.functional as F
    from casmi import fpnet

    zs = bench.logits(models)
    Z, Y = [], []
    for j, (z, role) in enumerate(zip(zs, bench.meta.role)):
        if role == "gold" and z is not None:
            Z.append(z)
            r0 = bench.idx[j]
            Y.append(fpnet.unpack_gpu(bench.fp[bench.off[r0]:bench.off[r0] + 1].to(dev), D.nbits)[0])
    Z, Y = torch.stack(Z), torch.stack(Y)
    a = torch.ones(D.nbits, device=dev, requires_grad=True)
    b = torch.zeros(D.nbits, device=dev, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=0.05)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(a * Z + b, Y, reduction="sum") / len(Z) \
            + lam * (((a - 1) ** 2).sum() + (b ** 2).sum()) / D.nbits * 10
        opt.zero_grad()
        loss.backward()
        opt.step()
    log(f"calibration on {len(Z)} gold molecules: a mean {a.mean().item():.3f} sd {a.std().item():.3f}, b mean {b.mean().item():.3f}")
    return a.detach(), b.detach()


def fold_calibration(model, a, b):
    """z' = a*z + b inside the last Linear of the fingerprint head (the checkpoint keeps its format)."""
    import torch

    lin = model.head[-1]
    with torch.no_grad():
        lin.weight.mul_(a[:, None].to(lin.weight.dtype))
        lin.bias.mul_(a.to(lin.bias.dtype)).add_(b.to(lin.bias.dtype))
    return model


def train(a) -> dict:
    import torch
    import torch.nn.functional as F

    o = {"K": 63, "merge_p": 0.3, "seed": a.seed}
    for v in a.variant.split(".")[0].split("+"):          # dec+rare: several variants in one training
        if v == "npw":
            raise SystemExit("npw read an empty column (every weight was 1, 25 Nov): the working variant is nps (or nps2)")
        o.update(VARIANTS[v])
    code_dir = Path(a.code).resolve()
    sys.path.insert(0, str(code_dir))
    work = Path(a.work).resolve()
    _cpu_slice()
    sk = None if o.get("full") else a.splitk_fold
    if sk is not None:                                     # splitK: fold k out, holdout out, fold v validates
        vf = a.val_fold if a.val_fold is not None else ((sk + 1) % 5 if sk >= 0 else 0)
        held, hinfo = splitk_held(a.splits, a.assignment, sk, vf)
        cf = _crc_fold(a)                                  # --crc-fold k/n: one n-th of all the structures held out as well
        info = {**hinfo, **setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), held, cf)}
        if cf:
            info["crc_fold"] = f"{cf[0]}/{cf[1]}"
        o["select"] = True
    elif o.get("full"):
        assert not o.get("folds") and not o.get("select"), "all: no fold and no checkpoint choice (nothing is held out to choose with)"
        info = {"full": True, **setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), set(), (0, 2000))}
    else:
        fold = (int(a.variant.split(".")[1]), o["folds"]) if o.get("folds") else None
        info = setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), exclude_iks(a.splits, a.assignment), fold)
    log(f"variant {a.variant} options {o} {info}")
    shared_dir = Path(a.shared).resolve()                  # before the chdir: a relative --shared means the caller's folder
    os.chdir(work)
    from casmi import fpnet, traindata

    # CPU data first (workers fork before CUDA starts), then the GPU copies
    D = traindata.Data("cpu", K=o["K"], ppm=10.0, seed=a.seed, holdout_folds=("np",))
    sm = pd.read_parquet("work/spec_meta.parquet", columns=["instr"]) if o.get("meta") or o.get("inst") or o.get("reweight") else None
    instr = sm.instr.values.astype(np.int64) if sm is not None else None
    sample_p = group_p = None
    pm = pd.read_parquet("work/pool_meta.parquet", columns=["np_likeness"])
    if o.get("reweight"):
        npl = pm.np_likeness.fillna(0).values[np.maximum(D.sid2pid, 0)]
        n_spec = np.bincount(D.sid, minlength=D.sid.max() + 1)
        w = (np.where(instr[D.tr] == 0, 3.0, 1.0) * np.where(npl[D.sid[D.tr]] > 0, 2.0, 1.0)
             / np.sqrt(np.minimum(n_spec[D.sid[D.tr]], 400)))
        sample_p = np.cumsum(w) / w.sum()
        gsid = (D.gk // 2).astype(np.int64)[D.tr_groups]
        wg = np.where(npl[gsid] > 0, 2.0, 1.0)
        group_p = np.cumsum(wg) / wg.sum()
    if o.get("np_weight"):
        assert not o.get("reweight"), "nps and wt both set the sampling weights: one of the two"
        raw = train_np_scores(Path("work/train_structs.parquet"), shared_dir / "train_np_score.npy",
                              max(1, min(int(a.workers), 16)))                      # per training structure (sid)
        s_tr, s_gr = D.sid[D.tr], (D.gk // 2).astype(np.int64)[D.tr_groups]
        assert len(raw) > max(int(s_tr.max()), int(s_gr.max())), (len(raw), int(s_tr.max()))
        used = raw[np.unique(s_gr)]
        assert np.isfinite(used).mean() > 0.9, f"nps: only {100 * np.isfinite(used).mean():.1f}% of the training structures have a score"
        f = np_weights(raw, o["np_weight"])
        w, wg = f[s_tr], f[s_gr]
        assert np.ptp(wg) > 0 and np.ptp(w) > 0, "nps: every sampling weight is the same (the variant would do nothing)"
        sample_p, group_p = np.cumsum(w) / w.sum(), np.cumsum(wg) / wg.sum()
        isnp = np.nan_to_num(raw, nan=0.0) > 0
        q = np.nanquantile(used, [0.05, 0.25, 0.5, 0.75, 0.95])
        log(f"nps ({o['np_weight']}): NP score of the training structures, quantiles 5/25/50/75/95%: {np.round(q, 2).tolist()}; weights "
            f"{f[np.unique(s_gr)].min():.2f} to {f[np.unique(s_gr)].max():.2f}; structures with score > 0 are "
            f"{100 * w[isnp[s_tr]].sum() / w.sum():.1f}% of the spectrum half (unweighted {100 * isnp[s_tr].mean():.1f}%) "
            f"and {100 * wg[isnp[s_gr]].sum() / wg.sum():.1f}% of the structure half (unweighted {100 * isnp[s_gr].mean():.1f}%)")
    bank_n = None
    if o.get("pc_decoys"):
        bank_n = (np.load(Path(a.data) / "bank_row.npy"), np.load(Path(a.data) / "bank_n.npy"))
    batches = Batches(D, o, a.batch, sample_p, group_p, bank_n, instr if o.get("meta") or o.get("inst") else None)
    if o.get("contrast"):
        assert not o.get("multi"), "con pairs single-spectrum items: not with multi"
        log(f"con: {batches.npair} pairs + {a.batch - 2 * batches.npair} single samples per batch, weight {o['contrast']}, temperature {o.get('tau', 0.1)}")

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iter(batches)

    loader = torch.utils.data.DataLoader(Stream(), batch_size=None, num_workers=a.workers, prefetch_factor=4,
                                         persistent_workers=True, pin_memory=True,
                                         multiprocessing_context="fork",
                                         worker_init_fn=lambda _: torch.set_num_threads(1))
    it_ = iter(loader)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(int(o["seed"]))
    PFP = D.PFP.to(dev)
    elem = D.elem.to(dev)
    bank = torch.from_numpy(np.load(Path(a.data) / "bank_fp.npy", mmap_mode="r")[:]).to(dev) if o.get("pc_decoys") else None
    keyid = torch.from_numpy(pd.factorize(pd.read_parquet("work/pool_meta.parquet", columns=["key"]).key)[0]).to(dev)
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)
    ext = {}
    if o.get("mz"):
        ext.update(mz_lo=-4.0, ecm=True)
    if o.get("inst"):
        ext.update(n_instr=6, n_lib=1, test_instr=0, test_lib=0)
    if o.get("meta"):
        ext.update(mz_lo=-4.0, ecm=True, n_instr=6, n_lib=11, test_instr=0, test_lib=0)
    if o.get("multi"):
        assert not o.get("aug2"), "the aug variant builds one merged spectrum: not with multi"
        ext["multi"] = int(fpnet.MAX_SPEC)
    if o.get("mdiff"):
        ext["mdiff"] = 1
    if o.get("aux"):
        ext["n_aux"] = 2 + len(NP_SMARTS)
        tr_pids = np.unique(D.sid2pid[D.sid[D.tr]])
        tr_pids = tr_pids[tr_pids >= 0]
        cache = Path(a.data) / "aux_targets.npy"
        if not cache.exists():
            np.save(cache, aux_targets(code_dir, a.pool, tr_pids, a.workers))
        AUX = torch.from_numpy(np.load(cache)).to(dev)
    model = fpnet.FPNet(ref["nbits"], d=a.d or ref["d"], layers=a.layers or ref["layers"], heads=ref.get("heads", 8), ext=ext).to(dev)
    if o.get("rare"):                                                  # bit frequency over training structures
        pf_all = np.load("work/pool_fp.npy", mmap_mode="r")
        pids = np.unique(D.sid2pid[D.sid2pid >= 0])
        acc = np.zeros(D.nbits)
        for i in range(0, len(pids), 20000):
            acc += np.unpackbits(pf_all[pids[i:i + 20000]], axis=1)[:, :D.nbits].sum(0)
        freq = torch.from_numpy(acc / len(pids)).float().to(dev)
        bit_w = (freq + 1e-4).pow(-0.5)
        bit_w = (bit_w / bit_w.mean()).clamp(0.2, 5.0)
    if sk is not None:
        bench = Bench(a.data, D, dev, folds=[vf])                       # inner validation: picks the checkpoint
        oof = Bench(a.data, D, dev, folds=[sk]) if sk >= 0 else None    # out of fold: reported, never used to choose
    elif o.get("full"):
        bench, oof = Bench(a.data, D, dev, folds=[0]), None             # a monitor only: these molecules are in the training set
    else:
        bench, oof = Bench(a.data, D, dev), None
    curve = []
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98),
                            fused=dev == "cuda")
    budget = a.minutes * 60.0
    warm = 1500
    t0 = time.time()
    step, last, last_eval, hist = 0, t0, t0, []
    t_wait = t_comp = 0.0
    best = (-1.0, None, 0)
    oom = 0
    # The batch can go through the model in `split` parts whose gradients are summed before the one optimizer step:
    # every term of the loss is a mean over samples, so the step is the one of the whole batch, with 1/split of the
    # memory. An out-of-memory doubles it (up to 8) and the same batch is tried again; E1FP_SPLIT sets the start.
    # A part never holds more tokens than a whole batch of merged spectra does (batch x 161): the long sequences of
    # `multi` then use the memory, and run at the speed per token, of the plain model.
    split = max(1, int(os.environ.get("E1FP_SPLIT", "1")))
    tok_budget = a.batch * (int(getattr(fpnet, "MAX_PEAKS", 160)) + 1)
    pair_budget = tok_budget * (int(getattr(fpnet, "MAX_PEAKS", 160)) + 1) if o.get("mdiff") else 0    # mdiff: memory goes with rows x tokens^2
    n_tok = n_parts = 0
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model.train()

    def part_loss(inp, pos, negs, pcn, extra, sl):
        inp = tuple(x[sl].to(dev, non_blocking=True) for x in inp)
        pos = pos[sl]
        pos_t = torch.as_tensor(pos, device=dev)
        cand = torch.as_tensor(np.concatenate([pos[:, None], negs[sl]], 1), device=dev)
        kw = {k: torch.as_tensor(v[sl], device=dev) for k, v in extra.items()}
        with torch.autocast(dev, dtype=dtype, enabled=dev == "cuda"):
            if o.get("contrast"):
                z, el_pred, emb = model(*inp, return_emb=True, **kw)
            else:
                z, el_pred = model(*inp, **kw)
        z = z.float()
        fp = fpnet.unpack_gpu(PFP[cand], D.nbits)
        scores = torch.einsum("bkn,bn->bk", fp, z)
        same = keyid[cand[:, 1:]] == keyid[pos_t][:, None]            # decoys sharing the answer's key
        scores[:, 1:] = scores[:, 1:].masked_fill(same, -1e4)
        if pcn is not None:                                            # PubChem decoys of the same window
            pcn_t = torch.as_tensor(pcn[sl], device=dev)
            nb_ = bank.shape[1]
            ok = torch.arange(nb_, device=dev)[None] < pcn_t[:, 1:2]
            pf = fpnet.unpack_gpu(bank[pcn_t[:, 0].clamp(min=0)], D.nbits)  # (B, bank_n, nbits)
            ps = torch.einsum("bkn,bn->bk", pf, z).masked_fill(~ok, -1e4)
            scores = torch.cat([scores, ps], 1)
        l_rank = F.cross_entropy(scores, torch.zeros(len(pos), dtype=torch.long, device=dev))
        y = fp[:, 0]
        if o.get("rare"):
            p = torch.sigmoid(z)
            pt = torch.where(y > 0, p, 1 - p)
            bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") * (1 - pt).pow(1.5)
            bce = (bce * torch.where(y > 0, bit_w, torch.ones_like(bit_w))).mean() * 4.0
        else:
            bce = F.binary_cross_entropy_with_logits(z, y)
        loss = l_rank + a.bit_w * bce + 0.1 * F.mse_loss(el_pred.float(), elem[pos_t])
        if o.get("aux"):
            tgt = AUX[pos_t]
            pa = model.aux.float()
            ok = ~torch.isnan(tgt[:, 0])
            if ok.any():
                t_, p_ = tgt[ok], pa[ok]
                loss = loss + 0.2 * (F.mse_loss(p_[:, :2], t_[:, :2]) + F.binary_cross_entropy_with_logits(p_[:, 2:], t_[:, 2:]))
        l_con = torch.zeros((), device=dev)
        if o.get("contrast"):                                          # spectra of one structure: the same embedding
            l_con, _ = supcon_loss(emb, keyid[pos_t], float(o.get("tau", 0.1)))
            loss = loss + float(o["contrast"]) * l_con
        return loss, l_rank.detach(), bce.detach(), l_con.detach()

    batch = None
    while time.time() - t0 < budget:
        ta = time.time()
        if batch is None:
            batch = next(it_)
        tb = time.time()
        frac = (tb - t0) / budget
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        failed = False
        try:
            opt.zero_grad(set_to_none=True)
            n_b = len(batch[1])
            width = int(batch[0][0].shape[1]) + 1
            parts = min(n_b, split * max(1, -(-(n_b * width) // tok_budget), -(-(n_b * width * width) // pair_budget) if pair_budget else 1))
            size = -(-n_b // parts)
            l_rank = bce = l_con = 0.0
            for i in range(0, n_b, size):
                sl = slice(i, min(n_b, i + size))
                w = (sl.stop - sl.start) / n_b
                loss, lr_, bc_, lc_ = part_loss(*batch, sl)
                (loss * w).backward()
                l_rank, bce, l_con = l_rank + lr_ * w, bce + bc_ * w, l_con + lc_ * w
                del loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        except torch.OutOfMemoryError:
            failed = True
        if failed:                                                     # outside the handler: the failed step's tensors are released
            oom += 1
            opt.zero_grad(set_to_none=True)
            l_rank = bce = l_con = None
            gc.collect()
            torch.cuda.empty_cache()
            if split < 8:                                              # the same batch again, in smaller parts
                split *= 2
                log(f"out of GPU memory at step {step:,}: from now on a batch goes through the model in {split} parts "
                    f"(gradients summed, the step is the same)")
                continue
            batch = None                                               # already in 8 parts: another process on the same GPU; skip the batch, not the run
            if oom in (4, 10, 100) or oom % 1000 == 0:
                log(f"out of GPU memory at step {step:,} with the batch in {split} parts ({oom} failures so far): is another process on this GPU?")
            if oom > 5000:
                raise RuntimeError(f"out of GPU memory {oom} times")
            time.sleep(1.0)
            continue
        batch = None
        n_tok += width
        n_parts += parts
        step += 1
        if step % 25 == 0:                                             # .item() syncs: not every step
            hist.append((l_rank.item(), bce.item(), l_con.item()))
        t_wait += tb - ta
        t_comp += time.time() - tb
        if time.time() - last > 600:
            r, bb, cc = np.mean(hist[-20:], axis=0) if hist else (0.0, 0.0, 0.0)
            el = time.time() - t0
            log(f"step {step:,} {el/60:.0f} min lr {lr:.2e} rank {r:.3f} bit {bb:.4f}{f' con {cc:.3f}' if o.get('contrast') else ''} | {step*a.batch/el:.0f} samples/s, "
                f"waiting for data {100*t_wait/(t_wait+t_comp):.0f}%, batches padded to {n_tok/step:.0f} tokens in {n_parts/step:.1f} parts")
            last = time.time()
        if time.time() - last_eval > a.eval_every * 60 or (time.time() - t0 >= budget):
            model.eval()
            s = bench.score([model], roles=("gold", "silver"))
            model.train()
            log(f"step {step:,} {'validation' if sk is not None else 'bench'} {s}")
            if sk is not None:
                v_ = [s[r]["mrr25"] for r in ("gold", "silver") if r in s]
                crit = float(np.mean(v_)) if v_ else -1.0
            else:
                crit = s.get("gold", {}).get("mrr25", -1)
            curve.append({"step": step, "minutes": round((time.time() - t0) / 60, 1), "val": s, "crit": round(crit, 4)})
            if o.get("select") and crit > best[0]:
                best = (crit, copy.deepcopy(model.state_dict()), step)
            last_eval = time.time()
            if dev == "cuda":
                torch.cuda.empty_cache()
    if o.get("select") and best[1] is not None:
        model.load_state_dict(best[1])
        log(f"selected the step {best[2]:,} checkpoint ({'validation' if sk is not None else 'gold'} MRR {best[0]:.4f})")
    model.eval()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"trained_by": "casmi26.fpnet2", "variant": a.variant, "seed": a.seed, "steps": step, "options": o,
            "splitk": info if sk is not None else None}
    fpnet.save_ckpt(str(out), model, step, meta)
    res = {"variant": a.variant, "steps": step, "minutes": round((time.time() - t0) / 60, 1),
           "samples_per_s": round(step * a.batch / (time.time() - t0)), "batch_parts": round(n_parts / max(1, step), 2), "padded_tokens": round(n_tok / max(1, step)),
           "bench": bench.score([model])}
    if sk is not None:
        res.update(splitk=info, val=res.pop("bench"), selected_step=best[2], budget_minutes=a.minutes, curve=curve)
        if oof is not None:
            res["oof"] = oof.score([model])
            res["oof_written"] = write_predictions(oof, [model], out.with_name(out.stem + ".oof"))
        if cf:                                             # the model is saved: a failure here is redone with `oofall`
            try:
                res["oofall"] = write_oof_all([model], D, dev, cf, held, _oofall_path(a, out))
            except Exception as e:                         # noqa: BLE001
                import traceback
                traceback.print_exc()
                res["oofall"] = f"FAILED {e!r}"
    if a.variant == "base":                       # cal: the same model, calibrated
        ca, cb = calibrate([model], bench, D, dev)
        res["cal_bench"] = bench.score([model], calib=(ca, cb))
        cal = fold_calibration(copy.deepcopy(model), ca, cb)
        fpnet.save_ckpt(str(out.with_name(out.stem + "_cal.pt")), cal, step, {**meta, "variant": "cal"})
        res["cal_bench_folded"] = bench.score([cal])
    log(f"done {json.dumps(res)}")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))
    os._exit(0)  # the loader's workers loop forever: leave without waiting for them


def reference(a) -> dict:
    """Bench scores of existing checkpoints (Ahmed's shipped pair, FPNet-1), for comparison."""
    import torch

    sys.path.insert(0, str(Path(a.code).resolve()))
    work = Path(a.work).resolve()
    setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), exclude_iks(a.splits, a.assignment))
    os.chdir(work)
    from casmi import fpnet, traindata

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = traindata.Data("cpu", K=63, ppm=10.0, seed=0, holdout_folds=("np",))
    bench = Bench(a.data, D, dev)
    res = {}
    for name, paths in (x.split("=", 1) for x in a.models):
        ms = [fpnet.load_model(p, dev) for p in paths.split(",")]
        res[name] = bench.score(ms)
        log(f"reference {name}: {res[name]}")
    Path(a.out).write_text(json.dumps(res, indent=1))
    return res


def _crc_fold(a):
    c = getattr(a, "crc_fold", None)
    if not c:
        return None
    k, n = (int(x) for x in str(c).split("/"))
    assert 0 <= k < n, c
    return k, n


def _oofall_path(a, model_path) -> Path:
    d = Path(a.oof_dir) if getattr(a, "oof_dir", None) else Path(model_path).parent
    d.mkdir(parents=True, exist_ok=True)
    return d / (Path(model_path).stem + ".oofall")


def write_oof_all(models, D, dev, cf, held_iks, path, max_spectra: int = 6, chunk: int = 2000) -> dict:
    """Out-of-fold fingerprint logits for EVERY training structure of the crc fold cf = (k, n) the models never saw
    (not only the evaluation molecules): per structure up to max_spectra of its spectra, any library, merged per
    polarity and averaged, as the bench does for a query. <path>.npz (logits float16) and <path>.csv (sid,
    inchikey14, key, spectra), row for row. Structures the split holds out anyway (held_iks) are left out."""
    st = pd.read_parquet("work/train_structs.parquet", columns=["inchikey14", "sid", "key"])
    k, n = cf
    m = np.array([zlib.crc32(str(x).encode()) % n == k for x in st.key]) & ~st.inchikey14.astype(str).isin(held_iks).values
    st = st[m].drop_duplicates("sid").reset_index(drop=True)
    by_sid = pd.Series(np.arange(len(D.sid))).groupby(D.sid).indices
    b = Bench.__new__(Bench)
    b.D, b.dev = D, dev
    queries, nsp = [], []
    for sid in st.sid:
        ids = [int(i) for i in by_sid.get(int(sid), [])]
        nsp.append(len(ids))
        groups = {}
        for i in ids[:max_spectra]:
            groups.setdefault(int(D.mode[i] > 0), []).append(i)
        queries.append(list(groups.values()))
    keep = np.flatnonzero(np.array(nsp) > 0)
    L = np.zeros((len(keep), D.nbits), np.float16)
    t0 = time.time()
    for s in range(0, len(keep), chunk):
        b.queries = [queries[j] for j in keep[s:s + chunk]]
        for r, z in enumerate(b.logits(models)):
            L[s + r] = z.cpu().numpy().astype(np.float16)
        if (s // chunk) % 5 == 0:
            log(f"oofall fold {k}/{n}: {min(s + chunk, len(keep)):,} of {len(keep):,} structures, {(time.time() - t0) / 60:.1f} min")
    out = st.iloc[keep].copy()
    out["spectra"] = np.array(nsp)[keep]
    tmp = f"{path}.tmp.npz"
    np.savez(tmp, logits=L)
    os.replace(tmp, f"{path}.npz")
    out.to_csv(f"{path}.csv", index=False)                 # written last: its presence says the pair is complete
    return {"fold": f"{k}/{n}", "structures": int(len(out)), "no_spectra": int(len(st) - len(out)), "file": f"{path}.npz"}


def oofall(a) -> dict:
    """The out-of-fold logits of a --crc-fold model again, from its saved checkpoint (no training)."""
    import torch

    sys.path.insert(0, str(Path(a.code).resolve()))
    work = Path(a.work).resolve()
    cf = _crc_fold(a)
    assert cf, "--crc-fold k/n is needed"
    held, _ = splitk_held(a.splits, a.assignment, -1, a.val_fold if a.val_fold is not None else 0)
    setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), held, cf)
    os.chdir(work)
    from casmi import fpnet, traindata

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = traindata.Data("cpu", K=63, ppm=10.0, seed=0, holdout_folds=("np",))
    ms = [fpnet.load_model(p, dev) for p in a.models]
    for m_ in ms:
        m_.eval()
    res = write_oof_all(ms, D, dev, cf, held, _oofall_path(a, a.models[0]))
    log(f"oofall {res}")
    return res


def predict(a) -> dict:
    """Averaged logits of several models (e.g. the five fold models) for the evaluation molecules of
    the given splitK folds (-1: the holdout), with each answer's rank in its PubChem window."""
    import torch

    sys.path.insert(0, str(Path(a.code).resolve()))
    work = Path(a.work).resolve()
    setup_work(work, Path(a.shared).resolve(), Path(a.pool), Path(a.train), set())
    os.chdir(work)
    from casmi import fpnet, traindata

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = traindata.Data("cpu", K=63, ppm=10.0, seed=0, holdout_folds=("np",))
    folds = [int(x) for x in a.folds.split(",")]
    bench = Bench(a.data, D, dev, folds=folds)
    ms = [fpnet.load_model(p, dev) for p in a.models]
    tok = [m for m in ms if getattr(m, "ext", {}).get("n_instr")]
    mode = a.tokens
    if mode == "auto":                                     # a model with the instrument token alone is told the instrument
        mode = "instr" if tok and all(int(m.ext.get("n_lib", 0)) == 1 for m in tok) else "test"
    if tok and a.test_lib is not None:
        for m in tok:
            m.ext["test_lib"] = int(a.test_lib)
    if tok and mode in ("true", "instr"):
        instr = pd.read_parquet("work/spec_meta.parquet", columns=["instr"]).instr.values.astype(np.int64)
        bench.tokens = (instr, np.asarray(D.lib).astype(np.int64) if mode == "true" else None)
        q = pd.DataFrame([(r, int(instr[g[0][0]]), int(D.lib[g[0][0]])) for r, g in zip(bench.meta.role, bench.queries) if g],
                         columns=["role", "instr", "lib"])
        log("first spectrum of each molecule, role x instrument x library:\n" + q.value_counts().sort_index().to_string())
    elif tok and mode == "none":
        with torch.no_grad():
            for m in tok:
                m.instr_emb.weight.zero_()
                m.lib_emb.weight.zero_()
    log(f"tokens: {mode}" + (f", library {a.test_lib} for all" if a.test_lib is not None else "") + f" ({len(tok)} of {len(ms)} models have them)")
    res = {"models": a.models, "folds": folds, "tokens": mode, "written": write_predictions(bench, ms, Path(a.out))}
    log(f"predict {res}")
    return res


def package(variant: str, models: list[str], code_dir: str, out: str) -> Path:
    """Folder for a private Kaggle dataset: code/casmi (Ahmed's package + override) and fpnet_<i>.pt."""
    o = Path(out)
    if o.exists():
        shutil.rmtree(o)
    (o / "code").mkdir(parents=True)
    shutil.copytree(Path(code_dir) / "casmi", o / "code" / "casmi", ignore=shutil.ignore_patterns("__pycache__"))
    for i, m in enumerate(models):
        shutil.copy(m, o / f"fpnet_{i}.pt")
    (o / "VARIANT.txt").write_text(variant + "\n")
    return o


def summary(results: str | Path) -> pd.DataFrame:
    """One row per trained variant (and the references): bench MRR@25 / recall@25 on silver (class 2)
    and gold, and the difference to `base` on silver."""
    r = Path(results)
    rows = []
    ref = json.loads((r / "reference.json").read_text()) if (r / "reference.json").exists() else {}
    for name, b in ref.items():
        rows.append({"model": f"ref:{name}", **{f"{k}_{m}": v[m] for k, v in b.items() for m in ("mrr25", "recall25")}})
    for f in sorted((r / "models").glob("*.json")):
        j = json.loads(f.read_text())
        if "splitk" in j:                                   # splitK model: validation and out-of-fold scores
            rows.append({"model": f.stem, "steps": j["steps"], "samples_s": j.get("samples_per_s"),
                         "budget_min": j.get("budget_minutes"), "selected_step": j.get("selected_step"),
                         **{f"val_{k}": v["mrr25"] for k, v in j["val"].items()},
                         **{f"oof_{k}": v["mrr25"] for k, v in j.get("oof", {}).items()}})
            continue
        rows.append({"model": j["variant"], "steps": j["steps"], "samples_s": j.get("samples_per_s"),
                     **{f"{k}_{m}": v[m] for k, v in j["bench"].items() for m in ("mrr25", "recall25")}})
        if "cal_bench_folded" in j:
            rows.append({"model": "cal", "steps": j["steps"],
                         **{f"{k}_{m}": v[m] for k, v in j["cal_bench_folded"].items() for m in ("mrr25", "recall25")}})
    t = pd.DataFrame(rows)
    if not t.empty and "base" in set(t.model) and "silver_mrr25" in t:
        t["silver_vs_base"] = (t.silver_mrr25 - float(t.loc[t.model == "base", "silver_mrr25"].iloc[0])).round(4)
    return t


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("code")
    c.add_argument("--v3code", required=True)
    c.add_argument("--dest", required=True)
    p = sub.add_parser("prepare")
    for x in ("work", "code", "pool", "pc", "splits"):
        p.add_argument(f"--{x}", required=True)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--bank-n", type=int, default=12)
    p.add_argument("--bench-n", type=int, default=1500)
    p.add_argument("--max-struct", type=int, default=None)
    for name in ("train", "reference", "predict", "oofall"):
        t = sub.add_parser(name)
        for x in ("code", "pool", "train", "splits", "assignment", "work", "shared", "data", "out"):
            t.add_argument(f"--{x}", required=True)
        t.add_argument("--ref", default=None)
        t.add_argument("--variant", default="base")
        t.add_argument("--seed", type=int, default=0)
        t.add_argument("--minutes", type=float, default=240)
        t.add_argument("--batch", type=int, default=256)
        t.add_argument("--lr", type=float, default=4e-4)
        t.add_argument("--bit-w", type=float, default=20.0)
        t.add_argument("--workers", type=int, default=12)
        t.add_argument("--eval-every", type=float, default=30)
        t.add_argument("--d", type=int, default=None, help="model width (default: the reference's)")
        t.add_argument("--layers", type=int, default=None)
        t.add_argument("--models", nargs="*", default=[], help="reference: NAME=path[,path...]; predict: paths")
        t.add_argument("--splitk-fold", type=int, default=None, help="train: splitK fold k held out (-1: all folds)")
        t.add_argument("--val-fold", type=int, default=None, help="train: inner-validation fold (default k+1 mod 5)")
        t.add_argument("--folds", default="-1", help="predict: splitK folds of the molecules (-1: holdout)")
        t.add_argument("--crc-fold", default=None, help="train (with --splitk-fold -1), oofall: k/n, one n-th of all the "
                       "structures held out too; their logits are written (<model>.oofall.npz/.csv)")
        t.add_argument("--tokens", default="auto", choices=("auto", "test", "true", "instr", "none"),
                       help="predict, models with instrument / library tokens: test = the test's (timsTOF, enveda-180), true = each "
                            "spectrum's own, instr = its own instrument and the test's library, none = no token; auto = instr for a "
                            "model with the instrument token alone, else test")
        t.add_argument("--test-lib", type=int, default=None, help="predict: this library token wherever the test's would be used")
        t.add_argument("--oof-dir", default=None, help="where the .oofall files go (default: next to the model)")
    h = sub.add_parser("cache", help="build the shared spectrum cache (once, before parallel trainings)")
    for x in ("code", "pool", "train", "shared"):
        h.add_argument(f"--{x}", required=True)
    m = sub.add_parser("summary")
    m.add_argument("results")
    k = sub.add_parser("package")
    k.add_argument("--variant", required=True)
    k.add_argument("--code", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("models", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "code":
        print(code(a.v3code, a.dest))
    elif a.cmd == "prepare":
        prepare(a.work, a.code, a.pool, a.pc, a.splits, a.procs, a.bank_n, a.bench_n, a.max_struct)
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "reference":
        reference(a)
    elif a.cmd == "predict":
        predict(a)
    elif a.cmd == "oofall":
        oofall(a)
    elif a.cmd == "cache":
        sys.path.insert(0, str(Path(a.code).resolve()))
        sh = Path(a.shared).resolve()
        print(setup_work(sh / "w-cache", sh, Path(a.pool), Path(a.train), set()))
    elif a.cmd == "summary":
        pd.set_option("display.width", 200)
        print(summary(a.results).to_string(index=False))
    else:
        print(package(a.variant, a.models, a.code, a.out))


if __name__ == "__main__":
    cli()
