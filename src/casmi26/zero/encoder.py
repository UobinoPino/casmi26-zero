"""E, the spectrum encoder of the new pipeline: every spectrum of a molecule in, its fingerprint and an embedding out.

Input   up to 8 spectra of one molecule as one sequence of peaks (at most 160 tokens). A peak carries its m/z and its
        neutral loss (its own spectrum's precursor m/z minus the peak) as sinusoids from 0.02 to 2,000 Da, its
        intensity, and its spectrum's adduct, collision energy and instrument family. A first token carries the
        neutral mass.
Model   a pre-norm transformer encoder (512 wide, 8 layers, 8 heads). From the first token: the logits of the 4,096
        fingerprint bits (casmi26.zero.fp), a 256-wide embedding, the element counts (auxiliary). A small network maps
        a candidate's fingerprint into the same 256-wide space.
Scores  of a candidate with fingerprint f: f . z (the fingerprint's log-likelihood under the predicted bits, up to a
        constant) and the cosine of the two embeddings. Both are trained to rank the answer above its decoys.
Decoys  per training molecule: 96 known structures (training file and COCONUT) and 32 PubChem structures from its own
        +-10 ppm mass window (the nearest in mass when the window is small): the candidates the lanes will show. A
        decoy with the answer's fingerprint (a stereoisomer) is masked.
Loss    cross-entropy of each score over answer + decoys (the embedding also against the batch's other answers), a
        bit loss that weighs rare bits more and easy bits less, the element counts.
More    five options, all off unless asked for (a model trained without them is the model it was):
        --k-hard N    N more decoys per molecule from casmi26.zero.hard (--hard DIR): the PubChem structures of its
                      window most like it, and its isomers. The fold copy never draws one the split hides
        --np-weight W a natural product (COCONUT lists it, or RDKit's NP-likeness is above 0; --folds SPLIT says which)
                      is drawn W times as often as another molecule: the test is natural products
        --hide-inst P the instrument of a training query is hidden with chance P
        --mine N      the PubChem decoys chosen by the model itself (hard negative mining): N structures of the
                      molecule's window are drawn, the model scores them without gradient, and the --k-bank it ranks
                      highest are the decoys, from the end of the warm-up on. Never one whose Tanimoto to the answer is
                      above --mine-sim (0.9): that is a tautomer, or the answer under another key. It changes what the
                      training sees, not the model: the checkpoint is the model it would be without it
        --mine-known N the same for the known decoys: N known structures of the window are drawn, and of the
                      --k-known decoys the share --mine-known-share (0.5) are the ones the model ranks highest (none
                      above --mine-sim to the answer), the rest drawn at random from the others of the pool: the random
                      ones keep the loss on the whole window the lists rank, the mined ones on its top
        --pair 1      the attention of every layer reads the mass difference of every two peaks (a neutral loss), as a
                      Fourier series of it learnt per layer and head; the first token stands at the neutral mass
        --sim-share P with chance P a training query is not a measured molecule but a natural product of COCONUT that
                      no library measured, with the spectra the simulator predicts for it (--sim DIR, the folder of
                      casmi26.zero.simspec). Its answer is its own row of the known structures; its spectra carry an
                      instrument value no measured spectrum has, so the model can tell them apart and never meets
                      that value at the test. The fold copy reads the spectra the simulator's fold copy wrote, and
                      never a structure with the fingerprint of a panel or margin molecule
        --unfold K    the fingerprint is unfolded (MIST): the model first says the Morgan fingerprint folded K times
                      (4,096 / 2^K bits: 256 with K 4), then each time twice as many bits, reading what it said of
                      the coarser one, up to the 4,096. Folding is exact for these bits: bit j of the 2,048 is bit j
                      or bit j + 2,048 of the 4,096 (RDKit takes the hash modulo the size), so every coarser level is
                      the Morgan fingerprint of that size, and a bit of the finer level starts from its parent's
                      logit. Every level has its own bit loss; the score of a candidate reads the 4,096 as before
        --subs-weight W a second supervision, on every peak: casmi26.zero.subs labels each peak of the training cache
                      with the piece of its own molecule that explains it (--subs DIR), and a linear head on the peak's
                      own token must say its code (not explained, the whole molecule, one cleavage, two) and that
                      piece's composition. MIST is handed the subformula of every peak, assigned by SIRIUS; we cannot
                      run SIRIUS at the test, where the formula is unknown, so the model is asked to infer what MIST
                      is given. The labels are the answer's own pieces: only a training query carries them (a
                      simulated query carries none, and nothing is read of the panel or the margin), and nothing of
                      them is read at the test. A head is in the checkpoint only when the weight is above 0
        --sim-extra P with chance P more (at most) a training query is a simulated structure that is not one of the
                      known ones: the folder of casmi26.zero.simspec holds them when it was written with --extra (the
                      structures of PubChem in the test's windows: casmi26.zero.simextra). Its answer is its own
                      fingerprint, its decoys the known structures and PubChem's as for every query; it is never a
                      decoy itself, so the checks on the margin and the panel read the windows they always read. A
                      structure of theirs is never drawn more often than a simulated natural product. Not an option
                      of the model: the checkpoint says nothing of it
        --pform DIR   every peak also carries its subformula (casmi26.zero.pform, the folder it wrote: DIR/cache, and
                      DIR/sim-fold or DIR/sim-all with --sim-share): the counts of the piece of the molecule's formula
                      that explains it, the neutral loss (the formula less the piece) and whether one does, through a
                      linear layer added to the peak's token; the formula itself on the first token. The formula is
                      chosen from the spectra, the same way on the test (casmi26.zero.infer labels a query file itself),
                      never read from the answer. MIST reads a peak as its subformula; here the m/z stays as it was and
                      the subformula comes on top
        --body dreams the body is not ours but DreaMS's pretrained transformer (casmi26.zero.dreams; --dreams FILE, its
                      dreams_ssl.pt), fine-tuned with the heads and the losses of ours. A query's peaks are read as one
                      spectrum the way DreaMS's preprocessing makes one (the 60 strongest, the precursor first); the
                      adduct, instrument, energy and number of spectra, which DreaMS was never told, are added to its
                      state through layers that start at zero. --body-lr F: its learning rate is F times the heads';
                      --freeze N: it stays as pretrained for the first N steps, while the heads learn to read it. The
                      checkpoint holds DreaMS's architecture (cfg.dreams), so it is a model by itself
Curves  every run writes OUT/metrics.csv as it trains: a row `train` at every log line (the losses, the learning rate),
        a row `eval` at every evaluation (the margin's MRR@25, the selection score, and with --train-eval N the same
        MRR@25 on N training molecules read through their own offline queries: the gap between the two is the
        overfitting). --patience K stops the run after K evaluations without a better margin score; --stop-file PATH
        stops it as soon as PATH exists. Either way the run ends as a run that ran its time does: the best checkpoint
        is the one written, and the panel is scored with it.
Copies  --copy fold trains on the split's `train` molecules only: the panel and its margin are neither answers nor
        decoys. Its checkpoint is chosen on 1,500 margin molecules (never trained on, not in the panel); the panel is
        scored once at the end, out of fold, and its predictions are saved for the next stages.
        --copy all trains on everything for the same time and keeps a checkpoint at every evaluation: `pick` then
        takes the one nearest to the step the fold copy chose. It is the model for Kaggle: no offline number of it
        means anything. With --until STEP it stops at that very step and writes its checkpoint there (the fold copy's
        choice, when the fold copy trained first): `pick` then takes exactly the step the fold copy chose, and the
        hours after it are not spent.
Hold    --hold P/N (the fold copy only) is a part of a cross-fit over the training molecules: the copy also leaves out,
        as answers and as decoys, the trainable molecules of part P of N, and at the end writes what it predicts for
        them (held_cond.npz: for every one the bits it would show a generator, casmi26.zero.gen.condition_from_logits,
        for its offline query and for --hold-draws - 1 random queries of the training kind). The parts follow the
        generic Murcko scaffold, so that the molecules of one skeleton are left out together, and are of one size: what the copy says of
        a held molecule is then what an encoder says of a molecule it never met, mistakes included.
        `held` writes the same file for several encoders read as one (the mean of casmi26.zero.ensemble, which is what
        Kaggle's list reads): --members names the folders of copies trained with the same --hold P/N, each of its own
        recipe; every member reads the same queries, and the conditions are those of z' = sum a_i z_i / sum a_i.

    python -m casmi26.zero.encoder train --cache CACHE --out OUT --copy fold [--minutes 300] [--workers 12]
        [--k-hard 24 --hard DIR] [--np-weight 3 --folds SPLIT] [--hide-inst 0.15] [--pair 1] [--until STEP]
        [--sim-share 0.25 --sim DIR [--sim-extra 0.1]] [--subs DIR --subs-weight 0.3] [--unfold 4] [--pform DIR]
        [--body dreams --dreams dreams_ssl.pt --body-lr 0.1 --freeze 1000] [--train-eval 1500] [--patience 6] [--stop-file PATH]
        [--hold 0/2 --folds SPLIT [--hold-draws 4]]
    python -m casmi26.zero.encoder held --cache CACHE --folds SPLIT --hold 0/2 --members DIR DIR ... --out OUT
        [--draws 4] [--panel-pred ENS/panel_pred_fold.npz]   # OUT/held_cond_0.npz: the members as one encoder
    python -m casmi26.zero.encoder pick --out OUT          # enc_all.pt = the `all` checkpoint at the fold copy's step
    python -m casmi26.zero.encoder table --out OUT         # the panel table again
"""

from __future__ import annotations

import argparse
import copy as copylib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.zero import fp as zfp
from casmi26.zero.encdata import ADDUCTS, ELEMENT_SCALE, ELEMENTS, INSTRUMENTS

PANEL = ("gold", "silver", "bronze")
SUBS_CODES = 4        # casmi26.zero.subs: not explained | the whole molecule | one cleavage | two cleavages
SUBS_IGNORE = 255     # not one of them: this peak has no label (padding, or a simulated spectrum), and the loss skips it
UNFOLD_MAX = 6        # --unfold: at most 6 levels below the 4,096 bits (64 bits the coarsest)
UNFOLD_RANK = 256     # what a level reads of the coarser one: its probabilities, through a map this wide


def hold_key(smiles, name: str) -> str:
    """What keeps molecules together in a cross-fit: the generic Murcko scaffold (the rings and what links them, every
    atom a carbon and every bond single), so that a skeleton is left out whole; the molecule's own name when it has no
    ring or cannot be read."""
    key = ""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is not None:
            key = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
    except Exception:  # noqa: BLE001
        key = ""
    return key or f"name:{name}"


def hold_parts(keys: list, parts: int) -> np.ndarray:
    """The part (0 .. parts-1) of every molecule from its key (hold_key): the molecules of a key go together, the
    largest keys first, each to the part that is smallest so far (the same keys always give the same parts)."""
    import zlib

    count: dict = {}
    for k in keys:
        count[k] = count.get(k, 0) + 1
    size, where = [0] * parts, {}
    for k in sorted(count, key=lambda k: (-count[k], zlib.crc32(k.encode()), k)):
        where[k] = min(range(parts), key=lambda j: (size[j], j))
        size[where[k]] += count[k]
    return np.array([where[k] for k in keys], np.int64)
N_TEST_ADDUCTS = len(ADDUCTS) - 2                   # the test's ten adducts come first in ADDUCTS
RANKS = [f"{score}_{pool}" for score in ("fp", "emb", "both") for pool in ("known", "all")]
QUERY_LIBS = ("enveda-np-examples", "enveda-180")  # the test's instrument plays the query when it measured the molecule
K_DRAW = np.array([1, 2, 3, 4, 6, 8])
K_PROB = np.array([0.30, 0.20, 0.15, 0.15, 0.10, 0.10])


@dataclass
class Config:
    d: int = 512
    layers: int = 8
    heads: int = 8
    ff: int = 1536
    dropout: float = 0.1
    n_freq: int = 48
    lam_lo: float = 0.02
    lam_hi: float = 2000.0
    emb: int = 256
    fp_hidden: int = 1024
    mol_hidden: int = 1024
    max_tokens: int = 160
    max_spec: int = 8
    k_known: int = 96
    k_bank: int = 32
    ppm: float = 10.0
    batch: int = 256
    lr: float = 3e-4
    wd: float = 0.01
    warmup: int = 2000
    ema: float = 0.999
    bit_weight: float = 1.0
    elem_weight: float = 0.1
    nbits: int = zfp.NBITS
    k_hard: int = 0           # hard decoys per molecule (casmi26.zero.hard); 0: none
    np_weight: float = 1.0    # how often a natural product is drawn, against another molecule
    hide_inst: float = 0.0    # the chance that a training query hides its instrument
    pair: int = 0             # 1: the attention reads the mass difference of every two peaks
    sim_share: float = 0.0    # the chance that a training query is a simulated natural product (casmi26.zero.simspec)
    subs_weight: float = 0.0  # the weight of the substructure head (casmi26.zero.subs); 0: no head at all
    unfold: int = 0           # levels of the folded fingerprint said before the 4,096 bits (MIST's unfolding); 0: one head
    pform: int = 0            # 1: every peak also carries its subformula (casmi26.zero.pform), the first token the formula
    body: str = "own"         # "own": the transformer of this file; "dreams": DreaMS's, pretrained (casmi26.zero.dreams)
    dreams: str = ""          # body dreams: its architecture (dreams_skeleton), the weights being the checkpoint's
    body_lr: float = 1.0      # body dreams: its learning rate as a share of the heads'
    freeze: int = 0           # body dreams: the steps it stays as pretrained, while the heads learn to read it


def log(message: str) -> None:
    print(f"[zenc {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _offsets(counts: np.ndarray) -> np.ndarray:
    off = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=off[1:])
    return off


# ---- data ---------------------------------------------------------------------------------------
class Data:
    """The cache of casmi26.zero.encdata, with what a query and a training sample need."""

    sub_code = sub_frag = sub_comp = None                      # the substructure labels (read_subs); a Simulated has none
    pf_peak = pf_hit = pf_row = None                           # the subformulas of the peaks (read_pform)
    pf_always = False                                          # tokens carry them whatever the configuration says (a query file)

    def __init__(self, cache: str | Path):
        cache = Path(cache)
        self.cache = cache
        self.meta = json.loads((cache / "meta.json").read_text())
        self.off = np.load(cache / "spec_off.npy")
        self.mz = np.load(cache / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(cache / "spec_it.npy", mmap_mode="r")
        r = pd.read_parquet(cache / "rows.parquet")
        self.row_mol = r["mol"].to_numpy(np.int64)
        self.row_lib = r["lib"].to_numpy(np.int64)
        self.row_adduct = r["adduct"].to_numpy(np.int64)
        self.row_prec = r["precursor"].to_numpy(np.float64)
        self.row_mass = r["mass"].to_numpy(np.float64)
        self.row_known = r["adduct_known"].to_numpy(bool)
        self.row_energy = np.nan_to_num(r["energy"].to_numpy(np.float32), nan=-1.0)
        self.row_inst = r["inst"].to_numpy(np.int64)
        m = pd.read_parquet(cache / "mols.parquet")
        self.mols = m
        self.mol_role = m["role"].to_numpy(dtype=object)
        self.mol_fold = m["fold"].to_numpy(np.int64)
        self.mol_trainable = m["trainable"].to_numpy(bool)
        self.mol_mass = m["mass"].to_numpy(np.float64)
        self.mol_known = m["known_row"].to_numpy(np.int64)
        self.mol_elem = (m[[f"n_{e}" for e in ELEMENTS]].to_numpy(np.float32) / ELEMENT_SCALE).astype(np.float32)
        k = pd.read_parquet(cache / "known.parquet")
        self.known_mass = k["mass"].to_numpy(np.float64)
        self.known_mol = k["mol"].to_numpy(np.int64)
        self.known_blocked = k["blocked"].to_numpy(bool)
        self.bank_mass = np.load(cache / "bank_mass.npy")
        order = np.lexsort((self.row_lib, self.row_mol))
        self.mol_rows = order
        self.mol_off = _offsets(np.bincount(self.row_mol, minlength=len(m)))
        libs = self.meta["libs"]
        self.lib_rank = np.array([QUERY_LIBS.index(x) if x in QUERY_LIBS else len(QUERY_LIBS) for x in libs] or [0])
        self.lib_name_order = np.argsort(np.argsort(np.array(libs, dtype=object))) if libs else np.zeros(1, np.int64)
        self.mol_np = None                                        # natural products (read_np)
        self.hard_off = self.hard_blocked = None                  # the hard decoys of every molecule (read_hard)

    def read_np(self, folds: str | Path) -> None:
        """Which molecules are natural products, from the split: COCONUT lists one of its structures, or RDKit's
        NP-likeness of one is above 0."""
        t = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "np_score", "in_coconut"])
        t["np"] = t["in_coconut"].fillna(False).astype(bool) | (t["np_score"].fillna(-9.0) > 0)
        is_np = t.groupby("mol")["np"].any()
        self.mol_np = self.mols["mol"].map(is_np).fillna(False).to_numpy(bool)

    def read_subs(self, folder: str | Path) -> dict:
        """The labels of casmi26.zero.subs: for every peak of the cache, in the order of spec_mz.npy, the code of the
        piece that explains it and the row of that piece's composition. They are the answer's own pieces, so `tokens`
        carries them on a training query alone."""
        from casmi26.zero import subs as zsubs

        self.sub_code, self.sub_frag, self.sub_comp = zsubs.read(folder, self)
        return json.loads((Path(folder) / "subs.json").read_text())

    def read_pform(self, folder: str | Path) -> dict:
        """The subformula of every peak and the formula of every spectrum (casmi26.zero.pform), for these spectra."""
        from casmi26.zero import pform as zpf

        self.pf_peak, self.pf_hit, self.pf_row = zpf.read(folder, self)
        return json.loads((Path(folder) / "pform.json").read_text())

    def read_hard(self, hard: str | Path):
        """The table of casmi26.zero.hard: the packed fingerprints (returned: they live on the model's device), and here
        where every molecule's decoys start and which of them the fold copy may not see."""
        hard = Path(hard)
        info = json.loads((hard / "hard.json").read_text())
        off = np.load(hard / "hard_off.npy")
        if len(off) != len(self.mols) + 1 or info.get("molecules") != len(self.mols):
            raise ValueError(f"{hard} was built for another cache ({len(off) - 1:,} molecules, this one has {len(self.mols):,}): "
                             "python -m casmi26.zero.hard again")
        self.hard_off, self.hard_blocked = off, np.load(hard / "hard_blocked.npy")
        return np.load(hard / "hard_fp.npy")

    def read_parts(self, folds: str | Path, parts: int) -> np.ndarray:
        """The part (0 .. parts-1) of every molecule in a cross-fit over the training molecules (hold_key, hold_parts);
        -1 for a molecule that is not trained on, has no spectrum or no row among the known structures."""
        t = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "canon"]).drop_duplicates("mol")
        smiles = dict(zip(t["mol"], t["canon"]))
        ok = self.mol_trainable & (self.mol_known >= 0) & (np.diff(self.mol_off) > 0)
        out = np.full(len(self.mols), -1, np.int64)
        names = self.mols["mol"].to_numpy(dtype=object)
        idx = np.flatnonzero(ok)
        out[idx] = hold_parts([hold_key(smiles.get(names[m]), str(names[m])) for m in idx], parts)
        return out

    def rows_of(self, mol: int) -> np.ndarray:
        return self.mol_rows[self.mol_off[mol] : self.mol_off[mol + 1]]

    def query_rows(self, mol: int, max_spec: int) -> np.ndarray:
        """The spectra that play the query offline: the molecule's spectra in one library (Enveda's first, then the
        one with the most spectra), with one of the test's adducts when it has any, at most max_spec of them spread
        over adducts and energies."""
        rows = self.rows_of(mol)
        if not len(rows):
            return rows
        like_test = self.row_adduct[rows] < N_TEST_ADDUCTS
        if like_test.any():
            rows = rows[like_test]
        libs, counts = np.unique(self.row_lib[rows], return_counts=True)
        best = libs[np.lexsort((self.lib_name_order[libs], -counts, self.lib_rank[libs]))[0]]
        rows = rows[self.row_lib[rows] == best]
        if len(rows) > max_spec:
            rows = rows[np.lexsort((rows, self.row_energy[rows], self.row_adduct[rows]))]
            rows = rows[np.linspace(0, len(rows) - 1, max_spec).round().astype(np.int64)]
        return rows

    def train_rows(self, mol: int, max_spec: int, rng) -> np.ndarray:
        """A random query for training: one library (drawn by the square root of its spectra), 1 to max_spec spectra;
        spectra whose adduct we cannot read (their neutral mass is a guess) only when the molecule has no other."""
        rows = self.rows_of(mol)
        known = self.row_known[rows]
        if known.any() and not known.all():
            rows = rows[known]
        libs, counts = np.unique(self.row_lib[rows], return_counts=True)
        if len(libs) > 1:
            w = np.sqrt(counts)
            rows = rows[self.row_lib[rows] == libs[rng.choice(len(libs), p=w / w.sum())]]
        k = min(len(rows), max_spec, int(rng.choice(K_DRAW, p=K_PROB)))
        return rows if k == len(rows) else rng.choice(rows, k, replace=False)

    def tokens(self, rows: np.ndarray, cfg: Config, rng=None) -> dict:
        """One query as flat per-peak arrays; with `rng` the spectra are augmented (mass calibration, intensities,
        missing peaks, truncation)."""
        cap = max(4, (cfg.max_tokens - 1) // max(1, len(rows)))
        shift = 1.0 + (rng.normal(0.0, 2e-6) if rng is not None else 0.0)
        p_hide = getattr(cfg, "hide_inst", 0.0)                   # other models read these tokens with configurations of their own
        hide = rng is not None and p_hide > 0 and rng.random() < p_hide   # the whole query, or nothing
        mzs, nls, its, ads, ens, ins = [], [], [], [], [], []
        # the answer's own pieces: a training query only, and a query file (casmi26.zero.infer.Store borrows this method
        # and holds no labels) reads the peaks as it always did
        labels = rng is not None and getattr(self, "sub_code", None) is not None
        codes, pieces = [], []
        # the subformulas (casmi26.zero.pform): they are read from the spectra, not the answer, so every query has them
        pf = bool(getattr(cfg, "pform", 0)) or bool(getattr(self, "pf_always", False))
        if pf and getattr(self, "pf_peak", None) is None:
            if not hasattr(self, "pform_labels"):
                raise RuntimeError(f"the model reads the peaks' subformulas (pform) and {getattr(self, 'cache', 'these spectra')} has none: "
                                   "--pform DIR (python -m casmi26.zero.pform)")
            self.pform_labels()                                # a query file labels itself
        pf_c, pf_l, pf_h, pf_f = [], [], [], None
        for r in rows:
            a, b = self.off[r], self.off[r + 1]
            mz = np.asarray(self.mz[a:b], np.float64)
            it = np.asarray(self.it[a:b], np.float32)
            prec = self.row_prec[r] * shift
            limit = cap
            track = labels or pf
            kept = np.arange(b - a) if track else None         # which peaks of the row survive, for their labels
            if rng is not None and len(mz):
                mz = mz * (shift + rng.normal(0.0, 1e-6, len(mz)))
                it = it * np.exp(rng.normal(0.0, 0.25, len(it))).astype(np.float32)
                if len(mz) > 4 and rng.random() < 0.5:
                    keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
                    keep[int(np.argmax(it))] = True
                    mz, it = mz[keep], it[keep]
                    if track:
                        kept = kept[keep]
                if len(mz) > 8 and rng.random() < 0.3:
                    limit = min(cap, int(rng.integers(8, 65)))
                it = it / it.max()
            if len(mz) > limit:
                top = np.argpartition(-it, limit - 1)[:limit]
                mz, it = mz[top], it[top]
                if track:
                    kept = kept[top]
            if labels:
                codes.append(np.asarray(self.sub_code[a:b], np.int64)[kept])
                pieces.append(np.asarray(self.sub_frag[a:b], np.int64)[kept])
            if pf:
                whole = np.asarray(self.pf_row[r], np.float32)
                piece = np.asarray(self.pf_peak[a:b], np.float32)[kept]
                hit = np.asarray(self.pf_hit[a:b], np.float32)[kept]
                pf_c.append(piece / ELEMENT_SCALE)
                pf_l.append(np.clip(whole[None, :] - piece, 0, None) * hit[:, None] / ELEMENT_SCALE)
                pf_h.append(hit)
                if pf_f is None or not pf_f.any():
                    pf_f = whole
            n = len(mz)
            mzs.append(mz); nls.append(prec - mz); its.append(it)
            ads.append(np.full(n, self.row_adduct[r])); ens.append(np.full(n, self.row_energy[r], np.float32))
            ins.append(np.full(n, -1 if hide else self.row_inst[r]))
        cat = np.concatenate
        known = self.row_known[rows]                              # an adduct we cannot read gives no mass
        mass = np.median(self.row_mass[rows][known] if known.any() else self.row_mass[rows])
        out = {"mz": cat(mzs), "nl": cat(nls), "it": cat(its), "ad": cat(ads), "en": cat(ens), "ins": cat(ins),
               "mass": float(mass * shift), "nspec": len(rows)}
        if labels:
            out["scode"] = cat(codes)
            out["scomp"] = self.sub_comp[cat(pieces)]
        if pf:
            out["pf"] = np.concatenate([cat(pf_c), cat(pf_l), cat(pf_h)[:, None]], 1).astype(np.float32)
            f = pf_f if pf_f is not None else np.zeros(len(ELEMENTS), np.float32)
            out["pfp"] = np.append(f / ELEMENT_SCALE, float(f.any())).astype(np.float32)
        return out


class Simulated(Data):
    """The spectra casmi26.zero.simspec wrote for natural products with no measured spectrum, read as the cache is: a
    molecule here is one of those structures, and its answer a row of the cache's known structures (mol_known)."""

    def __init__(self, folder: str | Path, data: Data, copy: str):
        folder = Path(folder)
        if not (folder / "meta.json").exists():
            raise FileNotFoundError(f"no simulated spectra in {folder} (python -m casmi26.zero.simspec writes them; meta.json comes last)")
        info = json.loads((folder / "meta.json").read_text())
        here = [data.meta.get("signature", {}).get("split_md5"), data.meta.get("known"), data.meta.get("coconut_extra")]
        if info.get("signature", {}).get("cache") != here:
            raise ValueError(f"{folder} was simulated for another cache or another split than {data.cache}: python -m casmi26.zero.simspec again")
        if (info.get("sim", {}).get(copy) or {}).get("copy") != copy:
            raise ValueError(f"the {copy} copy would read spectra the simulator's {(info.get('sim', {}).get(copy) or {}).get('copy')} copy wrote ({folder})")
        d = folder / copy
        self.cache, self.meta = d, info
        r = pd.read_parquet(d / "rows.parquet")
        if not len(r):
            raise ValueError(f"{d} holds no simulated spectrum")
        self.off = np.load(d / "spec_off.npy")
        self.mz = np.load(d / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(d / "spec_it.npy", mmap_mode="r")
        n = len(r)
        self.row_mol = r["mol"].to_numpy(np.int64)
        self.row_lib = np.zeros(n, np.int64)
        self.row_adduct = r["adduct"].to_numpy(np.int64)
        self.row_prec = r["precursor"].to_numpy(np.float64)
        self.row_mass = r["mass"].to_numpy(np.float64)
        self.row_known = np.ones(n, bool)
        self.row_energy = np.nan_to_num(r["energy"].to_numpy(np.float32), nan=-1.0)
        self.row_inst = np.full(n, int(info["instrument"]), np.int64)   # no measured spectrum has this value
        m = pd.read_parquet(d / "mols.parquet")
        self.mols = m
        self.mol_mass = m["mass"].to_numpy(np.float64)
        self.mol_known = m["known_row"].to_numpy(np.int64).copy()
        self.mol_blocked = m["blocked"].to_numpy(bool)
        self.mol_elem = (m[[f"n_{e}" for e in ELEMENTS]].to_numpy(np.float32) / ELEMENT_SCALE).astype(np.float32)
        self.mol_rows = np.argsort(self.row_mol, kind="stable")
        self.mol_off = _offsets(np.bincount(self.row_mol, minlength=len(m)))
        self.mol_w = m["w"].to_numpy(np.float64) if "w" in m else None       # how often each is drawn, against the others
        self.mol_extra = self.mol_known < 0                                   # not a known structure (simspec --extra)
        own = ~self.mol_extra
        if int(info["instrument"]) != len(INSTRUMENTS) or self.mol_known.max(initial=-1) >= len(data.known_mass) \
                or not np.allclose(data.known_mass[self.mol_known[own]], self.mol_mass[own], rtol=0, atol=1e-6):
            raise ValueError(f"{folder} does not fit the known structures of {data.cache}: python -m casmi26.zero.simspec again")
        self.extra_fp = None                                                  # their fingerprints: the answers of their queries
        if self.mol_extra.any():
            if not (d / "extra_fp.npy").exists():
                raise FileNotFoundError(f"{d} names structures outside the known ones and has no extra_fp.npy: python -m casmi26.zero.simspec again")
            self.extra_fp = np.load(d / "extra_fp.npy")
            if len(self.extra_fp) != int(self.mol_extra.sum()):
                raise ValueError(f"{d}: {int(self.mol_extra.sum()):,} structures outside the known ones and {len(self.extra_fp):,} fingerprints for them")
            self.mol_known[self.mol_extra] = len(data.known_mass) + np.arange(len(self.extra_fp))   # rows after the known ones (train)


def window(sorted_mass: np.ndarray, mass: float, ppm: float) -> tuple[int, int]:
    lo, hi = np.searchsorted(sorted_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
    return int(lo), int(hi)


def draw_decoys(sorted_mass: np.ndarray, mass: float, k: int, ppm: float, rng) -> np.ndarray:
    """k positions in a mass-sorted table: random ones of the +-ppm window, or the k nearest by position when the window
    holds fewer; -1 where the table is too small."""
    n = len(sorted_mass)
    out = np.full(k, -1, np.int64)
    if n == 0 or k == 0:
        return out
    lo, hi = window(sorted_mass, mass, ppm)
    if hi - lo >= k:
        return lo + rng.choice(hi - lo, k, replace=False)
    start = max(0, min(lo - (k - (hi - lo) + 1) // 2, n - k))
    sel = np.arange(start, min(n, start + k))
    out[: len(sel)] = sel
    return out


def collate(samples: list[dict]) -> dict:
    """Pad the queries of a batch to the longest one."""
    n, width = len(samples), max(1, max(len(s["mz"]) for s in samples))
    out = {"mz": np.zeros((n, width)), "nl": np.zeros((n, width)), "it": np.zeros((n, width), np.float32),
           "ad": np.zeros((n, width), np.int64), "en": np.full((n, width), -1.0, np.float32),
           "ins": np.zeros((n, width), np.int64), "mask": np.zeros((n, width), bool),
           "mass": np.array([s["mass"] for s in samples]), "nspec": np.array([s["nspec"] for s in samples], np.float32)}
    for i, s in enumerate(samples):
        m = len(s["mz"])
        for key in ("mz", "nl", "it", "ad", "en", "ins"):
            out[key][i, :m] = s[key]
        out["mask"][i, :m] = True
    for key in ("pos", "neg", "negb", "negh", "elem"):
        if key in samples[0]:
            out[key] = np.stack([s[key] for s in samples])
    if "pf" in samples[0]:                                    # the subformulas: a padded peak has none
        out["pf"] = np.zeros((n, width, samples[0]["pf"].shape[1]), np.float32)
        out["pfp"] = np.stack([s["pfp"] for s in samples])
        for i, s in enumerate(samples):
            out["pf"][i, : len(s["mz"])] = s["pf"]
    if "scode" in samples[0]:                                 # the substructure labels: a padded peak has none
        out["scode"] = np.full((n, width), SUBS_IGNORE, np.int64)
        out["scomp"] = np.zeros((n, width, samples[0]["scomp"].shape[1]), np.int8)
        for i, s in enumerate(samples):
            m = len(s["mz"])
            out["scode"][i, :m] = s["scode"]
            out["scomp"][i, :m] = s["scomp"]
    return out


def make_stream(data: Data, cfg: Config, copy: str, seed: int, sim: Simulated | None = None, held: np.ndarray | None = None,
                sim_extra: float = 0.0, bank: int = 0, known: int = 0):
    """An endless stream of training batches (a torch IterableDataset: one independent stream per worker). sim: the
    simulated natural products a query is drawn from with the chance cfg.sim_share. held: one flag per molecule, the
    ones a part of a cross-fit leaves out (--hold): neither answers nor decoys. sim_extra: the chance, at most, that
    a query is a simulated structure outside the known ones (their answers are rows after the known structures').
    bank: PubChem structures drawn per query, when more than cfg.k_bank are wanted (--mine: the pool the loss chooses
    its decoys from). known: the same for the known structures (--mine-known)."""
    import torch

    kb = max(int(cfg.k_bank), int(bank))
    kk = max(int(cfg.k_known), int(known))

    class Stream(torch.utils.data.IterableDataset):
        def __init__(self):
            ok = (data.mol_known >= 0) & (np.diff(data.mol_off) > 0)
            self.pool = np.flatnonzero(ok & data.mol_trainable) if copy == "fold" else np.flatnonzero(ok)
            self.allowed = np.flatnonzero(~data.known_blocked) if copy == "fold" else np.arange(len(data.known_mass))
            if held is not None:
                self.pool = self.pool[~held[self.pool]]
                owner = data.known_mol[self.allowed]
                self.allowed = self.allowed[~((owner >= 0) & held[np.maximum(owner, 0)])]
            self.allowed_mass = data.known_mass[self.allowed]
            self.p = None                                         # the chance of every molecule of the pool; None: the same
            if cfg.np_weight != 1.0:
                if data.mol_np is None:
                    raise ValueError("np_weight needs the split's natural products: Data.read_np (--folds SPLIT)")
                w = np.where(data.mol_np[self.pool], float(cfg.np_weight), 1.0)
                self.p = w / w.sum()
            if cfg.k_hard and data.hard_off is None:
                raise ValueError("k_hard needs the hard decoys: Data.read_hard (--hard DIR)")
            self.sim_pool = None                                  # the simulated natural products this copy may draw
            if cfg.sim_share > 0:
                if sim is None:
                    raise ValueError("sim_share needs the simulated spectra: Simulated (--sim DIR, python -m casmi26.zero.simspec)")
                has = np.diff(sim.mol_off) > 0
                free = has & ~sim.mol_blocked if copy == "fold" else has
                self.sim_pool = np.flatnonzero(free & ~sim.mol_extra)
                if not len(self.sim_pool):
                    raise ValueError(f"no simulated natural product the {copy} copy may draw in {sim.cache}")
                self.sim_cfg = replace(cfg, hide_inst=0.0)        # what says a spectrum is simulated is never hidden
                self.sim_p = self.weights(self.sim_pool)
            self.ext_pool, self.ext_p, self.p_ext = None, None, 0.0   # the simulated structures outside the known ones
            self.ext_missing = False                                  # asked for, there, and none this copy may draw
            if sim_extra > 0:
                if self.sim_pool is None:
                    raise ValueError("sim_extra comes on top of sim_share: it needs the simulated natural products as well")
                pool = np.flatnonzero(free & sim.mol_extra)
                if len(pool):
                    self.ext_pool, self.ext_p = pool, self.weights(pool)
                    # never more often than a simulated natural product: a small table is not learnt by heart
                    self.p_ext = min(float(sim_extra), cfg.sim_share * len(pool) / len(self.sim_pool))
                else:      # the set was written without them, the time given to the simulation ran out before them, or the
                    self.ext_missing = True                           # split hides them all: the run goes on without, and says so

        @staticmethod
        def weights(pool: np.ndarray):
            """The chance of every structure of a simulated pool, from the weights simspec gave them; None: the same."""
            if sim.mol_w is None:
                return None
            w = np.maximum(sim.mol_w[pool], 0.0)
            return w / w.sum() if w.sum() > 0 else None

        def hard(self, mol: int, rng) -> np.ndarray:
            """k_hard rows of the hard decoys' table for one molecule (-1 where it has fewer); never, for the fold copy,
            a structure the split hides."""
            a, e = int(data.hard_off[mol]), int(data.hard_off[mol + 1])
            idx = np.arange(a, e)
            if copy == "fold":
                idx = idx[~data.hard_blocked[a:e]]
            out = np.full(cfg.k_hard, -1, np.int64)
            if len(idx) > cfg.k_hard:
                idx = rng.choice(idx, cfg.k_hard, replace=False)
            out[: len(idx)] = idx
            return out

        def sample(self, mol: int, rng) -> dict:
            s = data.tokens(data.train_rows(mol, cfg.max_spec, rng), cfg, rng)
            pos = int(data.mol_known[mol])
            neg = draw_decoys(self.allowed_mass, data.mol_mass[mol], kk, cfg.ppm, rng)
            neg = np.where(neg >= 0, self.allowed[np.maximum(neg, 0)], -1)
            neg[neg == pos] = -1
            s.update(pos=pos, neg=neg, negb=draw_decoys(data.bank_mass, data.mol_mass[mol], kb, cfg.ppm, rng),
                     elem=data.mol_elem[mol])
            if cfg.k_hard:
                s["negh"] = self.hard(mol, rng)
            return s

        def sample_sim(self, j: int, rng) -> dict:
            """A simulated natural product as a training query: its spectra, its own row of the known structures as the
            answer, decoys of its mass window as for a measured molecule. The hard decoys are mined for the training
            file's molecules: it has none."""
            s = sim.tokens(sim.train_rows(j, cfg.max_spec, rng), self.sim_cfg, rng)
            pos, mass = int(sim.mol_known[j]), float(sim.mol_mass[j])
            neg = draw_decoys(self.allowed_mass, mass, kk, cfg.ppm, rng)
            neg = np.where(neg >= 0, self.allowed[np.maximum(neg, 0)], -1)
            neg[neg == pos] = -1
            s.update(pos=pos, neg=neg, negb=draw_decoys(data.bank_mass, mass, kb, cfg.ppm, rng), elem=sim.mol_elem[j])
            if cfg.k_hard:
                s["negh"] = np.full(cfg.k_hard, -1, np.int64)
            if data.sub_code is not None:    # the pieces of a simulated molecule were never cut: the batch keeps the keys, the loss skips them
                s["scode"] = np.full(len(s["mz"]), SUBS_IGNORE, np.int64)
                s["scomp"] = np.zeros((len(s["mz"]), data.sub_comp.shape[1]), np.int8)
            return s

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([seed, info.id if info else 0])
            b = cfg.batch
            while True:  # 8 batches drawn at once and cut by length: less padding, the same samples
                if self.sim_pool is None:
                    samples = [self.sample(int(m), rng) for m in rng.choice(self.pool, 8 * b, p=self.p)]
                else:
                    mols = rng.choice(self.pool, 8 * b, p=self.p)
                    u = rng.random(8 * b)
                    simulated, picks = u < cfg.sim_share, rng.choice(self.sim_pool, 8 * b, p=self.sim_p)
                    if self.ext_pool is not None:
                        extra = (u >= cfg.sim_share) & (u < cfg.sim_share + self.p_ext)
                        picks = np.where(extra, rng.choice(self.ext_pool, 8 * b, p=self.ext_p), picks)
                        simulated = simulated | extra
                    samples = [self.sample_sim(int(j), rng) if f else self.sample(int(m), rng) for m, j, f in zip(mols, picks, simulated)]
                order = np.argsort([len(s["mz"]) for s in samples], kind="stable")
                cuts = [order[i : i + b] for i in range(0, len(order), b)]
                for j in rng.permutation(len(cuts)):
                    yield {k: torch.from_numpy(v) for k, v in collate([samples[i] for i in cuts[j]]).items()}

    return Stream()


# ---- model --------------------------------------------------------------------------------------
def build_model(cfg: Config):
    import torch
    from torch import nn

    class Block(nn.Module):
        """A pre-norm transformer layer whose attention takes a bias for every pair of tokens: the layer of the model
        with pair=1. (torch's own layer reads a float mask as 'masked or not' on its fast path, so it cannot carry one.)"""

        def __init__(self):
            super().__init__()
            d = cfg.d
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, cfg.ff), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.ff, d))
            self.drop = nn.Dropout(cfg.dropout)
            self.w = nn.Parameter(torch.zeros(cfg.heads, cfg.n_freq))   # the cosine terms of the series, per head
            self.v = nn.Parameter(torch.zeros(cfg.heads, cfg.n_freq))   # the sine terms: which of the two is heavier

        def bias(self, sin, cos, pad):
            """[B, heads, T, T]: sum_k w_k cos(f_k (m_i - m_j)) + v_k sin(f_k (m_i - m_j)), from the tokens' own sines and
            cosines [B, T, K] (the cosine and the sine of a difference of two angles), -inf where the key is padding."""
            with torch.autocast(sin.device.type, enabled=False):
                w, v = self.w.float()[None, :, None, :], self.v.float()[None, :, None, :]
                sin, cos = sin.unsqueeze(1), cos.unsqueeze(1)                                    # [B, 1, T, K]
                left = torch.cat([cos * w + sin * v, sin * w - cos * v], -1)                     # what multiplies cos_j, then sin_j
                out = left @ torch.cat([cos, sin], -1).transpose(2, 3)                           # [B, heads, T, 2K] @ [B, 1, 2K, T]
            return out.masked_fill_(pad[:, None, None, :], float("-inf"))

        def forward(self, x, sin, cos, pad):
            b, t, d = x.shape
            q, k, v = self.qkv(self.n1(x)).view(b, t, 3, cfg.heads, d // cfg.heads).permute(2, 0, 3, 1, 4)
            a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=self.bias(sin, cos, pad).to(q.dtype),
                                                           dropout_p=cfg.dropout if self.training else 0.0)
            x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
            return x + self.drop(self.ff(self.n2(x)))

    class Heads(nn.Module):
        """What every body ends in: from the first token's state h, the fingerprint (one head, or unfolded), the
        embedding, the element counts; the candidate's side (mol); the substructure head on the peaks' tokens."""

        def make_heads(self, d):
            if not 0 <= cfg.unfold <= UNFOLD_MAX or cfg.nbits % (1 << cfg.unfold):
                raise ValueError(f"unfold is a number of levels from 0 to {UNFOLD_MAX} that halve the {cfg.nbits} bits, not {cfg.unfold}")
            if cfg.unfold:      # the fingerprint said coarse to fine: the folded ones first, the 4,096 bits last
                sizes = [cfg.nbits >> k for k in range(cfg.unfold, -1, -1)]
                self.fp, self.fp_in = None, nn.Sequential(nn.Linear(d, cfg.fp_hidden), nn.GELU())
                self.levels = nn.ModuleList([nn.Linear(cfg.fp_hidden + (UNFOLD_RANK if i else 0), size) for i, size in enumerate(sizes)])
                self.up = nn.ModuleList([nn.Linear(size, UNFOLD_RANK) for size in sizes[:-1]])
            else:
                self.fp = nn.Sequential(nn.Linear(d, cfg.fp_hidden), nn.GELU(), nn.Linear(cfg.fp_hidden, cfg.nbits))
            self.emb = nn.Linear(d, cfg.emb)
            self.elem = nn.Linear(d, len(ELEMENTS))
            self.mol = nn.Sequential(nn.Linear(cfg.nbits, cfg.mol_hidden), nn.GELU(), nn.Linear(cfg.mol_hidden, cfg.emb))
            self.log_scale_fp = nn.Parameter(torch.zeros(()))
            self.log_scale_emb = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
            # the substructure head, on every peak's own token: one linear layer, so that what it reads has to be in the
            # body and not in a network of its own. Its outputs: the code of the piece, then the piece's composition
            self.norm_peak = nn.LayerNorm(d) if cfg.subs_weight else None
            self.subs = nn.Linear(d, SUBS_CODES + len(fragtree.ELEMENTS)) if cfg.subs_weight else None

        def fingerprint(self, h):
            """(the logits of the coarser levels, coarsest first, the logits of the nbits bits). A level reads the hidden
            state and what the level before it said; a bit starts from its parent's logit, the bit of the coarser level
            it folds into (j modulo that level's size: the coarser logits repeated twice)."""
            if self.fp is not None:
                return [], self.fp(h)
            u = self.fp_in(h)
            said, prev = [], None
            for i, head in enumerate(self.levels):
                if prev is None:
                    logit = head(u)
                else:
                    logit = head(torch.cat([u, self.up[i - 1](torch.sigmoid(prev))], -1)) + prev.repeat(1, 2)
                said.append(logit)
                prev = logit
            return said[:-1], said[-1]

        def outputs(self, h, peak_tokens, peaks: bool, levels: bool):
            coarse, z = self.fingerprint(h)
            out = (z.float(), nn.functional.normalize(self.emb(h).float(), dim=-1), self.elem(h).float())
            if not (peaks or levels):
                return out
            extra = {}
            if peaks:
                if self.subs is None or peak_tokens is None:
                    raise RuntimeError("the model was built without the substructure head (subs_weight 0)")
                said = self.subs(self.norm_peak(peak_tokens)).float()
                extra["peaks"] = (said[..., :SUBS_CODES], said[..., SUBS_CODES:])
            if levels:
                if not coarse:
                    raise RuntimeError("the model was built without the unfolding (unfold 0)")
                extra["levels"] = [c.float() for c in coarse]
            return (*out, extra)

        def mol_embed(self, bits):
            return nn.functional.normalize(self.mol(bits).float(), dim=-1)

    class Encoder(Heads):
        def __init__(self):
            super().__init__()
            d, f = cfg.d, 2 * cfg.n_freq
            lam = torch.logspace(math.log10(cfg.lam_lo), math.log10(cfg.lam_hi), cfg.n_freq, dtype=torch.float64)
            self.register_buffer("freq", 2 * math.pi / lam)
            self.peak = nn.Linear(2 * f + 2, d)
            self.adduct = nn.Embedding(len(ADDUCTS), d)
            self.inst = nn.Embedding(len(INSTRUMENTS) + (1 if cfg.sim_share > 0 else 0), d)   # one value more: a simulated spectrum
            self.energy = nn.Linear(3, d)
            self.first = nn.Linear(f + 1, d)
            # the subformulas (pform): the piece, the loss and the flag on a peak; the formula and its flag on the first token
            self.pf_peak = nn.Linear(2 * len(ELEMENTS) + 1, d) if cfg.pform else None
            self.pf_first = nn.Linear(len(ELEMENTS) + 1, d) if cfg.pform else None
            self.cls = nn.Parameter(torch.zeros(d))
            self.norm_in = nn.LayerNorm(d)
            if cfg.pair:
                self.blocks = nn.ModuleList([Block() for _ in range(cfg.layers)])
            else:
                layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, activation="gelu", batch_first=True, norm_first=True)
                self.body = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.make_heads(d)

        def sinus(self, x):
            phase = x.double().unsqueeze(-1) * self.freq
            return torch.cat([phase.sin(), phase.cos()], -1).float()

        def forward(self, mz, nl, it, ad, en, ins, mask, mass, nspec, peaks: bool = False, levels: bool = False, pf=None, pfp=None):
            """(fingerprint logits [B, nbits], embedding [B, emb] of unit length, element counts [B, E]); with peaks or
            levels a fourth value, a dict: "peaks", (the code logits [B, T, 4], the composition [B, T, E']) of every
            peak; "levels", the logits of the folded fingerprints the unfolding says first, coarsest first."""
            it = it.float().clamp(min=0)
            known = (en >= 0).float()
            e = torch.log1p(en.float().clamp(min=0)) / 5
            x = self.peak(torch.cat([self.sinus(mz), self.sinus(nl), it.sqrt().unsqueeze(-1),
                                     (torch.log10(it + 1e-3) / 3 + 1).unsqueeze(-1)], -1))
            shown = (ins >= 0).unsqueeze(-1)                       # -1: the instrument is hidden (training only)
            x = x + self.adduct(ad) + self.inst(ins.clamp(min=0)) * shown + self.energy(torch.stack([known, e * known, e * e * known], -1))
            first = self.first(torch.cat([self.sinus(mass), (nspec.float() / 8).unsqueeze(-1)], -1)) + self.cls
            if self.pf_peak is not None:
                if pf is None or pfp is None:
                    raise RuntimeError("the model reads the peaks' subformulas (pform 1) and the batch has none")
                x = x + self.pf_peak(pf.float())
                first = first + self.pf_first(pfp.float())
            x = self.norm_in(torch.cat([first.unsqueeze(1), x], 1))
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
            if cfg.pair:
                phase = torch.cat([mass.double().unsqueeze(1), mz.double()], 1).unsqueeze(-1) * self.freq
                sin, cos = phase.sin().float(), phase.cos().float()
                for block in self.blocks:
                    x = block(x, sin, cos, pad)
            else:
                x = self.body(x, src_key_padding_mask=pad)
            h = self.norm(x[:, 0])
            return self.outputs(h, x[:, 1:], peaks, levels)        # the peaks' own tokens, the first one left out

    class DreamsEncoder(Heads):
        """DreaMS's pretrained transformer as the body (casmi26.zero.dreams), the heads of ours on its precursor token.
        A query's peaks (up to 8 spectra, read as one) become DreaMS's input: the 60 strongest in m/z order, relative
        intensities, the precursor first at intensity 1.1. What DreaMS was never told (adduct, instrument, collision
        energy, how many spectra) is added to its state through layers that start at zero: at the first step the model
        is DreaMS as it was pretrained, with heads of ours."""

        def __init__(self):
            super().__init__()
            from casmi26.zero import dreams as zd

            sk = json.loads(cfg.dreams)
            self.net = zd.DreamsNet({k: torch.zeros(s) for k, s in sk["shapes"].items()}, sk["args"])  # its weights: load_dreams, or the checkpoint
            d = self.net.d_model
            self.n_peaks, self.prec_intens = zd.N_PEAKS, zd.PREC_INTENS
            self.adduct = nn.Embedding(len(ADDUCTS), d)
            self.inst = nn.Embedding(len(INSTRUMENTS) + (1 if cfg.sim_share > 0 else 0), d)
            self.energy = nn.Linear(3, d)
            self.count = nn.Linear(1, d)
            for layer in (self.adduct, self.inst, self.energy, self.count):
                for p in layer.parameters():
                    nn.init.zeros_(p)
            self.norm = nn.LayerNorm(d)
            self.make_heads(d)

        def spectrum(self, mz, nl, it, mask):
            """[B, 61, 2]: the query as DreaMS's preprocessing makes one spectrum (casmi26.zero.dreams.tokens)."""
            b, t = mz.shape
            n = self.n_peaks
            it = it.float()
            valid = mask & (it > 0) & (mz > 0)
            k = min(n, t)
            top_it, idx = torch.where(valid, it, torch.full_like(it, -1.0)).topk(k, dim=1)
            top_mz = mz.gather(1, idx).float()
            keep = top_it > 0
            order = torch.where(keep, top_mz, torch.full_like(top_mz, float("inf"))).argsort(1)
            top_mz, top_it, keep = top_mz.gather(1, order), top_it.gather(1, order), keep.gather(1, order)
            top_it = top_it.clamp(min=0) * keep
            top_it = top_it / top_it.amax(1, keepdim=True).clamp(min=1e-12)
            spec = torch.zeros((b, n + 1, 2), dtype=torch.float32, device=mz.device)
            spec[:, 0, 0] = ((mz[:, 0] + nl[:, 0]) * mask[:, 0]).float()   # the precursor m/z of the query's first spectrum
            spec[:, 0, 1] = self.prec_intens * mask[:, 0].float()
            spec[:, 1 : k + 1, 0] = top_mz * keep
            spec[:, 1 : k + 1, 1] = top_it
            return spec

        def forward(self, mz, nl, it, ad, en, ins, mask, mass, nspec, peaks: bool = False, levels: bool = False, pf=None, pfp=None):
            if peaks:
                raise RuntimeError("DreaMS's body has no substructure head: its tokens are not the query's peaks")
            _, hidden = self.net(self.spectrum(mz, nl, it, mask))
            e0 = en[:, 0].float()
            known = (e0 >= 0).float()
            e = torch.log1p(e0.clamp(min=0)) / 5
            shown = (ins[:, 0] >= 0).unsqueeze(-1)
            said = (self.adduct(ad[:, 0]) + self.inst(ins[:, 0].clamp(min=0)) * shown
                    + self.energy(torch.stack([known, e * known, e * e * known], -1)) + self.count((nspec.float() / 8).unsqueeze(-1)))
            return self.outputs(self.norm(hidden + said), None, False, levels)

    if cfg.body == "dreams":
        if not cfg.dreams:
            raise ValueError("body dreams needs DreaMS's architecture in cfg.dreams (dreams_skeleton of dreams_ssl.pt: --dreams FILE)")
        if cfg.subs_weight or cfg.pair or getattr(cfg, "pform", 0):
            raise ValueError("body dreams has neither the substructure head (subs_weight), the pair attention (pair) nor the subformulas (pform)")
        return DreamsEncoder()
    if cfg.body != "own":
        raise ValueError(f"body is 'own' or 'dreams', not {cfg.body!r}")
    return Encoder()


def dreams_skeleton(path) -> str:
    """cfg.dreams: what builds DreaMS's network without its weights (their names and shapes, its plain arguments), so
    that a checkpoint of ours is a model by itself, on Kaggle too."""
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if "state" not in ck or "args" not in ck:
        raise ValueError(f"{path}: not a model of casmi26.zero.dreams (python -m casmi26.zero.dreams convert)")
    plain = {k: v for k, v in ck["args"].items() if isinstance(v, (bool, int, float, str, list)) or v is None}
    return json.dumps({"shapes": {k: list(v.shape) for k, v in ck["state"].items()}, "args": plain}, sort_keys=True)


def load_dreams(model, path) -> int:
    """DreaMS's pretrained weights into the body of a model built with body dreams; the number of tensors."""
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    want = {k: v for k, v in ck["state"].items() if k != "fourier_enc.Fourier frequencies"}
    missing, unexpected = model.net.load_state_dict(want, strict=False)
    if missing or unexpected:
        raise ValueError(f"{path} does not fit the body: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return len(want)


def to_device(batch: dict, dev) -> dict:
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def run_model(model, b: dict, peaks: bool = False, levels: bool = False):
    more = {"pf": b["pf"], "pfp": b["pfp"]} if "pf" in b else {}     # the subformulas: a model without pform leaves them
    return model(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"], peaks, levels, **more)


def mine_bank(model, z, e, pool, answer_fp, bank_fp, keep: int, max_sim: float = 0.9, chunk: int = 32, top: int | None = None):
    """--mine: of every query's pool of PubChem structures (rows of bank_fp, -1 where it has none), the `keep` the model
    ranks highest as it is now, by the score the lists read (the fingerprint's and the embedding's, each over its spread
    in that query's pool). A structure whose Tanimoto to the answer is above max_sim is never kept: it is a tautomer of
    it, or the answer under another key, and the loss would teach the model to push the answer down. No gradient flows.
    Gives the rows kept ([n, keep], -1 where the pool held fewer) and the share of them the model puts above the
    answer, which is the number to watch: it falls as the model learns to tell them apart. top: only that many of the
    `keep` are the model's (the first columns); the others are drawn at random from the rest of the pool (any structure
    of it but the answer's twin, which the loss masks), as without mining (--mine-known)."""
    import torch

    out = torch.full((len(pool), keep), -1, dtype=pool.dtype, device=pool.device)
    top = keep if top is None else max(0, min(int(top), keep))
    above = []
    with torch.no_grad():
        for i in range(0, len(pool), chunk):
            p = pool[i : i + chunk]
            bits = zfp.unpack(bank_fp[p.clamp(min=0)])                        # [c, pool, nbits]
            ans = zfp.unpack(answer_fp[i : i + chunk])                        # [c, nbits]
            inter = torch.einsum("cpn,cn->cp", bits, ans)
            tani = inter / (bits.sum(-1) + ans.sum(-1, keepdim=True) - inter).clamp(min=1.0)
            ok = (p >= 0) & (tani <= max_sim)
            zz, ee = z[i : i + chunk].detach().float(), e[i : i + chunk].detach().float()
            s_fp = torch.einsum("cpn,cn->cp", bits, zz)
            s_emb = torch.einsum("cpd,cd->cp", model.mol_embed(bits).float(), ee)
            w = ok.float()
            n = w.sum(-1).clamp(min=2.0)

            def spread(s):
                mu = (s * w).sum(-1) / n
                return (((s - mu[:, None]) ** 2 * w).sum(-1) / (n - 1)).sqrt().clamp(min=1e-6)

            sf, se = spread(s_fp), spread(s_emb)
            both = (s_fp / sf[:, None] + s_emb / se[:, None]).masked_fill(~ok, float("-inf"))
            k = min(top, both.shape[1])
            best, idx = both.topk(k, dim=1)
            fin = torch.isfinite(best)
            out[i : i + chunk, :k] = torch.gather(p, 1, idx).masked_fill(~fin, -1)
            if keep > top:                                    # the rest at random, of what the model did not choose
                free = (p >= 0).scatter(1, idx, torch.zeros_like(fin)) if k else (p >= 0)
                r = torch.rand(p.shape, device=p.device).masked_fill(~free, -1.0)
                kr = min(keep - top, p.shape[1])
                rv, ridx = r.topk(kr, dim=1)
                out[i : i + chunk, top : top + kr] = torch.gather(p, 1, ridx).masked_fill(rv < 0, -1)
            a_fp = (ans * zz).sum(-1)
            a_emb = (model.mol_embed(ans).float() * ee).sum(-1)
            answer = a_fp / sf + a_emb / se
            above.append(((best > answer[:, None]) & fin).float().sum() / fin.float().sum().clamp(min=1.0))
    return out, (torch.stack(above).mean() if above else z.new_zeros(()))


def losses(model, b: dict, known_fp, bank_fp, bit_w, cfg: Config, amp: bool, hard_fp=None, mine: bool = False,
           mine_sim: float = 0.9, mine_known: int = 0):
    import torch
    import torch.nn.functional as F

    dev = b["mz"].device
    hard = None
    if "negh" in b and hard_fp is not None and len(hard_fp):     # the table stays where it is (in memory): only the rows drawn move
        hard = hard_fp[b["negh"].clamp(min=0).to(hard_fp.device)].to(dev, non_blocking=True)
    said = cfg.subs_weight > 0 and "scode" in b
    unfolded = getattr(cfg, "unfold", 0) > 0
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        out = run_model(model, b, said, unfolded)
        z, e, el = out[:3]
        extra = out[3] if len(out) > 3 else {}
        negb, mined = b["negb"], None
        if negb.shape[1] > cfg.k_bank:                           # --mine: a pool was drawn, of which k_bank are decoys
            if mine and len(bank_fp):
                negb, mined = mine_bank(model, z, e, negb, known_fp[b["pos"].clamp(min=0)], bank_fp, cfg.k_bank, mine_sim)
            else:                                                # the warm-up: the pool's first k_bank, drawn at random
                negb = negb[:, : cfg.k_bank]
        neg, mined_known = b["neg"], None
        if neg.shape[1] > cfg.k_known:                           # --mine-known: the same for the known decoys
            if mine_known > 0:
                neg, mined_known = mine_bank(model, z, e, neg, known_fp[b["pos"].clamp(min=0)], known_fp, cfg.k_known, mine_sim,
                                             top=mine_known)
            else:
                neg = neg[:, : cfg.k_known]
        cand = torch.cat([b["pos"].unsqueeze(1), neg], 1)
        packed = known_fp[cand.clamp(min=0)]
        valid = cand >= 0
        if negb.shape[1] and len(bank_fp):
            packed = torch.cat([packed, bank_fp[negb.clamp(min=0)]], 1)
            valid = torch.cat([valid, negb >= 0], 1)
        if hard is not None:
            packed = torch.cat([packed, hard], 1)
            valid = torch.cat([valid, b["negh"] >= 0], 1)
        twin = (packed[:, 1:] == packed[:, :1]).all(-1)          # a decoy with the answer's fingerprint is not a decoy
        valid[:, 1:] &= ~twin
        bits = zfp.unpack(packed)
        me = model.mol_embed(bits)
    target = torch.zeros(len(z), dtype=torch.long, device=dev)
    s_fp = torch.einsum("bcn,bn->bc", bits, z) * model.log_scale_fp.exp()
    l_fp = F.cross_entropy(s_fp.masked_fill(~valid, -1e4), target)
    scale = model.log_scale_emb.exp().clamp(max=100.0)
    s_emb = torch.einsum("bcd,bd->bc", me, e) * scale
    other = (e @ me[:, 0].T) * scale                             # the batch's other answers
    same = (packed[:, :1, :] == packed[:, 0].unsqueeze(0)).all(-1)  # the same molecule, or one with its fingerprint
    l_emb = F.cross_entropy(torch.cat([s_emb.masked_fill(~valid, -1e4), other.masked_fill(same, -1e4)], 1), target)
    y = bits[:, 0]
    p = torch.sigmoid(z)
    pt = torch.where(y > 0, p, 1 - p)
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") * (1 - pt).pow(1.5)
    l_bit = (bce * torch.where(y > 0, bit_w, torch.ones_like(bit_w))).mean() * 4.0
    l_el = F.mse_loss(el, b["elem"].float())
    total = l_fp + l_emb + cfg.bit_weight * l_bit + cfg.elem_weight * l_el
    parts = {"fp": l_fp.detach(), "emb": l_emb.detach(), "bit": l_bit.detach(), "elem": l_el.detach()}
    if mined is not None:
        parts["mine"] = mined
    if mined_known is not None:
        parts["mine_known"] = mined_known
    if unfolded:     # every folded level against the answer's fingerprint folded as much: the Morgan fingerprint of that size
        each = []
        for logit in extra["levels"]:
            y_k = y.view(len(y), -1, logit.shape[-1]).amax(1)   # bit j of the folded one: bit j or j + size or j + 2 size ...
            p_k = torch.sigmoid(logit)
            pt_k = torch.where(y_k > 0, p_k, 1 - p_k)
            each.append((F.binary_cross_entropy_with_logits(logit, y_k, reduction="none") * (1 - pt_k).pow(1.5)).mean())
        l_unf = torch.stack(each).mean() * 4.0
        total = total + cfg.bit_weight * l_unf
        parts["unf"] = l_unf.detach()
    if said:
        code, comp = extra["peaks"]
        t = b["scode"]
        known = t != SUBS_IGNORE                                 # a padded peak, or a simulated one, says nothing
        l_code = F.cross_entropy(code.reshape(-1, SUBS_CODES), t.reshape(-1), ignore_index=SUBS_IGNORE) \
            if bool(known.any()) else z.new_zeros(())
        seen = known & (t > 0)                                   # the composition only where a piece explains the peak
        l_comp = F.smooth_l1_loss(comp[seen], torch.log1p(b["scomp"].float())[seen]) if bool(seen.any()) else z.new_zeros(())
        total = total + cfg.subs_weight * (l_code + l_comp)
        parts["code"], parts["comp"] = l_code.detach(), l_comp.detach()
    return total, parts


# ---- evaluation ---------------------------------------------------------------------------------
def embed(model, data: Data, mols: np.ndarray, cfg: Config, dev, amp: bool, batch: int = 256, rng=None):
    """(z [n, nbits] float32, e [n, emb] float32, query mass [n]) of the molecules' offline queries, on the CPU. With
    rng: of a random query of each as the training draws them (some of its spectra, of one library), not augmented."""
    import torch

    queries = [data.tokens(data.query_rows(int(m), cfg.max_spec) if rng is None else data.train_rows(int(m), cfg.max_spec, rng), cfg) for m in mols]
    order = np.argsort([len(q["mz"]) for q in queries], kind="stable")
    z = np.zeros((len(mols), cfg.nbits), np.float32)
    e = np.zeros((len(mols), cfg.emb), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            b = to_device({k: torch.from_numpy(v) for k, v in collate([queries[j] for j in idx]).items()}, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                zz, ee, _ = run_model(model, b)
            z[idx], e[idx] = zz.cpu().numpy(), ee.cpu().numpy()
    return z, e, np.array([q["mass"] for q in queries])


def places(z: np.ndarray, truth: np.ndarray) -> dict:
    """What the conditions a generator would be shown hold (casmi26.zero.gen.condition_from_logits), medians over the
    molecules: the places filled, the true bits among them, the share of the molecule's bits that is."""
    from casmi26.zero import gen

    filled, true, share = [], [], []
    for zz, t in zip(z, truth):
        bits, _ = gen.condition_from_logits(zz)
        on = np.flatnonzero(t)
        hit = int(np.isin(bits, on).sum())
        filled.append(len(bits)); true.append(hit); share.append(hit / max(len(on), 1))
    med = lambda v: float(np.median(v)) if len(v) else 0.0  # noqa: E731
    return {"n": len(filled), "filled": med(filled), "true": med(true), "share": med(share)}


def write_held(model, data: Data, held: np.ndarray, known_fp, cfg: Config, dev, amp: bool, out: Path, draws: int = 4, seed: int = 0,
               chunk: int = 4096, extra: dict | None = None) -> dict:
    """held_cond.npz: for every held molecule, `draws` conditions as casmi26.zero.gen reads them (bits [n, draws,
    MAX_BITS] with -1 where a place is empty, their buckets, the query's mass): the first of its offline query, the
    others of random queries. Returns what the first ones hold (places)."""
    from casmi26.zero import gen

    rng = np.random.default_rng(seed + 77)
    n = len(held)
    bits = np.full((n, draws, gen.MAX_BITS), -1, np.int16)
    buckets = np.zeros((n, draws, gen.MAX_BITS), np.uint8)
    mass = np.zeros((n, draws), np.float64)
    stats = {"filled": [], "true": [], "share": []}
    for a in range(0, n, chunk):
        idx = held[a : a + chunk]
        truth = zfp.unpack(known_fp[data.mol_known[idx]].cpu().numpy())
        for d in range(draws):
            z, _, qm = embed(model, data, idx, cfg, dev, amp, rng=None if d == 0 else rng)
            mass[a : a + len(idx), d] = qm
            for j, zz in enumerate(z):
                b, k = gen.condition_from_logits(zz)
                bits[a + j, d, : len(b)], buckets[a + j, d, : len(b)] = b, k
                if d == 0:
                    hit = int(np.isin(b, np.flatnonzero(truth[j])).sum())
                    stats["filled"].append(len(b)); stats["true"].append(hit); stats["share"].append(hit / max(int(truth[j].sum()), 1))
        log(f"held molecules: {min(a + chunk, n):,} of {n:,} written")
    np.savez_compressed(Path(out) / "held_cond.npz", mol=data.mols["mol"].to_numpy(dtype=object)[held].astype(str), bits=bits, buckets=buckets, mass=mass,
             **{k: np.asarray(v) for k, v in (extra or {}).items()})
    med = lambda v: float(np.median(v)) if len(v) else 0.0  # noqa: E731
    return {"n": n, "draws": draws, "filled": med(stats["filled"]), "true": med(stats["true"]), "share": med(stats["share"])}


def held_whole(cache, folds, hold: str, members: list, out, draws: int = 4, seed: int = 0, device: str | None = None, panel_pred=None,
               chunk: int = 2048) -> dict:
    """OUT/held_cond_P.npz for part P of a cross-fit, by several encoders read as one. members: folders that hold the
    enc_fold.pt and enc_fold.json of a copy trained with this very --hold (a copy that saw the part is refused). Every
    member reads the same queries (the offline one, then draws - 1 random ones, the same for all), and the conditions
    are those of the whole's logits, z' = sum a_i z_i / sum a_i with a_i each member's scale (casmi26.zero.ensemble).
    panel_pred: the panel predictions of the whole that Kaggle reads (its panel_pred_fold.npz): what a condition holds
    there is said next to what it holds for the held molecules. The file has the names and the layout of write_held's."""
    import torch

    from casmi26.zero import gen

    try:
        part, parts = (int(x) for x in str(hold).split("/"))
    except ValueError:
        raise ValueError(f"--hold is PART/PARTS (0/2: the first of two halves), not {hold!r}") from None
    if not (parts >= 2 and 0 <= part < parts):
        raise ValueError(f"--hold is PART/PARTS with PART from 0 to PARTS-1, not {hold!r}")
    if len(members) < 2:
        raise ValueError("--members names two folders or more: one encoder's conditions are written by its own training (--hold)")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda"
    data = Data(cache)
    known_fp = torch.from_numpy(np.load(Path(cache) / "known_fp.npy")).to(dev)
    held = np.flatnonzero(data.read_parts(folds, parts) == part)
    if not len(held):
        raise ValueError(f"part {part} of {parts} holds no training molecule")
    models, names = [], []
    for folder in members:
        folder = Path(folder)
        note = json.loads((folder / "enc_fold.json").read_text()).get("held") or {}
        if (note.get("part"), note.get("parts")) != (part, parts):
            raise ValueError(f"{folder}: its copy was not trained without part {part} of {parts} (enc_fold.json says "
                             f"{note.get('part')} of {note.get('parts')}): it saw the molecules it would be asked about")
        if note.get("n") not in (None, len(held)):
            raise ValueError(f"{folder}: its copy held {note.get('n'):,} molecules out and this cache's part {part} has {len(held):,}: "
                             "the cache is not the one it was trained with")
        state = torch.load(folder / "enc_fold.pt", map_location="cpu", weights_only=False)
        cfg = Config(**state["cfg"])
        if cfg.nbits != zfp.NBITS:
            raise ValueError(f"{folder}: an encoder of {cfg.nbits} bits")
        model = build_model(cfg).to(dev)
        model.load_state_dict(state["model"])
        model.requires_grad_(False)
        models.append((model, cfg, float(state["model"]["log_scale_fp"].detach().exp())))
        names.append(folder.parent.name + "/" + folder.name)
    spec = {cfg.max_spec for _, cfg, _ in models}
    if len(spec) > 1:
        raise ValueError(f"the members read queries of different sizes (max_spec {sorted(spec)}): they cannot be asked the same queries")
    a = np.array([x for _, _, x in models], np.float64)
    share = a / a.sum()
    log(f"part {part} of {parts}: {len(held):,} held molecules, {len(models)} members read as one (shares of the logit "
        + ", ".join(f"{n} {w:.3f}" for n, w in zip(names, share)) + f"), {draws} conditions each, on {dev}")

    n = len(held)
    bits = np.full((n, draws, gen.MAX_BITS), -1, np.int16)
    buckets = np.zeros((n, draws, gen.MAX_BITS), np.uint8)
    mass = np.zeros((n, draws), np.float64)
    stats = {k: {"filled": [], "true": [], "share": []} for k in ["whole", *names]}

    def count(key: str, z: np.ndarray, truth: np.ndarray) -> None:
        for zz, t in zip(z, truth):
            b, _ = gen.condition_from_logits(zz)
            hit = int(np.isin(b, np.flatnonzero(t)).sum())
            stats[key]["filled"].append(len(b)); stats[key]["true"].append(hit); stats[key]["share"].append(hit / max(int(t.sum()), 1))

    for start in range(0, n, chunk):
        idx = held[start : start + chunk]
        truth = zfp.unpack(known_fp[data.mol_known[idx]].cpu().numpy())
        for d in range(draws):
            z = np.zeros((len(idx), zfp.NBITS), np.float64)
            for (model, cfg, _), w, name in zip(models, share, names):
                rng = None if d == 0 else np.random.default_rng([seed + 77, start, d])       # the same queries for every member
                zi, _, qm = embed(model, data, idx, cfg, dev, amp, rng=rng)
                z += w * zi
                if d == 0:
                    count(name, zi, truth)
            mass[start : start + len(idx), d] = qm
            for j, zz in enumerate(z):
                b, k = gen.condition_from_logits(zz)
                bits[start + j, d, : len(b)], buckets[start + j, d, : len(b)] = b, k
            if d == 0:
                count("whole", z, truth)
        log(f"held molecules: {min(start + chunk, n):,} of {n:,} written")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"held_cond_{part}.tmp.npz"
    np.savez_compressed(tmp, mol=data.mols["mol"].to_numpy(dtype=object)[held].astype(str), bits=bits, buckets=buckets, mass=mass,
                        part=part, parts=parts, members=np.array(names), shares=share)
    tmp.replace(out / f"held_cond_{part}.npz")
    med = lambda v: float(np.median(v)) if len(v) else 0.0  # noqa: E731
    res = {"part": part, "parts": parts, "n": n, "draws": draws, "members": names, "shares": [round(float(x), 4) for x in share],
           "whole": {k: med(v) for k, v in stats["whole"].items()}, "alone": {m: {k: med(v) for k, v in stats[m].items()} for m in names}}
    if panel_pred is not None:                                 # what a condition of the whole Kaggle reads holds for the panel
        pred = np.load(panel_pred, allow_pickle=False)
        row = {str(m): j for j, m in enumerate(pred["mol"])}
        mol_names = data.mols["mol"].to_numpy(dtype=object).astype(str)
        has = (data.mol_known >= 0) & np.isin(data.mol_role, PANEL)
        use = [(i, row[mol_names[i]]) for i in np.flatnonzero(has) if mol_names[i] in row]
        if use:
            truth = zfp.unpack(known_fp[data.mol_known[[i for i, _ in use]]].cpu().numpy())
            res["panel"] = places(pred["z"][[j for _, j in use]].astype(np.float32), truth)
    (out / f"held_whole_{part}.json").write_text(json.dumps(res, indent=1) + "\n")
    for line in held_lines(res):
        print(line, flush=True)
    return res


def held_lines(res: dict) -> list[str]:
    cell = lambda d: f"{d['true']:.0f} true bits of {d['filled']:.0f} places filled ({d['share']:.0%} of the molecule's)"  # noqa: E731
    out = [f"ZENC held whole, part {res['part']} of {res['parts']}: {res['n']:,} training molecules no member saw, {res['draws']} conditions "
           f"each, {len(res['members'])} members read as one | what a condition holds (medians): the held molecules {cell(res['whole'])}"
           + (f" | the panel by the whole Kaggle reads ({res['panel']['n']:,}) {cell(res['panel'])}" if res.get("panel") else "")]
    out.append("ZENC held whole, each member alone: " + "; ".join(f"{m} {cell(d)}" for m, d in res["alone"].items()))
    return out


def _rank(score, true_pos: int, competitor) -> float:
    s = score[true_pos]
    return 1.0 + float((score[competitor] > s).sum()) + 0.5 * float((score[competitor] == s).sum())


def rank_answers(model, data: Data, known_fp, bank_fp, mols: np.ndarray, z, e, mass, cfg: Config, dev) -> pd.DataFrame:
    """Where the answer lands among the candidates of its mass window: the known structures (training file and
    COCONUT: every one, also the panel's), then with the PubChem bank's structures added. A candidate with the
    answer's fingerprint is the answer. `inf` when the query's mass window does not hold the answer."""
    import torch

    rows = []
    model.eval()
    with torch.no_grad():
        for i, m in enumerate(mols):
            t = int(data.mol_known[m])
            lo, hi = window(data.known_mass, mass[i], cfg.ppm)
            blo, bhi = window(data.bank_mass, mass[i], cfg.ppm)
            rec = {"mol": int(m), "role": data.mol_role[m], "fold": int(data.mol_fold[m]), "n_known": hi - lo, "n_bank": bhi - blo,
                   "in_window": lo <= t < hi}
            if not rec["in_window"]:
                rec.update({col: np.inf for col in RANKS})
                rows.append(rec)
                continue
            packed = torch.cat([known_fp[lo:hi], bank_fp[blo:bhi]]) if bhi > blo else known_fp[lo:hi]
            bits = zfp.unpack(packed)
            zi, ei = torch.from_numpy(z[i]).to(dev), torch.from_numpy(e[i]).to(dev)
            s_fp = bits @ zi
            s_emb = model.mol_embed(bits) @ ei
            both = s_fp / s_fp.std().clamp(min=1e-6) + s_emb / s_emb.std().clamp(min=1e-6) if len(bits) > 1 else s_fp
            tp = t - lo
            rival = ~(packed == packed[tp]).all(-1)
            first = torch.zeros(len(bits), dtype=torch.bool, device=dev)
            first[: hi - lo] = True
            for name, s in (("fp", s_fp), ("emb", s_emb), ("both", both)):
                rec[f"{name}_known"] = _rank(s, tp, rival & first)
                rec[f"{name}_all"] = _rank(s, tp, rival)
            rows.append(rec)
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame) -> dict:
    out = {}
    for role, g in list(r.groupby("role")) + [("every", r)]:
        if not len(g):
            continue
        d = {"n": int(len(g)), "in_window": round(float(g["in_window"].mean()), 4),
             "known_median": float(g["n_known"].median()), "bank_median": float(g["n_bank"].median())}
        for col in RANKS:
            rank = g[col].to_numpy(np.float64)
            d[col] = {"top1": round(float((rank < 1.5).mean()), 4), "mrr25": round(float(np.where(rank <= 25, 1 / rank, 0).mean()), 4),
                      "hit25": round(float((rank <= 25).mean()), 4), "hit200": round(float((rank <= 200).mean()), 4)}
        out[str(role)] = d
    return out


def table(summary: dict, title: str) -> list[str]:
    """The panel table as log lines (each starts with ZENC, the word to grep for)."""
    lines = [f"ZENC {title}: rank of the answer in its +-10 ppm mass window, as top1 / MRR@25 / in the first 25",
             f"ZENC {'role':7} {'n':>5} {'in win':>6} {'known':>6} {'bank':>6} | {'fp, known':>17} | {'emb, known':>17} | {'both, known':>17} | "
             f"{'fp, +bank':>17} | {'emb, +bank':>17} | {'both, +bank':>17}"]
    for role, d in summary.items():
        cell = lambda c: f"{d[c]['top1']:.3f} {d[c]['mrr25']:.3f} {d[c]['hit25']:.3f}"  # noqa: E731
        lines.append(f"ZENC {role:7} {d['n']:>5} {d['in_window']:>6.3f} {d['known_median']:>6.0f} {d['bank_median']:>6.0f} | "
                     + " | ".join(f"{cell(c):>17}" for c in ("fp_known", "emb_known", "both_known", "fp_all", "emb_all", "both_all")))
    return lines


def curve_lines(res: dict) -> list[str]:
    points = [f"{p['minutes']:.0f}' {p['score']:.3f}" for p in res.get("curve", []) if "fp" in p]
    lines = [f"ZENC {res['copy']} copy: {res['steps']:,} steps in {res['minutes']:.0f} minutes ({res['parameters'] / 1e6:.0f}M parameters)"]
    if points:
        lines.append("ZENC margin MRR@25 over time (the checkpoint is chosen on it): " + ", ".join(points))
    h = res.get("held")
    if h:
        cell = lambda d: f"{d['true']:.0f} true bits of {d['filled']:.0f} places filled ({d['share']:.0%} of the molecule's)"  # noqa: E731
        lines.append(f"ZENC held, part {h['part']} of {h['parts']}: {h['n']:,} training molecules this copy never saw, {h['draws']} conditions each, "
                     f"at step {h['step']:,} | what a condition holds (medians): the held molecules {cell(h)}"
                     + (f" | the panel ({res['panel_places']['n']:,}) {cell(res['panel_places'])}" if res.get("panel_places") else ""))
    return lines


# ---- training -----------------------------------------------------------------------------------
def gpu_memory(dev) -> str:
    """The most memory the training took on its GPU, for the log (nothing on a CPU, or when torch cannot say)."""
    import torch

    if dev.type != "cuda":
        return ""
    try:
        return (f"GPU memory: peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB of "
                f"{torch.cuda.get_device_properties(dev).total_memory / 2**30:.1f}")
    except Exception:  # noqa: BLE001 - a line of the log is not worth a night's training
        return ""


def train(cache, out, copy: str = "fold", minutes: float = 300.0, steps: int = 0, workers: int = 8, seed: int = 0,
          cfg: Config | None = None, device: str | None = None, eval_minutes: float = 20.0, select: int = 1500,
          log_every: int = 200, hard=None, folds=None, until: int = 0, sim=None, hold: str = "", hold_draws: int = 4,
          sim_extra: float = 0.0, subs=None, dreams=None, train_eval: int = 0, patience: int = 0, stop_file=None,
          finish: bool = False, mine_pool: int = 0, mine_sim: float = 0.9, mine_known_pool: int = 0,
          mine_known_share: float = 0.5, pform=None) -> dict:
    """pform: the folder of casmi26.zero.pform (its cache/ and, with simulated spectra, sim-COPY/): the model reads the
    peaks' subformulas (cfg.pform = 1).
    finish: no training. The best checkpoint a fold copy cut short left in OUT (enc_fold.pt, the same options) is
    scored as the end of a run is: the margin, the panel, enc_fold.json; metrics.csv is kept and gets its last row."""
    import torch

    if copy not in ("fold", "all"):
        raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
    cfg = cfg or Config()
    h_part = h_parts = 0
    if hold:
        try:
            h_part, h_parts = (int(x) for x in str(hold).split("/"))
        except ValueError:
            raise ValueError(f"--hold is PART/PARTS (0/2: the first of two halves), not {hold!r}") from None
        if not (h_parts >= 2 and 0 <= h_part < h_parts):
            raise ValueError(f"--hold is PART/PARTS with PART from 0 to PARTS-1, not {hold!r}")
        if copy != "fold" or folds is None or cfg.k_hard or cfg.sim_share > 0 or sim_extra > 0:
            raise ValueError("--hold is for the fold copy, with the split (--folds SPLIT), without hard decoys and without simulated spectra")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if copy == "all":                                          # an earlier run's checkpoints would mislead `pick`
        for old in out.glob("enc_all*.pt"):
            old.unlink()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    data = Data(cache)
    known_fp = torch.from_numpy(np.load(Path(cache) / "known_fp.npy")).to(dev)
    bank_fp = torch.from_numpy(np.load(Path(cache) / "bank_fp.npy")).to(dev)
    if cfg.k_hard and hard is None:
        raise ValueError("k_hard > 0 needs the table of the hard decoys (--hard DIR, python -m casmi26.zero.hard)")
    if cfg.np_weight != 1.0 and folds is None:
        raise ValueError("np_weight needs the split, which says which molecules are natural products (--folds SPLIT)")
    if not 0 <= cfg.sim_share < 1:
        raise ValueError(f"sim_share is a chance below 1, not {cfg.sim_share}")
    if cfg.sim_share > 0 and sim is None:
        raise ValueError("sim_share > 0 needs the simulated spectra (--sim DIR, python -m casmi26.zero.simspec)")
    if sim_extra and not (cfg.sim_share > 0 and 0 < sim_extra and cfg.sim_share + sim_extra < 1):
        raise ValueError(f"sim_extra is a chance on top of sim_share (above 0, the two below 1), not {sim_extra} with sim_share {cfg.sim_share}")
    if cfg.subs_weight < 0:
        raise ValueError(f"subs_weight is a weight, not {cfg.subs_weight}")
    if not 0 <= cfg.unfold <= UNFOLD_MAX:
        raise ValueError(f"unfold is a number of levels from 0 to {UNFOLD_MAX}, not {cfg.unfold}")
    if cfg.subs_weight > 0 and subs is None:
        raise ValueError("subs_weight > 0 needs the substructure labels (--subs DIR, python -m casmi26.zero.subs)")
    if cfg.body not in ("own", "dreams"):
        raise ValueError(f"body is 'own' or 'dreams', not {cfg.body!r}")
    if dreams is not None and cfg.body != "dreams":
        raise ValueError("--dreams FILE is DreaMS's weights for --body dreams")
    if pform is not None:
        cfg = replace(cfg, pform=1)
    if cfg.pform and pform is None:
        raise ValueError("pform 1 needs the subformulas of the peaks (--pform DIR, python -m casmi26.zero.pform)")
    if cfg.pform and cfg.body != "own":
        raise ValueError("--pform is for the body of this file (body own)")
    if cfg.body == "dreams":
        if dreams is None:
            raise ValueError("body dreams needs DreaMS's pretrained weights (--dreams FILE: the dreams_ssl.pt of python -m casmi26.zero.dreams convert)")
        if cfg.subs_weight or cfg.pair:
            raise ValueError("body dreams has neither the substructure head (--subs-weight) nor the pair attention (--pair)")
        cfg = replace(cfg, dreams=dreams_skeleton(dreams))
    if finish and copy != "fold":
        raise ValueError("--finish scores the best checkpoint of a fold copy")
    if finish and not (Path(out) / "enc_fold.pt").exists():
        raise ValueError(f"--finish needs the checkpoint the run left: no enc_fold.pt in {out}")
    if mine_pool and (mine_pool <= cfg.k_bank or cfg.k_bank <= 0):
        raise ValueError(f"--mine is the pool the {cfg.k_bank} PubChem decoys are chosen from: it is more than --k-bank, "
                         "and --k-bank is above 0")
    if not 0.0 < mine_sim <= 1.0:
        raise ValueError("--mine-sim is a Tanimoto: above 0 and at most 1")
    if mine_known_pool and mine_known_pool <= cfg.k_known:
        raise ValueError(f"--mine-known is the pool the {cfg.k_known} known decoys are chosen from: it is more than --k-known")
    if not 0.0 < mine_known_share <= 1.0:
        raise ValueError("--mine-known-share is the share of the known decoys the model chooses: above 0 and at most 1")
    known_top = max(1, round(cfg.k_known * mine_known_share)) if mine_known_pool else 0
    if cfg.body_lr < 0 or cfg.freeze < 0 or train_eval < 0 or patience < 0:
        raise ValueError("body_lr, freeze, train_eval and patience are not negative")
    hard_fp = torch.from_numpy(data.read_hard(hard)) if cfg.k_hard else None   # in memory, not on the GPU: millions of decoys are gigabytes
    if cfg.np_weight != 1.0:
        data.read_np(folds)
    if cfg.subs_weight > 0:
        said = data.read_subs(subs)
        log(f"substructure labels ({subs}): {said['explained_by_count']:.1%} of the peaks explained, "
            f"{said['explained_by_intensity']:.1%} of the intensity, {said['pieces_per_molecule']:.1f} pieces a molecule; a linear head on "
            f"every peak's token says its code and the piece's composition, weight {cfg.subs_weight:g}")
    simulated = Simulated(sim, data, copy) if cfg.sim_share > 0 else None
    if cfg.pform:
        said = data.read_pform(Path(pform) / "cache")
        log(f"subformulas ({pform}): {said['with_a_formula']:,} of {said['molecules']:,} molecules with a formula"
            + (f" (the answer's for {said['right']:.1%})" if "right" in said else "")
            + f"; {said['explained_by_count']:.1%} of the peaks, {said['explained_by_intensity']:.1%} of the intensity explained")
        if simulated is not None:
            said = simulated.read_pform(Path(pform) / f"sim-{copy}")
            log(f"subformulas of the simulated spectra: {said['with_a_formula']:,} of {said['molecules']:,} molecules with a formula, "
                f"{said['explained_by_intensity']:.1%} of the intensity explained")
    held = data.read_parts(folds, h_parts) == h_part if hold else None
    stream = make_stream(data, cfg, copy, seed, simulated, held, sim_extra, bank=mine_pool, known=mine_known_pool)
    train_fp = known_fp                                        # what `pos` and `neg` of a batch are rows of
    if stream.ext_pool is not None:
        train_fp = torch.cat([known_fp, torch.from_numpy(simulated.extra_fp).to(dev)])
    if held is not None:
        owner = data.known_mol[stream.allowed]
        if held[stream.pool].any() or held[owner[owner >= 0]].any():
            raise RuntimeError("the copy would see a molecule its part of the cross-fit holds")
        log(f"part {h_part} of {h_parts} of a cross-fit: {int(held.sum()):,} training molecules are left out, as answers and as decoys, and "
            f"written at the end ({hold_draws} conditions each)")
    has = (data.mol_known >= 0) & (np.diff(data.mol_off) > 0)
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero(has & (data.mol_role == "margin"))
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False)) if copy == "fold" and len(margin) else np.zeros(0, np.int64)
    panel = np.flatnonzero(has & np.isin(data.mol_role, PANEL) & (data.mol_fold != -1))
    mine = stream.pool[has[stream.pool]] if copy == "fold" and len(sel) else np.zeros(0, np.int64)
    tsel = np.sort(np.random.default_rng(seed + 7).choice(mine, min(train_eval, len(mine)), replace=False)) if train_eval and len(mine) else np.zeros(0, np.int64)
    log(f"copy {copy} on {dev}: {len(stream.pool):,} molecules to train on, {len(stream.allowed):,} known structures and "
        f"{len(data.bank_mass):,} PubChem structures as decoys; selection {len(sel):,} margin molecules; panel {len(panel):,}")
    if copy == "fold":  # the promise of the fold copy, checked on what it will actually draw
        owners = data.known_mol[stream.allowed]
        seen = set(data.mol_role[stream.pool]) | set(data.mol_role[owners[owners >= 0]])
        if not seen <= {"train"}:
            raise RuntimeError(f"the fold copy would see molecules with roles {sorted(seen)}")
        if simulated is not None and data.known_blocked[simulated.mol_known[stream.sim_pool]].any():
            raise RuntimeError("the fold copy would draw a simulated structure the split hides")
        if stream.ext_pool is not None and simulated.mol_blocked[stream.ext_pool].any():
            raise RuntimeError("the fold copy would draw a simulated structure outside the known ones that the split hides")
    if simulated is not None:
        made = simulated.meta.get("sim", {})
        log(f"simulated spectra: {len(stream.sim_pool):,} natural products of COCONUT with no measured spectrum "
            f"({int(np.diff(simulated.mol_off)[stream.sim_pool].sum()):,} spectra, written by the {copy} copy of the simulator {made.get('name')} at its "
            f"step {(made.get(copy) or {}).get('step')}); {cfg.sim_share:.0%} of the training queries are one of them, with an instrument value of "
            "their own")
        if simulated.mol_w is not None:
            log("simulated spectra: a structure is drawn by the weight its mass has in the test the competition describes")
    if stream.ext_missing:
        log(f"ZENC warning: --sim-extra {sim_extra:g} is asked and no simulated structure outside the known ones has spectra the {copy} copy may "
            f"draw ({simulated.cache}): this copy trains without them")
    if stream.ext_pool is not None:
        log(f"simulated spectra, outside the known structures: {len(stream.ext_pool):,} structures "
            f"({int(np.diff(simulated.mol_off)[stream.ext_pool].sum()):,} spectra); {stream.p_ext:.1%} of the training queries are one of them "
            f"({sim_extra:.0%} asked: never drawn more often than a natural product), answers of their own and never decoys")
    if cfg.k_hard:
        own = np.diff(data.hard_off)[stream.pool]
        free = own - np.add.reduceat(np.append(data.hard_blocked, False).astype(np.int64), data.hard_off[:-1])[stream.pool] * (own > 0) \
            if copy == "fold" else own
        log(f"hard decoys: {cfg.k_hard} per molecule from a table of {len(hard_fp):,}; a molecule of the pool has {float(np.mean(free)):.1f} "
            f"to draw from, {float((free == 0).mean()):.1%} have none")
    if mine_pool:
        log(f"mined decoys: {mine_pool} PubChem structures of the window drawn a query, of which the {cfg.k_bank} this model ranks "
            f"highest are its decoys, from step {cfg.warmup:,} on (none with a Tanimoto above {mine_sim:g} to the answer). The log line "
            "`mined above the answer` is the share of them the model puts above the answer: it falls as it learns to tell them apart")
    if mine_known_pool:
        log(f"mined known decoys: {mine_known_pool} known structures of the window drawn a query; of the {cfg.k_known} decoys, the "
            f"{known_top} this model ranks highest and {cfg.k_known - known_top} of the others at random, from step {cfg.warmup:,} on "
            f"(none of the chosen with a Tanimoto above {mine_sim:g} to the answer); the log line says `known above the answer`")
    if stream.p is not None:
        share = float(data.mol_np[stream.pool].mean())
        log(f"natural products: {share:.1%} of the pool, drawn {cfg.np_weight:g} times as often: "
            f"{share * cfg.np_weight / (share * cfg.np_weight + 1 - share):.1%} of the queries")
    if cfg.unfold:
        log(f"the fingerprint is unfolded: {', '.join(f'{cfg.nbits >> k:,}' for k in range(cfg.unfold, -1, -1))} bits, each level "
            "reading the one before it, a bit loss on each")
    if cfg.hide_inst > 0 or cfg.pair:
        log(f"the instrument is hidden in {cfg.hide_inst:.0%} of the training queries; mass differences in the attention: {'yes' if cfg.pair else 'no'}")

    model = build_model(cfg)
    if cfg.body == "dreams":
        n_t = load_dreams(model, dreams)
        log(f"the body is DreaMS ({dreams}: {n_t} tensors, {sum(p.numel() for p in model.net.parameters()) / 1e6:.1f}M parameters, "
            f"{model.net.n_layers} layers {model.net.d_model} wide), pretrained; its learning rate {cfg.body_lr:g} x the heads', "
            f"as pretrained for the first {cfg.freeze:,} steps")
    model = model.to(dev)
    left = None
    if finish:                                                 # the run that was cut short: its best weights, its options
        left = torch.load(out / "enc_fold.pt", map_location=dev, weights_only=False)
        if left.get("cfg") != asdict(cfg):
            diff = sorted(k for k in set(left.get("cfg", {})) | set(asdict(cfg)) if left.get("cfg", {}).get(k) != asdict(cfg).get(k))
            raise ValueError(f"--finish: the checkpoint in {out} was trained with other options ({', '.join(diff)}): give the run's own --args")
        model.load_state_dict(left["model"])
        log(f"finish: the checkpoint of step {left['step']:,} in {out} is scored, nothing is trained")
    ema = copylib.deepcopy(model).requires_grad_(False)
    freq = torch.zeros(cfg.nbits, device=dev)
    rows = torch.from_numpy(data.mol_known[stream.pool]).to(dev)
    for i in range(0, len(rows), 8192):
        freq += zfp.unpack(known_fp[rows[i : i + 8192]]).sum(0)
    bit_w = (freq / max(1, len(rows)) + 1e-4).pow(-0.5)
    bit_w = (bit_w / bit_w.mean()).clamp(0.2, 5.0)
    groups = []
    for in_body in (False, True):        # the pretrained body (body dreams) learns at a rate of its own
        mine_p = [(n, p) for n, p in model.named_parameters() if (cfg.body == "dreams" and n.startswith("net.")) == in_body]
        for wd, ps in ((cfg.wd, [p for n, p in mine_p if p.ndim > 1]), (0.0, [p for n, p in mine_p if p.ndim <= 1])):
            if ps:
                groups.append({"params": ps, "weight_decay": wd, "body": in_body})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), fused=amp)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                                         multiprocessing_context="fork" if workers else None, pin_memory=amp)
    batches = iter(loader)
    budget = minutes * 60.0
    params = sum(p.numel() for p in model.parameters())
    log(f"{params / 1e6:.1f}M parameters, batch {cfg.batch}, {minutes:g} minutes" + (f" or {steps:,} steps" if steps else ""))
    t0 = time.time()
    step, last_log, last_eval, curve, best = 0, t0, t0, [], {"score": -1.0, "step": 0}
    agg: dict = {}
    skipped = bad = 0
    since_best, stopped = 0, "time"
    metrics = out / "metrics.csv"         # the curves, a row at a time: read while the run trains
    cols = ("kind", "step", "minutes", "lr", "loss", "fp", "emb", "bit", "elem", "unf", "margin", "margin_fp", "margin_emb",
            "margin_known", "train", "best")
    if not (finish and metrics.exists()):                       # a run that is finished keeps its curves
        metrics.write_text(",".join(cols) + "\n")

    def record(**v) -> None:
        with metrics.open("a") as f:
            f.write(",".join("" if v.get(c) is None else (f"{v[c]:.6g}" if isinstance(v[c], float) else str(v[c])) for c in cols) + "\n")

    if len(tsel):
        log(f"curves: the margin's MRR@25 and the same on {len(tsel):,} training molecules (their own offline queries) at every "
            f"evaluation, in {metrics}" + (f"; the run stops after {patience} evaluations without a better margin" if patience else ""))
    model.train()

    def save(state: dict, path: Path) -> None:                # whole or not at all, also when the job is cut
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def evaluate(tag: str) -> None:
        nonlocal best, since_best
        state = {"model": ema.state_dict(), "cfg": asdict(cfg), "step": step, "copy": copy, "seed": seed,
                 "minutes": (time.time() - t0) / 60, "meta": {k: data.meta[k] for k in ("libs", "adducts", "instruments", "elements", "clean", "nbits")}}
        if copy == "all":
            save(state, out / f"enc_all_step{step:07d}.pt")
            curve.append({"step": step, "minutes": round(state["minutes"], 1)})
            log(f"{tag}: step {step:,}, checkpoint enc_all_step{step:07d}.pt")
            return
        point = {"step": step, "minutes": round(state["minutes"], 1)}
        if len(sel):
            z, e, mass = embed(ema, data, sel, cfg, dev, amp)
            s = summarise(rank_answers(ema, data, known_fp, bank_fp, sel, z, e, mass, cfg, dev))["every"]
            point.update(score=s["both_all"]["mrr25"], fp=s["fp_all"]["mrr25"], emb=s["emb_all"]["mrr25"],
                         known=s["both_known"]["mrr25"], top1=s["both_all"]["top1"])
        else:
            point["score"] = float(step)                      # nothing to choose on: the last one is kept
        if len(tsel):                                         # the same, on molecules it trains on: the gap is the overfitting
            z, e, mass = embed(ema, data, tsel, cfg, dev, amp)
            point["train"] = summarise(rank_answers(ema, data, known_fp, bank_fp, tsel, z, e, mass, cfg, dev))["every"]["both_all"]["mrr25"]
        curve.append(point)
        if point["score"] > best["score"]:
            best = {"score": point["score"], "step": step}
            save(state, out / "enc_fold.pt")
            since_best = 0
        else:
            since_best += 1
        log(f"{tag}: step {step:,} | margin MRR@25 both {point.get('score', 0):.4f} (fp {point.get('fp', 0):.4f}, emb {point.get('emb', 0):.4f}; "
            f"known only {point.get('known', 0):.4f}) | best {best['score']:.4f} at step {best['step']:,}"
            + (f" | training molecules {point['train']:.4f}" if "train" in point else ""))
        if len(sel):
            record(kind="eval", step=step, minutes=round(point["minutes"], 2), margin=point.get("score"), margin_fp=point.get("fp"),
                   margin_emb=point.get("emb"), margin_known=point.get("known"), train=point.get("train"), best=best["score"])
        model.train()

    if left is not None:
        step, stopped = int(left["step"]), "finished"
    for batch in batches if left is None else ():
        elapsed = time.time() - t0
        progress = min(1.0, max(elapsed / budget if budget > 0 else 0.0, step / steps if steps else 0.0))
        if progress >= 1.0:
            break
        lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
        body_scale = 0.0 if step < cfg.freeze else cfg.body_lr
        for g in opt.param_groups:
            g["lr"] = lr * (body_scale if g["body"] else 1.0)
        b = to_device(batch, dev)
        loss, parts = losses(model, b, train_fp, bank_fp, bit_w, cfg, amp, hard_fp,
                             mine=bool(mine_pool) and step >= cfg.warmup, mine_sim=mine_sim,
                             mine_known=known_top if step >= cfg.warmup else 0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(norm)):   # a broken batch must not reach the weights
            skipped, bad = skipped + 1, bad + 1
            if bad >= 20:
                raise RuntimeError(f"the loss was not finite for 20 batches in a row (step {step:,})")
            continue
        bad = 0
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(cfg.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if until and copy == "all" and step >= until:         # the fold copy's own step: the checkpoint `end` writes is that one
            log(f"step {step:,} is the step asked for ({until:,}): the all copy stops here")
            break
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        agg["total"] = agg.get("total", 0.0) + float(loss.detach())
        agg["n"] = agg.get("n", 0) + 1
        agg["tokens"] = agg.get("tokens", 0) + b["mask"].shape[1]
        if step % log_every == 0:
            now = time.time()
            n = agg["n"]
            log(f"step {step:,} | {elapsed / 60:.1f} min | loss fp {agg['fp'] / n:.3f} emb {agg['emb'] / n:.3f} bit {agg['bit'] / n:.4f} "
                f"elem {agg['elem'] / n:.4f}"
                + (f" unf {agg['unf'] / n:.4f}" if "unf" in agg else "")
                + (f" code {agg['code'] / n:.3f} comp {agg['comp'] / n:.4f}" if "code" in agg else "")
                + (f" | mined above the answer {agg['mine'] / n:.2f}" if "mine" in agg else "")
                + (f" | known above the answer {agg['mine_known'] / n:.2f}" if "mine_known" in agg else "")
                + f" | {n / (now - last_log):.2f} steps/s | padded length {agg['tokens'] / n:.0f} | lr {lr:.2e}"
                + (f" | {skipped} batches skipped" if skipped else ""))
            record(kind="train", step=step, minutes=round(elapsed / 60, 2), lr=float(lr), loss=agg["total"] / n, fp=agg["fp"] / n,
                   emb=agg["emb"] / n, bit=agg["bit"] / n, elem=agg["elem"] / n, unf=agg["unf"] / n if "unf" in agg else None)
            agg, last_log = {}, now
            if stop_file and Path(stop_file).exists():
                stopped = "asked"
                log(f"stop asked ({stop_file} is there) at step {step:,}: the run ends here, with its best checkpoint")
                break
        if time.time() - last_eval >= eval_minutes * 60:
            evaluate("eval")
            last_eval = time.time()
            if patience and len(sel) and since_best >= patience:
                stopped = "patience"
                log(f"stop: {patience} evaluations without a better margin score (best {best['score']:.4f} at step {best['step']:,}): "
                    "the run ends here, with that checkpoint")
                break
    del batches                                               # stops the workers of the endless stream
    evaluate("end")

    res = {"copy": copy, "steps": step, "minutes": round((time.time() - t0) / 60, 1), "curve": curve, "cfg": asdict(cfg),
           "parameters": params, "seed": seed, "batches_skipped": skipped, "stopped": stopped}
    if mine_pool:
        res["mine"] = {"pool": int(mine_pool), "keep": int(cfg.k_bank), "max_sim": float(mine_sim), "from_step": int(cfg.warmup)}
    if mine_known_pool:
        res["mine_known"] = {"pool": int(mine_known_pool), "keep": int(cfg.k_known), "chosen": int(known_top),
                             "max_sim": float(mine_sim), "from_step": int(cfg.warmup)}
    if stream.ext_pool is not None:
        res["sim_extra"] = {"asked": float(sim_extra), "share": float(stream.p_ext), "structures": int(len(stream.ext_pool))}
    if copy == "fold":
        state = torch.load(out / "enc_fold.pt", map_location=dev, weights_only=False)
        ema.load_state_dict(state["model"])
        res["best_step"], res["best_score"] = best["step"], best["score"]
        if len(panel):
            z, e, mass = embed(ema, data, panel, cfg, dev, amp)
            r = rank_answers(ema, data, known_fp, bank_fp, panel, z, e, mass, cfg, dev)
            r.to_csv(out / "panel_ranks_fold.csv", index=False)
            np.savez(out / "panel_pred_fold.npz", mol=data.mols["mol"].to_numpy(dtype=object)[panel].astype(str), z=z.astype(np.float16),
                     e=e.astype(np.float16), mass=mass)
            res["panel"] = summarise(r)
            if held is not None:
                res["panel_places"] = places(z, zfp.unpack(known_fp[data.mol_known[panel]].cpu().numpy()))
        if held is not None:
            res["held"] = {"part": h_part, "parts": h_parts, "step": int(best["step"]),
                           **write_held(ema, data, np.flatnonzero(held), known_fp, cfg, dev, amp, out, hold_draws, seed,
                                        extra={"part": h_part, "parts": h_parts, "step": int(best["step"])})}
    (out / f"enc_{copy}.json").write_text(json.dumps(res, indent=1) + "\n")
    for line in report(res):
        print(line, flush=True)
    log(f"done: {step:,} steps in {res['minutes']:.0f} minutes -> {out}")
    if gpu_memory(dev):
        log(gpu_memory(dev))
    return res


def report(res: dict) -> list[str]:
    lines = curve_lines(res)
    if "panel" in res:
        lines += table(res["panel"], f"fold copy at step {res['best_step']:,}, panel never trained on")
    return lines


def pick(out) -> Path | None:
    """enc_all.pt = the `all` copy's checkpoint nearest to the step the fold copy chose (the last one when the fold
    copy has no result)."""
    out = Path(out)
    ckpts = sorted(out.glob("enc_all_step*.pt"))
    if not ckpts:
        return None
    steps = np.array([int(p.stem.split("step")[1]) for p in ckpts])
    target = int(steps[-1])
    if (out / "enc_fold.json").exists():
        target = int(json.loads((out / "enc_fold.json").read_text()).get("best_step", target))
    chosen = ckpts[int(np.argmin(np.abs(steps - target)))]
    shutil.copyfile(chosen, out / "enc_all.pt")
    print(f"ZENC enc_all.pt = {chosen.name} (the fold copy chose step {target:,}; {len(ckpts)} checkpoints of the all copy)", flush=True)
    return chosen


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True); t.add_argument("--out", required=True)
    t.add_argument("--copy", choices=["fold", "all"], default="fold")
    t.add_argument("--minutes", type=float, default=300.0); t.add_argument("--steps", type=int, default=0)
    t.add_argument("--workers", type=int, default=8); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-minutes", type=float, default=20.0); t.add_argument("--select", type=int, default=1500)
    for name, kind in (("d", int), ("layers", int), ("heads", int), ("ff", int), ("batch", int), ("lr", float),
                       ("k-known", int), ("k-bank", int), ("warmup", int), ("max-tokens", int), ("k-hard", int), ("np-weight", float),
                       ("hide-inst", float), ("pair", int), ("sim-share", float), ("subs-weight", float), ("unfold", int),
                       ("body", str), ("body-lr", float), ("freeze", int)):
        t.add_argument(f"--{name}", type=kind, default=None)
    t.add_argument("--dreams", default=None, help="DreaMS's dreams_ssl.pt (python -m casmi26.zero.dreams convert), with --body dreams")
    t.add_argument("--train-eval", type=int, default=0, help="at every evaluation, the MRR@25 of this many training molecules too (metrics.csv)")
    t.add_argument("--patience", type=int, default=0, help="stop after this many evaluations without a better margin score")
    t.add_argument("--stop-file", default=None, help="stop as soon as this file exists")
    t.add_argument("--finish", action="store_true", help="no training: score the best checkpoint a cut fold copy left in --out (its own options)")
    t.add_argument("--sim", default=None, help="the folder of casmi26.zero.simspec (with --sim-share)")
    t.add_argument("--sim-extra", type=float, default=0.0, help="the chance, at most, of a simulated structure outside the known ones (simspec --extra)")
    t.add_argument("--hard", default=None, help="the table of casmi26.zero.hard (with --k-hard)")
    t.add_argument("--subs", default=None, help="the substructure labels of casmi26.zero.subs (with --subs-weight)")
    t.add_argument("--pform", default=None, help="the subformulas of casmi26.zero.pform: every peak carries its own (the model's pform 1)")
    t.add_argument("--folds", default=None, help="the split (with --np-weight: it says which molecules are natural products)")
    t.add_argument("--mine", type=int, default=0,
                   help="PubChem structures drawn per query, of which the --k-bank the model ranks highest are its decoys")
    t.add_argument("--mine-sim", type=float, default=0.9, help="--mine: never a decoy whose Tanimoto to the answer is above this")
    t.add_argument("--mine-known", type=int, default=0,
                   help="known structures drawn per query, of which --mine-known-share of the --k-known decoys are the ones the model ranks highest")
    t.add_argument("--mine-known-share", type=float, default=0.5, help="--mine-known: the share of the known decoys the model chooses (the rest at random)")
    t.add_argument("--until", type=int, default=0, help="copy all: stop at this step, with its checkpoint (the step the fold copy chose)")
    t.add_argument("--hold", default="", help="PART/PARTS: the fold copy also leaves out that part of the training molecules and writes what it says of them")
    t.add_argument("--hold-draws", type=int, default=4, help="conditions written for every held molecule (the first: its offline query)")
    t.add_argument("--log-every", type=int, default=200, help="a line of the log every so many steps")
    h = sub.add_parser("held")
    h.add_argument("--cache", required=True); h.add_argument("--folds", required=True); h.add_argument("--out", required=True)
    h.add_argument("--hold", required=True, help="PART/PARTS: the part every member was trained without")
    h.add_argument("--members", nargs="+", required=True, help="folders with the enc_fold.pt and enc_fold.json of copies trained with that --hold")
    h.add_argument("--draws", type=int, default=4); h.add_argument("--seed", type=int, default=0); h.add_argument("--device", default=None)
    h.add_argument("--panel-pred", default=None, help="panel_pred_fold.npz of the whole Kaggle reads: what its conditions hold for the panel")
    p = sub.add_parser("pick"); p.add_argument("--out", required=True)
    s = sub.add_parser("table"); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cfg = Config()
        for name in ("d", "layers", "heads", "ff", "batch", "lr", "k_known", "k_bank", "warmup", "max_tokens", "k_hard", "np_weight",
                     "hide_inst", "pair", "sim_share", "subs_weight", "unfold", "body", "body_lr", "freeze"):
            if getattr(a, name) is not None:
                setattr(cfg, name, getattr(a, name))
        train(a.cache, a.out, a.copy, a.minutes, a.steps, a.workers, a.seed, cfg, eval_minutes=a.eval_minutes, select=a.select,
              log_every=a.log_every, hard=a.hard, folds=a.folds, until=a.until, sim=a.sim, hold=a.hold, hold_draws=a.hold_draws,
              sim_extra=a.sim_extra, subs=a.subs, dreams=a.dreams, train_eval=a.train_eval, patience=a.patience, stop_file=a.stop_file,
              finish=a.finish, mine_pool=a.mine, mine_sim=a.mine_sim, mine_known_pool=a.mine_known,
              mine_known_share=a.mine_known_share, pform=a.pform)
    elif a.cmd == "held":
        held_whole(a.cache, a.folds, a.hold, a.members, a.out, a.draws, a.seed, a.device, a.panel_pred)
    elif a.cmd == "pick":
        pick(a.out)
    else:
        for name in ("enc_fold.json", "enc_all.json"):
            if (Path(a.out) / name).exists():
                for line in report(json.loads((Path(a.out) / name).read_text())):
                    print(line)


if __name__ == "__main__":
    cli()
