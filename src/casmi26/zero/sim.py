"""The simulator S: the spectrum a structure would give, piece by piece, and how well it fits the one measured.

casmi26.fragtree cuts a structure into the pieces that one or two cleavages release. The simulator reads the structure
as a graph (atoms and bonds), describes every piece by the atoms it holds, the atoms it leaves behind and the bonds cut
to release it, and predicts how the intensity of a spectrum is shared among the ions the pieces can form: each piece
protonated or deprotonated (sodium or potassium kept when the adduct holds one) with -2 to +3 hydrogens moved. The
adduct, the collision energy and the instrument change the shares, never the pieces.

The options of a later simulator (the plan's S2) widen what the pieces can give, and are off unless a run asks:
  --f-max N     the pieces read of a structure (256)
  --h-lo, --h-hi  the hydrogens moved (-2 and 3)
  --losses N    a piece may also lose a small neutral molecule after the cut: the first N of LOSSES (H2O, NH3, CO, CO2,
                CH2O, CH4O, C2H2O, CH2O2), when the piece holds its atoms
  --depth3 N    a structure with fewer than N pieces is cut with a third cleavage as well
  --ppm X       a predicted ion and a peak are matched within X ppm of the m/z, 0.005 Da at most: a light peak is
                matched more tightly, so less often by chance
  --late 1      the adduct, the energy and the instrument are read again by the last layer, next to every piece
  --entropy 1   the similarity of this simulator is the entropy similarity and not the cosine, while it trains and at
                work: 1 minus the Jensen-Shannon divergence between the predicted shares and the measured spectrum
                (its square-root intensities, summing to 1), in units of ln 2. Where the cosine hardly sees a share
                spread thin over ions that match no peak, this one counts every bit of it, and of what is measured
                and not predicted
A checkpoint carries its options: whoever scores with it cuts and matches as it was trained.

It learns by regression from the training file alone: the spectrum predicted for a molecule's own structure against
each of its measured ones (the cosine on square-root intensities, a predicted ion and a peak matched within 0.005 Da).
It never meets a wrong structure while it trains, so it cannot learn how an answer is written or where it comes from,
unless a second phase asks for it:

A second phase (the plan's S3) starts from a checkpoint and trains on for a short time, with the checkpoint's network
and cut:
  --init CKPT        the checkpoint to start from: a fold copy for --copy fold, an all copy for --copy all
  --contrast W       next to the regression, the answer's cosine must beat the cosines of hard negatives of its own
                     query (casmi26.zero.mine; the kinds of --c-kinds, near and iso unless told: the ones most like
                     the answer; --c-neg of them for a molecule in a step): the cross-entropy at the temperature
                     --c-tau, with the weight W. The fold copy then keeps the step where the model judges best (the
                     MRR of the margin's molecules among their hard negatives), among the steps whose margin cosine
                     is no more than --c-drop (0.01) under the start's; when none does better than the start, the
                     start is kept and the phase changes nothing
  --only-inst NAME   the phase reads the spectra of one instrument only (timstof: the test's platform)
  --c-same 1         the phase is about the isomers alone: its hard negatives are only the ones with the answer's own
                     formula (the kinds of --c-kinds that `same` marks, each structure once), and the step kept is the
                     one whose margin molecules stand best among their isomers alone (the MRR as a judge, on isomers).
                     A model for the step that orders a list's isomers among themselves (casmi26.zero.isocol), not for
                     the whole list: with --c-drop 1 its cosine may fall where that buys order among the isomers
  --c-reg W          the weight of the regression next to the contrastive loss (1: as it was; under 1 the phase leans
                     on the order among the negatives more than on the spectrum's shape)
The log says where the margin stood before the phase and where it stands at the step kept (ZSIM).
As a judge it gives a candidate the cosine between what the candidate would give and what was measured, the mean over
the query's spectra: the column s of casmi26.zero.table. casmi26.zero.frag asks which peaks a candidate's pieces can
explain; the simulator asks which of them this structure would really give, and how strongly.

  structures  every molecule's structure as the file writes it, cut once, with the atoms of every piece (the
              shallowest 256 pieces): STRUCTS/sim_structs.npz, kept between runs of the same split
  train       batches of molecules, each with up to 4 of its spectra. Two copies, as the encoder: `fold` never meets
              the panel nor its margin and keeps the step with the best cosine on the margin's molecules; `all` trains
              on everything for as many steps as `fold` chose: the model for Kaggle, with no offline number of its
              own. With --neg (the folder of casmi26.zero.mine) every check also says how often the fold copy puts a
              margin molecule's own structure before its hard negatives, next to the fragments' fixed column.
              With two GPUs the copies train side by side: `all` runs for the same minutes and keeps a checkpoint
              every few (--keep-every), and `pick` takes the one nearest to the step `fold` chose
  score       Scorer: the column s for the candidates of one query (casmi26.zero.frag on the bench,
              casmi26.zero.infer on Kaggle)

    python -m casmi26.zero.sim train --cache CACHE --folds SPLIT --out OUT --copy fold|all [--structs DIR] [--neg MINE]
        [--minutes 150] [--steps N] [--workers 10] [--limit N] [--keep-every MINUTES]
        [--init CKPT [--contrast 1 --c-neg 3 --c-kinds near,iso --c-tau 0.1 --c-drop 0.01] [--only-inst timstof]]
    python -m casmi26.zero.sim pick --fold OUT/sim_fold.json --from DIR --out OUT/sim_all.pt
CACHE is the encoder's data (casmi26.zero.encdata). Writes OUT/sim_fold.pt and sim_fold.json, or sim_all.pt. Lines to
read: ZSIM.
"""

from __future__ import annotations

import argparse
import copy as copylib
import hashlib
import json
import math
import os
import time
import zlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import fragtree
from casmi26.zero import frag
from casmi26.zero.encdata import ADDUCTS, INSTRUMENTS
from casmi26.zero.encoder import Data

SCHEMA = "zero-sim-1"
F_MAX = 256                               # pieces of a structure the model reads: the shallowest, then the cheapest
SHIFTS = frag.SHIFTS                      # hydrogens moved
N_SHIFT, N_TYPE = len(SHIFTS), 2          # ion types: protonated or deprotonated; the adduct's metal kept
NE = len(fragtree.ELEMENTS)
H_COL = fragtree.EL_INDEX["H"]
ATOM_SIZES = (NE, 7, 5, 5, 2, 2)          # fragtree.GRAPH_ATOM
BOND_SIZES = (4, 2, len(fragtree.BOND_CLASSES))   # fragtree.GRAPH_BOND
UNMATCHED, IGNORED = -1, -2               # a predicted ion with no peak; one the spectrum cannot show
CUT = {"tol_da": frag.TOL_DA, "depth": frag.DEPTH, "shifts": [int(s) for s in SHIFTS], "f_max": F_MAX, "below": frag.BELOW}
LOSSES = (("H2O", {"H": 2, "O": 1}), ("NH3", {"N": 1, "H": 3}), ("CO", {"C": 1, "O": 1}), ("CO2", {"C": 1, "O": 2}),
          ("CH2O", {"C": 1, "H": 2, "O": 1}), ("CH4O", {"C": 1, "H": 4, "O": 1}), ("C2H2O", {"C": 2, "H": 2, "O": 1}),
          ("CH2O2", {"C": 1, "H": 2, "O": 2}))   # the small neutral molecules a piece may lose after the cut (--losses)
LOSS_COMP = np.zeros((len(LOSSES), NE))
for _i, (_, _atoms) in enumerate(LOSSES):
    for _el, _n in _atoms.items():
        LOSS_COMP[_i, fragtree.EL_INDEX[_el]] = _n
# what a second phase keeps of the checkpoint it starts from: the network and the cut
PHASE_FIXED = ("dg", "gnn_layers", "d", "layers", "heads", "ff", "dc", "head", "f_max", "h_lo", "h_hi", "losses", "depth3", "ppm", "late",
               "entropy")
_S: dict = {}                             # what the workers of `structures` read (set before the pool forks)


@dataclass
class Config:
    dg: int = 192             # the graph network over the atoms
    gnn_layers: int = 5
    d: int = 192              # the transformer over the pieces
    layers: int = 3
    heads: int = 4
    ff: int = 512
    dropout: float = 0.1
    dc: int = 64              # adduct, energy, instrument
    head: int = 256
    k_spec: int = 4           # spectra of a molecule in a step
    batch: int = 96           # molecules in a step
    lr: float = 5e-4
    wd: float = 0.01
    warmup: int = 500
    ema: float = 0.999
    # what the pieces can give, and how the conditions are read (the plan's S2). As they stand: the simulator of 28 November
    f_max: int = F_MAX        # pieces read of a structure
    h_lo: int = int(SHIFTS[0])     # hydrogens moved, from
    h_hi: int = int(SHIFTS[-1])    # to
    losses: int = 0           # neutral losses after the cut: the first so many of LOSSES
    depth3: int = 0           # structures with fewer pieces than this are cut with a third cleavage as well
    ppm: float = 0.0          # a tolerance that follows the mass: ppm of the m/z, frag.TOL_DA at most (0: frag.TOL_DA)
    late: int = 0             # the conditions are read again by the last layer
    entropy: int = 0          # 1: its similarity is the entropy similarity (similarity), in training and at work

    def __post_init__(self):
        if not (self.h_lo <= 0 <= self.h_hi and self.f_max >= 1 and 0 <= self.losses <= len(LOSSES) and self.depth3 >= 0 and self.ppm >= 0):
            raise ValueError(f"a simulator cannot be cut like this: {cut_of(self)}")
        if self.entropy not in (0, 1):
            raise ValueError(f"entropy is 0 (the cosine) or 1 (the entropy similarity), not {self.entropy!r}")


def shifts_of(cfg) -> np.ndarray:
    return np.arange(cfg.h_lo, cfg.h_hi + 1)


def variants_of(cfg) -> int:
    """The ions of one piece and one ion type: every hydrogen shift, with no loss and with each of the losses."""
    return (1 + cfg.losses) * (cfg.h_hi - cfg.h_lo + 1)


def cut_of(cfg) -> dict:
    """How a configuration cuts a structure and matches its ions: what a checkpoint and a folder of cut structures
    are told apart by. CUT for a configuration as it stands."""
    out = {"tol_da": frag.TOL_DA, "depth": frag.DEPTH, "shifts": [int(h) for h in shifts_of(cfg)], "f_max": int(cfg.f_max), "below": frag.BELOW}
    for key in ("losses", "depth3", "ppm"):
        if getattr(cfg, key):
            out[key] = getattr(cfg, key)
    return out


def cut_text(cfg) -> str:
    """The options of a configuration that are not as they stand, in words ('' for none)."""
    base, out = Config(), []
    if cfg.f_max != base.f_max:
        out.append(f"{cfg.f_max} pieces")
    if (cfg.h_lo, cfg.h_hi) != (base.h_lo, base.h_hi):
        out.append(f"hydrogens {cfg.h_lo:+d} to {cfg.h_hi:+d}")
    if cfg.losses:
        out.append("losses " + ", ".join(name for name, _ in LOSSES[: cfg.losses]))
    if cfg.depth3:
        out.append(f"a third cleavage under {cfg.depth3} pieces")
    if cfg.ppm:
        out.append(f"{cfg.ppm:g} ppm")
    if cfg.late:
        out.append("the conditions in the last layer")
    if getattr(cfg, "entropy", 0):
        out.append("the entropy similarity in the place of the cosine")
    return ", ".join(out)


def sim_name(cfg) -> str:
    """What the similarity of a simulator of this configuration is called in the logs."""
    return "entropy similarity" if getattr(cfg, "entropy", 0) else "cosine"


def file_cut(cfg) -> dict:
    """What a file of cut structures depends on: how many pieces are kept and whether small structures are cut a third
    time. The hydrogens, the losses and the tolerance are applied when a batch is made, from the same file."""
    return cut_of(Config(f_max=cfg.f_max, depth3=cfg.depth3))


def cut_dir(structs, cfg) -> Path:
    """The folder of the structures cut as a configuration asks: STRUCTS itself as they stand, a folder next to it
    named after the cut otherwise (two runs cut differently never share a file)."""
    structs, cut = Path(structs), file_cut(cfg)
    if cut == CUT:
        return structs
    return structs.with_name(structs.name + "-" + hashlib.md5(json.dumps(cut, sort_keys=True).encode()).hexdigest()[:8])


def log(message: str) -> None:
    print(f"[zsim {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _offsets(counts) -> np.ndarray:
    off = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=off[1:])
    return off


# ---- a structure, cut ---------------------------------------------------------------------------------------
@dataclass
class Struct:
    atom: np.ndarray        # [n, 6] int8: fragtree.GRAPH_ATOM
    hyd: np.ndarray         # [n] int8: the hydrogens on each atom
    bond: np.ndarray        # [m, 2] int16: the two atoms of each bond
    bond_feat: np.ndarray   # [m, 3] int8: fragtree.GRAPH_BOND
    mask: np.ndarray        # [F, n] bool: the atoms of every piece


def struct(fr, cfg: Config | None = None) -> Struct | None:
    """What the model reads of a structure, from its pieces (casmi26.zero.frag.pieces(smiles, atoms=True), or
    `pieces_for` when the configuration cuts further); None for a structure that cannot be read or cut."""
    if fr is None or not len(fr) or fr.atoms is None:
        return None
    order = np.lexsort((fr.cost, fr.depth))[: (cfg.f_max if cfg else F_MAX)]
    g = fr.graph
    return Struct(g["atom"], g["hydrogens"].astype(np.int8), g["bond"].astype(np.int16), g["bond_feat"], fr.atoms[order])


def pieces_for(smiles, cfg: Config | None = None, fr=None):
    """The pieces a configuration reads of a structure: casmi26.zero.frag's (fr, when they are cut already), and for a
    structure with fewer than cfg.depth3 of them the pieces of a third cleavage as well. The pieces of one and two
    cleavages are the same either way; the third only adds."""
    if fr is None:
        fr = frag.pieces(smiles, atoms=True)
    if cfg is None or not cfg.depth3 or not 0 < len(fr) < cfg.depth3 or not isinstance(smiles, str):
        return fr
    try:
        more = fragtree.fragments(smiles, frag.DEPTH + 1, 20000, True)
    except Exception:  # noqa: BLE001  (the third cleavage only adds: without it, the pieces of two)
        return fr
    return more if len(more) >= len(fr) else fr


def struct_of(smiles, cfg: Config | None = None) -> Struct | None:
    return struct(pieces_for(smiles, cfg), cfg)


def expand(st: Struct, cfg: Config | None = None) -> dict:
    """Everything a batch needs of one structure. The ions: a piece with s hydrogens moved (after a neutral loss, when
    the configuration has any) is a species (its heavy atoms and its hydrogens); pieces that give the same species
    share one predicted peak. entry: [pieces, variants_of(cfg)], losses outside and shifts inside."""
    cfg = cfg or Config()
    shifts = shifts_of(cfg)
    n, f = len(st.atom), len(st.mask)
    acomp = np.zeros((n, NE))
    acomp[np.arange(n), st.atom[:, 0]] = 1.0
    acomp[:, H_COL] += st.hyd
    mask = st.mask
    comp = mask.astype(np.float64) @ acomp
    mass = comp @ fragtree.EL_MASS
    if cfg.losses:                                                     # every piece as it is, and after each loss it has the atoms for
        left = np.concatenate([comp[:, None, :], comp[:, None, :] - LOSS_COMP[None, : cfg.losses, :]], 1)   # [pieces, 1 + losses, elements]
        lmass = left @ fragtree.EL_MASS
        can = (np.rint(left) >= 0).all(2) & (lmass >= fragtree.MIN_FRAGMENT_MASS)
        can[:, 0] = True
        flat = np.rint(left).astype(np.int64).reshape(-1, NE)
        _, hid = np.unique(np.delete(flat, H_COL, 1), axis=0, return_inverse=True)
        h = flat[:, H_COL].reshape(f, -1, 1) + shifts[None, None, :]
        valid = can[:, :, None] & (h >= 0)
        uniq, inv = np.unique((hid.reshape(f, -1, 1) * 4096 + np.clip(h, 0, 4095))[valid], return_inverse=True)
        entry = np.full(valid.shape, -1, np.int64)
        entry[valid] = inv
        entry = entry.reshape(f, -1)
        sp_mass = np.zeros(len(uniq))
        sp_mass[inv] = (lmass[:, :, None] + shifts[None, None, :] * fragtree.H)[valid]
    else:
        hyd = np.rint(comp[:, H_COL]).astype(np.int64)
        _, hid = np.unique(np.rint(np.delete(comp, H_COL, 1)).astype(np.int64), axis=0, return_inverse=True)
        h = hyd[:, None] + shifts[None, :]
        valid = h >= 0
        uniq, inv = np.unique((hid.reshape(-1, 1) * 4096 + np.clip(h, 0, 4095))[valid], return_inverse=True)
        entry = np.full((f, len(shifts)), -1, np.int64)
        entry[valid] = inv
        sp_mass = np.zeros(len(uniq))
        sp_mass[inv] = (mass[:, None] + shifts[None, :] * fragtree.H)[valid]
    b0, b1 = st.bond[:, 0].astype(np.int64), st.bond[:, 1].astype(np.int64)
    in_f, in_a = np.nonzero(mask)
    cut = mask[:, b0] != mask[:, b1]                                  # [pieces, bonds]: the bonds on a piece's boundary
    cut_f, cut_j = np.nonzero(cut)
    first = mask[cut_f, b0[cut_j]]
    whole = float(acomp.sum(0) @ fragtree.EL_MASS)
    num = np.concatenate([np.log1p(comp) / 3.0, (mask.sum(1) / n)[:, None], (mass / whole)[:, None]], 1)
    feat = st.bond_feat.astype(np.int64)
    return {"atom": st.atom.astype(np.int64), "edge": np.stack([np.r_[b0, b1], np.r_[b1, b0]]), "edge_feat": np.concatenate([feat, feat]),
            "in_f": in_f, "in_a": in_a, "cut_f": cut_f, "cut_in": np.where(first, b0[cut_j], b1[cut_j]),
            "cut_out": np.where(first, b1[cut_j], b0[cut_j]), "cut_feat": feat[cut_j],
            "depth": np.minimum(cut.sum(1), 3), "num": num.astype(np.float32), "entry": entry, "sp_mass": sp_mass, "mass": mass}


def peaks_of(mz, it, prec) -> tuple[np.ndarray, np.ndarray]:
    """A measured spectrum as the simulator is asked about it: the peaks at least 1.5 Da below the precursor (the
    precursor is every candidate's), by m/z, with the square root of their intensity."""
    mz, it = np.asarray(mz, np.float64), np.maximum(np.asarray(it, np.float64), 0.0)
    keep = it > 0
    if np.isfinite(prec):
        keep &= mz < prec - frag.BELOW
    order = np.argsort(mz[keep], kind="stable")
    return mz[keep][order], np.sqrt(it[keep][order]).astype(np.float32)


def peak_places(mz, it, prec) -> np.ndarray:
    """Where the peaks peaks_of keeps stand in the spectrum as it is stored, in peaks_of's order."""
    mz, it = np.asarray(mz, np.float64), np.maximum(np.asarray(it, np.float64), 0.0)
    keep = it > 0
    if np.isfinite(prec):
        keep &= mz < prec - frag.BELOW
    idx = np.flatnonzero(keep)
    return idx[np.argsort(mz[idx], kind="stable")]


def match(ions: np.ndarray, peaks: np.ndarray, ppm: float = 0.0) -> np.ndarray:
    """For every predicted ion, the nearest peak within frag.TOL_DA (peaks by m/z), or UNMATCHED. With ppm, within
    that many ppm of the ion's m/z where it is less than frag.TOL_DA."""
    if not len(peaks):
        return np.full(len(ions), UNMATCHED, np.int64)
    j = np.searchsorted(peaks, ions)
    lo, hi = np.clip(j - 1, 0, len(peaks) - 1), np.clip(j, 0, len(peaks) - 1)
    pick = np.where(np.abs(peaks[hi] - ions) < np.abs(ions - peaks[lo]), hi, lo)
    tol = np.minimum(frag.TOL_DA, np.abs(ions) * ppm * 1e-6) if ppm else frag.TOL_DA
    return np.where(np.abs(peaks[pick] - ions) <= tol, pick, UNMATCHED)


def slots(ex: dict, peaks: np.ndarray, adduct: int, prec: float, cfg: Config | None = None) -> np.ndarray:
    """[N_TYPE x species]: where each ion of a structure falls in one spectrum: the place of a peak, UNMATCHED, or
    IGNORED (an ion type the adduct does not give; an ion in the precursor's region, which the spectrum does not show)."""
    u = len(ex["sp_mass"])
    out = np.full(N_TYPE * u, IGNORED, np.int64)
    for t, off in enumerate(fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])[:N_TYPE]):
        ions = ex["sp_mass"] + off
        s = match(ions, peaks, cfg.ppm if cfg else 0.0)
        if np.isfinite(prec):
            s[ions >= prec - frag.BELOW] = IGNORED
        out[t * u : (t + 1) * u] = s
    return out


# ---- batches ------------------------------------------------------------------------------------------------
def collate_structs(exs: list[dict]) -> tuple[dict, int]:
    """The structures of a batch: atoms and bonds end to end, pieces padded to the largest structure. With it, the
    number of species the batch is padded to (an entry with no ion points at N_TYPE times it)."""
    b = len(exs)
    nv = exs[0]["entry"].shape[1] if exs else N_SHIFT                 # the ions of a piece and an ion type (variants_of)
    n_atoms = np.array([len(e["atom"]) for e in exs], np.int64)
    a_off = _offsets(n_atoms)
    fm = max(1, max(len(e["depth"]) for e in exs))
    um = max(1, max(len(e["sp_mass"]) for e in exs))
    cat = np.concatenate
    out = {"atom": cat([e["atom"] for e in exs]), "a_mol": np.repeat(np.arange(b), n_atoms), "n_atoms": n_atoms.astype(np.float32),
           "edge": cat([e["edge"] + a_off[i] for i, e in enumerate(exs)], 1), "edge_feat": cat([e["edge_feat"] for e in exs]),
           "in_tok": cat([i * fm + e["in_f"] for i, e in enumerate(exs)]), "in_atom": cat([a_off[i] + e["in_a"] for i, e in enumerate(exs)]),
           "cut_tok": cat([i * fm + e["cut_f"] for i, e in enumerate(exs)]), "cut_in": cat([a_off[i] + e["cut_in"] for i, e in enumerate(exs)]),
           "cut_out": cat([a_off[i] + e["cut_out"] for i, e in enumerate(exs)]), "cut_feat": cat([e["cut_feat"] for e in exs]),
           "f_valid": np.zeros((b, fm), bool), "f_depth": np.zeros((b, fm), np.int64), "f_num": np.zeros((b, fm, NE + 2), np.float32),
           "ent": np.full((b, fm, N_TYPE, nv), N_TYPE * um, np.int64)}
    for i, e in enumerate(exs):
        f = len(e["depth"])
        out["f_valid"][i, :f] = True
        out["f_depth"][i, :f] = e["depth"]
        out["f_num"][i, :f] = e["num"]
        for t in range(N_TYPE):
            out["ent"][i, :f, t] = np.where(e["entry"] >= 0, t * um + e["entry"], N_TYPE * um)
    out["ent"] = out["ent"].reshape(b, fm * N_TYPE * nv)
    return out, um


def collate_pairs(exs: list[dict], pairs: list[tuple], um: int, cfg: Config | None = None) -> dict:
    """The (structure, spectrum) pairs of a batch. pairs: (place of the structure in exs, peaks' m/z, square roots of
    their intensities (peaks_of), adduct code, precursor m/z, collision energy, instrument code). reach: the cosine
    a perfect simulator would get, the share of the spectrum the structure's ions can fall on."""
    n = len(pairs)
    pm = max(1, max((len(p[1]) for p in pairs), default=1))
    out = {"p_mol": np.array([p[0] for p in pairs], np.int64), "p_adduct": np.array([p[3] for p in pairs], np.int64),
           "p_energy": np.array([p[5] for p in pairs], np.float32), "p_inst": np.array([p[6] for p in pairs], np.int64),
           "pk": np.zeros((n, pm), np.float32), "sp_slot": np.full((n, N_TYPE * um + 1), pm + 1, np.int64), "reach": np.zeros(n, np.float32)}
    for k, (i, mz, sq, adduct, prec, _, _) in enumerate(pairs):
        e = exs[i]
        u = len(e["sp_mass"])
        s = slots(e, mz, adduct, prec, cfg)
        out["pk"][k, : len(sq)] = sq
        hit = np.zeros(len(sq), bool)
        hit[s[s >= 0]] = True
        out["reach"][k] = float(np.sqrt((sq[hit] ** 2).sum() / max((sq**2).sum(), 1e-12))) if len(sq) else 0.0
        s = np.where(s == UNMATCHED, pm, np.where(s == IGNORED, pm + 1, s))
        for t in range(N_TYPE):
            out["sp_slot"][k, t * um : t * um + u] = s[t * u : (t + 1) * u]
    return out


def to_torch(batch: dict, dev=None) -> dict:
    import torch

    return {k: torch.from_numpy(v) if dev is None else torch.from_numpy(v).to(dev) for k, v in batch.items()}


# ---- the model ------------------------------------------------------------------------------------------------
def similarity(ps, sp_slot, pk, entropy: bool = False):
    """[pairs]: the cosine between predicted and measured spectra. ps [pairs, ions + 1] the predicted shares, sp_slot
    where each ion falls (a peak's place; pk.shape[1]: no peak there; pk.shape[1] + 1: not shown), pk [pairs, peaks].
    With `entropy`, their entropy similarity instead: both read as distributions (the shares as they are, pk over its
    sum), 1 - (2 H(mean) - H(predicted) - H(measured)) / ln 4, from 0 (nothing in common) to 1 (the same). A share on
    an ion with no peak, and a peak with no share, each cost half of themselves, however they are spread."""
    import torch

    pm = pk.shape[1]
    q = torch.zeros(len(ps), pm + 2, dtype=ps.dtype, device=ps.device).scatter_add_(1, sp_slot, ps)
    if entropy:
        p = q[:, :pm]
        total = pk.sum(1, keepdim=True)
        t = pk / total.clamp(min=1e-12)
        m = 0.5 * (p + t)
        xlx = lambda x: x * torch.log(x.clamp(min=1e-12))             # noqa: E731  (0 at 0, and a slope that stays a number there)
        off = (1.0 - p.sum(1)).clamp(min=0.0)                         # predicted where no peak is, or not predicted at all
        twice = (xlx(p) + xlx(t) - 2.0 * xlx(m)).sum(1) + off * math.log(2.0)
        return (1.0 - twice / math.log(4.0)).clamp(0.0, 1.0) * (total.squeeze(1) > 0)
    norm2 = (q[:, :pm] ** 2).sum(1) + (ps**2 * (sp_slot == pm)).sum(1)       # ions with no peak: each its own
    return (q[:, :pm] * pk).sum(1) / (norm2.sqrt() * pk.norm(dim=1)).clamp(min=1e-12)


def build_model(cfg: Config):
    import torch
    from torch import nn

    class Sim(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg                                            # how its structures are cut and its ions matched
            dg, d = cfg.dg, cfg.d
            self.atom_emb = nn.ModuleList([nn.Embedding(n, dg) for n in ATOM_SIZES])
            self.bond_emb = nn.ModuleList([nn.ModuleList([nn.Embedding(n, dg) for n in BOND_SIZES]) for _ in range(cfg.gnn_layers)])
            self.gnn_norm = nn.ModuleList([nn.LayerNorm(dg) for _ in range(cfg.gnn_layers)])
            self.gnn_mlp = nn.ModuleList([nn.Sequential(nn.Linear(dg, 2 * dg), nn.GELU(), nn.Linear(2 * dg, dg)) for _ in range(cfg.gnn_layers)])
            self.atom_norm = nn.LayerNorm(dg)
            self.tok_in, self.tok_out, self.tok_mol = nn.Linear(dg, d), nn.Linear(dg, d), nn.Linear(dg, d)
            self.cut_emb = nn.ModuleList([nn.Embedding(n, dg) for n in BOND_SIZES])
            self.cut = nn.Sequential(nn.Linear(3 * dg, d), nn.GELU(), nn.Linear(d, d))
            self.depth = nn.Embedding(4, d)
            self.num = nn.Linear(NE + 2, d)
            self.cls = nn.Parameter(torch.zeros(d))
            self.norm_in = nn.LayerNorm(d)
            layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, activation="gelu", batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.adduct = nn.Embedding(len(ADDUCTS), cfg.dc)
            self.inst = nn.Embedding(len(INSTRUMENTS), cfg.dc)
            self.energy = nn.Linear(3, cfg.dc)
            self.film = nn.Sequential(nn.Linear(cfg.dc, cfg.dc), nn.GELU(), nn.Linear(cfg.dc, 2 * d))
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)
            self.head = nn.Sequential(nn.Linear(d + (cfg.dc if cfg.late else 0), cfg.head), nn.GELU(), nn.Linear(cfg.head, N_TYPE * variants_of(cfg)))

        def pieces(self, b: dict):
            """[structures, pieces, d]: every piece of every structure, read once whatever the spectra."""
            atom = b["atom"]
            h = sum(emb(atom[:, j]) for j, emb in enumerate(self.atom_emb)).float()      # every sum over an index is taken in float32
            src, dst = b["edge"][0], b["edge"][1]
            for emb, norm, mlp in zip(self.bond_emb, self.gnn_norm, self.gnn_mlp):
                x = norm(h).float()
                msg = torch.relu(x[src] + sum(e(b["edge_feat"][:, j]) for j, e in enumerate(emb)).float())
                h = h + mlp(x + torch.zeros_like(x).index_add_(0, dst, msg)).float()
            h = self.atom_norm(h).float()
            n_mol, fm = b["f_valid"].shape
            dg = h.shape[1]
            mol_sum = torch.zeros(n_mol, dg, device=h.device).index_add_(0, b["a_mol"], h)
            in_sum = torch.zeros(n_mol * fm, dg, device=h.device).index_add_(0, b["in_tok"], h[b["in_atom"]])
            count = torch.zeros(n_mol * fm, device=h.device).index_add_(0, b["in_tok"], torch.ones(len(b["in_tok"]), device=h.device))
            total = b["n_atoms"].float().repeat_interleave(fm)
            t_in = in_sum / count.clamp(min=1).unsqueeze(1)
            t_out = (mol_sum.repeat_interleave(fm, 0) - in_sum) / (total - count).clamp(min=1).unsqueeze(1)
            cut = self.cut(torch.cat([h[b["cut_in"]], h[b["cut_out"]], sum(e(b["cut_feat"][:, j]) for j, e in enumerate(self.cut_emb)).float()], 1))
            tok = (self.tok_in(t_in) + self.tok_out(t_out)).float()
            tok = tok + torch.zeros_like(tok).index_add_(0, b["cut_tok"], cut.float())
            mol = self.tok_mol(mol_sum / b["n_atoms"].float().unsqueeze(1)).float()
            tok = tok.view(n_mol, fm, -1) + self.depth(b["f_depth"]) + self.num(b["f_num"]).float() + mol.unsqueeze(1)
            x = self.norm_in(torch.cat([(mol + self.cls).unsqueeze(1), tok], 1))
            pad = torch.cat([torch.zeros_like(b["f_valid"][:, :1]), ~b["f_valid"]], 1)
            return self.norm(self.body(x, src_key_padding_mask=pad)[:, 1:])

        def shares(self, h, b: dict):
            """[pairs, ions + 1]: how each pair's spectrum is shared among the structure's ions (they sum to 1 over the
            ions the spectrum can show; the last column is nothing)."""
            en = b["p_energy"].float()
            known = (en >= 0).float()
            e = torch.log1p(en.clamp(min=0)) / 5
            cond = self.adduct(b["p_adduct"]) + self.inst(b["p_inst"]) + self.energy(torch.stack([known, e * known, e * e * known], -1))
            gamma, beta = self.film(cond).chunk(2, -1)
            z = h[b["p_mol"]] * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            if cfg.late:                                                      # the conditions once more, next to every piece
                z = torch.cat([z, cond.to(z.dtype).unsqueeze(1).expand(-1, z.shape[1], -1)], -1)
            logit = self.head(z).float().flatten(1)                           # [pairs, pieces x types x variants]
            ent = b["ent"][b["p_mol"]]                                        # the ion of every entry
            ok = b["sp_slot"].gather(1, ent) != b["pk"].shape[1] + 1         # an ion the spectrum can show
            p = torch.softmax(logit.masked_fill(~ok, -1e4), 1) * ok
            return torch.zeros(len(p), b["sp_slot"].shape[1], dtype=p.dtype, device=p.device).scatter_add_(1, ent, p)

        def forward(self, b: dict):
            """[pairs]: the similarity (the cosine, or cfg.entropy's) between the spectrum predicted for the structure
            and the one measured."""
            return similarity(self.shares(self.pieces(b), b), b["sp_slot"], b["pk"], bool(cfg.entropy))

    return Sim()


def run_model(model, b: dict, amp: bool = False):
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = model.pieces(b)
    return similarity(model.shares(h.float(), b), b["sp_slot"], b["pk"], bool(getattr(getattr(model, "cfg", None), "entropy", 0)))


def on_peaks(ps, sp_slot, pk):
    """The predicted spectrum of every pair, peak by peak: ([pairs, peaks] what falls on each measured peak, the
    predicted spectrum taken with length 1, so that the cosine is the sum of these times the measured spectrum of
    length 1; [pairs] the part that falls on no peak, 1 minus the sum of their squares; [pairs] the cosine, as
    `similarity` gives it). The arguments are `similarity`'s."""
    import torch

    pm = pk.shape[1]
    q = torch.zeros(len(ps), pm + 2, dtype=ps.dtype, device=ps.device).scatter_add_(1, sp_slot, ps)
    norm = ((q[:, :pm] ** 2).sum(1) + (ps**2 * (sp_slot == pm)).sum(1)).sqrt()
    r = q[:, :pm] / norm.clamp(min=1e-12).unsqueeze(1)
    cos = (q[:, :pm] * pk).sum(1) / (norm * pk.norm(dim=1)).clamp(min=1e-12)
    return r, (1.0 - (r**2).sum(1)).clamp(0.0, 1.0), cos


def run_peaks(model, b: dict, amp: bool = False):
    """on_peaks of a batch (run_model, with the peaks kept apart)."""
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = model.pieces(b)
    return on_peaks(model.shares(h.float(), b), b["sp_slot"], b["pk"])


def score_structs(model, structs: list, spectra: list[tuple], energy, inst, dev, amp: bool = False, batch: int = 64) -> np.ndarray:
    """[candidates] float32: the mean, over the query's spectra, of the cosine between the spectrum the model predicts
    for each structure and the measured one. spectra: (m/z, intensity, adduct code, precursor m/z) as
    casmi26.zero.frag.spectra_of gives them; NaN for a structure that cannot be read (None) and for a query with no
    peak below its precursor."""
    import torch

    out = np.full(len(structs), np.nan, np.float32)
    specs = []
    for (mz, it, adduct, prec), en, ins in zip(spectra, energy, inst):
        pmz, sq = peaks_of(mz, it, prec)
        if len(pmz):
            specs.append((pmz, sq, int(adduct), float(prec), float(en), int(ins)))
    order = sorted((i for i, s in enumerate(structs) if s is not None), key=lambda i: len(structs[i].mask))
    if not specs or not order:
        return out
    cfg = getattr(model, "cfg", None)
    with torch.no_grad():
        for a in range(0, len(order), batch):
            part = order[a : a + batch]
            exs = [expand(structs[i], cfg) for i in part]
            sb, um = collate_structs(exs)
            pb = collate_pairs(exs, [(j, *s) for j in range(len(part)) for s in specs], um, cfg)
            cos = run_model(model, to_torch({**sb, **pb}, dev), amp)
            out[part] = cos.float().view(len(part), len(specs)).mean(1).cpu().numpy()
    return out


STATS = ("", "_max", "_min", "_w")   # over the query's spectra: the mean, the highest, the lowest, the mean weighted by their peaks


def cos_table(models: list, structs: list, spectra: list[tuple], energy, inst, dev, amp: bool = False, batch: int = 64) -> tuple:
    """([models, candidates, spectra] float32, [spectra] float64): for every model, the cosine between the spectrum it
    predicts for each structure and each measured spectrum of the query that has a peak below its precursor (the mean
    over them is score_structs), and how many such peaks each spectrum has. The structures are expanded once for all
    the models, which must cut and match alike (cut_of). NaN for a structure that cannot be read (None)."""
    import torch

    specs = []
    for (mz, it, adduct, prec), en, ins in zip(spectra, energy, inst):
        pmz, sq = peaks_of(mz, it, prec)
        if len(pmz):
            specs.append((pmz, sq, int(adduct), float(prec), float(en), int(ins)))
    out = np.full((len(models), len(structs), len(specs)), np.nan, np.float32)
    weight = np.array([len(s[0]) for s in specs], np.float64)
    order = sorted((i for i, s in enumerate(structs) if s is not None), key=lambda i: len(structs[i].mask))
    if not specs or not order:
        return out, weight
    cfg = getattr(models[0], "cfg", None) if models else None
    cuts = {json.dumps(cut_of(getattr(m, "cfg", None) or Config()), sort_keys=True) for m in models}
    if len(cuts) > 1:
        raise ValueError("cos_table takes models that cut and match alike: these are cut in " + f"{len(cuts)} ways")
    with torch.no_grad():
        for a in range(0, len(order), batch):
            part = order[a : a + batch]
            exs = [expand(structs[i], cfg) for i in part]
            sb, um = collate_structs(exs)
            b = to_torch({**sb, **collate_pairs(exs, [(j, *s) for j in range(len(part)) for s in specs], um, cfg)}, dev)
            for m, model in enumerate(models):
                out[m, part] = run_model(model, b, amp).float().view(len(part), len(specs)).cpu().numpy()
    return out, weight


def peak_plan(structs: list, spectra: list[tuple], energy, inst, cfg: Config | None = None, batch: int = 64) -> dict:
    """Everything peak_table needs of a query but the models, as numpy (a loader's worker can make it): the peaks of
    each spectrum, where the peaks the simulator is asked about stand among them, and the batches to run."""
    sizes = np.array([len(np.asarray(mz)) for mz, *_ in spectra], np.int64)
    first = _offsets(sizes)
    specs, where, which = [], [], []
    for k, ((mz, it, adduct, prec), en, ins) in enumerate(zip(spectra, energy, inst)):
        pmz, sq = peaks_of(mz, it, prec)
        if len(pmz):
            specs.append((pmz, sq, int(adduct), float(prec), float(en), int(ins)))
            where.append(first[k] + peak_places(mz, it, prec))
            which.append(k)
    order = sorted((i for i, st in enumerate(structs) if st is not None), key=lambda i: len(structs[i].mask))
    batches = []
    for a in range(0, len(order) if specs else 0, batch):
        part = np.asarray(order[a : a + batch], np.int64)
        exs = [expand(structs[i], cfg) for i in part]
        sb, um = collate_structs(exs)
        batches.append((part, {**sb, **collate_pairs(exs, [(j, *sp) for j in range(len(part)) for sp in specs], um, cfg)}))
    return {"structs": len(structs), "sizes": sizes, "where": where, "which": np.asarray(which, np.int64), "batches": batches}


def peak_run(models: list, plan: dict, dev, amp: bool = False) -> tuple:
    """peak_table's three arrays from a peak_plan (its batches as numpy or as tensors)."""
    import torch

    n, sizes, where, which = plan["structs"], plan["sizes"], plan["where"], plan["which"]
    share = np.zeros((len(models), n, int(sizes.sum())), np.float32)
    lost = np.full((len(models), n, len(sizes)), np.nan, np.float32)
    cos = np.full((len(models), n, len(sizes)), np.nan, np.float32)
    with torch.no_grad():
        for part, b in plan["batches"]:
            part = np.asarray(part, np.int64)
            b = {k: (v if torch.is_tensor(v) else torch.from_numpy(v)).to(dev) for k, v in b.items()}
            for m, model in enumerate(models):
                r, gone, c = (x.float().cpu().numpy() for x in run_peaks(model, b, amp))
                r = r.reshape(len(part), len(where), -1)
                for j, at in enumerate(where):
                    share[m, part[:, None], at[None, :]] = r[:, j, : len(at)]
                lost[m, part[:, None], which[None, :]] = gone.reshape(len(part), len(where))
                cos[m, part[:, None], which[None, :]] = c.reshape(len(part), len(where))
    return share, lost, cos


def peak_table(models: list, structs: list, spectra: list[tuple], energy, inst, dev, amp: bool = False, batch: int = 64) -> tuple:
    """What every model predicts on every peak of a query, for a judge that reads it (casmi26.zero.xrich.share_bytes):
      share [models, candidates, peaks] float32  every peak of the query's spectra in order, as the judge's codes lay
            them: what the spectrum predicted for the structure puts on that peak (on_peaks); 0 where no ion of the
            structure falls, and on the peaks the simulator is not asked about (at the precursor, or of no intensity)
      lost  [models, candidates, spectra] float32  the part of the predicted spectrum that falls on no peak; NaN for
            a spectrum the simulator is not asked about, and for a structure that cannot be read (None)
      cos   [models, candidates, spectra] float32  the cosine (cos_table's, with NaN in the same places)
    The models must cut and match alike."""
    cfg = getattr(models[0], "cfg", None) if models else None
    cuts = {json.dumps(cut_of(getattr(m, "cfg", None) or Config()), sort_keys=True) for m in models}
    if len(cuts) > 1:
        raise ValueError("peak_table takes models that cut and match alike: these are cut in " + f"{len(cuts)} ways")
    return peak_run(models, peak_plan(structs, spectra, energy, inst, cfg, batch), dev, amp)


def cos_scorers(scorers: list, frs: list, smiles, spectra: list[tuple], energy, inst, batch: int = 64) -> tuple:
    """cos_table for Scorers that may cut and match differently: each reads the candidates as its checkpoint was
    trained, and those that cut alike share their structures. frs: the candidates' pieces with their atoms; smiles:
    their structures."""
    out, weight = None, np.zeros(0)
    groups: dict = {}
    for k, sc in enumerate(scorers):
        groups.setdefault(sc.cut, []).append(k)
    for ks in groups.values():
        first = scorers[ks[0]]
        cos, weight = cos_table([scorers[k].model for k in ks], first.structs(frs, smiles), spectra, energy, inst, first.dev, False, batch)
        if out is None:
            out = np.full((len(scorers), *cos.shape[1:]), np.nan, np.float32)
        out[ks] = cos
    return out, weight


def peaks_scorers(scorers: list, frs: list, smiles, spectra: list[tuple], energy, inst, batch: int = 64, want=()) -> tuple:
    """cos_scorers, and for the Scorers at the places `want` of the list what each predicts on every peak of the query,
    for a judge that reads it: (cos, weight, {place: (share [candidates, peaks], lost [candidates, spectra])}), as
    peak_table gives them. The structures are cut once per cut, and a wanted Scorer runs once for both."""
    out, weight, said = None, np.zeros(0), {}
    groups: dict = {}
    for k, sc in enumerate(scorers):
        groups.setdefault(sc.cut, []).append(k)
    for ks in groups.values():
        first = scorers[ks[0]]
        structs, models = first.structs(frs, smiles), [scorers[k].model for k in ks]
        if any(k in want for k in ks):
            plan = peak_plan(structs, spectra, energy, inst, first.cfg, batch)
            share, lost, full = peak_run(models, plan, first.dev)
            cos, weight = full[:, :, plan["which"]], np.array([len(w) for w in plan["where"]], np.float64)
            said.update({k: (share[j], lost[j]) for j, k in enumerate(ks) if k in want})
        else:
            cos, weight = cos_table(models, structs, spectra, energy, inst, first.dev, False, batch)
        if out is None:
            out = np.full((len(scorers), *cos.shape[1:]), np.nan, np.float32)
        out[ks] = cos
    return out, weight, said


def fingerprint(model) -> str:
    """A name for a model's weights, the same after its checkpoint is copied or saved again: a judge that reads a
    simulator's shares (casmi26.zero.xshare) names the simulator this way, and takes no other."""
    import hashlib

    h = hashlib.md5()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def spectrum_stats(cos: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """[..., candidates, len(STATS)] float32 from cos_table's [..., candidates, spectra]: the mean over the query's
    spectra, the highest value, the lowest, and the mean weighted by the peaks of each spectrum. NaN where there is no
    spectrum, or no value."""
    if cos.shape[-1] == 0:
        return np.full((*cos.shape[:-1], len(STATS)), np.nan, np.float32)
    w = np.asarray(weight, np.float64) / max(float(np.sum(weight)), 1e-12)
    return np.stack([cos.mean(-1), cos.max(-1), cos.min(-1), (cos * w).sum(-1)], -1).astype(np.float32)


# ---- the training file's structures, cut once ---------------------------------------------------------------
def truths(folds) -> pd.Series:
    """molecule -> its structure as the file writes it: of the structure with the most spectra, as casmi26.zero.encdata
    and casmi26.zero.mine choose it."""
    st = pd.read_parquet(Path(folds) / "molecules.parquet", columns=["mol", "inchikey14", "smiles", "parent", "mass", "n_spec"])
    st = st[st["parent"].notna() & np.isfinite(st["mass"].to_numpy(np.float64))]
    rep = st.sort_values(["mol", "n_spec", "inchikey14"], ascending=[True, False, True]).drop_duplicates("mol")
    return pd.Series(rep["smiles"].to_numpy(dtype=object), index=rep["mol"].to_numpy(dtype=object))


def _struct_one(i: int):
    try:
        st = struct_of(_S["smiles"][i], _S.get("cfg"))
    except Exception as err:  # noqa: BLE001  (one structure that breaks must not cost the others)
        return i, f"{type(err).__name__}: {err}"
    if st is None:
        return i, None
    return i, (st.atom, st.hyd, st.bond, st.bond_feat, np.packbits(st.mask, axis=1), len(st.mask))


def signature(folds, cfg: Config | None = None) -> dict:
    return {"schema": SCHEMA, "split_md5": hashlib.md5((Path(folds) / "molecules.parquet").read_bytes()).hexdigest(),
            "cut": file_cut(cfg) if cfg else CUT}


class Structs:
    """The structures of the training file's molecules, cut (the file `structures` wrote), in the order of a cache's
    molecules: get(i) is the Struct of molecule i of the cache, None when it has none."""

    def __init__(self, path, data: Data, cfg: Config | None = None):
        cfg = cfg or Config()
        path = cut_dir(path, cfg)                                    # the folder of this cut: PATH itself for the cut as it stands
        z = np.load(Path(path) / "sim_structs.npz", allow_pickle=False)
        self.info = json.loads((Path(path) / "sim_structs.json").read_text())
        if self.info.get("signature", {}).get("schema") != SCHEMA:
            raise ValueError(f"{path} was written as {self.info.get('signature', {}).get('schema')}, this code reads {SCHEMA}")
        if self.info["signature"].get("cut") != file_cut(cfg):
            raise ValueError(f"{path} holds structures cut as {self.info['signature'].get('cut')}, this run cuts as {file_cut(cfg)}")
        names = {m: k for k, m in enumerate(z["mol"].tolist())}
        self.at = np.array([names.get(m, -1) for m in data.mols["mol"]], np.int64)
        self.atom, self.hyd, self.bond, self.bond_feat, self.bits = z["atom"], z["hyd"], z["bond"], z["bond_feat"], z["bits"]
        self.a_off, self.b_off, self.m_off, self.pieces = z["a_off"], z["b_off"], z["m_off"], z["pieces"]

    def has(self) -> np.ndarray:
        return self.at >= 0

    def get(self, i: int) -> Struct | None:
        k = int(self.at[i])
        if k < 0:
            return None
        a0, a1, b0, b1 = self.a_off[k], self.a_off[k + 1], self.b_off[k], self.b_off[k + 1]
        n, f = int(a1 - a0), int(self.pieces[k])
        bits = self.bits[self.m_off[k] : self.m_off[k + 1]].reshape(f, -1)
        return Struct(self.atom[a0:a1], self.hyd[a0:a1], self.bond[b0:b1], self.bond_feat[b0:b1], np.unpackbits(bits, axis=1)[:, :n].astype(bool))


def structures(folds, out, procs: int = 1, limit: int = 0, cfg: Config | None = None) -> dict:
    """Cut every molecule of the split once and write OUT/sim_structs.npz; a folder written from the same split by the
    same code is kept. cfg: a configuration that cuts otherwise than CUT; its structures go to cut_dir(OUT, cfg)."""
    start = time.time()
    cfg = cfg or Config()
    f_max = cfg.f_max
    out = cut_dir(out, cfg)
    out.mkdir(parents=True, exist_ok=True)
    sig = {**signature(folds, cfg), "limit": limit}
    note = out / "sim_structs.json"
    if note.exists() and (out / "sim_structs.npz").exists():
        old = json.loads(note.read_text())
        if old.get("signature") == sig:
            log(f"{out}: the structures of this split are cut already ({old['molecules']:,} molecules): kept")
            return old
    note.unlink(missing_ok=True)
    t = truths(folds)
    if limit:
        t = t.iloc[:limit]
    names, smiles = t.index.to_numpy(dtype=object), t.to_numpy(dtype=object)
    _S.update(smiles=smiles, cfg=cfg)
    log(f"cutting the structures of {len(names):,} molecules on {procs} cores" + (f" ({cut_text(Config(f_max=cfg.f_max, depth3=cfg.depth3))}), to {out}" if file_cut(cfg) != CUT else ""))
    keep: dict = {k: [] for k in ("atom", "hyd", "bond", "bond_feat", "bits")}
    mols, n_pieces, uncut, broken = [], [], 0, []

    def take(i, got):
        nonlocal uncut
        if got is None:
            uncut += 1
        elif isinstance(got, str):
            broken.append(f"{names[i]}: {got}")
        else:
            for k, v in zip(keep, got[:5]):
                keep[k].append(v)
            mols.append(names[i]); n_pieces.append(got[5])

    try:
        if procs > 1 and len(names) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs) as pool:
                for n, (i, got) in enumerate(pool.imap(_struct_one, range(len(names)), chunksize=64), 1):
                    take(i, got)
                    if n % 50000 == 0:
                        log(f"{n:,} of {len(names):,} molecules")
        else:
            for i in range(len(names)):
                take(*_struct_one(i))
    finally:
        _S.clear()
    if not mols or len(broken) > 0.02 * len(names):
        raise RuntimeError(f"{len(mols):,} structures cut and {len(broken):,} broke; the first: " + " | ".join(broken[:3]))
    cat = np.concatenate
    tmp = out / f"sim_structs.{os.getpid()}.tmp.npz"
    np.savez(tmp, mol=np.array(mols, dtype=str), atom=cat(keep["atom"]), hyd=cat(keep["hyd"]), bond=cat(keep["bond"]),
             bond_feat=cat(keep["bond_feat"]), bits=cat([b.ravel() for b in keep["bits"]]),
             a_off=_offsets([len(a) for a in keep["atom"]]), b_off=_offsets([len(b) for b in keep["bond"]]),
             m_off=_offsets([b.size for b in keep["bits"]]), pieces=np.array(n_pieces, np.int32))
    tmp.replace(out / "sim_structs.npz")
    info = {"signature": sig, "molecules": len(mols), "uncut": uncut, "broken": len(broken), "broken_first": broken[:3],
            "pieces": round(float(np.mean(n_pieces)), 1), "full": int((np.array(n_pieces) >= f_max).sum()),
            "atoms": round(float(np.mean([len(a) for a in keep["atom"]])), 1),
            "bytes": int((out / "sim_structs.npz").stat().st_size), "seconds": round(time.time() - start, 1)}
    note.write_text(json.dumps(info, indent=1) + "\n")                # written last: a folder with it is whole
    print(f"ZSIM structures: {info['molecules']:,} molecules cut ({uncut:,} more cannot be read or cut), {info['atoms']} atoms and "
          f"{info['pieces']} pieces each ({info['full']:,} hold more than {f_max} pieces and keep the shallowest); "
          f"{info['bytes'] / 1e6:.0f} MB; {info['seconds']:.0f} s", flush=True)
    if broken:
        print(f"ZSIM structures warning: {len(broken):,} molecules broke and are left out; the first: " + " | ".join(broken[:3]), flush=True)
    return info


# ---- training batches ---------------------------------------------------------------------------------------
def rows_for(data: Data, mol: int, inst: int | None = None) -> np.ndarray:
    """The molecule's spectra the simulator learns from: those with an adduct we can read, when it has any; of one
    instrument only, when a code is given."""
    rows = data.rows_of(mol)
    known = data.row_known[rows]
    rows = rows[known] if known.any() and not known.all() else rows
    return rows if inst is None else rows[data.row_inst[rows] == inst]


def with_inst(data: Data, inst: int) -> np.ndarray:
    """[molecules] bool: the molecules `rows_for` gives a spectrum of that instrument."""
    n = len(data.mols)
    some = np.zeros(n, bool)
    some[data.row_mol[data.row_known]] = True                        # a molecule with a readable adduct is read on those spectra only
    used = data.row_known | ~some[data.row_mol]
    out = np.zeros(n, bool)
    out[data.row_mol[used & (data.row_inst == inst)]] = True
    return out


class Negs:
    """The hard negatives a contrastive phase shows (casmi26.zero.mine): for every molecule of the cache, the
    structures of the kinds asked. They are kept as one block of bytes, which the loader's workers share. The fold copy
    never gets a `blocked` one: the panel, its margin, and whatever is another drawing of one of their structures."""

    def __init__(self, neg, data: Data, kinds=("near", "iso"), copy: str = "fold", same: bool = False):
        from casmi26.zero import mine

        kinds = tuple(kinds)
        unknown = [k for k in kinds if k not in mine.KINDS.values()]
        if unknown or not kinds:
            raise ValueError(f"the kinds of hard negatives are {', '.join(mine.KINDS.values())}, not {', '.join(unknown) or 'none'}")
        codes = [c for c, name in mine.KINDS.items() if name in kinds]
        t = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles", "key14", "same", "blocked"])
        keep = np.array(t["kind"].isin(codes), bool)
        if copy == "fold":
            keep &= ~t["blocked"].to_numpy(bool)
        if same:                                                     # the isomers alone, each once (a structure may be near and iso)
            keep &= t["same"].to_numpy(bool)
            idx = np.flatnonzero(keep)
            dup = np.zeros(len(t), bool)
            dup[idx] = t.iloc[idx].duplicated(["mol", "key14"]).to_numpy()
            keep &= ~dup
        at = pd.Index(data.mols["mol"].to_numpy(dtype=object)).get_indexer(t["mol"].to_numpy(dtype=object))
        keep &= at >= 0
        at, smiles = at[keep], t["smiles"].to_numpy(dtype=object)[keep]
        del t
        self.kinds, self.copy, self.same = kinds, copy, bool(same)
        self.text = np.frombuffer("".join(smiles).encode("ascii", "replace"), np.uint8)
        self.s_off = _offsets(np.fromiter((len(s) for s in smiles), np.int64, len(smiles)))
        self.row = np.argsort(at, kind="stable")                     # the negatives of a molecule, in the file's order (the most alike first)
        self.m_off = _offsets(np.bincount(at, minlength=len(data.mols)))
        self.count = np.diff(self.m_off)

    def get(self, mol: int, j: int) -> str:
        """The j-th negative of a molecule of the cache."""
        k = int(self.row[self.m_off[mol] + j])
        return self.text[self.s_off[k] : self.s_off[k + 1]].tobytes().decode("ascii")


def wrong_struct(smiles: str, cfg: Config | None = None) -> Struct | None:
    """A negative's structure, cut as the model reads it; None when it cannot be read (it is then left out)."""
    try:
        return struct_of(smiles, cfg)
    except Exception:  # noqa: BLE001  (one structure that breaks must not cost the step)
        return None


def contrast_batch(groups: list, data, cfg: Config | None = None) -> dict | None:
    """A batch of a contrastive step. groups: for every molecule, ([its own structure, the negatives' ...], the rows
    of its spectra). Every spectrum is paired with all the structures of its molecule: `grp` says which spectrum a
    pair belongs to, `pos` which pairs are the answer's (the first structure's)."""
    structs, pairs, grp, pos, g = [], [], [], [], 0
    for sts, rows in groups:
        base = len(structs)
        structs.extend(sts)
        for r in rows:
            p = pair_of(data, base, int(r))
            if p is None:
                continue
            for k in range(len(sts)):
                pairs.append((base + k, *p[1:]))
                grp.append(g)
                pos.append(k == 0)
            g += 1
    if not pairs:
        return None
    exs = [expand(s, cfg) for s in structs]
    sb, um = collate_structs(exs)
    return {**sb, **collate_pairs(exs, pairs, um, cfg), "grp": np.asarray(grp, np.int64), "pos": np.asarray(pos, bool)}


def contrast_loss(cos, grp, pos, tau: float) -> tuple:
    """(the cross-entropy of the answer among the structures shown for the same spectrum, the share of those spectra
    where the answer has the highest cosine). cos [pairs]; grp [pairs] the spectrum of every pair; pos [pairs] the
    answer's pairs, one a spectrum. A spectrum shown with the answer alone teaches nothing here and is left out."""
    import torch

    cos = cos.float()
    groups = int(grp.max()) + 1 if len(grp) else 0
    logit = cos / tau
    total = torch.zeros(groups, dtype=logit.dtype, device=logit.device).index_add_(0, grp, logit.exp())
    size = torch.zeros(groups, dtype=logit.dtype, device=logit.device).index_add_(0, grp, torch.ones_like(logit))
    g = grp[pos]
    many = size[g] > 1
    if not bool(many.any()):
        return cos.sum() * 0.0, 0.0
    ce = (total[g].log() - logit[pos])[many]
    with torch.no_grad():
        top = torch.full((groups,), -1e9, dtype=cos.dtype, device=cos.device).scatter_reduce_(0, grp, cos, "amax")
        first = float((cos[pos] >= top[g] - 1e-9)[many].float().mean())
    return ce.mean(), first


def phase_text(phase: dict | None, kept: int | None = None) -> str:
    """How a checkpoint of a second phase came to be, for the logs ('' for a checkpoint of one training). kept: the
    step of the phase the checkpoint is; at 0 it is the simulator the phase started from, and the text says so."""
    if not phase:
        return ""
    parts = []
    if phase.get("contrast"):
        parts.append(f"a contrastive phase ({phase['c_neg']} {' and '.join(phase['kinds'])} negatives a molecule"
                     + (", isomers alone" if phase.get("same") else "") + f", weight {phase['contrast']:g}"
                     + (f", regression {phase['reg']:g}" if "reg" in phase else "") + ")")
    if phase.get("only_inst"):
        parts.append(f"a phase on the {phase['only_inst']} spectra alone")
    what = " and ".join(parts) or "a second phase"
    if kept == 0:
        return f"the start of {what}, no step of which was kept: the simulator it began from, at its step {phase.get('init_step')}"
    return f"after {what}, from step {phase.get('init_step')}"


def pair_of(data, j: int, r: int) -> tuple | None:
    """One spectrum of the cache as collate_pairs takes it (None when no peak is left below its precursor)."""
    a, b = int(data.off[r]), int(data.off[r + 1])
    prec = float(data.row_prec[r])
    mz, sq = peaks_of(data.mz[a:b], data.it[a:b], prec)
    return (j, mz, sq, int(data.row_adduct[r]), prec, float(data.row_energy[r]), int(data.row_inst[r])) if len(mz) else None


def make_batch(structs: list, rows: list, data, cfg: Config | None = None) -> dict | None:
    """A batch from structures and, for each, the rows of its spectra in the cache."""
    exs = [expand(s, cfg) for s in structs]
    pairs = [p for j, rr in enumerate(rows) for p in (pair_of(data, j, int(r)) for r in rr) if p is not None]
    if not pairs:
        return None
    sb, um = collate_structs(exs)
    return {**sb, **collate_pairs(exs, pairs, um, cfg)}


HALF_SALT = "zero-half-v1"


def half_of(mols) -> np.ndarray:
    """The half (0 or 1) each molecule falls in, from its id alone: the same in every run and on every machine. A
    simulator trained `without` a half never saw its molecules, so what it predicts for them is what it would for a
    molecule of the test. casmi26.zero.xshare reads every molecule with the half that never saw it (a cross-fit)."""
    return np.fromiter((zlib.crc32(f"{HALF_SALT}:{m}".encode()) & 1 for m in mols), np.int8, len(mols))


def usable(st: Structs, data: Data, copy: str, without: int | None = None) -> np.ndarray:
    """The molecules a copy trains on: with a structure cut and spectra; for `fold`, trainable ones only; `without`:
    none of that half (half_of)."""
    ok = st.has() & (np.diff(data.mol_off) > 0)
    if without is not None:
        ok = ok & (half_of(data.mols["mol"]) != without)
    return np.flatnonzero(ok & data.mol_trainable) if copy == "fold" else np.flatnonzero(ok)


def make_stream(st: Structs, data: Data, cfg: Config, copy: str, seed: int, inst: int | None = None, negs: Negs | None = None,
                k_neg: int = 0, c_batch: int = 0, without: int | None = None):
    """The batches a copy trains on. inst: the spectra of one instrument only. negs: the batches of a contrastive
    phase, c_batch molecules each with its own structure and up to k_neg of its hard negatives, cut as they are drawn.
    without: no molecule of that half (half_of)."""
    import torch

    class Stream(torch.utils.data.IterableDataset):
        def __init__(self):
            pool = usable(st, data, copy, without)
            if inst is not None:
                pool = pool[with_inst(data, inst)[pool]]
            if negs is not None:
                pool = pool[negs.count[pool] > 0]
            self.pool = pool

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([seed, info.id if info else 0])
            b = cfg.batch if negs is None else max(1, c_batch)
            while True:                                              # 8 batches drawn at once and cut by size: less padding
                mols = rng.choice(self.pool, 8 * b)
                order = np.argsort(st.pieces[st.at[mols]], kind="stable")
                cuts = [mols[order[i : i + b]] for i in range(0, len(order), b)]
                for j in rng.permutation(len(cuts)):
                    rows = []
                    for m in cuts[j]:
                        r = rows_for(data, int(m), inst)
                        rows.append(r if len(r) <= cfg.k_spec else rng.choice(r, cfg.k_spec, replace=False))
                    if negs is None:
                        batch = make_batch([st.get(int(m)) for m in cuts[j]], rows, data, cfg)
                    else:
                        groups = []
                        for m, r in zip(cuts[j], rows):
                            n = int(negs.count[m])
                            wrong = [wrong_struct(negs.get(int(m), int(k)), cfg) for k in rng.choice(n, min(k_neg, n), replace=False)]
                            groups.append(([st.get(int(m)), *(s for s in wrong if s is not None)], r))
                        batch = contrast_batch(groups, data, cfg)
                    if batch is not None:
                        yield to_torch(batch)

    return Stream()


# ---- what a copy is worth on molecules it did not train on --------------------------------------------------
def margin_batches(st: Structs, data: Data, mols: np.ndarray, cfg: Config, batch: int = 128) -> list:
    """The selection set as fixed batches: each molecule asked as the bench asks it (at most k_spec spectra)."""
    mols = mols[np.argsort(st.pieces[st.at[mols]], kind="stable")]
    out = []
    for a in range(0, len(mols), batch):
        part = mols[a : a + batch]
        b = make_batch([st.get(int(m)) for m in part], [data.query_rows(int(m), cfg.k_spec) for m in part], data, cfg)
        if b is not None:
            out.append(to_torch(b))
    return out


def evaluate(model, batches: list, dev, amp: bool) -> dict:
    """The mean cosine over the pairs of fixed batches, and the cosine a perfect simulator would get there."""
    import torch

    model.eval()
    cos, reach = [], []
    with torch.no_grad():
        for b in batches:
            cos.append(run_model(model, {k: v.to(dev) for k, v in b.items()}, amp).float().cpu().numpy())
            reach.append(b["reach"].numpy())
    model.train()
    cos, reach = (np.concatenate(x) if x else np.zeros(0) for x in (cos, reach))
    return {"pairs": int(len(cos)), "cos": float(cos.mean()) if len(cos) else 0.0, "reach": float(reach.mean()) if len(reach) else 0.0,
            **({"entropy": 1} if getattr(getattr(model, "cfg", None), "entropy", 0) else {})}


def _rank_one(job) -> dict | None:
    i, smiles, kind = job
    data = _S["data"]
    frs = [frag.pieces(s, atoms=True) for s in smiles]
    keep = np.array([len(f) > 0 for f in frs], bool)
    rows = data.query_rows(i, frag.MAX_SPEC)
    if not keep[0] or keep.sum() < 2 or not len(rows):
        return None
    frs = [f for f, k in zip(frs, keep) if k]
    spectra = frag.spectra_of(data, rows)
    cfg = _S.get("cfg")
    kept = [s for s, k in zip(smiles, keep) if k]
    return {"structs": [struct(pieces_for(s, cfg, f), cfg) for s, f in zip(kept, frs)], "spectra": spectra, "energy": data.row_energy[rows],
            "inst": data.row_inst[rows], "kind": np.asarray(kind)[keep], "hand": frag.columns(frs, spectra)[:, 0]}


def rank_sets(data: Data, folds, neg, mols: np.ndarray, procs: int = 1, cfg: Config | None = None, same: bool = False) -> list:
    """For molecules of the cache: their own structure and their hard negatives (casmi26.zero.mine; those a fold copy
    may see), cut, with the query the bench would ask: what `evaluate_rank` judges. same: the isomers alone (the
    negatives with the molecule's formula), each structure once."""
    names = data.mols["mol"].to_numpy(dtype=object)
    truth = truths(folds).reindex(names[mols]).to_numpy(dtype=object)
    ng = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles", "key14", "same", "blocked"])
    ng = ng[~ng["blocked"].to_numpy(bool) & ng["mol"].isin(set(names[mols]))]
    if same:
        ng = ng[ng["same"].to_numpy(bool)].drop_duplicates(["mol", "key14"])
    by = {m: g for m, g in ng.groupby("mol", sort=False)}
    jobs = [(int(i), [t, *by[names[i]]["smiles"].tolist()], np.r_[0, by[names[i]]["kind"].to_numpy(np.int64)])
            for i, t in zip(mols, truth) if isinstance(t, str) and names[i] in by]
    _S.update(data=data, cfg=cfg)
    try:
        if procs > 1 and len(jobs) > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(procs) as pool:
                got = pool.map(_rank_one, jobs, chunksize=8)
        else:
            got = [_rank_one(j) for j in jobs]
    finally:
        _S.clear()
    return [g for g in got if g is not None]


def _standing(score: np.ndarray) -> tuple[float, float]:
    """(reciprocal rank, share of the first place) of candidate 0, ties sharing their places."""
    better, tied = int((score[1:] > score[0]).sum()), int((score[1:] == score[0]).sum())
    return float(np.mean(1.0 / (better + 1 + np.arange(tied + 1)))), (1.0 / (tied + 1) if better == 0 else 0.0)


def evaluate_rank(model, sets: list, dev, amp: bool) -> dict:
    """The model as a judge: where a molecule's own structure stands among its hard negatives by the simulator's
    cosine, next to the fragments' fixed column (frag_pars) on the same structures."""
    from casmi26.zero import mine

    model.eval()
    got = {"rr": [], "first": [], "rr_hand": [], "first_hand": []}
    wins = {name: [[], []] for name in mine.KINDS.values()}
    for s in sets:
        score = score_structs(model, s["structs"], s["spectra"], s["energy"], s["inst"], dev, amp)
        hand = np.nan_to_num(s["hand"], nan=-1.0)
        score = np.nan_to_num(score, nan=-1.0)
        for name, x in (("", score), ("_hand", hand)):
            rr, first = _standing(x)
            got[f"rr{name}"].append(rr); got[f"first{name}"].append(first)
        for code, name in mine.KINDS.items():
            sel = s["kind"] == code
            if sel.any():
                for slot, x in enumerate((score, hand)):
                    wins[name][slot].append(float(np.mean((x[0] > x[sel]) + 0.5 * (x[0] == x[sel]))))
    model.train()
    mean = lambda v: float(np.mean(v)) if v else 0.0  # noqa: E731
    return {"molecules": len(got["rr"]), "mrr": mean(got["rr"]), "first": mean(got["first"]), "mrr_hand": mean(got["rr_hand"]),
            "first_hand": mean(got["first_hand"]),
            "beats": {name: {"sim": round(mean(w[0]), 4), "hand": round(mean(w[1]), 4), "molecules": len(w[0])} for name, w in wins.items() if w[0]}}


def eval_text(r: dict, rank: dict | None) -> str:
    out = (f"{r['pairs']:,} spectra | entropy similarity {r['cos']:.4f} (as a cosine the pieces can reach {r['reach']:.4f})" if r.get("entropy")
           else f"{r['pairs']:,} spectra | cosine {r['cos']:.4f} (the pieces can reach {r['reach']:.4f})")
    if rank and rank.get("molecules"):
        out += (f" | as a judge, {rank['molecules']:,} molecules against their hard negatives: the answer first {rank['first']:.1%} "
                f"(pieces by intensity: {rank['first_hand']:.1%}), MRR {rank['mrr']:.4f} ({rank['mrr_hand']:.4f}); it beats a negative, by kind: "
                + ", ".join(f"{name} {d['sim']:.1%} ({d['hand']:.1%})" for name, d in rank["beats"].items()))
    return out


# ---- training -----------------------------------------------------------------------------------------------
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


def train(cache, folds, out, copy: str = "fold", structs=None, neg=None, minutes: float = 150.0, steps: int = 0, workers: int = 8,
          seed: int = 0, cfg: Config | None = None, device: str | None = None, eval_minutes: float = 10.0, select: int = 2000,
          rank_select: int = 250, limit: int = 0, log_every: int = 200, keep_every: float = 0.0, init=None, over: dict | None = None,
          contrast: float = 0.0, c_neg: int = 3, c_kinds=("near", "iso"), c_tau: float = 0.1, c_batch: int = 0, c_drop: float = 0.01,
          only_inst: str | None = None, without: int | None = None, c_same: bool = False, c_reg: float = 1.0) -> dict:
    """init: the checkpoint a second phase starts from (its network and cut are kept; `over` says what else changes,
    the learning rate for one). contrast, c_*: the contrastive loss of that phase (c_same: the isomers alone, as
    negatives and as the judge the step is kept on; c_reg: the weight of the regression). only_inst: one instrument's spectra.
    without: 0 or 1, the copy never sees the molecules of that half (half_of): one of the two simulators of a cross-fit."""
    import torch

    if copy not in ("fold", "all"):
        raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
    if without not in (None, 0, 1):
        raise ValueError(f"the molecules fall in half 0 or half 1: a copy is trained without one of them, not without {without!r}")
    c_kinds = tuple(c_kinds)
    if contrast < 0 or c_neg < 1 or c_tau <= 0:
        raise ValueError(f"a contrastive phase has a weight of 0 or more, 1 negative or more and a temperature above 0, not {contrast}, {c_neg}, {c_tau}")
    if c_reg < 0 or (c_same and not contrast):
        raise ValueError(f"the regression weighs 0 or more ({c_reg}), and a phase on the isomers alone (--c-same) is a contrastive phase (--contrast above 0)")
    if contrast and not (neg and (Path(neg) / "neg.parquet").exists()):
        raise ValueError("a contrastive phase needs the hard negatives of casmi26.zero.mine (--neg)")
    if (contrast or only_inst) and not init:
        raise ValueError("the contrastive loss and the phase on one instrument are a second phase: they start from a checkpoint (--init)")
    if only_inst is not None and only_inst not in INSTRUMENTS:
        raise ValueError(f"the instruments are {', '.join(INSTRUMENTS)}, not {only_inst!r}")
    inst = INSTRUMENTS.index(only_inst) if only_inst is not None else None
    first = None                                                     # the checkpoint a second phase starts from
    if init:
        if cfg is not None:
            raise ValueError("a run that starts from a checkpoint takes the checkpoint's configuration: what changes goes in over=")
        first = torch.load(init, map_location="cpu", weights_only=False)
        if first.get("schema") != SCHEMA:
            raise ValueError(f"{init} was written as {first.get('schema')}, this code reads {SCHEMA}")
        if copy == "fold" and first.get("copy") != "fold":
            raise ValueError(f"the fold copy would start from {init}, a copy that has seen the panel ({first.get('copy')})")
        if first.get("without") != without:                          # a phase keeps what its start never saw, and adds nothing to it
            said = {None: "on every molecule", 0: "without half 0", 1: "without half 1"}
            raise ValueError(f"{init} was trained {said[first.get('without')]} and this phase would train {said[without]}: "
                             "a second phase starts from the simulator of its own half")
        base = Config(**first["cfg"])
        moved = sorted(k for k, v in (over or {}).items() if k in PHASE_FIXED and v != getattr(base, k))
        if moved:
            raise ValueError(f"a run that starts from a checkpoint keeps its network and its cut: {init} has "
                             + ", ".join(f"{k} {getattr(base, k)}" for k in moved) + ", the run asks for " + ", ".join(f"{k} {over[k]}" for k in moved))
        cfg = replace(base, **(over or {}))
        if first.get("cut") != cut_of(cfg):
            raise ValueError(f"{init} was trained on structures cut as {first.get('cut')}, this code would cut them as {cut_of(cfg)}")
    else:
        cfg = replace(cfg or Config(), **(over or {}))
    phase = None
    if init:
        phase = {"init": str(init), "init_step": first.get("step"), "init_copy": first.get("copy"), "contrast": float(contrast), "c_neg": int(c_neg),
                 "kinds": list(c_kinds), "tau": float(c_tau), "drop": float(c_drop), "only_inst": only_inst, "lr": cfg.lr,
                 **({"same": True} if c_same else {}), **({"reg": float(c_reg)} if c_reg != 1.0 else {}),
                 **({"before": first["phase"]} if first.get("phase") else {})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if copy == "all" and not steps and not keep_every and (out / "sim_fold.json").exists():   # as many steps as the fold copy chose
        steps = int(json.loads((out / "sim_fold.json").read_text())["best"]["step"])
        log(f"copy all: {steps:,} steps, the fold copy's choice")
        if init and steps == 0:                                      # the phase's fold copy kept its start: so does this copy
            import shutil

            tmp = out / "sim_all.pt.tmp"
            shutil.copyfile(init, tmp)
            tmp.replace(out / "sim_all.pt")
            print(f"ZSIM copy all: the fold copy kept the start of the phase, so sim_all.pt is the checkpoint it would have started from ({init})", flush=True)
            return {"copy": copy, "steps": 0, "minutes": 0.0, "cfg": asdict(cfg), "seed": seed, "phase": {**phase, "kept": 0}, "skipped": 0}
    data = Data(cache)
    structs = Path(structs) if structs else out / "structs"
    structures(folds, structs, max(1, workers), limit, cfg)
    st = Structs(structs, data, cfg)
    if cut_text(cfg):
        log(f"this simulator: {cut_text(cfg)}; the ions of a piece: {N_TYPE * variants_of(cfg)}")
    negs = Negs(neg, data, c_kinds, copy, c_same) if contrast else None
    c_batch = int(c_batch) or max(1, cfg.batch // (1 + c_neg))       # as many structures in a step as the regression had
    stream = make_stream(st, data, cfg, copy, seed, inst, negs, c_neg, c_batch, without)
    if without is not None:
        log(f"this copy trains without half {without} of the molecules: {len(usable(st, data, copy)) - len(usable(st, data, copy, without)):,} are left "
            "out, and what it predicts for them is what it would for a molecule of the test")
    if not len(stream.pool):
        raise RuntimeError(f"no molecule of {cache} to train the {copy} copy on"
                           + (f" with {only_inst} spectra" if only_inst else "") + (" and hard negatives" if contrast else ""))
    if negs is not None:
        log(f"contrastive phase: {int(negs.count.sum()):,} hard negatives ({' and '.join(c_kinds)}{', isomers alone' if c_same else ''}) of {int((negs.count > 0).sum()):,} molecules"
            + (", none of them blocked for a fold copy" if copy == "fold" else "") + f"; {c_batch} molecules in a step, each with up to {c_neg} of "
            f"its negatives; weight {contrast:g}, temperature {c_tau:g}")
    if only_inst:
        log(f"the phase reads the {only_inst} spectra alone: {len(stream.pool):,} molecules have one")
    role = data.mol_role
    if copy == "fold" and not set(role[stream.pool]) <= {"train"}:
        raise RuntimeError(f"the fold copy would see molecules with roles {sorted(set(role[stream.pool]))}")
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero((role == "margin") & st.has() & (np.diff(data.mol_off) > 0))
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False)) if copy == "fold" and len(margin) else np.zeros(0, np.int64)
    checks = margin_batches(st, data, sel, cfg) if len(sel) else []
    sets = []
    if copy == "fold" and neg and (Path(neg) / "neg.parquet").exists() and len(sel):
        sets = rank_sets(data, folds, neg, np.sort(rng.choice(sel, min(rank_select, len(sel)), replace=False)), max(1, workers), cfg, c_same)
        log(f"as a judge: {len(sets):,} margin molecules with their hard negatives{' with their formula (isomers alone)' if c_same else ''} "
            f"({sum(len(s['structs']) for s in sets):,} structures)")
    elif copy == "fold":
        log("no hard negatives given (--neg): the checks say the cosine only")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))   # after every fork of this process's own pools
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log(f"copy {copy} on {dev}: {len(stream.pool):,} molecules to train on of {int(st.has().sum()):,} cut; selection {len(sel):,} margin molecules")
    model = build_model(cfg)
    if first is not None:
        model.load_state_dict(first["model"])
        log(f"the phase starts from {init}: the {first.get('copy')} copy at its step {first.get('step')}")
    model = model.to(dev)
    ema = copylib.deepcopy(model).requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.wd}, {"params": plain, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.98),
                            fused=amp)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                                         multiprocessing_context="fork" if workers else None, pin_memory=amp)
    params = sum(p.numel() for p in model.parameters())
    log(f"{params / 1e6:.2f}M parameters, {cfg.batch} molecules and up to {cfg.k_spec} spectra each in a step, {minutes:g} minutes"
        + (f" or {steps:,} steps" if steps else ""))
    meta = {k: data.meta[k] for k in ("libs", "adducts", "instruments", "clean") if k in data.meta}
    t0 = time.time()
    step, last_log, last_eval, last_keep, curve, best = 0, t0, t0, t0, [], {"score": -1.0, "step": 0}
    bad, skipped = 0, 0
    agg: dict = {}
    model.train()
    if copy == "all" and keep_every:
        for old in out.glob("sim_all_step*.pt"):                     # an earlier run's: `pick` must choose among this run's
            old.unlink()

    by_judge = bool(contrast) and bool(sets)                         # a contrastive phase is kept where the model judges best
    before: dict = {}                                                # where the margin stood when a phase began

    def state() -> dict:
        return {"schema": SCHEMA, "model": ema.state_dict(), "cfg": asdict(cfg), "step": step, "copy": copy, "seed": seed,
                "minutes": (time.time() - t0) / 60, "meta": meta, "cut": cut_of(cfg), **({"phase": phase} if phase else {}),
                **({"without": int(without)} if without is not None else {})}

    def save(path: Path) -> None:                                    # whole or not at all, also when the job is cut
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state(), tmp)
        tmp.replace(path)

    def check(tag: str) -> None:
        nonlocal best
        if copy == "all":
            return
        r = evaluate(ema, checks, dev, amp) if checks else {"pairs": 0}
        rank = evaluate_rank(ema, sets, dev, amp) if sets else None
        point = {"step": step, "minutes": round((time.time() - t0) / 60, 2), "score": r.get("cos", float(step)), "reach": r.get("reach"),
                 **({k: rank[k] for k in ("first", "mrr", "first_hand", "mrr_hand")} if rank else {})}
        curve.append(point)
        value = rank["mrr"] if by_judge else point["score"]
        fell = by_judge and bool(before) and r.get("cos", 0.0) < before["eval"].get("cos", 0.0) - c_drop
        if fell:
            point["fell"] = True
        elif value > best["score"]:
            best = {"score": value, "step": step, "eval": r, "rank": rank}
            save(out / "sim_fold.pt")
        if tag == "start":
            before.update(eval=r, rank=rank)
        if r["pairs"]:
            log(f"{tag}, step {step:,}: {eval_text(r, rank)} | best {'MRR as a judge' if by_judge else sim_name(cfg)} {best['score']:.4f} at step "
                f"{best['step']:,}" + (f" | the cosine is more than {c_drop:g} under the start's: this step cannot be kept" if fell else ""))

    if first is not None:
        check("start")                                               # the phase is measured against where it begins, and may keep that

    for batch in loader:
        elapsed = time.time() - t0
        if (steps and step >= steps) or (not steps and elapsed >= minutes * 60.0):
            break
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        lr = cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        cos = run_model(model, b, amp)
        if "pos" in b:                                               # a contrastive step: the regression on the answers, and the answer against its negatives
            own = cos[b["pos"]]
            con, ahead = contrast_loss(cos, b["grp"], b["pos"], c_tau)
            loss = c_reg * (1.0 - own.mean()) + contrast * con
        else:
            own, con = cos, None
            loss = 1.0 - cos.mean()
        opt.zero_grad(set_to_none=True)
        fine = bool(torch.isfinite(loss))
        if fine:
            loss.backward()
            fine = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
        if not fine:                                                 # a batch that gives no number teaches nothing: left out, the weights untouched
            opt.zero_grad(set_to_none=True)
            bad, skipped = bad + 1, skipped + 1
            if bad > 20:
                raise RuntimeError(f"the loss or its gradient is not a number for {bad} batches in a row, at step {step}")
            continue
        bad = 0
        opt.step()
        step += 1
        with torch.no_grad():
            w = cfg.ema if first is not None else min(cfg.ema, (1 + step) / (10 + step))   # a phase starts from weights worth keeping
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - w)
        agg[sim_name(cfg)] = agg.get(sim_name(cfg), 0.0) + float(own.detach().mean())
        agg["reach"] = agg.get("reach", 0.0) + float((b["reach"][b["pos"]] if con is not None else b["reach"]).mean())
        if con is not None:
            agg["contrast"] = agg.get("contrast", 0.0) + float(con.detach())
            agg["answer ahead"] = agg.get("answer ahead", 0.0) + ahead
        agg["pairs"] = agg.get("pairs", 0.0) + len(cos)
        agg["n"] = agg.get("n", 0) + 1
        now = time.time()
        if step % log_every == 0 or now - last_log > 120:
            n = max(1, agg.pop("n"))
            log(f"step {step:,} | {elapsed / 60:.1f} min | {step / max(elapsed, 1e-9):.1f} steps/s | " + ", ".join(f"{k} {v / n:.4f}" for k, v in agg.items()))
            agg, last_log = {}, now
        if now - last_eval > eval_minutes * 60.0:
            check("check")
            last_eval = time.time()
        if copy == "all" and keep_every and now - last_keep > keep_every * 60.0:
            save(out / f"sim_all_step{step}.pt")
            last_keep = now
    check("end")
    res = {"copy": copy, "steps": step, "minutes": round((time.time() - t0) / 60, 2), "params": params, "cfg": asdict(cfg),
           "trained_on": int(len(stream.pool)), "seed": seed, "structs": st.info, "skipped": skipped, **({"phase": phase} if phase else {}),
           **({"without": int(without)} if without is not None else {})}
    if skipped:
        print(f"ZSIM warning: {skipped:,} batches of the {copy} copy gave a loss or a gradient that is not a number and were left out", flush=True)
    if copy == "all":
        save(out / "sim_all.pt")
        if keep_every:
            save(out / f"sim_all_step{step}.pt")
        print(f"ZSIM copy all: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes: sim_all.pt (the model for Kaggle, "
              f"no offline number of its own)" + (f"; {len(list(out.glob('sim_all_step*.pt')))} checkpoints kept for the choice" if keep_every else ""),
              flush=True)
    else:
        res.update(best=best, curve=curve, **({"before": before} if phase else {}))
        (out / "sim_fold.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"ZSIM copy fold: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes; kept step {best['step']:,}", flush=True)
        if phase:
            print(f"ZSIM phase {phase_text(phase)[6:]}: learning rate {cfg.lr:g}; kept step {best['step']:,} of {step:,}"
                  + (": NO step did better than the start, the simulator it started from stays as it was" if best["step"] == 0 else ""), flush=True)
            if before.get("eval", {}).get("pairs"):
                print("ZSIM the margin, before the phase: " + eval_text(before["eval"], before.get("rank")), flush=True)
        if curve and checks and by_judge:
            print(f"ZSIM margin {sim_name(cfg)} over time, and in brackets the MRR as a judge the checkpoint is chosen on (a step whose {sim_name(cfg)} is more than "
                  f"{c_drop:g} under the start's cannot be kept, and is marked): "
                  + ", ".join(f"{p['minutes']:.0f}' {p['score']:.3f} [{p.get('mrr', 0.0):.3f}]" + ("!" if p.get("fell") else "") for p in curve), flush=True)
        elif curve and checks:
            print(f"ZSIM margin {sim_name(cfg)} over time (the checkpoint is chosen on it): "
                  + ", ".join(f"{p['minutes']:.0f}' {p['score']:.3f}" + (f" [first {p['first']:.0%}]" if "first" in p else "") for p in curve), flush=True)
        if best.get("eval", {}).get("pairs"):
            print("ZSIM the margin, the step kept: " + eval_text(best["eval"], best.get("rank")), flush=True)
    if gpu_memory(dev):
        log(gpu_memory(dev))
    return res


# ---- a checkpoint at work -----------------------------------------------------------------------------------
def pick(fold_json, source, out) -> dict:
    """Of the checkpoints an `all` copy kept while it trained next to the fold copy (SOURCE/sim_all_step*.pt), the one
    nearest to the step the fold copy chose, copied to OUT: the two copies then stand at the same point of training."""
    import shutil

    want = int(json.loads(Path(fold_json).read_text())["best"]["step"])
    have = sorted((int(p.stem.rsplit("step", 1)[1]), p) for p in Path(source).glob("sim_all_step*.pt"))
    if not have:
        raise FileNotFoundError(f"no sim_all_step*.pt in {source}")
    step, path = min(have, key=lambda sp: (abs(sp[0] - want), sp[0]))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.copyfile(path, tmp)
    tmp.replace(out)
    res = {"fold_step": want, "step": step, "kept": [s for s, _ in have]}
    print(f"ZSIM copy all: the checkpoint at step {step:,} is the model for Kaggle (the fold copy chose step {want:,}; kept: "
          + ", ".join(f"{s:,}" for s, _ in have) + ")", flush=True)
    if abs(step - want) > 0.15 * max(want, 1):
        print(f"ZSIM warning: the all copy's checkpoint is {abs(step - want):,} steps from the fold copy's choice: train it again with "
              f"--steps {want}", flush=True)
    return res


class Scorer:
    """The column s from a checkpoint: for the candidates of one query, the cosine between the spectrum each would
    give and the ones measured."""

    def __init__(self, ckpt, device: str | None = None):
        import torch

        self.dev = torch.device(device or "cpu")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("schema") != SCHEMA:
            raise ValueError(f"{ckpt} was written as {state.get('schema')}, this code reads {SCHEMA}")
        self.cfg = Config(**state["cfg"])
        if state.get("cut") != cut_of(self.cfg):
            raise ValueError(f"{ckpt} was trained on structures cut as {state.get('cut')}, this code would cut them as {cut_of(self.cfg)}")
        self.model = build_model(self.cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.dev).eval()
        self.cut = json.dumps(cut_of(self.cfg), sort_keys=True)          # scorers with the same cut share their structures
        self.without = state.get("without")                              # the half of the molecules it never saw (half_of), or None
        options = "; ".join(x for x in (cut_text(self.cfg), phase_text(state.get("phase"), state.get("step")),   # what sets it apart from the simulator of before
                                        "" if self.without is None else f"trained without half {self.without} of the molecules") if x)
        self.note = {"copy": state.get("copy"), "step": state.get("step"), **({"options": options} if options else {})}

    def structs(self, frs: list, smiles=None) -> list:
        """What the model reads of every candidate, from its pieces (casmi26.zero.frag.pieces(smiles, atoms=True)). A
        checkpoint trained with a third cleavage needs the structures as well, to cut them as it was trained."""
        if self.cfg.depth3 and smiles is None:
            raise ValueError("this simulator cuts small structures a third time: it needs the candidates' structures (smiles=)")
        if smiles is None:
            return [struct(f, self.cfg) for f in frs]
        return [struct(pieces_for(s, self.cfg, f), self.cfg) for s, f in zip(smiles, frs)]

    def score(self, frs: list, spectra: list[tuple], energy, inst, batch: int = 64, smiles=None) -> np.ndarray:
        """[candidates] float32. frs: the candidates' pieces with their atoms (casmi26.zero.frag.pieces(smiles,
        atoms=True)); spectra as casmi26.zero.frag.spectra_of gives them, with each one's collision energy (-1: not
        known) and instrument code; smiles: the candidates' structures (needed by a checkpoint trained with a third
        cleavage). NaN for a structure that cannot be read and for a query with no peak to explain."""
        return score_structs(self.model, self.structs(frs, smiles), spectra, energy, inst, self.dev, False, batch)


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("structures", allow_abbrev=False)             # it is given a recipe's options: --d must not be read as --depth3
    s.add_argument("--folds", required=True); s.add_argument("--out", required=True); s.add_argument("--procs", type=int, default=1)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--init", default=None, help="cut as this checkpoint was trained (a second phase reads its structures)")
    t = sub.add_parser("train")
    cut_options = (("f-max", int), ("h-lo", int), ("h-hi", int), ("losses", int), ("depth3", int), ("ppm", float))
    for name, kind in cut_options:                                   # `structures` cuts as a run will: it takes the run's options and reads these
        s.add_argument(f"--{name}", type=kind, default=None)
    t.add_argument("--cache", required=True); t.add_argument("--folds", required=True); t.add_argument("--out", required=True)
    t.add_argument("--copy", choices=("fold", "all"), default="fold"); t.add_argument("--structs", default=None); t.add_argument("--neg", default=None)
    t.add_argument("--minutes", type=float, default=150.0); t.add_argument("--steps", type=int, default=0)
    t.add_argument("--keep-every", type=float, default=0.0, help="copy all next to the fold copy: a checkpoint every so many minutes")
    t.add_argument("--workers", type=int, default=8); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-minutes", type=float, default=10.0); t.add_argument("--select", type=int, default=2000)
    t.add_argument("--rank-select", type=int, default=250); t.add_argument("--limit", type=int, default=0); t.add_argument("--device", default=None)
    for name, kind in (("dg", int), ("gnn-layers", int), ("d", int), ("layers", int), ("heads", int), ("ff", int), ("head", int), ("batch", int),
                       ("k-spec", int), ("lr", float), ("dropout", float), ("late", int), ("entropy", int), ("warmup", int), *cut_options):
        t.add_argument(f"--{name}", type=kind, default=None)
    t.add_argument("--init", default=None, help="a second phase: the checkpoint to start from")
    t.add_argument("--contrast", type=float, default=0.0, help="the weight of the contrastive loss of a second phase")
    t.add_argument("--c-neg", type=int, default=3); t.add_argument("--c-kinds", default="near,iso"); t.add_argument("--c-tau", type=float, default=0.1)
    t.add_argument("--c-batch", type=int, default=0); t.add_argument("--c-drop", type=float, default=0.01)
    t.add_argument("--c-same", type=int, default=0, choices=(0, 1), help="1: the isomers alone, as negatives and as the judge the step is kept on")
    t.add_argument("--c-reg", type=float, default=1.0, help="the weight of the regression in a contrastive phase")
    t.add_argument("--only-inst", default=None, choices=INSTRUMENTS, help="a second phase on the spectra of one instrument")
    t.add_argument("--without-half", type=int, default=None, choices=(0, 1),
                   help="the copy never sees the molecules of this half: one of the two simulators of a cross-fit (casmi26.zero.xshare --halves)")
    k = sub.add_parser("pick")
    k.add_argument("--fold", required=True); k.add_argument("--from", dest="source", required=True); k.add_argument("--out", required=True)
    a, rest = ap.parse_known_args(argv)
    if rest and a.cmd != "structures":                               # `structures` is given a whole recipe and reads how it cuts
        ap.error("unrecognized arguments: " + " ".join(rest))
    cut_names = tuple(n.replace("-", "_") for n, _ in cut_options)
    if a.cmd == "structures":
        if a.init:
            import torch

            cut = Config(**torch.load(a.init, map_location="cpu", weights_only=False)["cfg"])
        else:
            cut = Config(**{k: getattr(a, k) for k in cut_names if getattr(a, k) is not None})
        structures(a.folds, a.out, a.procs, a.limit, cut)
    elif a.cmd == "pick":
        pick(a.fold, a.source, a.out)
    else:
        names = ("dg", "gnn_layers", "d", "layers", "heads", "ff", "head", "batch", "k_spec", "lr", "dropout", "late", "entropy", "warmup",
                 *cut_names)
        over = {k: getattr(a, k) for k in names if getattr(a, k) is not None}
        train(a.cache, a.folds, a.out, a.copy, a.structs, a.neg, a.minutes, a.steps, a.workers, a.seed, None if a.init else Config(**over), a.device,
              a.eval_minutes, a.select, a.rank_select, a.limit, keep_every=a.keep_every, init=a.init, over=over if a.init else None,
              contrast=a.contrast, c_neg=a.c_neg, c_kinds=tuple(k for k in a.c_kinds.split(",") if k), c_tau=a.c_tau, c_batch=a.c_batch,
              c_drop=a.c_drop, only_inst=a.only_inst, without=a.without_half, c_same=bool(a.c_same), c_reg=a.c_reg)


if __name__ == "__main__":
    cli()
