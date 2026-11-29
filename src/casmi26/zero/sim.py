"""The simulator S: the spectrum a structure would give, piece by piece, and how well it fits the one measured.

casmi26.fragtree cuts a structure into the pieces that one or two cleavages release. The simulator reads the structure
as a graph (atoms and bonds), describes every piece by the atoms it holds, the atoms it leaves behind and the bonds cut
to release it, and predicts how the intensity of a spectrum is shared among the ions the pieces can form: each piece
protonated or deprotonated (sodium or potassium kept when the adduct holds one) with -2 to +3 hydrogens moved. The
adduct, the collision energy and the instrument change the shares, never the pieces.

It learns by regression from the training file alone: the spectrum predicted for a molecule's own structure against
each of its measured ones (the cosine on square-root intensities, a predicted ion and a peak matched within 0.005 Da).
It never meets a wrong structure while it trains, so it cannot learn how an answer is written or where it comes from.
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
    python -m casmi26.zero.sim pick --fold OUT/sim_fold.json --from DIR --out OUT/sim_all.pt
CACHE is the encoder's data (casmi26.zero.encdata). Writes OUT/sim_fold.pt and sim_fold.json, or sim_all.pt. Lines to
read: ZSIM.
"""

from __future__ import annotations

import argparse
import copy as copylib
import hashlib
import json
import time
from dataclasses import asdict, dataclass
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


def struct(fr) -> Struct | None:
    """What the model reads of a structure, from its pieces (casmi26.zero.frag.pieces(smiles, atoms=True)); None for a
    structure that cannot be read or cut."""
    if fr is None or not len(fr) or fr.atoms is None:
        return None
    order = np.lexsort((fr.cost, fr.depth))[:F_MAX]
    g = fr.graph
    return Struct(g["atom"], g["hydrogens"].astype(np.int8), g["bond"].astype(np.int16), g["bond_feat"], fr.atoms[order])


def struct_of(smiles) -> Struct | None:
    return struct(frag.pieces(smiles, atoms=True))


def expand(st: Struct) -> dict:
    """Everything a batch needs of one structure. The ions: a piece with s hydrogens moved is a species (its heavy
    atoms and its hydrogens); pieces that give the same species share one predicted peak."""
    n, f = len(st.atom), len(st.mask)
    acomp = np.zeros((n, NE))
    acomp[np.arange(n), st.atom[:, 0]] = 1.0
    acomp[:, H_COL] += st.hyd
    mask = st.mask
    comp = mask.astype(np.float64) @ acomp
    mass = comp @ fragtree.EL_MASS
    hyd = np.rint(comp[:, H_COL]).astype(np.int64)
    _, hid = np.unique(np.rint(np.delete(comp, H_COL, 1)).astype(np.int64), axis=0, return_inverse=True)
    h = hyd[:, None] + SHIFTS[None, :]
    valid = h >= 0
    uniq, inv = np.unique((hid.reshape(-1, 1) * 4096 + np.clip(h, 0, 4095))[valid], return_inverse=True)
    entry = np.full((f, N_SHIFT), -1, np.int64)
    entry[valid] = inv
    sp_mass = np.zeros(len(uniq))
    sp_mass[inv] = (mass[:, None] + SHIFTS[None, :] * fragtree.H)[valid]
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


def match(ions: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """For every predicted ion, the nearest peak within frag.TOL_DA (peaks by m/z), or UNMATCHED."""
    if not len(peaks):
        return np.full(len(ions), UNMATCHED, np.int64)
    j = np.searchsorted(peaks, ions)
    lo, hi = np.clip(j - 1, 0, len(peaks) - 1), np.clip(j, 0, len(peaks) - 1)
    pick = np.where(np.abs(peaks[hi] - ions) < np.abs(ions - peaks[lo]), hi, lo)
    return np.where(np.abs(peaks[pick] - ions) <= frag.TOL_DA, pick, UNMATCHED)


def slots(ex: dict, peaks: np.ndarray, adduct: int, prec: float) -> np.ndarray:
    """[N_TYPE x species]: where each ion of a structure falls in one spectrum: the place of a peak, UNMATCHED, or
    IGNORED (an ion type the adduct does not give; an ion in the precursor's region, which the spectrum does not show)."""
    u = len(ex["sp_mass"])
    out = np.full(N_TYPE * u, IGNORED, np.int64)
    for t, off in enumerate(fragtree.ion_offsets(frag.polarity_of(adduct), ADDUCTS[int(adduct)])[:N_TYPE]):
        ions = ex["sp_mass"] + off
        s = match(ions, peaks)
        if np.isfinite(prec):
            s[ions >= prec - frag.BELOW] = IGNORED
        out[t * u : (t + 1) * u] = s
    return out


# ---- batches ------------------------------------------------------------------------------------------------
def collate_structs(exs: list[dict]) -> tuple[dict, int]:
    """The structures of a batch: atoms and bonds end to end, pieces padded to the largest structure. With it, the
    number of species the batch is padded to (an entry with no ion points at N_TYPE times it)."""
    b = len(exs)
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
           "ent": np.full((b, fm, N_TYPE, N_SHIFT), N_TYPE * um, np.int64)}
    for i, e in enumerate(exs):
        f = len(e["depth"])
        out["f_valid"][i, :f] = True
        out["f_depth"][i, :f] = e["depth"]
        out["f_num"][i, :f] = e["num"]
        for t in range(N_TYPE):
            out["ent"][i, :f, t] = np.where(e["entry"] >= 0, t * um + e["entry"], N_TYPE * um)
    out["ent"] = out["ent"].reshape(b, fm * N_TYPE * N_SHIFT)
    return out, um


def collate_pairs(exs: list[dict], pairs: list[tuple], um: int) -> dict:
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
        s = slots(e, mz, adduct, prec)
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
def similarity(ps, sp_slot, pk):
    """[pairs]: the cosine between predicted and measured spectra. ps [pairs, ions + 1] the predicted shares, sp_slot
    where each ion falls (a peak's place; pk.shape[1]: no peak there; pk.shape[1] + 1: not shown), pk [pairs, peaks]."""
    import torch

    pm = pk.shape[1]
    q = torch.zeros(len(ps), pm + 2, dtype=ps.dtype, device=ps.device).scatter_add_(1, sp_slot, ps)
    norm2 = (q[:, :pm] ** 2).sum(1) + (ps**2 * (sp_slot == pm)).sum(1)       # ions with no peak: each its own
    return (q[:, :pm] * pk).sum(1) / (norm2.sqrt() * pk.norm(dim=1)).clamp(min=1e-12)


def build_model(cfg: Config):
    import torch
    from torch import nn

    class Sim(nn.Module):
        def __init__(self):
            super().__init__()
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
            self.head = nn.Sequential(nn.Linear(d, cfg.head), nn.GELU(), nn.Linear(cfg.head, N_TYPE * N_SHIFT))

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
            logit = self.head(z).float().flatten(1)                           # [pairs, pieces x types x shifts]
            ent = b["ent"][b["p_mol"]]                                        # the ion of every entry
            ok = b["sp_slot"].gather(1, ent) != b["pk"].shape[1] + 1         # an ion the spectrum can show
            p = torch.softmax(logit.masked_fill(~ok, -1e4), 1) * ok
            return torch.zeros(len(p), b["sp_slot"].shape[1], dtype=p.dtype, device=p.device).scatter_add_(1, ent, p)

        def forward(self, b: dict):
            """[pairs]: the cosine between the spectrum predicted for the structure and the one measured."""
            return similarity(self.shares(self.pieces(b), b), b["sp_slot"], b["pk"])

    return Sim()


def run_model(model, b: dict, amp: bool = False):
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = model.pieces(b)
    return similarity(model.shares(h.float(), b), b["sp_slot"], b["pk"])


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
    with torch.no_grad():
        for a in range(0, len(order), batch):
            part = order[a : a + batch]
            exs = [expand(structs[i]) for i in part]
            sb, um = collate_structs(exs)
            pb = collate_pairs(exs, [(j, *s) for j in range(len(part)) for s in specs], um)
            cos = run_model(model, to_torch({**sb, **pb}, dev), amp)
            out[part] = cos.float().view(len(part), len(specs)).mean(1).cpu().numpy()
    return out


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
        st = struct_of(_S["smiles"][i])
    except Exception as err:  # noqa: BLE001  (one structure that breaks must not cost the others)
        return i, f"{type(err).__name__}: {err}"
    if st is None:
        return i, None
    return i, (st.atom, st.hyd, st.bond, st.bond_feat, np.packbits(st.mask, axis=1), len(st.mask))


def signature(folds) -> dict:
    return {"schema": SCHEMA, "split_md5": hashlib.md5((Path(folds) / "molecules.parquet").read_bytes()).hexdigest(), "cut": CUT}


class Structs:
    """The structures of the training file's molecules, cut (the file `structures` wrote), in the order of a cache's
    molecules: get(i) is the Struct of molecule i of the cache, None when it has none."""

    def __init__(self, path, data: Data):
        z = np.load(Path(path) / "sim_structs.npz", allow_pickle=False)
        self.info = json.loads((Path(path) / "sim_structs.json").read_text())
        if self.info.get("signature", {}).get("schema") != SCHEMA:
            raise ValueError(f"{path} was written as {self.info.get('signature', {}).get('schema')}, this code reads {SCHEMA}")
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


def structures(folds, out, procs: int = 1, limit: int = 0) -> dict:
    """Cut every molecule of the split once and write OUT/sim_structs.npz; a folder written from the same split by the
    same code is kept."""
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sig = {**signature(folds), "limit": limit}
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
    _S.update(smiles=smiles)
    log(f"cutting the structures of {len(names):,} molecules on {procs} cores")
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
    tmp = out / "sim_structs.tmp.npz"
    np.savez(tmp, mol=np.array(mols, dtype=str), atom=cat(keep["atom"]), hyd=cat(keep["hyd"]), bond=cat(keep["bond"]),
             bond_feat=cat(keep["bond_feat"]), bits=cat([b.ravel() for b in keep["bits"]]),
             a_off=_offsets([len(a) for a in keep["atom"]]), b_off=_offsets([len(b) for b in keep["bond"]]),
             m_off=_offsets([b.size for b in keep["bits"]]), pieces=np.array(n_pieces, np.int32))
    tmp.replace(out / "sim_structs.npz")
    info = {"signature": sig, "molecules": len(mols), "uncut": uncut, "broken": len(broken), "broken_first": broken[:3],
            "pieces": round(float(np.mean(n_pieces)), 1), "full": int((np.array(n_pieces) >= F_MAX).sum()),
            "atoms": round(float(np.mean([len(a) for a in keep["atom"]])), 1),
            "bytes": int((out / "sim_structs.npz").stat().st_size), "seconds": round(time.time() - start, 1)}
    note.write_text(json.dumps(info, indent=1) + "\n")                # written last: a folder with it is whole
    print(f"ZSIM structures: {info['molecules']:,} molecules cut ({uncut:,} more cannot be read or cut), {info['atoms']} atoms and "
          f"{info['pieces']} pieces each ({info['full']:,} hold more than {F_MAX} pieces and keep the shallowest); "
          f"{info['bytes'] / 1e6:.0f} MB; {info['seconds']:.0f} s", flush=True)
    if broken:
        print(f"ZSIM structures warning: {len(broken):,} molecules broke and are left out; the first: " + " | ".join(broken[:3]), flush=True)
    return info


# ---- training batches ---------------------------------------------------------------------------------------
def rows_for(data: Data, mol: int) -> np.ndarray:
    """The molecule's spectra the simulator learns from: those with an adduct we can read, when it has any."""
    rows = data.rows_of(mol)
    known = data.row_known[rows]
    return rows[known] if known.any() and not known.all() else rows


def pair_of(data, j: int, r: int) -> tuple | None:
    """One spectrum of the cache as collate_pairs takes it (None when no peak is left below its precursor)."""
    a, b = int(data.off[r]), int(data.off[r + 1])
    prec = float(data.row_prec[r])
    mz, sq = peaks_of(data.mz[a:b], data.it[a:b], prec)
    return (j, mz, sq, int(data.row_adduct[r]), prec, float(data.row_energy[r]), int(data.row_inst[r])) if len(mz) else None


def make_batch(structs: list, rows: list, data) -> dict | None:
    """A batch from structures and, for each, the rows of its spectra in the cache."""
    exs = [expand(s) for s in structs]
    pairs = [p for j, rr in enumerate(rows) for p in (pair_of(data, j, int(r)) for r in rr) if p is not None]
    if not pairs:
        return None
    sb, um = collate_structs(exs)
    return {**sb, **collate_pairs(exs, pairs, um)}


def usable(st: Structs, data: Data, copy: str) -> np.ndarray:
    """The molecules a copy trains on: with a structure cut and spectra; for `fold`, trainable ones only."""
    ok = st.has() & (np.diff(data.mol_off) > 0)
    return np.flatnonzero(ok & data.mol_trainable) if copy == "fold" else np.flatnonzero(ok)


def make_stream(st: Structs, data: Data, cfg: Config, copy: str, seed: int):
    import torch

    class Stream(torch.utils.data.IterableDataset):
        def __init__(self):
            self.pool = usable(st, data, copy)

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([seed, info.id if info else 0])
            b = cfg.batch
            while True:                                              # 8 batches drawn at once and cut by size: less padding
                mols = rng.choice(self.pool, 8 * b)
                order = np.argsort(st.pieces[st.at[mols]], kind="stable")
                cuts = [mols[order[i : i + b]] for i in range(0, len(order), b)]
                for j in rng.permutation(len(cuts)):
                    rows = []
                    for m in cuts[j]:
                        r = rows_for(data, int(m))
                        rows.append(r if len(r) <= cfg.k_spec else rng.choice(r, cfg.k_spec, replace=False))
                    batch = make_batch([st.get(int(m)) for m in cuts[j]], rows, data)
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
        b = make_batch([st.get(int(m)) for m in part], [data.query_rows(int(m), cfg.k_spec) for m in part], data)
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
    return {"pairs": int(len(cos)), "cos": float(cos.mean()) if len(cos) else 0.0, "reach": float(reach.mean()) if len(reach) else 0.0}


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
    return {"structs": [struct(f) for f in frs], "spectra": spectra, "energy": data.row_energy[rows], "inst": data.row_inst[rows],
            "kind": np.asarray(kind)[keep], "hand": frag.columns(frs, spectra)[:, 0]}


def rank_sets(data: Data, folds, neg, mols: np.ndarray, procs: int = 1) -> list:
    """For molecules of the cache: their own structure and their hard negatives (casmi26.zero.mine; those a fold copy
    may see), cut, with the query the bench would ask: what `evaluate_rank` judges."""
    names = data.mols["mol"].to_numpy(dtype=object)
    truth = truths(folds).reindex(names[mols]).to_numpy(dtype=object)
    ng = pd.read_parquet(Path(neg) / "neg.parquet", columns=["mol", "kind", "smiles", "blocked"])
    ng = ng[~ng["blocked"].to_numpy(bool) & ng["mol"].isin(set(names[mols]))]
    by = {m: g for m, g in ng.groupby("mol", sort=False)}
    jobs = [(int(i), [t, *by[names[i]]["smiles"].tolist()], np.r_[0, by[names[i]]["kind"].to_numpy(np.int64)])
            for i, t in zip(mols, truth) if isinstance(t, str) and names[i] in by]
    _S.update(data=data)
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
    out = f"{r['pairs']:,} spectra | cosine {r['cos']:.4f} (the pieces can reach {r['reach']:.4f})"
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
          rank_select: int = 250, limit: int = 0, log_every: int = 200, keep_every: float = 0.0) -> dict:
    import torch

    if copy not in ("fold", "all"):
        raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
    cfg = cfg or Config()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if copy == "all" and not steps and not keep_every and (out / "sim_fold.json").exists():   # as many steps as the fold copy chose
        steps = int(json.loads((out / "sim_fold.json").read_text())["best"]["step"])
        log(f"copy all: {steps:,} steps, the fold copy's choice")
    data = Data(cache)
    structs = Path(structs) if structs else out / "structs"
    structures(folds, structs, max(1, workers), limit)
    st = Structs(structs, data)
    stream = make_stream(st, data, cfg, copy, seed)
    if not len(stream.pool):
        raise RuntimeError(f"no molecule of {cache} to train the {copy} copy on")
    role = data.mol_role
    if copy == "fold" and not set(role[stream.pool]) <= {"train"}:
        raise RuntimeError(f"the fold copy would see molecules with roles {sorted(set(role[stream.pool]))}")
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero((role == "margin") & st.has() & (np.diff(data.mol_off) > 0))
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False)) if copy == "fold" and len(margin) else np.zeros(0, np.int64)
    checks = margin_batches(st, data, sel, cfg) if len(sel) else []
    sets = []
    if copy == "fold" and neg and (Path(neg) / "neg.parquet").exists() and len(sel):
        sets = rank_sets(data, folds, neg, np.sort(rng.choice(sel, min(rank_select, len(sel)), replace=False)), max(1, workers))
        log(f"as a judge: {len(sets):,} margin molecules with their hard negatives ({sum(len(s['structs']) for s in sets):,} structures)")
    elif copy == "fold":
        log("no hard negatives given (--neg): the checks say the cosine only")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))   # after every fork of this process's own pools
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log(f"copy {copy} on {dev}: {len(stream.pool):,} molecules to train on of {int(st.has().sum()):,} cut; selection {len(sel):,} margin molecules")
    model = build_model(cfg).to(dev)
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

    def state() -> dict:
        return {"schema": SCHEMA, "model": ema.state_dict(), "cfg": asdict(cfg), "step": step, "copy": copy, "seed": seed,
                "minutes": (time.time() - t0) / 60, "meta": meta, "cut": CUT}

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
        if point["score"] > best["score"]:
            best = {"score": point["score"], "step": step, "eval": r, "rank": rank}
            save(out / "sim_fold.pt")
        if r["pairs"]:
            log(f"{tag}, step {step:,}: {eval_text(r, rank)} | best cosine {best['score']:.4f} at step {best['step']:,}")

    for batch in loader:
        elapsed = time.time() - t0
        if (steps and step >= steps) or (not steps and elapsed >= minutes * 60.0):
            break
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        lr = cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        cos = run_model(model, b, amp)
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
            w = min(cfg.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - w)
        agg["cosine"] = agg.get("cosine", 0.0) + float(cos.detach().mean())
        agg["reach"] = agg.get("reach", 0.0) + float(b["reach"].mean())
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
           "trained_on": int(len(stream.pool)), "seed": seed, "structs": st.info, "skipped": skipped}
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
        res.update(best=best, curve=curve)
        (out / "sim_fold.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"ZSIM copy fold: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes; kept step {best['step']:,}", flush=True)
        if curve and checks:
            print("ZSIM margin cosine over time (the checkpoint is chosen on it): "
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
        if state.get("cut") != CUT:
            raise ValueError(f"{ckpt} was trained on structures cut as {state.get('cut')}, this code cuts as {CUT}")
        self.cfg = Config(**state["cfg"])
        self.model = build_model(self.cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.dev).eval()
        self.note = {"copy": state.get("copy"), "step": state.get("step")}

    def score(self, frs: list, spectra: list[tuple], energy, inst, batch: int = 64) -> np.ndarray:
        """[candidates] float32. frs: the candidates' pieces with their atoms (casmi26.zero.frag.pieces(smiles,
        atoms=True)); spectra as casmi26.zero.frag.spectra_of gives them, with each one's collision energy (-1: not
        known) and instrument code. NaN for a structure that cannot be read and for a query with no peak to explain."""
        return score_structs(self.model, [struct(f) for f in frs], spectra, energy, inst, self.dev, False, batch)


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("structures")
    s.add_argument("--folds", required=True); s.add_argument("--out", required=True); s.add_argument("--procs", type=int, default=1)
    s.add_argument("--limit", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True); t.add_argument("--folds", required=True); t.add_argument("--out", required=True)
    t.add_argument("--copy", choices=("fold", "all"), default="fold"); t.add_argument("--structs", default=None); t.add_argument("--neg", default=None)
    t.add_argument("--minutes", type=float, default=150.0); t.add_argument("--steps", type=int, default=0)
    t.add_argument("--keep-every", type=float, default=0.0, help="copy all next to the fold copy: a checkpoint every so many minutes")
    t.add_argument("--workers", type=int, default=8); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-minutes", type=float, default=10.0); t.add_argument("--select", type=int, default=2000)
    t.add_argument("--rank-select", type=int, default=250); t.add_argument("--limit", type=int, default=0); t.add_argument("--device", default=None)
    for name, kind in (("dg", int), ("gnn-layers", int), ("d", int), ("layers", int), ("heads", int), ("ff", int), ("head", int), ("batch", int),
                       ("k-spec", int), ("lr", float), ("dropout", float)):
        t.add_argument(f"--{name}", type=kind, default=None)
    k = sub.add_parser("pick")
    k.add_argument("--fold", required=True); k.add_argument("--from", dest="source", required=True); k.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "structures":
        structures(a.folds, a.out, a.procs, a.limit)
    elif a.cmd == "pick":
        pick(a.fold, a.source, a.out)
    else:
        names = ("dg", "gnn_layers", "d", "layers", "heads", "ff", "head", "batch", "k_spec", "lr", "dropout")
        over = {k: getattr(a, k) for k in names if getattr(a, k) is not None}
        train(a.cache, a.folds, a.out, a.copy, a.structs, a.neg, a.minutes, a.steps, a.workers, a.seed, Config(**over), a.device, a.eval_minutes,
              a.select, a.rank_select, a.limit, keep_every=a.keep_every)


if __name__ == "__main__":
    cli()
