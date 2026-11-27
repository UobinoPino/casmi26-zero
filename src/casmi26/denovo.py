"""Class 3: candidates that no database lists, made by editing known relatives ("analog editing").

A class-3 answer is in no database, so it can only be generated. Published de novo models recover
the exact structure for a few percent of unfamiliar molecules at best; what they all rely on is a
fixed molecular formula and, when it is available, the right scaffold (MADGEN: 12% top-10 with the
true scaffold, 1.5% with a predicted one). Natural products mostly differ from a known relative
by one small biosynthetic step (a methyl, a hydroxyl, a sugar, a moved substituent). So:

  1. parents: the training structures whose spectra are most similar to the query (the analogs),
     the database and training structures exactly one edit's mass away from the query (the edit
     that would bring them to the query mass is known from the mass difference), and the top of
     our own list (for mass-neutral edits: moved substituents, regioisomers);
  2. edits: RDKit reactions for common natural-product modifications (EDITS), single and in
     pairs, plus engine B's regioisomer generator for mass-neutral rearrangements; only the
     products whose exact mass matches the query's neutral mass (within the search ppm) are kept,
     so the formula is fixed the way the published methods fix it;
  3. scoring: the same evidence as every other candidate (fingerprint model f.z, analog Tanimoto,
     fragmentation), through HybridSearch.extra_pass; the best few take fixed tail positions of
     the list when the gate conditions hold (like the PubChem gate; settings replayed locally by
     `casmi26-denovo` on `casmi26-validate --denovo` runs, whose class C3 hides the answer from
     train and COCONUT).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

MONO = {"C": 12.0, "H": 1.00782503207, "O": 15.99491461956, "N": 14.0030740048,
        "S": 31.97207100}  # fmt: skip
HEXOSE = "C1OC(CO)C(O)C(O)C1O"


@dataclass(frozen=True)
class Edit:
    name: str
    smarts: str  # one-reactant RDKit reaction
    delta: tuple[tuple[str, int], ...]  # composition change, e.g. (("C", 1), ("H", 2))

    @property
    def mass(self) -> float:
        return float(sum(MONO[el] * n for el, n in self.delta))


def _d(**counts) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(counts.items()))


OH = "[OX2H1;!$(OC=O)"  # hydroxyl, not a carboxylic acid
EDITS: tuple[Edit, ...] = (
    Edit("O-methylation", f"{OH}:1]>>[O:1]C", _d(C=1, H=2)),
    Edit("N-methylation", "[NX3;H1,H2;!$(NC=O);!$(N-a):1]>>[N:1]C", _d(C=1, H=2)),
    Edit("C-methylation", "[cH:1]>>[c:1]C", _d(C=1, H=2)),
    Edit("O-demethylation", "[OX2;!R:1][CH3]>>[O:1]", _d(C=-1, H=-2)),
    Edit("N-demethylation", "[NX3;!$(NC=O):1][CH3]>>[N:1]", _d(C=-1, H=-2)),
    Edit("C-demethylation", "[c:1][CH3]>>[c:1]", _d(C=-1, H=-2)),
    Edit("aromatic hydroxylation", "[cH:1]>>[c:1]O", _d(O=1)),
    Edit("aliphatic hydroxylation", "[CX4;H1,H2;!$(C[O,N]):1]>>[C:1]O", _d(O=1)),
    Edit("dehydroxylation", "[#6:1][OX2H1;!$(OC=O)]>>[#6:1]", _d(O=-1)),
    Edit("methoxylation", "[cH:1]>>[c:1]OC", _d(C=1, H=2, O=1)),
    Edit("demethoxylation", "[c:1][OX2][CH3]>>[c:1]", _d(C=-1, H=-2, O=-1)),
    Edit("reduction", "[C;!$(C=O);!$(C=N):1]=[C;!$(C=O);!$(C=N):2]>>[C:1][C:2]", _d(H=2)),
    Edit("desaturation", "[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]", _d(H=-2)),
    Edit("hexose", f"{OH}:1]>>[O:1]{HEXOSE}", _d(C=6, H=10, O=5)),
    Edit("deoxyhexose", f"{OH}:1]>>[O:1]C1OC(C)C(O)C(O)C1O", _d(C=6, H=10, O=4)),
    Edit("pentose", f"{OH}:1]>>[O:1]C1OCC(O)C(O)C1O", _d(C=5, H=8, O=4)),
    Edit("glucuronide", f"{OH}:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O", _d(C=6, H=8, O=6)),
    Edit("deglycosylation", f"[O:1]{HEXOSE}>>[O:1]", _d(C=-6, H=-10, O=-5)),
    Edit("acetylation", f"{OH}:1]>>[O:1]C(C)=O", _d(C=2, H=2, O=1)),
    Edit("deacetylation", "[O:1]C(=O)[CH3]>>[O:1]", _d(C=-2, H=-2, O=-1)),
    Edit("malonylation", f"{OH}:1]>>[O:1]C(=O)CC(=O)O", _d(C=3, H=2, O=3)),
    Edit("galloylation", f"{OH}:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1", _d(C=7, H=4, O=4)),
    Edit("coumaroylation", f"{OH}:1]>>[O:1]C(=O)C=Cc1ccc(O)cc1", _d(C=9, H=6, O=2)),
    Edit("caffeoylation", f"{OH}:1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1", _d(C=9, H=6, O=3)),
    Edit("prenylation", "[cH:1]>>[c:1]CC=C(C)C", _d(C=5, H=8)),
    Edit("sulfation", f"{OH}:1]>>[O:1]S(=O)(=O)O", _d(S=1, O=3)),
)
MAX_PER_REACTION = 24  # products of one edit on one parent (sites)


@cache
def _reaction(smarts: str):
    from rdkit.Chem import AllChem

    return AllChem.ReactionFromSmarts(smarts)


def apply_edit(smiles: str, edit: Edit, limit: int = MAX_PER_REACTION) -> list[str]:
    """Canonical SMILES of the products of one edit at every matching site."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return []
    out: dict[str, None] = {}
    for products in _reaction(edit.smarts).RunReactants((mol,), maxProducts=4 * limit):
        p = products[0]
        try:
            Chem.SanitizeMol(p)
            smi = Chem.MolToSmiles(p)
        except Exception:  # noqa: BLE001, S112 - RDKit raises several types for impossible products
            continue
        if smi and "." not in smi:
            out.setdefault(smi, None)
        if len(out) >= limit:
            break
    return list(out)


def regioisomers(smiles: str, limit: int = 30) -> list[str]:
    """Mass-neutral rearrangements (engine B's generator: ring-position moves, OMe/OH-Me swaps,
    N-alkyl shifts, ...)."""
    from rdkit import RDLogger

    from casmi26.engine_b.regio_generator import generate_constitutional_isomers

    RDLogger.DisableLog("rdApp.*")
    try:
        return list(generate_constitutional_isomers(smiles, max_variants=limit))
    except Exception:  # noqa: BLE001
        return []


def _pairs() -> list[tuple[Edit, Edit, float]]:
    return [(a, b, a.mass + b.mass) for a in EDITS for b in EDITS]


PAIRS = _pairs()


def plans_for(delta: float, tol: float, pairs: bool = True) -> list[tuple[Edit, ...]]:
    """Edit sequences whose mass change is `delta` (Da) within `tol`."""
    out = [(e,) for e in EDITS if abs(e.mass - delta) <= tol]
    if pairs:
        out += [(a, b) for a, b, m in PAIRS if abs(m - delta) <= tol]
    return out


def run_plan(smiles: str, plan: tuple[Edit, ...], cap: int = 60) -> list[str]:
    current = [smiles]
    for k, edit in enumerate(plan):
        nxt: dict[str, None] = {}
        for smi in current[:12] if k else current:  # the first step's products feed the second
            for p in apply_edit(smi, edit):
                nxt.setdefault(p, None)
        current = list(nxt)
        if not current:
            return []
    return current[:cap]


def exact_mass_key(smiles: str) -> tuple[float, str | None]:
    """(neutral monoisotopic mass, InChIKey first block) of a SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return np.nan, None
    try:
        return float(ExactMolWt(mol)), Chem.MolToInchiKey(mol)[:14] or None
    except Exception:  # noqa: BLE001
        return np.nan, None


def _ecfp_scores(smiles: list[str], z: np.ndarray | None) -> np.ndarray:
    """ECFP4 part of the fingerprint-model score f.z (the stage-one score) per SMILES."""
    from casmi26.analog import ecfp4

    if z is None or not smiles:
        return np.zeros(len(smiles))
    fps = [ecfp4(s) for s in smiles]
    ok = np.array([f is not None for f in fps], bool)
    bits = np.zeros((len(smiles), 2048), np.float32)
    if ok.any():
        bits[ok] = np.unpackbits(np.stack([f for f in fps if f is not None]), axis=1)
    n = min(2048, len(z))
    s = bits[:, :n] @ np.asarray(z[:n], np.float32)
    s[~ok] = -np.inf
    return s


def parents(search, query, table: pd.DataFrame, hidden_structs, z,
            database=None) -> list[tuple[str, str]]:  # fmt: skip
    """(SMILES, where it comes from) of the structures to edit: spectral analogs, structures one
    edit's mass away (database and training, ranked by the fingerprint model), our list's top."""
    a = search.analog
    M, ppm = query.mass, search.params.ppm
    hidden = set() if hidden_structs is None else {int(x) for x in np.asarray(hidden_structs)}
    s = search.structures
    out: dict[str, str] = {}

    # 0. the top of our own list (mass-neutral edits: moved substituents, regioisomers)
    for smi in table["smiles"].head(a.denovo_top).tolist():
        out.setdefault(str(smi), "top")
    # 1. spectral analogs (their mass difference picks the edit)
    reps, _ = search.analogs(query, a.mode)
    seen = 0
    for st in search.index.struct[reps]:
        st = int(st)
        if st in hidden:
            continue
        out.setdefault(str(s.smiles[st]), "analog")
        seen += 1
        if seen >= a.denovo_analogs:
            break
    # 2. structures exactly one edit away (one window per edit mass)
    for edit in EDITS:
        target = M - edit.mass
        if target <= 50:
            continue
        pool = [str(s.smiles[i]) for i in s.window(target, ppm) if int(i) not in hidden]
        db = database if database is not None else search.database
        if db is not None:
            pool += [str(x) for x in db.smiles[db.window(target, ppm)]]
        pool = [p for p in dict.fromkeys(pool) if isinstance(p, str) and p != "nan"]
        if not pool:
            continue
        score = _ecfp_scores(pool, z)
        for j in np.argsort(-score, kind="stable")[: a.denovo_parents]:
            out.setdefault(pool[j], f"offset:{edit.name}")
    return list(out.items())


def _too_similar(smiles: list[str], avoid) -> np.ndarray:
    """Which of `smiles` are at least `tau` similar (ECFP4) to the avoided structure: validation
    class C3h hides the answer's close relatives, as a genuinely novel molecule would lack them."""
    if avoid is None or not smiles:
        return np.zeros(len(smiles), bool)
    from casmi26.analog import _fp_matrix

    ref, tau = avoid
    a, ok_a = _fp_matrix([ref])
    b, ok_b = _fp_matrix(list(smiles))
    a, b = a[:, :2048], b[:, :2048]
    inter = (b @ a[0])
    tan = inter / np.maximum(b.sum(1) + a[0].sum() - inter, 1e-9)
    return ok_b & ok_a[0] & (tan >= tau)


def decoder_candidates(search, query, table: pd.DataFrame, formulas: list[str]) -> list[tuple]:
    """(SMILES, formula rank, log-likelihood) from the fingerprint-conditioned decoder
    (casmi26.fpgen) for each candidate formula."""
    gen = getattr(search, "fpgen", None)
    stacked = search._fp_stacked(query) if gen is not None else None
    if gen is None or stacked is None:
        return []
    a = search.analog
    prob = 1.0 / (1.0 + np.exp(-np.nanmean(np.asarray(stacked, np.float64), axis=0)))
    out = []
    for rank, form in enumerate(formulas):
        for smi, ll in gen.generate(prob, form, a.fpgen_width, a.fpgen_samples, a.fpgen_keep):
            out.append((smi, rank, ll))
    return out


def generate(search, query, table: pd.DataFrame, hidden_structs=None, database=None,
             max_products: int = 5000, per_parent: int = 300, avoid=None) -> pd.DataFrame:  # fmt: skip
    """Generated candidates with the query's neutral mass (within the search ppm): columns smiles,
    mass, key14, edit (how it was made: an edit plan, "regioisomer" or "fpgen"), parent, gen_ll
    (the decoder's log-likelihood per token), formula_rank (the formula's place among those tried,
    attrs["formulas"]). `avoid` = (SMILES, tau): no parent at least tau similar to it (C3h)."""
    from casmi26.fpgen import query_formulas

    M, ppm = query.mass, search.params.ppm
    tol = max(M * ppm * 1e-6, 0.002)
    z = search._fp_z(query)
    rows: dict[str, tuple[str, str]] = {}
    found = parents(search, query, table, hidden_structs, z, database)
    drop = _too_similar([smi for smi, _ in found], avoid)
    found = [pr for pr, d in zip(found, drop) if not d]
    for smi, origin in found:
        pm, _ = exact_mass_key(smi)
        if not np.isfinite(pm):
            continue
        delta = M - pm
        start = len(rows)
        if abs(delta) <= tol:
            for p in regioisomers(smi):
                rows.setdefault(p, ("regioisomer", smi))
        pairs = origin in ("analog", "top")  # two-edit sequences only from the closest relatives
        for plan in plans_for(delta, tol, pairs=pairs):
            name = "+".join(e.name for e in plan)
            for p in run_plan(smi, plan):
                rows.setdefault(p, (name, smi))
            if len(rows) - start >= per_parent or len(rows) >= max_products:
                break
        if len(rows) >= max_products:
            break
    fp_table = None
    if table is not None and len(table) and "fp" in table:  # f.z from the evidence: no refit
        fp_table = table["fp"].to_numpy(np.float64)
    elif z is not None and table is not None and len(table):
        from casmi26.analog import _fp_matrix, candidate_scores

        tier0 = table["tier"].to_numpy() == 0 if "tier" in table else np.ones(len(table), bool)
        fp_table = np.full(len(table), np.nan)
        if tier0.any():  # query_formulas reads tier 0 only
            bits, ok = _fp_matrix(table["smiles"][tier0].tolist())
            fp_table[tier0] = candidate_scores(bits, ok, z)
    formulas = query_formulas(table, fp_table, M, getattr(search.analog, "fpgen_formulas", 3))
    decoded = decoder_candidates(search, query, table, formulas)
    ll_of = {}
    for smi, rank, ll in decoded:
        if smi not in rows:
            rows[smi] = ("fpgen", "")
        ll_of[smi] = max(ll, ll_of.get(smi, -np.inf))
    form_rank = {f: i for i, f in enumerate(formulas)}
    out = []
    from casmi26.ranker import formula

    for smi, (edit, parent) in rows.items():
        mass, key = exact_mass_key(smi)
        if key is None or not np.isfinite(mass) or abs(mass - M) > M * ppm * 1e-6:
            continue
        out.append((smi, mass, key, edit, parent, ll_of.get(smi, np.nan),
                    form_rank.get(formula(smi), len(formulas))))  # fmt: skip
    frame = pd.DataFrame(out, columns=["smiles", "mass", "key14", "edit", "parent", "gen_ll",
                                       "formula_rank"])  # fmt: skip
    best_ll = frame.groupby("key14")["gen_ll"].max()  # made by an edit and the decoder: keep both
    frame = frame.drop_duplicates("key14").reset_index(drop=True)
    frame["gen_ll"] = frame["key14"].map(best_ll).to_numpy(np.float64)
    frame.attrs["formulas"] = formulas
    return frame


# ---- local check: replay insertion settings on casmi26-validate --denovo records -------------
def calibrated_share(frame: pd.DataFrame, observed: str, log=print) -> float:
    """The class-3 value per unit of MRR that makes the replay reproduce a leaderboard result:
    observed = "lib;delta;slots;order;change", e.g. "1.01;-1.0;2,4,6;linear;-0.011" (inserting
    at 2, 4 and 6 for every molecule cost 0.011 against the same kernel without it)."""
    from casmi26.gate import SHARES, parse_slots, replay

    lib, delta, slots, order, change = observed.split(";")
    frame = frame[frame["class"].isin(["C1", "C2", "C3"])].copy()
    frame["dn_gap"] = frame["dn_gap"].astype(float).fillna(-np.inf)
    frame["dn_n"] = frame["dn_n"].fillna(0)
    rr = replay(frame, float(lib), float(delta), parse_slots(slots), order, prefix="dn")
    after = rr.groupby(frame["class"]).mean()
    before = frame.groupby("class")["rr"].mean()
    cost = sum(SHARES[c] * (after[c] - before[c]) for c in ("C1", "C2") if c in after)
    gain = after.get("C3", 0.0) - before.get("C3", 0.0)
    share = max(0.0, (float(change) - cost) / gain) if gain > 0 else 0.0
    log(f"calibration: that setting costs {cost:+.4f} on C1/C2 locally and gains {gain:+.3f} C3 "
        f"MRR; the leaderboard saw {float(change):+.4f}, so one unit of local C3 MRR is worth "
        f"{share:.4f} (the replay assumed 0.25)")  # fmt: skip
    return share


def main(argv: list[str] | None = None) -> dict:
    from casmi26.gate import report

    parser = argparse.ArgumentParser(description="Replay de novo insertion settings on a run")
    parser.add_argument("results", type=Path, help="experiments/validate/<run>.csv (--denovo)")
    parser.add_argument("--c3-share", type=float, default=0.25,
                        help="leaderboard value of one unit of class-3 MRR (its hidden share)")  # fmt: skip
    parser.add_argument("--observed", default=None,
                        help='calibrate --c3-share on a leaderboard result: "lib;delta;slots;order;'
                        'change", e.g. "1.01;-1.0;2,4,6;linear;-0.011"')  # fmt: skip
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.results)
    share = calibrated_share(frame, args.observed) if args.observed else args.c3_share
    return report(frame, prefix="dn", gain_class="C3", gain_share=share)


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
