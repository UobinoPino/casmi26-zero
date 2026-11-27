"""Training structures: one entry per inchikey14 with SMILES, formula mass, spectrum count and rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi26.chem import formula_mass, is_charged
from casmi26.spectra import _offsets, _ranges


def _formula_from_smiles(smiles) -> str | None:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


@dataclass
class Structures:
    key14: np.ndarray  # inchikey14 per structure (object)
    smiles: np.ndarray  # object
    formula: np.ndarray  # object
    mass: np.ndarray  # monoisotopic mass from the formula (NaN if unparseable)
    n_spectra: np.ndarray  # training spectra per structure
    row_struct: np.ndarray  # structure id of every training row (-1 if the row has no key)
    row_offsets: np.ndarray  # rows of structure s: rows_sorted[row_offsets[s]:row_offsets[s + 1]]
    rows_sorted: np.ndarray
    by_mass: np.ndarray  # structure ids with a finite mass, sorted by mass
    sorted_mass: np.ndarray

    def __len__(self) -> int:
        return len(self.mass)

    @classmethod
    def from_meta(cls, meta: pd.DataFrame) -> Structures:
        codes, keys = pd.factorize(meta["inchikey14"])
        n = len(keys)
        valid_rows = np.flatnonzero(codes >= 0)
        order = np.argsort(codes[valid_rows], kind="stable")
        rows_sorted = valid_rows[order]
        counts = np.bincount(codes[valid_rows], minlength=n)
        row_offsets = _offsets(counts)
        row_struct = codes.astype(np.int32)

        # One formula per structure: the most frequent parseable one, uncharged forms first, so
        # a stray salt or ion row can't move a structure out of its mass window.
        if "molecular_formula" in meta:
            f_codes, f_unique = pd.factorize(meta["molecular_formula"])
            f_unique = np.asarray(f_unique, dtype=object)
        else:
            f_codes, f_unique = np.full(len(meta), -1), np.zeros(0, dtype=object)
        f_mass = np.array([formula_mass(f) for f in f_unique] + [np.nan])
        f_charged = np.array([is_charged(f) for f in f_unique] + [True])
        usable = rows_sorted[np.isfinite(f_mass[f_codes[rows_sorted]])]
        pairs = pd.DataFrame({"s": row_struct[usable], "f": f_codes[usable], "row": usable})
        pick = pairs.groupby(["s", "f"], sort=False)["row"].agg(["size", "min"]).reset_index()
        pick["charged"] = f_charged[pick["f"].to_numpy()]
        pick = pick.sort_values(
            ["s", "charged", "size", "min"], ascending=[True, True, False, True]
        ).drop_duplicates("s")
        chosen, chosen_f = pick["s"].to_numpy(), pick["f"].to_numpy()

        mass = np.full(n, np.nan)
        mass[chosen] = f_mass[chosen_f]
        formula = np.full(n, None, dtype=object)
        formula[chosen] = f_unique[chosen_f]
        row = rows_sorted[row_offsets[:-1]].copy()  # SMILES from a row carrying that formula
        row[chosen] = pick["min"].to_numpy()

        smiles = pd.Series([None] * n, dtype=object)
        for col in ("normalized_smiles", "smiles"):  # prefer the normalised SMILES
            if col in meta:
                values = meta[col].iloc[row].astype(object).reset_index(drop=True)
                smiles = smiles.where(smiles.notna(), values)
        smiles = smiles.to_numpy(dtype=object)

        for s in np.flatnonzero(~np.isfinite(mass)):  # no usable formula: derive it from the SMILES
            formula[s] = _formula_from_smiles(smiles[s])
            mass[s] = formula_mass(formula[s])

        finite = np.flatnonzero(np.isfinite(mass))
        by_mass = finite[np.argsort(mass[finite], kind="stable")]
        return cls(
            key14=np.asarray(keys, dtype=object),
            smiles=smiles,
            formula=formula,
            mass=mass,
            n_spectra=counts.astype(np.int64),
            row_struct=row_struct,
            row_offsets=row_offsets,
            rows_sorted=rows_sorted,
            by_mass=by_mass,
            sorted_mass=mass[by_mass],
        )

    def rows_of(self, ids) -> np.ndarray:
        """Training rows of the given structures, concatenated in the order of `ids`."""
        ids = np.asarray(ids, dtype=np.int64)
        starts = self.row_offsets[ids]
        return self.rows_sorted[_ranges(starts, self.row_offsets[ids + 1] - starts)]

    def window(self, mass: float, ppm: float) -> np.ndarray:
        """Structures whose mass is within +/- ppm of `mass`, sorted by mass."""
        if not np.isfinite(mass):
            return np.zeros(0, dtype=np.int64)
        lo, hi = np.searchsorted(
            self.sorted_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)]
        )
        return self.by_mass[lo:hi]

    def nearest(self, mass: float, n: int) -> np.ndarray:
        """The n structures closest in mass, closest first."""
        if not np.isfinite(mass) or n <= 0:
            return np.zeros(0, dtype=np.int64)
        centre = int(np.searchsorted(self.sorted_mass, mass))
        lo, hi = max(0, centre - n), min(len(self.by_mass), centre + n)
        near = self.by_mass[lo:hi]
        return near[np.argsort(np.abs(self.sorted_mass[lo:hi] - mass), kind="stable")][:n]
