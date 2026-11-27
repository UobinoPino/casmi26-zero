"""A small synthetic stand-in for the competition files, for tests and dry runs without the data.

It mimics the real schema (peak lists as list<float> columns, several libraries, both polarities,
several adducts, a gold library called enveda-np-examples) with ~35 real structures, including
groups of isomers that share fragments and a keto/enol pair whose inchikey14 differ but whose
metric keys agree. The spectra are random, so only the plumbing and relative rankings mean anything.

    uv run python -m casmi26.synthetic data-synthetic
    uv run casmi26-validate --data data-synthetic
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi26.chem import ADDUCT_DELTA, formula_mass
from casmi26.metric import metric_key

SMILES = [
    # C8H10O isomers
    "OCCc1ccccc1",
    "CC(O)c1ccccc1",
    "CCc1ccc(O)cc1",
    "CCc1ccccc1O",
    "Cc1ccc(O)c(C)c1",
    "COc1ccc(C)cc1",
    "COCc1ccccc1",
    "Cc1cc(C)cc(O)c1",
    # C9H10O2 isomers
    "CCOC(=O)c1ccccc1",
    "COC(=O)Cc1ccccc1",
    "OC(=O)CCc1ccccc1",
    "COc1ccc(C(C)=O)cc1",
    "CC(=O)OCc1ccccc1",
    "CC(C(=O)O)c1ccccc1",
    # C10H14O isomers
    "Cc1ccc(C(C)C)c(O)c1",
    "Cc1ccc(C(C)C)cc1O",
    "CC(C)(C)c1ccc(O)cc1",
    "CCCCc1ccc(O)cc1",
    # C15H10O5 isomers (flavonoids, anthraquinone)
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
    "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    # C6H12O6 isomers
    "OCC1OC(O)C(O)C(O)C1O",
    "OCC1(O)OCC(O)C(O)C1O",
    "OC1C(O)C(O)C(O)C(O)C1O",
    # singletons
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "NC(Cc1c[nH]c2ccccc12)C(=O)O",
    "COc1cc(C=O)ccc1O",
    # keto / enol pair: different inchikey14, same metric key
    "CC(=O)c1ccccc1",
    "C=C(O)c1ccccc1",
]
NP_ONLY = "O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O"  # measured only in np-examples
GOLD = [
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "Cc1ccc(C(C)C)c(O)c1",
    "CCOC(=O)c1ccccc1",
    "OCCc1ccccc1",
    "OCC1OC(O)C(O)C(O)C1O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC(=O)c1ccccc1",
    NP_ONLY,
]
TEST_MOLECULES = [  # (SMILES, adducts); the last structure is absent from train (novel)
    ("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", ["[M+H]+", "[M-H]-"]),
    ("Cc1ccc(C(C)C)cc1O", ["[M+H]+"]),
    ("COC(=O)Cc1ccccc1", ["[M+H]+", "[M+Na]+"]),
    ("OC1C(O)C(O)C(O)C(O)C1O", ["[M-H]-", "[M+CH2O2-H]-"]),
    ("O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12", ["[M+H]+", "[M-H]-", "[M+H]+"]),
    ("COc1ccc(O)c(C=O)c1", ["[M+H]+"]),
]


class _Patterns:
    """Random fragment patterns: one per (metric key, ion family); isomers share part of them."""

    def __init__(self, rng: np.random.Generator):
        self.rng, self.cache, self.shared = rng, {}, {}

    def get(
        self, key: str, formula: str, mass: float, family: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if (key, family) not in self.cache:
            rng = self.rng
            pool = self.shared.setdefault((formula, family), rng.uniform(40, mass - 2, 12))
            n = int(rng.integers(8, 20))
            n_shared = min(len(pool), n // 3)
            mz = np.concatenate(
                [rng.choice(pool, n_shared, replace=False), rng.uniform(40, mass - 2, n - n_shared)]
            )
            self.cache[(key, family)] = (np.round(mz, 4), rng.lognormal(0, 1.2, n))
        return self.cache[(key, family)]


def _spectrum(rng, pattern, precursor: float) -> tuple[list[float], list[float]]:
    mz, it = pattern
    keep = rng.random(len(mz)) > 0.15
    mz = mz[keep] + rng.normal(0, 0.003, keep.sum())
    it = it[keep] * rng.lognormal(0, 0.35, keep.sum())
    n_noise = int(rng.integers(1, 6))
    mz = np.concatenate([mz, rng.uniform(40, precursor, n_noise), [precursor]])
    it = np.concatenate(
        [it, rng.uniform(0.001, 0.05, n_noise) * it.max(), [rng.uniform(0.1, 1.0) * it.max()]]
    )
    order = np.argsort(mz)
    return mz[order].tolist(), (it[order] / it.max()).tolist()


def _row(rng, patterns, info, adduct: str, lib: str) -> dict:
    family = {"[M+Na]+": "na", "[M+K]+": "na"}.get(adduct, "pos" if adduct.endswith("+") else "neg")
    precursor = (info["mass"] + ADDUCT_DELTA[adduct]) * (1 + rng.normal(0, 2e-6))
    mzs, ints = _spectrum(
        rng, patterns.get(info["key"], info["formula"], info["mass"], family), precursor
    )
    return {
        "ms2_mzs": mzs,
        "ms2_normalized_intensities": ints,
        "precursor_mz": precursor,
        "adduct": adduct,
        "ionization_mode": "positive" if adduct.endswith("+") else "negative",
        "instrument_type": "timsTOF" if lib.startswith("enveda") else "QTOF",
        "collision_energy_ev": [float(rng.choice([10.0, 20.0, 40.0]))],
    }


def _info(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    formula = CalcMolFormula(mol)
    return {
        "smiles": smiles,
        "formula": formula,
        "mass": formula_mass(formula),
        "inchikey14": Chem.MolToInchiKey(mol)[:14],
        "key": metric_key(smiles),
    }


def _write(rows: list[dict], path: Path, row_group_size: int) -> None:
    columns = {name: [r[name] for r in rows] for name in rows[0]}
    types = {
        "ms2_mzs": pa.list_(pa.float32()),
        "ms2_normalized_intensities": pa.list_(pa.float32()),
        "collision_energy_ev": pa.list_(pa.float32()),
        "precursor_mz": pa.float64(),
    }
    table = pa.table({n: pa.array(v, type=types.get(n)) for n, v in columns.items()})
    pq.write_table(table, path, row_group_size=row_group_size)


def make(out_dir: str | Path, seed: int = 0, row_group_size: int = 64) -> Path:
    """Write train.parquet and test.parquet into out_dir; returns out_dir."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    patterns = _Patterns(rng)
    infos = {s: _info(s) for s in [*SMILES, NP_ONLY]}

    train = []

    def add(smiles: str, adduct: str, lib: str) -> None:
        info = infos[smiles]
        row = _row(rng, patterns, info, adduct, lib)
        row.update(
            smiles=smiles,
            normalized_smiles=smiles,
            inchikey14=info["inchikey14"],
            molecular_formula=info["formula"],
            ingest_lib=lib,
        )
        train.append(row)

    for smiles in SMILES:
        for _ in range(int(rng.integers(2, 5))):
            add(smiles, "[M+H]+", "public-lib-a")
        if rng.random() < 0.6:
            for _ in range(int(rng.integers(1, 3))):
                add(smiles, "[M-H]-", "public-lib-b")
        if rng.random() < 0.5:
            add(smiles, "[M+H]+", "enveda-180")
            add(smiles, "[M-H]-", "enveda-180")
    for smiles in GOLD:
        for adduct in rng.choice(
            ["[M+H]+", "[M+H]+", "[M+Na]+", "[M-H]-"], int(rng.integers(2, 5))
        ):
            add(smiles, str(adduct), "enveda-np-examples")
    order = rng.permutation(len(train))  # libraries interleaved, as in a real file
    _write([train[i] for i in order], out / "train.parquet", row_group_size)

    test = []
    for m, (smiles, adducts) in enumerate(TEST_MOLECULES):
        info = infos.get(smiles) or _info(smiles)
        for adduct in adducts:
            row = _row(rng, patterns, info, adduct, "enveda-test")
            test.append({"molecule_id": f"m{m:03d}", "spectrum_id": f"s{len(test):04d}", **row})
    _write(test, out / "test.parquet", row_group_size)
    return out


def truth() -> dict[str, str]:
    """molecule_id -> SMILES of the synthetic test set."""
    return {f"m{m:03d}": smiles for m, (smiles, _) in enumerate(TEST_MOLECULES)}


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "data-synthetic"))
