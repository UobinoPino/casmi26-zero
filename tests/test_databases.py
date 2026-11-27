"""Database builders and the coverage report, on tiny stand-ins for COCONUT and PubChem."""

import gzip
import zipfile

import pandas as pd
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi26.chem import formula_mass
from casmi26.databases import build_coconut, build_pubchem, coverage, load_database, main

COCONUT = [  # flavonoids and a sugar: natural products, some in the synthetic train set
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "OCC1OC(O)C(O)C(O)C1O",
    "O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O",
    "CC(=O)[O-].[Na+]",  # a salt: dropped
]
PUBCHEM = COCONUT[:3] + ["CCOC(=O)c1ccccc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "[13CH3]C(=O)O", "C"]


def write_coconut(path):
    rows = []
    for i, s in enumerate(COCONUT):
        m = Chem.MolFromSmiles(s)
        rows.append(
            {
                "identifier": f"CNP{i:07d}",
                "canonical_smiles": s,
                "standard_inchi_key": Chem.MolToInchiKey(m),
                "molecular_formula": CalcMolFormula(m),
                "np_likeness": 1.0,
            }
        )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("coconut_csv_lite.csv", pd.DataFrame(rows).to_csv(index=False))


def write_pubchem(path):
    with gzip.open(path, "wt") as fh:
        for cid, s in enumerate(PUBCHEM, start=1):
            m = Chem.MolFromSmiles(s)
            fh.write(f"{cid}\t{Chem.MolToInchi(m)}\t{Chem.MolToInchiKey(m)}\n")


def test_build_coconut(tmp_path):
    write_coconut(tmp_path / "coconut.zip")
    table = build_coconut(tmp_path / "coconut.zip", tmp_path / "coconut.parquet")
    assert len(table) == 4 and table["mass"].is_monotonic_increasing
    assert set(table.columns) >= {"smiles", "key14", "formula", "mass", "id", "source"}
    db = load_database(tmp_path / "coconut.parquet")  # usable by casmi26-validate --database
    assert len(db.smiles) == 4


def test_build_pubchem(tmp_path):
    write_pubchem(tmp_path / "CID-InChI-Key.gz")
    kept = build_pubchem(tmp_path / "CID-InChI-Key.gz", tmp_path / "pubchem.parquet", block_mb=1)
    table = pq.read_table(tmp_path / "pubchem.parquet").to_pandas()
    assert kept == len(table) == 5  # isotope-labelled and < 100 Da entries dropped
    caffeine = table[table["cid"] == 5].iloc[0]
    assert caffeine["mass"] == pytest.approx(formula_mass("C8H10N4O2"), abs=1e-3)
    assert caffeine["key14"] == Chem.MolToInchiKey(Chem.MolFromSmiles(PUBCHEM[4]))[:14]


def test_coverage(synthetic_data, tmp_path):
    write_coconut(tmp_path / "coconut.zip")
    write_pubchem(tmp_path / "pubchem.gz")
    build_coconut(tmp_path / "coconut.zip", tmp_path / "coconut.parquet")
    build_pubchem(tmp_path / "pubchem.gz", tmp_path / "pubchem.parquet")
    dbs = {"coconut": tmp_path / "coconut.parquet", "pubchem": tmp_path / "pubchem.parquet"}
    report = coverage(synthetic_data, dbs)
    gold = report["groups"]["np-examples (test-like, all class 1)"]
    # np-examples in the synthetic data: 9 structures, of which apigenin, genistein, glucose and
    # chlorogenic acid are in COCONUT, and those three plus ethyl benzoate and caffeine in PubChem.
    assert gold["n"] == 9
    assert gold["in coconut"] == pytest.approx(4 / 9)
    assert gold["only in coconut"] == pytest.approx(1 / 9)  # chlorogenic acid
    assert gold["only in pubchem"] == pytest.approx(2 / 9)
    assert gold["in none"] == pytest.approx(3 / 9)

    main(["coverage", "--data", str(synthetic_data), "--out-dir", str(tmp_path / "out"),
          "--db", f"coconut={dbs['coconut']}", "--db", f"pubchem={dbs['pubchem']}"])  # fmt: skip
    assert len(list((tmp_path / "out").glob("*.json"))) == 1


def write_cid_smiles(path, extra: int = 0):
    """CID-SMILES in CID order; `extra` CIDs past the key file (no key row: dropped by the join)."""
    with gzip.open(path, "wt") as fh:
        for cid, s in enumerate(PUBCHEM, start=1):
            fh.write(f"{cid}\t{s}\n")
        for k in range(extra):
            fh.write(f"{len(PUBCHEM) + 1 + k}\tCCO\n")


def test_pubchem_smiles_sorted_windows_and_merge(tmp_path):
    import numpy as np

    from casmi26.databases import (
        build_pubchem_smiles,
        is_windowed,
        load_windows,
        merge_databases,
        open_databases,
    )

    write_pubchem(tmp_path / "CID-InChI-Key.gz")
    build_pubchem(tmp_path / "CID-InChI-Key.gz", tmp_path / "pubchem.parquet")
    write_cid_smiles(tmp_path / "CID-SMILES.gz", extra=3)
    out = tmp_path / "pubchem_smiles.parquet"
    kept = build_pubchem_smiles(
        tmp_path / "CID-SMILES.gz", tmp_path / "pubchem.parquet", out, bin_da=50, row_group=2
    )
    table = pq.read_table(out).to_pandas()
    assert kept == len(table) == 5 and is_windowed(out)
    assert table["mass"].is_monotonic_increasing
    assert pq.ParquetFile(out).metadata.num_row_groups >= 3
    caffeine = table[table["cid"] == 5].iloc[0]
    assert caffeine["smiles"] == PUBCHEM[4]
    assert caffeine["mass"] == pytest.approx(formula_mass("C8H10N4O2"), abs=1e-3)
    assert not (tmp_path / "pubchem_smiles_buckets").exists()

    genistein = formula_mass("C15H10O5")  # apigenin and genistein: isomers, one window
    db = load_windows(out, [genistein], ppm=5)
    assert sorted(db.smiles) == sorted(PUBCHEM[:2]) and np.all(np.diff(db.mass) >= 0)
    assert len(load_windows(out, [genistein + 0.5], ppm=5).mass) == 0
    both = load_windows(out, [genistein, caffeine["mass"]], ppm=5)
    assert len(both.mass) == 3

    write_coconut(tmp_path / "coconut.zip")
    build_coconut(tmp_path / "coconut.zip", tmp_path / "coconut.parquet")
    merged = open_databases(
        [tmp_path / "coconut.parquet", out], masses=[genistein, caffeine["mass"]], log=print
    )
    # COCONUT is read whole (4 entries); of the 3 PubChem entries in the windows the two
    # flavonoids are COCONUT's already, so only caffeine is added
    assert list(merged.source).count("coconut") == 4 and list(merged.source).count("pubchem") == 1
    assert np.all(np.diff(merged.mass) >= 0)
    with pytest.raises(ValueError):
        open_databases([out])
    single = merge_databases([("pubchem", db)])
    assert set(single.source) == {"pubchem"}


def test_c2p_keys_and_decoy_sample(synthetic_data, tmp_path):
    from casmi26.databases import build_pubchem_smiles, c2p_keys, read_keys, sample_database

    write_pubchem(tmp_path / "CID-InChI-Key.gz")
    build_pubchem(tmp_path / "CID-InChI-Key.gz", tmp_path / "pubchem.parquet")
    write_cid_smiles(tmp_path / "CID-SMILES.gz")
    out = tmp_path / "pubchem_smiles.parquet"
    build_pubchem_smiles(tmp_path / "CID-SMILES.gz", tmp_path / "pubchem.parquet", out, row_group=2)
    db = sample_database(out, 3, seed=1)
    assert (
        len(db.mass) == 3 and set(db.smiles) <= set(PUBCHEM) and (db.mass[1:] >= db.mass[:-1]).all()
    )

    # the synthetic set has no Enveda-only structures besides np-examples: an empty, valid list
    keys = c2p_keys(synthetic_data, tmp_path / "pubchem.parquet", n=5)
    assert keys == sorted(keys) and len(keys) <= 5
    main(["c2p-keys", "--data", str(synthetic_data), "--pubchem", str(tmp_path / "pubchem.parquet"),
          "--out", str(tmp_path / "keys.txt")])  # fmt: skip
    assert read_keys(tmp_path / "keys.txt") == set(keys)
    main(["silver-keys", "--data", str(synthetic_data), "--pubchem",
          str(tmp_path / "pubchem.parquet"), "--n", "5", "--out", str(tmp_path / "silver.txt")])  # fmt: skip
    text = (tmp_path / "silver.txt").read_text()
    assert text.startswith("# silver set:") and read_keys(tmp_path / "silver.txt") == set(keys)
