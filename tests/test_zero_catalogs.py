"""Structure catalogs as more known structures of the kernel (casmi26.zero.catalogs): what is read, what is left out,
what each catalog adds, and the bank the kernel reads with them."""
import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi26.zero import catalogs, extlib, lanes

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
THEO = "Cn1c(=O)c2[nH]cnc2n(C)c1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
VANILLIN = "COc1cc(C=O)ccc1O"
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
OLEIC = "CCCCCCCC/C=C\\CCCCCCCC(=O)O"
CHOLINE = "C[N+](C)(C)CCO"                       # charged: left out
SALT = "CC(=O)[O-].[Na+]"                        # two components: left out


def _key(smi):
    from rdkit import Chem

    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))


def _sdf(smiles) -> bytes:
    from rdkit import Chem

    buf = io.StringIO()
    w = Chem.SDWriter(buf)
    for s in smiles:
        w.write(Chem.MolFromSmiles(s))
    w.close()
    return buf.getvalue().encode()


@pytest.fixture()
def world(tmp_path):
    folds, bank, raw = tmp_path / "folds", tmp_path / "bank", tmp_path / "raw"
    for d in (folds, bank, raw):
        d.mkdir()
    # the training file: aspirin (a panel molecule of world C's kind) and theophylline (gold, in COCONUT)
    smi = [ASPIRIN, THEO, VANILLIN]
    pd.DataFrame({"mol": ["m1", "m2", "m3"], "role": ["gold", "gold", "train"], "smiles": smi, "parent": smi,
                  "mass": [180.0423, 180.0647, 152.0473], "metric_key": [_key(x)[:14] for x in smi],
                  "inchikey14": [_key(x)[:14] for x in smi]}).to_parquet(folds / "molecules.parquet")
    pd.DataFrame({"mol": ["m1", "m2"], "role": ["gold", "gold"], "mass": [180.0423, 180.0647]}).to_csv(folds / "panel.csv", index=False)
    pd.DataFrame({"mol": ["m1", "m2"], "in_coconut": [False, True], "in_pubchem": [True, True]}).to_csv(folds / "panel_sources.csv", index=False)
    # the libraries' bank: caffeine already there
    pd.DataFrame({"smiles": [CAFFEINE], "key14": [_key(CAFFEINE)[:14]], "mass": [194.0804]}).to_parquet(bank / "ext_known.parquet")
    (bank / "ext_rows.parquet").write_bytes(b"x")
    (bank / "ext_meta.json").write_text(json.dumps({"schema": extlib.SCHEMA, "spectra": 1, "molecules": 1, "libs": ["massbank"]}))
    # ChEBI as SDF.gz: aspirin (training's), quercetin, caffeine (the libraries'), choline (charged)
    (raw / "ChEBI_complete_3star.sdf.gz").write_bytes(gzip.compress(_sdf([ASPIRIN, QUERCETIN, CAFFEINE, CHOLINE])))
    # LIPID MAPS as a zip with an SDF: oleic acid, quercetin again (ChEBI's already)
    with zipfile.ZipFile(raw / "LMSD.sdf.zip", "w") as z:
        z.writestr("structures.sdf", _sdf([OLEIC, QUERCETIN]))
    # PubChemLite: CSV with InChIKey and formula; a salt and a charged formula left out
    pd.DataFrame({"Identifier": [1, 2, 3, 4], "MolecularFormula": ["C9H8O4", "C8H8O3", "C2H3NaO2", "C5H14NO+"],
                  "SMILES": [ASPIRIN, VANILLIN, SALT, CHOLINE],
                  "InChIKey": [_key(ASPIRIN), _key(VANILLIN), "XXXXXXXXXXXXXX-UHFFFAOYSA-M", "OEYIOHPDSNJKLS-UHFFFAOYSA-N"]}
                 ).to_csv(raw / "PubChemLite_exposomics_20261201.csv", index=False)
    (raw / "README.txt.md").write_text("not a catalog")
    return {"folds": folds, "bank": bank, "raw": raw, "out": tmp_path / "bank-cat"}


def test_the_catalogs_join_the_kernels_known_structures(world):
    res = catalogs.add(world["bank"], world["raw"], world["folds"], world["out"])
    info = res["catalogs"]
    assert set(info) == {"chebi", "lipidmaps", "pubchemlite"}
    assert info["chebi"] == {"read": 3, "added": 1}                       # quercetin; aspirin is training's, caffeine the libraries'
    assert info["lipidmaps"] == {"read": 2, "added": 1}                   # oleic acid; quercetin ChEBI's
    assert info["pubchemlite"] == {"read": 2, "added": 0}                 # aspirin and vanillin are the training file's
    k = pd.read_parquet(world["out"] / "ext_known.parquet")
    assert set(k["key14"]) == {_key(x)[:14] for x in (CAFFEINE, QUERCETIN, OLEIC)} and (np.diff(k["mass"]) >= 0).all()
    meta = json.loads((world["out"] / "ext_meta.json").read_text())
    assert meta["libs"] == ["massbank"] and meta["catalogs"]["known_after"] == 3 and (world["out"] / "ext_rows.parquet").exists()
    assert extlib.found(world["out"]) and not (world["out"].parent / "bank-cat.tmp").exists()
    # the panel: aspirin (world C's kind) is listed by ChEBI and PubChemLite; theophylline by none
    g = res["panel"]["chebi"]["gold"]
    assert g["listed"] == 0.5 and g["c_kind"] == 1 and g["c_listed"] == 1.0
    assert res["panel"]["lipidmaps"]["gold"]["listed"] == 0.0 and res["panel"]["every"]["gold"]["c_listed"] == 1.0
    assert all(line.startswith("ZCAT") for line in catalogs.lines(res))
    # a catalog left out by name
    res2 = catalogs.add(world["bank"], world["raw"], world["folds"], world["out"], skip=["pubchemlite"])
    assert set(res2["catalogs"]) == {"chebi", "lipidmaps"}


def test_the_kernel_reads_them_as_known_structures(world):
    catalogs.add(world["bank"], world["raw"], world["folds"], world["out"])
    t = lanes.known_table(world["folds"], None, np.array([302.0427]), 10.0, 1, extra=world["out"] / "ext_known.parquet")
    assert _key(QUERCETIN)[:14] in set(t["key14"])


def test_names():
    assert catalogs.name_of("ChEBI_complete.sdf.gz") == "chebi" and catalogs.name_of("LMSD_20261201.sdf.zip") == "lipidmaps"
    assert catalogs.name_of("PubChemLite_exposomics.csv") == "pubchemlite" and catalogs.name_of("other.tsv") == "other"
    assert catalogs.readable("a.sdf.gz") and catalogs.readable("b.csv") and catalogs.readable("c.zip") and not catalogs.readable("d.md")


def test_the_panel_is_found_whatever_its_names_look_like(world):
    """Molecules named by numbers (read as such from panel.csv) and a structure without a key: the panel still finds them."""
    f = world["folds"]
    m = pd.read_parquet(f / "molecules.parquet")
    m["mol"] = ["101", "102", "103"]
    m.loc[0, "inchikey14"] = None                                     # aspirin's key from its SMILES
    m.to_parquet(f / "molecules.parquet")
    for name in ("panel.csv", "panel_sources.csv"):
        t = pd.read_csv(f / name)
        t["mol"] = [101, 102]
        t.to_csv(f / name, index=False)
    res = catalogs.add(world["bank"], world["raw"], world["folds"], world["out"])
    g = res["panel"]["chebi"]["gold"]
    assert g["with_key"] == 2 and g["listed"] == 0.5 and g["c_listed"] == 1.0
