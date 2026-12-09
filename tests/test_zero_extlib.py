"""The public libraries outside the training file (casmi26.zero.extlib): what is read, what is left out, and the bank as
the library of casmi26.zero.libev reads it."""
import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from casmi26.zero import extlib

pytest.importorskip("rdkit")


def test_adducts_as_the_training_file_writes_them():
    n = extlib.norm_adduct
    assert n("[M+H]+", 1) == ("[M+H]+", 1) and n("[M+H]1+", 1) == ("[M+H]+", 1) and n("M+H", 1) == ("[M+H]+", 1)
    assert n("M+H+", 1) == ("[M+H]+", 1) and n("M-H", -1) == ("[M-H]-", 1) and n("M+Na", 1) == ("[M+Na]+", 1)
    assert n("[M+H-H2O]+", 1) == ("[M-H2O+H]+", 1) and n("[M+HCOO]-", -1) == ("[M+CH2O2-H]-", 1) and n("[M+FA-H]-", -1) == ("[M+CH2O2-H]-", 1)
    assert n("[M+2H]2+", 1)[1] == 2 and n("", 1) == ("", 1) and n("nan", -1) == ("", 1) and n("foo", 1) is None


def _mgf(records) -> str:
    out = []
    for fields, peaks in records:
        out.append("BEGIN IONS")
        out += [f"{k}={v}" for k, v in fields.items()]
        out += [f"{a} {b}" for a, b in peaks]
        out.append("END IONS\n")
    return "\n".join(out)


def _msp(records) -> str:
    out = []
    for fields, peaks in records:
        out += [f"{k}: {v}" for k, v in fields.items()]
        out.append(f"Num Peaks: {len(peaks)}")
        out += [f"{a}\t{b}" for a, b in peaks]
        out.append("")
    return "\n".join(out) + "\n"


CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"            # 194.0804
THEO = "Cn1c(=O)c2[nH]cnc2n(C)c1=O"               # 180.0647
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"                 # 180.0423
VANILLIN = "COc1cc(C=O)ccc1O"                     # 152.0473
H = 1.007276


def _peaks(seed, prec):
    rng = np.random.default_rng(seed)
    mz = np.sort(rng.uniform(40, prec - 5, 12))
    return [(round(float(a), 4), round(float(b), 2)) for a, b in zip(mz, rng.uniform(1, 100, 12))]


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    from rdkit import Chem

    tmp = tmp_path_factory.mktemp("ext")
    raw = tmp / "raw"
    raw.mkdir()
    mgf = [
        ({"SMILES": CAFFEINE, "PEPMASS": 194.0804 + H, "ADDUCT": "[M+H]+", "IONMODE": "positive", "MSLEVEL": 2, "CHARGE": "1+",
          "COLLISION_ENERGY": 20, "INSTRUMENT_TYPE": "Orbitrap"}, _peaks(1, 195.0)),
        ({"SMILES": CAFFEINE, "PEPMASS": 194.0804 + H, "ADDUCT": "M+H", "IONMODE": "positive", "MSLEVEL": 2}, _peaks(2, 195.0)),
        ({"SMILES": CAFFEINE, "PEPMASS": 194.0804 + H, "ADDUCT": "M+H", "IONMODE": "positive", "MSLEVEL": 2}, _peaks(2, 195.0)),  # a copy
        ({"SMILES": CAFFEINE, "PEPMASS": 194.0804 + H, "ADDUCT": "[M+H]+", "MSLEVEL": 3}, _peaks(3, 195.0)),                    # MS3
        ({"SMILES": CAFFEINE, "PEPMASS": 98.0, "ADDUCT": "[M+2H]2+", "CHARGE": "2+"}, _peaks(4, 98.0)),                         # charge 2
        ({"SMILES": THEO, "PEPMASS": 250.0, "ADDUCT": "[M+H]+", "IONMODE": "positive"}, _peaks(5, 250.0)),                      # wrong precursor
        ({"SMILES": ASPIRIN, "PEPMASS": 180.0423 - H, "ADDUCT": "[M-H]-", "IONMODE": "negative"}, _peaks(6, 179.0)),            # training's
        ({"PEPMASS": 200.0, "ADDUCT": "[M+H]+"}, _peaks(7, 200.0)),                                                             # no structure
    ]
    (raw / "z21105617__lib_pos_ms2.mgf").write_text(_mgf(mgf))
    msp = [({"NAME": "theophylline", "PRECURSORMZ": 180.0647 + H, "PRECURSORTYPE": "[M+H]+", "IONMODE": "Positive",
             "INSTRUMENTTYPE": "LC-ESI-QTOF", "SMILES": THEO, "Comment": "MassBank, CC BY"}, _peaks(8, 181.0)),
           ({"NAME": "vanillin", "PRECURSORMZ": 152.0473 - H, "PRECURSORTYPE": "[M-H]-", "IONMODE": "Negative", "SMILES": VANILLIN,
             "Comment": "NIST library"}, _peaks(9, 151.0))]                                                                    # not public
    with gzip.open(raw / "massbank__MassBank_RIKENformat.msp.gz", "wt") as f:
        f.write(_msp(msp))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("MultiMS2-0.0.1/data/lib.mgf", _mgf([({"SMILES": VANILLIN, "PEPMASS": 152.0473 + H, "ADDUCT": "[M+H]+",
                                                         "IONMODE": "positive"}, _peaks(10, 153.0))]))
        z.writestr("MultiMS2-0.0.1/run.py", "print('never read')\n")
    (raw / "z17417089__MultiMS2-0.0.1.zip").write_bytes(buf.getvalue())
    folds = tmp / "folds"
    folds.mkdir()
    key = Chem.MolToInchiKey(Chem.MolFromSmiles(ASPIRIN))[:14]
    pd.DataFrame({"inchikey14": [key], "metric_key": [key], "wide_key": [key], "mol": [key]}).to_parquet(folds / "molecules.parquet")
    info = extlib.build(raw, folds, tmp / "bank", procs=1)
    return {"tmp": tmp, "info": info, "out": tmp / "bank"}


def test_what_the_bank_keeps(bank):
    info, out = bank["info"], bank["out"]
    assert all((out / f).exists() for f in extlib.FILES)
    assert info["molecules"] == 3 and info["spectra"] == 4                  # caffeine twice (its copy dropped), theophylline, vanillin
    assert info["structures_in_training"] == 1 and info["spectra_in_training"] == 1
    left = info["left_out"]
    assert left["not_ms2"] == 1 and left["charge"] == 1 and left["no_structure"] == 1 and left["not_public"] == 1
    assert set(info["libs"]) == {"ext-msnlib", "ext-massbank", "ext-multims2"}
    rows = pd.read_parquet(out / "ext_rows.parquet")
    mols = pd.read_parquet(out / "ext_mols.parquet")
    assert sorted(mols["mass"].round(3)) == [152.047, 180.065, 194.080]
    assert set(rows["inst"]) <= {1, 2, 3} and (rows["pol"] == 1).all() and (rows["adduct"] == 0).all()     # [M+H]+ is code 0
    keys = pd.read_parquet(out / "ext_keys.parquet")
    assert set(keys["mol"]) == set(mols["mol"]) and set(mols["key14"]) <= set(keys["key"])
    known = pd.read_parquet(out / "ext_known.parquet")
    assert list(known.columns) == ["smiles", "key14", "mass"] and known["mass"].is_monotonic_increasing
    it = np.load(out / "ext_spec_it.npy")
    off = np.load(out / "ext_spec_off.npy")
    assert it.dtype == np.float16 and len(off) == 5 and all(it[off[i]:off[i + 1]].max() == 1 for i in range(4))


def test_the_bank_as_a_library(bank):
    from casmi26.spectra import Spectra, _offsets
    from casmi26.zero import libev

    lib = extlib.library(bank["out"])
    d = lib.data
    caffeine = int(d.mols.loc[d.mols["mass"].round(2) == 194.08, "mol"].iloc[0])
    rows = d.rows_of(caffeine)
    assert len(rows) == 2
    # a query of caffeine: one of its spectra with each peak moved a little (a new measurement, not a copy)
    mz = np.asarray(d.mz[d.off[rows[0]]:d.off[rows[0] + 1]], np.float32) + 0.003
    it0 = np.asarray(d.it[d.off[rows[0]]:d.off[rows[0] + 1]], np.float32)
    it = it0 * np.random.default_rng(0).uniform(0.6, 1.4, len(it0)).astype(np.float32)
    q = libev.Query(lib.ready(Spectra(_offsets(np.array([len(mz)])), mz, it)), np.array([0]), np.array([1], np.int8), np.array([0]))
    other = [m for m in d.mols["mol"] if m != caffeine]
    ev, copies = lib.evidence(q, [lib.pick(d.rows_of(caffeine), q)] + [lib.pick(d.rows_of(m), q) for m in other])
    assert copies == 0 and ev[0, 0] > 0.6 and ev[0, 0] > np.nan_to_num(ev[1:, 0]).max() and ev[0, 2] == ev[0, 0]
    # the very peaks are a copy: left out, as libev does
    q2 = libev.Query(lib.ready(Spectra(_offsets(np.array([len(mz)])), mz - 0.003, it0)), np.array([0]), np.array([1], np.int8), np.array([0]))
    ev2, copies2 = lib.evidence(q2, [lib.pick(d.rows_of(caffeine), q2)])
    assert copies2 == 1 and ev2[0, 0] < ev[0, 0]
    assert json.loads((bank["out"] / "ext_meta.json").read_text())["schema"] == extlib.SCHEMA
    assert extlib.found(bank["out"]) and not extlib.found(bank["tmp"])


def test_gnps_own_mgf(tmp_path):
    """GNPS's MGF: the adduct at the end of NAME, the library in ORGANISM (its NIST-derived records left out), N/A for a
    missing structure."""
    prec = 194.0804 + H
    common = {"PEPMASS": f"{prec:.4f}", "CHARGE": "0", "MSLEVEL": "2", "SOURCE_INSTRUMENT": "LC-ESI-qTof", "IONMODE": "Positive",
              "DATACOLLECTOR": "someone", "INCHI": "N/A", "INCHIAUX": "N/A", "LIBRARYQUALITY": "1"}
    recs = [
        ({**common, "ORGANISM": "GNPS-LIBRARY", "NAME": "Caffeine M+H", "SMILES": CAFFEINE, "SPECTRUMID": "CCMSLIB1"}, _peaks(1, prec)),
        ({**common, "ORGANISM": "GNPS-NIST14-MATCHES", "NAME": "Caffeine M+H", "SMILES": CAFFEINE, "SPECTRUMID": "CCMSLIB2"}, _peaks(2, prec)),
        ({**common, "ORGANISM": "GNPS-LIBRARY", "NAME": "Unknown M+H", "SMILES": "N/A", "SPECTRUMID": "CCMSLIB3"}, _peaks(3, prec)),
        ({**common, "ORGANISM": "GNPS-LIBRARY", "NAME": "Caffeine [M+Na]+", "SMILES": CAFFEINE, "SPECTRUMID": "CCMSLIB4"}, _peaks(4, prec)),
        ({**common, "ORGANISM": "GNPS-LIBRARY", "NAME": "Caffeine", "SMILES": CAFFEINE, "SPECTRUMID": "CCMSLIB5"}, _peaks(5, prec)),
    ]
    path = tmp_path / "ALL_GNPS_NO_PROPOGATED.mgf"
    path.write_text(_mgf(recs))
    assert extlib.library_of(path.name) == "ext-gnps"
    got = extlib.read_file((path, extlib.library_of(path.name)))
    assert got["seen"]["not_public"] == 1 and got["seen"]["no_structure"] == 1
    assert list(got["adduct"]) == ["[M+H]+", "[M+Na]+", ""] and list(got["pol"]) == [1, 1, 1]
    assert extlib.name_adduct({"name": "Quercetin 3-O-glucoside M-H"}) == "M-H"
    assert extlib.name_adduct({"name": "Compound 7"}) is None and extlib.name_adduct({}) is None
    assert extlib.name_adduct({"name": "Menthol"}) is None and extlib.name_adduct({"name": "X 2M+Na"}) == "2M+Na"
    assert extlib.not_public({"comment": "from NIST 20"}) and not extlib.not_public({"organism": "Homo sapiens"})
