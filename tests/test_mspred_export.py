import numpy as np
import pandas as pd
import pytest

h5py = pytest.importorskip("h5py")
from casmi26 import mspred_export as me


def test_conventions():
    assert me.instrument_token("timsTOF") == "QTOF" and me.instrument_token("LC-ESI-QFT") == "Orbitrap"
    assert me.ce_value([10.0, 30.0], "", "eV") == 20.0
    assert me.ce_value([], "NCE 30, 45", "NCE") == 37.5 and me.ce_value([], "", "eV") is None
    assert me.ce_label(20.0) == "20" and me.ce_label(17.5) == "17.5"


def test_export_fold_safe(tmp_path):
    rows = []
    for s in range(30):
        for j in range(7):
            rows.append(dict(ingest_lib=["enveda-180", "gnps", "enveda-np-examples"][s % 3], normalized_smiles="CCO",
                             inchikey=f"IK{s:012d}-XXXX-N", inchikey14=f"IK{s:012d}", molecular_formula="C2H6O",
                             ionization_mode="positive" if j < 6 else "negative", instrument_type="timsTOF",
                             adduct=["[M+H]+", "[M+Na]+", "[2M+H]+"][j % 3], precursor_mz=47.05, ms2_mzs=[10.0, 20.0],
                             ms2_normalized_intensities=[1.0, 0.5], collision_energy_ev=[float(10 * (j % 3 + 1))],
                             collision_energy_orig="10", collision_energy_orig_units="eV"))
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    sp = tmp_path / "splits"; sp.mkdir()
    pd.DataFrame({"inchikey14": ["IK000000000000", "IK000000000003"], "metric_key": ["K0", "K3"],
                  "role": ["gold", "silver"], "fold": [0, 1]}).to_csv(sp / "splitk_eval.csv", index=False)
    pd.DataFrame({"inchikey14": [f"IK{s:012d}" for s in range(30)],
                  "metric_key": ["K0" if s in (0, 6) else f"K{s}" for s in range(30)]}).to_parquet(sp / "splitk_assignment.parquet")
    rep = me.export(tmp_path / "train.parquet", sp, tmp_path / "out" / "enveda", ["enveda-180", "enveda-np-examples"], 3)
    assert rep["structures"] == 20 and rep["spectra"] == 60 and set(rep["adducts"]) == {"[M+H]+", "[M+Na]+"}
    lab = pd.read_csv(tmp_path / "out/enveda/labels.tsv", sep="\t")
    f0 = pd.read_csv(tmp_path / "out/enveda/splits/split_f0.tsv", sep="\t").merge(lab, left_on="name", right_on="spec")
    held = set(f0.loc[f0.split == "test", "inchikey"].str[:14])
    assert held == {"IK000000000000", "IK000000000006"}                        # both InChIKeys of metric key K0
    assert not f0.loc[f0.split != "test", "inchikey"].str[:14].isin(held).any()
    with h5py.File(tmp_path / "out/enveda/spec_files.hdf5") as h:
        t = h[f"{lab.spec[0]}.ms"][0].decode()
    assert "#instrumentation QTOF" in t and ">collision" in t and t.rstrip().endswith("0.5")
