"""scripts/c3_reach.py on a seven-flavonoid world, with the public engine's own code.

Needs the downloaded engine (experiments/kaggle/casmi26-v4b-models, or CASMI_ENGINE_DIR) and numba; skipped without.
Isorhamnetin is quercetin + one O-methylation and quercetin is in the library: the engine's generator reaches it.
Tilianin is acacetin + a hexose, but acacetin is only a pool (database) entry, and the library's analogs are three
reactions away from it (the generator does two): a pool parent reaches it, the engine's generator does not."""

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("CASMI_ENGINE_DIR", ROOT / "experiments/kaggle/casmi26-v4b-models"))
pytestmark = pytest.mark.skipif(not (ENGINE / "code/casmi/derive.py").exists(), reason="the public engine is not downloaded")

TRAIN = {  # name: SMILES; the first four have library spectra, the last two are the natural products asked for
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "kaempferol": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "luteolin": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "isorhamnetin": "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",
    "tilianin": "COc1ccc(-c2cc(=O)c3c(O)cc(OC4OC(CO)C(O)C(O)C4O)cc3o2)cc1",
}
POOL_ONLY = {"acacetin": "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1", "apigenin": "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
             "tamarixetin": "COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1O"}  # fmt: skip
PEAKS = {"quercetin": [153.018, 137.023, 121.028, 229.049, 257.044, 285.039, 165.018],
         "luteolin": [153.018, 135.044, 117.033, 241.049, 269.044, 161.023, 179.034],
         "kaempferol": [153.018, 121.028, 213.054, 241.049, 165.018, 107.049, 185.060],
         "caffeine": [138.066, 110.071, 83.060, 69.045, 56.050, 42.034, 123.043]}  # fmt: skip


def world(tmp: Path, chem) -> tuple[Path, Path]:
    """train.parquet and the pool files, as the engine's datasets hold them."""
    bits = np.arange(2048)
    names = list(TRAIN)
    rec = {n: (chem.mol_props(s), chem.score_key(s), chem.raw_key(s)) for n, s in {**TRAIN, **POOL_ONLY}.items()}
    mass = {n: rec[n][0][1] for n in rec}
    structs = pd.DataFrame({"inchikey14": [rec[n][2] for n in names], "smiles": [TRAIN[n] for n in names],
                            "mass": [mass[n] for n in names], "key": [rec[n][1] for n in names], "sid": range(len(names))})  # fmt: skip
    fp = {n: np.packbits(chem.raw_fingerprint(s)[bits]) for n, s in {**TRAIN, **POOL_ONLY}.items()}
    pool, data = tmp / "pool", tmp / "data"
    pool.mkdir()
    data.mkdir()
    structs.to_parquet(pool / "train_structs.parquet")
    np.save(pool / "train_fp_sel.npy", np.stack([fp[n] for n in names]))
    np.save(pool / "fp_bits.npy", bits.astype(np.int32))
    every = sorted(rec, key=lambda n: mass[n])
    pd.DataFrame({"key": [rec[n][1] for n in every], "smiles": [{**TRAIN, **POOL_ONLY}[n] for n in every],
                  "mass": [mass[n] for n in every], "train_sid": [names.index(n) if n in names else -1 for n in every]}
                 ).to_parquet(pool / "pool_meta.parquet")  # fmt: skip
    np.save(pool / "pool_fp.npy", np.stack([fp[n] for n in every]))

    def row(name, lib, peaks):
        return {"inchikey14": rec[name][2], "ingest_lib": lib, "instrument_type": "timsTOF", "adduct": "[M+H]+",
                "ionization_mode": "positive", "precursor_mz": mass[name] + 1.007276, "precursor_error_ppm": 0.0,
                "collision_energy_ev": [30.0], "collision_energy_orig_units": "eV", "base_peak_intensity": 5000.0,
                "num_peaks": len(peaks), "ms2_mzs": sorted(peaks), "ms2_normalized_intensities": [1.0 - 0.1 * i for i in range(len(peaks))]}  # fmt: skip

    methyl = 14.01565
    rows = [row(n, "gnps", p) for n, p in PEAKS.items()]
    # the query spectra: the parent's fragments, the ones that carry the new methyl group shifted by it
    rows.append(row("isorhamnetin", "enveda-np-examples", PEAKS["quercetin"][:4] + [m + methyl for m in PEAKS["quercetin"][4:]]))
    rows.append(row("tilianin", "enveda-np-examples", PEAKS["luteolin"][:4] + [m + 160.0736 for m in PEAKS["luteolin"][4:]]))
    pd.DataFrame(rows).to_parquet(data / "train.parquet")
    return pool, data


def test_reach_of_the_generator_and_of_pool_parents(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numba")
    monkeypatch.setattr(sys, "path", [str(ROOT / "scripts"), *sys.path])
    before = set(sys.modules)
    try:
        reach = importlib.import_module("c3_reach")
        reach.init_worker(str(ENGINE / "code"))
        from casmi import chem

        pool, data = world(tmp_path, chem)
        out = tmp_path / "out"
        reach.main(["--engine", str(ENGINE), "--pool", str(pool), "--data", str(data), "--out", str(out),
                    "--silver", str(tmp_path / "none.txt"), "--n", "10", "--procs", "2"])  # fmt: skip
    finally:
        for mod in set(sys.modules) - before:
            if mod.split(".")[0] in ("casmi", "derive6", "c3_reach"):
                del sys.modules[mod]
    rows = [json.loads(ln) for ln in (out / "reach.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and {r["scen"] for r in rows} == {"C3", "C3h"} and {r["set"] for r in rows} == {"gold"}
    key = {n: r for r in rows if r["scen"] == "C3" for n in ("isorhamnetin", "tilianin")
           if abs(r["target"] - {"isorhamnetin": 316.0583, "tilianin": 446.1213}[n]) < 0.01}  # fmt: skip
    iso, gen = key["isorhamnetin"], key["tilianin"]
    assert iso["top_sim"] >= 0.3 and iso["reach"]["engine"] > 0  # quercetin, O-methylated: the engine's own generator
    assert iso["generated"]["engine"] >= iso["reach"]["engine"] and iso["reach"]["any analog parent (no limits)"] == 1
    assert gen["reach"]["engine"] == 0 and gen["reach"]["any analog parent (no limits)"] == 0  # three reactions from luteolin
    assert gen["reach"]["10 pool parents"] > 0 and gen["reach"]["any pool parent (no limits)"] == 1  # one from acacetin
    summary = json.loads((out / "summary.json").read_text())["gold C3"]
    assert summary["molecules"] == 2 and summary["reach"]["engine"] == 0.5
    assert summary["reach"]["engine + 20 pool parents"] == 1.0
    assert "gold C3: 2 molecules" in capsys.readouterr().out
    # the caps are the engine's: a product beyond "products in all" is not generated
    parents, products = [("p", 1.0, 0.9)], [["a", "b", "c"]]
    keyed = {"a": ("ka", 10.0), "b": ("kb", 10.0), "c": ("kc", 10.0)}
    assert reach.simulate(parents, products, keyed, [], "kc", 10.0, 0.01, 6, 0.3, 60, 150) == (3, 3)
    assert reach.simulate(parents, products, keyed, [], "kc", 10.0, 0.01, 6, 0.3, 60, 2) == (0, 2)
    assert reach.simulate(parents, products, keyed, [], "kc", 10.0, 0.01, 6, 0.3, 2, 150) == (0, 2)
    assert reach.simulate(parents, products, keyed, ["kb"], "kc", 10.0, 0.01, 6, 0.3, 60, 150) == (2, 2)  # a candidate is not generated
    assert reach.simulate(parents, products, keyed, [], "kc", 10.0, 0.01, 6, 0.95, 60, 150) == (0, 0)  # the parent is too dissimilar
