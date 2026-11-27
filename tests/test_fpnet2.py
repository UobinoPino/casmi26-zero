"""FPNet-2 end to end on a tiny synthetic pool, with Ahmed's casmi package (skipped when its code is
not present: experiments/kaggle/code/... or CASMI_V3CODE)."""

import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi26 import fpnet2

V3 = Path(os.environ.get("CASMI_V3CODE", "experiments/kaggle/code/ahmedberatozer/casmi26-v3-models/code"))
pytestmark = pytest.mark.skipif(not (V3 / "casmi" / "fpnet.py").exists(), reason="Ahmed's v3 code not present")

SMILES = ["CCO", "COC", "CCCO", "CC(C)O", "CCOC", "OCC(=O)O", "COC(=O)C", "CC(=O)OC", "c1ccccc1O", "Cc1ccccc1",
          "c1ccc(cc1)C(=O)O", "COc1ccccc1", "Oc1ccccc1O", "Oc1cccc(O)c1", "Oc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O",
          "OCC1OC(O)C(O)C(O)C1O", "OC1COC(O)C(O)C1O", "CC(C)=CCO", "CCN", "CNC", "NCCO", "OC(=O)CCC(=O)O",
          "OC(=O)C=CC(=O)O", "c1ccc2[nH]ccc2c1", "O=c1ccc2ccccc2o1", "CC(C)CC(=O)O", "CCCCC(=O)O", "OCCCCO", "CCOCCO"]
EXTRA = ["OCC(O)CO", "CC(O)CO", "COCCO", "C(CO)O", "OCOC", "CCCCO", "CCC(C)O", "CC(C)CO", "OC(C)(C)C", "CCOCC"]


def _world(tmp: Path, code_dir: Path):
    sys.path.insert(0, str(code_dir))
    from casmi import build, chem
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    rng = np.random.default_rng(0)
    pool = tmp / "pool"
    pool.mkdir()
    rows = []
    for s in SMILES:
        m = Chem.MolFromSmiles(s)
        rows.append({"key": chem.score_key(s), "smiles": s, "mass": Descriptors.ExactMolWt(m),
                     "formula": rdMolDescriptors.CalcMolFormula(m), "np_likeness": float(rng.normal()),
                     "inchikey14": Chem.MolToInchiKey(m)[:14]})
    pm = pd.DataFrame(rows).sort_values("mass").reset_index(drop=True)
    bits = np.sort(rng.choice(chem.FP_RAW_BITS, 256, replace=False)).astype(np.int64)
    np.save(pool / "fp_bits.npy", bits)
    np.save(pool / "pool_fp.npy", np.stack([np.packbits(chem.raw_fingerprint(s)[bits]) for s in pm.smiles]))
    pm.drop(columns=["inchikey14"]).to_parquet(pool / "pool_meta.parquet")
    st = pm[["inchikey14", "key", "smiles"]].copy()
    st["sid"] = np.arange(len(st))
    st.to_parquet(pool / "train_structs.parquet")
    # spectra: each structure in three libraries, both polarities
    spec = []
    for sid, (ik, s, mass) in enumerate(zip(st.inchikey14, st.smiles, pm.mass)):
        for lib in ("enveda-180", "gnps", "enveda-np-examples"):
            for mode, ad, d in (("positive", "[M+H]+", 1.007276), ("negative", "[M-H]-", -1.007276)):
                for _ in range(2):
                    n = int(rng.integers(5, 30))
                    mz = np.sort(rng.uniform(20, mass, n)).astype(np.float32)
                    spec.append({"inchikey14": ik, "ingest_lib": lib, "instrument_type": "timsTOF" if lib.startswith("enveda") else "Orbitrap",
                                 "adduct": ad, "ionization_mode": mode, "precursor_mz": mass + d, "precursor_error_ppm": 1.0,
                                 "collision_energy_ev": [20.0, 40.0], "collision_energy_orig_units": "eV",
                                 "base_peak_intensity": 1e4, "num_peaks": n, "ms2_mzs": mz,
                                 "ms2_normalized_intensities": rng.uniform(0.01, 1, n).astype(np.float32)})
    t = pa.Table.from_pylist(spec)
    pq.write_table(t, tmp / "train.parquet", row_group_size=64)
    # PubChem tier: the pool plus isomers, sorted by mass
    tier = sorted({*SMILES, *EXTRA}, key=lambda s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)))
    pc = tmp / "pc"
    pc.mkdir()
    buf = b"".join(s.encode() for s in tier)
    off = np.cumsum([0] + [len(s) for s in tier]).astype(np.int64)
    np.save(pc / "pc_mass.npy", np.array([Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in tier]))
    np.save(pc / "pc_off.npy", off)
    np.save(pc / "pc_smiles.npy", np.frombuffer(buf, np.uint8))
    # splits: 4 gold, 4 silver evaluation molecules (fold 0..4), the rest train
    sp = tmp / "splits"
    sp.mkdir()
    ev = st.iloc[[1, 5, 9, 13, 3, 7, 11, 15]].copy()
    ev["metric_key"] = ev.key
    ev["role"] = ["gold"] * 4 + ["silver"] * 4
    ev["fold"] = [zlib.crc32(k.encode()) % 5 for k in ev.key]
    ev.loc[ev.index[-1], "fold"] = -1                                  # one sealed holdout molecule
    ev[["inchikey14", "metric_key", "role", "fold"]].to_csv(sp / "splitk_eval.csv", index=False)
    asg = pd.DataFrame({"inchikey14": st.inchikey14, "metric_key": st.key, "role": "train",
                        "fold": [zlib.crc32(k.encode()) % 5 for k in st.key]})
    f_ev = dict(zip(ev.metric_key, ev.fold))
    asg["fold"] = [f_ev.get(k, f) for k, f in zip(asg.metric_key, asg.fold)]
    asg.to_parquet(sp / "splitk_assignment.parquet")
    # a tiny reference checkpoint with the original architecture
    from casmi import fpnet_base

    ref = fpnet_base.FPNet(len(bits), d=32, layers=1, heads=2)
    fpnet_base.save_ckpt(str(tmp / "ref.pt"), ref, 0)
    del build
    return pool, pc, sp


def test_every_variant_trains_saves_and_loads_in_the_channel(tmp_path):
    code_dir = fpnet2.code(V3, tmp_path / "code")
    assert (code_dir / "casmi" / "fpnet_base.py").exists() and "FPNet-2" in (code_dir / "casmi" / "fpnet.py").read_text()
    pool, pc, sp = _world(tmp_path, code_dir)
    data = tmp_path / "data"
    r = fpnet2.prepare(data, code_dir, pool, pc, sp, procs=2, bank_n=4, bench_n=20)
    assert r["bench"]["molecules"] == 8 and r["bank"]["with_decoys"] > 0
    off = np.load(data / "bench_off.npy")
    assert len(off) == 9 and (np.diff(off) >= 1).all()
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    p = subprocess.run([sys.executable, "-m", "casmi26.fpnet2", "cache", "--code", str(code_dir), "--pool", str(pool),
                        "--train", str(tmp_path / "train.parquet"), "--shared", str(tmp_path / "shared")],
                       capture_output=True, text=True, env=env, check=False, timeout=600)
    assert p.returncode == 0 and (tmp_path / "shared" / "spec_meta.parquet").exists(), p.stderr[-2000:]
    common = ["--code", str(code_dir), "--pool", str(pool), "--train", str(tmp_path / "train.parquet"), "--splits", str(sp),
              "--assignment", str(sp / "splitk_assignment.parquet"), "--shared", str(tmp_path / "shared"),
              "--data", str(data), "--ref", str(tmp_path / "ref.pt"), "--minutes", "0.08", "--batch", "16",
              "--workers", "1", "--eval-every", "0.02"]
    for v in ("base", "dec", "aug", "meta", "wt", "rare", "aux", "sel.0"):
        out = tmp_path / "models" / f"{v}.pt"
        p = subprocess.run([sys.executable, "-m", "casmi26.fpnet2", "train", *common, "--variant", v,
                            "--work", str(tmp_path / f"w-{v}"), "--out", str(out)],
                           capture_output=True, text=True, env=env, check=False, timeout=600)
        assert p.returncode == 0, (v, p.stdout[-2000:], p.stderr[-3000:])
        res = json.loads(out.with_suffix(".json").read_text())
        assert res["steps"] > 0 and "silver" in res["bench"] and "gold" in res["bench"], (v, res)
    base = json.loads((tmp_path / "models" / "base.json").read_text())
    # the calibrated model, folded into its last layer, scores as the calibration does
    assert base["cal_bench_folded"]["silver"]["mrr25"] == pytest.approx(base["cal_bench"]["silver"]["mrr25"], abs=1e-3)
    # every checkpoint loads through the channel's entry point (ModelBank of casmi.fpnet = our override)
    probe = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); from casmi import fpnet; "
             "b = fpnet.ModelBank(sys.argv[2:], device='cpu'); "
             "it = dict(mz=np.array([50., 80.], np.float32), it=np.array([1., .5], np.float32), prec=120., adduct_ix=0, "
             "ce=20., ce_known=1., n_merged=1, mode=1.); print(b.logits([it]).shape)")
    ckpts = [str(p) for p in sorted((tmp_path / "models").glob("*.pt"))]
    p = subprocess.run([sys.executable, "-c", probe, str(code_dir), *ckpts], capture_output=True, text=True, check=False)
    assert p.returncode == 0 and "(1, 256)" in p.stdout, p.stderr[-2000:]
    meta = __import__("torch").load(tmp_path / "models" / "meta.pt", weights_only=False)
    assert meta["ext"]["n_instr"] == 6 and meta["ext"]["ecm"]
    pkg = fpnet2.package("sel", ckpts[:2], code_dir, tmp_path / "pkg")
    assert (pkg / "code/casmi/fpnet_base.py").exists() and (pkg / "fpnet_1.pt").exists()
    from casmi26.fpnet2 import summary

    t = summary(tmp_path / "models" / "..")
    assert {"base", "cal", "dec", "sel.0"} <= set(t.model) and "silver_vs_base" in t


def test_splitk_fold_model_never_sees_its_fold_the_holdout_or_its_validation(tmp_path):
    code_dir = fpnet2.code(V3, tmp_path / "code")
    pool, pc, sp = _world(tmp_path, code_dir)
    data = tmp_path / "data"
    fpnet2.prepare(data, code_dir, pool, pc, sp, procs=2, bank_n=4, bench_n=20)
    meta = pd.read_csv(data / "bench_meta.csv")
    assert (meta.fold == -1).sum() == 1                       # prepared, but outside every default bench
    ev = pd.read_csv(sp / "splitk_eval.csv")
    k = int(ev.fold[ev.fold >= 0].value_counts().index[0])   # a fold with evaluation molecules
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    common = ["--code", str(code_dir), "--pool", str(pool), "--train", str(tmp_path / "train.parquet"), "--splits", str(sp),
              "--assignment", str(sp / "splitk_assignment.parquet"), "--shared", str(tmp_path / "shared"),
              "--data", str(data), "--ref", str(tmp_path / "ref.pt"), "--batch", "16", "--workers", "1"]
    outs = []
    for fold in (k, -1):
        out = tmp_path / "m" / f"fold{fold}.pt"
        p = subprocess.run([sys.executable, "-m", "casmi26.fpnet2", "train", *common, "--variant", "dec", "--splitk-fold", str(fold),
                            "--minutes", "0.06", "--eval-every", "0.02", "--work", str(tmp_path / f"w{fold}"), "--out", str(out)],
                           capture_output=True, text=True, env={**env, "CASMI_CPU_SLICE": "0/2"}, check=False, timeout=600)
        assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-3000:])
        outs.append(out)
        res = json.loads(out.with_suffix(".json").read_text())
        v = (k + 1) % 5 if fold >= 0 else 0
        assert res["splitk"]["fold"] == fold and res["splitk"]["val_fold"] == v and res["curve"]
        # held out of training: fold k (if any), the holdout, and the validation fold's evaluation molecules
        asg = pd.read_parquet(sp / "splitk_assignment.parquet")
        st = pd.read_parquet(pool / "train_structs.parquet")
        held_keys = set(asg.metric_key[(asg.fold == -1) | (asg.fold == fold)]) | set(ev.metric_key[ev.fold.isin([v, -1])])
        must = set(st.sid[st.inchikey14.isin(set(asg.inchikey14[asg.metric_key.isin(held_keys)]))])
        held = set(pd.read_parquet(tmp_path / f"w{fold}" / "work" / "split.parquet").sid)
        assert must <= held, must - held
        if fold >= 0:
            assert "oof" in res and (tmp_path / "m" / f"fold{fold}.oof.npz").exists()
            oof = pd.read_csv(tmp_path / "m" / f"fold{fold}.oof.csv")
            assert set(oof.fold) == {fold} and len(oof) == (meta.fold == fold).sum()
        else:
            assert "oof" not in res
    p = subprocess.run([sys.executable, "-m", "casmi26.fpnet2", "predict", *common, "--work", str(tmp_path / "wp"),
                        "--out", str(tmp_path / "holdout"), "--folds", "-1", "--models", *map(str, outs)],
                       capture_output=True, text=True, env=env, check=False, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    h = pd.read_csv(tmp_path / "holdout.csv")
    assert list(h.fold) == [-1] and np.load(tmp_path / "holdout.npz")["logits"].shape == (1, 256)
