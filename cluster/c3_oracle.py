"""FRIGID's ceiling on class 3: the decoder alone, given the answer's formula and the answer's own Morgan fingerprint
(--keep 1.0), or that fingerprint degraded the way a predicted one is (--keep 0.75: each true bit kept with that
probability and as many wrong bits switched on as were dropped; Tanimoto to the true one = keep / (2 - keep)).
No spectrum and no encoder are used: this measures the decoder, and how good the encoder would have to be.
An upper bound, never a submission: the answers go in.

The generation call is frigid_runner.py's, unchanged (FRIGID-base, the MassSpecGym benchmark settings, the formula
filter, the frozen length model); --max-attempts / --n-required override the benchmark's for the time test.
One JSON line per molecule, flushed when written, so a stopped run keeps what it did and a restart continues:
  molecule_id, formula, preds [[smiles, count, mean similarity to the given fingerprint] x 25], n_gen, n_valid,
  n_match, fp_on, fp_tani (given fingerprint against the true one), s (seconds)
Runs in the FRIGID environment (cluster/c3.sh builds it: fenv, frigid_site, frigid_assets, frigid_safes).
    python c3_oracle.py --assets DIR --mols oracle_mols.tsv --out OUT.jsonl [--keep 0.75] [--limit N] [--deadline UNIX]
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd


def degrade(fp, keep, rng):
    """a predicted-like fingerprint: true bits kept with probability `keep`, as many false bits on as were dropped."""
    if keep >= 1.0:
        return fp.copy()
    on = np.flatnonzero(fp > 0)
    stay = on[rng.random(len(on)) < keep]
    off = np.flatnonzero(fp == 0)
    add = rng.choice(off, size=min(len(on) - len(stay), len(off)), replace=False)
    out = np.zeros_like(fp)
    out[stay] = 1.0
    out[add] = 1.0
    return out


def tanimoto(a, b):
    i = float(np.sum((a > 0) & (b > 0)))
    u = float(np.sum((a > 0) | (b > 0)))
    return i / u if u else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--mols", required=True, help="tsv: molecule_id, formula, smiles (c3.py oracle-in)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--max-attempts", type=int, default=0)
    ap.add_argument("--n-required", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--encoder", default="", help="a MIST checkpoint: the fingerprint is predicted from --spectra instead of taken from the answer")
    ap.add_argument("--spectra", default="", help="parquet of the molecules' spectra (c3.py oracle-spectra)")
    ap.add_argument("--features", default="", help="folder holding frigid_features.py")
    ap.add_argument("--threshold", type=float, default=0.187, help="bits on at this probability (the public runner's value)")
    ap.add_argument("--fp-npz", default="", help="our fingerprint model's logits (engine1-fp-k3/models/queries.npz): its ECFP4 bits are the fingerprint")
    ap.add_argument("--fp-csv", default="", help="the rows of --fp-npz (metric_key or molecule_id)")
    ap.add_argument("--fp-bits", default="", help="fp_bits.npy: which raw bits the model predicts (the first 4096 raw bits are ECFP4)")
    a = ap.parse_args()
    sys.path.insert(0, f"{a.assets}/frigid_src")
    os.environ.setdefault("HF_HUB_CACHE", f"{a.assets}/safes")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import yaml
    from dlm.sampler import Sampler
    from dlm.utils.benchmark_utils import generate_with_formula_filter, load_token_model, normalize_formula
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    t_start = time.time()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = yaml.safe_load(open(f"{a.assets}/frigid_src/spec2mol_benchmark_msg.yaml"))
    gen, fpc, flt = cfg["generation"], cfg["fingerprint"], cfg["formula_filter"]
    n_req = a.n_required or flt["n_required"]
    max_att = a.max_attempts or flt["max_attempts"]
    sampler = Sampler(f"{a.assets}/DLM.ckpt")
    token_model, token_features, is_ngb = load_token_model(f"{a.assets}/token_frozen.joblib")
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=int(fpc["radius"]), fpSize=int(fpc["bits"]))
    enc, groups, dev = None, {}, "cuda" if torch.cuda.is_available() else "cpu"
    if a.encoder:                                   # a real encoder: public MIST on the molecule's own spectra
        sys.path.insert(0, a.features)
        from frigid_features import mist_feature_batch
        from mist.models.checkpoint import load_mist_checkpoint
        enc = load_mist_checkpoint(a.encoder, device=dev)
        enc.eval()
        S = pd.read_parquet(a.spectra)
        S["molecule_id"] = S.molecule_id.astype(str)
        groups = {m: g for m, g in S.groupby("molecule_id", sort=False)}
    own = None
    if a.fp_npz:                                    # our FPNet: the ECFP4 block of its selected bits; the bits it does not predict stay off
        Z = np.load(a.fp_npz)["logits"].astype(np.float32)
        meta = pd.read_csv(a.fp_csv, dtype=str)
        idc = "metric_key" if "metric_key" in meta else "molecule_id"
        sel = np.load(a.fp_bits).astype(np.int64)
        assert Z.shape == (len(meta), len(sel)), f"logits {Z.shape}, rows {len(meta)}, bits {len(sel)}"
        cols = np.flatnonzero(sel < int(fpc["bits"]))
        own = dict(row={k: i for i, k in enumerate(meta[idc].astype(str))}, Z=Z, cols=cols, pos=sel[cols])
        print(json.dumps(dict(event="fpnet", molecules=len(meta), ecfp4_bits_predicted=int(len(cols)), of=int(fpc["bits"]))), flush=True)
    print(json.dumps(dict(event="loaded", seconds=round(time.time() - t_start, 1), keep=a.keep, encoder=a.encoder or "none: the answer's fingerprint", bits=fpc["bits"], radius=fpc["radius"],
                          n_required=n_req, max_attempts=max_att, batch_size=gen["batch_size"],
                          gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")), flush=True)

    T = pd.read_csv(a.mols, sep="\t", dtype=str)
    if a.limit:
        T = T.head(a.limit)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)["molecule_id"] for line in open(a.out) if line.strip()}
    with open(a.out, "a") as fo:
        for r in T.itertuples(index=False):
            m = str(r.molecule_id)
            if m in done:
                continue
            if a.deadline and time.time() > a.deadline:
                print(json.dumps(dict(event="deadline", left=len(T) - len(done))), flush=True)
                break
            t0 = time.time()
            rec = dict(molecule_id=m, keep=a.keep)
            try:
                mol = Chem.MolFromSmiles(str(r.smiles))
                formula = normalize_formula(str(r.formula))
                true = np.zeros(int(fpc["bits"]), np.float32)
                true[list(mfp.GetFingerprint(mol).GetOnBits())] = 1.0
                if own is not None:
                    if m not in own["row"]:
                        raise ValueError("no fingerprint: the model has no logits for this molecule")
                    z = own["Z"][own["row"][m], own["cols"]]
                    fp = np.zeros(int(fpc["bits"]), np.float32)
                    fp[own["pos"]] = (1.0 / (1.0 + np.exp(-z)) >= a.threshold).astype(np.float32)
                    seen = np.zeros_like(true); seen[own["pos"]] = true[own["pos"]]
                    rec.update(ceiling_tani=round(tanimoto(seen, true), 3))       # the truth through the same bits: the best this input can be
                    if not fp.any():
                        raise ValueError("empty predicted fingerprint")
                elif enc is None:
                    fp = degrade(true, a.keep, rng)
                else:
                    g = groups.get(m)
                    batch, report = (None, {"reason": "no_spectra"}) if g is None else \
                        mist_feature_batch(g, formula, molecule_id=m, max_heavy_atoms=10_000, max_subformulae=5_000_000)
                    if batch is None:
                        raise ValueError(f"no fingerprint: {report.get('reason')} {report.get('skipped')}")
                    with torch.inference_mode():
                        probs, _ = enc({k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()})
                    p = probs.float().mean(0).cpu().numpy()
                    fp = (p >= a.threshold).astype(np.float32)
                    rec.update(n_spectra=int(report.get("used_spectra", 0)), p_true=round(float(p[true > 0].mean()), 3))
                    if not fp.any():
                        raise ValueError("empty predicted fingerprint")
                rec.update(fp_on=int(fp.sum()), fp_tani=round(tanimoto(fp, true), 3))       # kept when the generation fails
                ms, sims, n_gen, n_valid, n_match, _, _, _ = generate_with_formula_filter(
                    sampler=sampler, fingerprint_array=fp, target_formula=formula, target_smiles=None,
                    n_required=n_req, max_attempts=max_att, batch_size=gen["batch_size"],
                    softmax_temp=gen["softmax_temp"], randomness=gen["randomness"], fp_bits=fpc["bits"],
                    fp_radius=fpc["radius"], token_model=token_model, token_features=token_features, is_ngboost=is_ngb,
                    sigma_lambda=3.0)
                agg = defaultdict(list)
                for s, v in zip(ms, sims):
                    agg[s].append(v)
                preds = sorted(([s, len(v), float(np.mean(v))] for s, v in agg.items()), key=lambda x: (x[1], x[2]), reverse=True)
                rec.update(formula=formula, preds=preds[:25], n_unique=len(preds), n_gen=n_gen, n_valid=n_valid, n_match=n_match,
                           fp_on=int(fp.sum()), fp_tani=round(tanimoto(fp, true), 3))
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300])
            rec["s"] = round(time.time() - t0, 2)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            done.add(m)
    print(json.dumps(dict(event="end", molecules=len(done), seconds=round(time.time() - t_start, 1))), flush=True)


if __name__ == "__main__":
    main()
