"""Public trained MIST + FRIGID inference on estimated formulae, never answer SMILES."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


MIST_SHA256 = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"
SPEC_COLS = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
             "adduct", "ionization_mode", "instrument_type"]


def log(event, **values):
    print("FRIGID_PUBLIC", json.dumps(dict(event=event, **values), default=str), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_assets(assets):
    assets = Path(assets).resolve()
    manifest = json.loads((assets / "frigid_public_manifest.json").read_text())
    if manifest.get("kind") != "trained-public":
        raise ValueError("Expected a trained-public manifest; demo weights are not accepted")
    for name in ("DLM.ckpt", "mist_canopus_aug.ckpt"):
        expected = manifest["files"][name]["sha256"]
        actual = sha256(assets / name)
        if actual != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
        if name == "mist_canopus_aug.ckpt" and actual != MIST_SHA256 and not manifest.get("inference", {}).get("custom_encoder"):
            raise ValueError("MIST checkpoint differs from the official CANOPUS augmented release")
    return assets, manifest


def load_models(assets):
    import torch
    sys.path.insert(0, str(assets / "frigid_src"))
    from mist.models.checkpoint import load_mist_checkpoint
    from dlm import sampler as sampler_module

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # The release is trusted and checksummed. Never silently accept partial weights.
    def strict_load(path, map_location, **kwargs):
        return sampler_module.DLM.load_from_checkpoint(
            path, map_location=map_location, strict=True, weights_only=False, **kwargs)
    sampler_module._load_checkpoint_with_fallback = strict_load
    encoder = load_mist_checkpoint(assets / "mist_canopus_aug.ckpt", device=dev)
    sampler = sampler_module.Sampler(str(assets / "DLM.ckpt"))
    model = sampler.model
    if not model.use_formula_conditioning or not model.use_fingerprint_conditioning:
        raise ValueError("The decoder must support both formula and fingerprint conditioning")
    if sampler.fingerprint_bits != 4096:
        raise ValueError("Expected the official Morgan4096 decoder")
    print("FRIGID_PUBLIC_MODELS_LOADED", json.dumps(dict(
        device=dev, mist_parameters=sum(p.numel() for p in encoder.parameters()),
        decoder_parameters=sum(p.numel() for p in model.parameters()),
        bits=sampler.fingerprint_bits, dataset=getattr(encoder, "dataset_name", None))), flush=True)
    return encoder, sampler, dev


def rank_generated(samples, formula, predicted_bits):
    """Keep only valid, formula-matched identities, ranked against the predicted FP."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    reference = DataStructs.ExplicitBitVect(4096)
    for bit in predicted_bits.nonzero()[0]:
        reference.SetBit(int(bit))
    rows = {}
    valid = 0
    for smi in samples:
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid += 1
        if mol.GetNumHeavyAtoms() > 30 or rdMolDescriptors.CalcMolFormula(mol) != formula:
            continue
        key = Chem.MolToInchiKey(mol)[:14]
        if not key:
            continue
        if key not in rows:
            rows[key] = [Chem.MolToSmiles(mol), 0,
                         float(DataStructs.TanimotoSimilarity(reference, gen.GetFingerprint(mol)))]
        rows[key][1] += 1
    return sorted(rows.values(), key=lambda r: (-r[2], -r[1], r[0])), valid


def generate(sampler, bits, formula, *, attempts, batch_size, deadline, minimum=10):
    import torch
    collected = []
    preds, valid, generated = [], 0, 0
    with torch.inference_mode():
        while generated < attempts and time.time() < deadline:
            size = min(batch_size, attempts - generated)
            samples = sampler.unified_conditioned_generation(
                formula=formula, fingerprint=bits, num_samples=size,
                softmax_temp=1.0, randomness=10.0, min_add_len=2)
            # Upstream drops failed/empty SAFE decodes before returning SMILES.
            # Count requested attempts, not the shorter decoded list, or an
            # ordinary invalid generation would fail (or retry without a bound).
            if not isinstance(samples, list) or len(samples) > size:
                raise RuntimeError("Decoder returned an invalid decoded-sample collection")
            generated += size
            collected.extend(samples)
            preds, valid = rank_generated(collected, formula, bits)
            if len(preds) >= minimum:
                break
    return preds, dict(generated=generated, decoded=len(collected), valid=valid, unique_formula_matches=len(preds))


def validate_models(encoder, sampler, dev, deadline):
    """Native smoke test uses a public synthetic example, not competition answers."""
    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from frigid_features import mist_feature_batch
    # Caffeine: valid elemental fragment peaks, no benchmark labels or cache.
    formula = "C8H10N4O2"
    group = pd.DataFrame([dict(molecule_id="smoke-caffeine", precursor_mz=195.08765,
                              ms2_mzs=np.array([195.08765, 138.06619, 110.07127]),
                              ms2_normalized_intensities=np.array([0.3, 1.0, 0.6]),
                              adduct="[M+H]+", ionization_mode="positive", instrument_type="Orbitrap")])
    batch, report = mist_feature_batch(group, formula)
    if batch is None:
        raise RuntimeError(f"MIST feature smoke failed: {report}")
    with torch.inference_mode():
        probs, _ = encoder({k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()})
    if probs.shape[-1] != 4096 or not torch.isfinite(probs).all():
        raise RuntimeError("MIST did not return finite Morgan4096 probabilities")
    log("mist_smoke", features=report, minimum=float(probs.min()), maximum=float(probs.max()))
    mol = Chem.MolFromSmiles("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprint(mol)
    bits = np.zeros(4096, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, bits)
    preds, stats = generate(sampler, bits, formula, attempts=32, batch_size=4,
                            deadline=deadline, minimum=1)
    log("decoder_smoke", **stats, predictions=preds[:3])
    if not stats["valid"]:
        raise RuntimeError("The public decoder generated no valid structures in the smoke test")


def run(a):
    import numpy as np
    import pandas as pd
    import torch
    from frigid_features import mist_feature_batch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    assets, manifest = verify_assets(a.assets)
    encoder, sampler, dev = load_models(assets)
    threshold = float(manifest.get("inference", {}).get("threshold", 0.187))   # the encoder's own calibration
    log("encoder", threshold=threshold, custom=bool(manifest.get("inference", {}).get("custom_encoder")))
    if a.validate_assets:
        validate_models(encoder, sampler, dev, a.deadline)
        return
    if not all((a.test, a.formulas, a.out)):
        raise ValueError("--test, --formulas and --out are required for inference")
    formulas = pd.read_csv(a.formulas, sep="\t", dtype=str, keep_default_na=False)
    if formulas.molecule_id.duplicated().any():
        raise ValueError("Each molecule must have one estimated neutral formula")
    test = pd.read_parquet(a.test, columns=SPEC_COLS)
    test["molecule_id"] = test.molecule_id.astype(str)
    groups = {mid: g for mid, g in test.groupby("molecule_id", sort=False)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    complete = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                complete.add(str(json.loads(line)["molecule_id"]))
    stats = Counter()
    with out.open("a", buffering=1) as stream:
        for row in formulas.itertuples(index=False):
            mid, formula = str(row.molecule_id), row.formula
            if mid in complete:
                continue
            if time.time() >= a.deadline:
                stats["out_of_time"] += 1
                break
            if a.max_molecules is not None and stats["attempted"] >= a.max_molecules:
                break
            stats["attempted"] += 1
            g = groups.get(mid)
            if g is None:
                batch, report = None, {"reason": "no_spectra"}
            else:
                batch, report = mist_feature_batch(g, formula, molecule_id=mid)
            result = dict(molecule_id=mid, formula=formula, formula_source="pipeline_rank1",
                          status="skipped", features=report, preds=[])
            if batch is not None:
                with torch.inference_mode():
                    probs, _ = encoder({k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()})
                    probs = probs.mean(0)
                if probs.numel() != 4096 or not torch.isfinite(probs).all():
                    raise RuntimeError(f"Invalid MIST probabilities for molecule {mid}")
                bits = (probs.cpu().numpy() >= threshold).astype(np.float32)
                if not bits.any():
                    raise RuntimeError(f"MIST predicted an empty fingerprint for molecule {mid}")
                preds, counts = generate(sampler, bits, formula, attempts=a.samples,
                                          batch_size=a.batch_size, deadline=a.deadline)
                result.update(status="ok", preds=preds, active_bits=int(bits.sum()), **counts)
                stats["processed"] += 1; stats["valid"] += counts["valid"]
                stats["formula_matches"] += len(preds)
                stats["with_predictions"] += bool(preds)
            else:
                stats["skipped"] += 1
            stream.write(json.dumps(result, default=str) + "\n")
            log("molecule", molecule_id=mid, status=result["status"],
                predictions=len(result["preds"]), stats=dict(stats))
    log("done", **dict(stats), checkpoint_sources=manifest.get("sources"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True)
    p.add_argument("--test"); p.add_argument("--formulas"); p.add_argument("--out")
    p.add_argument("--deadline", type=float, default=time.time() + 3600)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-molecules", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--validate-assets", action="store_true")
    a = p.parse_args()
    if a.samples < 1 or a.batch_size < 1:
        p.error("sample and batch counts must be positive")
    run(a)


if __name__ == "__main__":
    main()
