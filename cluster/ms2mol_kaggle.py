"""MS2Mol-style answers for the competition test set, alone (a board probe: the score is what the model solves).

Per molecule: its positive [M+H]+ spectra (else [M+Na]+) merged as the training export merged them
(diffms_export.merge_peaks); candidate formulas found from the precursor m/z and ranked by the learned ranker
(formula_find.rank_formulas); the top NFORM formulas decoded with formula-constrained beam search (ms2mol.decode_jobs),
peaks re-assigned under each formula; candidates ranked by the model's own score (formula weight 0: best offline),
unique by InChIKey first block, top 25. A molecule with no usable spectrum or no candidate gets the single answer "C".

Runs one process per GPU (the molecules split between them), fp16 on the GPU, and keeps to a time budget: molecules
are done in chunks; when the rest would not fit, it drops to fewer formulas and a narrower beam; past the budget the
remaining molecules get "C". Every chunk is written as it finishes, so a late failure keeps what was done.
    python ms2mol_kaggle.py --test test.parquet --sample sample_submission.csv --pkg PKG --out submission.csv
        [--gpus 2] [--budget-h 7] [--smoke 12]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

def molecules(test: pd.DataFrame, adducts=("[M+H]+", "[M+Na]+")):
    """{molecule_id: (adduct, precursor m/z, merged peaks, acquisition)} for every molecule with a usable positive
    spectrum in one of the adducts the model knows (the first of them present, in the model's order);
    acquisition = (instrument class, collision energy) as the training export records them."""
    from diffms_export import merge_peaks, instrument_class, ce_mean, canon_adduct
    out = {}
    test = test.assign(adduct=test.adduct.map(canon_adduct))
    pos = test[test.ionization_mode.astype(str).str.lower().str.startswith("pos") & test.adduct.isin(adducts)]
    for mid, g in pos.groupby("molecule_id", sort=False):
        add = next(x for x in adducts if (g.adduct == x).any())
        g = g[g.adduct == add]
        prec = float(g.precursor_mz.median())
        arr = merge_peaks(zip(g.ms2_mzs, g.ms2_normalized_intensities), prec)
        inst = instrument_class(g.instrument_type.mode().iloc[0]) if "instrument_type" in g and \
            g.instrument_type.notna().any() else "tof"                 # the hidden test is Enveda timsTOF
        ce = ce_mean(g.collision_energy_ev) if "collision_energy_ev" in g else float("nan")
        if arr is not None:
            out[str(mid)] = (add, prec, arr, (inst, ce))
    return out


def run_shard(a):
    import torch
    import ms2mol as mm
    import formula_find as ff
    from src.mist.utils.spectra_utils import get_output_dict
    from rdkit import Chem
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    test = pd.read_parquet(a.test)
    ids = [str(x) for x in pd.read_csv(a.sample, dtype=str).molecule_id]
    if a.smoke:
        ids = ids[:a.smoke]
    k, n = (int(x) for x in a.shard.split("/"))
    ids = ids[k::n]
    model, vocab = mm.load_model(Path(a.pkg) / "model.pt", dev)
    adducts = mm.model_adducts(model) if mm.uses_meta(model) else ["[M+H]+", "[M+Na]+"]
    mols = molecules(test[test.molecule_id.astype(str).isin(set(ids))], adducts)
    exclude = set()
    if a.exclude_keys:                                   # provenance probe: no training-set structure in the answers
        exclude = set(Path(a.exclude_keys).read_text().split())
        from rdkit.Chem.MolStandardize import rdMolStandardize
        taut = rdMolStandardize.TautomerEnumerator()
    frag = None
    if a.frag_weight:
        from casmi26.fragments import explained_weighted, fragment_masses
        frag = lambda smi, arr, prec: explained_weighted(fragment_masses(smi), arr[arr[:, 0] < prec - 0.5, 0],
                                                         arr[arr[:, 0] < prec - 0.5, 1], +1, tol=0.01)
    ranker = {kk: np.asarray(v) for kk, v in json.loads((Path(a.pkg) / "formula_ranker.json").read_text()).items()}
    budget = a.budget_h * 3600
    part = Path(f"{a.out}.part{k}")
    answers, nform, beam = {}, a.nform, a.beam
    todo = [m for m in ids if m in mols]
    use_meta = mm.uses_meta(model)
    print(f"SHARD {k}/{n}: {len(ids)} molecules, {len(todo)} with a usable spectrum, device {dev}, "
          f"acquisition tokens {use_meta}, adducts {adducts}, excluded keys {len(exclude)}, "
          f"fragment weight {a.frag_weight}, fingerprint weight {a.fp_weight}", flush=True)
    done_t, done_n = 0.0, 0
    for st in range(0, len(todo), a.chunk):
        chunk = todo[st:st + a.chunk]
        el = time.time() - t0
        left = len(todo) - st
        if el > budget:
            print(f"SHARD {k}: budget reached, {left} molecules get no answer", flush=True)
            break
        if done_n and (done_t / done_n) * left > (budget - el) and nform > 2:
            nform, beam = 2, 10                     # the rest would not fit: fewer formulas, a narrower beam
            print(f"SHARD {k}: switching to {nform} formulas, beam {beam}", flush=True)
        tc = time.time()
        jobs = []
        for mid in chunk:
            add, prec, arr, (inst, ce) = mols[mid]
            meta = mm.meta_vec(add, inst, "enveda", ce, adducts) if use_meta else None
            res = ff.rank_formulas(prec, add, arr[:, 0], arr[:, 1], model=ranker)[:nform]
            for rank, (sc, form, err, expl) in enumerate(res, 1):
                sub = get_output_dict(mid, arr, form, "ppm", 15.0, mm.MIST_ION.get(add, add))
                jobs.append((mid, form, rank, 0.0, torch.from_numpy(mm.peak_tokens(sub, mm.formula_vec(form), meta))))
        found = mm.decode_jobs(model, vocab, jobs, beam=beam, batch=a.batch, dev=dev, amp=a.amp, log_every=0)
        sims = mm.fp_sims(model, found, mm.fp_probs(model, jobs, dev=dev)) if a.fp_weight else {}
        for mid in chunk:
            best = {}                                     # one candidate per key: its best (rescored) beam score
            for score, smi, frank, _ in found.get(mid, []):
                score = score + a.fp_weight * sims.get((mid, smi), 0.0)
                kk = mm.ik14(smi)
                if kk and (kk not in best or score > best[kk][0]):
                    best[kk] = (score, smi)
            if exclude:
                def known(kk, smi):
                    if kk in exclude:
                        return True
                    try:
                        k2 = Chem.MolToInchiKey(taut.Canonicalize(Chem.MolFromSmiles(smi)))[:14]
                    except Exception:
                        k2 = None
                    return k2 in exclude
                best = {kk: v for kk, v in best.items() if not known(kk, v[1])}
            if frag is not None:
                _, prec, arr, _ = mols[mid]
                best = {kk: (s + a.frag_weight * frag(smi, arr, prec), smi) for kk, (s, smi) in best.items()}
            ranked = sorted(best.values(), key=lambda v: -v[0])[:25]
            if ranked:
                answers[mid] = ";".join(Chem.MolToSmiles(Chem.MolFromSmiles(smi)) for _, smi in ranked)
        done_t += time.time() - tc; done_n += len(chunk)
        pd.DataFrame({"molecule_id": list(answers), "smiles": list(answers.values())}).to_csv(part, index=False)
        print(f"SHARD {k}: {done_n}/{len(todo)} molecules, {time.time() - t0:.0f} s, "
              f"{done_t / done_n:.1f} s each", flush=True)
    pd.DataFrame({"molecule_id": list(answers), "smiles": list(answers.values())}).to_csv(part, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--sample", required=True)
    ap.add_argument("--pkg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--budget-h", type=float, default=7.0)
    ap.add_argument("--nform", type=int, default=5); ap.add_argument("--beam", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--amp", default="fp16"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--exclude-keys", default="", help="file of InChIKey first blocks never to answer (training set)")
    ap.add_argument("--frag-weight", type=float, default=0.0, help="rank by beam score + w x fragment explanation")
    ap.add_argument("--fp-weight", type=float, default=0.0,
                    help="rank by beam score + w x similarity to the fingerprint head's prediction (m4 models)")
    a = ap.parse_args()
    if a.shard:
        return run_shard(a)
    n = max(a.gpus, 1)
    procs = []
    for k in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)) if a.gpus > 0 else dict(os.environ)
        cmd = [sys.executable, __file__, "--shard", f"{k}/{n}"] + [x for x in sys.argv[1:]]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    ids = [str(x) for x in pd.read_csv(a.sample, dtype=str).molecule_id]
    ans = {}
    for k in range(n):
        p = Path(f"{a.out}.part{k}")
        if p.is_file():
            ans.update(dict(pd.read_csv(p, dtype=str, keep_default_na=False).values))
    sub = pd.DataFrame({"molecule_id": ids, "smiles": [ans.get(m) or "C" for m in ids]})
    for s in sub.smiles:                                 # the competition's format: 1 to 25 distinct answers
        c = s.split(";")
        assert 1 <= len(c) <= 25 and len(c) == len(set(c)), s[:200]
    sub.to_csv(a.out, index=False)
    print("MS2MOL", json.dumps(dict(molecules=len(ids), answered=int(sum(m in ans for m in ids)),
                                    shard_exit_codes=codes)), flush=True)


if __name__ == "__main__":
    main()
