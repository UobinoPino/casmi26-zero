"""Retrain the PubChem channel's fingerprint models (Ahmed's FPNet, casmi26-v3-models) without the
evaluation molecules, so offline class-2 scores stop reading spectra the models were trained on.

Ahmed's dataset ships the model (casmi/fpnet.py) and the data access (casmi/traindata.py: spectra,
structure groups, hard negatives inside the +-10 ppm pool window) but not the training loop; this
module is that loop, around his components:
  * every training spectrum except those of the structures in --exclude (all splitK evaluation
    molecules: gold and silver, holdout included) goes in; Data's own "held out" fold carries them;
  * loss = softmax cross-entropy of f.z over the true structure and K=63 pool-window decoys (the
    ranking the channel uses) + bit-wise BCE of the logits against the true fingerprint + a small
    element-count term on the element head;
  * same architecture as the shipped checkpoint (read from it), AdamW, warm-up then cosine decay
    over a time budget, bf16 autocast, peak/intensity/m-z augmentation and merged-spectrum sampling
    as in Data.item;
  * it reports the window MRR@25 of the shipped (leaky) model and of the new one on the excluded
    spectra (merged per structure and polarity): the size of the leak, measured directly.
The checkpoint is written with fpnet.save_ckpt, so fpnet.load_model and the channel read it as is.

Run inside the notebook's environment (torch, numba, rdkit), from the cluster job:
    python -m casmi26.fpnet_retrain --code .../casmi26-v3-models/code --ref .../fpnet_0.pt \
        --pool .../casmi26-v2-pool --train .../train.parquet --exclude truth_or_keys.csv \
        --work DIR --seed 0 --minutes 420 --out DIR/fpnet_0.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def exclude_iks(path: str | Path, assignment: str | Path | None) -> set[str]:
    """InChIKey first blocks of the structures to leave out: every structure whose metric key is in
    the file's metric_key column (via the splitK assignment), plus the file's own inchikey14 column."""
    t = pd.read_csv(path)
    iks = set(t["inchikey14"].astype(str)) if "inchikey14" in t else set()
    if assignment and "metric_key" in t:
        a = pd.read_parquet(assignment, columns=["inchikey14", "metric_key"])
        iks |= set(a.loc[a.metric_key.isin(set(t.metric_key)), "inchikey14"].astype(str))
    return iks


def setup_work(work: Path, pool: Path, train: Path, iks: set[str], log=print) -> dict:
    """work/ as Data expects it: pool files linked, spectrum cache built, split.parquet holding the
    excluded structures in fold 'np' (one of Data's held-out folds)."""
    w = work / "work"
    w.mkdir(parents=True, exist_ok=True)
    for f in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "train_structs.parquet"):
        if not (w / f).exists():
            (w / f).symlink_to((pool / f).resolve())
    os.chdir(work)
    from casmi import build

    if not (w / "spec_meta.parquet").exists():
        build.build_spec_cache(str(train), "work")
    st = pd.read_parquet(w / "train_structs.parquet", columns=["inchikey14", "sid"])
    held = st[st.inchikey14.astype(str).isin(iks)]
    if not (w / "split.parquet").exists():  # written once: parallel trainers share the folder
        tmp = w / f"split.{os.getpid()}.parquet"
        pd.DataFrame({"sid": held.sid.astype(np.int64), "fold": "np"}).to_parquet(tmp, index=False)
        tmp.replace(w / "split.parquet")
    r = {"excluded_keys": len(iks), "excluded_structures": len(held)}
    log(f"setup {r}")
    return r


def train(args, log=print) -> dict:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(args.code).resolve()))
    work = Path(args.work).resolve()
    iks = exclude_iks(args.exclude, args.assignment)
    info = setup_work(work, Path(args.pool), Path(args.train), iks, log)
    from casmi import fpnet, traindata

    torch.manual_seed(args.seed)
    dev = "cuda"
    D = traindata.Data(dev, K=63, ppm=10.0, seed=args.seed, holdout_folds=("np",))
    ref = torch.load(args.ref, map_location="cpu", weights_only=False)
    meta = {k: v for k, v in ref.items() if k != "model" and not hasattr(v, "shape")}
    log(f"reference checkpoint: {json.dumps(meta, default=str)[:600]}")
    model = fpnet.FPNet(ref["nbits"], d=ref["d"], layers=ref["layers"], heads=ref.get("heads", 8)).to(dev)
    assert ref["nbits"] == D.nbits, (ref["nbits"], D.nbits)

    held = np.flatnonzero(np.isin(D.fold[D.sid], ["np"]) & (D.sid2pid[D.sid] >= 0))
    rng = np.random.default_rng(1234)
    val = rng.choice(held, size=min(len(held), args.val_spectra), replace=False) if len(held) else held
    ref_model = fpnet.load_model(args.ref, dev)
    ref_mrr = traindata.window_mrr(ref_model, D, val, dev, merged=True)[0] if len(val) else None
    del ref_model
    log(f"held-out spectra {len(held):,}; shipped model window MRR@25 on {len(val):,} of them (merged): {ref_mrr}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    budget = args.minutes * 60.0
    warm = 2000
    t0 = time.time()
    step, last_log, hist = 0, t0, []
    dtype = fpnet.autocast_dtype(dev)
    model.train()
    while True:
        el = time.time() - t0
        if el > budget:
            break
        frac = el / budget
        lr = args.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        ids = D.sample_ids(args.batch)
        inp, pos, cand = D.batch(ids, merge_p=0.3, aug=True)
        with torch.autocast("cuda", dtype=dtype):
            z, el_pred = model(*inp)
        z = z.float()
        fp = fpnet.unpack_gpu(D.PFP[cand], D.nbits)                    # (B, K+1, nbits)
        scores = torch.einsum("bkn,bn->bk", fp, z)
        target = torch.zeros(len(ids), dtype=torch.long, device=dev)
        l_rank = F.cross_entropy(scores, target)
        l_bit = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        l_el = F.mse_loss(el_pred.float(), D.elem[pos])
        loss = l_rank + args.bit_w * l_bit + 0.1 * l_el
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        hist.append((float(l_rank), float(l_bit)))
        if time.time() - last_log > 600:
            r, b = np.mean(hist[-200:], axis=0)
            log(f"step {step:,} {el/60:.0f} min lr {lr:.2e} rank {r:.3f} bit {b:.4f}")
            last_log = time.time()
        if args.check_every and step % args.check_every == 0 and len(val):
            m = traindata.window_mrr(model, D, val, dev, merged=True)[0]
            log(f"step {step:,} held-out window MRR@25 {m:.4f} (shipped {ref_mrr})")
    new_mrr = traindata.window_mrr(model, D, val, dev, merged=True)[0] if len(val) else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fpnet.save_ckpt(str(out), model, step, {"trained_by": "casmi26.fpnet_retrain", "seed": args.seed,
                                                 "excluded_structures": info["excluded_structures"],
                                                 "minutes": args.minutes})
    r = {"steps": step, "minutes": round((time.time() - t0) / 60, 1), "heldout_window_mrr_new": new_mrr,
         "heldout_window_mrr_shipped": ref_mrr, **info}
    log(f"done {json.dumps(r)}")
    out.with_suffix(".json").write_text(json.dumps(r, indent=1))
    return r


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="casmi26-v3-models/code (Ahmed's casmi package)")
    ap.add_argument("--ref", required=True, help="shipped checkpoint (architecture, and the leak baseline)")
    ap.add_argument("--pool", required=True, help="casmi26-v2-pool folder")
    ap.add_argument("--train", required=True, help="competition train.parquet")
    ap.add_argument("--exclude", required=True, help="CSV with metric_key and/or inchikey14 columns")
    ap.add_argument("--assignment", default=None, help="splitk_assignment.parquet (all inchikey14 of a metric key)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=420)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bit-w", type=float, default=20.0)
    ap.add_argument("--val-spectra", type=int, default=3000)
    ap.add_argument("--check-every", type=int, default=20000)
    train(ap.parse_args(argv), log=lambda m: print(f"[fpnet {time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    cli()
