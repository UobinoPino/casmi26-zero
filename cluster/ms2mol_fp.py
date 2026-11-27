"""m5: a CoRe-Gen-style fingerprint-to-structure decoder on top of m4a (arXiv 2605.12980, rebuilt: no code released).

  spectrum -> fingerprint   m4a's encoder and fingerprint head (2048-bit Morgan r=2), frozen; the formula comes with it
                            (the precursor token of m4a's input)
  fingerprint -> memory     the bridge: bit probabilities folded into CHUNKS tokens (bit i in chunk i % CHUNKS), each
                            the confidence-weighted sum of its bits' "on" / "off" embeddings, plus one formula token,
                            through a few transformer layers. No thresholding: the decoder sees how sure each bit is.
  memory -> SMILES          m4a's decoder (same vocabulary, warm-started from m4a's weights), decoded with m4a's
                            formula-constrained beam search (exact heavy-atom counts, closed rings and branches)

Training, as CoRe-Gen:
  pretrain   database structures (ms2mol_db.py's db.parquet: midx's pool, proxy and held-out structures excluded) plus
             the training structures, each from its own true fingerprint, corrupted: on most examples a share of the
             "on" bits switched off and as many again switched on, drawn by bit frequency (false positives look like
             common bits), the share ramping from LEVEL_LO to LEVEL_HI over the epochs; then softened into
             probabilities. Teaches the decoder which structures exist without needing their spectra.
  finetune   the training spectra, through m4a's encoder: the fingerprint it actually predicts (spectra augmented)
Validation in both: the held-out spectra through m4a's encoder (the real test-time path), picks best.pt.

  python ms2mol_fp.py pretrain --data DATA --db DATA/db.parquet --enc ENC.pt --out R/pre [--epochs 8]
  python ms2mol_fp.py finetune --data DATA --enc ENC.pt --init R/pre/best.pt --out R [--epochs 3]
  python ms2mol_fp.py eval --data DATA --enc ENC.pt --ckpt R/best.pt --out R/NAME [--formulas F --nform 5]
        [--merge M4A_RUN/NAME/candidates.parquet]      (also ranks m4a's and m5's candidates together)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import ms2mol as mm

E = len(mm.ELEM)
CHUNKS = 64


# ---------------------------------------------------------------- model
class FP2Mol(nn.Module):
    """Input x: (B, 1, fp_bits + len(ELEM)) = bit probabilities, then log1p(formula counts) (m4a's precursor token).
    encode() / decode() have MS2Mol's signatures, so ms2mol.beam_search and decode_jobs run it unchanged
    (the memory has no padding: the mask they pass is ignored)."""

    def __init__(self, vocab_size, d=512, bridge_layers=4, dec_layers=6, heads=8, ff=2048, dropout=0.1,
                 fp_bits=2048, chunks=CHUNKS, max_len=256):
        super().__init__()
        assert fp_bits % chunks == 0
        self.cfg = dict(vocab_size=vocab_size, d=d, bridge_layers=bridge_layers, dec_layers=dec_layers, heads=heads,
                        ff=ff, dropout=dropout, fp_bits=fp_bits, chunks=chunks, max_len=max_len)
        self.on = nn.Parameter(torch.randn(fp_bits, d) * 0.02)
        self.off = nn.Parameter(torch.randn(fp_bits, d) * 0.02)
        self.slot = nn.Embedding(chunks + 1, d)                       # chunk positions, then the formula token
        self.form = nn.Sequential(nn.Linear(E, d), nn.GELU(), nn.Linear(d, d))
        el = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.bridge = nn.TransformerEncoder(el, bridge_layers, enable_nested_tensor=False)
        # the decoder: MS2Mol's parts under MS2Mol's names (warm start copies them)
        self.emb = nn.Embedding(vocab_size, d, padding_idx=mm.PAD)
        self.pos = nn.Embedding(max_len + 2, d)
        dl = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dl, dec_layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)

    def encode(self, x, mask=None):
        x = x.reshape(x.shape[0], -1)
        nb, ch = self.cfg["fp_bits"], self.cfg["chunks"]
        p, f = x[:, :nb], x[:, nb:nb + E]
        per = nb // ch
        p3 = p.reshape(-1, per, ch)                                   # bit j * ch + c -> [j, c]: chunk c = bit % ch
        on, off = self.on.reshape(per, ch, -1), self.off.reshape(per, ch, -1)
        tok = (torch.einsum("bjc,jcd->bcd", p3, on) + torch.einsum("bjc,jcd->bcd", 1 - p3, off)) / math.sqrt(per)
        tok = tok + self.slot.weight[:ch][None]
        ft = (self.form(f) + self.slot.weight[ch])[:, None]
        return self.bridge(torch.cat([tok, ft], 1))

    def decode(self, y, mem, mem_mask=None):
        n = y.shape[1]
        h = self.emb(y) + self.pos(torch.arange(n, device=y.device))[None]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=y.device), 1)
        h = self.dec(h, mem, tgt_mask=causal, tgt_key_padding_mask=(y == mm.PAD))
        return self.out(self.norm(h))

    def forward(self, x, mask, y):
        return self.decode(y, self.encode(x), None)


def warm_decoder(model: FP2Mol, enc_state: dict) -> int:
    """m4a's decoder weights (embeddings, positions, layers, output) into the new model; the bridge stays fresh."""
    new, n = model.state_dict(), 0
    for k, v in enc_state.items():
        if k.split(".")[0] in ("emb", "pos", "dec", "norm", "out") and k in new and new[k].shape == v.shape:
            new[k] = v.clone(); n += 1
    model.load_state_dict(new)
    return n


def load_fp2mol(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = FP2Mol(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    return model


def load_encoder(path, dev):
    enc, vocab = mm.load_model(path, dev)
    assert enc.fp is not None, f"{path}: no fingerprint head (m4a onwards has one)"
    for q in enc.parameters():
        q.requires_grad_(False)
    return enc.eval(), vocab


@torch.no_grad()
def fp_input(enc, x, mask):
    """m4a's peak tokens -> FP2Mol's input: the predicted bit probabilities, then the formula (precursor token)."""
    p = torch.sigmoid(enc.fp_logits(enc.encode(x, mask), mask).float())
    return torch.cat([p, x[:, 0, :E].float()], -1)[:, None, :]


# ---------------------------------------------------------------- corrupted fingerprints (pretraining)
def bit_frequency(plains, n_bits, n=20000, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(plains), min(n, len(plains)), replace=False)
    cnt = sum(mm.morgan_bits(plains[i], n_bits) for i in pick)
    f = cnt + 1.0
    return f / f.sum()


def corrupt(b: np.ndarray, level: float, freq: np.ndarray, clean=0.1) -> np.ndarray:
    """A true 0/1 fingerprint as a predictor might give it: on all but a `clean` share of examples, up to `level` of
    its on-bits switched off and up to `level` x as many switched on (drawn by bit frequency); then probabilities:
    on-bits 0.35-1, off-bits mostly near 0."""
    b = b.copy()
    on = np.flatnonzero(b)
    if len(on) and np.random.rand() >= clean:
        k = int(round(np.random.uniform(0, level) * len(on)))
        if k:
            b[np.random.choice(on, k, replace=False)] = 0
        k = int(round(np.random.uniform(0, level) * len(on)))
        if k:
            b[np.random.choice(len(b), k, replace=False, p=freq)] = 1
    p = np.where(b > 0, np.random.uniform(0.35, 1.0, len(b)), 0.1 * np.random.uniform(0, 1, len(b)) ** 3)
    return p.astype(np.float32)


class FPCorpus(torch.utils.data.Dataset):
    """Structures (plain SMILES, formula) as (FP2Mol input from a corrupted true fingerprint, SMILES ids).
    `level` is read when the loader's workers start: set it before each epoch (workers not persistent)."""

    def __init__(self, plains, formulas, vocab, n_bits, freq, random_p=0.7, level=0.3):
        self.plains, self.formulas = list(plains), list(formulas)
        self.v, self.nb, self.freq, self.p, self.level = vocab, n_bits, freq, random_p, level

    def __len__(self):
        return len(self.plains)

    def __getitem__(self, i):
        plain = self.plains[i]
        ids = None
        if np.random.rand() < self.p:
            s = mm.plain_smiles(plain, random=True)
            ids = self.v.encode(s, strict=True) if s else None
        ids = ids if ids is not None else self.v.encode(plain, strict=True)
        p = corrupt(mm.morgan_bits(plain, self.nb), self.level, self.freq)
        f = np.log1p(mm.formula_vec(self.formulas[i]))
        return torch.from_numpy(np.concatenate([p, f]).astype(np.float32))[None], ids, None, 1.0


# ---------------------------------------------------------------- training (both stages)
def run_train(a, stage):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enc, vocab = load_encoder(a.enc, dev)
    nb, adducts = enc.cfg["fp_bits"], mm.model_adducts(enc)
    d = mm.load_entries(a.data, meta=True, adducts=adducts)
    tr, va = d[d.split == "train"], d[d.split == "val"]
    if a.limit:
        tr, va = tr.head(a.limit), va.head(max(a.limit // 10, 8))
    last = out / "last.pt"
    ck = torch.load(last, map_location="cpu", weights_only=True) if last.is_file() else None
    if ck:
        model = FP2Mol(**ck["cfg"]).to(dev)
    elif a.init:                                 # the pretrained model: its size, its weights
        init = torch.load(a.init, map_location="cpu", weights_only=True)
        model = FP2Mol(**init["cfg"]).to(dev)
        model.load_state_dict(init["model"])
        print(f"initialised from {a.init} (epoch {init.get('epoch')}, val loss {init.get('best', float('nan')):.4f})",
              flush=True)
    else:
        c = enc.cfg
        model = FP2Mol(len(vocab.itos), d=c["d"], bridge_layers=a.bridge_layers, dec_layers=c["dec_layers"],
                       heads=c["heads"], ff=c["ff"], dropout=a.dropout, fp_bits=nb, max_len=c["max_len"]).to(dev)
        print(f"decoder warm-started from {a.enc}: {warm_decoder(model, enc.state_dict())} tensors", flush=True)
    print(f"{stage}: model {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M parameters, "
          f"{len(tr)} training / {len(va)} validation spectra ({time.time() - t0:.0f} s)", flush=True)
    if stage == "pretrain":
        db = pd.read_parquet(a.db, columns=["plain", "formula"])
        if a.max_db:
            db = db.sample(min(a.max_db, len(db)), random_state=0)
        corpus = pd.concat([db, tr[["plain", "formula"]]]).drop_duplicates("plain").reset_index(drop=True)
        freq = bit_frequency(corpus.plain.to_numpy(), nb)
        trainset = FPCorpus(corpus.plain, corpus.formula, vocab, nb, freq)
        print(f"pretraining corpus: {len(db)} database + {tr.plain.nunique()} training structures -> {len(corpus)}; "
              f"corruption {a.level_lo} -> {a.level_hi}", flush=True)
    else:
        trainset = mm.TrainSet(tr, vocab, aug=a.aug, fp_bits=0, strict=True)
    vl = torch.utils.data.DataLoader(mm.TrainSet(va, vocab, random_p=0.0, strict=True), batch_size=a.batch,
                                     collate_fn=mm.collate, num_workers=a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(trainset) / a.batch)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    start, best = 0, float("inf")
    if ck:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"continuing after epoch {ck['epoch']} (best val loss {best:.4f})", flush=True)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    ce_of = lambda logits, y, ls: F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1),
                                                  ignore_index=mm.PAD, label_smoothing=ls)
    for ep in range(start, a.epochs):
        if stage == "pretrain":
            trainset.level = a.level_lo + (a.level_hi - a.level_lo) * ep / max(a.epochs - 1, 1)
        dl = torch.utils.data.DataLoader(trainset, batch_size=a.batch, shuffle=True, collate_fn=mm.collate,
                                         num_workers=a.workers, drop_last=True, worker_init_fn=mm._seed_worker)
        model.train(); te = time.time(); tl = tn = 0.0
        for b in dl:
            if b is None:
                continue
            x, mask, y = b[0].to(dev), b[1].to(dev), b[2].to(dev)
            with torch.autocast(**amp):
                xin = x if stage == "pretrain" else fp_input(enc, x, mask)
                loss = ce_of(model(xin, None, y[:, :-1]), y, 0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); tn += 1
        model.eval(); vls = vn = 0.0
        with torch.no_grad(), torch.autocast(**amp):
            for b in vl:
                if b is None:
                    continue
                x, mask, y = b[0].to(dev), b[1].to(dev), b[2].to(dev)
                vls += ce_of(model(fp_input(enc, x, mask), None, y[:, :-1]), y, 0.0).item(); vn += 1
        vloss = vls / vn if vn else float("inf")
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                     best=min(best, vloss), vocab=vocab.itos, cfg=model.cfg, kind="fp2mol", stage=stage)
        if vloss < best:
            best = vloss
            torch.save(dict(state, best=best), out / "best.pt")
        torch.save(state, last)
        line = dict(stage=stage, epoch=ep, train_loss=round(tl / max(tn, 1), 4), val_loss=round(vloss, 4),
                    best=round(best, 4), level=round(getattr(trainset, "level", 0.0), 3),
                    lr=sched.get_last_lr()[0], minutes=round((time.time() - te) / 60, 1))
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print("EPOCH", json.dumps(line), flush=True)


# ---------------------------------------------------------------- evaluation (+ ranking with m4a's candidates)
def unique_order(pairs):
    """[(score, key)] -> keys by their best score, each once."""
    best = {}
    for s, k in pairs:
        if k and (k not in best or s > best[k]):
            best[k] = s
    return sorted(best, key=lambda k: -best[k])


def rrf(lists, k):
    sc = {}
    for lst in lists:
        for r, key in enumerate(lst, 1):
            sc[key] = sc.get(key, 0.0) + 1.0 / (k + r)
    return sorted(sc, key=lambda key: -sc[key])


def interleave(a, b):
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for lst in (a, b):
            if i < len(lst) and lst[i] not in seen:
                out.append(lst[i]); seen.add(lst[i])
    return out


def mrr_report(orders: dict, truth: dict) -> dict:
    rk = np.array([(orders[s][:25].index(t) + 1) if t in orders[s][:25] else 0 for s, t in truth.items()])
    return dict(top1=round(float((rk == 1).mean()), 4), top10=round(float(((rk > 0) & (rk <= 10)).mean()), 4),
                mrr25=round(float(np.where(rk > 0, 1.0 / np.clip(rk, 1, None), 0).mean()), 4))


def run_eval(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    enc, vocab = load_encoder(a.enc, dev)
    model = load_fp2mol(a.ckpt, dev)
    d = mm.load_entries(a.data, meta=True, adducts=mm.model_adducts(enc))
    d = d[d.split == a.split].reset_index(drop=True)
    if a.limit:
        d = d.head(a.limit)
    jobs = []                                    # as ms2mol.run_eval: found formulas (as at test time) or the true one
    if a.formulas:
        from src.mist.utils.spectra_utils import get_output_dict
        fz = pd.read_csv(a.formulas, sep="\t")
        fz = fz[fz["rank"] <= a.nform]
        pk = pd.read_parquet(Path(a.data) / "peaks.parquet").set_index("spec")
        by_spec = {s: list(g.sort_values("rank").itertuples(index=False)) for s, g in fz.groupby("spec")}
        for i, r in d.iterrows():
            p = pk.loc[r.spec]
            spec = np.stack([np.asarray(p.mz, float), np.asarray(p.inten, float)], 1)
            for f in by_spec.get(r.spec, []):
                sub = get_output_dict(r.spec, spec, f.formula, "ppm", 15.0, mm.MIST_ION.get(p.ionization, p.ionization))
                jobs.append((i, f.formula, int(f.rank), float(getattr(f, "logp", 0.0)),
                             torch.from_numpy(mm.peak_tokens(sub, mm.formula_vec(f.formula), r.meta))))
    else:
        jobs = [(i, r.formula, 1, 0.0, r.feat) for i, r in d.iterrows()]
    t0 = time.time()
    jobs2 = []                                   # the same jobs with the fingerprint m4a predicts under each formula
    for st in range(0, len(jobs), 64):
        g = jobs[st:st + 64]
        x, mask = mm.pad_feats([j[4] for j in g])
        xin = fp_input(enc, x.to(dev), mask.to(dev)).cpu()
        jobs2 += [(j[0], j[1], j[2], j[3], xin[n]) for n, j in enumerate(g)]
    found = mm.decode_jobs(model, vocab, jobs2, beam=a.beam, batch=a.batch, dev=dev, amp=a.amp)
    keyc, rows = {}, []
    for i, lst in found.items():
        for score, smi, frank, flogp in lst:
            k = keyc.get(smi) or keyc.setdefault(smi, mm.ik14(smi))
            rows.append(dict(spec=d.spec[i], smiles=smi, ik14=k, beam_score=score, formula_rank=frank,
                             formula_logp=flogp))
    cand = pd.DataFrame(rows, columns=["spec", "smiles", "ik14", "beam_score", "formula_rank", "formula_logp"])
    cand.to_parquet(out / "candidates.parquet", index=False)
    truth = dict(zip(d.spec, d.ik14))
    m5 = {s: unique_order(zip(g.beam_score, g.ik14)) for s, g in cand.groupby("spec")}
    orders = {"m5": {s: m5.get(s, []) for s in truth}}
    if a.merge and Path(a.merge).is_file():      # m4a's candidates for the same molecules (its own eval's file)
        o = pd.read_parquet(a.merge)
        m4 = {s: unique_order(zip(g.beam_score, g.ik14)) for s, g in o.groupby("spec")}
        m4o = {s: m4.get(s, []) for s in truth}
        orders["m4a"] = m4o
        orders["score"] = {s: unique_order(list(zip(o[o.spec == s].beam_score, o[o.spec == s].ik14)) +
                                           list(zip(cand[cand.spec == s].beam_score, cand[cand.spec == s].ik14)))
                           for s in truth}
        for k in (1, 5, 20):
            orders[f"rrf{k}"] = {s: rrf([m4o[s], orders["m5"][s]], k) for s in truth}
        orders["interleave"] = {s: interleave(m4o[s], orders["m5"][s]) for s in truth}
        orders["m4a_top5_then_mix"] = {s: m4o[s][:5] + [k for k in interleave(orders["m5"][s], m4o[s][5:])
                                                        if k not in m4o[s][:5]] for s in truth}
    rep = dict(n=len(truth), seconds_per_molecule=round((time.time() - t0) / max(len(truth), 1), 2),
               formulas=("found, top %d" % a.nform) if a.formulas else "true", beam=a.beam,
               any_candidate=round(float(np.mean([len(orders["m5"][s]) > 0 for s in truth])), 3),
               by_ranking={name: mrr_report(o, truth) for name, o in orders.items()})
    rep.update(rep["by_ranking"]["m5"])
    (out / "score.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pretrain", "finetune"):
        t = sub.add_parser(name)
        t.add_argument("--data", required=True); t.add_argument("--enc", required=True); t.add_argument("--out", required=True)
        t.add_argument("--epochs", type=int, default=8 if name == "pretrain" else 3)
        t.add_argument("--batch", type=int, default=128)
        t.add_argument("--lr", type=float, default=2e-4 if name == "pretrain" else 5e-5)
        t.add_argument("--warmup", type=int, default=2000 if name == "pretrain" else 500)
        t.add_argument("--workers", type=int, default=12); t.add_argument("--limit", type=int, default=0)
        t.add_argument("--dropout", type=float, default=0.1); t.add_argument("--bridge-layers", type=int, default=4)
        t.add_argument("--init", default="", help="start from this FP2Mol checkpoint (finetune: the pretrained best.pt)")
        t.add_argument("--aug", type=float, default=0.5, help="finetune: share of training spectra augmented")
        t.add_argument("--db", default="", help="pretrain: database structures (parquet: plain, formula)")
        t.add_argument("--max-db", type=int, default=0, help="pretrain: at most this many database structures")
        t.add_argument("--level-lo", type=float, default=0.3); t.add_argument("--level-hi", type=float, default=0.6)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True); e.add_argument("--enc", required=True)
    e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True)
    e.add_argument("--split", default="test"); e.add_argument("--beam", type=int, default=25)
    e.add_argument("--batch", type=int, default=16); e.add_argument("--limit", type=int, default=0)
    e.add_argument("--formulas", default=""); e.add_argument("--nform", type=int, default=5)
    e.add_argument("--amp", default="none", choices=["none", "fp16", "bf16"])
    e.add_argument("--merge", default="", help="m4a's candidates.parquet for the same test: also rank both together")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    if a.cmd == "eval":
        return run_eval(a)
    if a.cmd == "pretrain" and not a.db:
        raise SystemExit("pretrain needs --db")
    run_train(a, a.cmd)


if __name__ == "__main__":
    main()
