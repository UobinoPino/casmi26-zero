"""Decoder line, step B1: a BART-base decoder from our fingerprint to the structure, trained from random weights.

What it takes from the two papers and what it changes:
  MS-BART (arXiv 2510.20615)   pre-training on millions of (fingerprint, structure) pairs before any spectrum is seen.
                               There the input is one token per active bit of a 4096-bit Morgan fingerprint; our model's
                               target has 10,226 bits of seven kinds, hundreds of them on, so here the whole vector goes in
                               as numbers: an MLP turns [fingerprint, formula counts] into --prefix encoder positions.
                               That also lets the predicted probabilities in as they are, with no threshold.
  Mismetti et al. (2510.23746) the formula as an input, SMILES as the output, and (step B3) test-time tuning.
  ours                         the pre-training input is the exact fingerprint seen through our fingerprint model's
                               errors: per bit, the probabilities it gave on the K3 molecules when the bit was on / off
                               (fp_noise.npz of c3.py bart-corpus), drawn with one quality level per molecule
                               (--rho). --exact 1.0 trains on exact fingerprints instead (MS-BART's way).
Every --eval-every steps, on K3 molecules the corpus never held: beam search from the exact fingerprint (the decoder's
ceiling, FRIGID's oracle was 0.55 on class 3) and from the honest predicted one (what the board would see).
    python c3_bart.py train --corpus DIR --set c3_set.parquet --out RUN [--hours 15] [--exact 0.2] [--resume]
    python c3_bart.py finetune --init RUN/last.pt --corpus DIR --set c3_set.parquet --out RUN2 [--oof 'oof*.oofall.npz']
    python c3_bart.py gen --ckpt RUN2/best.pt --corpus DIR --set c3_set.parquet --out PREFIX [--formulas 8] [--ppm 10]
    python c3_bart.py formfit --corpus DIR --set c3_set.parquet --out formfit.pt [--oof 'oof*.oofall.npz']
formfit: element counts from the predicted fingerprint (a small network on the same honest pairs as the fine-tuning);
with the precursor mass they give candidate formulas that need no library: every formula within --ppm of the mass around
the predicted counts, the nearest first. gen --formfit uses them beside the corpus's formulas.
gen: the evaluation's molecules as the test would give them. The evaluation lines hand the decoder the true formula; the
test has only the precursor mass, so here the formula also comes from the mass: the corpus's formulas within --ppm of the
molecule's mass, the most frequent first. All beams are written (PREFIX.parquet, PREFIX.mols.parquet); c3.py bart-score
ranks and scores them.
Runs in the FRIGID environment (torch, transformers, rdkit, pandas, pyarrow); one GPU per process.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TOK = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|%\d{2}|[BCNOSPFIbcnosp]|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\d)")
ELEMS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se", "As"]
FRE = re.compile(r"([A-Z][a-z]?)(\d*)")
PAD, BOS, EOS, UNK = 0, 1, 2, 3
T0 = time.time()


def log(*a):
    print(f"[bart {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def formula_vec(f):
    v = np.zeros(len(ELEMS) + 1, np.float32)
    for el, n in FRE.findall(f or ""):
        v[ELEMS.index(el) if el in ELEMS else len(ELEMS)] += int(n or 1)
    return v / 10.0


def build_vocab(shards, n=400_000):
    import pyarrow.parquet as pq
    seen = {}
    got = 0
    for s in shards:
        for smi in pq.read_table(s, columns=["smiles"]).column("smiles").to_pylist():
            for t in TOK.findall(smi):
                seen[t] = seen.get(t, 0) + 1
            got += 1
        if got >= n:
            break
    return ["<pad>", "<s>", "</s>", "<unk>"] + [t for t, c in sorted(seen.items(), key=lambda x: -x[1]) if c >= 2]


class Shards(torch.utils.data.IterableDataset):
    """the corpus, endlessly: shards in a new random order each pass, rows shuffled inside a shard; a worker reads its
    own shards. Yields (packed fingerprint bytes, formula vector, token ids)."""

    def __init__(self, shards, stoi, max_len, seed):
        self.shards, self.stoi, self.max_len, self.seed = list(shards), stoi, max_len, seed

    def __iter__(self):
        import pyarrow.parquet as pq
        w = torch.utils.data.get_worker_info()
        wid, nw = (w.id, w.num_workers) if w else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        mine = [s for i, s in enumerate(self.shards) if i % nw == wid] or self.shards
        while True:
            rng.shuffle(mine)
            for s in mine:
                t = pq.read_table(s, columns=["smiles", "formula", "fp"])
                smi, frm, fp = t.column("smiles").to_pylist(), t.column("formula").to_pylist(), t.column("fp").to_pylist()
                order = list(range(len(smi))); rng.shuffle(order)
                for i in order:
                    ids = [self.stoi.get(x, UNK) for x in TOK.findall(smi[i])]
                    if len(ids) > self.max_len - 2:
                        continue
                    yield fp[i], formula_vec(frm[i]), [BOS] + ids + [EOS]


def collate(b):
    fp = torch.from_numpy(np.frombuffer(b"".join(x[0] for x in b), np.uint8).reshape(len(b), -1).copy())
    fv = torch.from_numpy(np.stack([x[1] for x in b]))
    L = max(len(x[2]) for x in b)
    y = torch.full((len(b), L), PAD, dtype=torch.long)
    for i, x in enumerate(b):
        y[i, : len(x[2])] = torch.tensor(x[2])
    return fp, fv, y


def unpack(fp, nb):
    """packed bytes (B, ceil(nb / 8)) on the device -> bits (B, nb), numpy.unpackbits' order."""
    sh = torch.arange(7, -1, -1, device=fp.device, dtype=torch.uint8)
    return ((fp.unsqueeze(-1) >> sh) & 1).reshape(fp.shape[0], -1)[:, :nb].float()


class Noise:
    """the exact bits seen through the fingerprint model: per bit, quantiles of the probability it gave on K3 when the
    bit was on / off; a molecule draws one quality level shared by its bits (Gaussian copula, correlation rho)."""

    def __init__(self, path, nb, dev, rho, nq=17):
        z = np.load(path, allow_pickle=False)
        P = 1.0 / (1.0 + np.exp(-z["logits"].astype(np.float32)))
        T = np.unpackbits(z["truth"], axis=1)[:, :nb].astype(bool)
        q = np.linspace(0, 1, nq)
        pool_on, pool_off = np.quantile(P[T], q), np.quantile(P[~T], q)
        Qon = np.tile(pool_on, (nb, 1)).astype(np.float32); Qoff = np.tile(pool_off, (nb, 1)).astype(np.float32)
        few = 0
        for b in range(nb):
            t = T[:, b]
            if t.sum() >= 8:
                Qon[b] = np.quantile(P[t, b], q)
            else:
                few += 1
            if (~t).sum() >= 8:
                Qoff[b] = np.quantile(P[~t, b], q)
        self.Qon, self.Qoff = torch.from_numpy(Qon).to(dev), torch.from_numpy(Qoff).to(dev)
        self.rho, self.nq = rho, nq
        self.P, self.T = P, T
        log(f"noise from {len(P)} K3 molecules: probability of a true bit median {float(np.median(P[T])):.2f}, of a false one "
            f"{float(np.median(P[~T])):.4f}; {few} of {nb} bits with fewer than 8 examples use the pooled curve")

    def __call__(self, bits, exact):
        B, nb = bits.shape
        z0 = torch.randn(B, 1, device=bits.device)
        u = torch.special.ndtr(self.rho * z0 + math.sqrt(1 - self.rho ** 2) * torch.randn(B, nb, device=bits.device))
        on = bits > 0.5
        pos = torch.where(on, u, 1 - u) * (self.nq - 1)
        lo = pos.floor().clamp(max=self.nq - 2).long(); fr = pos - lo
        Q = torch.where(on.unsqueeze(-1), self.Qon.unsqueeze(0), self.Qoff.unsqueeze(0))
        v = Q.gather(2, lo.unsqueeze(-1)).squeeze(-1) * (1 - fr) + Q.gather(2, (lo + 1).unsqueeze(-1)).squeeze(-1) * fr
        keep = (torch.rand(B, 1, device=bits.device) < exact)
        return torch.where(keep, bits, v)


class FpBart(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import BartConfig, BartForConditionalGeneration
        self.cfg = cfg
        bc = BartConfig(vocab_size=cfg["vocab"], d_model=cfg["d"], encoder_layers=cfg["layers"], decoder_layers=cfg["layers"],
                        encoder_attention_heads=cfg["heads"], decoder_attention_heads=cfg["heads"], encoder_ffn_dim=cfg["ffn"],
                        decoder_ffn_dim=cfg["ffn"], max_position_embeddings=max(cfg["max_len"], cfg["prefix"]) + 8, dropout=cfg["dropout"],
                        pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS, decoder_start_token_id=EOS, forced_eos_token_id=EOS,
                        forced_bos_token_id=None, scale_embedding=False)
        self.bart = BartForConditionalGeneration(bc)
        self.inp = nn.Sequential(nn.Linear(cfg["nb"] + len(ELEMS) + 1, cfg["hid"]), nn.GELU(), nn.LayerNorm(cfg["hid"]),
                                 nn.Linear(cfg["hid"], cfg["prefix"] * cfg["d"]))

    def prefix(self, fp, fv):
        return self.inp(torch.cat([fp, fv], 1)).view(fp.shape[0], self.cfg["prefix"], self.cfg["d"])

    def forward(self, fp, fv, labels):
        lab = labels.masked_fill(labels == PAD, -100)
        return self.bart(inputs_embeds=self.prefix(fp, fv), labels=lab).loss

    @torch.no_grad()
    def generate_scored(self, fp, fv, beams=10, max_len=None):
        """as generate, with each returned sequence's beam score (length-normalised log-probability)."""
        enc = self.bart.get_encoder()(inputs_embeds=self.prefix(fp, fv))
        o = self.bart.generate(encoder_outputs=enc, num_beams=beams, num_return_sequences=beams, do_sample=False,
                               max_length=max_len or self.cfg["max_len"], early_stopping=True, return_dict_in_generate=True,
                               output_scores=True)
        return o.sequences, o.sequences_scores

    @torch.no_grad()
    def generate(self, fp, fv, beams=10, max_len=None):
        enc = self.bart.get_encoder()(inputs_embeds=self.prefix(fp, fv))
        return self.bart.generate(encoder_outputs=enc, num_beams=beams, num_return_sequences=beams, do_sample=False,
                                  max_length=max_len or self.cfg["max_len"], early_stopping=True)


MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.972071, "P": 30.97376163,
        "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "B": 11.0093054,
        "Se": 79.9165213, "As": 74.9215965}


def formula_key(f):
    """(formula written in ELEMS order, monoisotopic mass); None for a charge, an isotope or an element outside ELEMS."""
    f = str(f or "")
    if not f or "+" in f or "-" in f or "[" in f or "." in f:
        return None
    c = {}
    n_chars = 0
    for el, n in FRE.findall(f):
        if el not in MONO:
            return None
        c[el] = c.get(el, 0) + int(n or 1); n_chars += len(el) + len(n)
    if not c or n_chars != len(f):
        return None
    return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in ELEMS if e in c), float(sum(MONO[e] * k for e, k in c.items()))


def formula_table(corpus):
    """the corpus's formulas (the K3 molecules are not in it): keys sorted by mass, their masses, how many structures."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    cnt = {}
    for sh in sorted(glob.glob(os.path.join(corpus, "part-*.parquet"))):
        vc = pc.value_counts(pq.read_table(sh, columns=["formula"]).column("formula").combine_chunks())
        for f, n in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()):
            cnt[f] = cnt.get(f, 0) + n
    tab = {}
    for f, n in cnt.items():
        k = formula_key(f)
        if k is not None:
            if k[0] in tab:
                tab[k[0]][1] += n
            else:
                tab[k[0]] = [k[1], n]
    keys = np.array(list(tab), dtype=object)
    mass = np.array([tab[k][0] for k in keys]); num = np.array([tab[k][1] for k in keys], dtype=np.int64)
    o = np.argsort(mass, kind="stable")
    return keys[o], mass[o], num[o]


EL10 = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
M10 = np.array([MONO[e] for e in EL10])


def formula_counts(f):
    """counts over EL10, or None (a charge, an isotope, another element)."""
    f = str(f or "")
    if not f or "+" in f or "-" in f or "[" in f or "." in f:
        return None
    v = np.zeros(len(EL10), np.float32)
    n_chars = 0
    for el, n in FRE.findall(f):
        if el not in EL10:
            return None
        v[EL10.index(el)] += int(n or 1); n_chars += len(el) + len(n)
    return v if n_chars == len(f) and v.sum() > 0 else None


def form_net(nb):
    return nn.Sequential(nn.Linear(nb, 1024), nn.GELU(), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, len(EL10)))


def formfit_load(path, dev="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = form_net(ck["nb"]).to(dev)
    net.load_state_dict(ck["model"]); net.eval()
    return net, ck


@torch.no_grad()
def formfit_predict(net, ck, P, dev="cpu", bs=2048):
    """predicted element counts (n, 10) from predicted fingerprint probabilities."""
    out = []
    for i in range(0, len(P), bs):
        out.append(net(torch.from_numpy(np.asarray(P[i: i + bs], np.float32)).to(dev)).float().cpu().numpy())
    return np.concatenate(out) * ck["tstd"] + ck["tmean"] if out else np.zeros((0, len(EL10)), np.float32)


def formula_enum(M, pred, sd, ppm=10.0, kmax=8, width=3.0):
    """Formulas (EL10) with mass within ppm of M around the predicted counts: every heavy element within `width` standard
    errors (at least +-1), hydrogens from the mass; kept if the valences allow a neutral molecule (2C + 2 + N + P - H - X
    even and not negative). Ordered by the squared distance to the prediction in standard errors. -> [(formula, score)]"""
    heavy = [0] + list(range(2, len(EL10)))                 # every element but H
    rngs = []
    for e in heavy:
        w = max(1.0, width * float(sd[e]))
        lo = max(1 if e == 0 else 0, int(np.floor(pred[e] - w))); hi = max(lo, int(np.ceil(pred[e] + w)))
        rngs.append(np.arange(lo, hi + 1))
    G = np.stack([g.ravel() for g in np.meshgrid(*rngs, indexing="ij")], 1).astype(np.int64)      # (n, 9): C, N, O, S, P, F, Cl, Br, I
    hm = G @ M10[heavy]
    H = np.rint((M - hm) / MONO["H"]).astype(np.int64)
    ok = (H >= 0) & (np.abs(hm + H * MONO["H"] - M) <= ppm * 1e-6 * M)
    G, H = G[ok], H[ok]
    X = G[:, 5:].sum(1)
    d2 = 2 * G[:, 0] + 2 + G[:, 1] + G[:, 4] - H - X
    ok = (d2 >= 0) & (d2 % 2 == 0)
    G, H = G[ok], H[ok]
    if not len(G):
        return []
    n = np.concatenate([G[:, :1], H[:, None], G[:, 1:]], 1)                                        # EL10 order
    sc = (((n - pred[None]) / np.maximum(sd[None], 1e-6)) ** 2).sum(1)
    o = np.argsort(sc, kind="stable")[:kmax]
    order = [EL10.index(e) for e in ELEMS if e in EL10]
    return [("".join(f"{EL10[j]}{int(n[i, j]) if n[i, j] > 1 else ''}" for j in order if n[i, j] > 0), float(sc[i])) for i in o]


def noise_file(a):
    """The K3 molecules' honest logits and true bits: --noise (another fingerprint model's, c3.py bart-noise), else the
    corpus's own file (the fingerprint model in use)."""
    return Path(getattr(a, "noise", "") or Path(a.corpus) / "fp_noise.npz")


def load_formula_pairs(a, ev):
    """(logits float16, element counts) of the fine-tuning's own training rows: the K3 molecules outside the evaluation
    and, with --oof, the training structures with out-of-fold predictions."""
    import pandas as pd
    z = np.load(noise_file(a), allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st.drop_duplicates("molecule_id").set_index("molecule_id")
    held = set(ev["mols"]); held_keys = set().union(*ev["keys"])
    rows, Y = [], []
    for i, m in enumerate(ids):
        if m in held or m not in st.index or (set(str(st.taut[m]).split(";")) & held_keys):
            continue
        c = formula_counts(st.formula[m])
        if c is not None:
            rows.append(i); Y.append(c)
    zs = [z["logits"][np.array(rows, np.int64)].astype(np.float16)]
    if a.oof:
        import pandas as pd
        import pyarrow.parquet as pq
        frm = {}
        for sh in sorted(glob.glob(os.path.join(a.corpus, "part-*.parquet"))):
            t = pq.read_table(sh, columns=["ik14", "formula", "src"]).to_pandas()
            t = t[t.src == "train"]
            frm.update(zip(t.ik14.astype(str), t.formula.astype(str)))
        files = sorted(f for pat in a.oof for f in glob.glob(pat))
        assert files, f"no file matches {a.oof}"
        seen = set()
        for f in files:
            c = pd.read_csv(f[:-4] + ".csv"); Lf = np.load(f)["logits"]
            keep = []
            for i, k in enumerate(c.inchikey14.astype(str)):
                if k in held_keys or k in seen or k not in frm:
                    continue
                v = formula_counts(frm[k])
                if v is None:
                    continue
                seen.add(k); keep.append(i); Y.append(v)
            zs.append(Lf[keep].astype(np.float16)); del Lf
            log(f"  {os.path.basename(f)}: {len(c):,} structures, {len(keep):,} kept")
    return np.concatenate(zs), np.stack(Y).astype(np.float32)


def cmd_formfit(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nb = int(np.load(noise_file(a), allow_pickle=False)["logits"].shape[1])
    ev = load_eval(a, nb, a.eval_n)
    Z, Y = load_formula_pairs(a, ev)
    rng = np.random.default_rng(a.seed)
    o = rng.permutation(len(Z)); nv = min(max(len(Z) // 20, 1), 20000)
    va, tr = o[:nv], o[nv:] if len(o) > nv else o
    tmean = Y[tr].mean(0); tstd = np.maximum(Y[tr].std(0), 0.05)
    net = form_net(nb).to(dev)
    steps = max(1, int(a.epochs * len(tr) / a.batch))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    log(f"{dev} | {len(tr):,} molecules to fit, {len(va):,} to measure the errors | {steps} steps of {a.batch}")
    tm, ts = torch.from_numpy(tmean).to(dev), torch.from_numpy(tstd).to(dev)
    net.train(); run = 0.0
    for step in range(1, steps + 1):
        b = rng.choice(tr, min(a.batch, len(tr)), replace=False)
        x = torch.from_numpy(1.0 / (1.0 + np.exp(-Z[b].astype(np.float32)))).to(dev)
        y = (torch.from_numpy(Y[b]).to(dev) - tm) / ts
        loss = nn.functional.smooth_l1_loss(net(x), y, beta=0.25)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        run += float(loss.detach())
        if step % max(1, steps // 8) == 0:
            log(f"  step {step} of {steps}, loss {run / max(1, steps // 8):.4f}"); run = 0.0
    net.eval()
    ck = dict(model=net.state_dict(), nb=nb, elems=EL10, tmean=tmean, tstd=tstd)
    pv = formfit_predict(net, ck, 1.0 / (1.0 + np.exp(-Z[va].astype(np.float32))), dev)
    sd = np.maximum(np.sqrt(((pv - Y[va]) ** 2).mean(0)), 0.25).astype(np.float32)
    ck["sd"] = sd
    log("standard error per element (held-out molecules): " + ", ".join(f"{e} {s:.2f}" for e, s in zip(EL10, sd)) + " | count exactly right: "
        + ", ".join(f"{e} {float((np.rint(pv[:, j]) == Y[va][:, j]).mean()):.2f}" for j, e in enumerate(EL10)))
    pe = formfit_predict(net, ck, ev["P"], dev)                 # the evaluation's molecules: where is the true formula?
    rk = {True: [], False: []}; nn_ = []
    for i in range(len(ev["mols"])):
        fk = formula_key(ev["formula"][i])
        if fk is None:
            continue
        cand = [f for f, _ in formula_enum(fk[1], pe[i], sd, a.ppm, 50, a.width)]
        rk[bool(ev["c3"][i])].append(cand.index(fk[0]) + 1 if fk[0] in cand else 0); nn_.append(len(cand))
    for flag, name in ((True, "class 3"), (False, "the others")):
        r = np.array(rk[flag])
        if len(r):
            log(f"EVAL {name:10s} n {len(r)} | the true formula is the nearest for {float((r == 1).mean()):.2f}, in the first 3 "
                f"{float(((r >= 1) & (r <= 3)).mean()):.2f}, in the first 8 {float(((r >= 1) & (r <= 8)).mean()):.2f}, not enumerated {float((r == 0).mean()):.2f}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    log(f"DONE -> {out}")


def decode(ids, itos):
    out = []
    for t in ids:
        if t == EOS and out:
            break
        if t > UNK:
            out.append(itos[t])
    return "".join(out)


def load_eval(a, nb, n_other, seed=0):
    """K3 molecules with honest logits: all of class 3, and n_other of the rest at random."""
    import pandas as pd
    z = np.load(noise_file(a), allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    P = 1.0 / (1.0 + np.exp(-z["logits"].astype(np.float32)))
    T = np.unpackbits(z["truth"], axis=1)[:, :nb].astype(np.float32)
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st.drop_duplicates("molecule_id").set_index("molecule_id")
    row = {m: i for i, m in enumerate(ids) if m in st.index}
    c3 = [m for m in row if bool(st.class3[m])]
    rest = [m for m in row if not bool(st.class3[m])]
    random.Random(seed).shuffle(rest)
    mols = c3 + rest[:n_other]
    ix = [row[m] for m in mols]
    return dict(mols=mols, c3=np.array([bool(st.class3[m]) for m in mols]), P=P[ix], T=T[ix],
                fv=np.stack([formula_vec(st.formula[m]) for m in mols]), formula=[st.formula[m] for m in mols],
                keys=[set(str(st.taut[m]).split(";")) for m in mols])


def evaluate(model, ev, itos, dev, beams, bs=24):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    model.eval()
    res = {}
    for name, X in (("true", ev["T"]), ("pred", ev["P"])):
        h1 = np.zeros(len(X), bool); hk = np.zeros(len(X), bool); h10 = np.zeros(len(X), bool); valid = np.zeros(len(X)); fok = np.zeros(len(X), bool)
        for i in range(0, len(X), bs):
            fp = torch.from_numpy(X[i: i + bs]).to(dev); fv = torch.from_numpy(ev["fv"][i: i + bs]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model.generate(fp, fv, beams=beams).view(len(fp), beams, -1).cpu().numpy()
            for j in range(len(fp)):
                keys = []
                for r in range(beams):
                    mol = Chem.MolFromSmiles(decode(out[j, r].tolist(), itos))
                    if mol is None or mol.GetNumAtoms() == 0:
                        keys.append(None); continue
                    keys.append(Chem.MolToInchiKey(mol)[:14])
                    if r == 0:
                        fok[i + j] = CalcMolFormula(mol) == ev["formula"][i + j]
                valid[i + j] = np.mean([k is not None for k in keys])
                h1[i + j] = keys[0] in ev["keys"][i + j]
                hk[i + j] = any(k in ev["keys"][i + j] for k in keys)
                h10[i + j] = any(k in ev["keys"][i + j] for k in keys[:10])
        for g, m in (("c3", ev["c3"]), ("rest", ~ev["c3"])):
            if m.any():
                res[f"{name}_{g}"] = dict(n=int(m.sum()), hit1=round(float(h1[m].mean()), 4), hit10=round(float(h10[m].mean()), 4), hitk=round(float(hk[m].mean()), 4),
                                          valid=round(float(valid[m].mean()), 3), formula1=round(float(fok[m].mean()), 3))
    model.train()
    return res


def cmd_train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(a.corpus, "part-*.parquet")))
    assert shards, f"no part-*.parquet in {a.corpus}"
    info = json.loads((Path(a.corpus) / "corpus.json").read_text())
    nb = int(info["bits"])
    last = out / "last.pt"
    ck = torch.load(last, map_location="cpu", weights_only=False) if a.resume and last.is_file() else None
    if ck:
        cfg, itos = ck["cfg"], ck["itos"]
    else:
        itos = build_vocab(shards)
        cfg = dict(vocab=len(itos), nb=nb, d=a.d, layers=a.layers, heads=a.heads, ffn=a.ffn, hid=a.hid, prefix=a.prefix,
                   max_len=a.max_len, dropout=a.dropout)
    stoi = {t: i for i, t in enumerate(itos)}
    model = FpBart(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    step = 0; best = (-1.0, -1.0)
    if ck:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], tuple(ck.get("best", best))
        log(f"resumed from {last}: step {step:,}, best so far {best}")
    n_par = sum(p.numel() for p in model.parameters())
    total = int(info.get("total") or sum(info["structures"].values()))
    log(f"{dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} | {n_par / 1e6:.1f} M parameters | vocabulary {len(itos)} | "
        f"{nb} bits + formula -> {cfg['prefix']} positions | corpus {total:,} structures, {len(shards)} shards, one pass = {total // a.batch:,} steps | "
        f"exact inputs {a.exact:.2f}, rho {a.rho} | run {out}")
    noise = Noise(noise_file(a), nb, dev, a.rho) if a.exact < 1.0 else None
    ev = load_eval(a, nb, a.eval_n)
    log(f"evaluation: {len(ev['mols'])} K3 molecules (class 3: {int(ev['c3'].sum())}), beam {a.beams}")
    dl = torch.utils.data.DataLoader(Shards(shards, stoi, cfg["max_len"], a.seed + step), batch_size=a.batch, collate_fn=collate,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    stop = T0 + a.hours * 3600
    model.train()
    run = 0.0; nrun = 0; t1 = time.time()

    def save(path):
        tmp = Path(str(path) + ".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=best, cfg=cfg, itos=itos,
                        args=vars(a)), tmp)
        os.replace(tmp, path)

    def do_eval():
        nonlocal best
        r = evaluate(model, ev, itos, dev, a.beams)
        rec = dict(event="validation", step=step, loss=round(run / max(nrun, 1), 4), minutes=round((time.time() - T0) / 60, 1), **r)
        key = (r.get("pred_rest", {}).get("hitk", 0.0) + r.get("pred_c3", {}).get("hitk", 0.0), r.get("true_rest", {}).get("hit1", 0.0))
        rec["is_best"] = key > best
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log("EVAL step {:,} loss {} | ".format(step, rec["loss"]) + " | ".join(
            f"{k} n {v['n']} hit@1 {v['hit1']:.3f}{(' hit@10 %.3f' % v['hit10']) if a.beams > 10 else ''} hit@{a.beams} {v['hitk']:.3f} valid {v['valid']:.2f} formula {v['formula1']:.2f}" for k, v in r.items()))
        if rec["is_best"]:
            best = key; save(out / "best.pt")
    for fp, fv, y in dl:
        if step >= a.steps or time.time() > stop:
            break
        fp, fv, y = fp.to(dev, non_blocking=True), fv.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        bits = unpack(fp, nb)
        x = noise(bits, a.exact) if noise else bits
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = model(x, fv, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run += float(loss.detach()); nrun += 1
        if step % a.log_every == 0:
            log(f"step {step:,} loss {run / nrun:.4f} lr {sched.get_last_lr()[0]:.2e} {a.log_every / (time.time() - t1):.2f} steps/s")
            t1 = time.time()
        if step % a.eval_every == 0:
            do_eval(); save(last); run = 0.0; nrun = 0; t1 = time.time()
        elif step % a.save_every == 0:
            save(last)
    if step % a.eval_every:
        do_eval()
    save(last)
    log(f"DONE at step {step:,} of {a.steps:,} ({'all steps' if step >= a.steps else 'time budget: run again with --resume'}); best {best}")


def cmd_finetune(a):
    """Step B2, first form: the pre-trained decoder continued on real pairs (our fingerprint model's honest predicted
    probabilities -> structure). The only molecules with honest predictions today are K3's: all of them except the
    evaluation's (class 3 + the 300 others) are the training pairs, a few thousand. The evaluation is the pre-training's,
    so the lines compare directly: what moves is 'pred'."""
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg, itos = ck["cfg"], ck["itos"]
    cfg = dict(cfg, dropout=a.dropout)
    stoi = {t: i for i, t in enumerate(itos)}
    nb = cfg["nb"]
    model = FpBart(cfg).to(dev)
    model.load_state_dict(ck["model"])
    ev = load_eval(a, nb, a.eval_n)
    z = np.load(noise_file(a), allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    P = 1.0 / (1.0 + np.exp(-z["logits"].astype(np.float32)))
    T = np.unpackbits(z["truth"], axis=1)[:, :nb].astype(np.float32)
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st.drop_duplicates("molecule_id").set_index("molecule_id")
    held = set(ev["mols"]); held_keys = set().union(*ev["keys"])
    rows, toks, fvs, fvs_extra = [], [], [], []
    for i, m in enumerate(ids):
        if m in held or m not in st.index or (set(str(st.taut[m]).split(";")) & held_keys):
            continue
        mol = Chem.MolFromSmiles(str(st.smiles[m]))
        if mol is None:
            continue
        t = [stoi.get(x, UNK) for x in TOK.findall(Chem.MolToSmiles(mol, isomericSmiles=False))]
        if len(t) > cfg["max_len"] - 2 or UNK in t:
            continue
        rows.append(i); toks.append([BOS] + t + [EOS]); fvs.append(formula_vec(st.formula[m]))
    rows = np.array(rows, dtype=np.int64); fvs = np.stack(fvs) if fvs else np.zeros((0, len(formula_vec("C"))), np.float32)
    Z = z["logits"][rows].astype(np.float16); T = T[rows]; n_k3 = len(rows); del P
    oof_note = ""
    if a.oof:                                           # out-of-fold predictions for the training structures (cluster/c3_fpoof.sh)
        import pyarrow.parquet as pq
        smi_of = {}
        for sh in sorted(glob.glob(os.path.join(a.corpus, "part-*.parquet"))):
            t = pq.read_table(sh, columns=["ik14", "smiles", "formula", "src"]).to_pandas()
            t = t[t.src == "train"]
            smi_of.update(zip(t.ik14.astype(str), zip(t.smiles.astype(str), t.formula.astype(str))))
        files = sorted(f for pat in a.oof for f in glob.glob(pat))
        assert files, f"no file matches {a.oof}"
        zs, n_all, seen = [Z], 0, set()
        for f in files:
            c = pd.read_csv(f[:-4] + ".csv"); Lf = np.load(f, mmap_mode=None)["logits"]
            assert len(c) == len(Lf) and Lf.shape[1] == nb, (f, len(c), Lf.shape)
            n_all += len(c); keep = []
            for i, k in enumerate(c.inchikey14.astype(str)):
                if k in held_keys or k in seen or k not in smi_of:
                    continue
                smi, frm = smi_of[k]
                t = [stoi.get(x, UNK) for x in TOK.findall(smi)]
                if len(t) > cfg["max_len"] - 2 or UNK in t:
                    continue
                seen.add(k); keep.append(i); toks.append([BOS] + t + [EOS]); fvs_extra.append(formula_vec(frm))
            zs.append(Lf[keep].astype(np.float16)); del Lf
            log(f"  {os.path.basename(f)}: {len(c):,} structures, {len(keep):,} kept")
        Z = np.concatenate(zs); del zs
        fvs = np.concatenate([fvs, np.stack(fvs_extra)])
        oof_note = f" + {len(Z) - n_k3:,} training structures with out-of-fold predictions ({len(files)} files, {n_all:,} rows)"
    n_tr = len(Z)
    log(f"{dev} | start {a.init} (step {ck.get('step')}) | {n_k3} K3 molecules with honest predictions to train on{oof_note}, "
        f"{len(ev['mols'])} to evaluate (class 3: {int(ev['c3'].sum())}) | {a.steps} steps of {a.batch} = {a.steps * a.batch / max(n_tr, 1):.1f} passes | "
        f"exact inputs mixed in {a.exact:.2f} (K3 rows only) | run {out}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * max(0.1, 1 - s / a.steps))
    rng = np.random.default_rng(a.seed)
    best = -1.0; best_rest = -1.0; run = 0.0; nrun = 0; step = 0; best_r = {}; best_rr = {}

    def do_eval():
        nonlocal best, best_rest
        r = evaluate(model, ev, itos, dev, a.beams)
        rec = dict(event="validation", step=step, loss=round(run / max(nrun, 1), 4), **r)
        key = r.get("pred_rest", {}).get("hitk", 0.0) + r.get("pred_c3", {}).get("hitk", 0.0)
        rest = r.get("pred_rest", {}).get("hitk", 0.0)     # the 300 alone: class 3 is 36 molecules, one of them moves the sum by 0.028
        rec["is_best"] = key > best
        rec["is_best_rest"] = rest > best_rest
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log("EVAL step {:,} loss {} | ".format(step, rec["loss"]) + " | ".join(
            f"{k} n {v['n']} hit@1 {v['hit1']:.3f}{(' hit@10 %.3f' % v['hit10']) if a.beams > 10 else ''} hit@{a.beams} {v['hitk']:.3f} valid {v['valid']:.2f} formula {v['formula1']:.2f}" for k, v in r.items()))
        ckpt = dict(model=model.state_dict(), step=step, cfg=cfg, itos=itos, args=vars(a), init=str(a.init))
        if rec["is_best"]:
            best = key; best_r.clear(); best_r.update(step=step, **{k: r[k]["hitk"] for k in ("pred_rest", "pred_c3") if k in r})
            torch.save(ckpt, out / "best.pt")
        if rec["is_best_rest"]:
            best_rest = rest; best_rr.clear(); best_rr.update(step=step, **{k: r[k]["hitk"] for k in ("pred_rest", "pred_c3") if k in r})
            torch.save(ckpt, out / "best_rest.pt")
        torch.save(ckpt, out / "last.pt")
    do_eval()                                           # step 0: the start as it is, on this evaluation
    model.train()
    while step < a.steps:
        b = rng.choice(n_tr, a.batch, replace=n_tr < a.batch)
        x = 1.0 / (1.0 + np.exp(-Z[b].astype(np.float32)))
        if a.exact > 0:
            ex = (b < n_k3) & (rng.random(len(b)) < a.exact)
            x[ex] = T[b[ex]]
        L = max(len(toks[j]) for j in b)
        y = torch.full((len(b), L), PAD, dtype=torch.long)
        for k, j in enumerate(b):
            y[k, : len(toks[j])] = torch.tensor(toks[j])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = model(torch.from_numpy(x.astype(np.float32)).to(dev), torch.from_numpy(fvs[b]).to(dev), y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run += float(loss.detach()); nrun += 1
        if step % a.eval_every == 0 or step == a.steps:
            do_eval(); run = 0.0; nrun = 0
    log(f"DONE {step} steps; best at step {best_r.get('step')}: pred hit@{a.beams} rest {best_r.get('pred_rest', 0):.3f}, class 3 {best_r.get('pred_c3', 0):.3f} (best.pt); "
        f"best on the rest alone at step {best_rr.get('step')}: rest {best_rr.get('pred_rest', 0):.3f}, class 3 {best_rr.get('pred_c3', 0):.3f} (best_rest.pt)")


def cmd_gen(a):
    import pandas as pd
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg, itos = ck["cfg"], ck["itos"]
    nb = cfg["nb"]
    model = FpBart(cfg).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    ev = load_eval(a, nb, a.eval_n)
    if a.max_mols:
        for k in ("mols", "c3", "P", "T", "fv", "formula", "keys"):
            ev[k] = ev[k][: a.max_mols]
    keys, mass, num = formula_table(a.corpus)
    log(f"{dev} | {a.ckpt} (step {ck.get('step')}) | {len(ev['mols'])} molecules (class 3: {int(ev['c3'].sum())}) | "
        f"{len(keys):,} formulas in the corpus | beams {a.beams}, up to {a.formulas} formulas within {a.ppm} ppm")
    fit = None
    if a.formfit:
        fnet, fck = formfit_load(a.formfit, dev)
        fit = formfit_predict(fnet, fck, ev["P"], dev)
    jobs, mrows = [], []                                 # a job: (molecule, formula, [(mode, rank), ...]): one beam search each
    for i, m in enumerate(ev["mols"]):
        fk = formula_key(ev["formula"][i])
        if fk is None:
            mrows.append(dict(mol=m, c3=bool(ev["c3"][i]), formula=str(ev["formula"][i]), mass=float("nan"), n_window=0, true_rank=0, cands="",
                              n_fit=0, true_rank_fit=0, cands_fit=""))
            continue
        use = {fk[0]: [("oracle", 0)]}
        lo, hi = np.searchsorted(mass, [fk[1] * (1 - a.ppm * 1e-6), fk[1] * (1 + a.ppm * 1e-6)])
        o = np.arange(lo, hi)[np.argsort(-num[lo:hi], kind="stable")]
        cand = [str(keys[j]) for j in o]
        for r, f in enumerate(cand[: a.formulas], 1):
            use.setdefault(f, []).append(("mass", r))
        cf = [f for f, _ in formula_enum(fk[1], fit[i], fck["sd"], a.ppm, 50, a.width)] if fit is not None else []
        for r, f in enumerate(cf[: a.formulas], 1):
            use.setdefault(f, []).append(("fit", r))
        jobs += [(i, f, tags) for f, tags in use.items()]
        mrows.append(dict(mol=m, c3=bool(ev["c3"][i]), formula=fk[0], mass=fk[1], n_window=len(cand),
                          true_rank=cand.index(fk[0]) + 1 if fk[0] in cand else 0, cands=";".join(cand[: a.formulas]),
                          n_fit=len(cf), true_rank_fit=cf.index(fk[0]) + 1 if fk[0] in cf else 0, cands_fit=";".join(cf[: a.formulas])))
    rows = []
    for b0 in range(0, len(jobs), a.bs):
        jb = jobs[b0: b0 + a.bs]
        fp = torch.from_numpy(ev["P"][[j[0] for j in jb]]).to(dev)
        fv = torch.from_numpy(np.stack([formula_vec(j[1]) for j in jb])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            seq, sc = model.generate_scored(fp, fv, beams=a.beams)
        seq = seq.view(len(jb), a.beams, -1).cpu().numpy(); sc = sc.float().view(len(jb), a.beams).cpu().numpy()
        for k, (i, f, tags) in enumerate(jb):
            for r in range(a.beams):
                smi = decode(seq[k, r].tolist(), itos)
                rows += [(ev["mols"][i], mode, f, fr, r + 1, smi, float(sc[k, r])) for mode, fr in tags]
        if (b0 // a.bs) % 20 == 0:
            log(f"  {b0 + len(jb):,} of {len(jobs):,} inputs")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["mol", "mode", "formula_in", "frank", "beam", "smiles", "seq"]).to_parquet(str(out) + ".parquet", index=False)
    mr = pd.DataFrame(mrows)
    mr.to_parquet(str(out) + ".mols.parquet", index=False)
    log(f"DONE {len(rows):,} sequences for {len(jobs):,} inputs -> {out}.parquet | formulas in the window: median {int(mr.n_window.median())}, "
        f"the true one is the most frequent for {float((mr.true_rank == 1).mean()):.2f}, among the first {a.formulas} for "
        f"{float(((mr.true_rank >= 1) & (mr.true_rank <= a.formulas)).mean()):.2f}, not in the corpus for {float((mr.true_rank == 0).mean()):.2f}"
        + (f" | fitted formulas: the true one is the nearest for {float((mr.true_rank_fit == 1).mean()):.2f}, among the first {a.formulas} for "
           f"{float(((mr.true_rank_fit >= 1) & (mr.true_rank_fit <= a.formulas)).mean()):.2f}" if fit is not None else ""))


def cmd_pack(a):
    """What the Kaggle notebook needs (cluster/c3_bart_kaggle.py): each checkpoint without its training state, the
    corpus's formula table, a manifest."""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = []
    for i, p in enumerate(a.ckpt):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        nm = f"bart_{i}.pt"
        torch.save(dict(model=ck["model"], cfg=ck["cfg"], itos=ck["itos"], step=ck.get("step"), source=str(p)), out / nm)
        names.append(dict(file=nm, source=str(p), step=ck.get("step"), bits=int(ck["cfg"]["nb"])))
        log(f"{nm}: {p} (step {ck.get('step')}), {os.path.getsize(out / nm) / 1e9:.2f} GB")
    keys, mass, num = formula_table(a.corpus)
    np.savez_compressed(out / "formulas.npz", keys=np.array([str(k) for k in keys]), mass=mass, num=num)
    (out / "bart_manifest.json").write_text(json.dumps(dict(checkpoints=names, formulas=int(len(keys)), elems=ELEMS, made=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    log(f"PACK {len(names)} checkpoints, {len(keys):,} formulas -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--corpus", required=True); p.add_argument("--set", required=True); p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true"); p.add_argument("--hours", type=float, default=15.0)
    p.add_argument("--steps", type=int, default=300_000); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--exact", type=float, default=0.2, help="share of the inputs given exact (1.0: no noise at all)")
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--d", type=int, default=768); p.add_argument("--layers", type=int, default=6); p.add_argument("--heads", type=int, default=12)
    p.add_argument("--ffn", type=int, default=3072); p.add_argument("--hid", type=int, default=1024); p.add_argument("--prefix", type=int, default=16)
    p.add_argument("--max-len", type=int, default=160); p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=10_000); p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=500); p.add_argument("--eval-n", type=int, default=300); p.add_argument("--beams", type=int, default=10)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("finetune")
    p.add_argument("--init", required=True); p.add_argument("--corpus", required=True); p.add_argument("--set", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6000); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5); p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--exact", type=float, default=0.0); p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=500); p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--beams", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", default="", help="fp_noise.npz of another fingerprint model (c3.py bart-noise); default: the corpus's own")
    p.add_argument("--oof", nargs="*", default=[], help="*.oofall.npz of cluster/c3_fpoof.sh (their .csv beside): the training "
                   "structures with out-of-fold predicted fingerprints, added to the K3 pairs")
    p = sub.add_parser("gen")
    p.add_argument("--ckpt", required=True); p.add_argument("--corpus", required=True); p.add_argument("--set", required=True)
    p.add_argument("--out", required=True, help="prefix: PREFIX.parquet (every beam) and PREFIX.mols.parquet (the molecules, their formulas)")
    p.add_argument("--beams", type=int, default=25); p.add_argument("--formulas", type=int, default=8)
    p.add_argument("--ppm", type=float, default=10.0); p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--bs", type=int, default=24); p.add_argument("--max-mols", type=int, default=0); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--formfit", default="", help="formfit.pt: formulas also from the fitted element counts (mode 'fit')")
    p.add_argument("--noise", default="", help="fp_noise.npz of another fingerprint model (c3.py bart-noise); default: the corpus's own")
    p.add_argument("--width", type=float, default=3.0)
    p = sub.add_parser("formfit")
    p.add_argument("--corpus", required=True); p.add_argument("--set", required=True); p.add_argument("--out", required=True)
    p.add_argument("--oof", nargs="*", default=[]); p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--noise", default="", help="fp_noise.npz of another fingerprint model (c3.py bart-noise); default: the corpus's own")
    p.add_argument("--epochs", type=float, default=8.0); p.add_argument("--batch", type=int, default=512); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ppm", type=float, default=10.0); p.add_argument("--width", type=float, default=3.0); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pack")
    p.add_argument("--ckpt", nargs="+", required=True); p.add_argument("--corpus", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    {"train": cmd_train, "finetune": cmd_finetune, "gen": cmd_gen, "pack": cmd_pack, "formfit": cmd_formfit}[a.cmd](a)


if __name__ == "__main__":
    main()
