"""TT: our own spectrum model, the same code offline and on Kaggle (no public package behind it).

Two towers trained together on single spectra:
  spectrum  the 96 strongest peaks + the precursor, each a token (sinusoidal m/z, the neutral loss precursor - m/z,
            intensity), a transformer encoder, mean pooling; two heads: fingerprint logits z (Morgan r=2, 4096 bits)
            and an embedding e_s
  structure the candidate's fingerprint bits -> MLP -> embedding e_m
  loss      BCE(z, bits) + symmetric InfoNCE(e_s, e_m) over the batch (one spectrum per structure in a batch, so every
            other row is a true negative)
A candidate gets two scores from a molecule's spectra (averaged over them): tt_fp = bits . z (the candidate-dependent
part of the Bernoulli log-likelihood) and tt_cos = e_s . e_m. They are computed the same way for every candidate,
whatever list proposed it: the ranker's common currency, and a per-spectrum reading next to the fingerprint model's
merged one.
Honest by construction: structures with fold -1 in the split's assignment (split K3: every query molecule and its
margin) are never trained on; the queries of ranker fold 0 pick the checkpoint.

  python tt.py prepare --train train.parquet --splits SPLITS --cache DIR [--procs 16]
  python tt.py train   --cache DIR --out RUN [--hours 12] [--variant a|b] [--seed 0] [--batch 512]
  python tt.py score   --ckpt RUN/best.pt --spectra FILE.parquet --cands FILE.parquet --out FILE.parquet
        spectra: molecule_id, precursor_mz, ms2_mzs, ms2_normalized_intensities (test.parquet as it is)
        cands:   molecule_id, smiles
  python tt.py queries --train train.parquet --splits SPLITS --out FILE.parquet   (the queries' spectra, molecule_id = metric key)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

P, NBITS = 96, 4096
VARIANTS = {"a": dict(d=384, layers=6, heads=8, emb=256), "b": dict(d=512, layers=8, heads=8, emb=256)}
SPEC_COLS = ["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


# ---------------------------------------------------------------- features
def peaks(mz, it, prec):
    """The P strongest peaks at or below the precursor (+1.5), intensities / max, sorted by m/z; zero padded."""
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    out_m, out_i = np.zeros(P, np.float32), np.zeros(P, np.float32)
    if len(mz) == 0:
        return out_m, out_i
    k = (mz <= prec + 1.5) & (it > 0)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return out_m, out_i
    o = np.argsort(-it, kind="stable")[:P]
    mz, it = mz[o], it[o] / it[o].max()
    o = np.argsort(mz, kind="stable")
    out_m[:len(o)], out_i[:len(o)] = mz[o], np.sqrt(it[o])
    return out_m, out_i


def _bits(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS).GetFingerprintAsNumPy(m)
        return np.packbits(fp.astype(bool))
    except Exception:
        return None


def packed_bits(smiles, procs=1):
    """(n, NBITS / 8) uint8 and a mask of the SMILES that parsed."""
    if procs > 1 and len(smiles) > 5000:
        with Pool(procs) as p:
            res = p.map(_bits, smiles, chunksize=2000)
    else:
        res = [_bits(s) for s in smiles]
    ok = np.array([r is not None for r in res])
    out = np.zeros((len(res), NBITS // 8), np.uint8)
    for i, r in enumerate(res):
        if r is not None:
            out[i] = r
    return out, ok


# ---------------------------------------------------------------- model
def build_model(variant="a"):
    import torch
    import torch.nn as nn
    c = VARIANTS[variant]

    class Sin(nn.Module):
        def __init__(self, n=32):
            super().__init__()
            self.register_buffer("w", 2 * math.pi / torch.logspace(-2, 3, n))

        def forward(self, x):
            a = x.unsqueeze(-1) * self.w
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

    class TT(nn.Module):
        def __init__(self):
            super().__init__()
            d = c["d"]
            self.sin = Sin()
            self.peak = nn.Sequential(nn.Linear(64 * 2 + 1, d), nn.GELU(), nn.Linear(d, d))
            self.prec = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
            layer = nn.TransformerEncoderLayer(d, c["heads"], 4 * d, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, c["layers"])
            self.norm = nn.LayerNorm(d)
            self.fp = nn.Linear(d, NBITS)
            self.es = nn.Linear(d, c["emb"])
            self.em = nn.Sequential(nn.Linear(NBITS, 1024), nn.GELU(), nn.Linear(1024, c["emb"]))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

        def spectrum(self, mz, it, prec):
            """mz, it (B, P), prec (B,) -> fingerprint logits (B, NBITS), unit embedding (B, E)."""
            pad = it <= 0
            x = self.peak(torch.cat([self.sin(mz), self.sin((prec[:, None] - mz).clamp(min=0)), it.unsqueeze(-1)], -1))
            x = torch.cat([self.prec(self.sin(prec)).unsqueeze(1), x], 1)
            pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
            h = self.norm(self.enc(x, src_key_padding_mask=pad))
            keep = (~pad).unsqueeze(-1).to(h.dtype)
            h = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
            return self.fp(h), nn.functional.normalize(self.es(h).float(), dim=-1)

        def structure(self, bits):
            return nn.functional.normalize(self.em(bits).float(), dim=-1)

    return TT()


def unpack(packed, dev):
    import torch
    b = np.unpackbits(packed, axis=-1)[..., :NBITS]
    return torch.from_numpy(b).to(dev).float()


def load(ckpt, dev):
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = build_model(ck["variant"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


# ---------------------------------------------------------------- data
def spectra_arrays(df):
    mz, it = np.zeros((len(df), P), np.float32), np.zeros((len(df), P), np.float32)
    prec = df["precursor_mz"].to_numpy(np.float32)
    for i, (a, b, p) in enumerate(zip(df["ms2_mzs"], df["ms2_normalized_intensities"], prec)):
        mz[i], it[i] = peaks(a, b, float(p))
    return mz, it, prec


def prepare(train, splits, cache, procs=1):
    import pyarrow.parquet as pq
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(train)
    parts_mz, parts_it, parts_prec, keys, libs, smiles = [], [], [], [], [], {}
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["inchikey14", "ingest_lib", "normalized_smiles"] + SPEC_COLS).to_pandas()
        a, b, c = spectra_arrays(t)
        parts_mz.append(a); parts_it.append(b); parts_prec.append(c)
        keys += t.inchikey14.astype(str).tolist(); libs += t.ingest_lib.astype(str).tolist()
        smiles.update(zip(t.inchikey14.astype(str), t.normalized_smiles.astype(str)))
        if g % 20 == 0:
            print(f"prepare: row group {g + 1}/{pf.num_row_groups}", flush=True)
    st = pd.DataFrame({"inchikey14": sorted(smiles)}); st["smiles"] = st.inchikey14.map(smiles)
    a = pd.read_parquet(Path(splits) / "splitk_assignment.parquet", columns=["inchikey14", "metric_key", "role", "fold"])
    st = st.merge(a, on="inchikey14", how="left")
    st["held"] = st.fold.fillna(-1).astype(int) == -1          # never trained on (unknown structures: held too)
    bits, ok = packed_bits(st.smiles.tolist(), procs)
    st["ok"] = ok
    sid = pd.Series(np.arange(len(st)), index=st.inchikey14)
    np.save(cache / "mz.npy", np.concatenate(parts_mz)); np.save(cache / "it.npy", np.concatenate(parts_it))
    np.save(cache / "prec.npy", np.concatenate(parts_prec)); np.save(cache / "sid.npy", sid.loc[keys].to_numpy(np.int32))
    lib_names = sorted(set(libs)); lix = {n: i for i, n in enumerate(lib_names)}
    np.save(cache / "lib.npy", np.array([lix[x] for x in libs], np.int16)); np.save(cache / "bits.npy", bits)
    st.to_parquet(cache / "structs.parquet", index=False)
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv")
    ev.to_csv(cache / "queries.csv", index=False)
    rep = dict(spectra=len(keys), structures=len(st), held=int(st.held.sum()), unparsed=int((~ok).sum()), libs=lib_names)
    (cache / "prepare.json").write_text(json.dumps(rep))
    print("PREPARED", json.dumps(rep), flush=True)


class Data:
    def __init__(self, cache):
        c = Path(cache)
        self.mz, self.it = np.load(c / "mz.npy", mmap_mode="r"), np.load(c / "it.npy", mmap_mode="r")
        self.prec, self.sid, self.lib = np.load(c / "prec.npy"), np.load(c / "sid.npy"), np.load(c / "lib.npy")
        self.bits = np.load(c / "bits.npy")
        self.st = pd.read_parquet(c / "structs.parquet")
        self.libs = json.loads((c / "prepare.json").read_text())["libs"]
        self.q = pd.read_csv(c / "queries.csv")
        has = np.zeros(len(self.st), bool); has[np.unique(self.sid)] = True
        trainable = (~self.st.held.to_numpy()) & self.st.ok.to_numpy() & has
        order = np.argsort(self.sid, kind="stable")
        self.rows_sorted = order
        self.start = np.searchsorted(self.sid[order], np.arange(len(self.st) + 1))
        self.train_sids = np.flatnonzero(trainable)

    def rows_of(self, sid):
        return self.rows_sorted[self.start[sid]:self.start[sid + 1]]

    def batch(self, rng, n):
        sids = rng.choice(self.train_sids, n, replace=False)
        rows = np.array([rng.choice(self.rows_of(s)) for s in sids])
        o = np.argsort(rows)
        rows, sids = rows[o], sids[o]
        return self.mz[rows], self.it[rows], self.prec[rows], self.bits[sids]

    def query_rows(self, fold, max_spectra=6):
        """{metric_key: (role, rows)}: the query-library spectra of the queries of one ranker fold."""
        q = self.q[self.q.fold == fold]
        sid_of = pd.Series(np.arange(len(self.st)), index=self.st.inchikey14)
        lix = {n: i for i, n in enumerate(self.libs)}
        out = {}
        for ik, mk, role, ql in zip(q.inchikey14, q.metric_key, q.role, q.query_lib):
            if ik not in sid_of.index:
                continue
            r = self.rows_of(int(sid_of[ik]))
            r = r[self.lib[r] == lix.get(ql, -1)] if isinstance(ql, str) else r
            if len(r):
                old = out.get(mk, (role, np.zeros(0, np.int64)))[1]
                out[mk] = (role, np.concatenate([old, r])[:max_spectra])
        return out


# ---------------------------------------------------------------- scoring
def molecule_scores(model, mz, it, prec, cand_packed, dev, chunk=4096):
    """One molecule: its spectra (n, P), (n, P), (n,) and candidates' packed bits (m, NBITS/8) -> (tt_fp, tt_cos)."""
    import torch
    with torch.no_grad():
        z, e = model.spectrum(torch.as_tensor(np.asarray(mz)).to(dev), torch.as_tensor(np.asarray(it)).to(dev),
                              torch.as_tensor(np.asarray(prec)).to(dev))
        z, e = z.float().mean(0), torch.nn.functional.normalize(e.mean(0), dim=-1)
        fp, cs = [], []
        for s in range(0, len(cand_packed), chunk):
            b = unpack(cand_packed[s:s + chunk], dev)
            fp.append((b @ z).cpu().numpy()); cs.append((model.structure(b) @ e).cpu().numpy())
    return np.concatenate(fp), np.concatenate(cs)


def validate(model, D, dev, fold=0):
    """Each query of the fold against every query structure of the split: where its own structure ranks."""
    q = D.query_rows(fold)
    pool = D.q.drop_duplicates("metric_key")
    sid_of = pd.Series(np.arange(len(D.st)), index=D.st.inchikey14)
    pool = pool[pool.inchikey14.isin(sid_of.index)]
    packed = D.bits[sid_of.loc[pool.inchikey14].to_numpy()]
    pos = {k: i for i, k in enumerate(pool.metric_key)}
    rows = []
    for mk, (role, r) in q.items():
        if mk not in pos:
            continue
        r = np.sort(r)
        fp, cs = molecule_scores(model, D.mz[r], D.it[r], D.prec[r], packed, dev)
        zs = lambda v: (v - v.mean()) / max(v.std(), 1e-6)
        for name, s in (("fp", fp), ("cos", cs), ("both", zs(fp) + zs(cs))):
            rows.append(dict(role=role, score=name, rank=int((s > s[pos[mk]]).sum()) + 1))
    d = pd.DataFrame(rows)
    out = {}
    for (role, name), g in d.groupby(["role", "score"]):
        out[f"{role}.{name}"] = dict(n=len(g), top1=round(float((g["rank"] == 1).mean()), 4), top25=round(float((g["rank"] <= 25).mean()), 4),
                                     mrr=round(float((1.0 / g["rank"]).mean()), 4))
    return out


def train(a):
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    D = Data(a.cache)
    model = build_model(a.variant).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    print(f"data: {len(D.sid)} spectra, {len(D.train_sids)} trainable structures of {len(D.st)}; model {a.variant} "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters on {dev}", flush=True)
    t0, budget, step, best = time.time(), a.hours * 3600, 0, -1.0
    amp = dev == "cuda"
    next_val = a.val_minutes * 60
    while True:
        el = time.time() - t0
        if el >= budget or (a.steps and step >= a.steps):
            break
        frac = el / budget if not a.steps else step / a.steps
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
        for g in opt.param_groups:
            g["lr"] = lr
        mz, it, prec, packed = D.batch(rng, a.batch)
        mz, it, prec = (torch.as_tensor(np.asarray(x)).to(dev) for x in (mz, it, prec))
        bits = unpack(packed, dev)
        model.train()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            z, es = model.spectrum(mz, it, prec)
            em = model.structure(bits)
            bce = F.binary_cross_entropy_with_logits(z.float(), bits)
            logits = model.logit_scale.exp().clamp(max=50) * es @ em.t()
            tgt = torch.arange(len(es), device=dev)
            nce = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))
            loss = a.bce_weight * bce + nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        if step % 200 == 0:
            print(f"step {step:,} {el / 60:.0f} min lr {lr:.2e} bce {bce.item():.4f} nce {nce.item():.3f}", flush=True)
        if el >= next_val or (a.steps and step == a.steps):
            next_val = el + a.val_minutes * 60
            model.eval()
            v = validate(model, D, dev)
            crit = float(np.mean([v[k]["mrr"] for k in v if k.endswith(".both")])) if v else 0.0
            ck = dict(model=model.state_dict(), variant=a.variant, step=step, val=v)
            torch.save(ck, out / "last.pt")
            if crit > best:
                best = crit; torch.save(ck, out / "best.pt")
            elif best > 0 and crit < 0.6 * best and (out / "best.pt").is_file():
                # the run is diverging (both first runs collapsed after their best checkpoint): back to the best
                # weights, a fresh optimiser, half the learning rate
                model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=True)["model"])
                a.lr *= 0.5
                opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
                print(f"RESTORED the best checkpoint (MRR {best:.4f}); learning rate now {a.lr:.2e}", flush=True)
            print(f"VAL step {step:,} mean MRR {crit:.4f} (best {best:.4f}) " + json.dumps(v), flush=True)
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(dict(step=step, minutes=round(el / 60, 1), crit=crit, val=v)) + "\n")
    print(f"done: {step:,} steps, best mean MRR {best:.4f}", flush=True)


def score(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(a.ckpt, dev)
    sp = pd.read_parquet(a.spectra, columns=["molecule_id"] + SPEC_COLS)
    sp["molecule_id"] = sp.molecule_id.astype(str)
    cd = pd.read_parquet(a.cands, columns=["molecule_id", "smiles"]).drop_duplicates()
    cd["molecule_id"] = cd.molecule_id.astype(str)
    uniq = cd.smiles.drop_duplicates().tolist()
    packed, ok = packed_bits(uniq, a.procs)
    ix = {s: i for i, s in enumerate(uniq)}
    by = {m: g for m, g in sp.groupby("molecule_id")}
    outs = []
    for n, (mid, g) in enumerate(cd.groupby("molecule_id", sort=False), 1):
        s = by.get(mid)
        idx = np.array([ix[x] for x in g.smiles])
        fp, cs = np.full(len(g), np.nan, np.float32), np.full(len(g), np.nan, np.float32)
        if s is not None and len(s):
            mz, it, prec = spectra_arrays(s.head(a.max_spectra))
            f, c = molecule_scores(model, mz, it, prec, packed[idx], dev)
            good = ok[idx]
            fp[good], cs[good] = f[good], c[good]
        outs.append(pd.DataFrame({"molecule_id": mid, "smiles": g.smiles.to_numpy(), "tt_fp": fp, "tt_cos": cs}))
        if n % 500 == 0:
            print(f"scored {n} molecules", flush=True)
    r = pd.concat(outs, ignore_index=True)
    r.to_parquet(a.out, index=False)
    print(f"SCORED {len(r)} candidates of {r.molecule_id.nunique()} molecules; scored share {float(r.tt_fp.notna().mean()):.3f} -> {a.out}", flush=True)


def queries(a):
    """The queries' own spectra as a test-like file: molecule_id = metric key, up to --max-spectra query-library spectra."""
    import pyarrow.parquet as pq
    ev = pd.read_csv(Path(a.splits) / "splitk_eval.csv")
    ql = {ik: (mk, q) for ik, mk, q in zip(ev.inchikey14, ev.metric_key, ev.query_lib)}
    pf = pq.ParquetFile(a.train)
    parts = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["inchikey14", "ingest_lib"] + SPEC_COLS).to_pandas()
        t = t[t.inchikey14.isin(ql.keys())]
        if len(t):
            keep = [isinstance(ql[i][1], str) and ql[i][1] == lib for i, lib in zip(t.inchikey14, t.ingest_lib)]
            t = t[keep]
            t["molecule_id"] = [ql[i][0] for i in t.inchikey14]
            parts.append(t[["molecule_id"] + SPEC_COLS])
    d = pd.concat(parts, ignore_index=True)
    d["h"] = [zlib.crc32(f"{m}:{i}".encode()) for i, m in enumerate(d.molecule_id)]
    d = d.sort_values(["molecule_id", "h"]).groupby("molecule_id").head(a.max_spectra).drop(columns="h")
    d.to_parquet(a.out, index=False)
    print(f"QUERIES {d.molecule_id.nunique()} molecules, {len(d)} spectra -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--train", required=True); p.add_argument("--splits", required=True)
    p.add_argument("--cache", required=True); p.add_argument("--procs", type=int, default=1)
    t = sub.add_parser("train"); t.add_argument("--cache", required=True); t.add_argument("--out", required=True)
    t.add_argument("--hours", type=float, default=12.0); t.add_argument("--variant", default="a", choices=list(VARIANTS))
    t.add_argument("--seed", type=int, default=0); t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1.5e-4); t.add_argument("--warmup", type=int, default=4000)
    t.add_argument("--bce-weight", type=float, default=20.0); t.add_argument("--val-minutes", type=float, default=30.0)
    t.add_argument("--steps", type=int, default=0, help="stop after N steps (a trial); 0: the time budget")
    s = sub.add_parser("score"); s.add_argument("--ckpt", required=True); s.add_argument("--spectra", required=True)
    s.add_argument("--cands", required=True); s.add_argument("--out", required=True)
    s.add_argument("--max-spectra", type=int, default=16); s.add_argument("--procs", type=int, default=1)
    q = sub.add_parser("queries"); q.add_argument("--train", required=True); q.add_argument("--splits", required=True)
    q.add_argument("--out", required=True); q.add_argument("--max-spectra", type=int, default=6)
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.train, a.splits, a.cache, a.procs), "train": lambda: train(a), "score": lambda: score(a),
     "queries": lambda: queries(a)}[a.cmd]()


if __name__ == "__main__":
    main()
