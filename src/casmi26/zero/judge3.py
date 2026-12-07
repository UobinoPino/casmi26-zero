"""The judge X3: the judge X1 (casmi26.zero.xrich's codes), the formula of the piece that explains every peak
(casmi26.zero.xform), and a body that starts from the encoder E's.

X1 reads, for every (candidate, peak), how the candidate's best piece explains the peak. X3 reads the same and what
that piece is made of: its oxygens, nitrogens, other heteroatoms and rings plus double bonds, and what the cut took
away. Its body is the encoder E's (casmi26.zero.encoder: the same tokens, 512 wide, 8 layers), started from E's
weights: X stops after a few minutes because the codes teach it little about the spectrum, and E has learnt the
spectra for hours. The value of a peak's word is read off E's state of that peak, which E never had to give.

The data are X1's (casmi26.zero.judge data --rich: the same molecules, candidates, spectra and peaks); `form` adds
next to them one more file, the sixteen bits of every (candidate, peak), with the very explanation X1's codes give (it
checks that the codes it finds again are the ones stored). The copies are X's: `fold` never meets the panel nor its
margin and keeps the step that ranks 2,000 margin molecules best (the same molecules as X and X1, so the numbers sit
side by side); `all` trains on everything for as many steps. The fold copy starts from E's fold copy, the all copy
from E's all copy: neither reads more than the encoder it starts from has seen.

    python -m casmi26.zero.judge3 form  --cache CACHE --folds SPLIT --neg MINE --data XDATA --out FORM [--procs 28] [--limit N]
    python -m casmi26.zero.judge3 train --cache CACHE --data XDATA --form FORM --out OUT --copy fold|all [--enc ENC]
        [--member 0] [--minutes 30] [--steps N] [--trunk-lr 0.2] [--no-form] [--part]
--enc ENC: the folder of an encoder run (enc_fold.pt and enc_all.pt; an ensemble's: --member says which of its
encoders). Without it the body is X's size and starts from nothing. --no-form: the formula's bits all at 0 (what E's
start alone is worth). Lines to read: ZJUDGE3.
"""

from __future__ import annotations

import argparse
import copy as copylib
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import frag, judge, xform, xrich
from casmi26.zero.encoder import Data

SCHEMA = "zero-judge-3"
FORM_SCHEMA = "zero-xform-1"
_S: dict = {}                 # what the workers of `build_form` read (set before the pool forks)


@dataclass
class Config(judge.Config):
    trunk_lr: float = 0.2     # the body's learning rate, a share of lr, when it starts from E's weights
    init: str = ""            # what the body started from ("" nothing)
    enc: dict | None = None   # the encoder's Config when the body is E's


def log(message: str) -> None:
    print(f"[zjudge3 {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---- the formula's bits next to X1's data -------------------------------------------------------------------
def _form_one(k: int):
    try:
        return k, _form_block(k)
    except Exception as err:  # noqa: BLE001  (a molecule that breaks gets no bits, and is counted)
        return k, f"{type(err).__name__}: {err}"


def _form_block(k: int):
    s = _S
    xd, data = s["xd"], s["data"]
    i = int(xd.mol[k])
    a, b = s["neg_off"][i], s["neg_off"][i + 1]
    frs = [frag.pieces(x) for x in [s["truth"][i], *s["neg_smiles"][a:b]]]
    cut = [f for f in frs if len(f)]
    rows, _, kind, _, codes = xd.block(k)
    if len(cut) != len(kind):
        return f"{len(cut)} candidates cut, the data hold {len(kind)}"
    rich, got = xform.spectrum_codes(cut, frag.spectra_of(data, rows))
    rich = np.concatenate(rich, 1) if rich else np.zeros((len(cut), 0), np.uint16)
    got = np.concatenate(got, 1) if got else np.zeros((len(cut), 0), np.uint16)
    return got, bool(np.array_equal(rich, codes))


def build_form(cache, folds, neg, xdata, out, procs: int = 1, limit: int = 0) -> dict:
    """OUT/x_form.bin: the sixteen bits (uint16) of every (candidate, peak) of X1's data XDATA, laid as its codes, and
    OUT/x_form.json (written last: a folder with it is whole)."""
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "x_form.json").unlink(missing_ok=True)
    data = Data(cache)
    xd = judge.XData(xdata, data)
    if not xd.rich:
        raise ValueError(f"the data in {xdata} hold the codes of two bits: the formula goes next to rich codes (judge data --rich)")
    cand = judge.candidates(data, folds, neg)
    todo = np.arange(len(xd) if not limit else min(limit, len(xd)))
    _S.update(xd=xd, data=data, **cand)
    log(f"{len(todo):,} molecules of {xdata} ({int(xd.n_cand[todo].sum()):,} candidates, {int((xd.n_cand * xd.n_peaks)[todo].sum()):,} "
        f"(candidate, peak)); {procs} cores")
    broken, differ, seen = [], 0, np.zeros(len(xform.F_GROUPS), np.int64)

    def take(k, got) -> None:
        nonlocal differ
        shape = (int(xd.n_cand[k]), int(xd.n_peaks[k]))
        if isinstance(got, str):
            broken.append(f"{data.mols['mol'].iloc[int(xd.mol[k])]}: {got}")
            fb = np.zeros(shape, np.uint16)
        else:
            fb, same = got
            if not same:                                     # another explanation than the codes': no bits rather than wrong ones
                differ += 1
                fb = np.zeros(shape, np.uint16)
        if fb.shape != shape:
            raise RuntimeError(f"molecule {k}: bits of shape {fb.shape}, the data say {shape}")
        f.write(np.ascontiguousarray(fb, "<u2").tobytes())
        if fb.size:
            seen[:] += [int((((fb >> first) & ((1 << nb) - 1)) > 0).sum()) for _, first, nb, _ in xform.F_GROUPS]

    try:
        with open(out / "x_form.bin", "wb") as f:
            if procs > 1 and len(todo) > 1:
                import multiprocessing as mp

                with mp.get_context("fork").Pool(procs) as pool:
                    for n, (k, got) in enumerate(pool.imap(_form_one, todo.tolist(), chunksize=16), 1):
                        take(k, got)
                        if n % 20000 == 0:
                            log(f"{n:,} of {len(todo):,} molecules, {time.time() - start:.0f} s")
            else:
                for k in todo.tolist():
                    take(*_form_one(k))
    finally:
        _S.clear()
    pairs = int((xd.n_cand * xd.n_peaks)[todo].sum())
    info = {"schema": FORM_SCHEMA, "data": {k: xd.info.get(k) for k in judge.SHARE_KEYS}, "molecules": int(len(todo)), "limit": int(limit),
            "pairs": pairs, "broken": len(broken), "broken_first": broken[:3], "other_codes": int(differ),
            "nonzero": {name: round(float(v / max(pairs, 1)), 4) for (name, *_), v in zip(xform.F_GROUPS, seen)},
            "bytes": int((out / "x_form.bin").stat().st_size), "seconds": round(time.time() - start, 1)}
    print(f"ZJUDGE3 form: {info['molecules']:,} molecules, {pairs:,} (candidate, peak), {info['bytes'] / 1e6:.0f} MB in {info['seconds']:.0f} s; "
          f"{len(broken):,} broke, {differ:,} found other codes than the data's (their bits left at 0); words not 0: "
          + ", ".join(f"{k} {v:.1%}" for k, v in info["nonzero"].items()), flush=True)
    if broken:
        print("ZJUDGE3 form warning: the first that broke: " + " | ".join(broken[:3]), flush=True)
    if len(broken) + differ > 0.01 * max(1, len(todo)):
        raise RuntimeError(f"{len(broken):,} molecules broke and {differ:,} gave other codes than the data's, of {len(todo):,}: not bits to train on")
    (out / "x_form.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


class XData3(judge.XData):
    """X1's data (judge.XData of rich codes) with the formula's bits of FORM: `block` gives the codes joined
    (casmi26.zero.xform.join). part=True takes a folder written with --limit (a rehearsal): only its first molecules."""

    def __init__(self, path, data: Data, form, no_form: bool = False, part: bool = False):
        super().__init__(path, data)
        if not self.rich:
            raise ValueError(f"the data in {path} hold the codes of two bits: X3 reads rich codes (judge data --rich)")
        form = Path(form)
        if not (form / "x_form.json").exists():
            raise FileNotFoundError(f"no x_form.json in {form}: python -m casmi26.zero.judge3 form writes it last (a folder without it is not whole)")
        self.form_info = json.loads((form / "x_form.json").read_text())
        if self.form_info.get("schema") != FORM_SCHEMA:
            raise ValueError(f"{form} was written as {self.form_info.get('schema')}, this code reads {FORM_SCHEMA}")
        mine = {k: self.info.get(k) for k in judge.SHARE_KEYS}
        if self.form_info.get("data") != mine:
            raise ValueError(f"{form} was written for other data ({self.form_info.get('data')}) than these ({mine}): judge3 form again")
        self.form_mols = int(self.form_info["molecules"])
        if self.form_info.get("limit") and not part:
            raise ValueError(f"{form} holds the first {self.form_mols:,} molecules only (a rehearsal): not bits to train on")
        self.form_off = judge._offsets(self.n_cand[: self.form_mols] * self.n_peaks[: self.form_mols])
        self.form = np.memmap(form / "x_form.bin", "<u2", "r") if self.form_off[-1] else np.zeros(0, "<u2")
        if len(self.form) != self.form_off[-1]:
            raise ValueError(f"{form / 'x_form.bin'} holds {len(self.form):,} pairs, the data say {int(self.form_off[-1]):,}")
        self.no_form = bool(no_form)

    def block(self, k: int) -> tuple:
        rows, row_peaks, kind, blocked, codes = super().block(k)
        if self.no_form or k >= self.form_mols:
            fb = np.zeros(codes.shape, np.uint16)
        else:
            fb = np.asarray(self.form[self.form_off[k] : self.form_off[k + 1]]).reshape(codes.shape)
        return rows, row_peaks, kind, blocked, xform.join(codes, fb)


# ---- the model: E's body, a value per word of every group ------------------------------------------------------
def body_config(cfg: Config):
    """The encoder's Config the body is built with: E's own, or X's size."""
    from casmi26.zero import encoder as zenc

    if cfg.enc:
        return zenc.Config(**cfg.enc)
    return zenc.Config(d=cfg.d, layers=cfg.layers, heads=cfg.heads, ff=cfg.ff, dropout=cfg.dropout, n_freq=cfg.n_freq, lam_lo=cfg.lam_lo,
                       lam_hi=cfg.lam_hi, max_tokens=cfg.max_tokens, max_spec=cfg.max_spec, fp_hidden=8, mol_hidden=8, nbits=8, emb=8)


_AT = np.cumsum([0] + [g[3] for g in xform.GROUPS3])[:-1].tolist()   # where each group's values start
HEADS = ("fp", "emb", "elem", "mol", "log_scale_fp", "log_scale_emb",    # what E has that X3 does not read
         "subs", "norm_peak", "fp_in", "levels", "up")                     # (the substructure head, the unfolding)


def build_model(cfg: Config):
    import torch
    from torch import nn

    from casmi26.zero import encoder as zenc

    ecfg = body_config(cfg)

    class Judge3(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = zenc.build_model(ecfg)
            for name in HEADS:
                if hasattr(self.body, name):                                   # a body has the heads its options built
                    delattr(self.body, name)
            self.value = nn.Linear(ecfg.d, xform.N_VALUES3)
            nn.init.zeros_(self.value.weight)
            nn.init.zeros_(self.value.bias)
            self.log_scale = nn.Parameter(torch.zeros(()))
            self.bias = nn.Parameter(torch.zeros(()))

        def states(self, mz, nl, it, ad, en, ins, mask, mass, nspec):
            """[B, T, d]: E's state of every peak (casmi26.zero.encoder's forward, before the first token is read)."""
            e_ = self.body
            it = it.float().clamp(min=0)
            known = (en >= 0).float()
            e = torch.log1p(en.float().clamp(min=0)) / 5
            x = e_.peak(torch.cat([e_.sinus(mz), e_.sinus(nl), it.sqrt().unsqueeze(-1), (torch.log10(it + 1e-3) / 3 + 1).unsqueeze(-1)], -1))
            shown = (ins >= 0).unsqueeze(-1)
            x = x + e_.adduct(ad) + e_.inst(ins.clamp(min=0)) * shown + e_.energy(torch.stack([known, e * known, e * e * known], -1))
            first = e_.first(torch.cat([e_.sinus(mass), (nspec.float() / 8).unsqueeze(-1)], -1)) + e_.cls
            x = e_.norm_in(torch.cat([first.unsqueeze(1), x], 1))
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
            if ecfg.pair:
                phase = torch.cat([mass.double().unsqueeze(1), mz.double()], 1).unsqueeze(-1) * e_.freq
                sin, cos = phase.sin().float(), phase.cos().float()
                for block in e_.blocks:
                    x = block(x, sin, cos, pad)
            else:
                x = e_.body(x, src_key_padding_mask=pad)
            return e_.norm(x[:, 1:])

        def values(self, mz, nl, it, ad, en, ins, mask, mass, nspec):
            """[B, T, xform.N_VALUES3]: what each peak is worth under each word of every group; 0 where there is no peak."""
            return self.value(self.states(mz, nl, it, ad, en, ins, mask, mass, nspec)).float() * mask.unsqueeze(-1)

        def forward(self, mz, nl, it, ad, en, ins, mask, mass, nspec, codes):
            """[B, G]: the score of every candidate (joined codes [B, G, T])."""
            v = self.values(mz, nl, it, ad, en, ins, mask, mass, nspec)
            v = v.unsqueeze(1).expand(-1, codes.shape[1], -1, -1)
            idx = torch.stack([((codes >> first) & ((1 << nb) - 1)) + at for (_, first, nb, _), at in zip(xform.GROUPS3, _AT)], -1)
            return torch.gather(v, 3, idx).sum((-1, -2))                # one gather for every group's word

    return Judge3()


def encoder_state(folder, copy: str, member: int = 0) -> tuple[dict, str]:
    """(the state of one encoder, what it is) from an encoder run: its fold copy for X3's fold copy, its all copy for
    the all copy; of an ensemble's checkpoint, the encoder `member`."""
    import torch

    from casmi26.zero import ensemble

    path = Path(folder) / f"enc_{copy}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no {path.name} in {folder}: X3's {copy} copy starts from the encoder's {copy} copy")
    state = torch.load(path, map_location="cpu", weights_only=False)
    leaves = ensemble.leaves(state)
    if not 0 <= member < len(leaves):
        raise ValueError(f"{path} holds {len(leaves)} encoders, not a member {member}")
    leaf = leaves[member]
    names = state.get("names") or []
    name = names[member] if len(names) == len(leaves) else str(member)
    return leaf, f"{Path(folder).name}/{path.name} member {name} ({leaf.get('copy')} copy, step {leaf.get('step')})"


def start_from(model, leaf: dict) -> None:
    """E's weights into the body: every one but the heads X3 does not read."""
    sd = {k: v for k, v in leaf["model"].items() if k.split(".")[0] not in HEADS}
    model.body.load_state_dict(sd, strict=True)


# ---- what a copy is worth on molecules it did not train on --------------------------------------------------
def evaluate(model, xd: XData3, data: Data, which: np.ndarray, cfg: Config, dev, amp: bool, batch: int = 128) -> dict:
    """casmi26.zero.judge.evaluate for X3: the same queries, negatives and yardstick, the joined codes summed."""
    import torch

    from casmi26.zero import mine

    model.eval()
    got = {"rr": [], "first": [], "rr_hand": [], "first_hand": []}
    wins = {name: [[], []] for name in mine.KINDS.values()}
    blocks = []
    for k in which:
        rows, row_peaks, kind, blocked, codes = xd.block(int(k))
        libs, counts = np.unique(data.row_lib[rows], return_counts=True)
        pos = np.flatnonzero(data.row_lib[rows] == libs[np.argmax(counts)])[: cfg.max_spec]
        keep = np.r_[True, ~blocked[1:]]
        if keep.sum() < 2:
            continue
        starts = judge._offsets(row_peaks)[:-1]
        s = judge.tokens(data, rows[pos], starts[pos], cfg)
        peaks = np.concatenate([np.arange(a, a + n) for a, n in zip(starts[pos], row_peaks[pos])])
        blocks.append((s, codes[keep], kind[keep], judge.hand_made(data, rows[pos], codes[keep][:, peaks])))
    with torch.no_grad():
        for i in range(0, len(blocks), batch):
            part = blocks[i : i + batch]
            b = {k: torch.from_numpy(v).to(dev) for k, v in judge.collate([{**s, "codes": judge._NO_CODES} for s, *_ in part], 1).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                v = model.values(b["mz"], b["nl"], b["it"], b["ad"], b["en"], b["ins"], b["mask"], b["mass"], b["nspec"])
            v = v.float().cpu().numpy()
            for j, (s, codes, kind, hand) in enumerate(part):
                score = xform.total(v[j, : len(s["pk"])], codes[:, s["pk"]])
                for name, x in (("", score), ("_hand", hand)):
                    rr, first = judge._standing(x)
                    got[f"rr{name}"].append(rr); got[f"first{name}"].append(first)
                for code, name in mine.KINDS.items():
                    sel = kind == code
                    if sel.any():
                        for slot, x in enumerate((score, hand)):
                            wins[name][slot].append(float(np.mean((x[0] > x[sel]) + 0.5 * (x[0] == x[sel]))))
    model.train()
    n = len(got["rr"])
    return {"molecules": n, "mrr": float(np.mean(got["rr"])) if n else 0.0, "first": float(np.mean(got["first"])) if n else 0.0,
            "mrr_hand": float(np.mean(got["rr_hand"])) if n else 0.0, "first_hand": float(np.mean(got["first_hand"])) if n else 0.0,
            "beats": {name: {"judge": round(float(np.mean(w[0])), 4), "hand": round(float(np.mean(w[1])), 4), "molecules": len(w[0])}
                      for name, w in wins.items() if w[0]}}


def eval_line(tag: str, r: dict) -> str:
    return "ZJUDGE3" + judge.eval_line(tag, r)[len("ZJUDGE"):]


# ---- training -----------------------------------------------------------------------------------------------
def train(cache, xdata, form, out, copy: str = "fold", minutes: float = 30.0, steps: int = 0, workers: int = 8, seed: int = 0,
          cfg: Config | None = None, device: str | None = None, eval_minutes: float = 2.0, select: int = 2000, log_every: int = 200,
          enc=None, member: int = 0, no_form: bool = False, part: bool = False) -> dict:
    import torch

    if copy not in ("fold", "all"):
        raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
    cfg = replace(cfg or Config(), rich=1, shares=0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if copy == "all" and not steps and (out / "judge_fold.json").exists():       # as many steps as the fold copy chose
        steps = int(json.loads((out / "judge_fold.json").read_text())["best"]["step"])
        log(f"copy all: {steps:,} steps, the fold copy's choice")
    leaf = None
    if enc:
        leaf, what = encoder_state(enc, copy, member)
        cfg = replace(cfg, enc=dict(leaf["cfg"]), init=what)
    else:
        cfg = replace(cfg, enc=None, init="")
    if copy == "all" and (out / "judge_fold.json").exists():         # the two copies of a judge are one model
        was = json.loads((out / "judge_fold.json").read_text())
        if bool(was["cfg"].get("enc")) != bool(cfg.enc) or bool(was.get("no_form")) != bool(no_form):
            raise ValueError(f"the fold copy in {out} was {'started from an encoder' if was['cfg'].get('enc') else 'started from nothing'}"
                             f"{', without the formula' if was.get('no_form') else ''}: the all copy is trained the same way")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    data = Data(cache)
    xd = XData3(xdata, data, form, no_form, part)
    stream = judge.make_stream(xd, data, cfg, copy, seed)
    if part:
        stream.pool = stream.pool[stream.pool < xd.form_mols]
    if not len(stream.pool):
        raise RuntimeError(f"no molecule of {xdata} to train the {copy} copy on")
    role = data.mol_role[xd.mol]
    if copy == "fold" and not set(role[stream.pool]) <= {"train"}:
        raise RuntimeError(f"the fold copy would see molecules with roles {sorted(set(role[stream.pool]))}")
    rng = np.random.default_rng(seed)
    margin = np.flatnonzero(role == "margin")                        # as judge.train draws them: the molecules of X and X1
    sel = np.sort(rng.choice(margin, min(select, len(margin)), replace=False)) if copy == "fold" and len(margin) else np.zeros(0, np.int64)
    if part:
        sel = sel[sel < xd.form_mols]
    log(f"copy {copy} on {dev}: {len(stream.pool):,} molecules to train on of {len(xd):,}; selection {len(sel):,} margin molecules")
    model = build_model(cfg)
    if leaf is not None:
        start_from(model, leaf)
    model = model.to(dev)
    ema = copylib.deepcopy(model).requires_grad_(False)
    groups = []
    for part_name, scale in (("body", cfg.trunk_lr if leaf is not None else 1.0), ("head", 1.0)):
        named = [(n, p) for n, p in model.named_parameters() if (n.startswith("body.") == (part_name == "body"))]
        groups.append({"params": [p for n, p in named if p.ndim > 1], "weight_decay": cfg.wd, "base": cfg.lr * scale})
        groups.append({"params": [p for n, p in named if p.ndim <= 1], "weight_decay": 0.0, "base": cfg.lr * scale})
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg.lr, betas=(0.9, 0.98), fused=amp)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                                         multiprocessing_context="fork" if workers else None, pin_memory=amp)
    params = sum(p.numel() for p in model.parameters())
    ecfg = body_config(cfg)
    log(f"{params / 1e6:.2f}M parameters (body {ecfg.d} wide, {ecfg.layers} layers, {ecfg.heads} heads{', pair' if ecfg.pair else ''}), "
        f"batch {cfg.batch}, groups of {cfg.group}, {minutes:g} minutes" + (f" or {steps:,} steps" if steps else "")
        + f"; {xform.N_VALUES3} values a peak" + (" (the formula's bits all at 0)" if no_form else "")
        + (f"; the body starts from {cfg.init}, learning rate {cfg.lr * cfg.trunk_lr:.2g} (the head {cfg.lr:.2g})" if leaf is not None else "; the body starts from nothing"))
    meta = {k: data.meta[k] for k in ("libs", "adducts", "instruments", "clean") if k in data.meta}
    t0 = time.time()
    step, last_log, last_eval, curve, best = 0, t0, t0, [], {"score": -1.0, "step": 0}
    agg: dict = {}
    model.train()

    def state() -> dict:
        return {"schema": SCHEMA, "model": ema.state_dict(), "cfg": asdict(cfg), "step": step, "copy": copy, "seed": seed,
                "minutes": (time.time() - t0) / 60, "meta": meta, "frag": {"tol_da": frag.TOL_DA, "depth": frag.DEPTH}, "no_form": bool(no_form)}

    def save(path: Path) -> None:                                    # whole or not at all, also when the job is cut
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state(), tmp)
        tmp.replace(path)

    def check(tag: str) -> None:
        nonlocal best
        if copy == "all":
            return
        r = evaluate(ema, xd, data, sel, cfg, dev, amp) if len(sel) else {"molecules": 0}
        point = {"step": step, "minutes": round((time.time() - t0) / 60, 2), "score": r.get("mrr", float(step)), **{k: r.get(k) for k in ("first", "mrr_hand", "first_hand")}}
        curve.append(point)
        if point["score"] > best["score"]:
            best = {"score": point["score"], "step": step, "eval": r}
            save(out / "judge_fold.pt")
        if r["molecules"]:
            log(eval_line(f"{tag}, step {step:,}", r)[8:] + f" | best MRR {best['score']:.4f} at step {best['step']:,}")

    for batch in loader:
        elapsed = time.time() - t0
        if (steps and step >= steps) or (not steps and elapsed >= minutes * 60.0):
            break
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        warm = min(1.0, (step + 1) / max(1, cfg.warmup))
        for g in opt.param_groups:
            g["lr"] = g["base"] * warm
        loss, parts = judge.losses(model, b, cfg, amp)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is not a number at step {step}: {parts}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            w = min(cfg.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - w)
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + v
        agg["n"] = agg.get("n", 0) + 1
        now = time.time()
        if step % log_every == 0 or now - last_log > 120:
            n = max(1, agg.pop("n"))
            log(f"step {step:,} | {elapsed / 60:.1f} min | {step / max(elapsed, 1e-9):.1f} steps/s | " + ", ".join(f"{k} {v / n:.4f}" for k, v in agg.items()))
            agg, last_log = {}, now
        if now - last_eval > eval_minutes * 60.0:
            check("check")
            last_eval = time.time()
    check("end")
    res = {"copy": copy, "steps": step, "minutes": round((time.time() - t0) / 60, 2), "params": params, "cfg": asdict(cfg), "trained_on": int(len(stream.pool)),
           "seed": seed, "data": xd.info, "form": xd.form_info, "no_form": bool(no_form)}
    if copy == "all":
        save(out / "judge_all.pt")
        print(f"ZJUDGE3 copy all: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes: judge_all.pt (the model for Kaggle, "
              f"no offline number of its own)", flush=True)
    else:
        res.update(best=best, curve=curve)
        (out / "judge_fold.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"ZJUDGE3 copy fold: {step:,} steps on {len(stream.pool):,} molecules in {res['minutes']:.1f} minutes; kept step {best['step']:,}", flush=True)
        if best.get("eval", {}).get("molecules"):
            print(eval_line("the margin, the step kept", best["eval"]), flush=True)
    return res


# ---- a checkpoint at work -----------------------------------------------------------------------------------
class Scorer:
    """The values of a query's peaks from an X3 checkpoint, and the sum over a candidate's joined codes."""

    values = judge.Scorer.values                                     # the same pass over the query's tokens

    def __init__(self, ckpt, device: str | None = None):
        import torch

        self.dev = torch.device(device or "cpu")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("schema") != SCHEMA:
            raise ValueError(f"{ckpt} was written as {state.get('schema')}, this code reads {SCHEMA}")
        made = state.get("frag") or {}
        if made.get("tol_da") != frag.TOL_DA or made.get("depth") != frag.DEPTH:
            raise ValueError(f"{ckpt} was trained on codes cut as {made}, casmi26.zero.frag now cuts with {frag.TOL_DA} Da, depth {frag.DEPTH}")
        self.cfg = Config(**state["cfg"])
        self.rich, self.shares, self.n_values = True, None, xform.N_VALUES3
        self.no_form = bool(state.get("no_form"))
        self.model = build_model(self.cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.dev).eval()
        self.note = {"copy": state.get("copy"), "step": state.get("step"), "x3": 1, **({"no_form": 1} if self.no_form else {})}

    def score(self, rich: np.ndarray, fbits: np.ndarray, values: np.ndarray) -> np.ndarray:
        """[candidates]: X3's score from xrich's codes and the formula's bits [candidates, peaks] (xform.spectrum_codes,
        joined over the query's spectra in order) and the values of the query's peaks."""
        return xform.total(values, xform.join(rich, np.zeros_like(fbits) if self.no_form else fbits))


def compare(results) -> list[str]:
    """Lines that put judges side by side on their margin molecules: (name, folder) of judge_fold.json."""
    out = []
    for name, folder in results:
        f = Path(folder) / "judge_fold.json"
        if not f.exists():
            out.append(f"ZJUDGE3 compare {name}: no judge_fold.json in {folder}")
            continue
        r = json.loads(f.read_text())
        e = (r.get("best") or {}).get("eval") or {}
        if not e.get("molecules"):
            out.append(f"ZJUDGE3 compare {name}: no margin in {f}")
            continue
        out.append(f"ZJUDGE3 compare {name:>5}: {e['molecules']:,} margin molecules | first {e['first']:.1%} (intensity {e['first_hand']:.1%}) | "
                   f"MRR {e['mrr']:.4f} ({e['mrr_hand']:.4f}) | step {r['best']['step']:,} of {r['steps']:,} in {r['minutes']:.0f} min")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("form")
    f.add_argument("--cache", required=True); f.add_argument("--folds", required=True); f.add_argument("--neg", required=True)
    f.add_argument("--data", required=True); f.add_argument("--out", required=True); f.add_argument("--procs", type=int, default=1)
    f.add_argument("--limit", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True); t.add_argument("--data", required=True); t.add_argument("--form", required=True)
    t.add_argument("--out", required=True); t.add_argument("--copy", choices=("fold", "all"), default="fold")
    t.add_argument("--minutes", type=float, default=30.0); t.add_argument("--steps", type=int, default=0); t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--eval-minutes", type=float, default=2.0); t.add_argument("--select", type=int, default=2000)
    t.add_argument("--device", default=None); t.add_argument("--enc", default=None, help="the folder of an encoder run: the body starts from it")
    t.add_argument("--member", type=int, default=0); t.add_argument("--no-form", action="store_true")
    t.add_argument("--part", action="store_true", help="a folder of bits written with --limit (a rehearsal)")
    for name, kind in (("d", int), ("layers", int), ("heads", int), ("ff", int), ("batch", int), ("group", int), ("lr", float), ("trunk-lr", float),
                       ("warmup", int), ("max-tokens", int)):
        t.add_argument(f"--{name}", type=kind, default=None)
    c = sub.add_parser("compare")
    c.add_argument("pairs", nargs="+", help="NAME=FOLDER")
    a = ap.parse_args(argv)
    if a.cmd == "form":
        build_form(a.cache, a.folds, a.neg, a.data, a.out, a.procs, a.limit)
    elif a.cmd == "compare":
        print("\n".join(compare([p.split("=", 1) for p in a.pairs])), flush=True)
    else:
        over = {k: getattr(a, k) for k in ("d", "layers", "heads", "ff", "batch", "group", "lr", "trunk_lr", "warmup", "max_tokens") if getattr(a, k) is not None}
        train(a.cache, a.data, a.form, a.out, a.copy, a.minutes, a.steps, a.workers, a.seed, Config(**over), a.device, a.eval_minutes, a.select,
              enc=a.enc, member=a.member, no_form=a.no_form, part=a.part)


if __name__ == "__main__":
    cli()
