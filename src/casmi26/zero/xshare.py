"""What a simulator predicts on every peak of the judge's data (the judge X2 of the plan).

The judge X (casmi26.zero.judge) reads, for every candidate and every peak of the query, a code that says how a piece of
the candidate explains the peak. Here a simulator S (casmi26.zero.sim) adds what it predicts: for every candidate of the
judge's data, the spectrum it would give under the conditions of each spectrum of the query, laid on the measured peaks.
One byte per (candidate, peak), next to the codes (casmi26.zero.xrich.share_bytes): how much of the predicted spectrum
falls on the peak, and how much on no peak of that spectrum. A judge trained with `judge train --shares OUT` learns the
comparison that the simulator's cosine fixes by hand.

  two copies  x_share_fold.bin from the simulator's fold copy, x_share_all.bin from its all copy, of the same candidates.
              The judge's fold copy reads the first: nothing of the panel or its margin reaches it through the
              simulator's weights
  the leak    the simulator's fold copy trained on the spectra of the very molecules the judge's fold copy trains on:
              there its prediction for the answer is better than on a molecule neither has met. The ZXSHARE lines say
              by how much: the answer's cosine, and how often the cosine alone puts the answer first, on the molecules
              the simulator trained on and on the margin's. The judge's own measure, on the margin, stays honest
  cross-fit   the remedy (--halves A B): A is the same simulator trained without half 0 of the molecules, B without
              half 1 (casmi26.zero.sim half_of, `sim train --without-half`), two copies each. Every molecule is read by
              the half that never saw it: the fold file by the halves' fold copies, the all file by their all copies.
              The molecules the fold copy never trains on (the panel, the margin) keep the simulator's own fold copy
              in the fold file, as the bench will give them. The judge still stands next to the simulator itself
              (SIMDIR) on the bench and on Kaggle: the halves only write what it learns from
  goes on     the bytes are written molecule by molecule and marked every few minutes: a job that is cut goes on from
              the last mark when it is launched again
  on a GPU    the loader's workers cut the candidates, the two copies run on the GPU
  on the CPU  the workers do both, a core each (--device cpu)

    python -m casmi26.zero.xshare --cache CACHE --folds SPLIT --neg MINE --data XDATA --sim SIMDIR --out OUT
        [--halves DIR0 DIR1] [--workers 8] [--device cuda|cpu] [--limit N] [--amp 0]
XDATA: the folder of `judge data --rich`; SPLIT and MINE: what it was built from; SIMDIR holds sim_fold.pt and
sim_all.pt. --limit N: the first N molecules only, to time the pass (a judge refuses such a folder). Writes
OUT/x_share_fold.bin and OUT/x_share_all.bin, then OUT/x_share.json, last (a folder without it is not whole; with the
same data, checkpoints and options it is kept). Lines to read: ZXSHARE.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from casmi26.zero import frag, judge, xrich
from casmi26.zero import sim as zsim
from casmi26.zero.encoder import PANEL, Data
from casmi26.zero.simspec import _file_id, sim_name

SCHEMA = "zero-xshare-1"
COPIES = ("fold", "all")
STATS = 2                 # per molecule and copy: the answer's cosine, and whether the cosine alone puts it first
_W: dict = {}             # what the workers read (set before they fork)


def log(message: str) -> None:
    print(f"[zxs {time.strftime('%H:%M:%S')}] {message}", flush=True)


def plan(k: int) -> dict:
    """The candidates of molecule k of the data, cut as the simulator cuts them and laid as the data lay them, and the
    batches to run (casmi26.zero.sim.peak_plan)."""
    w = _W
    xd, data, cand, cfg = w["xd"], w["data"], w["cand"], w["cfg"]
    i = int(xd.mol[k])
    a, b = cand["neg_off"][i], cand["neg_off"][i + 1]
    smiles = [cand["truth"][i], *cand["neg_smiles"][a:b]]
    kinds = np.r_[0, cand["neg_kind"][a:b]].astype(np.uint8)
    want = xd.kind[xd.cand_off[k] : xd.cand_off[k + 1]]
    structs = [zsim.struct_of(x, cfg) if isinstance(x, str) else None for x in smiles]
    keep = np.array([s is not None for s in structs], bool)          # the data keep the candidates that can be cut
    if not np.array_equal(kinds[keep], want):                        # the simulator reads fewer: the judge's own rule
        keep = np.array([len(frag.pieces(x)) > 0 for x in smiles], bool)
        if not np.array_equal(kinds[keep], want):
            raise ValueError(f"{int(keep.sum())} of its {len(smiles)} candidates can be cut (kinds {np.bincount(kinds[keep], minlength=5).tolist()}) and "
                             f"the data hold {len(want)} (kinds {np.bincount(want, minlength=5).tolist()})")
    rows = xd.rows[xd.row_off[k] : xd.row_off[k + 1]]
    return zsim.peak_plan([s for s, kept in zip(structs, keep) if kept], frag.spectra_of(data, rows), data.row_energy[rows], data.row_inst[rows],
                          cfg, w["batch"])


def finish(models: list, p: dict, dev, amp: bool = False) -> tuple:
    """(the bytes [copies, candidates, peaks] uint8, [copies, STATS] float32) of a plan."""
    share, lost, cos = zsim.peak_run(models, p, dev, amp)
    by = np.stack([xrich.share_bytes(share[m], lost[m], p["sizes"]) for m in range(len(models))])
    n = np.isfinite(cos).sum(2)
    mean = np.where(n > 0, np.nansum(cos, 2) / np.maximum(n, 1), np.nan)      # [copies, candidates] over the spectra asked
    stat = np.full((len(models), STATS), np.nan, np.float32)
    for m in range(len(models)):
        others = mean[m, 1:][np.isfinite(mean[m, 1:])]
        if np.isfinite(mean[m, 0]):
            stat[m, 0] = mean[m, 0]
            if len(others):
                stat[m, 1] = float(mean[m, 0] > others.max())
    return by, stat


def _job(k: int):
    try:
        p = plan(k)
        if _W["sets"] is not None:                                   # on the CPU the worker runs the two copies as well
            return k, finish(_W["sets"][int(_W["which"][k])], p, _W["dev"])
        p["batches"] = [(part, zsim.to_torch(b)) for part, b in p["batches"]]
        return k, p
    except Exception as err:  # noqa: BLE001  (one molecule that breaks must not cost the hours of the others)
        return k, f"{type(err).__name__}: {err}"


def _same(x):
    return x


def _one_thread(_):
    import torch

    torch.set_num_threads(1)


def signature(xd, sim_dir, limit: int, amp: bool, halves=None) -> dict:
    return {"schema": SCHEMA, "data": {k: xd.info.get(k) for k in judge.SHARE_KEYS}, "sim": [_file_id(Path(sim_dir) / f"sim_{c}.pt") for c in COPIES],
            "limit": int(limit), "amp": int(bool(amp)),
            **({"halves": [[_file_id(Path(h) / f"sim_{c}.pt") for c in COPIES] for h in halves]} if halves else {})}


def read_halves(halves, cut: str) -> list:
    """[half][copy] the simulators of a cross-fit: halves[0] trained without half 0 of the molecules, halves[1] without
    half 1, cut as the simulator itself."""
    if len(halves) != 2:
        raise ValueError(f"a cross-fit has two halves (--halves DIR0 DIR1), not {len(halves)}")
    out = []
    for h, folder in enumerate(halves):
        folder, pair = Path(folder), []
        for c in COPIES:
            if not (folder / f"sim_{c}.pt").is_file():
                raise FileNotFoundError(f"no sim_{c}.pt in {folder}: a half of the cross-fit has two copies, as the simulator")
            sc = zsim.Scorer(folder / f"sim_{c}.pt", "cpu")
            if sc.without != h:
                was = "on every molecule" if sc.without is None else f"without half {sc.without}"
                raise ValueError(f"sim_{c}.pt in {folder} was trained {was}: the molecules of half {h} are read by a simulator that never saw "
                                 f"them (sim train --without-half {h})")
            if sc.note.get("copy") != c:
                raise ValueError(f"sim_{c}.pt in {folder} is the simulator's {sc.note.get('copy')} copy")
            if sc.cut != cut:
                raise ValueError(f"sim_{c}.pt in {folder} cuts its structures differently from the simulator: not a half of it")
            pair.append(sc)
        out.append(pair)
    return out


def summary(stat: np.ndarray, done: np.ndarray, xd, data) -> dict:
    """The answer's cosine, and how often the cosine alone puts it first, by what the simulator's fold copy knows of the
    molecule: `trained` (its own training molecules), `margin`, `panel`."""
    role = data.mol_role[xd.mol]
    trained = data.mol_trainable[xd.mol]
    groups = {"trained": trained, "margin": (role == "margin") & ~trained, "panel": np.isin(role, PANEL) & ~trained}
    out = {}
    for m, copy in enumerate(COPIES):
        out[copy] = {}
        for name, mask in groups.items():
            s = stat[done & mask, m]
            ok = np.isfinite(s[:, 0])
            first = s[ok & np.isfinite(s[:, 1]), 1]
            out[copy][name] = {"molecules": int(ok.sum()), "cos": round(float(s[ok, 0].mean()), 4) if ok.any() else None,
                               "first": round(float(first.mean()), 4) if len(first) else None}
    return out


def lines(info: dict) -> list:
    def cell(g: dict, key: str, pct: bool = False) -> str:
        return "none" if g.get(key) is None else f"{g[key]:.1%}" if pct else f"{g[key]:.3f}"

    s, hv = info["sim"], info.get("halves")
    out = [f"ZXSHARE the simulator {s['name']} (fold copy at step {s['fold'].get('step')}, all copy at step {s['all'].get('step')}) on "
           f"{info['done']:,} molecules of the judge's data, {info['candidates']:,} candidates, {info['bytes'] / 1e6:,.0f} MB a copy; "
           f"{info['broken']:,} molecules broke and say nothing; {info['seconds'] / 60:.1f} minutes"
           + (f"; the first {info['limit']:,} molecules only: a timing, not a folder to train on" if info.get("limit") else "")]
    if hv:
        out.append(f"ZXSHARE cross-fit: every molecule is read by the half of the simulator that never saw it ({hv['names'][0]} for the "
                   f"{hv['molecules'][0]:,} molecules of half 0, {hv['names'][1]} for the {hv['molecules'][1]:,} of half 1; fold copies at steps "
                   f"{hv['steps'][0][0]} and {hv['steps'][1][0]}, all copies at {hv['steps'][0][1]} and {hv['steps'][1][1]}); in the fold file the "
                   f"panel and the margin are read by {s['name']} itself, as on the bench")
    f = info["answer"]["fold"]
    out.append(f"ZXSHARE fold copy, the answer's cosine: {cell(f['trained'], 'cos')} on the {f['trained']['molecules']:,} molecules "
               + ("the judge trains on, each read by the half that never saw it" if hv else "its simulator trained on")
               + f", {cell(f['margin'], 'cos')} on the {f['margin']['molecules']:,} of the margin, {cell(f['panel'], 'cos')} on the {f['panel']['molecules']:,} of the panel")
    out.append(f"ZXSHARE fold copy, the answer first by the cosine alone: {cell(f['trained'], 'first', True)} | {cell(f['margin'], 'first', True)} | "
               f"{cell(f['panel'], 'first', True)} (trained on | margin | panel: the judge's fold copy trains on the first and is asked about the others; "
               + ("with the halves the first is read as the others are: it should stand near them, a little under since a half learnt from fewer molecules)"
                  if hv else "the further apart, the more it is told to trust the simulator)"))
    a = info["answer"]["all"]
    out.append(f"ZXSHARE all copy, the answer's cosine: {cell(a['trained'], 'cos')} | {cell(a['margin'], 'cos')} | {cell(a['panel'], 'cos')}; first by the "
               f"cosine alone: {cell(a['trained'], 'first', True)} | {cell(a['margin'], 'first', True)} | {cell(a['panel'], 'first', True)} "
               + ("(every molecule read by the half that never saw it)" if hv else "(it trained on all three)"))
    b = info["share"]
    out.append(f"ZXSHARE bytes of the fold copy: the simulator puts something on {b['answer']:.1%} of the answer's peaks and on {b['others']:.1%} of the "
               f"other candidates'; it says nothing of {b['silent']:.2%} of the (candidate, spectrum) pairs")
    if info.get("broken_first"):
        out.append("ZXSHARE warning, the first molecules that broke: " + " | ".join(info["broken_first"]))
    if info.get("limit") and info.get("rate"):
        whole = info["molecules"] / info["rate"] / 60
        out.append(f"ZXSHARE timing: {info['rate']:.2f} molecules a second with {info['workers']} workers on {info['device']}: the whole pass, "
                   f"{info['molecules']:,} molecules, about {int(whole // 60)} h {int(whole % 60):02d} min")
    out.append(f"ZXSHARE written to {info['out']}")
    return out


def run(cache, folds, neg, xdata, sim_dir, out, workers: int = 0, device: str | None = None, limit: int = 0, batch: int = 64, amp: bool = False,
        every: float = 300.0, in_main: bool | None = None, halves=None) -> dict:
    """in_main: whether the two copies run in this process (the workers only cut) or in the workers; None: here on a
    GPU, in the workers on the CPU. halves: the folders of the two halves of a cross-fit of the simulator (the first
    trained without half 0 of the molecules, the second without half 1): every molecule is read by the half that never
    saw it."""
    import torch

    start = time.time()
    cache, sim_dir, out = Path(cache), Path(sim_dir), Path(out)
    for c in COPIES:
        if not (sim_dir / f"sim_{c}.pt").is_file():
            raise FileNotFoundError(f"no sim_{c}.pt in {sim_dir}: the judge's two copies read the simulator's two copies")
    data = Data(cache)
    xd = judge.XData(xdata, data)
    if not xd.rich:
        raise ValueError(f"the simulator's bytes go next to rich codes, and {xdata} was built without them (judge data --rich)")
    halves = [Path(h) for h in halves] if halves else None
    sig = signature(xd, sim_dir, limit, amp, halves)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "x_share.json").exists():
        old = json.loads((out / "x_share.json").read_text())
        if old.get("signature") == sig:
            log(f"{out} was written from the same data, simulator and options: kept")
            for line in lines(old):
                print(line, flush=True)
            return old
        (out / "x_share.json").unlink()
    scorers = [zsim.Scorer(sim_dir / f"sim_{c}.pt", "cpu") for c in COPIES]     # read on the CPU: the workers fork before any GPU is touched
    if scorers[0].cut != scorers[1].cut:
        raise ValueError(f"the two copies in {sim_dir} cut their structures differently: they are not copies of one simulator")
    for c, sc in zip(COPIES, scorers):
        if sc.note.get("copy") != c:
            raise ValueError(f"sim_{c}.pt in {sim_dir} is the simulator's {sc.note.get('copy')} copy: the judge's {c} copy must not read what it predicts")
        if sc.without is not None:
            raise ValueError(f"sim_{c}.pt in {sim_dir} was trained without half {sc.without} of the molecules: a half of a cross-fit (--halves), "
                             "not the simulator the judge stands next to on the bench and on Kaggle")
    cfg = scorers[0].cfg
    hs = read_halves(halves, scorers[0].cut) if halves else None
    prints = {c: zsim.fingerprint(sc.model) for c, sc in zip(COPIES, scorers)}   # the judge will take no other simulator at its side
    cand = judge.candidates(data, folds, neg)
    cand.pop("names")
    n_all = 1 + np.diff(cand["neg_off"])[xd.mol]
    if (n_all < xd.n_cand).any():
        k = int(np.flatnonzero(n_all < xd.n_cand)[0])
        raise ValueError(f"{int((n_all < xd.n_cand).sum()):,} molecules of {xdata} hold more candidates than {neg} gives them (the first: "
                         f"{data.mols['mol'].iloc[int(xd.mol[k])]}, {int(xd.n_cand[k])} against {int(n_all[k])}): other negatives than the data were built on")
    n = len(xd)
    off = zsim._offsets(xd.n_cand * xd.n_peaks)                      # a byte per (candidate, peak), molecule after molecule: as the codes
    total = int(off[-1])
    if not total:
        raise ValueError(f"{xdata} holds no peak: nothing for a simulator to say")
    part, f_done, f_stat = out / "x_share_part.json", out / "x_share_done.npy", out / "x_share_stat.npy"
    files = {c: out / f"x_share_{c}.bin" for c in COPIES}
    again = (part.exists() and json.loads(part.read_text()).get("signature") == sig and f_done.exists() and f_stat.exists()
             and all(f.exists() and f.stat().st_size == total for f in files.values()))
    if again:
        done, stat = np.load(f_done), np.load(f_stat)
        again = len(done) == n and stat.shape == (n, len(COPIES), STATS)
    if not again:
        done, stat = np.zeros(n, bool), np.full((n, len(COPIES), STATS), np.nan, np.float32)
        part.unlink(missing_ok=True)
    mm = {c: np.memmap(files[c], np.uint8, "r+" if again else "w+", shape=(total,)) for c in COPIES}   # new: zeros, "the simulator says nothing"
    part.write_text(json.dumps({"signature": sig}) + "\n")
    todo = np.flatnonzero(~done & (np.arange(n) < limit if limit else True))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    here = dev.type == "cuda" if in_main is None else bool(in_main)
    sets, which = [[sc.model.eval() for sc in scorers]], np.zeros(n, np.int64)   # the models a molecule is read by: [fold file, all file]
    half = None
    if hs:
        half = zsim.half_of(data.mols["mol"])[xd.mol].astype(np.int64)
        sets = []
        for h in (0, 1):                                             # 2 h: a molecule the fold copy never trains on; 2 h + 1: one it trains on
            sets += [[scorers[0].model.eval(), hs[h][1].model.eval()], [hs[h][0].model.eval(), hs[h][1].model.eval()]]
        which = 2 * half + data.mol_trainable[xd.mol].astype(np.int64)
    _W.update(xd=xd, data=data, cand=cand, cfg=cfg, batch=batch, sets=None if here else sets, which=which, dev=torch.device("cpu"))
    if dev.type == "cuda":
        sets = [[m.to(dev) for m in one] for one in sets]
    log(f"{n:,} molecules, {int(xd.n_cand.sum()):,} candidates, {total / 1e6:,.0f} MB a copy; " + (f"{int(done.sum()):,} written by an earlier run; " if again else "")
        + f"{len(todo):,} to do on {dev} with {workers} workers (" + ("they cut, this process predicts" if here else "they cut and predict, a core each")
        + f"); simulator {sim_name(sim_dir)}" + (f": {scorers[0].note['options']}" if scorers[0].note.get("options") else "")
        + (f"; cross-fit: the molecules of half 0 are read by {sim_name(halves[0])}, those of half 1 by {sim_name(halves[1])}" if hs else ""))

    class Jobs(torch.utils.data.Dataset):
        def __len__(self):
            return len(todo)

        def __getitem__(self, j):
            return _job(int(todo[j]))

    def mark() -> None:                                              # the bytes first, then the list of what is whole
        for c in COPIES:
            mm[c].flush()
        for f, arr in ((f_stat, stat), (f_done, done)):
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            os.replace(tmp, f)

    broken, hist = [], np.zeros((2, 16), np.int64)                   # the fold copy's share steps: the answer's, the others'
    silent, pairs = 0, 0
    t0 = last = time.time()
    loader = torch.utils.data.DataLoader(Jobs(), batch_size=None, shuffle=False, num_workers=workers, collate_fn=_same,
                                         prefetch_factor=4 if workers else None, worker_init_fn=_one_thread)
    try:
        for seen, (k, got) in enumerate(loader, 1):
            if isinstance(got, str):
                broken.append(f"{data.mols['mol'].iloc[int(xd.mol[k])]}: {got}")
                if len(broken) > max(20, 0.02 * seen):
                    raise RuntimeError(f"{len(broken):,} of the first {seen:,} molecules broke, the first: " + " | ".join(broken[:3]))
            else:
                by, st = finish(sets[int(which[k])], got, dev, amp) if here else got
                if by.shape[1:] != (int(xd.n_cand[k]), int(xd.n_peaks[k])):
                    raise RuntimeError(f"the bytes of {data.mols['mol'].iloc[int(xd.mol[k])]} are {by.shape[1:]}, the data lay ({int(xd.n_cand[k])}, {int(xd.n_peaks[k])})")
                for m, c in enumerate(COPIES):
                    mm[c][off[k] : off[k + 1]] = by[m].ravel()
                stat[k] = st
                hist[0] += np.bincount(by[0, 0] & 15, minlength=16)
                hist[1] += np.bincount((by[0, 1:] & 15).ravel(), minlength=16)
                sizes = xd.row_peaks[xd.row_off[k] : xd.row_off[k + 1]].astype(np.int64)
                first = (np.cumsum(sizes) - sizes)[sizes > 0]              # a spectrum's first peak carries its `lost` step, as every other
                silent += int(((by[0][:, first] >> 4) == 0).sum())
                pairs += by.shape[1] * len(first)
            done[k] = True
            if time.time() - last > every:
                mark()
                last = time.time()
                rate = seen / max(last - t0, 1e-9)
                log(f"{seen:,} of {len(todo):,} molecules; {rate:.1f} a second; about {(len(todo) - seen) / max(rate, 1e-9) / 60:.0f} minutes to go; {len(broken):,} broke")
    finally:
        mark()
        _W.clear()
    del mm
    info = {"schema": SCHEMA, "data": sig["data"], "limit": int(limit), "molecules": n, "done": int(done.sum()), "candidates": int(xd.n_cand.sum()),
            "bytes": total, "broken": len(broken), "broken_first": broken[:3],
            "sim": {"name": sim_name(sim_dir), "cut": zsim.cut_of(cfg), **{c: {"copy": sc.note.get("copy"), "step": sc.note.get("step"), "weights": prints[c],
                                                                              **({"options": sc.note["options"]} if sc.note.get("options") else {}),
                                                                              **({"halves": [sim_name(h) for h in halves]} if hs else {})}
                                                                          for c, sc in zip(COPIES, scorers)}},
            **({"halves": {"names": [sim_name(h) for h in halves], "salt": zsim.HALF_SALT,
                           "steps": [[sc.note.get("step") for sc in pair] for pair in hs],
                           "weights": [[zsim.fingerprint(sc.model) for sc in pair] for pair in hs],
                           "molecules": [int((half == h).sum()) for h in (0, 1)]}} if hs else {}),
            "answer": summary(stat, done, xd, data),
            "share": {"answer": float(hist[0, 1:].sum() / max(1, hist[0].sum())), "others": float(hist[1, 1:].sum() / max(1, hist[1].sum())),
                      "silent": float(silent / max(1, pairs))},
            "rate": round(len(todo) / max(time.time() - t0, 1e-9), 3), "workers": int(workers), "device": str(dev),
            "seconds": round(time.time() - start, 1), "out": str(out), "signature": sig}
    if not limit and info["done"] != n:
        raise RuntimeError(f"{n - info['done']:,} molecules are not written: launch it again, it goes on from the last mark")
    (out / "x_share.json").write_text(json.dumps(info, indent=1, default=float) + "\n")     # written last: a folder with it is whole
    for f in (part, f_done):
        f.unlink(missing_ok=True)
    for line in lines(info):
        print(line, flush=True)
    return info


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--folds", required=True); ap.add_argument("--neg", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--sim", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--device", default=None); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--amp", type=int, default=0); ap.add_argument("--every", type=float, default=300.0)
    ap.add_argument("--halves", nargs=2, default=None, metavar=("DIR0", "DIR1"),
                    help="a cross-fit: the simulator trained without half 0 of the molecules and the one without half 1; each molecule is read by the one that never saw it")
    a = ap.parse_args(argv)
    run(a.cache, a.folds, a.neg, a.data, a.sim, a.out, a.workers, a.device, a.limit, a.batch, bool(a.amp), a.every, halves=a.halves)


if __name__ == "__main__":
    cli()
