"""DreaMS's column: a head of ours on DreaMS's frozen embeddings (casmi26.zero.dreams), measured after the K ranker.

Head     a query's spectra that DreaMS reads (positive, precursor up to 1000, 3 peaks or more) are pooled (the mean of
         their embeddings, as casmi26.zero.dreams embed wrote them, and the share of the query they are), and a small
         network turns that into one logit per fingerprint bit (casmi26.zero.fp), taught with the bits of the molecule's
         parent, as the encoder is. The fold copy learns on the molecules of role train only: the panel and its margin
         are never seen. Each step a molecule is read through a random handful of its spectra (up to MAX_SPEC), as a
         query is; a held-out share of the training molecules picks the epoch.
Column   d of a candidate: its fingerprint against the head's logits (f . z, the encoder's fp score). A query DreaMS
         cannot read has no value: no evidence, not evidence against.
Measure  as casmi26.zero.pubcol measures its column, with its code: after the K ranker, a x the ranker's score + w x (d
         - the set's mean) + w_z x (d's z in the set), three numbers fitted out of fold, then the softmax inside the set
         and the same gate. DreaMS's weights learnt from spectra without structures, so no role is flattered: the
         numbers are fitted on silver, gold, bronze and every role, each measured on every role (ZDCOL lines).

    python -m casmi26.zero.dcol train --emb EMB --cache CACHE --out OUT [--copy fold|all] [--epochs 40] [--device cuda]
writes OUT/head_<copy>.pt and, for the fold copy, OUT/panel_pred_fold.npz (mol, z: the logits of every panel and margin
molecule whose query DreaMS reads).
    python -m casmi26.zero.dcol measure --rank RANK --pred OUT/panel_pred_fold.npz --cache CACHE --folds SPLIT --lanes BENCH --out OUT
writes OUT/dcol.json and OUT/dcol_rows.parquet; the log ends with the lines to read (ZDCOL).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import fp as zfp

SCHEMA = "zero-dcol-1"
MAX_SPEC = 8
HIDDEN = 1024
HOLD = 0.05


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _net(dims: int, hidden: int = HIDDEN, drop: float = 0.2):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(dims + 1, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Dropout(drop), nn.Linear(hidden, zfp.NBITS))


class Emb:
    """DreaMS's embeddings of the cache's rows, held in memory, with the rows of every molecule it reads."""

    def __init__(self, emb_dir, data):
        emb_dir = Path(emb_dir)
        self.info = json.loads((emb_dir / "emb.json").read_text())
        self.ok = np.load(emb_dir / "ok.npy")
        if len(self.ok) != len(data.row_mol):
            raise ValueError(f"{emb_dir} holds {len(self.ok):,} rows and the cache {data.cache} {len(data.row_mol):,}: "
                             "not the cache the embeddings were made of (casmi26.zero.dreams embed with this cache)")
        self.x = np.asarray(np.load(emb_dir / "emb.npy", mmap_mode="r"), np.float16)
        self.dims = int(self.x.shape[1])
        self.scale = float(np.sqrt(np.mean(np.asarray(self.x[np.flatnonzero(self.ok)[::97]], np.float32) ** 2))) or 1.0

    def pool(self, rows: np.ndarray, of: int) -> np.ndarray | None:
        """The input of one query: the mean of the embeddings of its rows DreaMS read, and their share of the query."""
        rows = np.asarray(rows, np.int64)
        mine = rows[self.ok[rows]]
        if not len(mine):
            return None
        v = np.asarray(self.x[mine], np.float32).mean(0) / self.scale
        return np.concatenate([v, [len(mine) / max(of, 1)]]).astype(np.float32)


def _targets(data, cache) -> np.ndarray:
    fps = np.load(Path(cache) / "known_fp.npy", mmap_mode="r")
    return fps, data.mol_known


def train(emb_dir, cache, out, copy: str = "fold", epochs: int = 40, batch: int = 512, lr: float = 1e-3, device: str = "cpu",
          seed: int = 0) -> dict:
    import torch

    from casmi26.zero.encoder import Data

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = Data(cache)
    e = Emb(emb_dir, data)
    fps, known = _targets(data, cache)
    n_mol = len(data.mols)
    ok_rows = [None] * n_mol
    counts = np.zeros(n_mol, np.int64)
    for m in range(n_mol):
        r = data.rows_of(m)
        counts[m] = len(r)
        ok_rows[m] = r[e.ok[r]]
    has = np.array([len(r) > 0 for r in ok_rows]) & (known >= 0)
    allowed = has if copy == "all" else has & (data.mol_role == "train")
    pool = np.flatnonzero(allowed)
    rng.shuffle(pool)
    n_hold = max(int(len(pool) * HOLD), 1)
    hold, learn = pool[:n_hold], pool[n_hold:]
    _log(f"{copy} copy: {len(learn):,} molecules to learn from, {len(hold):,} held out to pick the epoch; DreaMS reads {int(has.sum()):,} "
         f"of {n_mol:,} molecules; {e.dims} dims", start)

    def inputs(mols, draw: bool):
        x = np.zeros((len(mols), e.dims + 1), np.float32)
        for j, m in enumerate(mols):
            r = ok_rows[m]
            if draw:
                k = int(rng.integers(1, min(len(r), MAX_SPEC) + 1))
                r = rng.choice(r, size=k, replace=False)
                x[j] = e.pool(r, k + int(rng.integers(0, 3)))
            else:
                q = data.query_rows(int(m), MAX_SPEC)
                got = e.pool(q, len(q)) if len(q) else None
                x[j] = got if got is not None else e.pool(r[:MAX_SPEC], min(len(r), MAX_SPEC))
        y = zfp.unpack(np.asarray(fps[known[mols]])).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)

    if device == "cuda":                                       # the GPU with the most free memory (casmi26.zero.dreams)
        from casmi26.zero.dreams import pick_device

        device = pick_device(device)
    dev = torch.device(device if not device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    net = _net(e.dims).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, -(-len(learn) // batch)))
    lossf = torch.nn.BCEWithLogitsLoss()
    hx, hy = inputs(hold, draw=False)
    best, best_state, history = float("inf"), None, []
    for ep in range(epochs):
        net.train()
        order = rng.permutation(learn)
        tot = 0.0
        for s in range(0, len(order), batch):
            x, y = inputs(order[s : s + batch], draw=True)
            loss = lossf(net(x.to(dev)), y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(x)
        net.eval()
        with torch.no_grad():
            hl = float(lossf(net(hx.to(dev)), hy.to(dev)))
        history.append((round(tot / max(len(learn), 1), 5), round(hl, 5)))
        if hl < best:
            best, best_state, best_ep = hl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep + 1
        if ep % 5 == 4 or ep == epochs - 1:
            _log(f"epoch {ep + 1}: loss {tot / max(len(learn), 1):.4f}, held out {hl:.4f} (best {best:.4f} at epoch {best_ep})", start)
    net.load_state_dict(best_state)
    net.eval()
    info = {"schema": SCHEMA, "copy": copy, "dims": e.dims, "hidden": HIDDEN, "max_spec": MAX_SPEC, "scale": e.scale, "epochs": epochs,
            "best_epoch": best_ep, "held_out_loss": round(best, 5), "history": history, "learn": int(len(learn)), "held_out": int(len(hold)),
            "emb": e.info, "seconds": None}
    torch.save({"state": best_state, "info": info}, out / f"head_{copy}.pt")
    if copy == "fold":                                         # the panel and its margin, read as their queries
        panel = np.flatnonzero(data.mol_role != "train")
        z, mols = [], []
        with torch.no_grad():
            for s in range(0, len(panel), 1024):
                xs, ms = [], []
                for m in panel[s : s + 1024]:
                    q = data.query_rows(int(m), MAX_SPEC)
                    v = e.pool(q, len(q)) if len(q) else None
                    if v is not None:
                        xs.append(v); ms.append(m)
                if xs:
                    z.append(net(torch.from_numpy(np.stack(xs)).to(dev)).float().cpu().numpy().astype(np.float16))
                    mols += ms
        z = np.concatenate(z) if z else np.zeros((0, zfp.NBITS), np.float16)
        np.savez(out / "panel_pred_fold.npz", mol=np.asarray(data.mols["mol"].to_numpy(dtype=object)[mols], dtype=str), z=z)
        info["panel"] = {"molecules": int(len(panel)), "read": int(len(mols))}
        _log(f"panel and margin: {len(mols):,} of {len(panel):,} molecules have a query DreaMS reads", start)
        # how the head ranks the answer among its own molecule's decoys of the held-out bits: the bits' AUC on the panel
        y = zfp.unpack(np.asarray(fps[known[np.asarray(mols)]])).astype(bool) if mols else np.zeros((0, zfp.NBITS), bool)
        if len(y):
            zz = z.astype(np.float32)
            pos, neg = zz[y], zz[~y]
            sample = np.random.default_rng(1)
            a, b = sample.choice(pos, 200_000), sample.choice(neg, 200_000)
            info["panel"]["bit_auc"] = round(float((a > b).mean() + 0.5 * (a == b).mean()), 4)
    info["seconds"] = round(time.time() - start, 1)
    (out / f"head_{copy}.json").write_text(json.dumps(info, indent=1) + "\n")
    _log(f"ZDCOL head {copy}: best epoch {best_ep} of {epochs}, held-out loss {best:.4f}"
         + (f"; panel: {info['panel']['read']:,} of {info['panel']['molecules']:,} read, bits AUC {info['panel'].get('bit_auc')}" if "panel" in info else ""),
         start)
    return info


# ---- the measure ---------------------------------------------------------------------------------------
def values(pred, k, procs: int = 1) -> tuple[np.ndarray, dict]:
    """d of every row of the K sets (NaN where the query has no prediction)."""
    from casmi26.zero import lanes

    p = np.load(pred)
    at = {m: i for i, m in enumerate(p["mol"].astype(str))}
    z = p["z"]
    t = k.t
    smiles = t["smiles"].to_numpy(dtype=object)
    uniq, inv = np.unique(smiles.astype(str), return_inverse=True)
    fps, ok = zfp.packed_many(list(uniq), procs)
    d = np.full(len(t), np.nan)
    mol = t["mol"].astype(str).to_numpy()
    for m, idx in pd.Series(np.arange(len(t))).groupby(mol):
        i = at.get(m)
        if i is None:
            continue
        idx = idx.to_numpy()
        f = inv[idx]
        good = ok[f]
        d[idx[good]] = lanes.fp_scores(fps[f[good]], z[i].astype(np.float32))
    found = {"rows": int(len(t)), "with_value": round(float(np.isfinite(d).mean()), 4) if len(d) else 0.0,
             "molecules": int(len(set(mol))), "molecules_read": int(len(set(mol) & set(at)))}
    return d, found


def measure(rank_dir, pred, folds, lanes_dir, out, procs: int = 1, seed: int = 0) -> dict:
    from casmi26.zero import gate, rank
    from casmi26.zero import pubcol as pc

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    if "K" not in sets or kag["K"]["by"] != "ranker":
        raise SystemExit(f"ZDCOL FAILED: Phase 1 in {rank_dir} has no ranker of the set K")
    k = sets["K"]
    kinds = [x for x in ("K", "P") if x in sets]
    parts = {x: (sets[x], scores[x][kag[x]["by"]], float(kag[x]["temperature"] or 1.0)) for x in kinds}
    priors = {x: float(kag["priors"].get(x, 0.0)) for x in kinds}
    judge = rank.Judge(folds, lanes_dir, t, procs)
    d, found = values(pred, k, procs)
    pd.DataFrame({"mol": k.t["mol"].astype(str).to_numpy(), "key14": k.t["key14"].astype(str).to_numpy(), "d": d}).to_parquet(out / "dcol_rows.parquet", index=False)
    col = pc.Column(k, parts["K"][1], d, parts["K"][2])
    _log(f"column: {found['with_value']:.1%} of {found['rows']:,} K candidates have a value ({found['molecules_read']:,} of "
         f"{found['molecules']:,} molecules have a query DreaMS reads)", start)
    res = {"schema": SCHEMA, "variants": {}, "found": found, "rank": str(rank_dir), "phase1": gate.mark(report), "pred": str(pred)}

    def run_one(name, score, temp):
        rows = rank.gated([(k, score, temp), *(parts[x] for x in kinds if x != "K")], priors)
        r = judge(rows, name)
        res["variants"][name] = r
        print(rank.line(name, r).replace(f"ZRANK {name:24}", f"ZDCOL {name:34}", 1), flush=True)
        return r

    main = run_one("main (phase 1)", col.score, col.temp)
    rng = np.random.default_rng(seed)
    fits = {}
    for on in ("every", "silver", "gold", "bronze"):
        chosen = k.use if on == "every" else k.use & (k.role == on)
        if int(chosen.sum()) < pc.MIN_SETS:
            continue
        s_a, _, a_all = col.out_of_fold(free=(True, False, False), sets=chosen)
        alone = run_one(f"main, a fitted on {on}", s_a, 1.0)
        s_c, c_fold, c_all = col.out_of_fold(sets=chosen)
        with_c = run_one(f"with DreaMS, fitted on {on}", s_c, 1.0)
        fits[on] = {"sets": int(chosen.sum()), "theta": dict(zip(pc.TERMS, (round(float(v), 6) for v in c_all))),
                    "theta_by_fold": {str(f): [round(float(v), 6) for v in th] for f, th in c_fold.items()},
                    "first": col.first(s_c),
                    "changes": {"column": {role: rank.change(with_c, alone, role) for role in pc.ROLES if role in with_c["board"]},
                                "against phase 1": {role: rank.change(with_c, main, role) for role in pc.ROLES if role in with_c["board"]}}}
        if on == "every":
            s_x, _, _ = col.out_of_fold(g=col.shuffled(rng), sets=chosen)
            control = run_one("control (the column redrawn)", s_x, 1.0)
            fits[on]["changes"]["control"] = {role: rank.change(control, alone, role) for role in pc.ROLES if role in control["board"]}
    judge.cache.save()
    res["fits"] = fits
    res["first"] = {"ranker": col.first(col.score), "column alone": col.first(col.g)}
    res.update(leaks=judge.leaks, seconds=round(time.time() - start, 1), made=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "dcol.json").write_text(json.dumps(res, indent=1) + "\n")
    for text in lines(res):
        print(text, flush=True)
    return res


def lines(res: dict) -> list[str]:
    f = res["found"]
    out = [f"ZDCOL column: {f['with_value']:.1%} of the {f['rows']:,} K candidates have a value; {f['molecules_read']:,} of {f['molecules']:,} "
           "panel molecules have a query DreaMS reads (the others keep the main list)"]
    cells = []
    for role in ("silver", "gold", "bronze", "every"):
        got = [(name, v[role]) for name, v in res["first"].items() if role in v]
        if got:
            cells.append(f"{role} ({got[0][1]['sets']:,} sets): " + ", ".join(f"{name} {v['first']:.3f}" for name, v in got))
    out.append("ZDCOL the answer is first in its K set, world B, out of fold: " + " | ".join(cells))
    for on, fit_ in res["fits"].items():
        th = fit_["theta"]
        out.append(f"ZDCOL fitted on {fit_['sets']:,} sets of {on}: a {th['a']:.3f} w {th['w']:.3f} w_z {th['w_z']:.3f}; by fold: "
                   + " | ".join("a {:.3f} w {:.3f} w_z {:.3f}".format(*v) for v in fit_["theta_by_fold"].values()))
        for name in ("column", "control"):
            for role, c in (fit_["changes"].get(name) or {}).items():
                out.append(f"ZDCOL fitted on {on}, {'what the column changes' if name == 'column' else 'the control (must be about 0)'}, {role}: "
                           + " ".join(f"{w} {v:+.4f}" for w, v in c["worlds"].items())
                           + f" > on the board {c['board']:+.4f} as the bench measures it, {c['board_calibrated']:+.4f} as September paid it")
    worst = max((n for v in res["leaks"].values() for n in v.values()), default=0)
    out.append(f"ZDCOL leaks (must be 0): {worst} | {res['seconds']:.0f} s")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--emb", required=True); a.add_argument("--cache", required=True); a.add_argument("--out", required=True)
    a.add_argument("--copy", choices=("fold", "all"), default="fold"); a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--batch", type=int, default=512); a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--device", default="cpu"); a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("measure")
    b.add_argument("--rank", required=True); b.add_argument("--pred", required=True); b.add_argument("--folds", required=True)
    b.add_argument("--lanes", required=True); b.add_argument("--out", required=True); b.add_argument("--procs", type=int, default=1)
    x = ap.parse_args(argv)
    if x.cmd == "train":
        train(x.emb, x.cache, x.out, x.copy, x.epochs, x.batch, x.lr, x.device, x.seed)
    else:
        measure(x.rank, x.pred, x.folds, x.lanes, x.out, x.procs)


if __name__ == "__main__":
    cli()
