"""Several encoders as one: the mean of their scores, read by everything after the encoder as one encoder's.

An encoder (casmi26.zero.encoder) scores a structure for a query as
    a (f . z) + b (m . e)
f the structure's fingerprint bits, z the query's predicted logits, m and e the two towers' embeddings of unit length,
a and b the two scales it learnt. The mean of that score over M encoders is a score of the same form:
    z' = sum_i a_i z_i / sum_i a_i                          a' = mean_i a_i
    e' = (sqrt(w_1) e_1, ..., sqrt(w_M) e_M), m' alike        b' = mean_i b_i,   w_i = b_i / sum_i b_i
because a' (f . z') + b' (m' . e') = mean_i [a_i (f . z_i) + b_i (m_i . e_i)], and m', e' are again of unit length.
So the lanes, the table, the rankers and Kaggle need no other change than reading a checkpoint that holds several
encoders (casmi26.zero.lanes.Tower for the structures, casmi26.zero.infer for the spectra), and this module writes, for
runs of cluster/zero_enc.sh or cluster/zero_ab.sh, the files of one run:

    python -m casmi26.zero.ensemble --runs ENC ENC-s1 [...] --out ENC-ens [--names base s1] [--folds SPLIT [--coconut FILE]]
OUT/enc_fold.pt          the members' fold copies in one checkpoint
OUT/panel_pred_fold.npz  the panel's predictions, merged (z', e')
OUT/enc_all.pt           Kaggle's: every member's all copy in one checkpoint; a member that has none (an experiment of
                         cluster/zero_ab.sh) gives its fold copy, which has seen a little less, and the log says so
OUT/enc_fold.json        the members and what was measured
With --folds, the answer's place among the known structures of its window (the bench's lane 2 where nothing is hidden)
is measured for every member and for the whole, on the panel no fold copy has trained on: what the mean is worth,
before anything else is run on it, and with three members or more what it would be without each. The log ends with
the lines to read (ZENS).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

PPM = 10.0
WHOLE = "together"


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def leaves(state: dict) -> list:
    """The single encoders of a checkpoint, in order (a checkpoint of one encoder is its own only leaf)."""
    if "ensemble" not in state:
        return [state]
    return [leaf for one in state["ensemble"] for leaf in leaves(one)]


def scales_of(state: dict) -> tuple[float, float]:
    """(a, b) of one encoder's checkpoint, as casmi26.zero.lanes.Tower reads them."""
    sd = state["model"]
    return float(sd["log_scale_fp"].detach().exp()), float(sd["log_scale_emb"].detach().exp().clamp(max=100.0))


def mix(a, b) -> dict:
    """The scales of the whole (a, b) and each member's share of its two predictions (wz of z', we of e' and m')."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return {"a": float(a.mean()), "b": float(b.mean()), "wz": (a / a.sum()).astype(np.float32), "we": np.sqrt(b / b.sum()).astype(np.float32)}


def combine(zs: list, es: list, a, b) -> tuple[np.ndarray, np.ndarray]:
    """(z', e') of the members' predictions (each [n, bits] and [n, emb]), rounded to half precision as every prediction
    the rankers learn on is. One member is returned as it came."""
    if len(zs) == 1:
        return zs[0], es[0]
    m = mix(a, b)
    z = np.zeros_like(np.asarray(zs[0], np.float32))
    for w, one in zip(m["wz"], zs):
        z += w * np.asarray(one, np.float32)
    e = np.concatenate([w * np.asarray(one, np.float32) for w, one in zip(m["we"], es)], axis=1)
    return z.astype(np.float16).astype(np.float32), e.astype(np.float16).astype(np.float32)


def checkpoint(states: list, names: list) -> dict:
    """One checkpoint of several encoders: what casmi26.zero.lanes.Tower and casmi26.zero.infer read as one."""
    flat = [leaf for s in states for leaf in leaves(s)]
    copies = [str(s.get("copy")) for s in flat]
    return {"ensemble": flat, "names": [str(n) for n in names], "cfg": flat[0]["cfg"], "meta": flat[0].get("meta"),
            "copy": "+".join(sorted(set(copies))), "copies": copies,
            "step": int(max(int(s.get("step", 0) or 0) for s in flat)), "seed": [s.get("seed") for s in flat]}


def _save(obj: dict, path: Path) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def merge_pred(preds: list, a, b) -> dict:
    """The members' panel predictions (each with mol, z, e, mass) as one: the first member's molecules, in its order."""
    mol = np.asarray(preds[0]["mol"]).astype(str)
    zs, es, off = [], [], 0.0
    mass = np.asarray(preds[0]["mass"], np.float64)
    for j, p in enumerate(preds):
        at = {m: i for i, m in enumerate(np.asarray(p["mol"]).astype(str))}
        if set(at) != set(mol.tolist()):
            raise ValueError(f"member {j + 1} predicted {len(at):,} panel molecules, the first {len(mol):,}, and they are not the same ones: "
                             f"the members must be fold copies of one split")
        idx = np.array([at[m] for m in mol], np.int64)
        zs.append(np.asarray(p["z"])[idx].astype(np.float32))
        es.append(np.asarray(p["e"])[idx].astype(np.float32))
        if j:
            other = np.asarray(p["mass"], np.float64)[idx]
            both = np.isfinite(mass) & np.isfinite(other)
            if both.any():
                off = max(off, float(np.max(np.abs(other[both] - mass[both]) / np.maximum(mass[both], 1.0)) * 1e6))
            if (np.isfinite(mass) != np.isfinite(other)).any():
                off = float("inf")
    z, e = combine(zs, es, a, b)
    return {"mol": mol, "z": z, "e": e, "mass": mass, "mass_off_ppm": off}


def _place(mine: np.ndarray, keys: np.ndarray, score: np.ndarray) -> float:
    """The answer's place in a window by a score, as the bench counts it (casmi26.zero.lanes._lane): one structure per
    InChIKey first block, and a rival with the answer's very score is half a place."""
    from casmi26.zero import lanes

    keep = lanes._one_per_key(keys, score)
    rivals = keep[~mine[keep]]
    best = score[mine].max()
    return 1.0 + float((score[rivals] > best).sum()) + 0.5 * float((score[rivals] == best).sum())


def measure(folds, coconut, towers: dict, preds: dict, whole, merged: dict, ppm: float = PPM, procs: int = 1, start: float | None = None) -> dict:
    """The answer's place among the known structures of its window, by each member's logit and by the whole's: for the
    whole, the column rank_logit2 of the bench's reach.csv, before the bench is run.
    towers, preds: {name: Tower}, {name: the member's prediction file}; whole: the Tower of the merged checkpoint;
    merged: merge_pred's. Returns {"places": a frame (mol, role, in_window, one column per member, WHOLE, and with three
    members or more "without NAME": the mean of the others), "check": the largest difference between the whole's logit
    and the mean of the members'}."""
    from casmi26.zero import bench, lanes

    start = time.time() if start is None else start
    panel = bench.load_panel(folds)
    at = panel.index()
    mol, qmass = merged["mol"], np.asarray(merged["mass"], np.float64)
    rows = [(j, at[m]) for j, m in enumerate(mol) if m in at and np.isfinite(qmass[j])]
    known = lanes.known_table(folds, coconut, qmass[[j for j, _ in rows]], ppm, procs)
    _log(f"measure: {len(rows):,} panel molecules, {len(known['mass']):,} known structures in their windows", start)
    embs = {name: tower(known["fp"]) for name, tower in towers.items()}
    emb_whole = whole(known["fp"])
    own_pred = {}
    for name, p in preds.items():
        where = {m: i for i, m in enumerate(np.asarray(p["mol"]).astype(str))}
        own_pred[name] = (np.asarray(p["z"]), np.asarray(p["e"]), where)
    role = panel.frame["role"].to_numpy(dtype=object)
    less = [f"without {name}" for name in towers] if len(towers) > 2 else []
    out = {"mol": [], "role": [], "in_window": [], **{name: [] for name in towers}, WHOLE: [], **{name: [] for name in less}}
    check = 0.0
    for j, i in rows:
        q = qmass[j]
        lo, hi = np.searchsorted(known["mass"], [q * (1 - ppm * 1e-6), q * (1 + ppm * 1e-6)])
        keys, fps = known["key14"][lo:hi], known["fp"][lo:hi]
        mine = panel.hidden(i, "D", 2, fps, key14=keys, mol=known["mol"][lo:hi]) if hi > lo else np.zeros(0, bool)
        out["mol"].append(mol[j])
        out["role"].append(role[i])
        out["in_window"].append(bool(mine.any()))
        if not mine.any():
            for name in (*towers, WHOLE, *less):
                out[name].append(np.inf)
            continue
        logits = []
        for name, tower in towers.items():
            z, e, where = own_pred[name]
            s = lanes.window_scores(fps, embs[name][lo:hi], z[where[mol[j]]].astype(np.float32), e[where[mol[j]]].astype(np.float32), tower)["logit"]
            out[name].append(_place(mine, keys, s))
            logits.append(s.astype(np.float64))
        total = np.sum(logits, axis=0)
        s = lanes.window_scores(fps, emb_whole[lo:hi], merged["z"][j], merged["e"][j], whole)["logit"]
        out[WHOLE].append(_place(mine, keys, s))
        check = max(check, float(np.max(np.abs(s - total / len(logits)))))
        for name, one in zip(less, logits):
            out[name].append(_place(mine, keys, ((total - one) / (len(logits) - 1)).astype(np.float32)))
    return {"places": pd.DataFrame(out), "check": check, "known": int(len(known["mass"]))}


def _stats(place: np.ndarray) -> dict:
    place = np.asarray(place, np.float64)
    if not len(place):
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top25": 0.0, "mrr25": 0.0}
    return {"n": int(len(place)), "top1": float((place <= 1).mean()), "top5": float((place <= 5).mean()), "top25": float((place <= 25).mean()),
            "mrr25": float(np.where(place <= 25, 1.0 / np.maximum(place, 1.0), 0.0).mean())}


def summary(places: pd.DataFrame, names: list) -> dict:
    """{member, WHOLE or "without NAME": {"every": stats, role: stats}}, over the panel molecules measured."""
    out = {}
    for name in (*names, WHOLE, *(c for c in places.columns if c.startswith("without "))):
        out[name] = {"every": _stats(places[name].to_numpy())}
        for role, g in places.groupby("role"):
            out[name][str(role)] = _stats(g[name].to_numpy())
    return out


def merge(runs: list, out, names: list | None = None, folds=None, coconut=None, ppm: float = PPM, procs: int = 1) -> dict:
    """The files of one run for the runs' encoders together (the module's text says which), and what was measured."""
    import torch

    from casmi26.zero import lanes

    start = time.time()
    runs = [Path(r) for r in runs]
    out = Path(out)
    names = [str(n) for n in names] if names else [r.name for r in runs]
    if len(runs) < 2:
        raise ValueError("an ensemble takes two runs or more")
    if len(names) != len(runs) or len(set(names)) != len(names) or any(n == WHOLE or " " in n for n in names):
        raise ValueError(f"one name per run, all different, without spaces and none of them '{WHOLE}': {names}")
    if any(r.resolve() == out.resolve() for r in runs):
        raise ValueError(f"--out {out} is one of the runs")
    for r in runs:
        for f in ("enc_fold.pt", "panel_pred_fold.npz"):
            if not (r / f).exists():
                raise FileNotFoundError(f"{r / f}: every member needs its fold copy and its panel predictions (cluster/zero_enc.sh or zero_ab.sh)")
    out.mkdir(parents=True, exist_ok=True)
    states = [torch.load(r / "enc_fold.pt", map_location="cpu", weights_only=False) for r in runs]
    flat = [leaf for s in states for leaf in leaves(s)]
    if len(flat) != len(states):
        raise ValueError("a member is itself several encoders: give the runs it was made of")
    scales = [scales_of(s) for s in states]
    a, b = [s[0] for s in scales], [s[1] for s in scales]
    preds = [dict(np.load(r / "panel_pred_fold.npz", allow_pickle=False)) for r in runs]
    merged = merge_pred(preds, a, b)
    whole = checkpoint(states, names)
    _save(whole, out / "enc_fold.pt")
    tmp = out / "panel_pred_fold.tmp.npz"
    np.savez(tmp, mol=merged["mol"], z=merged["z"].astype(np.float16), e=merged["e"].astype(np.float16), mass=merged["mass"])
    os.replace(tmp, out / "panel_pred_fold.npz")
    members = []
    for name, r, s, (sa, sb) in zip(names, runs, states, scales):
        note = json.loads((r / "enc_fold.json").read_text()) if (r / "enc_fold.json").exists() else {}
        members.append({"name": name, "run": str(r), "seed": s.get("seed"), "step": int(s.get("step", 0) or 0), "best_step": note.get("best_step"),
                        "best_score": note.get("best_score"), "scales": {"fp": sa, "emb": sb}, "emb": int(s["cfg"].get("emb", 0)),
                        "all_copy": (r / "enc_all.pt").exists()})
    _log(f"{len(runs)} fold copies in {out / 'enc_fold.pt'}; {len(merged['mol']):,} panel predictions merged", start)
    # the names of an encoder's own enc_fold.json (steps, panel, best_step) keep their meaning for whoever reads both
    res = {"ensemble": names, "members": members, "panel_molecules": int(len(merged["mol"])), "mass_off_ppm": merged["mass_off_ppm"], "out": str(out),
           "steps": whole["step"], "all_copy": all(m["all_copy"] for m in members), "scales": {"fp": mix(a, b)["a"], "emb": mix(a, b)["b"]}}
    kaggle = []
    for r, m, fold in zip(runs, members, states):                 # Kaggle's: the copy that saw every molecule, where there is one
        one = torch.load(r / "enc_all.pt", map_location="cpu", weights_only=False) if m["all_copy"] else fold
        if len(leaves(one)) != 1 or one["cfg"] != fold["cfg"]:
            raise ValueError(f"the all copy of {m['name']} is not the model its fold copy is: {r}")
        m["kaggle"] = {"copy": str(one.get("copy")), "step": int(one.get("step", 0) or 0)}
        kaggle.append(one)
    _save(checkpoint(kaggle, names), out / "enc_all.pt")
    _log(f"Kaggle's copies in {out / 'enc_all.pt'}: " + ", ".join(f"{m['name']} {m['kaggle']['copy']}" for m in members), start)
    if folds:
        towers = {name: lanes.Tower(None, "cpu", s) for name, s in zip(names, states)}
        got = measure(folds, coconut, towers, dict(zip(names, preds)), lanes.Tower(None, "cpu", whole), merged, ppm, procs, start)
        got["places"].to_csv(out / "ensemble_places.csv", index=False)
        inside = got["places"][got["places"]["in_window"]]
        res["measure"] = {"molecules": int(len(got["places"])), "in_window": float(got["places"]["in_window"].mean()) if len(got["places"]) else 0.0,
                          "known": got["known"], "check": got["check"], "places": summary(inside, names)}
    res["seconds"] = round(time.time() - start, 1)
    (out / "enc_fold.json").write_text(json.dumps(res, indent=1) + "\n")
    for line in lines(res):
        print(line, flush=True)
    return res


def lines(res: dict) -> list[str]:
    out = ["ZENS members: " + "; ".join(
        f"{m['name']} (seed {m['seed']}, fold step {m['step']:,}, scales fp {m['scales']['fp']:.3g}, emb {m['scales']['emb']:.3g})" for m in res["members"])
        + f" | together: scales fp {res['scales']['fp']:.3g}, emb {res['scales']['emb']:.3g}; {res['panel_molecules']:,} panel molecules"]
    if res["mass_off_ppm"] > 0.01:
        out.append(f"ZENS warning: the members read the query's mass differently for some molecule (up to {res['mass_off_ppm']:.3g} ppm): "
                   f"they were trained on other spectra per query; the first member's mass is kept")
    m = res.get("measure")
    if m:
        out.append(f"ZENS the answer's place among the known structures of its window, by the encoder alone (the bench's lane 2 where nothing "
                   f"is hidden): {m['molecules']:,} panel molecules, the answer in the window for {m['in_window']:.1%} (the places are theirs), "
                   f"{m['known']:,} structures in all")
        best = max(m["places"][x["name"]]["every"]["mrr25"] for x in res["members"])
        whole = m["places"][WHOLE]["every"]["mrr25"]
        wide = max(len(name) for name in m["places"])
        for name, by in m["places"].items():
            d = by["every"]
            roles = ", ".join(f"{r} {by[r]['mrr25']:.4f}" for r in ("gold", "silver", "bronze") if r in by)
            out.append(f"ZENS {name:<{wide}s} first {d['top1']:.1%}, in 5 {d['top5']:.1%}, in 25 {d['top25']:.1%}, MRR@25 {d['mrr25']:.4f} | {roles}"
                       + (f" | against the best member: {d['mrr25'] - best:+.4f}" if name == WHOLE else "")
                       + (f" | against all together: {d['mrr25'] - whole:+.4f}" if name.startswith("without ") else ""))
        out.append(f"ZENS check: the merged files give the mean of the members' scores to within {m['check']:.2g} (half precision)")
    out.append("ZENS for Kaggle (enc_all.pt): " + "; ".join(f"{x['name']} its {x['kaggle']['copy']} copy (step {x['kaggle']['step']:,})" for x in res["members"]))
    lacking = [x["name"] for x in res["members"] if not x["all_copy"]]
    if lacking:
        out.append(f"ZENS warning: no all copy of {', '.join(lacking)}: Kaggle would read the fold copy, which never saw the panel's molecules "
                   f"(a little less than it could know; cluster/zero_all.sh trains the all copy, then this job again)")
    out.append(f"ZENS files in {res['out']}: enc_fold.pt, panel_pred_fold.npz, enc_all.pt")
    return out


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="the runs' folders (each with enc_fold.pt and panel_pred_fold.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="+", default=None, help="a name per run (default: the folders' names)")
    ap.add_argument("--folds", default=None, help="the split: with it the mean is measured on the panel")
    ap.add_argument("--coconut", default=None)
    ap.add_argument("--ppm", type=float, default=PPM)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    merge(a.runs, a.out, a.names, a.folds, a.coconut, a.ppm, a.procs)


if __name__ == "__main__":
    cli()
