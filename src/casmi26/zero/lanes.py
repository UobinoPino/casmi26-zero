"""The two database lanes, ranked by the encoder alone: the first lists of the new pipeline, measured on the bench.

  lane 2  known structures   every structure of the training file and of COCONUT within +-10 ppm of the query's mass
  lane 3  PubChem            the first TOP structures of the same window in the encoder's order

The encoder (casmi26.zero.encoder) gives a candidate two scores: fp = f . z, its fingerprint against the bits predicted
from the spectra, and emb = the cosine between its embedding (the encoder's molecule tower) and the spectra's. Both come
from the fold copy, which never saw the panel: z, e and the query's mass of every panel molecule are in
panel_pred_fold.npz, the tower in enc_fold.pt. A lane is ordered by --order:
  logit  fp and emb, each times the scale the encoder learnt for it, summed: the same in every window, so the lanes
         merge on it (the default)
  both   each divided by its spread in the window, summed: what the encoder's own evaluation calls `both`
  fp, emb  one score alone
Without the checkpoint, or without torch, only fp exists. Stereoisomers share fingerprint and metric key, so a lane
keeps one structure per InChIKey first block.

What a lane may see of a molecule depends on the world (casmi26.zero.bench): in world C the known structures lose the
answer, in D PubChem loses it too, in E both lose its relatives as well. With these two lanes a list can hold the
answer in worlds A, B and C only; D is run to count what the hiding lets through (its score must be 0).

    python -m casmi26.zero.lanes --folds SPLIT --pred ENC/panel_pred_fold.npz --out OUT [--ckpt ENC/enc_fold.pt]
        [--coconut coconut.parquet] [--pubchem pubchem_smiles.parquet] [--worlds B,C,D] [--top 300] [--procs 28]
Writes in OUT: lane_rows.parquet (every proposal: mol, world, lane, smiles, key14, s_fp, s_emb, score), reach.csv (per
molecule: the window sizes and where the answer stands in each lane's whole window, by every score), lists_k / lists_e /
lists_kf.parquet (the lists: known structures only; both lanes in the encoder's order; known structures first), their
bench in bench.json, keycache.parquet (metric keys, kept between runs). The log ends with the lines to read (ZBENCH).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import bench
from casmi26.zero import fp as zfp

PPM = 10.0
SHORT = 50          # proposals per molecule and world whose metric key is computed: enough for 25 different keys
ORDERS = ("logit", "both", "fp", "emb")
LISTS = {"k": "known structures only", "e": "known structures and PubChem, the encoder's order",
         "kf": "known structures first, then PubChem"}
_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32)   # [256, 8]


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def fp_scores(fps: np.ndarray, z: np.ndarray) -> np.ndarray:
    """f . z for packed fingerprints [n, bytes] and one molecule's predicted logits [bits]: a table of the partial
    sums of every byte value, so nothing is unpacked."""
    table = np.asarray(z, np.float32).reshape(-1, 8) @ _BITS.T          # [bytes, 256]
    return table[np.arange(table.shape[0]), fps].sum(1, dtype=np.float32)


class Tower:
    """The encoder's molecule tower (fingerprint -> embedding of unit length) on packed fingerprints, with the scales
    the encoder learnt for its two scores. The first layer is a sum over the bits that are on. A checkpoint that
    holds several encoders (casmi26.zero.ensemble) gives their towers side by side, each weighted so that the scores
    of the whole are the mean of the members' scores: still one embedding of unit length and two scales."""

    def __init__(self, ckpt, device: str | None = None, state: dict | None = None):
        import torch

        from casmi26.zero.encoder import Config, build_model

        if state is None:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.torch = torch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.members: list = []
        if "ensemble" in state:
            from casmi26.zero import ensemble

            self.members = [Tower(None, device, one) for one in ensemble.leaves(state)]
            mix = ensemble.mix([t.scale_fp for t in self.members], [t.scale_emb for t in self.members])
            self.scale_fp, self.scale_emb, self.share = mix["a"], mix["b"], mix["we"]
            self.size = int(sum(t.size for t in self.members))
            self.step = int(max(t.step for t in self.members))
            return
        model = build_model(Config(**state["cfg"]))
        model.load_state_dict(state["model"])
        mol = model.mol.to(self.dev).eval()
        self.weight = mol[0].weight.detach().t().contiguous()            # [bits, hidden]
        self.bias = mol[0].bias.detach()
        self.rest = torch.nn.Sequential(*list(mol)[1:])
        self.size = int(mol[-1].out_features)
        self.scale_fp = float(model.log_scale_fp.detach().exp())
        self.scale_emb = float(model.log_scale_emb.detach().exp().clamp(max=100.0))
        self.step = int(state.get("step", 0))

    def __call__(self, fps: np.ndarray, block: int = 16384) -> np.ndarray:
        if self.members:
            out = np.zeros((len(fps), self.size), np.float32)
            at = 0
            for share, tower in zip(self.share, self.members):
                out[:, at : at + tower.size] = share * tower(fps, block)
                at += tower.size
            return out
        torch, F = self.torch, self.torch.nn.functional
        out = np.zeros((len(fps), self.size), np.float32)
        with torch.no_grad():
            for a in range(0, len(fps), block):
                bits = np.unpackbits(fps[a : a + block], axis=1)
                row, col = np.nonzero(bits)
                first = np.searchsorted(row, np.arange(len(bits)))
                h = F.embedding_bag(torch.from_numpy(col).to(self.dev), self.weight, torch.from_numpy(first).to(self.dev), mode="sum")
                out[a : a + block] = F.normalize(self.rest(h + self.bias).float(), dim=-1).cpu().numpy()
        return out


def window_scores(fps: np.ndarray, emb, z: np.ndarray, e: np.ndarray, tower) -> dict:
    """Every score the encoder gives the structures of one window (emb: their tower embeddings, or None)."""
    s = {"fp": fp_scores(fps, z)}
    if emb is not None:
        s["emb"] = (emb @ e).astype(np.float32)
        s["logit"] = tower.scale_fp * s["fp"] + tower.scale_emb * s["emb"]
        spread = [max(float(s[k].std()), 1e-6) if len(fps) > 1 else 1.0 for k in ("fp", "emb")]
        s["both"] = s["fp"] / spread[0] + s["emb"] / spread[1]
    return s


def _keys(key14, smiles) -> np.ndarray:
    """The structures' InChIKey first blocks; a structure without one stands alone under its SMILES."""
    key14 = np.asarray(key14, dtype=object)
    missing = pd.isna(key14)
    return np.where(missing, np.asarray(smiles, dtype=object), key14) if missing.any() else key14


def known_table(folds, coconut=None, masses=None, ppm: float = PPM, procs: int = 1, extra=None) -> dict:
    """The known structures sorted by mass: every structure of the training file as filed (its fingerprint from its
    parent, as the encoder was taught) and the COCONUT structures the file does not hold. With `masses`, only the
    ones within ppm of any of them. extra: a table of more structures (smiles, key14, mass: ext_known.parquet of
    casmi26.zero.extlib), the ones neither the file nor COCONUT holds joining like COCONUT's."""
    from casmi26.databases import _inside, _intervals

    s = pd.read_parquet(Path(folds) / "molecules.parquet")
    s = s[s["parent"].notna() & np.isfinite(s["mass"].to_numpy(np.float64))]
    t = {"smiles": s["smiles"].to_numpy(dtype=object), "draw": s["parent"].to_numpy(dtype=object), "mass": s["mass"].to_numpy(np.float64),
         "key14": s["inchikey14"].to_numpy(dtype=object), "mol": s["mol"].to_numpy(dtype=object),
         "metric_key": s["metric_key"].to_numpy(dtype=object)}
    if coconut and Path(coconut).exists():
        co = pd.read_parquet(coconut, columns=["smiles", "key14", "mass"])
        co = co[~co["key14"].isin(set(s["inchikey14"])) & co["mass"].notna() & co["smiles"].notna()]
        none = np.full(len(co), None, dtype=object)
        more = {"smiles": co["smiles"].to_numpy(dtype=object), "draw": co["smiles"].to_numpy(dtype=object),
                "mass": co["mass"].to_numpy(np.float64), "key14": co["key14"].to_numpy(dtype=object), "mol": none, "metric_key": none}
        t = {k: np.concatenate([v, more[k]]) for k, v in t.items()}
    if extra is not None and Path(extra).exists():
        ex = pd.read_parquet(extra, columns=["smiles", "key14", "mass"])
        ex = ex[~ex["key14"].isin(set(t["key14"])) & ex["mass"].notna() & ex["smiles"].notna()]
        none = np.full(len(ex), None, dtype=object)
        more = {"smiles": ex["smiles"].to_numpy(dtype=object), "draw": ex["smiles"].to_numpy(dtype=object),
                "mass": ex["mass"].to_numpy(np.float64), "key14": ex["key14"].to_numpy(dtype=object), "mol": none, "metric_key": none}
        t = {k: np.concatenate([v, more[k]]) for k, v in t.items()}
    if masses is not None:
        inside = _inside(t["mass"], _intervals(masses, ppm))
        t = {k: v[inside] for k, v in t.items()}
    fps, ok = zfp.packed_many(t["draw"].tolist(), procs)
    order = np.flatnonzero(ok)[np.argsort(t["mass"][ok], kind="stable")]
    out = {k: v[order] for k, v in t.items() if k != "draw"}
    out["key14"] = _keys(out["key14"], out["smiles"])
    out["fp"] = fps[order]
    return out


def _one_per_key(key14: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Positions of the best-scoring structure of every InChIKey first block, best first."""
    order = np.argsort(-score, kind="stable")
    _, first = np.unique(key14[order].astype(str), return_index=True)
    return order[np.sort(first)]


def _variants(worlds) -> dict:
    """Worlds that see the same of a database share one ranking: {(source, what is hidden): [worlds]}."""
    out: dict = {}
    for w in worlds:
        for source in (2, 3):
            v = "relatives" if w == "E" else ("answer" if source not in bench.ANSWER_FROM[w] else "nothing")
            out.setdefault((source, v), []).append(w)
    return out


def _lane(panel, i: int, source: int, s: dict, key14, mol, smiles, fps, plan: dict, top: int, order: str) -> tuple[list, dict]:
    """One molecule against one database window: the proposals for every world, and where the answer stands in the
    whole window by every score (the answer: the entries with its file keys or its fingerprint)."""
    mine = panel.hidden(i, "D", source, fps, key14=key14, mol=mol)
    keep = _one_per_key(key14, s[order])
    rivals = keep[~mine[keep]]
    stat = {"n": int(len(keep)), "has": bool(mine.any())}
    for name, v in s.items():
        stat[f"rank_{name}"] = np.inf
        if stat["has"]:
            best = v[mine].max()
            stat[f"rank_{name}"] = 1.0 + float((v[rivals] > best).sum()) + 0.5 * float((v[rivals] == best).sum())
    rows = []
    for (src, variant), worlds in plan.items():
        if src != source:
            continue
        hide = None if variant == "nothing" else (mine if variant == "answer" else panel.hidden(i, "E", source, fps, key14=key14, mol=mol))
        sel = (keep if hide is None else keep[~hide[keep]])[:top]
        for w in worlds:
            rows.append({"mol": panel.frame["mol"].iloc[i], "world": w, "lane": source, "smiles": smiles[sel], "key14": key14[sel],
                         "s_fp": s["fp"][sel], "s_emb": s["emb"][sel] if "emb" in s else np.full(len(sel), np.nan, np.float32),
                         "score": s[order][sel]})
    return rows, stat


def _frame(parts: list) -> pd.DataFrame:
    n = np.array([len(r["smiles"]) for r in parts], np.int64)
    if not n.sum():
        return pd.DataFrame({"mol": [], "world": [], "lane": np.zeros(0, np.int8), "smiles": [], "key14": [], "s_fp": np.zeros(0, np.float32),
                             "s_emb": np.zeros(0, np.float32), "score": np.zeros(0, np.float32)})
    cols = {k: np.repeat(np.array([r[k] for r in parts], dtype=object), n) for k in ("mol", "world")}
    cols["lane"] = np.repeat(np.array([r["lane"] for r in parts], np.int8), n)
    for k in ("smiles", "key14"):
        cols[k] = np.concatenate([r[k] for r in parts])
    for k in ("s_fp", "s_emb", "score"):
        cols[k] = np.concatenate([r[k] for r in parts]).astype(np.float32)
    return pd.DataFrame(cols)


def run(folds, pred, out, coconut=None, pubchem=None, ckpt=None, worlds=("B", "C", "D"), top: int = 300, top_known: int = 300,
        order: str = "logit", ppm: float = PPM, procs: int = 1, chunk: int = 32, sealed: bool = False, device: str | None = None) -> dict:
    from casmi26.databases import load_windows

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = tuple(worlds)
    panel = bench.load_panel(folds, sealed=sealed)
    mols = panel.frame["mol"].to_numpy(dtype=object)
    p = np.load(pred, allow_pickle=False)
    at = {m: j for j, m in enumerate(p["mol"].astype(str))}
    have = np.array([m in at for m in mols], bool)
    pz, pe = p["z"], p["e"]
    qmass = np.array([float(p["mass"][at[m]]) if m in at else np.nan for m in mols])
    tmass = panel.frame["mass"].to_numpy(np.float64)
    off = have & (np.abs(qmass - tmass) > ppm * 1e-6 * tmass)
    _log(f"panel: {len(panel):,} molecules, {int(have.sum()):,} with the encoder's prediction ({int(off.sum()):,} of them with a query mass "
         f"more than {ppm:g} ppm from the structure's); worlds {','.join(worlds)}", start)
    tower = None
    if ckpt and Path(ckpt).exists():
        try:
            tower = Tower(ckpt, device)
            _log(f"molecule tower of {ckpt} (step {tower.step:,}) on {tower.dev}: scales fp {tower.scale_fp:.3g}, emb {tower.scale_emb:.3g}"
                 + (f"; {len(tower.members)} encoders read as one" if tower.members else ""), start)
        except Exception as err:  # noqa: BLE001  no torch on this node, or a checkpoint it cannot read: fp still measures
            _log(f"the molecule tower of {ckpt} could not be loaded ({type(err).__name__}: {err}): the fingerprint score only", start)
    if tower is None and order != "fp":
        _log(f"no molecule tower: the order is fp, not {order}", start)
        order = "fp"
    scores = ORDERS if tower is not None else ("fp",)
    plan = _variants(worlds)
    parts, stats = [], {2: {}, 3: {}}
    in_pubchem = np.zeros(len(panel), bool)
    todo = np.flatnonzero(have & np.isfinite(qmass))
    z_of = lambda i: pz[at[mols[i]]].astype(np.float32)   # noqa: E731
    e_of = lambda i: pe[at[mols[i]]].astype(np.float32)   # noqa: E731

    # ---- lane 2: the known structures
    known = known_table(folds, coconut, qmass[todo], ppm, procs)
    k_emb = tower(known["fp"]) if tower is not None else None
    _log(f"known structures in the panel's windows: {len(known['mass']):,} ({int(pd.notna(known['mol']).sum()):,} of the training file)", start)
    for i in todo:
        lo, hi = np.searchsorted(known["mass"], [qmass[i] * (1 - ppm * 1e-6), qmass[i] * (1 + ppm * 1e-6)])
        if hi > lo:
            sl = slice(lo, hi)
            s = window_scores(known["fp"][sl], None if k_emb is None else k_emb[sl], z_of(i), e_of(i), tower)
            rows, stats[2][i] = _lane(panel, i, 2, s, known["key14"][sl], known["mol"][sl], known["smiles"][sl], known["fp"][sl], plan,
                                      top_known, order)
            parts += rows
    _log("lane 2 (known structures) done", start)

    # ---- lane 3: PubChem, read in windows, the panel's molecules in the order of their mass
    if pubchem and Path(pubchem).exists():
        ask = np.zeros(len(panel), bool)
        ask[todo] = True
        place = np.where(ask, qmass, tmass)                              # a molecule without a prediction: only "is it in PubChem"
        by_mass = np.flatnonzero(np.isfinite(place))
        by_mass = by_mass[np.argsort(place[by_mass])]
        n_read = 0
        for c in range(0, len(by_mass), chunk):
            ids = by_mass[c : c + chunk]
            db = load_windows(pubchem, np.concatenate([qmass[ids][ask[ids]], tmass[ids]]), ppm)
            if not len(db.mass):
                continue
            fps, ok = zfp.packed_many(db.smiles.tolist(), procs)
            emb = tower(fps) if tower is not None else None
            keys = _keys(db.key14 if db.key14 is not None else np.full(len(db.mass), None, dtype=object), db.smiles)
            n_read += len(fps)
            for i in ids:
                own = db.window(tmass[i], ppm)                           # is the molecule in PubChem at all
                own = own[ok[own]]
                in_pubchem[i] = bool(len(own)) and bool(panel.hidden(i, "D", 3, fps[own], key14=keys[own]).any())
                idx = db.window(qmass[i], ppm) if ask[i] else own[:0]
                idx = idx[ok[idx]]
                if len(idx):
                    s = window_scores(fps[idx], None if emb is None else emb[idx], z_of(i), e_of(i), tower)
                    rows, stats[3][i] = _lane(panel, i, 3, s, keys[idx], None, db.smiles[idx], fps[idx], plan, top, order)
                    parts += rows
            if (c // chunk) % 20 == 0:
                _log(f"lane 3 (PubChem): {min(c + chunk, len(by_mass)):,} of {len(by_mass):,} molecules, {n_read:,} structures read", start)
        _log(f"lane 3 (PubChem) done: {n_read:,} structures read", start)
    else:
        _log("no PubChem table: lane 3 is empty, and no molecule can live in world C", start)

    rows = _frame(parts)
    del parts
    rows = rows.sort_values(["mol", "world", "lane", "score"], ascending=[True, True, True, False], kind="stable").reset_index(drop=True)
    rows["r_kf"] = (rows.groupby(["mol", "world"], sort=False).cumcount() + 1).astype(np.int32)
    rows["r"] = rows.groupby(["mol", "world"], sort=False)["score"].rank(ascending=False, method="first").astype(np.int32)
    rows.to_parquet(out / "lane_rows.parquet", index=False)

    # ---- where the answer stands in each lane's whole window
    reach = panel.frame[["mol", "role", "fold", "mass"]].copy()
    reach["query_mass"], reach["predicted"], reach["in_pubchem"] = qmass, have, in_pubchem
    for lane in (2, 3):
        st = stats[lane]
        reach[f"n{lane}"] = [st.get(i, {}).get("n", 0) for i in range(len(panel))]
        reach[f"has{lane}"] = [st.get(i, {}).get("has", False) for i in range(len(panel))]
        for name in scores:
            reach[f"rank_{name}{lane}"] = [st.get(i, {}).get(f"rank_{name}", np.inf) for i in range(len(panel))]
    reach.to_csv(out / "reach.csv", index=False)

    # ---- the lists by the encoder alone: metric keys of the best proposals, the exact hiding, the bench
    cache = bench.KeyCache(out / "keycache.parquet")
    cache.seed(known["smiles"], known["metric_key"])
    short = rows[(rows["r"] <= SHORT) | (rows["r_kf"] <= SHORT)].copy()
    short["metric_key"] = cache.get(short["smiles"], procs)
    _log(f"metric keys of {len(short):,} proposals ({cache.new:,} computed now)", start)
    cache.save()
    short, slipped = bench.enforce(short, panel)
    short["score_kf"] = -short["r_kf"].astype(np.float32)
    lists = {"k": bench.merge(short[short["lane"] == 2]), "e": bench.merge(short[short["r"] <= SHORT]),
             "kf": bench.merge(short[short["r_kf"] <= SHORT], "score_kf")}
    eligible = {"C": in_pubchem}                                         # only what PubChem holds can be a world-C molecule
    report = {"lists": {}, "leaks": {w: 0 for w in worlds}, "slipped_through_the_cheap_hiding": slipped}
    for name, frame in lists.items():
        frame.drop(columns=["r", "r_kf", "score_kf"], errors="ignore").to_parquet(out / f"lists_{name}.parquet", index=False)
        r = bench.score(frame, panel, worlds, eligible=eligible)
        r["board_floor"] = board_floor(r)
        report["lists"][name] = r
        for w, n in bench.leaks(frame, panel).items():
            report["leaks"][w] = report["leaks"].get(w, 0) + n
    report["reach"] = reach_summary(reach, scores)
    report["order"], report["scores"] = order, list(scores)
    report["params"] = {"top": top, "top_known": top_known, "ppm": ppm, "short": SHORT, "pred": str(pred), "ckpt": str(ckpt) if ckpt else None,
                        "sealed": sealed, "coconut": str(coconut) if coconut else None, "pubchem": str(pubchem) if pubchem else None,
                        "tower_step": tower.step if tower is not None else None,
                        "scales": {"fp": tower.scale_fp, "emb": tower.scale_emb} if tower is not None else None}
    report["panel"] = {"molecules": int(len(panel)), "predicted": int(have.sum()), "query_mass_off": int(off.sum())}
    report["seconds"] = round(time.time() - start, 1)
    bench.save(report, out / "bench.json")
    for line in report_lines(report):
        print(line, flush=True)
    return report


def board_floor(r: dict) -> dict:
    """What the list would score on the board if the worlds' shares are right: world A counted as B (the library lane
    can only add), C as measured, D and E as 0 (no lane of this list can find them)."""
    w = r["worlds"]
    out = {}
    for role in ("gold", "silver", "bronze", "every"):
        if "B" in w and role in w["B"]:
            c = w.get("C", {}).get(role, {}).get("mrr", 0.0)
            out[role] = round((bench.QUOTA["A"] + bench.QUOTA["B"]) * w["B"][role]["mrr"] + bench.QUOTA["C"] * c, 4)
    return out


def reach_summary(reach: pd.DataFrame, scores, cuts=(1, 25, 200, 300)) -> dict:
    """By role and lane: the window's size, how many answers it holds, and how many of all the role's molecules each
    score puts within the first 1, 25, 200, 300 of the window."""
    out = {}
    for role, g in [*reach.groupby("role"), ("every", reach)]:
        d = {"n": int(len(g)), "in_pubchem": round(float(g["in_pubchem"].mean()), 4)}
        for lane in (2, 3):
            n = g[f"n{lane}"].to_numpy()
            v = {"window_median": float(np.median(n[n > 0])) if (n > 0).any() else 0.0, "holds": round(float(g[f"has{lane}"].mean()), 4)}
            for name in scores:
                rank = g[f"rank_{name}{lane}"].to_numpy(np.float64)
                v[name] = {f"top{c}": round(float((rank <= c).mean()), 4) for c in cuts}
            d[f"lane{lane}"] = v
        out[str(role)] = d
    return out


def report_lines(report: dict) -> list[str]:
    lines = []
    for name, r in report["lists"].items():
        lines += bench.lines(r, LISTS[name])
        if r["board_floor"]:
            lines.append("ZBENCH   board floor of this list (A as B, D and E as 0): " + ", ".join(f"{k} {v:.3f}" for k, v in r["board_floor"].items()))
    roles = [r for r in ("gold", "silver", "bronze") if r in report["reach"]]
    lines.append("ZBENCH reach: of all the role's molecules, the share whose answer the window holds / the encoder puts first / "
                 "in the first 25 / 200 / 300")
    for lane, title in ((2, "known"), (3, "PubChem")):
        for name in report["scores"]:
            cells = []
            for role in roles:
                d = report["reach"][role]
                v = d[f"lane{lane}"]
                cells.append(f"{role} {d['n']:>5}, window {v['window_median']:>5.0f}: {v['holds']:.3f} {v[name]['top1']:.3f} "
                             f"{v[name]['top25']:.3f} {v[name]['top200']:.3f} {v[name]['top300']:.3f}")
            lines.append(f"ZBENCH reach {title:7} {name:5} | " + " | ".join(cells))
    lines.append("ZBENCH in PubChem at the structure's own mass: " + ", ".join(f"{r} {report['reach'][r]['in_pubchem']:.3f}" for r in roles))
    slipped = report["slipped_through_the_cheap_hiding"]
    lines.append(f"ZBENCH order {report['order']} | leaks (must be 0): {report['leaks']} | answers the cheap hiding let through, removed by "
                 f"the metric key: {slipped or 'none'} | {report['seconds']:.0f} s")
    return lines


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None); ap.add_argument("--coconut", default=None); ap.add_argument("--pubchem", default=None)
    ap.add_argument("--worlds", default="B,C,D"); ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--order", choices=ORDERS, default="logit"); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    report = run(a.folds, a.pred, a.out, a.coconut, a.pubchem, a.ckpt, tuple(a.worlds.split(",")), a.top, order=a.order, procs=a.procs,
                 device=a.device)
    print("ZBENCH json", json.dumps({"floor": {k: v["board_floor"] for k, v in report["lists"].items()}, "leaks": report["leaks"]}))


if __name__ == "__main__":
    cli()
