"""Lane 5 on a query file: the generator G (casmi26.zero.gen) writes structures from what the encoder says of a query.

The other lanes choose among structures somebody drew before: the training file's, COCONUT's, PubChem's, the
derivatives of known ones. This lane writes. For each molecule of the file the encoders of the pack read its spectra
as casmi26.zero.infer does (the same store, the same queries, the same bits), the bits become the condition G was
taught with (the surest first, each with its probability in tenths), and a beam search gives G's most probable
writings; the ones RDKit reads and that have the query's mass are kept, one row per structure, the most probable first
(casmi26.zero.gen.generate: what the bench's measure of the writings, gen worth, was made with).

Three things are made of them:
  write   the writings of every molecule, in a parquet file (molecule_id, mol, place, smiles, score)
  alone   a submission of the writings alone: a molecule's first 25, one per metric key
  merge   a submission another list wrote, with the first `take` writings of each molecule from place `at` on: the
          rule gen worth measures on the bench. A writing the list already has above that place stays where it is; one
          it has below moves up to the writing's place; the list's other structures follow, down to 25. With
          `sure`, the rule reads how sure the generator is of a molecule: where its first writing has that
          probability or more, the first `sure_take` writings come in from place `sure_at` on instead (gen worth
          chooses the three numbers on the bench); `take` may then be 0, and the other lists stay as they are.

The generator orders its writings by its own probability, which never looks at the spectrum again. With `rerank`
(a number L, 0 or more) a molecule's structures are ordered instead by what the encoder says of each for this query,
the score that orders the candidates of the other lanes (casmi26.zero.lanes.window_scores: its fingerprint against the
predicted bits and its embedding against the query's, with the encoder's own scales), plus L times the generator's
log-probability. `measure` says on the bench what that is worth for each L, on the panel's out-of-fold writings:

    python -m casmi26.zero.lane5 measure --writings DIR --pred panel_pred_fold.npz --ckpt enc_fold.pt --folds DIR

The beam search needs a GPU: about 2 s a molecule on an L4 at width 256, minutes on a CPU. Without one the width
falls to CPU_WIDTH and the log says FALLBACK. The writing is held to `hours`: the molecules it does not reach have no
writing, and the log says TIME SHORT.

    python -m casmi26.zero.lane5 --test test.parquet --pack PACK --gen gen.pt --out submission.csv
                                 [--base submission_of_a_list.csv --at 3 --take 3 [--sure 0.9 --sure-at 1 --sure-take 1]]
                                 [--rerank L] [--width W] [--hold] [--conds N]
With --hold the beam is held to the query's mass as it writes (casmi26.zero.massbeam): every writing it ends has it.
With --conds N a molecule is written N times, from N different readings of its query (condition_sets): the whole
ensemble's bits, and the bits of N - 1 groups of its encoders, which disagree where the encoders do. The structures of
all N are kept as one list, each with the best score it was given, and the whole ensemble orders them (--rerank).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

GUESSES = 25
WIDTH = 256         # the beam's width: the bench's
CPU_WIDTH = 16      # ... and what a machine without a GPU can afford
FILE = "zgen_writings.parquet"
LAMS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, float("inf"))   # the generator's weight next to the encoder's match (inf: its own order)


def _log(message: str, start: float) -> None:
    print(f"[lane5 {time.time() - start:7.0f}s] {message}", flush=True)


def condition_sets(z: np.ndarray, parts: list | None, ab, conds: int) -> list:
    """The bits a molecule is written from, one array per condition: the whole ensemble's first (the ones every run
    uses), then those of `conds - 1` groups of its members, the members split into that many groups in order. The
    groups are nearly as good as the whole and are wrong on other bits, so what they write differs where the encoders
    disagree; the whole ensemble still orders every structure (`rerank`)."""
    if conds <= 1:
        return [z]
    from casmi26.zero import ensemble

    k = conds - 1
    if not parts or len(parts) < 2:
        raise ValueError(f"{conds} conditions need a pack of several encoders, and this one holds {len(parts or [1])}")
    if len(parts) < k:
        raise ValueError(f"{conds} conditions ask for {k} groups of members and the pack holds {len(parts)} encoders")
    a, b = ab
    out = [z]
    for group in np.array_split(np.arange(len(parts)), k):
        w = ensemble.mix([a[j] for j in group], [b[j] for j in group])["wz"]
        zz = np.zeros_like(z)
        for weight, j in zip(w, group.tolist()):
            zz += float(weight) * parts[j]
        out.append(zz.astype(np.float16).astype(np.float32))                   # as every prediction the rankers read
    return out


def union(frames: list) -> pd.DataFrame:
    """The structures of several conditions as one table, the most probable first: a structure's score is the best of
    the conditions that wrote it (casmi26.zero.gen.finish already added up the writings of one condition)."""
    if len(frames) == 1:
        return frames[0]
    rows = pd.concat(frames, ignore_index=True)
    best = rows.groupby("smiles", sort=False)["score"].max().reset_index()
    return best.sort_values(["score", "smiles"], ascending=[False, True], kind="stable").reset_index(drop=True)


def encoder_match(tower, z, e, smiles: list, procs: int = 1) -> np.ndarray:
    """What the encoder says of each structure for one query (z: its predicted bits' logits, e: its embedding): the
    logit the other lanes order their candidates by. nan for a structure without a fingerprint."""
    from casmi26.zero import fp as zfp
    from casmi26.zero import lanes

    out = np.full(len(smiles), np.nan, np.float32)
    if not len(smiles):
        return out
    fps, ok = zfp.packed_many(list(smiles), procs)
    if ok.any():
        s = lanes.window_scores(fps[ok], tower(fps[ok]), np.asarray(z, np.float32), np.asarray(e, np.float32), tower)
        out[ok] = s["logit"]
    return out


def order_key(enc: np.ndarray, score: np.ndarray, lam: float) -> np.ndarray:
    """What a molecule's structures are ordered by, the highest first: the encoder's match plus lam times the
    generator's log-probability (lam inf: the generator's alone). A structure without a match comes last."""
    if not np.isfinite(lam):
        return np.asarray(score, np.float64)
    return np.where(np.isfinite(enc), np.asarray(enc, np.float64) + lam * np.asarray(score, np.float64), -np.inf)


def write(test, pack, ckpt, out, hours: float = 0.0, width: int = WIDTH, limit: int = 0, device: str | None = None,
          enveda: bool = True, rerank: float | None = None, hold: bool = False, conds: int = 1) -> dict:
    """G's writings for the molecules of a query file, in the parquet file `out`. Returns what was done; a molecule
    that breaks is counted (failed) and has no writing. rerank: None keeps the generator's order. hold: the beam held
    to the query's mass (casmi26.zero.massbeam). conds: how many conditions a molecule is written from
    (condition_sets; 1 is the whole ensemble alone)."""
    import torch

    from casmi26.zero import fp as zfp
    from casmi26.zero import gen, infer, lanes

    if rerank is not None and not rerank >= 0:
        raise ValueError(f"rerank is the generator's weight next to the encoder's match, 0 or more, not {rerank}")
    if rerank is not None and not np.isfinite(rerank):
        rerank = None

    start = time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    store = infer.Store(test, enveda)
    names = store.molecules[:limit] if limit else store.molecules
    n = len(names)
    members, dev, note, ab = infer.load_encoders(Path(pack) / "enc_all.pt", device)
    first = members[0][1]
    if first.nbits != zfp.NBITS:
        raise ValueError(f"the encoder says {first.nbits} bits, the generator reads {zfp.NBITS}")
    queries = [store.query_rows(i, first.max_spec) for i in range(n)]
    failed: list = []
    parts: list | None = [] if conds > 1 else None
    z, e, qmass, todo = infer.encode_queries(store, queries, members, dev, ab, failed, parts)
    todo = todo[np.isfinite(qmass[todo]) & (qmass[todo] > 0)]
    del members
    zlist = condition_sets(z, parts, ab, conds)
    tower = lanes.Tower(Path(pack) / "enc_all.pt", str(dev)) if rerank is not None else None
    model, vocab, cfg, state = gen.load(ckpt, dev)
    fallback = None
    if dev.type != "cuda" and width > CPU_WIDTH:
        fallback = f"no GPU: the beam is {CPU_WIDTH} wide, not {width}"
        width = CPU_WIDTH
    tuned = state.get("tuned") or {}
    _log(f"{len(todo):,} of {n:,} molecules have a query the encoder read; generator {state.get('name') or cfg.kind} "
         f"(step {int(state.get('step', 0)):,}" + (f", tuned {tuned.get('steps'):,} steps on the encoder's own bits" if tuned else "")
         + f") on {dev}, beam {width}" + (", held to the query's mass" if hold else "")
         + (f", {len(zlist)} conditions" if len(zlist) > 1 else ""), start)
    limit_s = hours * 3600.0 if hours and hours > 0 else None
    rows, stats, left = [], [], 0
    took, moved = [], 0
    def written(cond, mass: float, i: int):
        """What G writes for one condition; a long molecule that fills the GPU is written once more, narrower."""
        for w in (width, max(width // 4, 4)):
            try:
                return gen.generate(model, vocab, cfg.kind, cond, mass, state.get("canvas"), dev, w, hold=hold)
            except Exception as err:  # noqa: BLE001
                text = f"{type(err).__name__}: {err}"
                if "out of memory" in text.lower() and w == width and dev.type == "cuda":
                    torch.cuda.empty_cache()
                    continue
                failed.append((i, "lane 5", text))
                break
        return None, None

    for count, i in enumerate(todo.tolist()):
        if limit_s is not None and time.time() - start > limit_s:
            left = len(todo) - count
            break
        t0 = time.time()
        here = [gen.condition_from_logits(zc[i]) for zc in zlist]
        frames, sts = [], []
        for cond in here:
            one, st = written(cond, float(qmass[i]), i)
            if one is not None:
                frames.append(one)
                sts.append(st)
        took.append(time.time() - t0)
        if not frames:
            continue
        df = union(frames)
        st = {"writings": int(sum(x["writings"] for x in sts)), "valid": float(np.mean([x["valid"] for x in sts])),
              "right_mass": float(np.mean([x["right_mass"] for x in sts]))}
        stats.append({"mol": i, "bits": int(len(here[0][0])), **st, "kept": int(len(df)), "conditions": len(frames),
                      "alone": int(len(frames[0]))})
        df = df.assign(enc=np.nan)
        if tower is not None and len(df):
            try:
                df["enc"] = encoder_match(tower, z[i], e[i], df["smiles"].tolist())
                first = df["smiles"].iloc[0]
                df = df.iloc[np.argsort(-order_key(df["enc"].to_numpy(), df["score"].to_numpy(), rerank), kind="stable")]
                moved += int(df["smiles"].iloc[0] != first)
            except Exception as err:  # noqa: BLE001
                failed.append((i, "lane 5 (the encoder's match)", f"{type(err).__name__}: {err}"))
        if len(df):
            rows.append(df.assign(mol=i, place=np.arange(1, len(df) + 1), molecule_id=str(names[i])))
        if count and count % 50 == 0:
            _log(f"{count:,} of {len(todo):,} molecules, {float(np.mean(took)):.1f} s each", start)
    cols = ["molecule_id", "mol", "place", "smiles", "score", "enc"]
    table = pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame({c: [] for c in cols})
    table.to_parquet(out, index=False)
    st = pd.DataFrame(stats)
    info = {"molecules": n, "with_query": int(len(todo)), "written": int(table["mol"].nunique()) if len(table) else 0,
            "structures": float(st["kept"].median()) if len(st) else 0.0, "valid": float(st["valid"].mean()) if len(st) else 0.0,
            "right_mass": float(st["right_mass"].mean()) if len(st) else 0.0, "bits": float(st["bits"].median()) if len(st) else 0.0,
            "width": int(width), "device": str(dev), "seconds": round(time.time() - start, 1),
            "each": round(float(np.mean(took)), 2) if took else 0.0, "left": int(left), "fallback": fallback,
            "rerank": rerank, "new_firsts": int(moved), "hold": bool(hold), "conditions": len(zlist),
            "structures_one": float(st["alone"].median()) if len(st) else 0.0,
            "generator": {"name": state.get("name"), "step": int(state.get("step", 0)), "tuned": tuned or None},
            "failed": [{"molecule": str(names[i]), "step": step, "error": text} for i, step, text in failed], "names": [str(x) for x in names]}
    return info


def guesses(writings: pd.DataFrame, procs: int = 1, cache=None) -> dict:
    """molecule_id -> (its writings, one per metric key, the most probable first; their keys)."""
    from casmi26.zero import bench

    cache = cache or bench.KeyCache()
    w = writings.sort_values(["mol", "place"], kind="stable")
    w = w.assign(metric_key=cache.get(w["smiles"], procs))
    w = w[w["metric_key"].notna()].drop_duplicates(["mol", "metric_key"])
    return {m: (g["smiles"].tolist(), g["metric_key"].tolist()) for m, g in w.groupby("molecule_id", sort=False)}


def alone(writings: pd.DataFrame, names: list, out, procs: int = 1) -> dict:
    """The submission of the writings alone."""
    from casmi26.submission import build, validate, write as write_csv

    names = [str(x) for x in names]
    g = guesses(writings, procs)
    sub = build({m: s[:GUESSES] for m, (s, _) in g.items()}, names, keys={m: k[:GUESSES] for m, (_, k) in g.items()})
    validate(sub, names)
    write_csv(sub, out)
    length = np.array([min(len(g[m][0]), GUESSES) if m in g else 0 for m in names])
    return {"full": int((length == GUESSES).sum()), "empty": int((length == 0).sum()), "median": float(np.median(length)) if len(names) else 0.0}


def merge_one(base: list, base_keys: list, wrote: list, wrote_keys: list, at: int, take: int, top: int = GUESSES) -> tuple[list, list, int]:
    """A list with the first `take` writings from place `at` on: (structures, keys, how many writings came in new)."""
    head, head_keys = list(base[: at - 1]), list(base_keys[: at - 1])
    above = set(head_keys)
    mid, mid_keys = [], []
    for s, k in zip(wrote[:take], wrote_keys[:take]):
        if k in above or k in mid_keys:
            continue                                               # the list has it higher already
        mid.append(s)
        mid_keys.append(k)
    came = set(mid_keys)
    new = len(came - set(base_keys))
    tail = [(s, k) for s, k in zip(base[at - 1 :], base_keys[at - 1 :]) if k not in came]
    smiles = (head + mid + [s for s, _ in tail])[:top]
    keys = (head_keys + mid_keys + [k for _, k in tail])[:top]
    return smiles, keys, new


def merge(base, writings: pd.DataFrame, names: list, out, at: int, take: int, procs: int = 1, sure: float = 0.0, sure_at: int = 1,
          sure_take: int = 1) -> dict:
    """The submission `base` (a csv another list wrote for the same molecules) with the writings in: `out`.
    sure (0: not read): a molecule whose first writing has this probability or more takes sure_take writings from
    place sure_at on, whatever at and take say for the others (take 0: their lists stay as they are)."""
    from casmi26.submission import build, validate, write as write_csv
    from casmi26.zero import bench

    if at < 1 or take < 0 or sure_at < 1 or sure_take < 1 or not 0 <= sure <= 1 or (take < 1 and not sure):
        raise ValueError(f"the writings come in from place {at}, {take} of them (sure at {sure}: from place {sure_at}, {sure_take}): "
                         "places and counts are 1 or more, a probability is between 0 and 1")
    names = [str(x) for x in names]
    b = pd.read_csv(base, dtype=str).set_index("molecule_id")["smiles"]
    if set(b.index) != set(names):
        raise ValueError(f"{base} is not a list of the same {len(names):,} molecules")
    cache = bench.KeyCache()
    lists = {m: [s for s in str(b[m]).split(";") if s] for m in names}
    flat = [s for m in names for s in lists[m]]
    key_of = dict(zip(flat, cache.get(flat, procs)))
    g = guesses(writings, procs, cache)
    top = writings.sort_values(["mol", "place"], kind="stable").drop_duplicates("mol") if len(writings) else writings
    conf = {m: float(np.exp(min(float(sc), 0.0))) for m, sc in zip(top["molecule_id"], top["score"])}   # of a molecule's first writing
    cands, keys, stats = {}, {}, []
    for m in names:
        old = [s for s in lists[m] if isinstance(key_of.get(s), str)]
        wrote, wrote_keys = g.get(m, ([], []))
        if old == ["C"] and wrote:                                 # the one carbon atom of a molecule without a list
            old = []
        old_keys = [key_of[s] for s in old]
        is_sure = bool(sure) and bool(wrote) and conf.get(m, 0.0) >= sure
        a, n = (sure_at, sure_take) if is_sure else (at, take)
        cands[m], keys[m], new = merge_one(old, old_keys, wrote, wrote_keys, a, n)
        shared = len(set(wrote_keys[:n]) & set(old_keys))
        stats.append((len(wrote) > 0, new, shared, bool(wrote_keys) and bool(old_keys) and wrote_keys[0] == old_keys[0], len(cands[m]), is_sure,
                      is_sure and bool(old_keys) and cands[m][:1] != old[:1]))
    sub = build(cands, names, keys=keys)
    validate(sub, names)
    write_csv(sub, out)
    s = np.array(stats, float).reshape(-1, 7)
    return {"at": int(at), "take": int(take), "molecules": len(names), "with_writings": int(s[:, 0].sum()), "new": int(s[:, 1].sum()),
            "lists_changed": int((s[:, 1] > 0).sum()), "already_listed": int(s[:, 2].sum()), "same_first": int(s[:, 3].sum()),
            "full": int((s[:, 4] == GUESSES).sum()), "sure": float(sure), "sure_at": int(sure_at), "sure_take": int(sure_take),
            "sure_molecules": int(s[:, 5].sum()), "new_firsts": int(s[:, 6].sum())}


def lines(info: dict) -> list[str]:
    """The lines of a kernel's log (ZINFER: scripts/ship_zero.sh reads them)."""
    g = info["generator"]
    out = [f"ZINFER lane 5: {info['written']:,} of {info['molecules']:,} molecules have a writing of the query's mass (median "
           f"{info['structures']:.0f} structures; {info['right_mass']:.0%} of the beam's writings have that mass, {info['valid']:.0%} are "
           f"readable) | generator {g.get('name') or '?'} step {g['step']:,}"
           + (f", tuned on {'the whole panel' if (g['tuned'].get('holdout', 0) or 0) < 0 else 'a part of the panel'}" if g.get("tuned") else
              ", NOT tuned on the encoder's own bits")
           + f" | beam {info['width']} on {info['device']}" + (", held to the query's mass" if info.get("hold") else "")
           + f", {info['each']:.1f} s a molecule, {info['seconds'] / 60:.0f} minutes"]
    if info.get("conditions", 1) > 1:
        out.append(f"ZINFER lane 5 conditions: {info['conditions']} (the whole ensemble and {info['conditions'] - 1} groups of its "
                   f"members); {info['structures_one']:.0f} structures from the whole ensemble alone, {info['structures']:.0f} from all "
                   f"{info['conditions']} together (median)")
    if info.get("rerank") is not None:
        out.append(f"ZINFER lane 5 order: the encoder's match + {info['rerank']:g} x the generator's log-probability; "
                   f"{info['new_firsts']:,} of {info['written']:,} molecules have another first structure than the generator's")
    if info.get("fallback"):
        out.append(f"ZINFER FALLBACK: lane 5, {info['fallback']}")
    if info.get("left"):
        out.append(f"ZINFER TIME SHORT: lane 5 did not reach {info['left']:,} of {info['with_query']:,} molecules")
    if "only" in info:
        out.append(f"ZINFER lane 5 for the set D: {info['only']['structures']:,} structures written, for the rankers to read")
    if "alone" in info:
        a = info["alone"]
        out.append(f"ZINFER lane 5 alone: {a['full']:,} lists with {GUESSES} structures, {a['empty']:,} empty (one carbon atom), median "
                   f"{a['median']:.0f}")
    if "merge" in info:
        m = info["merge"]
        out.append(f"ZINFER lane 5 in the list: the first {m['take']} writings from place {m['at']} on | {m['new']:,} structures the list "
                   f"did not have, in {m['lists_changed']:,} of {m['molecules']:,} lists | {m['already_listed']:,} writings were in the list "
                   f"already, {m['same_first']:,} molecules have the same first structure by both")
        if m.get("sure"):
            out.append(f"ZINFER lane 5, the molecules the generator is sure of: sure at {m['sure']:g} or more, {m['sure_molecules']:,} of "
                       f"{m['molecules']:,} molecules take the first {m['sure_take']} writings from place {m['sure_at']} on; "
                       f"{m['new_firsts']:,} lists have a new first structure")
    return out


def run(test, pack, ckpt, out, base=None, at: int = 3, take: int = 3, hours: float = 0.0, width: int = WIDTH, procs: int = 4,
        limit: int = 0, device: str | None = None, enveda: bool = True, sure: float = 0.0, sure_at: int = 1, sure_take: int = 1,
        rerank: float | None = None, only: bool = False, hold: bool = False, conds: int = 1) -> dict:
    """The writings of a query file and the submission made of them: alone, or inside the list `base`. `out` is the
    submission; the writings and what was done are written next to it (zgen_writings.parquet, zgen.json). only: the
    writings and no submission (casmi26.zero.infer takes them into its set D: run(..., writings=...))."""
    out = Path(out)
    info = write(test, pack, ckpt, out.with_name(FILE), hours, width, limit, device, enveda, rerank, hold, conds)
    names = info.pop("names")
    writings = pd.read_parquet(out.with_name(FILE))
    if only:
        info["only"] = {"file": str(out.with_name(FILE)), "structures": int(len(writings))}
    elif base is None:
        info["alone"] = alone(writings, names, out, procs)
    else:
        tmp = out.with_name(out.name + ".lane5")                   # the list stays whole until the new one is checked and written
        info["merge"] = merge(base, writings, names, tmp, at, take, procs, sure, sure_at, sure_take)
        tmp.replace(out)
    out.with_name("zgen.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    for line in lines(info):
        print(line, flush=True)
    for f in info["failed"][:10]:
        print(f"ZINFER molecule {f['molecule']}: {f['step']} failed ({f['error'][:200]})", flush=True)
    return info


def _scores_all(tower, fps: np.ndarray, zs: np.ndarray, es: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The encoder's two scores (s_fp, s_emb: what the lanes file with a candidate) for many structures at once, each
    with its own query's z and e (rows of zs, es)."""
    from casmi26.zero import fp as zfp

    emb = tower(fps)
    s_fp, s_emb = np.zeros(len(fps), np.float32), np.zeros(len(fps), np.float32)
    for a in range(0, len(fps), 2048):
        sl = slice(a, a + 2048)
        s_fp[sl] = (zfp.unpack(fps[sl]) * zs[sl].astype(np.float32)).sum(1)
        s_emb[sl] = (emb[sl] * es[sl].astype(np.float32)).sum(1)
    return s_fp, s_emb


def _match_all(tower, fps: np.ndarray, zs: np.ndarray, es: np.ndarray) -> np.ndarray:
    """encoder_match for many structures at once, each with its own query's z and e (rows of zs, es)."""
    s_fp, s_emb = _scores_all(tower, fps, zs, es)
    return (tower.scale_fp * s_fp + tower.scale_emb * s_emb).astype(np.float32)


def _files(writings: list) -> list:
    """The panel_gen.parquet files under the folders named (or the files themselves)."""
    files = []
    for w in writings:
        w = Path(w)
        files += (sorted(w.glob("*/panel_gen.parquet")) or sorted(w.glob("panel_gen.parquet"))) if w.is_dir() else [w]
    if not files:
        raise SystemExit(f"ZGEN FAILED: no panel_gen.parquet under {', '.join(map(str, writings))}")
    return files


def _keys14(smiles: list, procs: int = 1) -> list:
    """The InChIKey first block of every structure (None where it has none), as lane 4 files its derivatives."""
    from casmi26.zero import derive

    if procs <= 1 or len(smiles) < 2000:
        return [derive.key_of(x) for x in smiles]
    import multiprocessing as mp

    with mp.get_context("fork").Pool(procs) as pool:
        return pool.map(derive.key_of, smiles, chunksize=500)


def place_by_score(mol: np.ndarray, score: np.ndarray) -> np.ndarray:
    """The place of every writing among its molecule's by the generator's own log-probability (1: the likeliest; the
    order of the rows breaks a tie). The bench's rows and a query file's candidates both take it from here."""
    f = pd.DataFrame({"mol": np.asarray(mol), "score": np.asarray(score, np.float64)})
    return f.groupby("mol", sort=False)["score"].rank(method="first", ascending=False).to_numpy(np.float64)


def candidates(writings: pd.DataFrame, tower, z: np.ndarray, e: np.ndarray, procs: int = 1) -> pd.DataFrame:
    """A query file's writings (the file `write` leaves: mol, smiles, score) as candidates for the set D of
    casmi26.zero.infer: mol, set, lane, key14, smiles, s_fp, s_emb and the columns casmi26.zero.table.GEN. The
    encoder's scores are the ones of the tower given, with each molecule's own z and e. A writing without a
    fingerprint or a key is left out."""
    from casmi26.zero import fp as zfp
    from casmi26.zero import table

    cols = ["mol", "set", "lane", "key14", "smiles", "s_fp", "s_emb", *table.GEN]
    g = writings[["mol", "smiles", "score"]].copy()
    if not len(g):
        return pd.DataFrame({c: [] for c in cols})
    g["mol"] = g["mol"].astype(np.int64)
    g = g.sort_values(["mol", "score"], ascending=[True, False], kind="stable").reset_index(drop=True)
    g["g_place"] = place_by_score(g["mol"].to_numpy(), g["score"].to_numpy())
    fps, ok = zfp.packed_many(g["smiles"].tolist(), procs)
    g["key14"] = _keys14(g["smiles"].tolist(), procs)
    keep = ok & g["key14"].notna().to_numpy()
    g, fps = g[keep].reset_index(drop=True), fps[keep]
    if not len(g):
        return pd.DataFrame({c: [] for c in cols})
    i = g["mol"].to_numpy()
    g["s_fp"], g["s_emb"] = _scores_all(tower, fps, np.asarray(z)[i], np.asarray(e)[i])
    for name, v in table.written_columns(g["score"].to_numpy(), g["g_place"].to_numpy()).items():
        g[name] = v
    return g.assign(set="D", lane=np.int8(5))[cols]


def rows(writings: list, pred, ckpt, folds, lanes_dir, out, procs: int = 8, device: str | None = "cpu") -> dict:
    """The panel's writings as rows for the bench's evidence table: every structure the generator wrote for a panel
    molecule (panel_gen.parquet of the margin tests, each molecule written by weights that never saw it), in every
    world the lanes ran, with the fold copy of the encoder's two scores, the generator's
    log-probability and its place by it, the InChIKey first block and the metric key. casmi26.zero.frag --more reads
    the file for the pieces' evidence, casmi26.zero.table --lane5 puts the rows in the set D."""
    from casmi26.zero import bench, lanes
    from casmi26.zero import fp as zfp

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel = bench.load_panel(folds)
    at = panel.index()
    files = _files(writings)
    g = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pz = np.load(pred, allow_pickle=False)
    row = {str(m): j for j, m in enumerate(pz["mol"])}
    zs, es = pz["z"], pz["e"]
    g = g[g["mol"].isin(at) & g["mol"].astype(str).isin(row)].drop_duplicates(["mol", "smiles"])
    g = g.sort_values(["mol", "score"], ascending=[True, False], kind="stable").reset_index(drop=True)
    g["g_score"] = g["score"].astype(np.float64)
    g["g_place"] = place_by_score(g["mol"].to_numpy(), g["score"].to_numpy())
    fps, ok = zfp.packed_many(g["smiles"].tolist(), procs)
    g["key14"] = _keys14(g["smiles"].tolist(), procs)
    keep = ok & g["key14"].notna().to_numpy()
    lost = int((~keep).sum())
    g, fps = g[keep].reset_index(drop=True), fps[keep]
    g["metric_key"] = bench.KeyCache().get(g["smiles"], procs)
    j_of = g["mol"].astype(str).map(row).to_numpy(np.int64)
    tower = lanes.Tower(ckpt, device)
    s_fp, s_emb = np.zeros(len(g), np.float32), np.zeros(len(g), np.float32)
    for a in range(0, len(g), 8192):                             # the queries' z and e are read a block at a time
        sl = np.arange(a, min(a + 8192, len(g)))
        sl = sl[np.argsort(j_of[sl], kind="stable")]
        s_fp[sl], s_emb[sl] = _scores_all(tower, fps[sl], zs[j_of[sl]], es[j_of[sl]])
    g["s_fp"], g["s_emb"] = s_fp, s_emb
    # every world the lanes ran, as lane 4 does: a query whose mass window is empty in a world has its writings all the same
    worlds = pd.DataFrame({"world": sorted(pd.read_parquet(Path(lanes_dir) / "lane_rows.parquet", columns=["world"])["world"].unique())})
    cols = ["mol", "world", "lane", "smiles", "key14", "s_fp", "s_emb", "g_score", "g_place", "metric_key"]
    frame = g.merge(worlds, how="cross").assign(lane=np.int8(5))[cols]
    frame = frame.sort_values(["mol", "world", "g_place"], kind="stable").reset_index(drop=True)
    frame.to_parquet(out / "lane5_rows.parquet", index=False)
    hit = np.fromiter((isinstance(k, str) and k in panel.answers[at[m]] for k, m in zip(g["metric_key"], g["mol"])), bool, len(g))
    info = {"files": [str(f) for f in files], "molecules": int(g["mol"].nunique()), "structures": int(len(g)), "rows": int(len(frame)),
            "worlds": sorted(set(frame["world"])), "left_out": lost, "with_the_answer": int(g.loc[hit, "mol"].nunique()),
            "per_molecule": float(g.groupby("mol").size().median()) if len(g) else 0.0, "minutes": round((time.time() - start) / 60, 1)}
    (out / "lane5.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def rows_report(info: dict) -> list[str]:
    return [f"ZGEN rows | {info['structures']:,} structures the generator wrote for {info['molecules']:,} panel molecules ({len(info['files'])} files, "
            f"median {info['per_molecule']:.0f} a molecule; {info['left_out']:,} without a fingerprint or a key left out); the answer is among the "
            f"writings of {info['with_the_answer']:,} molecules | {info['rows']:,} rows in the worlds {', '.join(info['worlds'])} | "
            f"{info['minutes']} minutes"]


def measure(writings: list, pred, ckpt, folds, out=None, procs: int = 8, top: int = GUESSES, device: str | None = "cpu") -> dict:
    """What ordering the generator's writings by the encoder's match is worth on the bench: the writings alone
    (panel_gen.parquet of the margin tests, each molecule written by weights that never saw it), ordered by the match
    of the fold copy of the encoder (pred: its z and e for the panel; ckpt: its towers) plus L times the generator's
    log-probability, for every L of LAMS. MRR@25 by role over the same molecules gen worth counts; the L chosen on
    the folds of one parity is measured on the others."""
    from casmi26.zero import bench, lanes
    from casmi26.zero import fp as zfp

    start = time.time()
    panel = bench.load_panel(folds)
    at = panel.index()
    files = _files(writings)
    g = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pz = np.load(pred, allow_pickle=False)
    row = {str(m): j for j, m in enumerate(pz["mol"])}
    zs, es = pz["z"], pz["e"]                                    # read once: an npz gives its arrays anew at every look
    g = g[g["mol"].isin(at) & g["mol"].astype(str).isin(row)].sort_values(["mol", "place"], kind="stable").reset_index(drop=True)
    fold = panel.frame["fold"].to_numpy().astype(np.int64)
    role = panel.frame["role"].to_numpy()
    done = sorted({int(fold[at[m]]) for m in g["mol"].unique()})
    asked = np.array([str(m) in row and int(f) in done for m, f in zip(panel.frame["mol"], fold)], bool)
    i_of = g["mol"].map(at).to_numpy(np.int64)
    cache = bench.KeyCache()
    keys = cache.get(g["smiles"], procs)
    hit = np.fromiter((isinstance(k, str) and k in panel.answers[i] for k, i in zip(keys, i_of)), bool, len(g))
    fps, ok = zfp.packed_many(g["smiles"].tolist(), procs)
    j_of = g["mol"].astype(str).map(row).to_numpy(np.int64)
    tower = lanes.Tower(ckpt, device)
    enc = np.full(len(g), np.nan, np.float32)
    for a in range(0, len(g), 8192):                             # the queries' z and e are read a block at a time
        sl = np.arange(a, min(a + 8192, len(g)))
        sl = sl[ok[sl]]
        if len(sl):
            order = np.argsort(j_of[sl], kind="stable")
            sl = sl[order]
            enc[sl] = _match_all(tower, fps[sl], zs[j_of[sl]], es[j_of[sl]])
    score = g["score"].to_numpy(np.float64)
    starts = np.flatnonzero(np.r_[True, i_of[1:] != i_of[:-1]])
    ends = np.r_[starts[1:], len(g)]
    res = {"molecules": int(asked.sum()), "folds": done, "files": len(files), "structures": int(len(g)), "lams": {}, "roles": {}}
    rr = {}
    for lam in LAMS:
        key = order_key(enc, score, lam)
        r = np.zeros(len(panel))
        firsts = 0
        for a, b in zip(starts, ends):
            o = np.argsort(-key[a:b], kind="stable")
            h = np.flatnonzero(hit[a:b][o])
            if len(h) and h[0] < top:
                r[i_of[a]] = 1.0 / (h[0] + 1)
            firsts += int(o[0] != 0)
        rr[lam] = r
        res["lams"][str(lam)] = {"new_firsts": firsts}
    for name in ("gold", "silver", "bronze", "every"):
        sel = asked & ((role == name) | (name == "every"))
        if not sel.any():
            continue
        table = {str(lam): {"mrr": float(rr[lam][sel].mean()), "first": float((rr[lam][sel] == 1.0).mean())} for lam in LAMS}
        best = max(LAMS, key=lambda lam: rr[lam][sel].mean())
        held = []
        for side in (0, 1):
            a_, b_ = sel & (fold % 2 == side), sel & (fold % 2 != side)
            if a_.any() and b_.any():
                pick = max(LAMS, key=lambda lam, a_=a_: rr[lam][a_].mean())
                held.append(float(rr[pick][b_].mean() - rr[float("inf")][b_].mean()))
        res["roles"][name] = {"n": int(sel.sum()), "by_lam": table, "best": best if np.isfinite(best) else "inf",
                              "own": float(rr[float("inf")][sel].mean()), "held": float(np.mean(held)) if held else None}
    res["minutes"] = round((time.time() - start) / 60, 1)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def measure_report(res: dict) -> list[str]:
    label = "ZGEN rerank"
    out = [f"{label} | {res['molecules']:,} panel molecules of the folds {', '.join(map(str, res['folds']))}, {res['structures']:,} written structures "
           f"({res['files']} files): the writings alone, ordered by the encoder's match + L x the generator's log-probability"]
    for name, v in res["roles"].items():
        cells = ", ".join(f"L {'inf (its own order)' if k == 'inf' else k}: {c['mrr']:.4f}" for k, c in v["by_lam"].items())
        out.append(f"{label} | {name} ({v['n']:,}) MRR@25 | {cells}")
        b = v["by_lam"][str(float(v["best"]))] if v["best"] != "inf" else v["by_lam"]["inf"]
        out.append(f"{label} | {name}: the generator's own order {v['own']:.4f} (the answer first {v['by_lam']['inf']['first']:.1%}) | the best, L {v['best']}: "
                   f"{b['mrr']:.4f} ({b['mrr'] - v['own']:+.4f}; the answer first {b['first']:.1%})"
                   + (f" | the L chosen on half the folds, measured on the other half: {v['held']:+.4f}" if v["held"] is not None else ""))
    out.append(f"{label} | {res['minutes']:.0f} minutes")
    return out


def cli(argv=None) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "measure":
        m = argparse.ArgumentParser(description="what ordering the writings by the encoder's match is worth on the bench")
        m.add_argument("--writings", nargs="+", required=True, help="folders of margin tests (panel_gen.parquet), or the files")
        m.add_argument("--pred", required=True, help="the fold copy's predictions for the panel (panel_pred_fold.npz)")
        m.add_argument("--ckpt", required=True, help="the fold copy of the encoder (enc_fold.pt)")
        m.add_argument("--folds", required=True)
        m.add_argument("--out", default=None)
        m.add_argument("--procs", type=int, default=8)
        m.add_argument("--device", default="cpu")
        a = m.parse_args(argv[1:])
        for line in measure_report(measure(a.writings, a.pred, a.ckpt, a.folds, a.out, a.procs, device=a.device)):
            print(line, flush=True)
        return
    if argv and argv[0] == "rows":
        m = argparse.ArgumentParser(description="the panel's writings as rows for the evidence table (casmi26.zero.table --lane5)")
        m.add_argument("--writings", nargs="+", required=True, help="folders of margin tests (panel_gen.parquet), or the files")
        m.add_argument("--pred", required=True, help="the fold copy's predictions for the panel (panel_pred_fold.npz)")
        m.add_argument("--ckpt", required=True, help="the fold copy of the encoder (enc_fold.pt)")
        m.add_argument("--folds", required=True)
        m.add_argument("--lanes", required=True, help="the bench's folder (lane_rows.parquet: the worlds of every molecule)")
        m.add_argument("--out", required=True, help="the folder for lane5_rows.parquet and lane5.json")
        m.add_argument("--procs", type=int, default=8)
        m.add_argument("--device", default="cpu")
        a = m.parse_args(argv[1:])
        for line in rows_report(rows(a.writings, a.pred, a.ckpt, a.folds, a.lanes, a.out, a.procs, device=a.device)):
            print(line, flush=True)
        return
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--test", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--gen", required=True, help="the generator's weights (gen.pt)")
    p.add_argument("--out", required=True, help="the submission to write")
    p.add_argument("--base", default=None, help="a submission of another list: the writings go into it (without: the writings alone)")
    p.add_argument("--at", type=int, default=3)
    p.add_argument("--take", type=int, default=3)
    p.add_argument("--sure", type=float, default=0.0, help="the probability of its first writing from which the generator counts as sure of a molecule")
    p.add_argument("--sure-at", type=int, default=1)
    p.add_argument("--sure-take", type=int, default=1)
    p.add_argument("--rerank", type=float, default=None, help="order by the encoder's match + this much of the generator's log-probability")
    p.add_argument("--hours", type=float, default=0.0)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--only", action="store_true", help="the writings (zgen_writings.parquet next to --out) and no submission")
    p.add_argument("--hold", action="store_true", help="the beam held to the query's mass (casmi26.zero.massbeam)")
    p.add_argument("--conds", type=int, default=1, help="conditions a molecule is written from: the whole ensemble's bits and groups of its members")
    a = p.parse_args(argv)
    run(a.test, a.pack, a.gen, a.out, a.base, a.at, a.take, a.hours, a.width, a.procs, a.limit, a.device, sure=a.sure, sure_at=a.sure_at,
        sure_take=a.sure_take, rerank=a.rerank, only=a.only, hold=a.hold, conds=a.conds)


if __name__ == "__main__":
    cli()
