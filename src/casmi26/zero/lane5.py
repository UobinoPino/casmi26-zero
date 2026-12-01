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

The beam search needs a GPU: about 2 s a molecule on an L4 at width 256, minutes on a CPU. Without one the width
falls to CPU_WIDTH and the log says FALLBACK. The writing is held to `hours`: the molecules it does not reach have no
writing, and the log says TIME SHORT.

    python -m casmi26.zero.lane5 --test test.parquet --pack PACK --gen gen.pt --out submission.csv
                                 [--base submission_of_a_list.csv --at 3 --take 3 [--sure 0.9 --sure-at 1 --sure-take 1]]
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


def _log(message: str, start: float) -> None:
    print(f"[lane5 {time.time() - start:7.0f}s] {message}", flush=True)


def write(test, pack, ckpt, out, hours: float = 0.0, width: int = WIDTH, limit: int = 0, device: str | None = None,
          enveda: bool = True) -> dict:
    """G's writings for the molecules of a query file, in the parquet file `out`. Returns what was done; a molecule
    that breaks is counted (failed) and has no writing."""
    import torch

    from casmi26.zero import fp as zfp
    from casmi26.zero import gen, infer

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
    z, _, qmass, todo = infer.encode_queries(store, queries, members, dev, ab, failed)
    todo = todo[np.isfinite(qmass[todo]) & (qmass[todo] > 0)]
    del members
    model, vocab, cfg, state = gen.load(ckpt, dev)
    fallback = None
    if dev.type != "cuda" and width > CPU_WIDTH:
        fallback = f"no GPU: the beam is {CPU_WIDTH} wide, not {width}"
        width = CPU_WIDTH
    tuned = state.get("tuned") or {}
    _log(f"{len(todo):,} of {n:,} molecules have a query the encoder read; generator {state.get('name') or cfg.kind} "
         f"(step {int(state.get('step', 0)):,}" + (f", tuned {tuned.get('steps'):,} steps on the encoder's own bits" if tuned else "")
         + f") on {dev}, beam {width}", start)
    limit_s = hours * 3600.0 if hours and hours > 0 else None
    rows, stats, left = [], [], 0
    took = []
    for count, i in enumerate(todo.tolist()):
        if limit_s is not None and time.time() - start > limit_s:
            left = len(todo) - count
            break
        t0 = time.time()
        cond = gen.condition_from_logits(z[i])
        df = st = None
        for w in (width, max(width // 4, 4)):
            try:
                df, st = gen.generate(model, vocab, cfg.kind, cond, float(qmass[i]), state.get("canvas"), dev, w)
                break
            except Exception as err:  # noqa: BLE001
                text = f"{type(err).__name__}: {err}"
                if "out of memory" in text.lower() and w == width and dev.type == "cuda":
                    torch.cuda.empty_cache()                       # a long molecule at the full width: once more, narrower
                    continue
                failed.append((i, "lane 5", text))
                break
        took.append(time.time() - t0)
        if df is None:
            continue
        stats.append({"mol": i, "bits": int(len(cond[0])), **st, "kept": int(len(df))})
        if len(df):
            rows.append(df.assign(mol=i, place=np.arange(1, len(df) + 1), molecule_id=str(names[i])))
        if count and count % 50 == 0:
            _log(f"{count:,} of {len(todo):,} molecules, {float(np.mean(took)):.1f} s each", start)
    cols = ["molecule_id", "mol", "place", "smiles", "score"]
    table = pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame({c: [] for c in cols})
    table.to_parquet(out, index=False)
    st = pd.DataFrame(stats)
    info = {"molecules": n, "with_query": int(len(todo)), "written": int(table["mol"].nunique()) if len(table) else 0,
            "structures": float(st["kept"].median()) if len(st) else 0.0, "valid": float(st["valid"].mean()) if len(st) else 0.0,
            "right_mass": float(st["right_mass"].mean()) if len(st) else 0.0, "bits": float(st["bits"].median()) if len(st) else 0.0,
            "width": int(width), "device": str(dev), "seconds": round(time.time() - start, 1),
            "each": round(float(np.mean(took)), 2) if took else 0.0, "left": int(left), "fallback": fallback,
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
           + f" | beam {info['width']} on {info['device']}, {info['each']:.1f} s a molecule, {info['seconds'] / 60:.0f} minutes"]
    if info.get("fallback"):
        out.append(f"ZINFER FALLBACK: lane 5, {info['fallback']}")
    if info.get("left"):
        out.append(f"ZINFER TIME SHORT: lane 5 did not reach {info['left']:,} of {info['with_query']:,} molecules")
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
        limit: int = 0, device: str | None = None, enveda: bool = True, sure: float = 0.0, sure_at: int = 1, sure_take: int = 1) -> dict:
    """The writings of a query file and the submission made of them: alone, or inside the list `base`. `out` is the
    submission; the writings and what was done are written next to it (zgen_writings.parquet, zgen.json)."""
    out = Path(out)
    info = write(test, pack, ckpt, out.with_name(FILE), hours, width, limit, device, enveda)
    names = info.pop("names")
    writings = pd.read_parquet(out.with_name(FILE))
    if base is None:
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


def cli(argv=None) -> None:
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
    p.add_argument("--hours", type=float, default=0.0)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    run(a.test, a.pack, a.gen, a.out, a.base, a.at, a.take, a.hours, a.width, a.procs, a.limit, a.device, sure=a.sure, sure_at=a.sure_at,
        sure_take=a.sure_take)


if __name__ == "__main__":
    cli()
