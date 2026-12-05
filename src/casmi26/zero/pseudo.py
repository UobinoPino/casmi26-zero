"""Files like the test, played offline: what the steps that read a whole file are worth (casmi26.zero.after).

The steps after the gate read the test as a whole: the network of its molecules (net) and the rule that two molecules
of a file are not one structure (uniq). The bench scores every molecule alone, so it cannot say what they are worth,
and until now only the board could, one submission at a time and on a hundred and twenty molecules. Here files like the
test are drawn from the panel, and the steps run on each as they do in the kernel:

  a file     SIZE panel molecules (gold by default: the test's instrument, natural products), each in one world, the
             worlds drawn with the shares the board is believed to have (bench.QUOTA);
  its lists  every molecule's out-of-fold list in its world, as the gate cuts it: the first 25 structures with the
             logarithm of the probability the gate gave each, the evidence weighed in before the cut when asked for
             (--mass, --docs: what the lists for Kaggle carry);
  relatives  the test is not a random draw: natural products come in families, and the network lives on that. A share
             of every file (--relatives 0,0.3,0.6) is drawn as families, a molecule with some of its relatives among
             the panel's (Tanimoto of RELATIVE or more between the structures). The relatives are chosen by structure,
             never by spectrum: whether their spectra are alike enough for an edge is left to the step;
  the steps  net, uniq, both, and each at other strengths (VARIANTS). adducts and synth are not played: both read the
             training file, and every panel molecule is in it.

For every share of relatives the log says how dense the files' networks were (edges, molecules with a neighbour,
structures in several lists) and what each step changes: the mean over the draws of MRR@25 after the step minus before
it on the same file, with its standard error. The share to read is the one whose density is nearest to the real test's,
which the kernel's log gives (ZINFER after net: ... edges, ... molecules have a neighbour; ZINFER after uniq).

What this is and is not. A molecule's spectra are its query's (one library, the test's adducts), its list is out of
fold, and the steps are the kernel's own functions, so a gain here is one the lists and the code can give. The draws
come from one panel and share molecules: the error is that of the draw, smaller than the panel's own. And the panel's
families are not the test's: the row is chosen by the network's density, which is what the steps feel.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.zero import after as zafter
from casmi26.zero import bench

SIZE = 400                    # molecules of a file (the test has about as many)
DRAWS = 20                    # files drawn for every share of relatives
SHARES = (0.0, 0.3, 0.6)      # the share of a file drawn as families
RELATIVE = 0.5                # two panel molecules are relatives from this Tanimoto on
FAMILY = 3                    # the mean size of a family
ALL = 1_000_000               # "every spectrum of the query": no cut by number
VARIANTS = (                  # name, the steps, the constants of casmi26.zero.after that differ
    ("net", "net", {}),
    ("uniq", "uniq", {}),
    ("net,uniq", "net,uniq", {}),
    ("net w 0.6", "net", {"NET_W": 0.6}),
    ("net w 1", "net", {"NET_W": 1.0}),
    ("uniq same 0.5", "uniq", {"SAME": 0.5}),
    ("uniq same 0.95", "uniq", {"SAME": 0.95}),
)
_STATE: dict = {}


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the lists ---------------------------------------------------------------------------------------------------------
def gate_lists(rank_dir, folds, lanes, docs=None, procs: int = 1, mass: float = 1.0, docs_w: float = 0.3, start: float | None = None):
    """Every (molecule, world)'s list as the gate cuts it, out of fold: the Judge of Phase 1 and one line per structure
    (mol, world, rank, metric_key, key14, smiles, set, lib_best, final = the logarithm of its probability)."""
    from casmi26.zero import docs as zdocs
    from casmi26.zero import evid, gate, rank

    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    judge = rank.Judge(folds, lanes, t, procs)
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    found = None
    if docs and docs_w:
        q = t["q_mass"].to_numpy(np.float64)
        found = zdocs.read(docs, np.unique(q[np.isfinite(q)]), evid.DOCS_PPM)
    parts = []
    for k in kinds:
        s = sets[k]
        x = np.asarray(scores[k][kag[k]["by"]], np.float64) / float(kag[k]["temperature"] or 1.0)
        if found is not None and k in evid.DOCS_KINDS:
            x = x + docs_w * zdocs.of(found, s.t["key14"].to_numpy(dtype=object))
        f = s.t[["mol", "world", "lane", "key14", "smiles"]].copy()
        f["set"] = k
        f["lib_best"] = s.t["lib_best"].to_numpy(np.float64) if "lib_best" in s.t.columns else np.nan
        f["ppm"] = evid.ppm_of(s.t)
        f["prob"] = float(kag["priors"][k]) * rank.softmax(x, s.starts, s.sizes)
        parts.append(f)
    rows = pd.concat(parts, ignore_index=True)
    group = (rows["mol"].astype(str) + rows["world"].astype(str)).to_numpy()
    if mass:                                                  # the kernel's: the constants, a list's chances keeping their sum
        ll = evid.evidence(group, rows["ppm"].to_numpy(np.float64), evid.MU, evid.SIGMA)
        rows["prob"] = evid.weigh(rows["prob"].to_numpy(np.float64), group, ll, mass)
    rows["final"] = np.log(np.maximum(rows["prob"].to_numpy(np.float64), 1e-300))
    rows = rows.drop(columns=["ppm", "prob"]).sort_values(["mol", "world", "final"], ascending=[True, True, False], kind="stable")
    rows = rows[rows.groupby(["mol", "world"], sort=False).cumcount() < rank.SHORT].reset_index(drop=True)
    rows["metric_key"] = judge.cache.get(rows["smiles"], procs)
    rows, _ = bench.enforce(rows, judge.panel)
    lists = bench.merge(rows, "final")
    lists = lists[lists["rank"] <= bench.TOP].reset_index(drop=True)
    if start is not None:
        _log(f"lists: {len(t):,} candidates in the sets {''.join(kinds)}, {lists.groupby(['mol', 'world']).ngroups:,} lists of {bench.TOP} at most"
             + (f", docs {docs_w:g} inside K and P ({len(found):,} documented structures)" if found is not None else ", no documentation")
             + (f", mass {mass:g}" if mass else ", no mass"), start)
    return judge, lists


# ---- a file ------------------------------------------------------------------------------------------------------------
def relatives_of(fp: np.ndarray, pool: np.ndarray, at: float = RELATIVE) -> dict:
    """{molecule of the pool: the pool's other molecules whose structure is its relative (Tanimoto of `at` or more)}."""
    sub = fp[pool]
    out = {}
    for n, i in enumerate(pool):
        sim = bench.tanimoto(sub, sub[n])
        sim[n] = 0.0
        out[int(i)] = pool[sim >= at]
    return out


def draw(rng, pool: np.ndarray, relatives: dict, size: int, share: float, family: int = FAMILY) -> np.ndarray:
    """A file's molecules: `share` of them as families (a molecule and relatives of it, FAMILY together on average),
    the others at random."""
    size = min(int(size), len(pool))
    want = int(round(size * share))
    chosen, inside = [], set()
    for i in rng.permutation(pool):
        left = want - len(chosen)
        if left < 2:
            break
        i = int(i)
        if i in inside:
            continue
        free = [int(j) for j in relatives[i] if int(j) not in inside]
        if not free:
            continue
        n = min(len(free), int(rng.geometric(1.0 / max(family - 1, 1))), left - 1)
        members = [i, *(int(j) for j in rng.choice(free, n, replace=False))]
        chosen += members
        inside.update(members)
    rest = [int(i) for i in rng.permutation(pool) if int(i) not in inside][: size - len(chosen)]
    return np.array(chosen + rest, np.int64)


def worlds_of(rng, mols: np.ndarray, worlds: list, can: dict, quota: dict | None = None) -> list:
    """A world for every molecule of a file, so that the worlds take their shares of the file (quota, over the worlds
    present). can: {world: one flag per panel molecule}, the molecules that can live in it (a world not named takes any).
    The worlds that cannot take every molecule choose first, the one with the fewest to choose from before the others;
    what one of them cannot fill goes to the worlds that take any, by their shares."""
    quota = quota or bench.QUOTA
    mols = np.asarray(mols)
    left = [int(n) for n in rng.permutation(len(mols))]                  # places in the file, in the order they are given out
    out: list = [None] * len(mols)
    total = sum(quota[w] for w in worlds)
    want = {w: quota[w] / total * len(mols) for w in worlds}
    tight = sorted((w for w in worlds if w in can), key=lambda w: sum(bool(can[w][int(mols[n])]) for n in left) / max(want[w], 1e-9))
    for w in tight:
        mine = [n for n in left if can[w][int(mols[n])]][: int(round(want[w]))]
        for n in mine:
            out[n] = w
        taken = set(mine)
        left = [n for n in left if n not in taken]
    free = [w for w in worlds if w not in can]
    if free and left:
        share = np.array([quota[w] for w in free], np.float64)
        share = share / share.sum()
        counts = np.floor(share * len(left)).astype(np.int64)
        for k in np.argsort(-(share * len(left) - counts), kind="stable")[: len(left) - int(counts.sum())]:
            counts[k] += 1
        at = 0
        for w, c in zip(free, counts):
            for n in left[at : at + int(c)]:
                out[n] = w
            at += int(c)
    return out


class Spectra:
    """A file's spectra as the network reads them (the kernel's store): the training cache, a molecule's rows its query's."""

    def __init__(self, data, rows: dict):
        self.off, self.mz, self.it = data.off, data.mz, data.it
        self.row_adduct, self.row_prec = data.row_adduct, data.row_prec
        self._rows = rows

    def rows_of(self, i: int) -> np.ndarray:
        return self._rows[i]


def reciprocal(keys, answers, top: int = bench.TOP) -> float:
    for n, k in enumerate(keys[:top]):
        if k in answers:
            return 1.0 / (n + 1)
    return 0.0


def play(mols: np.ndarray, worlds: list, lists: dict, answers: list, spectra: dict, data, n_adducts: int, variants=VARIANTS) -> dict:
    """One file through the steps. mols: panel positions; lists: {(position, world): frame in the gate's order}; spectra:
    {position: the query's rows in the cache}. -> the reciprocal ranks before and after every variant, and what the
    network and the shared structures of the file were."""
    ids = list(range(len(mols)))
    mine = {n: lists[(int(mols[n]), worlds[n])] for n in ids if (int(mols[n]), worlds[n]) in lists}
    store = Spectra(data, {n: spectra.get(int(mols[n]), np.zeros(0, np.int64)) for n in ids})
    before = np.array([reciprocal(mine[n]["metric_key"].tolist(), answers[int(mols[n])]) if n in mine else 0.0 for n in ids])
    out = {"before": before, "after": {}, "info": {}}
    memo: dict = {}
    real = zafter.edges

    def edges(store_, ids_, n_adducts_, seconds=zafter.NET_SECONDS):
        key = (zafter.EDGE, zafter.MATCHES)
        if key not in memo:
            memo[key] = real(store_, ids_, n_adducts_, seconds)
        return dict(memo[key][0]), dict(memo[key][1])

    zafter.edges = edges
    try:
        for name, steps, consts in variants:
            kept = {c: getattr(zafter, c) for c in consts}
            for c, v in consts.items():
                setattr(zafter, c, v)
            try:
                final, info = zafter.apply(steps, mine, store, None, [], n_adducts)
            finally:
                for c, v in kept.items():
                    setattr(zafter, c, v)
            out["after"][name] = np.array([reciprocal(final[n]["metric_key"].tolist(), answers[int(mols[n])]) if n in final else 0.0 for n in ids])
            for step in info["steps"]:
                if not consts and step not in out["info"]:
                    out["info"][step] = info[step]
    finally:
        zafter.edges = real
    return out


def _one(task: tuple) -> dict:
    share, seed = task
    s = _STATE
    rng = np.random.default_rng(seed)
    mols = draw(rng, s["pool"], s["relatives"], s["size"], share)
    worlds = worlds_of(rng, mols, s["worlds"], s["can"])
    got = play(mols, worlds, s["lists"], s["answers"], s["spectra"], s["data"], s["n_adducts"], s["variants"])
    return {"share": share, "seed": seed, "worlds": worlds, **got}


# ---- the measurement -----------------------------------------------------------------------------------------------------
def summary(results: list, worlds: list) -> dict:
    """The draws of one share of relatives -> the network's density, the lists before, what every variant changes."""
    n = len(results)
    out: dict = {"draws": n, "molecules": int(np.mean([len(r["before"]) for r in results])) if n else 0}
    if not n:
        return out
    net = [r["info"].get("net") for r in results if r["info"].get("net")]
    uni = [r["info"].get("uniq") for r in results if r["info"].get("uniq")]
    size = max(out["molecules"], 1)
    if net:
        out["network"] = {"edges": round(float(np.mean([d["edges"] for d in net])), 1),
                          "with_a_neighbour": round(float(np.mean([d["molecules_with_a_neighbour"] for d in net])) / size, 4),
                          "neighbours_median": round(float(np.mean([d["neighbours_median"] for d in net])), 1)}
    if uni:
        out["shared"] = {"structures_in_several_lists": round(float(np.mean([d["structures_in_several_lists"] for d in uni])), 1),
                         "first_in_several_lists": round(float(np.mean([d["first_in_several_lists"] for d in uni])), 1)}
    out["before"] = round(float(np.mean([r["before"].mean() for r in results])), 4)
    out["variants"] = {}
    for name in results[0]["after"]:
        gain = np.array([float((r["after"][name] - r["before"]).mean()) for r in results])
        moved = np.array([float((r["after"][name] != r["before"]).mean()) for r in results])
        by = {}
        for w in worlds:
            d = np.concatenate([(r["after"][name] - r["before"])[np.array([x == w for x in r["worlds"]], bool)] for r in results])
            by[w] = round(float(d.mean()), 4) if len(d) else None
        out["variants"][name] = {"gain": round(float(gain.mean()), 5), "se": round(float(gain.std(ddof=1) / np.sqrt(n)), 5) if n > 1 else None,
                                 "draws_better": int((gain > 1e-12).sum()), "draws_worse": int((gain < -1e-12).sum()),
                                 "answers_moved": round(float(moved.mean()), 4), "worlds": by}
    return out


def lines(report: dict) -> list[str]:
    p = report["params"]
    out = [f"ZPSEUDO files of {p['size']:,} molecules ({', '.join(p['roles'])}; {p['pool']:,} to draw from, {p['with_relatives']:,} of them with a "
           f"relative at Tanimoto {p['relative']:g} or more), {p['draws']} files for every share of relatives; the lists "
           + ("with " + " and ".join(x for x in (f"mass {p['mass']:g}" if p["mass"] else "", f"docs {p['docs_w']:g}" if p["docs"] else "") if x)
              if p["mass"] or p["docs"] else "of Phase 1 as they are")
           + f"; MRR@{bench.TOP} before the steps, then what each changes on the same files (mean over the files, +- its standard error)"]
    for share, d in report["shares"].items():
        head = f"ZPSEUDO relatives {float(share):4.0%}"
        if not d.get("draws"):
            continue
        net, sh = d.get("network"), d.get("shared")
        out.append(f"{head} | the files: " + (f"{net['edges']:,.0f} edges, {net['with_a_neighbour']:.0%} of the molecules have a neighbour (median "
                                              f"{net['neighbours_median']:.0f})" if net else "no network played")
                   + (f"; {sh['structures_in_several_lists']:,.0f} structures in several lists, {sh['first_in_several_lists']:,.0f} first in several" if sh else "")
                   + f" | before {d['before']:.4f}")
        for name, v in d["variants"].items():
            se = f" +- {v['se']:.4f}" if v["se"] is not None else ""
            by = " ".join(f"{w} {x:+.4f}" for w, x in v["worlds"].items() if x is not None)
            out.append(f"{head} | {name:15} {v['gain']:+.4f}{se} (better in {v['draws_better']} files, worse in {v['draws_worse']}; "
                       f"{v['answers_moved']:.1%} of the answers moved) | by world: {by}")
    out.append("ZPSEUDO read the share whose files are nearest to the test's: the kernel's log of a list with the steps says it "
               "(ZINFER after net: ... edges, ... molecules have a neighbour; ZINFER after uniq: ... structures are in more than one list)")
    return out


def run(rank_dir, folds, lanes, cache, out, docs=None, procs: int = 1, size: int = SIZE, draws: int = DRAWS, shares=SHARES,
        roles=("gold",), mass: float = 1.0, docs_w: float = 0.3, relative: float = RELATIVE, seed: int = 0, variants=VARIANTS) -> dict:
    from casmi26.zero.encoder import N_TEST_ADDUCTS, Data

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    judge, lists = gate_lists(rank_dir, folds, lanes, docs, procs, mass, docs_w, start)
    panel = judge.panel
    at = panel.index()
    role = panel.frame["role"].to_numpy(dtype=object)
    data = Data(cache)
    index = {m: i for i, m in enumerate(data.mols["mol"].to_numpy(dtype=object))}
    names = panel.frame["mol"].to_numpy(dtype=object)
    spectra = {i: data.query_rows(index[m], ALL) for i, m in enumerate(names) if m in index and role[i] in roles}
    pool = np.array(sorted(i for i, rows in spectra.items() if len(rows)), np.int64)
    if len(pool) < 20:
        raise SystemExit(f"ZPSEUDO FAILED: {len(pool)} panel molecules of the roles {', '.join(roles)} have spectra in {cache}: too few to draw files from")
    relatives = relatives_of(panel.fp, pool, relative)
    by_list = {(at[m], w): g.reset_index(drop=True) for (m, w), g in lists.groupby(["mol", "world"], sort=False) if at.get(m) in spectra}
    worlds = list(judge.worlds)
    can = {w: np.asarray(v, bool) for w, v in judge.eligible.items()}
    _STATE.update(pool=pool, relatives=relatives, size=size, worlds=worlds, can=can, lists=by_list, answers=panel.answers, spectra=spectra,
                  data=data, n_adducts=N_TEST_ADDUCTS, variants=variants)
    with_rel = int(sum(1 for i in pool if len(relatives[int(i)])))
    _log(f"panel: {len(pool):,} molecules to draw from ({', '.join(roles)}), {with_rel:,} with a relative, {len(by_list):,} lists of theirs in the "
         f"worlds {''.join(worlds)}; {draws} files of {min(size, len(pool)):,} for each of {len(shares)} shares of relatives, {procs} processes", start)
    tasks = [(float(share), int(seed) * 100_003 + 1_000 * n + d) for n, share in enumerate(shares) for d in range(draws)]
    if procs > 1 and len(tasks) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(procs, len(tasks))) as pool_:
            results = pool_.map(_one, tasks, chunksize=1)
    else:
        results = [_one(t) for t in tasks]
    _log(f"{len(results):,} files played", start)
    report = {"rank": str(rank_dir), "params": {"size": int(min(size, len(pool))), "draws": int(draws), "roles": list(roles), "pool": int(len(pool)),
                                                "with_relatives": with_rel, "relative": relative, "family": FAMILY, "mass": mass,
                                                "docs": bool(docs and docs_w), "docs_w": docs_w, "seed": seed,
                                                "variants": [[n, s, c] for n, s, c in variants]},
              "shares": {f"{share:g}": summary([r for r in results if r["share"] == float(share)], worlds) for share in shares}}
    report["seconds"] = round(time.time() - start, 1)
    (out / "pseudo.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    for line in lines(report):
        print(line, flush=True)
    print(f"ZPSEUDO done: {out / 'pseudo.json'}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True, help="Phase 1 of the run (table.parquet, oof.parquet, rank.json)")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True, help="the run's bench (reach.csv, keycache.parquet)")
    ap.add_argument("--cache", required=True, help="the training spectra (casmi26.zero.encdata)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=None, help="the documentation's table: with it the lists carry docs inside K and P, as the lists for Kaggle do")
    ap.add_argument("--docs-weight", type=float, default=0.3)
    ap.add_argument("--mass", type=float, default=1.0, help="the weight of the mass evidence in the lists (0: none)")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--relatives", default=",".join(f"{x:g}" for x in SHARES), help="the shares of a file drawn as families, each measured")
    ap.add_argument("--relative", type=float, default=RELATIVE, help="two panel molecules are relatives from this Tanimoto on")
    ap.add_argument("--roles", default="gold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    run(a.rank, a.folds, a.lanes, a.cache, a.out, a.docs, a.procs, a.size, a.draws, tuple(float(x) for x in a.relatives.split(",") if x.strip()),
        tuple(x.strip() for x in a.roles.split(",") if x.strip()), a.mass, a.docs_weight, a.relative, a.seed)


if __name__ == "__main__":
    main()
