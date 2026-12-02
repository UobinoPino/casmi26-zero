"""More structures for the encoder's simulated spectra (the plan's E3): what is known of the hidden test's masses, and
the structures of PubChem that look like natural products over that range.

The test file a participant sees is made of training examples; the real one replaces it when a notebook is scored and
is only described: about 400 molecules, monoisotopic masses from 157 to 1,159 Da, the median at 348. The simulated
natural products of the recipe E2 lie where the platform's training molecules do (247 to 429 Da), and those are
synthetic screening compounds: a good part of the test is outside. Two things here:

  mass_prior    masses spread as a test with that minimum, median and maximum would be if its masses were log-normal
                on each side of the median (one width below it, one above): what the draws of the simulated structures
                follow (mass_weights). It is a guess that keeps the three numbers the competition gives, no more
  build         from the generators' table (casmi26.zero.gen data: DATA/mols.parquet, ten million structures of PubChem
                drawn at random between 100 and 1,250 Da, one neutral piece of the test's elements, with RDKit's
                NP-likeness; the panel and its margin are not in it), the PubChem rows (src 2) with NP-likeness above
                --np-min and a mass in the range: --limit of them, drawn so that their masses follow the prior.
                casmi26.zero.simspec --extra writes the spectra the simulator predicts for them and the encoder trains
                on them as on COCONUT's natural products (casmi26.zero.encoder --sim-extra)
Nothing of the test is read: no file of it, only the three numbers of its description. What the encoder's fold copy may
not see is decided where the spectra are written (casmi26.zero.simspec: the split's margin).

    python -m casmi26.zero.simextra --table DATA/mols.parquet --out extra.parquet [--mass 157 348 1159]
        [--limit 300000] [--np-min 0] [--seed 0]
Writes OUT (smiles, key14 (none: the table has no keys), mass, np, rank 1) sorted by mass, and OUT.json beside it,
last: a table without it is made again; with the same table and options it is kept. Lines to read: ZSIMEXTRA.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

SCHEMA = "zero-simextra-2"
TEST_MASS = (157.0, 348.0, 1159.0)         # the hidden test, as the competition describes it: lowest, median, highest
TEST_MOLECULES = 400


def log(message: str) -> None:
    print(f"[zsimextra {time.strftime('%H:%M:%S')}] {message}", flush=True)


def mass_prior(lo: float, median: float, hi: float, n: int = TEST_MOLECULES) -> np.ndarray:
    """n masses, sorted: the quantiles of a distribution that is log-normal below the median and log-normal above it,
    each side as wide as it takes for the lowest of n to be `lo` and the highest `hi`."""
    if not (0 < lo < median < hi) or n < 3:
        raise ValueError(f"a mass prior needs 0 < lowest < median < highest and three molecules or more, not {lo}, {median}, {hi}, {n}")
    nd = NormalDist()
    z = np.array([nd.inv_cdf((i + 0.5) / n) for i in range(n)])
    top = -z[0]                                                 # how many widths away the lowest and the highest of n lie
    width = np.where(z < 0, np.log(median / lo) / top, np.log(hi / median) / top)
    return float(median) * np.exp(z * width)


def mass_weights(mass: np.ndarray, centres: np.ndarray, lo: float, hi: float, step: float = 25.0, even: float = 0.2) -> np.ndarray:
    """A weight for every structure of a pool so that, drawn by it, the pool has the masses of `centres`: the share of
    the centres in the structure's bin of `step` Da (mixed with `even` of an even spread, so that no bin of the range
    is left out), divided by the pool's structures in that bin."""
    mass = np.asarray(mass, np.float64)
    if not len(mass):
        return np.zeros(0)
    edges = np.arange(np.floor(lo / step) * step, hi + step, step)
    nb = max(1, len(edges) - 1)
    at = lambda m: np.clip(((np.asarray(m, np.float64) - edges[0]) // step).astype(np.int64), 0, nb - 1)  # noqa: E731
    want = np.bincount(at(centres), minlength=nb).astype(np.float64) if len(centres) else np.zeros(nb)
    want = (1 - even) * want / want.sum() + even / nb if want.sum() > 0 else np.full(nb, 1.0 / nb)
    have = np.bincount(at(mass), minlength=nb).astype(np.float64)
    return want[at(mass)] / np.maximum(have[at(mass)], 1.0)


def _file_id(path) -> list | None:
    p = Path(path) if path else None
    return [str(p), p.stat().st_size, int(p.stat().st_mtime)] if p and p.exists() else None


def signature(table, mass, limit: int, np_min: float, seed: int) -> dict:
    return {"schema": SCHEMA, "table": _file_id(table), "mass": [float(x) for x in mass], "limit": int(limit), "np_min": float(np_min), "seed": int(seed)}


def lines(info: dict) -> list:
    lo, med, hi = info["mass"]
    q = info["chosen_mass"]
    return [
        f"ZSIMEXTRA the hidden test as the competition describes it: masses from {lo:g} to {hi:g} Da, the median at {med:g}; the draws follow a "
        f"guess that keeps those three numbers ({info['prior_above']:.0%} of it above {info['band'][1]:g} Da, {info['prior_below']:.0%} below {info['band'][0]:g})",
        f"ZSIMEXTRA the generators' table {info['table']}: {info['pubchem']:,} structures of PubChem in that range, {info['np_like']:,} of them "
        f"with NP-likeness above {info['np_min']:g}",
        f"ZSIMEXTRA chosen: {info['chosen']:,} structures, masses from {q[0]:.0f} to {q[4]:.0f} Da (half of them between {q[1]:.0f} and {q[3]:.0f}, "
        f"the middle one at {q[2]:.0f}), written to {info['out']} in {info['seconds'] / 60:.1f} minutes",
    ]


def build(table, out, mass=TEST_MASS, limit: int = 300_000, np_min: float = 0.0, seed: int = 0, band=(247.0, 429.0)) -> dict:
    """band: where the simulated natural products of the recipe E2 lie; only for the line that says how much of the
    prior is outside."""
    import pyarrow.dataset as pads

    start = time.time()
    table, out = Path(table), Path(out)
    lo, med, hi = (float(x) for x in mass)
    note = out.with_name(out.name + ".json")
    sig = signature(table, (lo, med, hi), limit, np_min, seed)
    if out.exists() and note.exists():
        old = json.loads(note.read_text())
        if old.get("signature") == sig:
            log(f"{out} was made from the same table and options: kept")
            return old
    note.unlink(missing_ok=True)
    if not table.is_file():
        raise FileNotFoundError(f"no table of the generators at {table} (python -m casmi26.zero.gen data writes DATA/mols.parquet)")
    ds = pads.dataset(table)
    need = {"smiles", "mass", "np", "src"}
    if not need <= set(ds.schema.names):
        raise KeyError(f"{table} has no {sorted(need - set(ds.schema.names))}: it is not the generators' table")
    f = pads.field
    in_range = (f("src") == 2) & (f("mass") >= lo) & (f("mass") <= hi)
    n_pub = ds.count_rows(filter=in_range)
    t = ds.to_table(columns=["smiles", "mass", "np"], filter=in_range & (f("np") > float(np_min))).to_pandas()
    t = t[t["smiles"].notna()].drop_duplicates("smiles").reset_index(drop=True)
    log(f"{n_pub:,} structures of PubChem between {lo:g} and {hi:g} Da in {table}, {len(t):,} with NP-likeness above {np_min:g}")
    if not len(t):
        raise RuntimeError(f"no structure of PubChem with NP-likeness above {np_min:g} between {lo:g} and {hi:g} Da in {table}")
    centres = mass_prior(lo, med, hi)
    m = t["mass"].to_numpy(np.float64)
    k = min(int(limit), len(t)) if limit else len(t)
    if k < len(t):                                              # without putting one back, each with the chance of its weight
        w = np.maximum(mass_weights(m, centres, lo, hi), 1e-300)
        key = np.log(np.random.default_rng(seed).random(len(t))) / w
        pick = np.sort(np.argpartition(-key, k - 1)[:k])
    else:
        pick = np.arange(len(t))
    chosen = t.iloc[pick].sort_values("mass", kind="stable").reset_index(drop=True)
    chosen = pd.DataFrame({"smiles": chosen["smiles"].to_numpy(dtype=object), "key14": np.full(len(chosen), None, dtype=object),
                           "mass": chosen["mass"].to_numpy(np.float64), "np": chosen["np"].to_numpy(np.float32),
                           "rank": np.ones(len(chosen), np.int8)})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    chosen.to_parquet(tmp, index=False)
    tmp.replace(out)
    info = {"schema": SCHEMA, "mass": [lo, med, hi], "band": [float(band[0]), float(band[1])],
            "prior_above": float((centres > band[1]).mean()), "prior_below": float((centres < band[0]).mean()),
            "table": str(table), "pubchem": int(n_pub), "np_like": int(len(t)), "np_min": float(np_min), "chosen": int(len(chosen)),
            "chosen_mass": [float(x) for x in np.percentile(chosen["mass"], [0, 25, 50, 75, 100])], "limit": int(limit), "seed": int(seed),
            "out": str(out), "seconds": round(time.time() - start, 1), "signature": sig}
    note.write_text(json.dumps(info, indent=1) + "\n")
    for line in lines(info):
        print(line, flush=True)
    return info


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="the generators' table: DATA/mols.parquet of casmi26.zero.gen data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mass", type=float, nargs=3, default=list(TEST_MASS), metavar=("LOWEST", "MEDIAN", "HIGHEST"),
                    help="the masses of the hidden test, as the competition describes them")
    ap.add_argument("--limit", type=int, default=300_000); ap.add_argument("--np-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    build(a.table, a.out, a.mass, a.limit, a.np_min, a.seed)


if __name__ == "__main__":
    cli()
