"""Export competition training spectra as a DiffMS / MIST dataset: labels.tsv, subformulae/<spec>.json (DiffMS's own
subformula assignment, src.mist.utils.spectra_utils.get_output_dict, 15 ppm as MIST's defaults), splits/split.tsv,
molecules.tsv (one row per entry: structure, scaffold, split, precursor m/z) and peaks.parquet (the merged peaks).

One entry per structure and adduct, as the hidden test gives one molecule with several spectra (CE 20/40/60): all its
spectra of that adduct merged (each scaled to max 1, peaks within MERGE_PPM merged by max, peaks above the precursor
dropped, the TOP_PEAKS strongest kept, scaled to max 1 again).
Split by generic Murcko scaffold (a hash of it decides; acyclic structures by their own key), so no test structure
shares a ring system with a training one -- the check the September class-3 simulation lacked.
Elements DiffMS can build: C, H, N, O, P, S, Cl, F; anything else is skipped.
Run with DiffMS's python and PYTHONPATH=<DiffMS>:<DiffMS>/src:
    python diffms_export.py --train train.parquet --out DIR [--libs enveda-180 | all] [--adducts "[M+H]+,[M+Na]+"]
        [--by-lib] [--exclude-structures-of enveda-np-examples]
        [--max-train N] [--max-test N] [--seen labels.tsv ...] [--workers 16]
"""
import argparse, hashlib, json, os, re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ALLOWED = {"C", "H", "N", "O", "P", "S", "Cl", "F"}
MERGE_PPM, TOP_PEAKS, PPM = 10.0, 100, 15.0
COLS = ["ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "molecular_formula", "ionization_mode", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev"]
ORBI = re.compile(r"orbitrap|q ?exactive|qft|itft|it-ft|exploris|lumos|fusion|velos|elite|ftms", re.I)
TOF = re.compile(r"tof|q-tof|qtof|timstof|tims|synapt|xevo|maxis|impact|triple ?tof|sciex 5600|6530|6545|6550", re.I)


# adduct spellings found in spectral libraries -> one name each; the name DiffMS's sub-formula code uses for it
ADDUCT_ALIASES = {"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+NH4]+": "[M+NH4]+", "[M+H3N+H]+": "[M+NH4]+",
                  "[M+K]+": "[M+K]+", "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+"}
MIST_ION = {"[M+NH4]+": "[M+H3N+H]+"}


def canon_adduct(a) -> str:
    return ADDUCT_ALIASES.get(str(a), str(a))


def mist_ion(a) -> str:
    return MIST_ION.get(canon_adduct(a), canon_adduct(a))


def instrument_class(s) -> str:
    """orbitrap | tof | other: the model's instrument token (the hidden test is Enveda timsTOF: tof)."""
    s = str(s or "")
    return "orbitrap" if ORBI.search(s) else "tof" if TOF.search(s) else "other"


def ce_mean(evs) -> float:
    v = [float(np.mean(e)) for e in evs if e is not None and len(e) and np.isfinite(np.mean(e))]
    return float(np.median(v)) if v else float("nan")


def formula_ok(f):
    if not isinstance(f, str) or not re.fullmatch(r"([A-Z][a-z]?\d*)+", f):
        return False
    return set(re.findall(r"[A-Z][a-z]?", f)) <= ALLOWED


def merge_peaks(spectra, precursor):
    mz, it = [], []
    for m, i in spectra:
        if m is None or i is None:
            continue
        m, i = np.asarray(m, float), np.asarray(i, float)
        if len(m) == 0 or len(m) != len(i):               # public libraries: empty or malformed spectra
            continue
        ok = np.isfinite(m) & np.isfinite(i) & (m > 0)
        m, i = m[ok], i[ok]
        if len(m) == 0 or i.max() <= 0:
            continue
        mz.append(m); it.append(i / i.max())
    if not mz or not np.isfinite(precursor):
        return None
    mz, it = np.concatenate(mz), np.concatenate(it)
    keep = mz <= precursor + 0.01
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or it.max() <= 0:                    # every peak above the precursor (a wrong precursor m/z)
        return None
    o = np.argsort(mz); mz, it = mz[o], it[o]
    out_m, out_i = [], []
    for m, i in zip(mz, it):
        if out_m and (m - out_m[-1]) / m * 1e6 <= MERGE_PPM:
            if i > out_i[-1]:
                out_m[-1], out_i[-1] = m, i
        else:
            out_m.append(m); out_i.append(i)
    out_m, out_i = np.array(out_m), np.array(out_i)
    top = np.argsort(-out_i)[:TOP_PEAKS]
    top = top[np.argsort(out_m[top])]
    a = np.stack([out_m[top], out_i[top] / out_i[top].max()], 1)
    return a if len(a) else None


def scaffold_key(smi, ik14):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        s = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:
        s = ""
    return s if s else "acyclic:" + ik14


def unit(key, seed):
    return int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def _assign(args):
    from src.mist.utils.spectra_utils import get_output_dict
    name, arr, form, ion, out = args
    d = get_output_dict(name, arr, form, "ppm", PPM, mist_ion(ion))
    Path(out, f"{name}.json").write_text(json.dumps(d, default=float))
    return d["output_tbl"] is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--libs", default="enveda-180"); ap.add_argument("--adducts", default="[M+H]+")
    ap.add_argument("--test-frac", type=float, default=0.02); ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--max-train", type=int, default=0); ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--seen", nargs="*", default=[], help="labels.tsv files of the public checkpoints' training data")
    ap.add_argument("--max-heavy", type=int, default=0, help="skip structures with more heavy atoms (0: no cap)")
    ap.add_argument("--by-lib", action="store_true", help="one entry per structure, adduct AND library (no mixing of "
                    "spectra from different libraries / instruments); default: per structure and adduct")
    ap.add_argument("--exclude-structures-of", default="", help="libraries whose structures are left out everywhere")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); (out / "subformulae").mkdir(parents=True, exist_ok=True); (out / "splits").mkdir(exist_ok=True)
    wanted = set(a.adducts.split(","))
    spellings = [s for s, c in ADDUCT_ALIASES.items() if c in wanted] + [w for w in wanted if w not in ADDUCT_ALIASES]
    f = pads.field("adduct").isin(spellings)
    if a.libs != "all":
        f = f & pads.field("ingest_lib").isin(a.libs.split(","))
    ds = pads.dataset(a.train)
    t = ds.to_table(columns=[c for c in COLS if c in ds.schema.names], filter=f).to_pandas()
    t = t[t.ionization_mode.astype(str).str.lower().str.startswith("pos") & t.molecular_formula.map(formula_ok)
          & t.normalized_smiles.notna() & t.inchikey14.notna()]
    t["adduct"] = t.adduct.map(canon_adduct)
    rep = {"spectra": int(len(t)), "per_adduct_spectra": t.adduct.value_counts().to_dict()}
    if a.exclude_structures_of:              # e.g. a held-out library: its structures leave every library
        ex = ds.to_table(columns=["inchikey14"], filter=pads.field("ingest_lib").isin(a.exclude_structures_of.split(","))
                         ).to_pandas().inchikey14.dropna().unique()
        n0 = len(t)
        t = t[~t.inchikey14.isin(set(ex)) & ~t.ingest_lib.isin(a.exclude_structures_of.split(","))]
        rep["excluded_spectra"] = int(n0 - len(t)); rep["excluded_structures"] = int(len(ex))
    keys = ["inchikey14", "adduct"] + (["ingest_lib"] if a.by_lib else [])
    rows = []
    for key, g in t.groupby(keys, sort=True):
        ik, add = key[0], key[1]
        arr = merge_peaks(zip(g.ms2_mzs, g.ms2_normalized_intensities), float(g.precursor_mz.median()))
        if arr is None:
            continue
        r = g.iloc[0]
        rows.append(dict(ik14=ik, ionization=add, formula=r.molecular_formula, smiles=r.normalized_smiles,
                         inchikey=r.inchikey if isinstance(r.inchikey, str) else ik, n_spectra=len(g),
                         n_peaks=len(arr), precursor_mz=float(g.precursor_mz.median()),
                         lib=str(r.ingest_lib), instrument=instrument_class(g.instrument_type.mode().iloc[0])
                         if "instrument_type" in g and g.instrument_type.notna().any() else "other",
                         ce=ce_mean(g.collision_energy_ev) if "collision_energy_ev" in g else float("nan"), arr=arr))
    d = pd.DataFrame(rows)
    if a.max_heavy:
        heavy = [Chem.MolFromSmiles(s) for s in d.smiles]
        d["heavy"] = [m.GetNumHeavyAtoms() if m is not None else 10 ** 6 for m in heavy]
        rep["over_max_heavy"] = int((d.heavy > a.max_heavy).sum())
        d = d[d.heavy <= a.max_heavy].reset_index(drop=True)
    d["scaffold"] = [scaffold_key(s, k) for s, k in zip(d.smiles, d.ik14)]
    d = d[d.scaffold.notna()].reset_index(drop=True)
    u = np.array([unit(s, a.seed) for s in d.scaffold])
    d["split"] = np.where(u < a.test_frac, "test", np.where(u < a.test_frac + a.val_frac, "val", "train"))
    seen = set()
    for p in a.seen:
        lab = pd.read_csv(p, sep="\t", usecols=lambda c: c in ("inchikey", "smiles"))
        if "inchikey" in lab:
            seen |= set(lab.inchikey.astype(str).str[:14])
    d["seen_public"] = d.ik14.isin(seen)
    rng = np.random.default_rng(a.seed)
    for sp, cap in (("train", a.max_train), ("val", a.max_val), ("test", a.max_test)):
        idx = d.index[d.split == sp].to_numpy()
        if cap and len(idx) > cap:
            drop = rng.choice(idx, len(idx) - cap, replace=False)
            d = d.drop(index=drop)
    d = d.reset_index(drop=True)
    d["spec"] = [f"ev{i:07d}" for i in range(len(d))]
    jobs = [(s, arr, fo, ion, str(out / "subformulae")) for s, arr, fo, ion in zip(d.spec, d.arr, d.formula, d.ionization)]
    with Pool(a.workers) as pool:
        ok = pool.map(_assign, jobs, chunksize=64)
    d["assigned"] = ok
    labels = pd.DataFrame({"dataset": "enveda", "spec": d.spec, "name": d.spec, "ionization": d.ionization,
                           "formula": d.formula, "smiles": d.smiles, "inchikey": d.inchikey, "instrument": "QTOF"})
    labels.to_csv(out / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": d.spec, "split": d.split}).to_csv(out / "splits" / "split.tsv", sep="\t", index=False)
    # for testing a model: every test entry, 3000 train entries (DiffMS computes its dataset statistics from the train
    # split), 200 val; the rest left out so the test run does not featurize the whole training set
    ev = d[["spec", "split"]].copy()
    keep = set(ev[ev.split == "test"].spec)
    for sp, k in (("train", 3000), ("val", 200)):
        s = ev[ev.split == sp].spec
        keep |= set(s.sample(min(k, len(s)), random_state=a.seed))
    ev = ev[ev.spec.isin(keep)]
    pd.DataFrame({"name": ev.spec, "split": ev.split}).to_csv(out / "splits" / "split_eval.tsv", sep="\t", index=False)
    d.drop(columns=["arr"]).to_csv(out / "molecules.tsv", sep="\t", index=False)
    # the merged peaks themselves (re-assigning fragment formulas under another candidate formula needs them)
    pd.DataFrame({"spec": d.spec, "ionization": d.ionization, "precursor_mz": d.precursor_mz, "lib": d.lib,
                  "instrument": d.instrument, "ce": d.ce,
                  "mz": [x[:, 0].tolist() for x in d.arr], "inten": [x[:, 1].tolist() for x in d.arr]}
                 ).to_parquet(out / "peaks.parquet", index=False)
    rep.update(per_lib=d.lib.value_counts().to_dict(), per_instrument=d.instrument.value_counts().to_dict())
    rep.update(entries=int(len(d)), by_split=d.split.value_counts().to_dict(), assigned=float(d.assigned.mean()),
               seen_public_by_split=d.groupby("split").seen_public.mean().round(3).to_dict(),
               peaks_median=float(d.n_peaks.median()), spectra_per_entry_median=float(d.n_spectra.median()),
               scaffolds=int(d.scaffold.nunique()))
    (out / "export.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
