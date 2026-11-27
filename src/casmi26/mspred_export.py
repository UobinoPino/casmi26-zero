"""Export competition training spectra as an ms-pred dataset (labels.tsv, spec_files.hdf5, splits/).

The hidden test is all Enveda timsTOF (400 molecules, CE in eV, mostly [M+H]+); V16's ICEBERG / GLACIER are the
MassSpecGym checkpoints, which never saw timsTOF. This writes the spectra they can be fine-tuned on, in the format
ms-pred's MassSpecGym builder writes (data_scripts/create_msg_simulation_dataset.py), with the conventions of V16's
runner (casmi26-iceberg ice_runner.py) so training and inference agree:
  instrument  'Orbitrap' for Orbitrap-family instruments, else 'QTOF' (timsTOF -> QTOF)
  CE          units NCE -> mean of the numbers in collision_energy_orig, else mean(collision_energy_ev)
  covered     positive mode, adduct in ADDUCTS
One dataset folder, several split files (one MAGMa run serves them all):
  split_all.tsv  every structure: train / val (VAL_FRAC of structures) / test (TEST_FRAC)
  split_f0.tsv   fold-safe for offline checks: the evaluation molecules of splitK fold HOLD (all their InChIKey
                 first blocks, via splitk_assignment's metric_key) are test, everything else train / val

    python -m casmi26.mspred_export --train train.parquet --splits DIR --out data/spec_datasets/enveda \\
        [--libs enveda-180,enveda-np-examples] [--max-per-structure 4]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

ADDUCTS = ("[M+H]+", "[M+Na]+")
ORBI = re.compile(r"orbitrap|q ?exactive|qft|itft|it-ft|exploris|lumos|fusion|velos|elite", re.I)
COLS = ["ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "molecular_formula", "ionization_mode",
        "instrument_type", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units"]


def instrument_token(s) -> str:
    return "Orbitrap" if isinstance(s, str) and ORBI.search(s) else "QTOF"


def ce_value(ev, orig, units) -> float | None:
    """V16 runner's CE: NCE -> mean of the numbers in collision_energy_orig, else mean(collision_energy_ev)."""
    if units == "NCE":
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(orig or ""))]
        return float(np.mean(nums)) if nums else None
    if ev is None or len(ev) == 0:
        return None
    v = float(np.mean(ev))
    return v if np.isfinite(v) else None


def ce_label(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def ms_text(spec, formula, prec, adduct, inchikey, smiles, instrument, ce, mzs, its) -> str:
    head = "\n".join(f"#{k} {v}" for k, v in [("compound", spec), ("formula", formula), ("parentmass", prec),
                                               ("ionization", adduct), ("InChiKey", inchikey), ("smiles", smiles),
                                               ("instrumentation", instrument)])
    peaks = "\n".join(f"{float(m)} {float(i)}" for m, i in zip(mzs, its))
    return f"{head}\n\n>collision {ce_label(ce)} eV\n{peaks}\n"


def pick(df: pd.DataFrame, k: int, rng) -> pd.DataFrame:
    """At most k spectra per structure, spread over distinct (adduct, CE) conditions first."""
    df = df.assign(_ce=df["ce"].round(0), _r=rng.random(len(df)))
    df = df.sort_values(["inchikey14", "_r"])
    df["_cond"] = df.groupby(["inchikey14", "adduct", "_ce"]).cumcount()       # 0 = first spectrum of its condition
    df = df.sort_values(["inchikey14", "_cond", "_r"])
    return df[df.groupby("inchikey14").cumcount() < k].drop(columns=["_ce", "_r", "_cond"])


def struct_split(keys: np.ndarray, val_frac, test_frac, seed) -> dict:
    rng = np.random.default_rng(seed)
    u = np.unique(keys)
    r = rng.random(len(u))
    return {k: ("test" if x < test_frac else "val" if x < test_frac + val_frac else "train") for k, x in zip(u, r)}


def export(train, splits, out, libs, max_per, val_frac=0.05, test_frac=0.02, hold=0, seed=0, limit=0) -> dict:
    import h5py
    out = Path(out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    ds = pads.dataset(train)
    f = pads.field("ingest_lib").isin(list(libs)) & pads.field("adduct").isin(list(ADDUCTS))
    t = ds.to_table(columns=COLS, filter=f).to_pandas()
    t = t[t["ionization_mode"].astype(str).str.lower().str.startswith("pos")]
    t["ce"] = [ce_value(e, o, u) for e, o, u in zip(t.collision_energy_ev, t.collision_energy_orig,
                                                   t.collision_energy_orig_units.astype(str))]
    rep = {"rows_matching": int(len(t))}
    t = t[t["ce"].notna() & t["normalized_smiles"].notna() & t["molecular_formula"].notna()]
    t = t[t["ms2_mzs"].map(len) > 0]
    rep["rows_usable"] = int(len(t))
    rng = np.random.default_rng(seed)
    t = pick(t, max_per, rng) if max_per else t
    if limit:
        keep = np.unique(t["inchikey14"])[:limit]
        t = t[t["inchikey14"].isin(keep)]
    t = t.reset_index(drop=True)
    t["spec"] = [f"cz{i:07d}" for i in range(len(t))]
    t["instrument"] = t["instrument_type"].map(instrument_token)
    rep["spectra"] = int(len(t)); rep["structures"] = int(t["inchikey14"].nunique())
    rep["per_lib"] = t["ingest_lib"].value_counts().to_dict()
    rep["adducts"] = t["adduct"].value_counts().to_dict()
    rep["instruments"] = t["instrument"].value_counts().to_dict()
    rep["ce_quantiles"] = {str(q): float(t["ce"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    name = out.name
    labels = pd.DataFrame({"dataset": name, "spec": t["spec"], "ionization": t["adduct"], "formula": t["molecular_formula"],
                           "smiles": t["normalized_smiles"], "inchikey": t["inchikey"].fillna(t["inchikey14"]),
                           "instrument": t["instrument"], "collision_energies": [f"['{ce_label(v)}']" for v in t["ce"]],
                           "precursor": t["precursor_mz"], "collision_imputed": False})
    labels.to_csv(out / "labels.tsv", sep="\t", index=False)
    with h5py.File(out / "spec_files.hdf5", "w") as h5:
        for r in t.itertuples(index=False):
            d = h5.create_dataset(f"{r.spec}.ms", (1,), dtype=h5py.string_dtype("utf-8"))
            d[0] = ms_text(r.spec, r.molecular_formula, r.precursor_mz, r.adduct, r.inchikey, r.normalized_smiles,
                           r.instrument, r.ce, r.ms2_mzs, r.ms2_normalized_intensities)
    # splits by structure (all spectra of a structure on one side)
    s_all = struct_split(t["inchikey14"].to_numpy(), val_frac, test_frac, seed)
    pd.DataFrame({"name": t["spec"], "split": t["inchikey14"].map(s_all)}).to_csv(out / "splits" / "split_all.tsv",
                                                                                  sep="\t", index=False)
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv", dtype={"fold": int})
    hold_keys = set(ev.loc[ev["fold"] == hold, "metric_key"])
    a = pd.read_parquet(Path(splits) / "splitk_assignment.parquet", columns=["inchikey14", "metric_key"])
    hold_iks = set(a.loc[a["metric_key"].isin(hold_keys), "inchikey14"]) | set(ev.loc[ev["fold"] == hold, "inchikey14"])
    s_f = struct_split(t["inchikey14"].to_numpy(), val_frac, 0.0, seed)
    sp = [("test" if k in hold_iks else s_f[k]) for k in t["inchikey14"]]
    pd.DataFrame({"name": t["spec"], "split": sp}).to_csv(out / "splits" / f"split_f{hold}.tsv", sep="\t", index=False)
    rep[f"f{hold}_held_out_structures"] = int(t.loc[np.array(sp) == "test", "inchikey14"].nunique())
    rep[f"f{hold}_held_out_spectra"] = int((np.array(sp) == "test").sum())
    rep["fold_eval_molecules"] = int(len(hold_keys))
    (out / "export.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--libs", default="enveda-180,enveda-np-examples")
    ap.add_argument("--max-per-structure", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.05); ap.add_argument("--test-frac", type=float, default=0.02)
    ap.add_argument("--hold", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N structures only (a trial)")
    a = ap.parse_args(argv)
    export(a.train, a.splits, a.out, a.libs.split(","), a.max_per_structure, a.val_frac, a.test_frac, a.hold, a.seed, a.limit)


if __name__ == "__main__":
    cli()
