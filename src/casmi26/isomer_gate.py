"""Isomer-ranking gate for forward models, the way V16 uses them: rank the true structure among same-formula decoys.

The board rejected every forward model fine-tuned on Enveda spectra (calibration/board_ledger.csv), although each fit
held-out Enveda spectra better. Hypothesis: the held-out molecules' close analogues stayed in the fine-tuning set, so
the spectral test loss rewards family-specific patterns that do not carry over to the hidden test's novel molecules.
This tests it on the fold-safe split the models were trained with (mspred split_f0.tsv: test = splitK fold 0's
evaluation molecules):

  build  the test molecules' spectra in test.parquet's schema (their Enveda rows of train.parquet), candidates = the
         true structure + up to N decoys of the same formula from Engine 1's pool, and each molecule's novelty: the
         highest Morgan Tanimoto to the structures the models were fine-tuned on (split train), plus whether its Murcko
         scaffold occurs among them
  score  MRR of the true structure under each model's scores (the runners' out.json: {molecule: {smiles: score}}),
         overall and by novelty, molecules every model scored; ties count against the true structure

    python -m casmi26.isomer_gate build --train train.parquet --data MSPRED_DATA/enveda --pool pool_meta.parquet --out DIR
    python -m casmi26.isomer_gate score --dir DIR --run shipped=OUT.json --run tuned=OUT.json ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

LIBS = ("enveda-180", "enveda-np-examples")
TEST_COLS = ["molecule_id", "spectrum_id", "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
             "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
             "ms2_mzs", "ms2_normalized_intensities"]
BINS = [(-1.0, 0.5, "far (<0.5)"), (0.5, 0.7, "mid (0.5-0.7)"), (0.7, 1.01, "near (>=0.7)")]


def _fps(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(g.GetFingerprint(m) if m is not None else None)
    return out, DataStructs


def _scaffold(s):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) or None     # acyclic: no scaffold
    except Exception:
        return None


def _canon(s):
    """Canonical SMILES without stereo (the pool's keys and train.parquet's InChIKeys follow different conventions:
    a decoy must not be the true structure written another way)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def build(train, data, pool, out, decoys=30, seed=0, split="split_f0.tsv", libs=LIBS) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data = Path(data)
    lab = pd.read_csv(data / "labels.tsv", sep="\t", usecols=["spec", "smiles", "inchikey", "formula"])
    sp = pd.read_csv(data / "splits" / split, sep="\t")
    lab = lab.merge(sp, left_on="spec", right_on="name")
    lab["ik"] = lab["inchikey"].str[:14]
    test_ik = set(lab.loc[lab.split == "test", "ik"])
    train_struct = lab[lab.split == "train"].drop_duplicates("ik")[["ik", "smiles"]]
    t = pads.dataset(train).to_table(
        columns=["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib", "adduct", "ionization_mode",
                 "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
                 "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity"],
        filter=pads.field("ingest_lib").isin(list(libs)) & pads.field("inchikey14").isin(sorted(test_ik))).to_pandas()
    t = t.reset_index(drop=True)
    t["molecule_id"] = t["inchikey14"]
    t["spectrum_id"] = [f"g{i:06d}" for i in range(len(t))]
    t[TEST_COLS].to_parquet(out / "test.parquet", index=False)
    mol = t.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "molecular_formula"]]
    pm = pd.read_parquet(pool, columns=["key", "smiles", "formula"])
    by_form = pm.groupby("formula")
    rng = np.random.default_rng(seed)
    cands, truth = {}, {}
    for r in mol.itertuples(index=False):
        truth[r.inchikey14] = r.normalized_smiles
        pool_iso = by_form.get_group(r.molecular_formula) if r.molecular_formula in by_form.groups else pm.iloc[:0]
        pool_iso = pool_iso[pool_iso["key"] != r.inchikey14]
        dec = pool_iso["smiles"].tolist()
        if len(dec) > 3 * decoys:
            dec = list(rng.choice(dec, 3 * decoys, replace=False))
        tc = _canon(r.normalized_smiles)
        dec = [d for d in dec if d != r.normalized_smiles and _canon(d) not in (tc, None)][:decoys]
        cands[r.inchikey14] = [r.normalized_smiles] + dec
    (out / "cands.json").write_text(json.dumps(cands))
    (out / "truth.json").write_text(json.dumps(truth))
    # novelty against the fine-tuning set
    tf, DS = _fps(train_struct["smiles"].tolist())
    tf = [f for f in tf if f is not None]
    qf, _ = _fps(mol["normalized_smiles"].tolist())
    sims = [max(DS.BulkTanimotoSimilarity(f, tf)) if f is not None else np.nan for f in qf]
    train_scaf = {_scaffold(s) for s in train_struct["smiles"]}
    nov = pd.DataFrame({"molecule_id": mol["inchikey14"].values, "max_sim": sims,
                        "scaffold_seen": [(sc is not None and sc in train_scaf) for sc in map(_scaffold, mol["normalized_smiles"])],
                        "n_cands": [len(cands[k]) for k in mol["inchikey14"]]})
    nov.to_csv(out / "novelty.csv", index=False)
    rep = {"libs": list(libs), "molecules": len(mol), "spectra": len(t), "train_structures": len(train_struct),
           "mean_candidates": float(nov.n_cands.mean()), "with_decoys": int((nov.n_cands > 1).sum()),
           "max_sim_quantiles": nov.max_sim.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
           "scaffold_seen": float(nov.scaffold_seen.mean())}
    (out / "build.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def ranks(scores: dict, truth: dict) -> pd.Series:
    """Rank of the true structure per molecule (1 = best; ties pessimistic); NaN when it was not scored."""
    r = {}
    for mid, smi in truth.items():
        s = scores.get(mid) or {}
        v = s.get(smi)
        if v is None:
            r[mid] = np.nan
            continue
        others = [x for k, x in s.items() if k != smi and x is not None]
        r[mid] = 1 + sum(x >= v for x in others)
    return pd.Series(r)


def score(d, runs: dict, eval_csv=None) -> pd.DataFrame:
    d = Path(d)
    truth = json.loads((d / "truth.json").read_text())
    nov = pd.read_csv(d / "novelty.csv").set_index("molecule_id")
    R = pd.DataFrame({name: ranks(json.loads(Path(p).read_text()), truth) for name, p in runs.items()})
    ok = R.notna().all(1) & (nov.reindex(R.index)["n_cands"] > 1)
    R, N = R[ok], nov.reindex(R[ok].index)
    rows = []
    groups = [("all", np.ones(len(R), bool))] + [(lab, ((N.max_sim > lo) & (N.max_sim <= hi)).values) for lo, hi, lab in BINS] \
        + [("scaffold seen", N.scaffold_seen.values), ("scaffold new", ~N.scaffold_seen.values)]
    if eval_csv:                                     # gold (enveda-np-examples) / silver (enveda-180) evaluation molecules
        ev = pd.read_csv(eval_csv, usecols=["inchikey14", "role"]).drop_duplicates("inchikey14").set_index("inchikey14")
        role = ev.reindex(R.index)["role"].fillna("?").values
        groups += [(f"role {r}", role == r) for r in sorted(set(role))]
    for lab, m in groups:
        if m.sum() == 0:
            continue
        row = {"molecules": int(m.sum()), "group": lab}
        for c in R.columns:
            row[f"MRR {c}"] = round(float((1.0 / R.loc[m, c]).mean()), 4)
            row[f"top1 {c}"] = round(float((R.loc[m, c] == 1).mean()), 3)
        rows.append(row)
    t = pd.DataFrame(rows).set_index("group")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.to_string())
    print(f"(molecules scored by every model, with at least one decoy: {len(R)}; candidates per molecule: "
          f"{N.n_cands.mean():.1f})")
    return t


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train", required=True); b.add_argument("--data", required=True); b.add_argument("--pool", required=True)
    b.add_argument("--out", required=True); b.add_argument("--decoys", type=int, default=30)
    b.add_argument("--split", default="split_f0.tsv")
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True); s.add_argument("--run", action="append", required=True, help="NAME=OUT.json")
    s.add_argument("--eval", default=None, help="splitk_eval.csv: adds gold / silver groups")
    b.add_argument("--libs", default=",".join(LIBS), help="libraries whose spectra are queried")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.train, a.data, a.pool, a.out, a.decoys, split=a.split, libs=a.libs.split(","))
    else:
        score(a.dir, dict(x.split("=", 1) for x in a.run), a.eval)


if __name__ == "__main__":
    cli()
