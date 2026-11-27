"""The competition's training spectra as an official-MIST dataset (coleygroup/MIST, the `canopus_all` layout), so that
its own tools build the features (mist-build-real-cache) and train or fine-tune the fingerprint encoder (mist-train)
unchanged. The layout's name stays `canopus_all` on purpose: the builder accepts two names only, and the trainer lets
a run start from the public checkpoint (mist_canopus_aug.ckpt) only when the dataset name matches.

One record per (structure, adduct): all its spectra merged, as MIST merges collision energies and as the inference
code merges a test molecule's spectra per adduct. Structures with several spectra of an adduct also give up to
--singles records of one spectrum each, in the training split only (a test molecule can have a single spectrum).
Positive mode and MIST's seven adducts only; a neutral, uncharged structure made of MIST's 18 elements.

Split (by structure; a structure's tautomer-equivalent keys go together through the K3 assignment):
  test    the K3 bronze molecules and the --keys structures (c3r): the class-3 molecules of the FRIGID oracle are here
  val     the K3 gold and silver molecules: model selection and the threshold
  train   everything else
so an encoder trained on this never saw a K3 query molecule, and stays honest for every offline test of ours.

--shards N writes N dataset folders shard_00..: the training records split by structure, the same val / test in each
(the builder needs all three splits listed; they are featurized from shard_00 only). The feature builder is
single-process: one builder per shard runs in parallel, and the trainer reads the shards as N training sources.
    python c3_mistdata.py --train train.parquet --queries kp/queries.parquet --splits splits-k3 --keys c3r_keys.txt \
        --out /scratch_local/$USER/c3/mistdata --shards 8
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

IONS = {"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+", "[M-H2O+H]+": "[M-H2O+H]+",
        "[M+NH4]+": "[M+H3N+H]+", "[M+H3N+H]+": "[M+H3N+H]+", "[M]+": "[M]+", "[M-2H2O+H]+": "[M-H4O2+H]+",
        "[M-H4O2+H]+": "[M-H4O2+H]+"}
ELEMENTS = set("C H As B Br Cl Co F Fe I K N Na O P S Se Si".split())
SPLIT = "splits/source_splits/canopus_hplus_100_0.tsv"
T0 = time.time()
MAX_SUB = 300_000


def log(*a):
    print(f"[mistdata {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def instrument(name):
    s = str(name).lower()
    if "tof" in s:
        return "Bruker Q-ToF (LCMS)"
    if "orbitrap" in s:
        return "Orbitrap (LCMS)"
    return "Unknown"


def structure_info(smiles):
    """(formula, full InChIKey) of a neutral structure MIST can represent, else None."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    formula = CalcMolFormula(mol)
    if any(c in formula for c in "+-") or not {a.GetSymbol() for a in mol.GetAtoms()} <= ELEMENTS:
        return None
    n = {}
    for at in mol.GetAtoms():
        n[at.GetSymbol()] = n.get(at.GetSymbol(), 0) + 1
    if float(np.prod([c + 1.0 for c in n.values()])) > MAX_SUB:     # the featurizer enumerates every heavy-atom subformula
        return None
    key = Chem.MolToInchiKey(mol)
    return (formula, key) if key else None


# m/z of the bare adduct ion (no atom of the molecule left): MIST's assignment gives such a peak the empty formula and
# its featurizer then stops on it, so these peaks are dropped (they say nothing about the structure)
BARE = {"[M+H]+": 1.007276, "[M+Na]+": 22.989221, "[M+K]+": 38.963158, "[M+H3N+H]+": 18.033826}
VERSION = 2


def keep_peaks(ion, mz, it):
    """without the peaks MIST would assign to no atoms at all: within its tolerance (20 ppm of max(m/z, 200), i.e.
    0.004 Da down here) of the bare ion, or of the bare ion plus hydrogens only where the molecule has no heavy atom."""
    b = BARE.get(ion)
    if b is None:
        return mz, it
    k = np.abs(mz - b) > 0.02
    return mz[k], it[k]


def ms_text(precursor, spectra):
    """the .ms entry mist.data.featurizers.merge_ms_spectrum reads: each spectrum scaled to its own maximum first, so a
    weak spectrum's peaks are not lost in the merge (it takes the maximum at each m/z, then renormalizes)."""
    lines = [f">parentmass {precursor:.6f}"]
    for mz, it in spectra:
        if len(mz) > 60:                    # the merge keeps 60 peaks in all: a spectrum's 61st cannot be among them
            o = np.argsort(-it, kind="stable")[:60]; mz, it = mz[o], it[o]
        top = float(it.max())
        lines += [f"{m:.5f} {i / top:.6f}" for m, i in zip(mz, it)]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--queries", default="", help="K3 queries.parquet (inchikey14, molecule_id, role): held out")
    ap.add_argument("--splits", default="", help="folder with splitk_assignment.parquet (inchikey14 -> metric_key)")
    ap.add_argument("--keys", default="", help="InChIKey14 per line (c3r): test")
    ap.add_argument("--shards", type=int, default=8); ap.add_argument("--singles", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="structures (a quick check)")
    ap.add_argument("--val-fraction", type=float, default=0.01, help="without --queries: this share of the structures is val, as much test")
    a = ap.parse_args()
    import h5py
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    # ---- who is held out
    role_of = {}
    if a.queries:
        q = pd.read_parquet(a.queries, columns=["molecule_id", "inchikey14", "role"]).drop_duplicates("molecule_id")
        mrole = dict(zip(q.molecule_id.astype(str), q.role.astype(str)))
        role_of = dict(zip(q.inchikey14.astype(str).str[:14], q.role.astype(str)))
        if a.splits:
            asg = pd.read_parquet(Path(a.splits) / "splitk_assignment.parquet", columns=["inchikey14", "metric_key"])
            for ik, mk in zip(asg.inchikey14.astype(str).str[:14], asg.metric_key.astype(str)):
                if mk in mrole:
                    role_of[ik] = mrole[mk]
    if a.keys:
        for line in Path(a.keys).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                role_of[line.strip()[:14]] = "c3r"
    split_of_role = {"gold": "val", "silver": "val", "bronze": "test", "c3r": "test"}
    log(f"held out: {pd.Series(role_of).value_counts().to_dict() if role_of else 'nothing listed (random val / test)'}")

    # ---- read the training file, one row group at a time
    pf = pq.ParquetFile(a.train)
    names = pf.schema_arrow.names
    sc = "normalized_smiles" if "normalized_smiles" in names else "smiles"
    cols = ["inchikey14", sc, "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    cols += ["instrument_type"] if "instrument_type" in names else []
    groups, smi_of, inst_of, skipped = {}, {}, {}, {"negative": 0, "adduct": 0, "empty": 0}
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols).to_pandas()
        for r in t.itertuples(index=False):
            if str(r.ionization_mode).lower().startswith("neg") or str(r.adduct).strip().endswith("-"):
                skipped["negative"] += 1; continue
            ion = IONS.get(str(r.adduct).replace(" ", ""))
            if ion is None:
                skipped["adduct"] += 1; continue
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            prec = float(r.precursor_mz)
            k = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= prec + 1)
            if not k.any():
                skipped["empty"] += 1; continue
            ik = str(r.inchikey14)[:14]
            smi_of.setdefault(ik, str(getattr(r, sc)))
            inst_of.setdefault(ik, instrument(getattr(r, "instrument_type", "tof")))
            mz, it = keep_peaks(ion, mz[k], it[k])
            if not len(mz):
                skipped["empty"] += 1; continue
            groups.setdefault((ik, ion), []).append((prec, mz.astype(np.float32), it.astype(np.float32)))
        if a.limit and len(smi_of) >= a.limit:
            break
    log(f"{sum(len(v) for v in groups.values()):,} positive spectra of {len(smi_of):,} structures in {len(groups):,} (structure, adduct) "
        f"groups; skipped {skipped}")

    info = {ik: structure_info(s) for ik, s in smi_of.items()}
    bad = sum(v is None for v in info.values())
    log(f"structures left out (charged, several fragments, other elements, unreadable, over 300 k subformulae): {bad:,}")

    rng = np.random.default_rng(0)
    def split_of(ik):
        if role_of:
            return split_of_role.get(role_of.get(ik, ""), "train")
        u = (zlib.crc32(ik.encode()) % 100000) / 100000
        return "val" if u < a.val_fraction else "test" if u < 2 * a.val_fraction else "train"

    out = Path(a.out)
    n_sh = max(1, a.shards)
    dirs = [out / f"shard_{i:02d}" / "canopus_all" for i in range(n_sh)]
    for d in dirs:
        (d / "splits" / "source_splits").mkdir(parents=True, exist_ok=True)
    h5 = [h5py.File(d / "spec_files.hdf5", "w") for d in dirs]
    labels = [[] for _ in dirs]; splits = [[] for _ in dirs]
    count = {"train": 0, "val": 0, "test": 0}
    dt = h5py.string_dtype("utf-8")
    ions_ix = {v: i for i, v in enumerate(dict.fromkeys(IONS.values()))}

    def put(where, name, ik, ion, prec, spectra, sp):
        formula, key = info[ik]
        text = ms_text(prec, spectra)
        for i in where:
            h5[i].create_dataset(f"{name}.ms", data=text, dtype=dt)
            labels[i].append((name, formula, ion, inst_of[ik], smi_of[ik], key))
            splits[i].append((name, sp))
        count[sp] += 1

    every = list(range(n_sh))
    for (ik, ion), rows in groups.items():
        if info[ik] is None:
            continue
        sp = split_of(ik)
        where = [zlib.crc32(ik.encode()) % n_sh] if sp == "train" else every
        base = f"e_{ik}_{ions_ix[ion]}"
        prec = float(np.median([r[0] for r in rows]))
        put(where, base, ik, ion, prec, [(r[1], r[2]) for r in rows], sp)
        if sp == "train" and len(rows) > 1 and a.singles:
            for j in rng.choice(len(rows), size=min(a.singles, len(rows)), replace=False):
                put(where, f"{base}_s{int(j)}", ik, ion, float(rows[j][0]), [(rows[j][1], rows[j][2])], sp)
    for i, d in enumerate(dirs):
        h5[i].close()
        pd.DataFrame(labels[i], columns=["spec", "formula", "ionization", "instrument", "smiles", "inchikey"]).to_csv(d / "labels.tsv", sep="\t", index=False)
        pd.DataFrame(splits[i], columns=["name", "split"]).to_csv(d / SPLIT, sep="\t", index=False)
    held = {s: len({n.split("_")[1] for n, x in splits[0] if x == s}) for s in ("val", "test")}
    summary = dict(version=VERSION, records=count, shards=n_sh, val_structures=held["val"], test_structures=held["test"],
                   train_records_per_shard=[sum(x == "train" for _, x in s) for s in splits], unrepresentable_structures=bad, skipped=skipped)
    (out / "mistdata.json").write_text(json.dumps(summary, indent=1))
    log(f"MISTDATA {json.dumps(summary)} -> {out}")
    assert count["val"] and count["test"] and min(summary["train_records_per_shard"]) > 0, "an empty split: the builder would refuse it"


if __name__ == "__main__":
    main()
