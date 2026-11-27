"""Class 3 (structures no database lists), offline: the test set, the 67M library's coverage, structure editing with
ModiFinder, and the inputs / scoring of a FRIGID run.

  set       the K3 query molecules whose answer is in no candidate source: not in the PubChem tier, not in the second
            pool (COCONUT, ChEBI / LIPID MAPS, PubChemLite), not in the first pool except as a training structure.
            A source holds the answer when one of its structures of the same exact mass (+-tol) has the InChIKey first
            block of one of the answer's tautomers (RDKit's enumeration, stereo removed): the metric's identity without
            computing the metric key of every PubChem row. Also per molecule: in MassSpecGym / NPLIB1 (public
            checkpoints trained on them), the most similar training structure (ECFP4 2048) and the training structures
            at Tanimoto >= 0.8 ("relatives": the C3h scenario hides them, as a real unknown has none of its own).
  np67      the 67M natural-product-like library (Tay et al. 2023, figshare): how many answers it holds, by class, and
            how many same-formula structures it offers per answer (the size of the haystack).
  edit      structure editing: each molecule's best library analogs (never the answer; in C3h never a relative)
            edited to the query's mass by common natural-product modifications (hydroxyl, methyl, methoxy, sugars,
            acyl groups, sulfate, prenyl, +-H2, +-H2O, removal of any side group, and pairs of fixed steps); the
            position judged by ModiFinder-lite (fragments of the analog explaining query peaks shifted by the mass
            difference hold the site, unshifted ones do not) and by ModiFinder itself when its probabilities are given
            (--mf); the products ranked by the fingerprint model (honest K3 logits). Reported: reach, hit@1/5/25, the
            gate's precision, and the board estimate with the class-3 calibration of v0.19 (gain x 0.34, cost x 1.95).
  mfpairs   the (query, analog) pairs ModiFinder needs (analog spectra from the training file) -> c3_mf.py
  frigid-in a test.parquet-like file + formulas for heliosli's frigid_runner.py on class-3 molecules
  frigid-score  frigid_runner's output against the answers
  edit-report   the editing results (edit/edits.parquet) re-read with the set's CURRENT class-3 definition, and the
            value of putting the first k products at ranks 3.. instead of rank 2 (no rerun of the generation)
  edit-insert   editing on any query file without answers (the hidden test): the first k products of each molecule
            go into an existing submission from rank --at down; ranks above --at never change
  oracle-in     the class-3 molecules (the set's + the --keys structures) for the FRIGID oracle run: formula + answer
  oracle-score  cluster/c3_oracle.py's outputs against the answers
  np67-index    the 67M library as a parquet file sorted by exact mass: the notebook's lookup table
  bart-corpus   the decoder line's pre-training corpus: structure -> our fingerprint's bits, K3 held out
  np67-insert   the library's best same-formula structures (our fingerprint model's score) into a submission from rank --at

Run inside the notebook environment (rdkit, numpy, pandas, pyarrow) with PYTHONPATH=<repo>/src; see cluster/c3.sh.
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import io
import json
import lzma
import re
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
HM = 1.00782503207
PROTON = 1.007276
SEALED = -1
_G: dict = {}


def log(*a):
    print(f"[c3 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _rd():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def _fp(m):
    from rdkit.Chem import rdFingerprintGenerator
    if "mg" not in _G:
        _G["mg"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _G["mg"].GetFingerprint(m)


# ------------------------------------------------------------------------------------------ answers
def _ans_info(smi):
    """exact mass, formula, plain InChIKey14, metric key, heavy atoms, the InChIKey14s of its tautomers."""
    Chem = _rd()
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi26.metric import metric_key
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    keys = {Chem.MolToInchiKey(m)[:14]}
    try:
        m2 = Chem.Mol(m); Chem.RemoveStereochemistry(m2)
        en = rdMolStandardize.TautomerEnumerator(); en.SetMaxTautomers(400); en.SetMaxTransforms(2000)
        for t in en.Enumerate(m2):
            k = Chem.MolToInchiKey(t)[:14]
            if k:
                keys.add(k)
    except Exception:  # noqa: BLE001
        pass
    mk = metric_key(str(smi))
    if mk:
        keys.add(mk)
    return dict(mass=ExactMolWt(m), formula=CalcMolFormula(m), ik14=Chem.MolToInchiKey(m)[:14], mkey=mk,
                heavy=m.GetNumHeavyAtoms(), taut=";".join(sorted(keys)))


def _ik14(smi):
    Chem = _rd()
    try:
        m = Chem.MolFromSmiles(str(smi))
        return Chem.MolToInchiKey(m)[:14] if m is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def _label_keys(path):
    """InChIKey first blocks of a public training set's labels (labels.tsv of MIST / DiffMS, MassSpecGym.tsv)."""
    sep = "\t" if str(path).endswith((".tsv", ".tsv.gz")) else ","
    cols = list(pd.read_csv(path, sep=sep, nrows=0).columns)
    kc = next((c for c in cols if re.fullmatch(r"inchi_?key(14)?", c, re.I)), None)
    if kc:
        k = pd.read_csv(path, sep=sep, usecols=[kc], dtype=str)[kc].dropna().str[:14]
        return set(k)
    sc = next((c for c in cols if re.fullmatch(r"(canonical_)?smiles", c, re.I)), None)
    if not sc:
        raise SystemExit(f"{path}: neither an InChIKey nor a SMILES column in {cols}")
    s = pd.read_csv(path, sep=sep, usecols=[sc], dtype=str)[sc].dropna().drop_duplicates().tolist()
    with Pool(8) as p:
        return set(k for k in p.map(_ik14, s, chunksize=500) if k)


def _nn_task(i):
    """the most similar training structure (not the answer's own key) and the relatives at Tanimoto >= 0.8."""
    from rdkit import DataStructs
    Chem = _rd()
    smi, mk = _G["qsmi"][i], _G["qkey"][i]
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return 0.0, "", ""
    t = np.array(DataStructs.BulkTanimotoSimilarity(_fp(m), _G["tfp"]))
    t[_G["tkey"] == mk] = -1.0
    j = int(np.argmax(t))
    rel = _G["tkey"][t >= 0.8]
    return float(t[j]), str(_G["tsmi"][j]), ";".join(sorted(set(map(str, rel))))


def _tfp(smi):
    Chem = _rd()
    m = Chem.MolFromSmiles(str(smi))
    return None if m is None else _fp(m).ToBitString()


def cmd_set(a):
    import pyarrow.parquet as pq
    from rdkit import DataStructs
    q = pd.read_parquet(a.queries, columns=["molecule_id", "inchikey14", "smiles", "role", "fold"])
    q["molecule_id"] = q.molecule_id.astype(str)
    m = q.drop_duplicates("molecule_id").reset_index(drop=True)
    log(f"{len(m)} query molecules {m.role.value_counts().to_dict()}")
    with Pool(a.procs) as p:
        info = p.map(_ans_info, m.smiles.tolist(), chunksize=20)
    ok = np.array([r is not None for r in info])
    m = m[ok].reset_index(drop=True); info = [r for r in info if r is not None]
    for k in ("mass", "formula", "ik14", "mkey", "heavy", "taut"):
        m[k] = [r[k] for r in info]
    m["taut"] = [t + ";" + str(i) for t, i in zip(m.taut, m.inchikey14)]
    log(f"answers read: {len(m)} (unreadable {int((~ok).sum())}); metric key = molecule id for {(m.mkey == m.molecule_id).mean():.3f}; "
        f"tautomer keys per answer median {int(np.median([len(t.split(';')) for t in m.taut]))}")
    taut = [set(t.split(";")) for t in m.taut]
    tol = a.tol

    # PubChem: the tier's own InChIKey14 array (the popularity dataset's pc_ik14.npy, aligned to the tier's rows)
    pm = np.load(Path(a.tier) / "pc_mass.npy", mmap_mode="r")
    ikf = Path(a.pop) / "pc_ik14.npy" if a.pop else None
    in_pc, n_iso_pc = np.zeros(len(m), bool), np.zeros(len(m), np.int64)
    if ikf and ikf.is_file():
        ik = np.load(ikf, mmap_mode="r")
        assert len(ik) == len(pm), (len(ik), len(pm))
        for i, (mass, ts) in enumerate(zip(m.mass, taut)):
            lo, hi = int(np.searchsorted(pm, mass - tol)), int(np.searchsorted(pm, mass + tol, "right"))
            w = ik[lo:hi]
            w = [x.decode() if isinstance(x, bytes) else str(x) for x in w]
            n_iso_pc[i] = hi - lo
            in_pc[i] = any(x[:14] in ts for x in w)
        log(f"PubChem (pc_ik14): answer held {in_pc.mean():.3f}; structures within {tol} Da median {int(np.median(n_iso_pc))}")
    else:
        sys.path.insert(0, str(Path(a.code).resolve()) if a.code else ".")
        from casmi26 import fpnet2
        t = fpnet2.Tier(a.tier)
        jobs, own = [], []
        for i, mass in enumerate(m.mass):
            lo, hi = int(np.searchsorted(pm, mass - tol)), int(np.searchsorted(pm, mass + tol, "right"))
            n_iso_pc[i] = hi - lo
            for r in range(lo, min(hi, lo + 20000)):
                jobs.append(t.smiles(r)); own.append(i)
        log(f"PubChem: no pc_ik14.npy, InChIKeys of {len(jobs):,} window rows computed here")
        with Pool(a.procs) as p:
            ks = p.map(_ik14, jobs, chunksize=2000)
        for i, k in zip(own, ks):
            in_pc[i] |= k in taut[i]
    m["in_pc"], m["n_same_mass_pc"] = in_pc, n_iso_pc

    def pool_hits(smi, mass, name):
        o = np.argsort(mass, kind="mergesort"); smi, mass = smi[o], mass[o]
        rows, own = [], []
        for i, mm in enumerate(m.mass):
            lo, hi = int(np.searchsorted(mass, mm - tol)), int(np.searchsorted(mass, mm + tol, "right"))
            rows += list(range(lo, hi)); own += [i] * (hi - lo)
        u = sorted(set(rows))
        with Pool(a.procs) as p:
            ks = dict(zip(u, p.map(_ik14, [smi[r] for r in u], chunksize=500)))
        hit = np.zeros(len(m), bool)
        for r, i in zip(rows, own):
            hit[i] |= ks[r] in taut[i]
        log(f"{name}: {len(smi):,} structures, {len(u):,} in the answers' windows; answer held {hit.mean():.3f}")
        return hit

    pmeta = pd.read_parquet(Path(a.pool) / "pool_meta.parquet")
    tr = pd.to_numeric(pmeta.train_sid, errors="coerce").fillna(-1).to_numpy() >= 0 if "train_sid" in pmeta else np.zeros(len(pmeta), bool)
    ext = pmeta[~tr]
    m["in_pool1"] = pool_hits(ext.smiles.astype(str).to_numpy(object), ext.mass.to_numpy(np.float64), "first pool without training structures")
    p2 = pd.read_parquet(a.pool2, columns=["smiles", "mass"])
    m["in_pool2"] = pool_hits(p2.smiles.astype(str).to_numpy(object), p2.mass.to_numpy(np.float64), "second pool")
    # the pools above hold no training structure by construction (the first pool flags them, the second is deduplicated
    # against the first), so they cannot say whether an answer would be a candidate once it is not a training structure:
    # the pools' raw sources can (COCONUT, ChEBI / LIPID MAPS, PubChemLite: their own InChIKey14 lists)
    srcs = []
    for spec in a.src:                           # name=dir:stem (kp_c1's <stem>_meta.pkl)
        name, rest = spec.split("=", 1)
        d, stem = rest.rsplit(":", 1)
        try:
            from kp_c1 import _load_fp_meta
            ks = set(_load_fp_meta(d, stem).key14.astype(str).str[:14])
        except Exception as e:  # noqa: BLE001
            log(f"source {name}: {rest} unreadable ({e!r:.200})"); continue
        m[f"in_{name}"] = [bool(ts & ks) for ts in taut]
        srcs.append(f"in_{name}")
        log(f"source {name}: {len(ks):,} structures; answers in it {m[f'in_{name}'].mean():.3f}")
    m["in_pool_src"] = m[srcs].any(axis=1) if srcs else (m.in_pool1 | m.in_pool2)
    m["class3"] = ~(m.in_pc | m.in_pool_src | m.in_pool1 | m.in_pool2)

    for spec in a.seen:                          # name=path: public training sets of released checkpoints
        name, path = spec.split("=", 1)
        try:
            ks = _label_keys(path)
        except Exception as e:  # noqa: BLE001
            log(f"seen set {name}: {path} unreadable ({e!r:.200})"); continue
        m[f"in_{name}"] = [bool(ts & ks) for ts in taut]
        log(f"seen set {name}: {len(ks):,} structures; answers in it {m[f'in_{name}'].mean():.3f}, class-3 answers {m.loc[m.class3, f'in_{name}'].mean():.3f}")

    # the most similar training structure and the relatives (every training structure has library spectra)
    pf = pq.ParquetFile(a.train)
    sc = "normalized_smiles" if "normalized_smiles" in pf.schema_arrow.names else "smiles"
    t = pd.concat([pf.read_row_group(g, columns=["inchikey14", sc]).to_pandas() for g in range(pf.num_row_groups)])
    t = t.drop_duplicates("inchikey14")
    asg = pd.read_parquet(Path(a.splits) / "splitk_assignment.parquet", columns=["inchikey14", "metric_key"])
    key_of = dict(zip(asg.inchikey14.astype(str), asg.metric_key.astype(str)))
    t["key"] = t.inchikey14.astype(str).map(key_of).fillna(t.inchikey14.astype(str))
    t = t.drop_duplicates("key").reset_index(drop=True)
    with Pool(a.procs) as p:
        bs = p.map(_tfp, t[sc].tolist(), chunksize=500)
    keep = np.array([b is not None for b in bs])
    t = t[keep].reset_index(drop=True)
    _G.update(tfp=[DataStructs.CreateFromBitString(b) for b in bs if b is not None], tkey=t.key.to_numpy(object),
              tsmi=t[sc].to_numpy(object), qsmi=m.smiles.tolist(), qkey=m.molecule_id.tolist())
    log(f"nearest training structure: {len(t):,} training structures")
    with Pool(a.procs) as p:
        nn = p.map(_nn_task, range(len(m)), chunksize=10)
    m["nn_tani"] = [x[0] for x in nn]; m["nn_smiles"] = [x[1] for x in nn]; m["rel08"] = [x[2] for x in nn]
    m["n_rel08"] = [len(x[2].split(";")) if x[2] else 0 for x in nn]

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out, index=False)
    print("\n== where the answers are (share of molecules), by role")
    cols = ["in_pc", "in_pool_src", "class3"] + [c for c in m.columns if c.startswith("in_") and c not in ("in_pc", "in_pool_src")]
    g = m.groupby("role")
    t2 = g[cols].mean().round(3); t2.insert(0, "molecules", g.size())
    print(t2.to_string())
    print("(in_pool1 / in_pool2: the deduplicated pools, which hold no training structure: ~0 by construction. in_pool_src:\n"
          " the pools' raw sources. KP's worlds weigh pool 0.51 against PubChem-only 0.17, i.e. 75 % of the listed answers\n"
          " in the pools: compare with the in_pool_src share of the in_pc / in_pool_src answers.)")
    lst = m[m.in_pc | m.in_pool_src]
    print("share of the listed answers that a pool source holds, by role:", lst.groupby("role").in_pool_src.mean().round(3).to_dict())
    c = m[m.class3]
    print(f"\n== class-3 set: {len(c)} molecules {c.role.value_counts().to_dict()}; sealed fold {int((c.fold == SEALED).sum())}")
    for r, gg in c.groupby("role"):
        print(f"  {r:6s} n {len(gg):4d} | heavy atoms median {int(gg.heavy.median())} (<= 30: {(gg.heavy <= 30).mean():.2f}) | "
              f"nearest training structure Tanimoto 10/50/90 % {np.quantile(gg.nn_tani, [0.1, 0.5, 0.9]).round(2).tolist()} | "
              f"with a relative >= 0.8 {(gg.n_rel08 > 0).mean():.2f}")
    print(f"-> {out}")


# ------------------------------------------------------------------------------------------ the 67M library
def _np_init(setp, tol=0.003):
    _G["tol"] = tol
    s = pd.read_parquet(setp, columns=["molecule_id", "mass", "formula", "taut", "smiles", "class3"])
    o = np.argsort(s.mass.to_numpy(), kind="mergesort")
    s = s.iloc[o].reset_index(drop=True)
    Chem = _rd()
    _G.update(mass=s.mass.to_numpy(np.float64), form=s.formula.to_numpy(object), taut=[set(x.split(";")) for x in s.taut],
              afp=[_fp(Chem.MolFromSmiles(x)) for x in s.smiles], order=s.molecule_id.to_numpy(object))


_SMI_RE = re.compile(r'"(?:smiles|SMILES|Smiles|canonical_smiles|canonical_SMILES|SMILES_canonical)"\s*:\s*"([^"]+)"')


def _np_chunk(lines):
    from rdkit import DataStructs
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    n = len(_G["mass"])
    iso = np.zeros(n, np.int64); found = np.zeros(n, bool); best = np.zeros(n, np.float32)
    nv = 0
    tol = _G["tol"]
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if ln[0] in "{[\"":
            mm = _SMI_RE.search(ln)
            if not mm:
                continue
            s = mm.group(1)
        else:
            s = re.split(r"[\s,]", ln, maxsplit=1)[0]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        nv += 1
        w = ExactMolWt(mol)
        lo, hi = int(np.searchsorted(_G["mass"], w - tol)), int(np.searchsorted(_G["mass"], w + tol, "right"))
        if lo == hi:
            continue
        f = CalcMolFormula(mol)
        k = None; fp = None
        for i in range(lo, hi):
            if _G["form"][i] != f:
                continue
            iso[i] += 1
            if k is None:
                k = Chem.MolToInchiKey(mol)[:14]; fp = _fp(mol)
            if k in _G["taut"][i]:
                found[i] = True
            best[i] = max(best[i], DataStructs.TanimotoSimilarity(fp, _G["afp"][i]))
    return len(lines), nv, iso, found, best


def _open_text(path):
    p = str(path)
    if p.endswith(".zip"):
        z = zipfile.ZipFile(p)
        names = [n for n in z.namelist() if not n.endswith("/")]
        name = max(names, key=lambda n: z.getinfo(n).file_size)
        log(f"zip member {name} ({z.getinfo(name).file_size:,} bytes)")
        return io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
    op = gzip.open if p.endswith(".gz") else bz2.open if p.endswith(".bz2") else lzma.open if p.endswith(".xz") else open
    return op(p, "rt", encoding="utf-8", errors="replace")


def _chunks(paths, size):
    for p in paths:
        with _open_text(p) as f:
            buf = []
            for ln in f:
                buf.append(ln)
                if len(buf) >= size:
                    yield buf; buf = []
            if buf:
                yield buf


def _extra_targets(a):
    """the set + the structures of --keys (e.g. src/casmi26/c3r_keys.txt: 300 NP-like training structures in neither
    PubChem nor COCONUT, the real absent ones) as role 'c3r', class 3."""
    s = pd.read_parquet(a.set)
    if not a.keys:
        return a.set
    import pyarrow.dataset as pads
    ks = [x.strip()[:14] for x in Path(a.keys).read_text().splitlines() if x.strip() and not x.startswith("#")]
    t = pads.dataset(a.train).to_table(columns=["inchikey14", "normalized_smiles"], filter=pads.field("inchikey14").isin(ks)).to_pandas()
    t = t.drop_duplicates("inchikey14")
    with Pool(a.procs) as p:
        info = p.map(_ans_info, t.normalized_smiles.tolist())
    rows = [dict(molecule_id="c3r_" + k, smiles=smi, role="c3r", class3=True, **r) for k, smi, r in zip(t.inchikey14, t.normalized_smiles, info) if r]
    log(f"--keys: {len(ks)} keys, {len(rows)} structures found in train -> role 'c3r'")
    out = Path(a.out).with_suffix(".targets.parquet")
    pd.concat([s, pd.DataFrame(rows)], ignore_index=True).to_parquet(out, index=False)
    return str(out)


def cmd_np67(a):
    a.set = _extra_targets(a)
    _np_init(a.set, a.tol)
    n = len(_G["mass"])
    iso = np.zeros(n, np.int64); found = np.zeros(n, bool); best = np.zeros(n, np.float32)
    tot = val = 0; t0 = time.time()
    with Pool(a.procs, initializer=_np_init, initargs=(a.set, a.tol)) as p:
        for k, (nl, nv, i2, f2, b2) in enumerate(p.imap_unordered(_np_chunk, _chunks(a.file, a.chunk)), 1):
            tot += nl; val += nv; iso += i2; found |= f2; best = np.maximum(best, b2)
            if k % 50 == 0:
                log(f"{tot:,} lines, {val:,} valid, {time.time() - t0:.0f} s, answers found so far {int(found.sum())}")
    log(f"DONE {tot:,} lines, {val:,} valid structures")
    s = pd.read_parquet(a.set).set_index("molecule_id").loc[_G["order"]].reset_index()
    s["np67_found"], s["np67_same_formula"], s["np67_best_tani"] = found, iso, best
    s[["molecule_id", "role", "class3", "np67_found", "np67_same_formula", "np67_best_tani"]].to_parquet(a.out, index=False)
    print("\n== the 67M library against the answers")
    for (c3, r), g in s.groupby(["class3", "role"]):
        print(f"  {'class 3' if c3 else 'in a source':11s} {r:6s} n {len(g):4d} | answer in the 67M {g.np67_found.mean():.3f} "
              f"({int(g.np67_found.sum())}) | same-formula structures median {int(g.np67_same_formula.median())} | "
              f"best same-formula Tanimoto 50/90 % {np.quantile(g.np67_best_tani, [0.5, 0.9]).round(2).tolist()}")
    c = s[s.class3]
    print(f"CLASS-3 COVERAGE {int(c.np67_found.sum())} / {len(c)} = {c.np67_found.mean():.4f} -> {a.out}")


def _npr_init(st):
    _G.update(st)
    from casmi26 import fpnet2
    fpnet2._fp_worker_init(st["code"], None, st["bits"])
    _G["fpnet2"] = fpnet2


def _npr_score(smi, z):
    pk = _G["fpnet2"]._packed(smi)
    return None if pk is None else float(np.unpackbits(pk)[: len(z)].astype(np.float32) @ z)


def _npr_chunk(lines):
    """per target: same-formula structures of the chunk, how many score above the answer (our fingerprint model's
    score, the one that ranks the edited structures), whether the answer is among them, the best score seen."""
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    n = len(_G["mass"]); tol = _G["tol"]
    iso = np.zeros(n, np.int64); better = np.zeros(n, np.int64); found = np.zeros(n, bool)
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if ln[0] in "{[\"":
            mm = _SMI_RE.search(ln)
            if not mm:
                continue
            s = mm.group(1)
        else:
            s = re.split(r"[\s,]", ln, maxsplit=1)[0]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        w = ExactMolWt(mol)
        lo, hi = int(np.searchsorted(_G["mass"], w - tol)), int(np.searchsorted(_G["mass"], w + tol, "right"))
        if lo == hi:
            continue
        f = CalcMolFormula(mol)
        k = None
        for i in range(lo, hi):
            if _G["form"][i] != f:
                continue
            if k is None:
                k = Chem.MolToInchiKey(mol)[:14]
            if k in _G["taut"][i]:
                found[i] = True
                continue                                    # the answer itself is not its own competitor
            iso[i] += 1
            sc = _npr_score(s, _G["z"][i])
            if sc is not None and sc >= _G["ans"][i]:
                better[i] += 1
    return len(lines), iso, better, found


def cmd_np67_rank(a):
    """The 67M library as a candidate source: where our fingerprint model would rank the answer among the library's
    structures of the same formula (every K3 molecule with honest logits can tell, whether the library holds it or
    not), and what its first k at ranks 3.. would be worth on the molecules whose answer the library holds."""
    from casmi26 import fpnet2
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st[st.role != "c3r"]
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv, dtype=str)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    row = {k: i for i, k in enumerate(meta[idc].astype(str))}
    st = st[st.molecule_id.isin(set(row))]
    c3, rest = st[st.class3.astype(bool)], st[~st.class3.astype(bool)]
    rest = rest.sample(frac=1.0, random_state=0).head(max(a.n - len(c3), 0)) if a.n else rest
    st = pd.concat([c3, rest]).sort_values("mass", kind="mergesort").reset_index(drop=True)
    fpnet2._fp_worker_init(a.code, None, a.bits)
    _G["fpnet2"] = fpnet2
    z = [Z[row[m]] for m in st.molecule_id]
    ans = np.array([-1e9 if (v := _npr_score(s, zz)) is None else v for s, zz in zip(st.smiles, z)], np.float64)
    state = dict(tol=a.tol, mass=st.mass.to_numpy(np.float64), form=st.formula.to_numpy(object), taut=[set(x.split(";")) for x in st.taut],
                 z=z, ans=ans, code=a.code, bits=a.bits)
    n = len(st)
    log(f"{n} K3 molecules with honest logits (class 3: {int(st.class3.sum())}); files {[Path(f).name for f in a.file]}")
    iso = np.zeros(n, np.int64); better = np.zeros(n, np.int64); found = np.zeros(n, bool); tot = 0; t0 = time.time()
    with Pool(a.procs, initializer=_npr_init, initargs=(state,)) as p:
        for k, (nl, i2, b2, f2) in enumerate(p.imap_unordered(_npr_chunk, _chunks(a.file, a.chunk)), 1):
            tot += nl; iso += i2; better += b2; found |= f2
            if k % 50 == 0:
                log(f"{tot:,} lines, {time.time() - t0:.0f} s, same-formula structures scored {int(iso.sum()):,}, answers found {int(found.sum())}")
    st["n67"], st["rank67"], st["in67"] = iso, better + 1, found
    st[["molecule_id", "role", "class3", "heavy", "n67", "rank67", "in67"]].to_parquet(a.out, index=False)
    print(f"\n== the 67M library as candidates, ranked by our fingerprint model ({tot:,} lines read)")
    print("rank67: the answer's place among the library's same-formula structures (1 = none scores above it)")
    for name, g in [("class 3", st[st.class3.astype(bool)]), ("class 1 / 2", st[~st.class3.astype(bool)])]:
        if not len(g):
            continue
        r = g.rank67.to_numpy()
        print(f"  {name:11s} n {len(g):4d} | answer in the library {g.in67.mean():.3f} ({int(g.in67.sum())}) | same-formula structures median "
              f"{int(g.n67.median())} | answer's rank: first {(r == 1).mean():.3f}, <= 5 {(r <= 5).mean():.3f}, <= 23 {(r <= 23).mean():.3f}, median {int(np.median(r))}")
        h = g[g.in67]
        if len(h):
            rh = h.rank67.to_numpy()
            print(f"     where the library holds it (n {len(h)}): first {(rh == 1).mean():.3f}, <= 5 {(rh <= 5).mean():.3f}, <= 23 {(rh <= 23).mean():.3f}")
        for kk in (1, 5, 23):
            v = np.where(g.in67.to_numpy() & (r <= kk), 1.0 / (2 + r), 0.0).mean()
            print(f"     first {kk:2d} at ranks 3..: MRR gain per molecule of this group {v:.4f} (if its answer is in no other list)")
    print("reading: the gain is real only for molecules whose answer no other source lists (class 3). For the others it shows how\n"
          "well the score separates the answer from the library's look-alikes; inserted structures there only push the tail down.")


# ------------------------------------------------------------------------------------------ the 67M library on Kaggle
def _line_smiles(ln):
    ln = ln.strip()
    if not ln:
        return None
    if ln[0] in "{[\"":
        mm = _SMI_RE.search(ln)
        return mm.group(1) if mm else None
    return re.split(r"[\s,]", ln, maxsplit=1)[0]


def _idx_chunk(lines):
    """the chunk's neutral single-molecule structures as (exact mass, formula, SMILES), sorted by mass."""
    import pyarrow as pa
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    ms, fs, ss = [], [], []
    for ln in lines:
        s = _line_smiles(ln)
        if not s or "." in s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        w = ExactMolWt(mol)
        if not _G["lo"] <= w < _G["hi"]:
            continue
        f = CalcMolFormula(mol)
        if "+" in f or "-" in f:
            continue
        ms.append(w); fs.append(f); ss.append(s)
    o = np.argsort(np.asarray(ms, np.float64), kind="mergesort")
    return len(lines), pa.table({"mass": np.asarray(ms, np.float64)[o], "formula": pa.array([fs[i] for i in o], pa.string()),
                                 "smiles": pa.array([ss[i] for i in o], pa.string())})


def _idx_init(lo, hi):
    _G.update(lo=lo, hi=hi)


def cmd_np67_index(a):
    """The 67M library as a lookup table for the notebook: one parquet file sorted by exact mass, small row groups, so
    a molecule's same-formula structures are one or two row groups away (the notebook cannot read 100M lines)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    edges = np.arange(a.min_mass, a.max_mass + a.bin, a.bin)
    bins = [[] for _ in range(len(edges))]
    tot = rows = 0; t0 = time.time()
    with Pool(a.procs, initializer=_idx_init, initargs=(a.min_mass, a.max_mass)) as p:
        for k, (nl, t) in enumerate(p.imap_unordered(_idx_chunk, _chunks(a.file, a.chunk)), 1):
            tot += nl; rows += len(t)
            if len(t):
                m = t.column("mass").to_numpy()
                cut = np.searchsorted(m, edges)                 # cut[b] .. cut[b + 1]: the rows of bin b
                for b in np.nonzero(np.diff(np.append(cut, len(m))))[0]:
                    bins[b].append(t.slice(cut[b], (cut[b + 1] if b + 1 < len(cut) else len(m)) - cut[b]))
            if k % 100 == 0:
                log(f"{tot:,} lines, {rows:,} structures kept, {time.time() - t0:.0f} s")
    log(f"READ {tot:,} lines, {rows:,} structures kept; writing {a.out}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("mass", pa.float64()), ("formula", pa.string()), ("smiles", pa.string())])
    n = 0; last = -1.0
    with pq.ParquetWriter(out, schema, compression="zstd", compression_level=9, use_dictionary=["formula"], write_statistics=True) as w:
        for parts in bins:
            if not parts:
                continue
            t = pa.concat_tables(parts).sort_by("mass").combine_chunks()
            m = t.column("mass").to_numpy()
            assert m[0] >= last, "bins out of order"
            last = float(m[-1]); n += len(t)
            w.write_table(t, row_group_size=a.group)
            parts.clear()
    assert n == rows
    pf = pq.ParquetFile(out)
    info = dict(rows=n, lines=tot, row_groups=pf.metadata.num_row_groups, mass=[a.min_mass, a.max_mass], files=[Path(f).name for f in a.file],
                source="Tay et al. 2023, 67M natural-product-like structures (figshare collection 6482266)", bytes=out.stat().st_size)
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    log(f"INDEX {n:,} structures in {info['row_groups']:,} row groups, {info['bytes'] / 1e9:.2f} GB -> {out}")


class _Idx:
    """same-formula structures of the index, by exact mass (the row groups' statistics pick what is read)."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        self.pf = pq.ParquetFile(path)
        md = self.pf.metadata
        ci = [md.schema.column(i).name for i in range(md.num_columns)].index("mass")
        st = [md.row_group(i).column(ci).statistics for i in range(md.num_row_groups)]
        self.lo = np.array([s.min for s in st]); self.hi = np.array([s.max for s in st])
        self.cache = {}

    def get(self, mass, formula, tol):
        out = []
        for g in np.nonzero((self.hi >= mass - tol) & (self.lo <= mass + tol))[0]:
            if g not in self.cache:
                if len(self.cache) >= 6:
                    self.cache.pop(next(iter(self.cache)))
                t = self.pf.read_row_group(int(g))
                self.cache[g] = (t.column("mass").to_numpy(), np.asarray(t.column("formula").to_pylist(), object),
                                 np.asarray(t.column("smiles").to_pylist(), object))
            m, f, s = self.cache[g]
            out += s[(np.abs(m - mass) <= tol) & (f == formula)].tolist()
        return list(dict.fromkeys(out))


def _n67_task(t):
    j, part, smis = t
    z = _G["z"][j]
    out = np.full(len(smis), -1e9, np.float32)
    for i, s in enumerate(smis):
        try:
            v = _npr_score(s, z)
        except Exception:  # noqa: BLE001
            v = None
        if v is not None:
            out[i] = v
    return j, part, out


def cmd_np67_insert(a):
    """The 67M library on any submission (the hidden test): for each molecule, the library's structures with the
    formula of the list's first structure, ranked by our fingerprint model as offline (np67-rank); the first --k not
    already listed (and not training structures) go in from rank --at down. Ranks above --at never change."""
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    t0 = time.time()
    sub = pd.read_csv(a.sub_in, dtype=str, keep_default_na=False)
    sub["molecule_id"] = sub.molecule_id.astype(str)
    lists = {m: [x for x in s.split(";") if x and x != "C"] for m, s in zip(sub.molecule_id, sub.smiles)}
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv, dtype=str)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    zd = {str(k): Z[i] for i, k in enumerate(meta[idc]) if np.isfinite(Z[i]).all()}
    info = []
    for m in sub.molecule_id:
        if m not in zd or not lists[m]:
            continue
        mol = Chem.MolFromSmiles(lists[m][0])
        if mol is None:
            continue
        f = CalcMolFormula(mol)
        if "+" in f or "-" in f:
            continue
        info.append((m, float(ExactMolWt(mol)), f))
    info.sort(key=lambda x: x[1])
    idx = _Idx(a.index)
    cands = [idx.get(w, f, a.tol) for _, w, f in info]
    nc = np.array([len(c) for c in cands])
    use = [j for j in np.argsort(nc, kind="mergesort") if 0 < nc[j] <= a.max_cands]      # the short lists first: they are cheap
    log(f"{len(info)} of {len(sub)} molecules with logits and a first structure; library structures of its formula: none for "
        f"{int((nc == 0).sum())}, more than {a.max_cands} for {int((nc > a.max_cands).sum())} (skipped), median {int(np.median(nc)) if len(nc) else 0}; "
        f"{int(nc[use].sum()) if use else 0:,} to score, lookup {time.time() - t0:.0f} s")
    tasks = [(j, i // a.part, cands[j][i: i + a.part]) for j in use for i in range(0, len(cands[j]), a.part)]
    need = {j: -(-len(cands[j]) // a.part) for j in use}
    got = {j: {} for j in use}
    state = dict(z=[zd[m] for m, _, _ in info], code=a.code, bits=a.bits)
    t1 = time.time()
    if tasks:
        with Pool(a.procs, initializer=_npr_init, initargs=(state,)) as p:
            for k, (j, part, sc) in enumerate(p.imap(_n67_task, tasks), 1):
                got[j][part] = sc
                if a.minutes and time.time() - t1 > a.minutes * 60:
                    log(f"time limit after {k} of {len(tasks)} parts: the molecules not finished keep their lists"); p.terminate(); break
    done = [j for j in use if len(got[j]) == need[j]]
    train = set()
    if a.train:
        import pyarrow.dataset as pads
        train = set(pads.dataset(a.train).to_table(columns=["inchikey14"]).column("inchikey14").unique().to_pylist())
    top = {}
    for j in done:
        sc = np.concatenate([got[j][i] for i in range(need[j])])
        o = np.argsort(-sc, kind="mergesort")[: a.k + 40]
        top[j] = [(cands[j][i], float(sc[i])) for i in o if sc[i] > -1e8]
    todo = sorted({s for j in done for s, _ in top[j]} | {x for j in done for x in lists[info[j][0]]})
    with Pool(a.procs) as p:
        lk = dict(zip(todo, p.map(_ik14, todo, chunksize=200)))
    out = {}; rows = []; n_ins = n_train = n_listed = 0
    for j in done:
        m = info[j][0]
        have = {lk.get(x) for x in lists[m]}
        new = []; sc_new = []
        for r, (s, v) in enumerate(top[j], 1):
            key = lk.get(s)
            if not key:
                continue
            if key in have:
                n_listed += r == 1 and not new
                continue
            if key in train:
                n_train += 1
                continue
            new.append(s); sc_new.append(v); have.add(key)
            if len(new) == a.k + 1:
                break
        lead = sc_new[0] - sc_new[1] if len(sc_new) > 1 else 9.0
        new = [x for x in new[: a.k] if x not in lists[m]]
        gate = bool(new) and lead >= a.min_lead and (not a.max_n or nc[j] <= a.max_n)
        rows += [dict(mol=m, smiles=s, score=v, r=r, n67=int(nc[j]), lead=lead, inserted=gate) for r, (s, v) in enumerate(zip(new, sc_new), 1)]
        if gate:
            out[m] = _insert(lists[m], new, a.at); n_ins += len(new)
    res = sub.copy()
    res["smiles"] = [";".join(out[m]) if m in out else s for m, s in zip(sub.molecule_id, sub.smiles)]
    assert list(res.molecule_id) == list(sub.molecule_id)
    for m, s0, s1 in zip(sub.molecule_id, sub.smiles, res.smiles):
        if m not in out:
            assert s1 == s0, m
            continue
        l0, l1 = [x for x in s0.split(";") if x and x != "C"], s1.split(";")
        assert 1 <= len(l1) <= 25 and len(set(l1)) == len(l1), (m, len(l1))
        assert l1[: min(len(l0), a.at - 1)] == l0[: a.at - 1], m
    res.to_csv(a.sub_out, index=False)
    pd.DataFrame(rows, columns=["mol", "smiles", "score", "r", "n67", "lead", "inserted"]).to_parquet(Path(a.sub_out).with_suffix(".np67.parquet"), index=False)
    log(f"scored {len(done)} molecules; the library's first structure was already in the list for {n_listed}; training structures passed over {n_train}")
    print(f"C3NP67 inserted {n_ins} structures in {len(out)} molecules of {len(sub)} from rank {a.at} (k {a.k}, lead >= {a.min_lead}, "
          f"max n {a.max_n or 'none'}), {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------ BART line: the corpus
def _bc_init(st):
    _G.update(st)
    from casmi26 import fpnet2
    fpnet2._fp_worker_init(st["code"], None, st["bits"])
    _G["fpnet2"] = fpnet2


def _bc_chunk(t):
    """(source, [SMILES]) -> rows (canonical SMILES, formula, InChIKey first block, heavy atoms, packed fingerprint) of the
    structures a decoder can learn from: neutral, one fragment, at most --max-heavy atoms, not one of the held-out keys."""
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    src, smis = t
    out = []; n_out = 0
    for s in smis:
        if not s or "." in s:
            continue
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None or not 4 <= mol.GetNumHeavyAtoms() <= _G["max_heavy"]:
                continue
            f = CalcMolFormula(mol)
        except Exception:  # noqa: BLE001
            continue
        if "+" in f or "-" in f:
            continue
        try:                                    # a structure RDKit reads but cannot kekulize has no key: left out
            k = Chem.MolToInchiKey(mol)[:14]
            if not k:
                continue
            if k in _G["out"]:
                n_out += 1
                continue
            can = Chem.MolToSmiles(mol, isomericSmiles=False)
            pk = _G["fpnet2"]._packed(can)
        except Exception:  # noqa: BLE001
            continue
        if pk is None:
            continue
        out.append((can, f, k, mol.GetNumHeavyAtoms(), pk.tobytes()))
    return src, len(smis), n_out, out


def cmd_bart_corpus(a):
    """The pre-training corpus of the decoder line (MS-BART's stage 1, with our fingerprint): structure -> the selected
    bits of our fingerprint model's target fingerprint, exact. Sources: a random sample of the 67M library's index and
    every training structure. Never in it: the K3 molecules (the set's tautomer keys) and the --keys structures, so the
    offline test of the decoder is on structures it has not seen. Order: training structures, the pools (COCONUT, ChEBI /
    LIPID MAPS, PubChemLite, the first pool), then the library; a structure already taken (InChIKey first block) is not
    taken again, so the library only adds what the others do not hold. Also written: how our fingerprint model errs per bit
    on the K3 molecules (honest logits), the noise the pre-training applies to the exact bits."""
    import pyarrow as pa
    import pyarrow.dataset as pads
    import pyarrow.parquet as pq
    from casmi26 import fpnet2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    held = {k for x in st.taut for k in str(x).split(";") if k}
    if a.keys:
        held |= {x.strip()[:14] for x in Path(a.keys).read_text().splitlines() if x.strip() and not x.startswith("#")}
    log(f"held out: {len(held):,} keys (the K3 molecules' tautomers{' + ' + Path(a.keys).name if a.keys else ''})")
    state = dict(code=a.code, bits=a.bits, out=held, max_heavy=a.max_heavy)

    # ---- the fingerprint model's errors, per bit (K3, honest logits)
    fpnet2._fp_worker_init(a.code, None, a.bits); _G["fpnet2"] = fpnet2
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv, dtype=str)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    row = {k: i for i, k in enumerate(meta[idc].astype(str))}
    T, Pm, ids = [], [], []
    for m, smi in zip(st.molecule_id, st.smiles):
        if m in row and np.isfinite(Z[row[m]]).all():
            pk = fpnet2._packed(smi)
            if pk is not None:
                T.append(np.unpackbits(pk)[: Z.shape[1]].astype(bool)); Pm.append(Z[row[m]]); ids.append(m)
    T = np.array(T); Pm = np.array(Pm)
    nb = Z.shape[1]
    if len(T):
        on = Pm > 0
        tpr = (on & T).sum(0) / np.maximum(T.sum(0), 1); fpr = (on & ~T).sum(0) / np.maximum((~T).sum(0), 1)
        inter = (on & T).sum(1); tani = inter / np.maximum((on | T).sum(1), 1)
        np.savez(out / "fp_noise.npz", tpr=tpr.astype(np.float32), fpr=fpr.astype(np.float32), n_true=T.sum(0), n=len(T),
                 logits=Pm.astype(np.float16), truth=np.packbits(T, axis=1), ids=np.array(ids))
        log(f"fingerprint errors on {len(T)} K3 molecules, {nb} bits: true bits on per molecule median {int(np.median(T.sum(1)))}, "
            f"predicted on {int(np.median(on.sum(1)))}; a true bit is predicted {float((on & T).sum() / max(T.sum(), 1)):.3f}, "
            f"a false one {float((on & ~T).sum() / max((~T).sum(), 1)):.4f}; Tanimoto median {float(np.median(tani)):.3f}")

    # ---- the structures: training structures, then the pools (real natural products and metabolites), then the library
    from rdkit.Chem.Descriptors import ExactMolWt
    Chem = _rd()
    rng = np.random.default_rng(a.seed)
    tr = pads.dataset(a.train).to_table(columns=["normalized_smiles"]).column("normalized_smiles").unique().to_pylist()
    tm = np.array([ExactMolWt(mm) for mm in (Chem.MolFromSmiles(x) for x in tr[:: max(1, len(tr) // 60000)]) if mm is not None])
    log(f"training structures: {len(tr):,} distinct SMILES; mass 5/50/95 % {np.quantile(tm, [0.05, 0.5, 0.95]).round(0).tolist()}")
    pools = []
    for spec in a.pool:
        name, path = spec.split("=", 1)
        t = pd.read_parquet(path)
        t = t[~(pd.to_numeric(t.train_sid, errors="coerce").fillna(-1) >= 0)] if "train_sid" in t else t
        if "src2" in t:                               # the second pool: COCONUT, ChEBI / LIPID MAPS, PubChemLite
            for n2, g in t.groupby("src2"):
                pools.append((f"{name}_{n2}", g.smiles.astype(str).tolist()))
        else:
            pools.append((name, t.smiles.astype(str).tolist()))
        log(f"pool {name}: {len(t):,} structures from {path}")
    pf = pq.ParquetFile(a.index)
    # the library's sample follows the training structures' mass distribution (the test's molecules are of the same
    # kind): per 25-Da bin, the share kept is proportional to training density / library density
    edges = np.arange(0.0, 2025.0, 25.0)
    want = np.histogram(tm, edges)[0].astype(np.float64) + 0.5; want /= want.sum()
    have = np.zeros(len(edges) - 1)
    for g in range(pf.metadata.num_row_groups):
        have += np.histogram(pf.read_row_group(g, columns=["mass"]).column("mass").to_numpy(), edges)[0]
    need = a.n * 1.2                                     # spare ones: some are filtered or repeat
    if a.match_mass:
        lo_c, hi_c = 0.0, 1e12
        for _ in range(80):                              # c: the scale that gives `need` structures with shares capped at 1
            c = (lo_c + hi_c) / 2
            tot = (np.minimum(1.0, c * want / np.maximum(have, 1)) * have).sum()
            lo_c, hi_c = (c, hi_c) if tot < need else (lo_c, c)
        share = np.minimum(1.0, c * want / np.maximum(have, 1))
    else:
        share = np.full(len(have), min(1.0, need / max(have.sum(), 1)))
    log(f"library: {int(have.sum()):,} structures; sample {'matched to the training masses' if a.match_mass else 'uniform'}: expected "
        f"{int((share * have).sum()):,}, bins taken whole {int(((share >= 1) & (have > 0)).sum())} of {int((have > 0).sum())}")

    def tasks():
        for i in range(0, len(tr), a.chunk):
            yield "train", tr[i: i + a.chunk]
        for name, smis in pools:
            for i in range(0, len(smis), a.chunk):
                yield name, smis[i: i + a.chunk]
        for g in rng.permutation(pf.metadata.num_row_groups):
            t = pf.read_row_group(int(g), columns=["mass", "smiles"])
            m = t.column("mass").to_numpy(); s = t.column("smiles").to_numpy(zero_copy_only=False)
            s = s[rng.random(len(s)) < share[np.clip(np.searchsorted(edges, m, "right") - 1, 0, len(share) - 1)]]
            for i in range(0, len(s), a.chunk):
                yield "np67", s[i: i + a.chunk].tolist()
    schema = pa.schema([("smiles", pa.string()), ("formula", pa.string()), ("ik14", pa.string()), ("heavy", pa.int16()),
                        ("src", pa.string()), ("fp", pa.binary())])
    n_sh = max(1, -(-(len(tr) + sum(len(x) for _, x in pools) + a.n) // a.shard))
    wr = [pq.ParquetWriter(out / f"part-{i:04d}.parquet", schema, compression="zstd", compression_level=6) for i in range(n_sh)]
    bufs = [[] for _ in range(n_sh)]

    def flush(i):                                       # every structure goes to a random shard: each shard is a mix of all
        if bufs[i]:
            cols = list(zip(*bufs[i]))
            wr[i].write_table(pa.table({k.name: pa.array(c, k.type) for k, c in zip(schema, cols)}, schema=schema))
            bufs[i] = []
    seen = set(); n = {}; read = heldn = dup = 0; t0 = time.time()
    with Pool(a.procs, initializer=_bc_init, initargs=(state,)) as p:
        for k, (src, nr, no, rs) in enumerate(p.imap(_bc_chunk, tasks(), chunksize=1), 1):
            read += nr; heldn += no
            for can, f, key, hv, fp in rs:
                if key in seen:
                    dup += 1
                    continue
                if src == "np67" and n.get("np67", 0) >= a.n:
                    break
                seen.add(key); n[src] = n.get(src, 0) + 1
                i = int(rng.integers(n_sh))
                bufs[i].append((can, f, key, hv, src, fp))
                if len(bufs[i]) >= 20000:
                    flush(i)
            if k % 500 == 0:
                log(f"{read:,} structures read, kept {n}, repeats {dup:,}, {time.time() - t0:.0f} s")
            if n.get("np67", 0) >= a.n and src == "np67":
                p.terminate(); break
    for i in range(n_sh):
        flush(i); wr[i].close()
    info = dict(structures=n, total=int(sum(n.values())), read=read, held_out_hits=heldn, duplicates=dup, shards=n_sh, bits=int(nb),
                max_heavy=a.max_heavy, held_keys=len(held), seed=a.seed, match_mass=bool(a.match_mass),
                sources=dict(np67=str(a.index), train=str(a.train), pools=list(a.pool)))
    (out / "corpus.json").write_text(json.dumps(info, indent=1))
    log(f"CORPUS {info['total']:,} structures {n} in {n_sh} shards; held-out structures met and dropped {heldn}; "
        f"repeats across sources {dup:,} -> {out}")


# ------------------------------------------------------------------------------------------ BART line: test-like scoring
def _bs_chunk(smis):
    """[decoded string] -> per string None (not a structure) or (InChIKey first block, formula, exact mass, packed bits)."""
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    Chem = _rd()
    out = []
    for s in smis:
        r = None
        try:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is not None and mol.GetNumAtoms() > 0:
                k = Chem.MolToInchiKey(mol)[:14]
                try:
                    pk = _G["fpnet2"]._packed(Chem.MolToSmiles(mol, isomericSmiles=False))
                except Exception:  # noqa: BLE001
                    pk = None
                r = (k, CalcMolFormula(mol), float(CalcExactMolWt(mol)), None if pk is None else pk.tobytes())
        except Exception:  # noqa: BLE001
            r = None
        out.append(r)
    return out


def cmd_bart_noise(a):
    """fp_noise.npz for another fingerprint model: its honest logits on the K3 molecules (the files casmi26.fpnet2 predict
    writes) beside the true bits, in the format bart-corpus writes for the model in use. The decoder's fine-tuning,
    its evaluation and bart-score read it with --noise."""
    import os
    from casmi26 import fpnet2
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    fpnet2._fp_worker_init(a.code, None, a.bits); _G["fpnet2"] = fpnet2
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv, dtype=str)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    row = {k: i for i, k in enumerate(meta[idc].astype(str))}
    T, Pm, ids = [], [], []
    for m, smi in zip(st.molecule_id, st.smiles):
        if m in row and np.isfinite(Z[row[m]]).all():
            pk = fpnet2._packed(smi)
            if pk is not None:
                T.append(np.unpackbits(pk)[: Z.shape[1]].astype(bool)); Pm.append(Z[row[m]]); ids.append(m)
    assert T, "no K3 molecule of the set has logits in " + str(a.fp_npz)
    T = np.array(T); Pm = np.array(Pm)
    on = Pm > 0
    tpr = (on & T).sum(0) / np.maximum(T.sum(0), 1); fpr = (on & ~T).sum(0) / np.maximum((~T).sum(0), 1)
    tani = (on & T).sum(1) / np.maximum((on | T).sum(1), 1)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, tpr=tpr.astype(np.float32), fpr=fpr.astype(np.float32), n_true=T.sum(0), n=len(T),
             logits=Pm.astype(np.float16), truth=np.packbits(T, axis=1), ids=np.array(ids))
    os.replace(tmp, out)
    log(f"{out}: {len(T)} K3 molecules, {Z.shape[1]} bits: true bits on per molecule median {int(np.median(T.sum(1)))}, predicted on "
        f"{int(np.median(on.sum(1)))}; a true bit is predicted {float((on & T).sum() / max(T.sum(), 1)):.3f}, a false one "
        f"{float((on & ~T).sum() / max((~T).sum(), 1)):.4f}; Tanimoto median {float(np.median(tani)):.3f}")


def cmd_bart_score(a):
    """The decoder's beams of c3_bart.py gen, ranked and scored as a list that would enter the submission from rank 3.
    For every evaluation molecule the pool is: checkpoints x formulas x beams. A variant keeps part of it (one checkpoint or
    all; the true formula = 'oracle', or the first F formulas the mass gives: 'corpus' = the corpus's formulas in the mass
    window, the most frequent first; 'fitted' = formulas around the element counts fitted from the fingerprint, c3_bart.py
    formfit; 'corpus+fitted' = both), drops what cannot be the answer for free
    (not a structure; a formula other than the one asked; a mass outside --ppm of the molecule's), removes repeats
    (InChIKey first block) and orders the rest: by beam rank, by the decoder's own score, or by our fingerprint model's
    score f.z of the generated structure (the retrieval's score). Reported per group: the answer first, in the first 10,
    in the first 23 (ranks 3..25 of a submission), and 'tail' = mean of 1/(r + 2), what the molecule would earn with
    the list inserted from rank 3 under two wrong answers."""
    gs, names = [], []
    for g in a.gen:
        t = pd.read_parquet(g + ".parquet"); t["ck"] = len(names); names.append(Path(g).name); gs.append(t)
    G = pd.concat(gs, ignore_index=True)
    M = pd.read_parquet(a.gen[0] + ".mols.parquet")
    M = M[M.mass.notna()].reset_index(drop=True)
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st.drop_duplicates("molecule_id").set_index("molecule_id")
    z = np.load(a.noise, allow_pickle=False)
    zrow = {str(m): i for i, m in enumerate(z["ids"])}
    Z = z["logits"].astype(np.float32); nb = Z.shape[1]
    uniq = G.smiles.astype(str).unique().tolist()
    log(f"{len(G):,} sequences of {len(names)} checkpoints ({', '.join(names)}) for {len(M)} molecules (class 3: {int(M.c3.sum())}); "
        f"{len(uniq):,} distinct strings")
    state = dict(code=a.code, bits=a.bits, out=set(), max_heavy=10**6)
    chunks = [uniq[i: i + 500] for i in range(0, len(uniq), 500)]
    info = {}
    with Pool(a.procs, initializer=_bc_init, initargs=(state,)) as p:
        for ch, rs in zip(chunks, p.imap(_bs_chunk, chunks, chunksize=1)):
            info.update(zip(ch, rs))
    log(f"structures: {sum(v is not None for v in info.values()):,} of {len(uniq):,} strings are valid, "
        f"{sum(v is not None and v[3] is not None for v in info.values()):,} with a fingerprint")
    c3f = lambda f: f                                    # noqa: E731
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from c3_bart import formula_key
        c3f = lambda f: (formula_key(f) or (f,))[0]      # noqa: E731
    except Exception as e:  # noqa: BLE001
        log(f"c3_bart.formula_key not importable ({type(e).__name__}): formulas compared as written")
    rk = {}                                              # our fingerprint model's own retrieval: the answer's rank in its PubChem window
    if a.fp_csv:
        qm = pd.read_csv(a.fp_csv, dtype=str)
        idc = "metric_key" if "metric_key" in qm else "molecule_id"
        rk = dict(zip(qm[idc].astype(str), pd.to_numeric(qm["rank"], errors="coerce").fillna(0).astype(int)))
    G1, G2, G3 = "class 3", "others, retrieval top 25", "others, retrieval misses"
    per = []                                             # per molecule: arrays over its pool
    for mrow in M.itertuples():
        g = G[G.mol == mrow.mol]
        zz = Z[zrow[str(mrow.mol)]]
        keys = set(str(st.taut[str(mrow.mol)]).split(";"))
        ik, fok, mok, fz, valid = [], [], [], [], []
        for s, fin in zip(g.smiles.astype(str), g.formula_in.astype(str)):
            v = info.get(s)
            if v is None:
                ik.append(""); fok.append(False); mok.append(False); fz.append(-np.inf); valid.append(False); continue
            ik.append(v[0]); fok.append(c3f(v[1]) == fin); mok.append(abs(v[2] - mrow.mass) <= a.ppm * 1e-6 * mrow.mass); valid.append(True)
            fz.append(float(np.unpackbits(np.frombuffer(v[3], np.uint8))[:nb].astype(np.float32) @ zz) if v[3] is not None else -np.inf)
        r0 = rk.get(str(mrow.mol), 1)
        per.append(dict(c3=G1 if bool(mrow.c3) else (G2 if 1 <= r0 <= 25 else G3), keys=keys, ik=np.array(ik, dtype=object), fok=np.array(fok), mok=np.array(mok),
                        fz=np.array(fz), valid=np.array(valid), ck=g.ck.to_numpy(), oracle=(g["mode"] == "oracle").to_numpy(),
                        mode=g["mode"].astype(str).to_numpy(),
                        frank=g.frank.to_numpy(), beam=g.beam.to_numpy(), seq=g.seq.to_numpy()))

    def run(sel, order, raw=False):
        """sel(d) -> mask over the pool; order: beam | seq | fz. raw: the beams as they are (repeats and non-structures keep
        their place), which is what the training's EVAL lines count."""
        res = []
        for d in per:
            m = sel(d) if raw else sel(d) & d["valid"]
            idx = np.flatnonzero(m)
            if order == "beam":
                idx = idx[np.lexsort((d["ck"][idx], d["frank"][idx], d["beam"][idx]))]
            else:
                idx = idx[np.argsort(-d[order][idx], kind="stable")]
            lst, seen = [], set()
            for j in idx:
                k = d["ik"][j]
                if not raw:
                    if not k or k in seen:
                        continue
                    seen.add(k)
                lst.append(k)
                if len(lst) >= 25:
                    break
            r = next((i + 1 for i, k in enumerate(lst) if k in d["keys"]), 0)
            res.append((d["c3"], r, len(lst)))
        out = {}
        for gname in groups:
            rr = np.array([r for c, r, _ in res if c == gname]); nn = np.array([n for c, _, n in res if c == gname])
            if len(rr):
                out[gname] = dict(n=int(len(rr)), hit1=round(float((rr == 1).mean()), 4), hit10=round(float(((rr >= 1) & (rr <= 10)).mean()), 4),
                                  hit23=round(float(((rr >= 1) & (rr <= 23)).mean()), 4), hit25=round(float((rr >= 1).mean()), 4),
                                  tail=round(float(np.where((rr >= 1) & (rr <= 23), 1.0 / (rr + 2), 0.0).mean()), 5),
                                  length=round(float(nn.mean()), 1))
        return out

    groups = [g for g in (G1, G2, G3) if any(d["c3"] == g for d in per)]
    F = int(G.frank.max())
    cks = list(range(len(names)))
    modes = [m for m in ("mass", "fit") if any((d["mode"] == m).any() for d in per)]
    srcs = modes + (["mix"] if len(modes) == 2 else [])
    lab = {"mass": "corpus", "fit": "fitted", "mix": "corpus+fitted"}

    def src_mask(d, src, k):
        m = np.isin(d["mode"], modes) if src == "mix" else d["mode"] == src
        return m & (d["frank"] <= k)
    variants = []
    for c in cks:
        variants.append((f"oracle formula | {names[c]} | beams as they are", lambda d, c=c: d["oracle"] & (d["ck"] == c), "beam", True))
    for c in cks + ([None] if len(cks) > 1 else []):
        full = c is None or len(cks) == 1
        nm = names[c] if c is not None else "all"
        cm = (lambda d, c=c: d["ck"] == c) if c is not None else (lambda d: np.ones(len(d["ck"]), bool))
        variants.append((f"oracle formula | {nm} | formula kept, f.z", lambda d, cm=cm: d["oracle"] & cm(d) & d["fok"], "fz", False))
        for src in srcs:
            for k in (sorted({1, 3, 5, F} & set(range(1, F + 1))) if full else [F]):
                variants.append((f"{lab[src]}, {k} formula{'s' if k > 1 else ''} | {nm} | decoder score",
                                 lambda d, cm=cm, k=k, src=src: src_mask(d, src, k) & cm(d) & d["mok"], "seq", False))
            if full:
                variants.append((f"{lab[src]}, {F} formulas | {nm} | f.z", lambda d, cm=cm, src=src: src_mask(d, src, F) & cm(d) & d["mok"], "fz", False))
    res = {}
    print(f"\n{'':62s}" + "".join(f"{g + ' (' + str(sum(d['c3'] == g for d in per)) + ')':>39s} " for g in groups))
    print(f"{'variant':62s}" + "".join(f"{'first':>8s}{'top 10':>8s}{'top 23':>8s}{'tail':>9s}{'list':>6s}" + " " for _ in groups))
    for name, sel, order, raw in variants:
        r = run(sel, order, raw); res[name] = r
        print(f"{name:62s}" + "".join((f"{r[g]['hit1']:8.3f}{r[g]['hit10']:8.3f}{r[g]['hit25' if raw else 'hit23']:8.3f}{r[g]['tail']:9.4f}{r[g]['length']:6.1f} "
                                       if g in r else " " * 40) for g in groups))
    print("  ('beams as they are' rows: the column 'top 23' is the EVAL lines' hit@25)")
    fm = {}
    grp_of = {m: d["c3"] for m, d in zip(M.mol, per)}
    for src, col, ncol, what in (("mass", "true_rank", "n_window", "the corpus's formulas within the window, the most frequent first"),
                                 ("fit", "true_rank_fit", "n_fit", "formulas around the fitted element counts, the nearest first")):
        if src not in modes or col not in M:
            continue
        print(f"\nthe formula from the mass: {lab[src]} ({what})")
        for gname in groups:
            t = M[[grp_of[m] == gname for m in M.mol]]
            if len(t):
                r = t[col]
                v = dict(n=int(len(t)), candidates_median=float(t[ncol].median()), first=round(float((r == 1).mean()), 3),
                         top3=round(float(((r >= 1) & (r <= 3)).mean()), 3), topF=round(float(((r >= 1) & (r <= F)).mean()), 3),
                         absent=round(float((r == 0).mean()), 3))
                fm[f"{src} | {gname}"] = v
                print(f"  {gname:26s} n {v['n']:4d} | candidates: median {v['candidates_median']:.0f} | the true one: first {v['first']:.2f}, "
                      f"in the first 3 {v['top3']:.2f}, in the first {F} {v['topF']:.2f}, not among them {v['absent']:.2f}")
    # the board's molecules with no answer in the list (--c3-share of them) are of two kinds: new structures (class 3) and
    # structures the sources hold but the retrieval misses. The estimate is given for both, on fixed variants (no pick
    # of the best of many on a few dozen molecules): all checkpoints, the first 3 formulas of each source, decoder score.
    kk = min(3, F)
    best = None
    for src in srcs:
        pre = f"{lab[src]}, {kk} formula{'s' if kk > 1 else ''} | {'all' if len(cks) > 1 else names[0]} | decoder score"
        if pre not in res:
            continue
        best = pre
        print(f"\nBOARD ESTIMATE on the fixed variant '{pre}', if the {a.c3_share:.2f} of the board with no answer in the list were all like:")
        for g in groups:
            if g != G2 and g in res[pre]:
                print(f"   {g:26s} tail {res[pre][g]['tail']:.4f} -> about +{a.c3_share * res[pre][g]['tail']:.4f} MRR "
                      f"({res[pre][g]['n']} molecules: one more answer at the list's top moves it by {a.c3_share / 3 / res[pre][g]['n']:.4f})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(dict(checkpoints=names, variants=res, formulas=fm, best=best), indent=1))
    log(f"written {a.out}.json")


# ------------------------------------------------------------------------------------------ structure editing
SUBST = [  # name, substituent (its atom 0 bonds to the anchor), anchors: C any carbon, c aromatic carbon, O, N (each with an H)
    ("+OH", "O", "C"), ("+Me", "C", "ONc"), ("+OMe", "OC", "c"),
    ("+Hex", "C1OC(CO)C(O)C(O)C1O", "Oc"), ("+Pen", "C1OCC(O)C(O)C1O", "O"), ("+dHex", "C1OC(C)C(O)C(O)C1O", "O"),
    ("+HexA", "C1OC(C(=O)O)C(O)C(O)C1O", "O"), ("+Ac", "C(C)=O", "ON"), ("+Mal", "C(=O)CC(=O)O", "O"),
    ("+SO3", "S(=O)(=O)O", "O"), ("+Prenyl", "CC=C(C)C", "cO"), ("+Coum", "C(=O)C=Cc1ccc(O)cc1", "O"),
    ("+Caff", "C(=O)C=Cc1ccc(O)c(O)c1", "O"), ("+Fer", "C(=O)C=Cc1ccc(O)c(OC)c1", "O"),
    ("+Gall", "C(=O)c1cc(O)c(O)c(O)c1", "O"), ("+COOH", "C(=O)O", "c"), ("+NH2", "N", "c"), ("+Cl", "Cl", "c"),
]
OTHER = {"+H2": 2 * HM, "-H2": -2 * HM, "+H2O": 2 * HM + 15.99491462, "-H2O": -(2 * HM + 15.99491462)}


def _ops():
    if "ops" not in _G:
        Chem = _rd()
        from rdkit.Chem.Descriptors import ExactMolWt
        ops = {}
        for name, s, kinds in SUBST:
            sm = Chem.MolFromSmiles(s)
            ops[name] = (ExactMolWt(sm) - 2 * HM, sm, kinds)
        for name, d in OTHER.items():
            ops[name] = (d, None, None)
        _G["ops"] = ops
    return _G["ops"]


def _sym_first(mol):
    Chem = _rd()
    r = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen, out = set(), []
    for i, k in enumerate(r):
        if k not in seen:
            seen.add(k); out.append(i)
    return out


def _add(mol, sub, kinds):
    Chem = _rd()
    n, out = mol.GetNumAtoms(), []
    for i in _sym_first(mol):
        at = mol.GetAtomWithIdx(i)
        if at.GetTotalNumHs() < 1 or at.GetFormalCharge() != 0:
            continue
        s, ar = at.GetSymbol(), at.GetIsAromatic()
        if not ((s == "C" and "C" in kinds) or (s == "C" and ar and "c" in kinds) or (s == "O" and "O" in kinds)
                or (s == "N" and "N" in kinds)):
            continue
        rw = Chem.RWMol(Chem.CombineMols(mol, sub))
        rw.AddBond(i, n, Chem.BondType.SINGLE)
        a = rw.GetAtomWithIdx(i)
        if a.GetNumExplicitHs() > 0:
            a.SetNumExplicitHs(a.GetNumExplicitHs() - 1)
        try:
            p = rw.GetMol(); Chem.SanitizeMol(p)
        except Exception:  # noqa: BLE001
            continue
        out.append((p, (i,)))
    return out


def _other(mol, op):
    Chem = _rd()
    out, BT = [], Chem.BondType
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetIsAromatic():
            continue
        if op in ("+H2", "+H2O") and b.GetBondType() == BT.DOUBLE and ai.GetSymbol() == "C" and (aj.GetSymbol() in ("C", "O") if op == "+H2" else aj.GetSymbol() == "C"):
            targets = [None] if op == "+H2" else [i, j]
            for k in targets:
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(i, j).SetBondType(BT.SINGLE)
                if k is not None:
                    o = rw.AddAtom(Chem.Atom(8)); rw.AddBond(k, o, BT.SINGLE)
                try:
                    p = rw.GetMol(); Chem.SanitizeMol(p)
                except Exception:  # noqa: BLE001
                    continue
                out.append((p, (i, j) if k is None else (k,)))
        elif op == "-H2" and b.GetBondType() == BT.SINGLE and ai.GetSymbol() == aj.GetSymbol() == "C" \
                and ai.GetTotalNumHs() > 0 and aj.GetTotalNumHs() > 0 and not ai.GetIsAromatic() and not aj.GetIsAromatic():
            rw = Chem.RWMol(mol); rw.GetBondBetweenAtoms(i, j).SetBondType(BT.DOUBLE)
            try:
                p = rw.GetMol(); Chem.SanitizeMol(p)
            except Exception:  # noqa: BLE001
                continue
            out.append((p, (i, j)))
    if op == "-H2O":                             # C(OH)-CH -> C=C
        for o in mol.GetAtoms():
            if o.GetSymbol() != "O" or o.GetDegree() != 1 or o.GetTotalNumHs() != 1:
                continue
            c = o.GetNeighbors()[0]
            if c.GetSymbol() != "C" or c.GetIsAromatic() or mol.GetBondBetweenAtoms(o.GetIdx(), c.GetIdx()).GetBondType() != BT.SINGLE:
                continue
            for nb in c.GetNeighbors():
                if nb.GetSymbol() != "C" or nb.GetIsAromatic() or nb.GetTotalNumHs() < 1 \
                        or mol.GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx()).GetBondType() != BT.SINGLE:
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx()).SetBondType(BT.DOUBLE)
                rw.RemoveAtom(o.GetIdx())
                try:
                    p = rw.GetMol(); Chem.SanitizeMol(p)
                except Exception:  # noqa: BLE001
                    continue
                out.append((p, (c.GetIdx(), nb.GetIdx())))
    return out


def _cuts(mol):
    """remove any side group: cut one acyclic single bond, keep either side (the cut end gets an H)."""
    Chem = _rd()
    out = []
    m = Chem.Mol(mol)
    for at in m.GetAtoms():
        at.SetIntProp("o", at.GetIdx())
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        try:
            f = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True)
            for fr in Chem.GetMolFrags(f, asMols=True, sanitizeFrags=False):
                rw = Chem.RWMol(fr)
                anchor = None
                for at in rw.GetAtoms():
                    if at.GetAtomicNum() == 0:
                        at.SetAtomicNum(1); at.SetIsotope(0)
                    elif at.HasProp("o") and at.GetIntProp("o") in (i, j):
                        anchor = at.GetIntProp("o")
                p = rw.GetMol(); Chem.SanitizeMol(p); p = Chem.RemoveHs(p)
                if p.GetNumHeavyAtoms() >= 3 and anchor is not None:
                    out.append((p, (anchor,)))
        except Exception:  # noqa: BLE001
            continue
    return out


def _apply(mol, name):
    ops = _ops()
    d, sub, kinds = ops[name]
    return _add(mol, sub, kinds) if sub is not None else _other(mol, name)


def _edits(amol, delta, tol, cap=4000):
    """products of the analog whose mass is the analog's + delta (+-tol): (mol, ops, anchors in the analog)."""
    from rdkit.Chem.Descriptors import ExactMolWt
    ops = _ops()
    names = list(ops)
    out = []
    for a in names:                                          # one fixed step
        if abs(ops[a][0] - delta) <= tol:
            out += [(p, a, an) for p, an in _apply(amol, a)]
    for x, a in enumerate(names):                            # two fixed steps
        for b in names[x:]:
            if abs(ops[a][0] + ops[b][0] - delta) <= tol and len(out) < cap:
                for p1, an in _apply(amol, a)[:40]:
                    out += [(p2, f"{a}{b}", an) for p2, _ in _apply(p1, b)[:40]]
    base = ExactMolWt(amol)
    for p, an in _cuts(amol):                                # remove a side group, maybe one fixed step more
        r = base + delta - ExactMolWt(p)
        if abs(r) <= tol:
            out.append((p, "cut", an))
        else:
            for b in names:
                if abs(ops[b][0] - r) <= tol and len(out) < cap:
                    out += [(p2, f"cut{b}", an) for p2, _ in _apply(p, b)[:40]]
    return out[:cap]


_MONO = {"H": 1.00782503207, "D": 2.01410177812, "B": 11.0093054, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956,
         "F": 18.99840322, "Na": 22.9897692809, "Si": 27.9769265325, "P": 30.97376163, "S": 31.97207100, "Cl": 34.96885268,
         "K": 38.96370668, "As": 74.9215965, "Se": 79.9165213, "Br": 78.9183371, "I": 126.904473}


def _frag_sets(mol):
    """the analog's fragments (one or two acyclic cuts, ring openings): neutral masses and atom membership."""
    from itertools import combinations
    H = HM
    MONOISOTOPIC = _MONO                    # as casmi26.chem's table: the Kaggle dataset's package has no chem module
    n = mol.GetNumAtoms()
    w = np.zeros(n)
    for at in mol.GetAtoms():
        mm = MONOISOTOPIC.get(at.GetSymbol())
        if mm is None:
            return np.zeros(0), np.zeros((0, n), bool)
        w[at.GetIdx()] = mm + at.GetTotalNumHs() * H
    adj = [[] for _ in range(n)]
    acyc = []
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adj[i].append((j, k)); adj[j].append((i, k))
        if not b.IsInRing():
            acyc.append((k, i))

    def comps(cut):
        seen, out = [False] * n, []
        for s in range(n):
            if seen[s]:
                continue
            seen[s] = True; st, c = [s], [s]
            while st:
                u = st.pop()
                for v, b in adj[u]:
                    if not seen[v] and b not in cut:
                        seen[v] = True; st.append(v); c.append(v)
            out.append(c)
        return out
    sets = []
    acyc = acyc[:60]
    if acyc:
        side = np.zeros((len(acyc), n), bool)
        for r, (b, at) in enumerate(acyc):
            c = next(c for c in comps(frozenset([b])) if at in c)
            side[r, c] = True
        sets += [side, ~side]
        A, B = side[:, None, :], side[None, :, :]
        sets += [(A & B).reshape(-1, n), (A & ~B).reshape(-1, n), (~A & B).reshape(-1, n)]
    for ring in mol.GetRingInfo().BondRings():
        for pair in combinations(ring, 2):
            for c in comps(frozenset(pair)):
                v = np.zeros(n, bool); v[c] = True; sets.append(v[None, :])
    if not sets:
        return np.zeros(0), np.zeros((0, n), bool)
    S = np.concatenate(sets)
    S = S[(S.sum(1) > 0) & (S.sum(1) < n)]
    S = np.unique(S, axis=0)
    return S.astype(np.float64) @ w, S


def _site_lite(mol, delta, mz, wt, pos, tol=0.01):
    """ModiFinder's idea without its code: per atom of the analog, (shifted evidence + a) / (all evidence + 2a),
    scaled to mean 1. A query peak explained by an analog fragment only after adding delta puts the site in that
    fragment; one explained without delta keeps it out. Peaks explained both ways count for nothing."""
    M, S = _frag_sets(mol)
    n = mol.GetNumAtoms()
    if len(M) == 0 or len(mz) == 0:
        return np.ones(n)
    ch = PROTON if pos else -PROTON
    sh = np.arange(-2, 3) * HM
    ions0 = (M[:, None] + sh[None, :] + ch)
    ions1 = ions0 + delta
    ok1 = (M + delta) > 1.0
    vs, vu = np.zeros(n), np.zeros(n)
    Sf = S.astype(np.float64)
    for p, w in zip(mz, wt):
        u = (np.abs(ions0 - p) <= tol).any(1)
        s = (np.abs(ions1 - p) <= tol).any(1) & ok1
        if u.any() and s.any():
            continue
        if s.any():
            vs += w * Sf[s].mean(0)
        elif u.any():
            vu += w * Sf[u].mean(0)
    a = 0.02 * float(np.sum(wt)) + 1e-6
    pr = (vs + a) / (vs + vu + 2 * a)
    return pr / pr.mean()


def _qpeaks(g):
    """the molecule's spectra merged: every peak below the precursor, each spectrum scaled to max 1, the 60 strongest."""
    mz, it = [], []
    for a, b, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if len(a) == 0 or b.max() <= 0:
            continue
        k = a < float(p) - 0.5
        mz.append(a[k]); it.append(b[k] / b.max())
    if not mz:
        return np.zeros(0), np.zeros(0)
    mz, it = np.concatenate(mz), np.concatenate(it)
    o = np.argsort(-it)[:60]
    return mz[o], np.sqrt(it[o])


def _edit_init(st):
    _G.update(st)
    from casmi26 import fpnet2
    fpnet2._fp_worker_init(st["code"], None, st["bits"])
    _G["fpnet2"] = fpnet2


def _edit_task(mol_id):
    Chem = _rd()
    from rdkit import DataStructs
    from rdkit.Chem.Descriptors import ExactMolWt
    fpnet2 = _G["fpnet2"]
    taut = _G["taut"].get(mol_id, set())
    qm, (mz, wt), pos = _G["qmass"][mol_id], _G["peaks"][mol_id], _G["pos"][mol_id]
    z = _G["z"].get(mol_id)
    asmi = _G["asmi"].get(mol_id)
    ans = Chem.MolFromSmiles(str(asmi)) if asmi else None
    afp = _fp(ans) if ans is not None else None
    tol = qm * _G["ppm"] * 1e-6 + 0.002
    hits = _G["hits"].get(mol_id)
    if hits is None:
        return []
    an = []                                                  # (rank, key, smiles, sim, Tanimoto to the answer)
    for r, (k, s, sim) in enumerate(hits):
        if k == mol_id:
            continue
        am = Chem.MolFromSmiles(str(s))
        if am is None:
            continue
        an.append((r, k, s, float(sim), DataStructs.TanimotoSimilarity(_fp(am), afp) if afp is not None else 0.0, am))
    use = {}
    for scen, cond in (("C3", lambda x: True), ("C3h", lambda x: x[4] < 0.8)):
        for x in [x for x in an if cond(x)][:_G["n_analogs"]]:
            use.setdefault(x[1], (x, set()))[1].add(scen)
    rows, seen = [], {}
    for k, ((r, _, s, sim, tani, am), scens) in use.items():
        delta = qm - ExactMolWt(am)
        if abs(delta) <= tol:                                # an isomer of the query: nothing to edit
            continue
        site = _site_lite(am, delta, mz, wt, pos)
        mfp = _G["mf"].get((mol_id, k))
        if mfp is not None and len(mfp) != am.GetNumAtoms():
            mfp = None
        for p, ops, anc in _edits(am, delta, tol):
            try:
                cs = Chem.MolToSmiles(p)
            except Exception:  # noqa: BLE001
                continue
            sl = float(max(site[i] for i in anc if i < len(site))) if anc else 1.0
            sm = float(max(mfp[i] for i in anc if i < len(mfp))) * len(mfp) / max(float(np.sum(mfp)), 1e-9) if (mfp is not None and anc) else np.nan
            if cs in seen:                                   # the same product from another analog / step: keep the best
                j = seen[cs]; o = rows[j]
                o["scen"] |= scens; o["site"] = max(o["site"], sl); o["sim"] = max(o["sim"], sim)
                if np.isfinite(sm):
                    o["mf"] = np.nanmax([o["mf"], sm])
                continue
            seen[cs] = len(rows)
            rows.append(dict(mol=mol_id, smiles=cs, ops=ops, akey=k, arank=r, sim=sim, atani=tani, site=sl, mf=sm,
                             scen=set(scens), err=(ExactMolWt(p) - qm) / qm * 1e6))
    if not rows:
        return []
    fpv = np.full(len(rows), np.nan)
    if z is not None:
        nb = len(z)
        for i, o in enumerate(rows):
            pk = fpnet2._packed(o["smiles"])
            if pk is not None:
                fpv[i] = float(np.unpackbits(pk)[:nb].astype(np.float32) @ z)
    o = np.argsort(-np.nan_to_num(fpv, nan=-1e9), kind="stable")[:_G["keep"]]
    out = []
    for i in o:
        r = rows[i]
        k14 = _ik14(r["smiles"])                       # the answer's identity: one of its tautomers' InChIKey14
        r.update(fp=fpv[i], key=k14, y=int(k14 in taut), scen=",".join(sorted(r["scen"])))
        out.append(r)
    return out


def _rank(d, w_site, w_sim, use_mf=False):
    g = d.groupby("mol").fp
    zf = (d.fp - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-6)
    site = d.mf.fillna(d.site) if use_mf else d.site
    return zf.fillna(-9) + w_site * np.log(site.clip(lower=1e-3)) + w_sim * np.log(d.sim.clip(lower=1e-3))


def _metrics(d, score, mols):
    d = d.assign(s=score).sort_values(["mol", "s"], ascending=[True, False], kind="stable")
    d["r"] = d.groupby("mol").cumcount() + 1
    a = d[d.y == 1].groupby("mol").r.min().reindex(mols)
    n = len(mols)
    return dict(n=n, reach=float(a.notna().mean()) if n else 0.0, hit1=float((a <= 1).mean()) if n else 0.0,
                hit5=float((a <= 5).mean()) if n else 0.0, hit25=float((a <= 25).mean()) if n else 0.0,
                mrr=float((1 / a).fillna(0).mean()) if n else 0.0), d


def _loss_of_wrong_insert(scores_path):
    """mean MRR lost by a molecule of class 1 / 2 when a wrong structure is put at rank 2 (ranks >= 2 move down)."""
    if not scores_path or not Path(scores_path).is_file():
        return None
    s = pd.read_parquet(scores_path, columns=["qid", "world", "y", "score"])
    s = s.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    s["r"] = s.groupby("qid").cumcount() + 1
    r = s[s.y == 1].groupby(["world", "qid"]).r.min().reset_index()
    loss = np.where((r.r >= 2) & (r.r <= 24), 1 / r.r - 1 / (r.r + 1), np.where(r.r == 25, 1 / 25, 0.0))
    r["loss"] = loss
    w = {"pool": 0.51, "pc": 0.17, "c1": 0.15}
    per = r.groupby("world").loss.mean()
    tot = sum(w.get(k, 0) * v for k, v in per.items()) / max(sum(w.get(k, 0) for k in per.index), 1e-9)
    log(f"loss of a wrong insertion at rank 2 by world {per.round(4).to_dict()} -> weighted {tot:.4f}")
    return float(tot)


def cmd_edit(a):
    import pyarrow.parquet as pq
    from kp_c1 import mol_targets, is_pos
    st = pd.read_parquet(a.set)
    st["molecule_id"] = st.molecule_id.astype(str)
    q = pd.read_parquet(a.queries)
    q["molecule_id"] = q.molecule_id.astype(str)
    q = q[q.molecule_id.isin(set(st.molecule_id))]
    qmass = mol_targets(q)
    peaks = {m: _qpeaks(g) for m, g in q.groupby("molecule_id")}
    pos = {m: bool(np.mean([is_pos(x, y) for x, y in zip(g.adduct, g.ionization_mode)]) >= 0.5) for m, g in q.groupby("molecule_id")}
    h = pd.read_parquet(a.hits)
    h["mol"] = h.mol.astype(str)
    h = h.sort_values(["mol", "rank"])
    hits = {m: list(zip(g.key.astype(str), g.smiles.astype(str), g.sim)) for m, g in h.groupby("mol")}
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    z = {str(k): Z[i] for i, k in enumerate(meta[idc]) if np.isfinite(Z[i]).all()}
    mf = {}
    if a.mf and Path(a.mf).is_file():
        t = pd.read_parquet(a.mf)
        t = t[t.ok.astype(bool)]
        mf = {(str(r.mol), str(r.akey)): np.asarray(r.probs, float) for r in t.itertuples()}
        log(f"ModiFinder probabilities for {len(mf)} (molecule, analog) pairs")
    mols = st.molecule_id.tolist() if not a.limit else st.molecule_id.tolist()[: a.limit]
    log(f"{len(mols)} molecules ({int(st.class3.sum())} class 3); analogs for {sum(m in hits for m in mols)}; logits for {sum(m in z for m in mols)}")
    state = dict(taut={m: set(t.split(";")) for m, t in zip(st.molecule_id, st.taut)}, qmass=qmass, peaks=peaks, pos=pos, hits=hits, z=z, mf=mf, asmi=dict(zip(st.molecule_id, st.smiles)),
                 ppm=a.ppm, n_analogs=a.analogs, keep=a.keep, code=a.code, bits=a.bits)
    rows, t0 = [], time.time()
    with Pool(a.procs, initializer=_edit_init, initargs=(state,)) as p:
        for k, r in enumerate(p.imap_unordered(_edit_task, mols, chunksize=2), 1):
            rows += r
            if k % 250 == 0:
                log(f"edit {k}/{len(mols)} molecules, {len(rows):,} products, {time.time() - t0:.0f} s")
    d = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "edits.parquet", index=False)
    log(f"{len(d):,} products of {d.mol.nunique() if len(d) else 0} molecules -> {out / 'edits.parquet'}")
    if not len(d):
        return
    info = st.set_index("molecule_id")
    d["role"] = d.mol.map(info.role); d["fold"] = d.mol.map(info.fold); d["class3"] = d.mol.map(info.class3)
    print("\n== products per molecule, by step:", d.groupby("ops").size().sort_values(ascending=False).head(15).to_dict())
    grid = [(ws, wm) for ws in (0.0, 0.5, 1.0, 2.0) for wm in (0.0, 0.5, 1.0)]
    res, chosen = [], {}
    for scen in ("C3", "C3h"):
        ds = d[d.scen.str.contains(rf"\b{scen}\b")]
        c3 = info.index[info.class3 & info.index.isin(mols)]
        dev = [m for m in c3 if info.fold[m] != SEALED]
        best = max(grid, key=lambda g: _metrics(ds[ds.mol.isin(dev)], _rank(ds[ds.mol.isin(dev)], *g), dev)[0]["hit1"])
        chosen[scen] = best
        for name, sc in (("fingerprint", _rank(ds, 0, 0)), ("site (ModiFinder-lite)", _rank(ds, 1.0, 0)),
                         (f"chosen {best}", _rank(ds, *best)), ("ModiFinder", _rank(ds, best[0] or 1.0, best[1], True))):
            if name == "ModiFinder" and not mf:
                continue
            for sub, ms in (("class 3", list(c3)), ("class 3 gold", [m for m in c3 if info.role[m] == "gold"]),
                            ("class 3 sealed", [m for m in c3 if info.fold[m] == SEALED]),
                            ("not class 3", [m for m in mols if m in info.index and not info.class3[m]])):
                r, _ = _metrics(ds[ds.mol.isin(ms)], sc[ds.mol.isin(ms)], ms)
                res.append(dict(scenario=scen, ranking=name, molecules=sub, **r))
    R = pd.DataFrame(res)
    print("\n== the answer among the edited structures (reach: generated at all; hit@k by the ranking)")
    print(R.round(3).to_string(index=False))
    R.to_csv(out / "edit_metrics.csv", index=False)

    # the gate: insert the first product at rank 2 when its lead over the second (score units) is large enough
    loss = _loss_of_wrong_insert(a.scores) or 0.03
    print(f"\n== gate (first product at rank 2), board estimate = 0.34 x class-3 gain + 1.95 x class-1/2 cost (v0.19 fit); "
          f"wrong-insertion loss {loss:.4f}")
    for scen in ("C3", "C3h"):
        ds = d[d.scen.str.contains(rf"\b{scen}\b")].copy()
        ds["s"] = _rank(ds, *chosen[scen])
        ds = ds.sort_values(["mol", "s"], ascending=[True, False], kind="stable")
        ds["r"] = ds.groupby("mol").cumcount() + 1
        top = ds[ds.r == 1].set_index("mol")
        sec = ds[ds.r == 2].set_index("mol").s
        top["lead"] = (top.s - sec.reindex(top.index)).fillna(9.0)      # a single product: the largest lead
        top["c3"] = top.index.map(info.class3)
        n3 = int(info.class3[info.index.isin(mols)].sum()); nn = int((~info.class3[info.index.isin(mols)]).sum())
        for thr in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            gt = top[top.lead >= thr]
            p3 = gt[gt.c3]; o3 = gt[~gt.c3]
            cov3 = len(p3) / max(n3, 1); prec = float(p3.y.mean()) if len(p3) else 0.0
            covn = int((o3.y == 0).sum()) / max(nn, 1)         # a right structure for a class-1 / 2 molecule: no cost
            line = f"  {scen:4s} lead >= {thr:3.1f}: class 3 opened {cov3:.3f} precision {prec:.3f} (correct {int(p3.y.sum())}) | others wrongly opened {covn:.3f}"
            for s3 in (0.1, 0.2, 0.3):
                gain = s3 * cov3 * prec * 0.5; cost = (1 - s3) * covn * loss
                line += f" | share {s3}: {0.34 * gain - 1.95 * cost:+.4f}"
            print(line)
    json.dump(dict(chosen={k: list(v) for k, v in chosen.items()}, loss=loss), open(out / "edit_choice.json", "w"), indent=1)


def cmd_mfpairs(a):
    """(query, analog) pairs of the class-3 molecules for ModiFinder: the analog's spectrum of the query's polarity with
    the most peaks, the query's spectrum with the most peaks."""
    import pyarrow.dataset as pads
    from kp_c1 import is_pos
    Chem = _rd()
    from rdkit import DataStructs
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st[st.class3]
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    q = q[q.molecule_id.isin(set(st.molecule_id))]
    h = pd.read_parquet(a.hits); h["mol"] = h.mol.astype(str); h = h[h.mol.isin(set(st.molecule_id))].sort_values(["mol", "rank"])
    asmi = dict(zip(st.molecule_id, st.smiles))
    pick = []
    for m, g in h.groupby("mol"):
        am = Chem.MolFromSmiles(asmi[m]); afp = _fp(am) if am is not None else None
        al, strict = [], []
        for k, s in zip(g.key.astype(str), g.smiles.astype(str)):
            if k == m:
                continue
            x = Chem.MolFromSmiles(s)
            if x is None:
                continue
            t = DataStructs.TanimotoSimilarity(_fp(x), afp) if afp is not None else 0
            al.append((k, s)); strict += [(k, s)] if t < 0.8 else []
        for k, s in dict.fromkeys(al[: a.analogs] + strict[: a.analogs]):
            pick.append((m, k, s))
    asg = pd.read_parquet(Path(a.splits) / "splitk_assignment.parquet", columns=["inchikey14", "metric_key"])
    iks = asg[asg.metric_key.astype(str).isin({k for _, k, _ in pick})]
    key_of = dict(zip(iks.inchikey14.astype(str), iks.metric_key.astype(str)))
    qrows = set(np.load(a.query_rows).tolist()) if a.query_rows else set()
    ds = pads.dataset(a.train)
    cols = ["inchikey14", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    t = ds.to_table(columns=cols, filter=pads.field("inchikey14").isin(list(key_of))).to_pandas()
    t["key"] = t.inchikey14.astype(str).map(key_of)
    t["n"] = t.ms2_mzs.map(len)
    t["pos"] = [is_pos(x, y) for x, y in zip(t.adduct, t.ionization_mode)]
    log(f"{len(pick)} pairs; analog spectra {len(t):,} for {t.key.nunique()} analogs (query rows excluded: {len(qrows) > 0})")
    rows = []
    for m, k, s in pick:
        g = q[q.molecule_id == m]
        qq = g.iloc[int(np.argmax(g.ms2_mzs.map(len)))]
        qp = is_pos(qq.adduct, qq.ionization_mode)
        c = t[(t.key == k) & (t.pos == qp)]
        if not len(c):
            continue
        aa = c.iloc[int(np.argmax(c.n))]
        rows.append(dict(mol=m, akey=k, asmiles=s, a_mz=list(map(float, aa.ms2_mzs)), a_int=list(map(float, aa.ms2_normalized_intensities)),
                         a_prec=float(aa.precursor_mz), a_adduct=str(aa.adduct), q_mz=list(map(float, qq.ms2_mzs)),
                         q_int=list(map(float, qq.ms2_normalized_intensities)), q_prec=float(qq.precursor_mz), q_adduct=str(qq.adduct),
                         pos=bool(qp)))
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    log(f"MFPAIRS {len(rows)} pairs with spectra -> {a.out}")


# ------------------------------------------------------------------------------------------ FRIGID
def cmd_frigid_in(a):
    """a test.parquet of the class-3 molecules in the competition's test schema (columns only are read from --schema),
    and formulas: the answer's (oracle: an upper bound) or none."""
    import pyarrow.parquet as pq
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    if not a.any:                    # FRIGID uses no database: any molecule measures it (--any), class 3 or not
        st = st[st.class3]
    if a.sealed:
        st = st[st.fold == SEALED]
    if a.roles:
        st = st[st.role.isin(a.roles.split(","))]
    st = st.sample(frac=1.0, random_state=0).head(a.n) if a.n else st
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    q = q[q.molecule_id.isin(set(st.molecule_id))].copy()
    names = pq.ParquetFile(a.schema).schema_arrow.names
    q["spectrum_id"] = [f"{m}_{r}" for m, r in zip(q.molecule_id, q.row)]
    for c in names:
        if c not in q:
            q[c] = None
    q[names].to_parquet(Path(a.out) / "test.parquet", index=False)
    st[["molecule_id", "formula"]].to_csv(Path(a.out) / "formulas.tsv", sep="\t", index=False)
    st[["molecule_id", "smiles", "role", "fold", "heavy"]].to_csv(Path(a.out) / "truth.csv", index=False)
    log(f"FRIGID input: {len(st)} molecules {st.role.value_counts().to_dict()}, {len(q)} spectra; schema {names}")


def cmd_frigid_score(a):
    """FRIGID's output against the answers: hits, and how near the misses are (the best Tanimoto of its candidates to the
    answer, whether they keep the formula), its similarity to the predicted fingerprint, and heliosli's gate (first
    candidate: similarity >= 0.7 and <= 30 heavy atoms)."""
    from rdkit import DataStructs
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi26.metric import metric_key
    Chem = _rd()
    tr = pd.read_csv(Path(a.dir) / "truth.csv", dtype={"molecule_id": str})
    smi = dict(zip(tr.molecule_id, tr.smiles))
    rows, errs = [], {}
    for ln in Path(a.preds).read_text().splitlines():
        try:
            r = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if "molecule_id" not in r:
            continue
        m = str(r["molecule_id"])
        if r.get("error"):
            errs[str(r["error"])[:80]] = errs.get(str(r["error"])[:80], 0) + 1
        p = r.get("preds") or []
        am = Chem.MolFromSmiles(str(smi.get(m, "")))
        af, afp = (CalcMolFormula(am), _fp(am)) if am is not None else (None, None)
        ks, tan, fok, val = [], [], [], 0
        for x in p:
            cm = Chem.MolFromSmiles(str(x[0]))
            if cm is None:
                ks.append(None); continue
            val += 1
            ks.append(metric_key(str(x[0])))
            if afp is not None:
                tan.append(DataStructs.TanimotoSimilarity(_fp(cm), afp)); fok.append(CalcMolFormula(cm) == af)
        rk = next((i + 1 for i, k in enumerate(ks) if k == m), None)
        c1 = Chem.MolFromSmiles(str(p[0][0])) if p else None
        rows.append(dict(mol=m, n=len(p), valid=val, rank=rk, sim1=float(p[0][2]) if p and len(p[0]) > 2 else np.nan,
                         heavy1=c1.GetNumHeavyAtoms() if c1 is not None else 99, best_tani=max(tan) if tan else np.nan,
                         tani1=tan[0] if tan else np.nan, formula_kept=float(np.mean(fok)) if fok else np.nan))
    d = pd.DataFrame(rows).merge(tr.rename(columns={"molecule_id": "mol"}), on="mol", how="left")
    if not len(d):
        print("no FRIGID predictions"); return
    hd = pd.read_csv(Path(a.dir) / "formulas.tsv", sep="\t")
    print(f"FRIGID: {len(d)} of {len(hd)} molecules answered; candidates median {int(d.n.median())}, valid {d.valid.sum() / max(d.n.sum(), 1):.3f}; "
          f"errors {errs or 'none'}")
    q = lambda v: np.nanquantile(v, [0.1, 0.5, 0.9]).round(2).tolist() if np.isfinite(v).any() else []
    for name, g in [("all", d)] + list(d.groupby("role")):
        r = g["rank"]; gate = (g.sim1 >= 0.7) & (g.heavy1 <= 30)
        print(f"  {name:6s} n {len(g):3d} | reach {r.notna().mean():.3f} | hit@1 {(r == 1).mean():.3f} | "
              f"answer heavy atoms median {g.heavy.median():.0f} (<= 30: {(g.heavy <= 30).mean():.2f})")
        print(f"         best Tanimoto of the candidates to the answer 10/50/90 % {q(g.best_tani)} (>= 0.7: {(g.best_tani >= 0.7).mean():.2f}); "
              f"first candidate {q(g.tani1)}; candidates with the answer's formula {g.formula_kept.mean():.2f}")
        print(f"         similarity to the predicted fingerprint (first) 10/50/90 % {q(g.sim1)}; heliosli's gate opens {gate.mean():.3f}, "
              f"right when open {(r[gate] == 1).mean() if gate.any() else 0:.3f}")
    d.to_csv(Path(a.dir) / "frigid_scored.csv", index=False)


# ------------------------------------------------------------------------------------------ editing: report, insertion
def _edit_state(a, queries, taut, asmi):
    """what _edit_task needs, from the query spectra, the library hits and the fingerprint logits (cmd_edit's inputs)."""
    from kp_c1 import mol_targets, is_pos
    q = queries
    qmass = mol_targets(q)
    peaks = {m: _qpeaks(g) for m, g in q.groupby("molecule_id")}
    pos = {m: bool(np.mean([is_pos(x, y) for x, y in zip(g.adduct, g.ionization_mode)]) >= 0.5) for m, g in q.groupby("molecule_id")}
    h = pd.read_parquet(a.hits)
    h["mol"] = h.mol.astype(str)
    h = h.sort_values(["mol", "rank"])
    hits = {m: list(zip(g.key.astype(str), g.smiles.astype(str), g.sim)) for m, g in h.groupby("mol")}
    Z = np.load(a.fp_npz)["logits"].astype(np.float32)
    meta = pd.read_csv(a.fp_csv, dtype=str)
    idc = "metric_key" if "metric_key" in meta else "molecule_id"
    z = {str(k): Z[i] for i, k in enumerate(meta[idc]) if np.isfinite(Z[i]).all()}
    return dict(taut=taut, qmass=qmass, peaks=peaks, pos=pos, hits=hits, z=z, mf={}, asmi=asmi, ppm=a.ppm,
                n_analogs=a.analogs, keep=a.keep, code=a.code, bits=a.bits)


def _insert(lst, prods, at, cap=25):
    """prods into lst from position `at` (1-based) down; what stood there moves below them; entries above never move."""
    lst = [x for x in lst if x and x != "C"]
    head = lst[: at - 1]
    return (head + list(prods) + lst[at - 1:])[:cap]


def _rank3_value(r, k, at=3):
    """MRR a molecule gains when its answer is the r-th product and the first k products sit at ranks at..at+k-1."""
    return np.where(r <= k, 1.0 / (at - 1 + r), 0.0)


def _loss_of_insert_below(scores_path, k, at=3):
    """mean MRR lost by a class-1 / 2 molecule when k wrong structures go in at rank `at` (its answer at rank >= at
    moves k places down, or out of the 25)."""
    if not scores_path or not Path(scores_path).is_file():
        return None
    s = pd.read_parquet(scores_path, columns=["qid", "world", "y", "score"])
    s = s.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    s["r"] = s.groupby("qid").cumcount() + 1
    nq = s.groupby("world").qid.nunique()
    r = s[s.y == 1].groupby(["world", "qid"]).r.min().reset_index()
    r["loss"] = np.where((r.r >= at) & (r.r <= 25), 1 / r.r - np.where(r.r + k <= 25, 1 / (r.r + k), 0.0), 0.0)
    per = (r.groupby("world").loss.sum() / nq).dropna()                        # molecules without the answer lose nothing
    w = {"pool": 0.51, "pc": 0.17, "c1": 0.15}
    return float(sum(w.get(x, 0) * v for x, v in per.items()) / max(sum(w.get(x, 0) for x in per.index), 1e-9))


def cmd_edit_report(a):
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    info = st.set_index("molecule_id")
    d = pd.read_parquet(a.edits); d["mol"] = d.mol.astype(str)
    ch = json.load(open(a.choice))["chosen"] if a.choice and Path(a.choice).is_file() else {"C3": [0.5, 0.0], "C3h": [0.5, 0.0]}
    old = ~(info.in_pc | info.in_pool1 | info.in_pool2)          # the definition before the raw pool sources were read
    groups = {"class 3: in no source": info.class3, "old class 3 only: not in PubChem, in a pool source": old & ~info.class3,
              "listed (PubChem or the first pools)": ~old}
    print("== the two counts of class 3")
    print(f"  not in PubChem and not in the deduplicated pools (the earlier definition): {int(old.sum())}")
    print(f"  of them in a raw pool source (COCONUT, ChEBI / LIPID MAPS, PubChemLite): {int((old & ~info.class3).sum())} -> not class 3")
    print(f"  in no source (the set's class3 column now): {int(info.class3.sum())} {info.role[info.class3].value_counts().to_dict()}")
    rows = []
    for scen in ("C3", "C3h"):
        ds = d[d.scen.str.contains(rf"\b{scen}\b")].copy()
        ds["s"] = _rank(ds, *ch.get(scen, [0.5, 0.0]))
        for name, mask in groups.items():
            ms = [m for m in info.index[mask]]
            r, dd = _metrics(ds[ds.mol.isin(ms)], ds.s[ds.mol.isin(ms)], ms)
            ar = dd[dd.y == 1].groupby("mol").r.min().reindex(ms).fillna(1e9).to_numpy()
            rows.append(dict(scenario=scen, molecules=name, **r, **{f"mrr_gain_k{k}": float(_rank3_value(ar, k).mean()) if len(ms) else 0.0
                                                                     for k in (1, 3, 5, 10)}))
    R = pd.DataFrame(rows)
    print("\n== the answer among the edited structures, by group (mrr_gain_kK: MRR per molecule with the first K products at ranks 3..K+2)")
    print(R.round(3).to_string(index=False))
    print("\n== board estimate of the insertion from rank 3 (0.34 x class-3 gain - 1.95 x class-1/2 cost, the v0.19 fit; share = class 3 on the test)")
    c3 = R[(R.molecules == "class 3: in no source") & (R.scenario == "C3h")].iloc[0]
    for k in (1, 3, 5, 10):
        loss = _loss_of_insert_below(a.scores, k)
        line = f"  k = {k:2d}: gain per class-3 molecule {c3[f'mrr_gain_k{k}']:.4f} | loss per listed molecule {loss if loss is not None else float('nan'):.4f}"
        for s3 in (0.1, 0.2, 0.3):
            line += f" | share {s3}: {0.34 * s3 * c3[f'mrr_gain_k{k}'] - 1.95 * (1 - s3) * (loss or 0.0):+.4f}"
        print(line)
    print(f"  (class 3 here: {int(c3.n)} molecules: a wide interval. The loss assumes every inserted structure is wrong.)")
    if a.out:
        R.to_csv(a.out, index=False)


def cmd_edit_insert(a):
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    sub = pd.read_csv(a.sub_in, dtype=str, keep_default_na=False)
    sub["molecule_id"] = sub.molecule_id.astype(str)
    mols = [m for m in sub.molecule_id if m in set(q.molecule_id)]
    state = _edit_state(a, q, {}, {})
    log(f"{len(mols)} molecules of {len(sub)} with spectra; analogs for {sum(m in state['hits'] for m in mols)}; logits for {sum(m in state['z'] for m in mols)}")
    rows, t0 = [], time.time()
    with Pool(a.procs, initializer=_edit_init, initargs=(state,)) as p:
        for k, r in enumerate(p.imap_unordered(_edit_task, mols, chunksize=2), 1):
            rows += r
            if a.minutes and time.time() - t0 > a.minutes * 60:
                log(f"time limit after {k} of {len(mols)} molecules: the rest keep their lists"); p.terminate(); break
    d = pd.DataFrame(rows)
    if not len(d):
        log("no products: the submission is copied unchanged")
        sub.to_csv(a.sub_out, index=False); print("C3EDIT inserted 0 structures in 0 molecules", flush=True); return
    d["s"] = _rank(d, a.w_site, a.w_sim)
    d = d.sort_values(["mol", "s"], ascending=[True, False], kind="stable")
    d["r"] = d.groupby("mol").cumcount() + 1
    s1 = d[d.r == 1].set_index("mol").s
    lead = (s1 - d[d.r == 2].set_index("mol").s.reindex(s1.index)).fillna(9.0)      # a single product: the largest lead
    top = d[d.r <= a.k + 25]                                  # spare ones: some are already listed
    lists = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    todo = sorted({x for m in top.mol.unique() for x in lists.get(m, []) if x != "C"})
    with Pool(a.procs) as p:
        lk = dict(zip(todo, p.map(_ik14, todo, chunksize=200)))
    n_mol = n_ins = 0; out = {}
    for m, g in top.groupby("mol", sort=False):
        if lead.get(m, 9.0) < a.min_lead:
            continue
        have = {lk.get(x) for x in lists.get(m, [])}
        new = []
        for smi, key in zip(g.smiles, g.key):
            if key and key not in have:
                new.append(smi); have.add(key)
            if len(new) == a.k:
                break
        if new:
            out[m] = _insert(lists.get(m, []), [x for x in new if x not in lists.get(m, [])], a.at)
            n_mol += 1; n_ins += len(new)
    res = sub.copy()
    res["smiles"] = [";".join(out[m]) if m in out else s for m, s in zip(sub.molecule_id, sub.smiles)]
    # the contract: same molecules in the same order, 1..25 structures, nothing above rank --at changed
    assert list(res.molecule_id) == list(sub.molecule_id)
    for m, s0, s1 in zip(sub.molecule_id, sub.smiles, res.smiles):
        if m not in out:
            assert s1 == s0, m
            continue
        l0, l1 = [x for x in s0.split(";") if x and x != "C"], s1.split(";")
        assert 1 <= len(l1) <= 25 and len(set(l1)) == len(l1), (m, len(l1))
        assert l1[: min(len(l0), a.at - 1)] == l0[: a.at - 1], m
    res.to_csv(a.sub_out, index=False)
    d[d.r <= 25][["mol", "smiles", "ops", "akey", "sim", "site", "fp", "s", "r"]].to_parquet(Path(a.sub_out).with_suffix(".products.parquet"), index=False)
    log(f"products for {d.mol.nunique()} molecules ({len(d):,}); steps of the first products: {d[d.r == 1].ops.value_counts().head(8).to_dict()}")
    print(f"C3EDIT inserted {n_ins} structures in {n_mol} molecules of {len(sub)} from rank {a.at} (k {a.k}, lead >= {a.min_lead}), {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------ FRIGID oracle
def cmd_oracle_in(a):
    """the class-3 molecules for cluster/c3_oracle.py: the set's own and the --keys training structures (role c3r).
    The decoder gets the answer's formula and the answer's own fingerprint: an upper bound, never a submission."""
    a.set = _extra_targets(a)
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st[st.class3.astype(bool)]
    own, extra = st[st.role != "c3r"], st[st.role == "c3r"]
    if a.n and len(st) > a.n:
        extra = extra.sample(frac=1.0, random_state=0).head(max(a.n - len(own), 0))
    st = pd.concat([own, extra]).sample(frac=1.0, random_state=0)             # mixed order: a stopped run stays representative
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    st[["molecule_id", "formula", "smiles", "role", "heavy"]].to_csv(out, sep="\t", index=False)
    log(f"ORACLE input: {len(st)} molecules {st.role.value_counts().to_dict()}; heavy atoms median {int(st.heavy.median())} "
        f"(<= 30: {(st.heavy <= 30).mean():.2f}) -> {out}")


def cmd_oracle_spectra(a):
    """the spectra of the oracle molecules in the test file's columns, for an encoder: the set's molecules from the K3
    queries, the c3r ones (id c3r_<InChIKey14>) from the training file."""
    import pyarrow.dataset as pads
    tr = pd.read_csv(a.mols, sep="\t", dtype=str)
    ids = set(tr.molecule_id)
    cols = ["precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "instrument_type"]
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    q = q[q.molecule_id.isin(ids)]
    ks = [m[4:] for m in ids if m.startswith("c3r_")]
    ds = pads.dataset(a.train)
    have = [c for c in cols if c in ds.schema.names]
    t = ds.to_table(columns=["inchikey14"] + have, filter=pads.field("inchikey14").isin(ks or ["-"])).to_pandas()   # an empty list has no type
    t["molecule_id"] = "c3r_" + t.inchikey14.astype(str)
    out = pd.concat([q[["molecule_id"] + [c for c in cols if c in q]], t[["molecule_id"] + have]], ignore_index=True)
    for c in cols:
        if c not in out:
            out[c] = None
    out[["molecule_id"] + cols].to_parquet(a.out, index=False)
    pos = out[~out.ionization_mode.astype(str).str.lower().str.startswith("neg")]
    log(f"ORACLE spectra: {len(out)} spectra of {out.molecule_id.nunique()} of {len(ids)} molecules; with a positive spectrum "
        f"{pos.molecule_id.nunique()} -> {a.out}")


def cmd_k3_in(a):
    """K3 molecules of every class for the end-to-end FRIGID test (cluster/c3_e2e.sh), as on Kaggle: the formula given
    to the encoder and the decoder is the pipeline's first candidate's, not the answer's. Per molecule: the list it gets
    offline (kp_scores: the world that holds its answer, else the pool world), that list's first candidate and its
    formula, and the answer's rank in it (0: absent). All of the set's class 3, the rest drawn at random up to --n."""
    import pyarrow.dataset as pads
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    Chem = _rd()
    st = pd.read_parquet(a.set); st["molecule_id"] = st.molecule_id.astype(str)
    st = st[st.role != "c3r"]
    c3, rest = st[st.class3.astype(bool)], st[~st.class3.astype(bool)]
    rest = rest.sample(frac=1.0, random_state=0).head(max(a.n - len(c3), 0)) if a.n else rest
    st = pd.concat([c3, rest]).sample(frac=1.0, random_state=0)
    s = pd.read_parquet(a.scores, columns=["qid", "world", "mol", "key", "y", "score"])
    s["mol"] = s.mol.astype(str)
    s = s[s.mol.isin(set(st.molecule_id))].sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    s["r"] = s.groupby("qid").cumcount() + 1
    pick = {}
    for m, g in s.groupby("mol"):
        ans = g[g.y == 1].sort_values("r")
        w = ans.world.iloc[0] if len(ans) else ("pool" if (g.world == "pool").any() else g.world.iloc[0])
        gw = g[g.world == w]
        pick[m] = dict(world=w, p_rank=int(ans.r.iloc[0]) if len(ans) else 0, top1=str(gw.key.iloc[0]), n_list=len(gw))
    need = {(m, v["top1"]) for m, v in pick.items()}
    c = pads.dataset(a.cands).to_table(columns=["mol", "key", "smiles"], filter=pads.field("mol").isin(list(pick))).to_pandas()
    smi = {(str(m), str(k)): x for m, k, x in zip(c.mol, c.key, c.smiles) if (str(m), str(k)) in need}
    rows = []
    for r in st.itertuples(index=False):
        v = pick.get(r.molecule_id)
        t1 = smi.get((r.molecule_id, v["top1"])) if v else None
        mol = Chem.MolFromSmiles(t1) if t1 else None
        if mol is None:
            continue
        rows.append(dict(molecule_id=r.molecule_id, formula=CalcMolFormula(mol), formula_true=r.formula, smiles=r.smiles, role=r.role,
                         heavy=r.heavy, class3=bool(r.class3), world=v["world"], p_rank=v["p_rank"], top1_smiles=t1))
    d = pd.DataFrame(rows)
    d["formula_ok"] = d.formula == d.formula_true
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, sep="\t", index=False)
    log(f"K3 end-to-end input: {len(d)} of {len(st)} molecules have a pipeline list (class 3: {int(d.class3.sum())}); worlds "
        f"{d.world.value_counts().to_dict()} -> {out}")
    for name, g in [("class 3", d[d.class3]), ("class 1 / 2", d[~d.class3])]:
        if len(g):
            log(f"  {name:11s} n {len(g):3d} | the pipeline's first candidate has the answer's formula {g.formula_ok.mean():.3f} | "
                f"pipeline hit@1 {(g.p_rank == 1).mean():.3f}, hit@2 {((g.p_rank >= 1) & (g.p_rank <= 2)).mean():.3f}, "
                f"answer listed {(g.p_rank > 0).mean():.3f} | <= 30 heavy atoms {(g.heavy <= 30).mean():.2f}")


def _insert_delta(first_right, p, at):
    """MRR change of one molecule when FRIGID's first candidate goes in at rank `at`; p: the answer's rank now (0: absent)."""
    old = 1.0 / p if 0 < p <= 25 else 0.0
    if first_right:
        return 1.0 / (p if 0 < p < at else at) - old
    if p == 0 or p < at:
        return 0.0
    return (1.0 / (p + 1) if p + 1 <= 25 else 0.0) - old


def cmd_oracle_score(a):
    from rdkit import DataStructs
    from casmi26.metric import metric_key
    Chem = _rd()
    tr = pd.read_csv(a.mols, sep="\t", dtype={"molecule_id": str})
    cache = {}

    def mk(s):
        if s not in cache:
            try:
                cache[s] = metric_key(s)
            except Exception:  # noqa: BLE001
                cache[s] = None
        return cache[s]
    truth = {m: (mk(s), _fp(Chem.MolFromSmiles(s))) for m, s in zip(tr.molecule_id, tr.smiles)}
    for f in a.preds:
        rows = []
        for ln in Path(f).read_text().splitlines():
            try:
                r = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            m = str(r.get("molecule_id", ""))
            if m not in truth:
                continue
            tk, tf = truth[m]
            ks, tan = [], []
            for x in r.get("preds") or []:
                cm = Chem.MolFromSmiles(str(x[0]))
                if cm is None:
                    ks.append(None); continue
                ks.append(mk(str(x[0]))); tan.append(DataStructs.TanimotoSimilarity(_fp(cm), tf))
            rk = next((i + 1 for i, k in enumerate(ks) if k is not None and k == tk), None)
            pr = r.get("preds") or []
            c1 = Chem.MolFromSmiles(str(pr[0][0])) if pr else None
            rows.append(dict(mol=m, n=len(ks), rank=rk, best_tani=max(tan) if tan else np.nan, s=r.get("s", np.nan),
                             sim1=float(pr[0][2]) if pr and len(pr[0]) > 2 else np.nan, heavy1=c1.GetNumHeavyAtoms() if c1 is not None else 999,
                             fp_tani=r.get("fp_tani", np.nan), n_gen=r.get("n_gen", np.nan), err=bool(r.get("error")),
                             ceiling=r.get("ceiling_tani", np.nan)))
        d = pd.DataFrame(rows).merge(tr.rename(columns={"molecule_id": "mol"}), on="mol", how="left")
        print(f"\n== {f}: {len(d)} of {len(tr)} molecules answered; errors or no usable spectrum {int(d.err.sum()) if len(d) else 0} "
              f"(they count as misses)")
        if not len(d):
            continue
        if d.ceiling.notna().any():
            print(f"  the truth seen through the model's bits: Tanimoto to the full fingerprint median {np.nanmedian(d.ceiling):.2f} (this input's ceiling)")
        d["size"] = np.where(d.heavy <= 30, "<= 30 heavy atoms", "> 30 heavy atoms")
        for name, g in [("all", d)] + [(f"role {k}", g) for k, g in d.groupby("role")] + list(d.groupby("size")):
            r = g["rank"]
            print(f"  {name:18s} n {len(g):3d} | reach@25 {r.notna().mean():.3f} | hit@1 {(r == 1).mean():.3f} | hit@5 {(r <= 5).mean():.3f} | "
                  f"MRR {(1 / r).fillna(0).mean():.3f} | best Tanimoto to the answer median {np.nanmedian(g.best_tani) if g.best_tani.notna().any() else float('nan'):.2f} "
                  f"(>= 0.7: {(g.best_tani >= 0.7).mean():.2f}) | given fingerprint's Tanimoto to the answer {np.nanmedian(g.fp_tani):.2f} | "
                  f"seconds median {np.nanmedian(g.s):.0f}, attempts median {np.nanmedian(g.n_gen):.0f}")
        for thr in (0.5, 0.6, 0.7, 0.8):          # the notebook's gate: first candidate, similarity to the GIVEN fingerprint, size
            gt = d[(d.sim1 >= thr) & (d.heavy1 <= 30)]
            print(f"  gate sim >= {thr} & <= 30 heavy atoms: opens {len(gt) / max(len(d), 1):.3f} of the molecules, first candidate right "
                  f"{(gt['rank'] == 1).mean() if len(gt) else float('nan'):.3f} ({int((gt['rank'] == 1).sum())} of {len(gt)})")
        if "p_rank" in d:                          # the end-to-end test: against the list the molecule has now
            d["first"] = d["rank"] == 1
            for cname, g in [("class 3", d[d.class3.astype(str) == "True"]), ("class 1 / 2", d[d.class3.astype(str) != "True"])]:
                if not len(g):
                    continue
                print(f"  -- {cname}: n {len(g)} | formula given = the answer's {g.formula_ok.astype(str).eq('True').mean():.3f} | FRIGID first right "
                      f"{g['first'].mean():.3f} | pipeline first right {(g.p_rank == 1).mean():.3f}, answer listed {(g.p_rank > 0).mean():.3f}")
                for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
                    gt = g[(g.sim1 >= thr) & (g.heavy1 <= 30)]
                    if not len(gt):
                        continue
                    dl = [sum(_insert_delta(fr, int(pr), at) for fr, pr in zip(gt["first"], gt.p_rank)) / len(g) for at in (1, 2, 3)]
                    print(f"     gate >= {thr}: opens {len(gt):3d} ({len(gt) / len(g):.3f}) | FRIGID first right {int(gt['first'].sum()):3d} | pipeline first "
                          f"right there {int((gt.p_rank == 1).sum()):3d} | MRR change per molecule of this class, inserted at rank 1 {dl[0]:+.4f}, "
                          f"2 {dl[1]:+.4f}, 3 {dl[2]:+.4f}")
        d.to_csv(Path(f).with_suffix(".scored.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("set")
    for k in ("queries", "splits", "train", "tier", "pool", "pool2", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--pop", default="", help="folder with pc_ik14.npy aligned to the tier"); p.add_argument("--code", default="")
    p.add_argument("--seen", nargs="*", default=[], help="name=labels file of a public training set")
    p.add_argument("--src", nargs="*", default=[], help="name=dir:stem raw pool sources (kp_c1 <stem>_meta.pkl)")
    p.add_argument("--tol", type=float, default=0.003); p.add_argument("--procs", type=int, default=16)
    p = sub.add_parser("np67")
    p.add_argument("--set", required=True); p.add_argument("--file", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--keys", default="", help="extra structures (InChIKey14 per line) taken from --train: role c3r")
    p.add_argument("--train", default="")
    p.add_argument("--tol", type=float, default=0.003); p.add_argument("--procs", type=int, default=16); p.add_argument("--chunk", type=int, default=100000)
    p = sub.add_parser("edit")
    for k in ("set", "queries", "hits", "fp_npz", "fp_csv", "code", "bits", "out"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--scores", default="", help="KP stage-2 kp_scores.parquet: the cost of a wrong insertion")
    p.add_argument("--mf", default=""); p.add_argument("--analogs", type=int, default=5); p.add_argument("--keep", type=int, default=300)
    p.add_argument("--ppm", type=float, default=10.0); p.add_argument("--procs", type=int, default=16); p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("mfpairs")
    for k in ("set", "queries", "hits", "splits", "train", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--query-rows", default=""); p.add_argument("--analogs", type=int, default=3)
    p = sub.add_parser("frigid-in")
    for k in ("set", "queries", "schema", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--n", type=int, default=40); p.add_argument("--roles", default="")
    p.add_argument("--any", action="store_true"); p.add_argument("--sealed", action="store_true")
    p = sub.add_parser("frigid-score"); p.add_argument("--dir", required=True); p.add_argument("--preds", required=True)
    p = sub.add_parser("edit-report")
    p.add_argument("--set", required=True); p.add_argument("--edits", required=True); p.add_argument("--choice", default="")
    p.add_argument("--scores", default="", help="KP stage-2 kp_scores.parquet: where the listed answers stand"); p.add_argument("--out", default="")
    p = sub.add_parser("edit-insert")
    for k in ("queries", "hits", "fp_npz", "fp_csv", "code", "bits", "sub_in", "sub_out"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--k", type=int, default=5, help="products inserted per molecule"); p.add_argument("--at", type=int, default=3, help="first rank they take")
    p.add_argument("--w-site", type=float, default=0.5); p.add_argument("--w-sim", type=float, default=0.0)
    p.add_argument("--min-lead", type=float, default=-1e9, help="only molecules whose first product leads the second by this much")
    p.add_argument("--analogs", type=int, default=5); p.add_argument("--keep", type=int, default=300); p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--procs", type=int, default=4); p.add_argument("--minutes", type=float, default=0.0)
    p = sub.add_parser("oracle-in")
    p.add_argument("--set", required=True); p.add_argument("--keys", default=""); p.add_argument("--train", default="")
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=0); p.add_argument("--procs", type=int, default=16)
    p = sub.add_parser("np67-rank")
    p.add_argument("--set", required=True); p.add_argument("--file", nargs="+", required=True); p.add_argument("--out", required=True)
    for k in ("fp_npz", "fp_csv", "code", "bits"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--n", type=int, default=1200); p.add_argument("--tol", type=float, default=0.003)
    p.add_argument("--procs", type=int, default=16); p.add_argument("--chunk", type=int, default=100000)
    p = sub.add_parser("np67-index")
    p.add_argument("--file", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--min-mass", type=float, default=60.0); p.add_argument("--max-mass", type=float, default=2000.0)
    p.add_argument("--bin", type=float, default=10.0); p.add_argument("--group", type=int, default=50000)
    p.add_argument("--procs", type=int, default=16); p.add_argument("--chunk", type=int, default=50000)
    p = sub.add_parser("np67-insert")
    for k in ("index", "fp_npz", "fp_csv", "code", "bits", "sub_in", "sub_out"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--train", default="", help="train.parquet: its structures are never inserted (the test's are not among them)")
    p.add_argument("--k", type=int, default=1); p.add_argument("--at", type=int, default=3); p.add_argument("--tol", type=float, default=0.003)
    p.add_argument("--max-cands", type=int, default=20000, help="molecules with more same-formula structures are left alone")
    p.add_argument("--max-n", type=int, default=0, help="gate: insert only where the library has at most this many (0: no gate)")
    p.add_argument("--min-lead", type=float, default=-1e9, help="gate: the first structure's score lead over the second")
    p.add_argument("--part", type=int, default=500); p.add_argument("--procs", type=int, default=4); p.add_argument("--minutes", type=float, default=0.0)
    p = sub.add_parser("bart-corpus")
    for k in ("set", "index", "train", "fp_npz", "fp_csv", "code", "bits", "out"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--keys", default="", help="more held-out structures (InChIKey14 per line): src/casmi26/c3r_keys.txt")
    p.add_argument("--n", type=int, default=12_000_000, help="structures taken from the library's index")
    p.add_argument("--pool", nargs="*", default=[], help="name=parquet with a smiles column: the candidate pools' structures, all taken")
    p.add_argument("--match-mass", type=int, default=1, help="1: the library's sample follows the training structures' masses")
    p.add_argument("--max-heavy", type=int, default=60); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=250_000); p.add_argument("--chunk", type=int, default=2000); p.add_argument("--procs", type=int, default=16)
    p = sub.add_parser("bart-noise")
    p.add_argument("--set", required=True); p.add_argument("--fp-npz", required=True); p.add_argument("--fp-csv", required=True)
    p.add_argument("--code", required=True); p.add_argument("--bits", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("bart-score")
    p.add_argument("--gen", nargs="+", required=True, help="prefixes of c3_bart.py gen (PREFIX.parquet, PREFIX.mols.parquet), one per checkpoint")
    for k in ("set", "noise", "code", "bits", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--ppm", type=float, default=10.0); p.add_argument("--procs", type=int, default=8)
    p.add_argument("--fp-csv", default="", help="the fingerprint model's queries.csv (rank = the answer's rank in its PubChem window): "
                   "splits the other molecules into those its retrieval finds in the first 25 and those it misses")
    p.add_argument("--c3-share", type=float, default=0.44, help="share of the board's molecules with no answer in the list (0.500 base: about 0.44)")
    p = sub.add_parser("k3-in")
    for k in ("set", "scores", "cands", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--n", type=int, default=300)
    p = sub.add_parser("oracle-score"); p.add_argument("--mols", required=True); p.add_argument("--preds", nargs="+", required=True)
    p = sub.add_parser("oracle-spectra")
    for k in ("mols", "queries", "train", "out"):
        p.add_argument("--" + k, required=True)
    a = ap.parse_args()
    {"set": cmd_set, "np67": cmd_np67, "edit": cmd_edit, "mfpairs": cmd_mfpairs, "frigid-in": cmd_frigid_in,
     "frigid-score": cmd_frigid_score, "edit-report": cmd_edit_report, "edit-insert": cmd_edit_insert,
     "oracle-in": cmd_oracle_in, "k3-in": cmd_k3_in, "np67-rank": cmd_np67_rank, "np67-index": cmd_np67_index, "np67-insert": cmd_np67_insert, "bart-corpus": cmd_bart_corpus, "bart-noise": cmd_bart_noise, "bart-score": cmd_bart_score, "oracle-score": cmd_oracle_score, "oracle-spectra": cmd_oracle_spectra}[a.cmd](a)


if __name__ == "__main__":
    main()
