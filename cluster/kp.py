"""KP: the one pipeline (generators -> features -> one XGBoost ranker), the same code offline and on Kaggle.

Nothing here reads a notebook's stage lists. A molecule's candidates come from two structure tables by mass
(10 ppm around the neutral mass its precursor and adduct give): the pool (train structures and COCONUT, with
stored fingerprints) and the PubChem tier (all of PubChem). Generators: every pool structure in the window, and
the first --topn PubChem structures by each retrieval score (the fingerprint model's, each two-tower model's).
Features for every candidate of the union: those scores, where the candidate comes from, the mass error, simple
chemistry, the spectral library (its own reference spectra, and how much it resembles the best analog hits), and
the scorer kit's model. cluster/kp_rank.py builds the worlds (answer in the pool / in PubChem only / with
reference spectra) and trains the ranker.

  queries   the query molecules' spectra (split K3), test-like                       -> queries.parquet
  stagea    candidates of every query, retrieval scores, keys, chemistry           -> cands.parquet
  library   spectral library search and analog features for those candidates      -> lib.parquet
  scorer    the scorer kit's model (sanpier casmi_spectrum_model_v1) on them        -> scorer.parquet
Run inside the notebook environment (torch, rdkit) with PYTHONPATH=<repo>/src; see cluster/kp1.sh.
"""
from __future__ import annotations

import argparse
import shutil
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tt  # noqa: E402  (our two-tower model: peaks, bits, load, molecule_scores)

QCOLS = ["precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "collision_energy_ev"]
LIBS = {"gold": "enveda-np-examples", "silver": "enveda-180"}
_W: dict = {}


def log(*a):
    print(f"[kp {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _smiles_col(names):
    return "normalized_smiles" if "normalized_smiles" in names else "smiles"


def query_libs(splits):
    """inchikey14 -> (metric key, the library its query spectra come from), and the eval table."""
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv")
    ql = ev["query_lib"] if "query_lib" in ev else pd.Series([None] * len(ev))
    return {str(ik): (mk, q if isinstance(q, str) else LIBS.get(role))
            for ik, mk, role, q in zip(ev.inchikey14, ev.metric_key, ev.role, ql)}, ev


def polarity(adduct, mode):
    a = str(adduct).strip()
    if a.endswith("+"):
        return 1
    if a.endswith("-"):
        return 0
    return 0 if str(mode).lower().startswith("n") else 1


# ------------------------------------------------------------------------------------------ queries
def queries(a):
    import pyarrow.parquet as pq
    ql, ev = query_libs(a.splits)
    pf = pq.ParquetFile(a.train)
    names = pf.schema_arrow.names
    sc = _smiles_col(names)
    cols = ["inchikey14", "ingest_lib", sc] + [c for c in QCOLS if c in names]
    parts, start = [], 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols).to_pandas()
        t["row"] = np.arange(start, start + len(t))
        start += len(t)
        ik = t.inchikey14.astype(str)
        t = t[ik.isin(ql.keys()).to_numpy()]
        if len(t):
            keep = [ql[i][1] == str(lib) for i, lib in zip(t.inchikey14.astype(str), t.ingest_lib.astype(str))]
            t = t[keep].copy()
            t["molecule_id"] = [ql[str(i)][0] for i in t.inchikey14]
            parts.append(t)
    d = pd.concat(parts, ignore_index=True).rename(columns={sc: "smiles"})
    for c in QCOLS:
        if c not in d:
            d[c] = None
    for c in ("adduct", "ionization_mode", "ingest_lib", "inchikey14", "smiles"):
        d[c] = d[c].astype(str)
    np.save(str(a.out) + ".rows.npy", d["row"].to_numpy(np.int64))       # every query spectrum: never in the library
    d["h"] = [zlib.crc32(f"{m}:{r}".encode()) for m, r in zip(d.molecule_id, d.row)]
    d = d.sort_values(["molecule_id", "h"]).groupby("molecule_id").head(a.max_spectra).drop(columns="h")
    info = ev.drop_duplicates("metric_key").set_index("metric_key")
    d["role"] = d.molecule_id.map(info["role"])
    d["fold"] = d.molecule_id.map(info["fold"]).astype(int)
    d.to_parquet(a.out, index=False)
    log(f"QUERIES {d.molecule_id.nunique()} molecules, {len(d)} spectra, by role {d.drop_duplicates('molecule_id').role.value_counts().to_dict()} -> {a.out}")


def neutral_masses(q, chem):
    """One neutral mass per molecule: the median over its spectra with a known adduct (else [M+H]+ / [M-H]-)."""
    m = chem.neutral_mass(q.precursor_mz.to_numpy(np.float64), q.adduct.to_numpy(object))
    guess = np.array([p - 1.007276 if polarity(ad, mo) else p + 1.007276
                      for p, ad, mo in zip(q.precursor_mz, q.adduct, q.ionization_mode)])
    unknown = ~np.isfinite(m)
    m = np.where(unknown, guess, m)
    t = pd.DataFrame({"mol": q.molecule_id.to_numpy(), "m": m, "u": unknown})
    known = t[~t.u].groupby("mol").m.median()
    anyv = t.groupby("mol").m.median()
    out = anyv.copy()
    out.loc[known.index] = known
    return out.to_dict(), int((~anyv.index.isin(known.index)).sum())


# ------------------------------------------------------------------------------------------ stage A
def _wa_task(t):
    from casmi26 import fpnet2
    mol, mass, z, ans_iks, ans_smi, ppm, pc_cap, seed, hits = t
    W = _W
    lo, hi = mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)
    a, b = int(np.searchsorted(W["pmass"], lo)), int(np.searchsorted(W["pmass"], hi, "right"))
    pids = np.arange(a, b)
    smi = [str(s) for s in W["psmi"][pids]]
    cm = W["pmass"][pids].tolist()
    fpk = [np.asarray(W["pfp"][p]) for p in pids]
    src = [1] * len(pids)                       # 1 pool, 2 PubChem, 0 the answer added by hand (offline only)
    train = W["ptrain"][pids].tolist()
    if "p2mass" in W:                           # the second pool (COCONUT + ChEBI / LIPID MAPS + PubChemLite): all of the window
        a2, b2 = int(np.searchsorted(W["p2mass"], lo)), int(np.searchsorted(W["p2mass"], hi, "right"))
        for i in range(a2, b2):
            s = str(W["p2smi"][i]); p = fpnet2._packed(s)
            if p is None:
                continue
            smi.append(s); cm.append(float(W["p2mass"][i])); fpk.append(p); src.append(3); train.append(False)
    n_pool = len(smi)
    ta, tb = W["tier"].window(mass, ppm)
    idx = np.arange(ta, tb)
    pcw = len(idx)
    # the PubChem shortlist as the 0.492 PubChem channel builds it: pass 1 scores the WHOLE window with the fingerprint
    # model on the ECFP4 block alone, its first --pc-pass1 go on; the --pc-pop most documented structures always do
    doc = _doc if "docarr" in W else None
    e1 = np.full(pcw, np.nan, np.float32)
    keep = np.zeros(pcw, bool)
    if z is not None and pcw:
        z4 = _z4(z)
        sc = np.full(pcw, -np.inf, np.float32)
        gen, Chem = W["ecfp4"], fpnet2._G["Chem"]
        for c0 in range(0, pcw, 4096):
            blk = np.zeros((min(4096, pcw - c0), 4096), np.uint8); okb = np.zeros(len(blk), bool)
            for j in range(len(blk)):
                m = Chem.MolFromSmiles(W["tier"].smiles(int(idx[c0 + j])))
                if m is not None:
                    blk[j] = gen.GetFingerprintAsNumPy(m); okb[j] = True
            v = blk @ z4
            sc[c0:c0 + len(blk)] = np.where(okb, v, -np.inf)
        good = np.isfinite(sc)
        rk = np.empty(pcw); rk[np.argsort(-sc, kind="stable")] = np.arange(1, pcw + 1)
        e1 = np.where(good, rk, np.nan).astype(np.float32)
        keep |= good & (rk <= W["pass1"])
    elif pcw:                                   # no fingerprint logits: a random part of the window
        keep[np.random.default_rng(seed).choice(pcw, min(pc_cap, pcw), replace=False)] = True
    pop200 = np.zeros(pcw, bool)
    if doc is not None and pcw and W["popn"] > 0:
        dv = doc(slice(ta, tb))
        o = np.argsort(-dv, kind="stable")[:W["popn"]]
        pop200[o] = True
        keep |= pop200
    sel = np.flatnonzero(keep)
    idx, e1, pop200 = idx[sel], e1[sel], pop200[sel]
    rows = [-1] * n_pool                        # the PubChem tier row (the popularity arrays are aligned to it)
    pcr_e1, flag200 = [np.nan] * n_pool, [False] * n_pool
    for i, r_e1, f2 in zip(idx, e1, pop200):
        s = W["tier"].smiles(int(i))
        p = fpnet2._packed(s)
        if p is None:
            continue
        smi.append(s); cm.append(float(W["tier"].mass[i])); fpk.append(p); src.append(2); train.append(False); rows.append(int(i))
        pcr_e1.append(float(r_e1)); flag200.append(bool(f2))
    if ans_smi:
        p = fpnet2._packed(ans_smi)
        if p is not None:
            smi.append(ans_smi); cm.append(float("nan")); fpk.append(p); src.append(0); train.append(False); rows.append(-1)
            pcr_e1.append(np.nan); flag200.append(False)
    n = len(smi)
    src = np.array(src, np.int8)
    if z is not None and n:
        nb = len(z)
        fp = np.unpackbits(np.stack(fpk), axis=1)[:, :nb].astype(np.float32) @ z
    else:
        fp = np.full(n, np.nan, np.float32)
    bits = np.zeros((n, tt.NBITS // 8), np.uint8)
    ok = np.zeros(n, bool)
    for j, s in enumerate(smi):
        r = tt._bits(s)
        if r is not None:
            bits[j], ok[j] = r, True
    ans = np.zeros(n, bool)
    if ans_iks:
        for j in np.flatnonzero(src == 2):
            ans[j] = fpnet2._ik14(smi[j]) in ans_iks
    ana = np.full(n, np.nan, np.float32)        # the analog generator: resemblance to the best library hits
    if hits is not None and n:
        hs, sims = hits
        hb = np.zeros((len(hs), tt.NBITS // 8), np.uint8)
        for j, s in enumerate(hs):
            if s not in W["hb"]:
                W["hb"][s] = tt._bits(s)
            if W["hb"][s] is not None:
                hb[j] = W["hb"][s]
        A = np.unpackbits(bits, axis=1).astype(np.float32); H = np.unpackbits(hb, axis=1).astype(np.float32)
        inter = A @ H.T
        T = inter / np.maximum(A.sum(1)[:, None] + H.sum(1)[None, :] - inter, 1.0)
        ana = (T * np.asarray(sims, np.float32)[None, :]).max(1).astype(np.float32)
        ana[~ok] = np.nan
    rows = np.array(rows, np.int64)
    pop = {}
    for name, arr in W.get("pop", {}).items():
        v = np.full(n, np.nan, np.float32)
        k = rows >= 0
        v[k] = np.asarray(arr[rows[k]], np.float32)
        pop[name] = v
    if doc is not None:                         # the 0.492 channel's documentation score: ln SIDs + ln PMIDs + 0.5 ln synonyms
        v = np.full(n, np.nan, np.float32); k = rows >= 0
        v[k] = doc(rows[k])
        pop["doc"] = v
    return dict(mol=mol, smiles=smi, src=src, train=np.array(train, bool), cmass=np.array(cm, np.float64),
                fp=fp.astype(np.float32), bits=bits, ok=ok, ans=ans, pc_window=pcw, pool_window=n_pool, ana=ana, pop=pop,
                pcr_fpe=np.array(pcr_e1, np.float32), pop200=np.array(flag200, bool))


def tier_check(tier, n=400, seed=0):
    """Share of random tier rows whose stored mass matches RDKit's exact mass of their SMILES (within 0.01 Da).
    The popularity dataset's own copy of the tier stores masses that do not belong to the SMILES of the same rows
    (kp-v4: the answer was in its PubChem window for 1 % of molecules instead of 86-98 %); Ahmed's copy matches."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    rows = np.random.default_rng(seed).integers(0, len(tier.mass), n)
    ok = tot = 0
    for i in rows:
        m = Chem.MolFromSmiles(tier.smiles(int(i)))
        if m is None:
            continue
        tot += 1
        ok += abs(ExactMolWt(m) - float(tier.mass[i])) < 0.01
    return ok / max(tot, 1)


def _doc(ix):
    """The 0.492 PubChem channel's documentation score of tier rows (a slice or an index array)."""
    ls, lp, syn = _W["docarr"]
    return (np.asarray(ls[ix], np.float32) + np.asarray(lp[ix], np.float32) + 0.5 * np.asarray(syn[ix], np.float32)).astype(np.float32)


def _z4(z):
    """The fingerprint model's weights on the ECFP4 block (raw bits 0-4095), as a 4096 vector: pass 1's score."""
    bits = _W["fpbits"]; sel = bits < 4096
    v = np.zeros(4096, np.float32); v[bits[sel]] = np.asarray(z, np.float32)[sel]
    return v


def _np_model():
    """RDKit's natural-product-likeness scorer (Contrib/NP_Score), or None where the wheel does not ship it."""
    if "np" not in _W:
        try:
            import os
            from rdkit.Chem import RDConfig
            sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
            import npscorer
            _W["np"] = (npscorer, npscorer.readNPModel())
        except Exception:  # noqa: BLE001
            _W["np"] = None
    return _W["np"]


def _desc(s):
    """metric key and cheap chemistry of one SMILES."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors as D
    from casmi26.metric import metric_key
    k = metric_key(s)
    m = Chem.MolFromSmiles(s) if k else None
    if m is None:
        return None
    c = {}
    for at in m.GetAtoms():
        c[at.GetSymbol()] = c.get(at.GetSymbol(), 0) + 1
    hal = sum(c.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    return (k, D.CalcMolFormula(m), m.GetNumHeavyAtoms(), c.get("C", 0), c.get("N", 0), c.get("O", 0), c.get("S", 0),
            c.get("P", 0), hal, D.CalcNumRings(m), D.CalcNumAromaticRings(m), float(D.CalcFractionCSP3(m)),
            len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            D.CalcNumRotatableBonds(m), float(Crippen.MolLogP(m)), float(D.CalcTPSA(m)), D.CalcNumHBD(m), D.CalcNumHBA(m),
            Chem.GetFormalCharge(m), float(Descriptors.ExactMolWt(m)), _np_score(m))


def _np_score(m):
    npm = _np_model()
    if npm is None:
        return float("nan")
    try:
        return float(npm[0].scoreMol(m, npm[1]))
    except Exception:  # noqa: BLE001
        return float("nan")


DESC = ["key", "formula", "n_heavy", "n_C", "n_N", "n_O", "n_S", "n_P", "n_hal", "rings", "arom_rings", "fsp3", "stereo",
        "rot", "logp", "tpsa", "hbd", "hba", "charge", "exact_mass", "np_score"]


def stagea(a):
    import torch
    from casmi26 import fpnet2
    sys.path.insert(0, str(Path(a.code).resolve()))
    from casmi import chem
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(a.queries)
    q["molecule_id"] = q.molecule_id.astype(str)
    mols = list(dict.fromkeys(q.molecule_id))
    if a.limit:
        mols = mols[:a.limit]
    mass_of, n_unknown = neutral_masses(q, chem)
    log(f"{len(mols)} molecules; no known adduct for {n_unknown} (mass guessed from the polarity)")
    zrow, Z = {}, None
    if a.fp_npz:
        Z = np.load(a.fp_npz)["logits"].astype(np.float32)
        meta = pd.read_csv(a.fp_csv)
        idc = "metric_key" if "metric_key" in meta else "molecule_id"
        zrow = {str(k): i for i, k in enumerate(meta[idc]) if np.isfinite(Z[i]).all()}
        log(f"fingerprint logits for {sum(m in zrow for m in mols)} of {len(mols)} molecules ({Z.shape[1]} bits)")
    offline = "smiles" in q.columns and not a.no_truth
    ans_smi = dict(zip(q.molecule_id, q.smiles)) if offline else {}
    ans_iks = q.groupby("molecule_id").inchikey14.agg(lambda s: frozenset(map(str, s))).to_dict() if offline else {}
    pool = Path(a.pool)
    pm = pd.read_parquet(pool / "pool_meta.parquet")
    ptrain = pd.to_numeric(pm.train_sid, errors="coerce").fillna(-1).to_numpy() >= 0
    log(f"pool {len(pm)} structures; columns {list(pm.columns)}; train structures {ptrain.mean():.3f}"
        + (f"; src {pm.src.value_counts().to_dict()}" if "src" in pm else ""))
    fpnet2._fp_worker_init(a.code, a.pc, pool / "fp_bits.npy")
    agree = tier_check(fpnet2._G["tier"])
    log(f"PubChem tier {a.pc}: stored mass = the SMILES' exact mass for {agree:.1%} of 400 random rows")
    if agree < 0.9:
        raise SystemExit(f"THE PUBCHEM TIER {a.pc} STORES MASSES THAT DO NOT MATCH ITS SMILES ({agree:.1%}): use Ahmed's casmi26-pubchem-tier")
    _W.update(tier=fpnet2._G["tier"], pmass=pm.mass.to_numpy(np.float64), psmi=pm.smiles.to_numpy(object),
              ptrain=ptrain, pfp=np.load(pool / "pool_fp.npy", mmap_mode="r"), hb={}, pop={})
    if a.pop:                                    # every array of the popularity dataset that is aligned to the tier
        nt = len(_W["tier"].mass)
        for f in sorted(Path(a.pop).glob("pc_*.npy")):
            try:
                arr = np.load(f, mmap_mode="r")
            except Exception:  # noqa: BLE001
                continue
            if arr.ndim == 1 and len(arr) == nt and arr.dtype.kind in "fiub":
                _W["pop"][f.stem[3:]] = arr
        log(f"popularity arrays aligned to the tier ({nt} rows): {sorted(_W['pop'])} from {a.pop}")
        need = [x for x in a.pop_need.split(",") if x]
        miss = [x for x in need if x not in _W["pop"]]
        if miss:                                 # a copy without them gives other features than the rankers were trained on
            raise SystemExit(f"POPULARITY COPY {a.pop} LACKS {miss} (needed: {need})")
        ikf = Path(a.pop) / "pc_ik14.npy"           # are the popularity rows the tier's rows? (InChIKey14 of 300 random rows)
        if ikf.is_file():
            ik = np.load(ikf, mmap_mode="r")
            if ik.dtype.kind in "SU" and len(ik) == nt:
                from rdkit import Chem
                rows = np.random.default_rng(1).integers(0, nt, 300); ok = tot = 0
                for i in rows:
                    m = Chem.MolFromSmiles(_W["tier"].smiles(int(i)))
                    if m is None:
                        continue
                    v = ik[i]; v = v.decode() if isinstance(v, bytes) else str(v)
                    tot += 1; ok += Chem.MolToInchiKey(m)[:14] == v[:14]
                share = ok / max(tot, 1)
                log(f"popularity rows = tier rows: InChIKey14 agrees for {share:.1%} of 300 random rows")
                if share < 0.6:                    # misaligned rows agree ~0 %; tautomer-canonical keys can differ a little
                    raise SystemExit(f"POPULARITY ARRAYS {a.pop} ARE NOT ALIGNED TO THE TIER {a.pc} ({share:.1%})")
            else:
                log(f"pc_ik14.npy is {ik.dtype}, {len(ik)} rows: alignment not checked")
        if all(k in _W["pop"] for k in ("lsid", "lpmid", "lsynonyms")):
            _W["docarr"] = (_W["pop"]["lsid"], _W["pop"]["lpmid"], _W["pop"]["lsynonyms"])
    if a.pc_pop > 0 and "docarr" not in _W:
        raise SystemExit("--pc-pop needs the popularity arrays pc_lsid, pc_lpmid, pc_lsynonyms (--pop)")
    from rdkit.Chem import rdFingerprintGenerator
    _W.update(fpbits=np.asarray(fpnet2._G["bits"]), ecfp4=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
              pass1=a.pc_pass1, popn=a.pc_pop)
    if a.pool2:
        p2 = pd.read_parquet(a.pool2, columns=["smiles", "mass"])
        _W.update(p2mass=p2.mass.to_numpy(np.float64), p2smi=p2.smiles.to_numpy(object))
        log(f"second pool {len(p2):,} structures ({a.pool2}), first {a.pool2_cap} per molecule by the fingerprint model")
    log(f"PubChem shortlist: whole window by the ECFP4 pass, first {a.pc_pass1}, plus the {a.pc_pop} most documented; "
        f"then the first {a.topn} per generator")
    hits_of = {}
    if a.hits:
        h = pd.read_parquet(a.hits)
        hits_of = {m: (g.smiles.tolist(), g.sim.to_numpy(np.float32)) for m, g in h.groupby("mol")}
        log(f"library hits for {len(hits_of)} molecules (the analog generator)")
    del pm
    workers = Pool(a.procs)                      # forked before CUDA is touched
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tts = []
    for spec in filter(None, a.tt.split(",")):
        name, ck = spec.split("=", 1)
        if Path(ck).is_file():
            tts.append((name, tt.load(ck, dev)))
        else:
            log(f"two-tower model {name}: {ck} is missing, skipped")
    log(f"two-tower models: {[n for n, _ in tts]} on {dev}")
    spec_of = {m: tt.spectra_arrays(g) for m, g in q[q.molecule_id.isin(mols)].groupby("molecule_id")}
    parts = Path(str(out) + ".parts"); parts.mkdir(exist_ok=True)          # finished molecules survive a time-out
    done = set()
    for f in sorted(parts.glob("done-*.json")):
        done |= set(json.loads(f.read_text()))
    if done:
        log(f"{len(done)} molecules already done in {parts}")
    tasks = [(m, float(mass_of[m]), Z[zrow[m]] if m in zrow else None, ans_iks.get(m), ans_smi.get(m), a.ppm, a.pc_cap,
              zlib.crc32(m.encode()), hits_of.get(m)) for m in mols if m not in done]
    gens = [("fp", "fp_score")] + [(f"{n}_cos", f"{n}_cos") for n, _ in tts] + ([("ana", "ana_g")] if hits_of else [])
    frames, batch, t0, rows = [], [], time.time(), 0

    def flush():
        nonlocal frames, batch
        if batch:
            tag = f"{int(time.time() * 1000)}"
            pd.concat(frames, ignore_index=True).to_parquet(parts / f"part-{tag}.parquet", index=False)
            (parts / f"done-{tag}.json").write_text(json.dumps(batch))
        frames, batch = [], []
    with workers as p:
        for n, r in enumerate(p.imap_unordered(_wa_task, tasks, chunksize=1), 1):
            k = len(r["smiles"])
            d = pd.DataFrame({"mol": r["mol"], "smiles": r["smiles"], "src": r["src"], "src_train": r["train"],
                              "cmass": r["cmass"], "fp_score": r["fp"], "ans_ik": r["ans"]})
            d["pc_window"], d["pool_window"], d["qmass"] = r["pc_window"], r["pool_window"], mass_of[r["mol"]]
            d["ana_g"] = r["ana"]
            d["pcr_fpe"], d["pc_pop200"] = r["pcr_fpe"], r["pop200"]
            for name, v in r["pop"].items():
                d["pop_" + name] = v
            if k:
                mz, it, prec = spec_of[r["mol"]]
                for name, model in tts:
                    f, c = tt.molecule_scores(model, mz, it, prec, r["bits"], dev)
                    d[f"{name}_fp"] = np.where(r["ok"], f, np.nan).astype(np.float32)
                    d[f"{name}_cos"] = np.where(r["ok"], c, np.nan).astype(np.float32)
            else:
                for name, _ in tts:
                    d[f"{name}_fp"] = d[f"{name}_cos"] = np.float32(np.nan)
            is_pc, is_pool, is_p2 = r["src"] == 2, r["src"] == 1, r["src"] == 3
            keep_pc = r["pop200"] & is_pc                  # the most documented: always shortlisted
            for g, col in gens:                          # each generator: its first --topn PubChem structures
                s = d[col].to_numpy(np.float64)
                v = np.where(is_pc & np.isfinite(s), s, -np.inf)
                rank = np.empty(k); rank[np.argsort(-v, kind="stable")] = np.arange(1, k + 1)
                rank = np.where(np.isfinite(v), rank, np.nan)
                d[f"pcr_{g}"] = rank
                keep_pc |= rank <= a.topn
            fs = np.nan_to_num(d.fp_score.to_numpy(np.float64), nan=-1e9)
            prank = np.empty(k); prank[np.argsort(-np.where(is_pool, fs, -np.inf), kind="stable")] = np.arange(1, k + 1)
            p2rank = np.empty(k); p2rank[np.argsort(-np.where(is_p2, fs, -np.inf), kind="stable")] = np.arange(1, k + 1)
            # a training structure in the window is always a candidate: its library spectra may identify it
            d["gen_pool"] = (is_pool & ((prank <= a.pool_cap) | r["train"])) | (is_p2 & (p2rank <= a.pool2_cap))
            d["gen_pc"] = keep_pc
            frames.append(d[d.gen_pool | d.gen_pc | d.ans_ik | (d.src == 0)])
            batch.append(r["mol"]); rows += len(frames[-1])
            if n % 200 == 0 or n == len(tasks):
                flush()
                log(f"stage A {n}/{len(tasks)} molecules, {rows} rows kept, {time.time() - t0:.0f} s")
    flush()
    d = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("part-*.parquet"))], ignore_index=True)
    d = d[d.mol.isin(set(mols))]
    uniq = d.smiles.drop_duplicates().tolist()
    log(f"keys and chemistry for {len(uniq)} structures")
    with Pool(a.procs) as p:
        res = p.map(_desc, uniq, chunksize=500)
    ds = pd.DataFrame([r for r in res if r is not None], columns=DESC)
    ds["smiles"] = [s for s, r in zip(uniq, res) if r is not None]
    d = d.merge(ds, on="smiles", how="inner")
    d["in_pool"], d["in_pc"], d["added"] = d.src.isin([1, 3]), d.src == 2, d.src == 0
    d["in_pool2"] = d.src == 3                    # report only (never a feature: PubChemLite membership means "documented")
    # one row per (molecule, metric key): the best-scoring drawing stands for the key, flags and ranks are merged
    # (the answer's hand-added drawing never stands for a key that a table holds: on Kaggle it does not exist)
    d = d.sort_values(["mol", "key", "added", "fp_score"], ascending=[True, True, True, False], kind="stable")
    g = d.groupby(["mol", "key"], sort=False)
    flags = g[["in_pool", "in_pool2", "in_pc", "added", "src_train", "gen_pool", "gen_pc", "ans_ik", "pc_pop200"]].max()
    ranks = g[[c for c in d.columns if c.startswith("pcr_")]].min()
    pops = g[[c for c in d.columns if c.startswith("pop_")]].max()
    first = g.head(1).set_index(["mol", "key"]).drop(columns=list(flags.columns) + list(ranks.columns) + list(pops.columns) + ["src"])
    d = pd.concat([first, flags, ranks, pops], axis=1).reset_index()
    d["y"] = (d.key == d.mol).astype(np.int8)
    d["ppm"] = (d.exact_mass - d.qmass) / d.qmass * 1e6
    d.to_parquet(out, index=False)
    shutil.rmtree(parts, ignore_errors=True)          # the finished table holds them all (the parts doubled the space)
    per = d.groupby("mol").size()
    log(f"CANDS {len(d)} rows of {d.mol.nunique()} molecules (median {int(per.median())}, max {int(per.max())}) -> {out}")
    if offline:
        info = q.drop_duplicates("molecule_id").set_index("molecule_id")
        an = d[d.y == 1].set_index("mol")
        t = pd.DataFrame({"role": info.role.reindex(mols)})
        t["in_pool"] = an.in_pool.reindex(mols).fillna(False).to_numpy().astype(bool)
        t["in_pubchem"] = an.in_pc.reindex(mols).fillna(False).to_numpy().astype(bool)
        for gname, _ in gens:
            r = an[f"pcr_{gname}"].reindex(mols).to_numpy()
            for kk in (1, 25, a.topn):
                t[f"{gname}@{kk}"] = r <= kk
        t["any_generator"] = an.gen_pc.reindex(mols).fillna(False).to_numpy().astype(bool)
        t["in_pool2"] = an.in_pool2.reindex(mols).fillna(False).to_numpy().astype(bool)
        t["pc_pass1"] = (an.pcr_fpe.reindex(mols) <= a.pc_pass1).to_numpy()
        t["pc_pop200"] = an.pc_pop200.reindex(mols).fillna(False).to_numpy().astype(bool)
        t["pop200_only"] = t.pc_pop200 & ~t.pc_pass1
        print("\nSTAGE A where the answer is (share of the molecules; PubChem ranks are among the PubChem window only)")
        print(t.groupby("role").mean(numeric_only=True).round(3).assign(molecules=t.groupby("role").size()).to_string())
        pw = d.groupby("mol").pc_window.first()
        print("PubChem window size: median", int(pw.median()), "| 90 %", int(pw.quantile(0.9)), "| max", int(pw.max()),
              f"| over the pass-1 shortlist of {a.pc_pass1}: {int((pw > a.pc_pass1).sum())} molecules")
        print("pc_pass1 = the answer is in the ECFP4 pass's first", a.pc_pass1, "| pop200_only = shortlisted only as one of the",
              a.pc_pop, "most documented (offline the query molecules are well documented: this share flatters the PubChem world)")


# ------------------------------------------------------------------------------------------ library
NB, BIN = 200_000, 0.01


def _vec(mz, it, prec, smear):
    """(direct bins, weights, neutral-loss bins, weights) of one spectrum. Peaks under the precursor; peaks in the
    same or neighbouring 0.01 bins (gap <= 2 bins) are one peak at the strongest bin with their summed intensity, so
    peaks end at least 3 bins apart and a peak matches at most one peak of the other spectrum (similarity <= 1).
    Then the 64 strongest over 1 % of the base peak, weight sqrt(intensity), unit length.
    smear: each peak also in its two neighbour bins (the query side: a tolerance of one bin)."""
    try:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    except (TypeError, ValueError):
        return None
    if mz.ndim != 1 or it.ndim != 1 or len(mz) == 0 or len(mz) != len(it) or not np.isfinite(prec):
        return None
    k = (mz < prec - 1.5) & (mz > 10) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return None
    ub, inv = np.unique(np.floor(mz / BIN).astype(np.int64), return_inverse=True)
    sm = np.bincount(inv, weights=it)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ub) > 2) + 1])
    cid = np.repeat(np.arange(len(starts)), np.diff(np.concatenate([starts, [len(ub)]])))
    o = np.lexsort((-sm, cid))
    top = o[np.concatenate([[True], np.diff(cid[o]) > 0])]
    db, it = ub[top], np.add.reduceat(sm, starts)
    k = it >= 0.01 * it.max()
    db, it = db[k], it[k]
    o = np.argsort(-it, kind="stable")[:64]
    db, w = db[o], np.sqrt(it[o])
    w = (w / np.linalg.norm(w)).astype(np.float32)
    nl = np.floor((prec - (db + 0.5) * BIN) / BIN).astype(np.int64)
    kd, kn = (db > 1) & (db < NB - 1), (nl > 1) & (nl < NB - 1)
    db, wd, nl, wn = db[kd].astype(np.int32), w[kd], nl[kn].astype(np.int32), w[kn]
    if smear:
        db, wd = np.concatenate([db - 1, db, db + 1]), np.tile(wd, 3)
        nl, wn = np.concatenate([nl - 1, nl, nl + 1]), np.tile(wn, 3)
    return db, wd, nl, wn


def _lib_group(g):
    """One row group of train.parquet -> the library spectra in it (never a query spectrum)."""
    import pyarrow.parquet as pq
    L = _W
    pf = pq.ParquetFile(L["train"])
    start = L["starts"][g]
    t = pf.read_row_group(g, columns=["inchikey14", L["sc"], "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                                      "adduct", "ionization_mode"]).to_pandas()
    rows = np.arange(start, start + len(t))
    skip = np.isin(rows, L["qrows"])
    keys, pols, smis, D, N, precs = [], [], [], [], [], []
    for j, (ik, smi, prec, mz, it, ad, mo) in enumerate(zip(t.inchikey14.astype(str), t[L["sc"]], t.precursor_mz,
                                                            t.ms2_mzs, t.ms2_normalized_intensities, t.adduct, t.ionization_mode)):
        if skip[j]:
            continue
        v = _vec(mz, it, float(prec), False)
        if v is None:
            continue
        keys.append(L["key_of"].get(ik, ik)); pols.append(polarity(ad, mo)); smis.append(smi); precs.append(float(prec))
        D.append((v[0], v[1])); N.append((v[2], v[3]))
    return keys, pols, smis, D, N, precs


def _csr_T(parts, cols, n):
    """bins x library-columns matrix (CSR) from per-spectrum (bins, weights)."""
    from scipy import sparse
    b = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
    w = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.float32)
    c = np.repeat(cols, [len(p[0]) for p in parts]) if parts else np.zeros(0, np.int64)
    return sparse.csr_matrix((w, (b, c)), shape=(NB, n), dtype=np.float32)


def _idf_scale(M):
    """In place: each bin's weight times its rarity in the library (log(1 + spectra / spectra holding the bin)), columns
    back to unit length. A fragment or a loss that every spectrum has (water, CO2) then counts for little.
    Returns the rarity per bin, for the query side."""
    df = np.diff(M.indptr)
    idf = np.log1p(M.shape[1] / (1.0 + df)).astype(np.float32)
    M.data *= np.repeat(idf, df)
    norm = np.sqrt(np.bincount(M.indices, weights=M.data.astype(np.float64) ** 2, minlength=M.shape[1])).astype(np.float32)
    norm[norm == 0] = 1.0
    M.data /= norm[M.indices]
    return idf


def _q_csr(vs, which, idf):
    """Query spectra x bins: rarity-weighted, unit length, each peak also in its two neighbour bins (the tolerance)."""
    from scipy import sparse
    rows, bins, ws = [], [], []
    for r, v in enumerate(vs):
        b = v[which].astype(np.int64)
        w = v[which + 1] * idf[b]
        n = float(np.linalg.norm(w))
        w = w / n if n > 0 else w
        bins.append(np.concatenate([b - 1, b, b + 1])); ws.append(np.tile(w, 3)); rows.append(np.full(3 * len(b), r))
    return sparse.csr_matrix((np.concatenate(ws).astype(np.float32), (np.concatenate(rows), np.concatenate(bins))),
                             shape=(len(vs), NB), dtype=np.float32)


def _tani(A, B):
    """Tanimoto of packed bit rows A (n) against B (m)."""
    a = np.unpackbits(A, axis=1).astype(np.float32); b = np.unpackbits(B, axis=1).astype(np.float32)
    inter = a @ b.T
    return inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1.0)


def _lib_task(mol):
    L = _W
    q = L["q"][mol]
    c = L["c"].get(mol)
    best = {}                                             # library structure (code) -> similarity
    for pol in (0, 1):
        vs = [v for v, p, _ in q if p == pol]
        qp = np.array([pr for _, p, pr in q if p == pol], np.float32)
        blk = L["blk"].get(pol)
        if not vs or blk is None:
            continue
        Qd, Qn = _q_csr(vs, 0, blk["idfD"]), _q_csr(vs, 2, blk["idfN"])
        Dm, Nm = (Qd @ blk["D"]).toarray(), (Qn @ blk["N"]).toarray()
        Qd.data[:] = 1.0; Qn.data[:] = 1.0
        Cd, Cn = (Qd @ blk["Db"]).toarray(), (Qn @ blk["Nb"]).toarray()          # matched peaks
        # same precursor: the fragments alone (losses would count the same peaks twice); another precursor (an
        # analog, another adduct): fragments plus neutral losses, as the modified cosine does
        same = np.abs(blk["prec"][None, :] - qp[:, None]) < 0.02
        sim = np.where(same, Dm, Dm + Nm)
        sim[np.where(same, Cd, Cd + Cn) < np.where(same, L["min_match"], L["min_match_analog"])] = 0.0
        M = np.minimum(sim.max(0), 1.0)
        del Dm, Nm, Cd, Cn, sim, same
        s = np.maximum.reduceat(M, blk["starts"])
        top = np.argpartition(-s, min(L["keep"], len(s) - 1))[:L["keep"]]
        for i in np.concatenate([top, blk["pos"][np.isin(blk["codes"], L["cand_codes"].get(mol, []))]]):
            code = int(blk["codes"][i])
            if s[i] > best.get(code, 0.0):
                best[code] = float(s[i])
    own = L["code_of"].get(mol, -1)
    s_own = best.pop(own, 0.0) if own >= 0 else 0.0
    hits = sorted(best.items(), key=lambda kv: -kv[1])[:L["nhits"]]
    hits = [(h, s) for h, s in hits if s > 0]
    res = dict(mol=mol, s_own=s_own, hits=hits, q_top=hits[0][1] if hits else 0.0,
               q_top5=float(np.mean([s for _, s in hits[:5]])) if hits else 0.0, n_hits=len(hits))
    if c is None or not len(c):
        return res, None
    keys, smiles = c
    cb = np.zeros((len(smiles), tt.NBITS // 8), np.uint8)
    for j, s in enumerate(smiles):
        r = tt._bits(s)
        if r is not None:
            cb[j] = r
    f = pd.DataFrame({"mol": mol, "key": keys})
    f["lib_self"] = [best.get(L["code_of"].get(k, -1), 0.0) if k != mol else s_own for k in keys]
    f["lib_is"] = [k in L["code_of"] for k in keys]
    if hits:
        hb = np.stack([L["bits"](h) for h, _ in hits])
        T = _tani(cb, hb)
        sim = np.array([s for _, s in hits], np.float32)
        f["ana1"] = (T * sim).max(1); f["ana3"] = (T * sim ** 3).max(1)
        f["ana_tmax"] = T.max(1); f["ana_t1"] = T[:, 0]
        f["ana_wm"] = (T[:, :10] * sim[:10]).sum(1) / max(float(sim[:10].sum()), 1e-6)
    else:
        for col in ("ana1", "ana3", "ana_tmax", "ana_t1", "ana_wm"):
            f[col] = 0.0
    ab = L["ans_bits"].get(mol)
    f["c1_tani"] = _tani(cb, ab[None])[:, 0] if ab is not None else np.nan      # for the reference-spectra world only
    return res, f


def library(a):
    import pyarrow.parquet as pq
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    cands = pd.read_parquet(a.cands, columns=["mol", "key", "smiles"]) if a.cands else pd.DataFrame(columns=["mol", "key", "smiles"])
    pf = pq.ParquetFile(a.train)
    names = pf.schema_arrow.names
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])])
    key_of = {}
    if a.assignment:
        asg = pd.read_parquet(a.assignment, columns=["inchikey14", "metric_key"])
        key_of = dict(zip(asg.inchikey14.astype(str), asg.metric_key))
    qrows = np.load(a.query_rows) if a.query_rows else np.zeros(0, np.int64)
    _W.update(train=a.train, starts=starts, sc=_smiles_col(names), qrows=qrows, key_of=key_of)
    log(f"library: {starts[-1]} train spectra in {pf.num_row_groups} row groups, {len(qrows)} query spectra left out")
    with Pool(a.procs) as p:
        parts = p.map(_lib_group, range(pf.num_row_groups), chunksize=1)
    keys = np.array([k for r in parts for k in r[0]], object)
    pols = np.array([x for r in parts for x in r[1]], np.int8)
    smis = [s for r in parts for s in r[2]]
    D = [x for r in parts for x in r[3]]; N = [x for r in parts for x in r[4]]
    precs = np.array([x for r in parts for x in r[5]], np.float32)
    del parts
    ukeys, codes = np.unique(keys.astype(str), return_inverse=True)
    code_of = {k: i for i, k in enumerate(ukeys)}
    smi_of = {}
    for cde, s in zip(codes, smis):
        smi_of.setdefault(int(cde), s)
    blk = {}
    for pol in (0, 1):
        idx = np.flatnonzero(pols == pol)
        idx = idx[np.argsort(codes[idx], kind="stable")]
        if not len(idx):
            continue
        cc = codes[idx]
        st = np.concatenate([[0], np.flatnonzero(np.diff(cc)) + 1])
        col = np.arange(len(idx))
        blk[pol] = dict(D=_csr_T([D[i] for i in idx], col, len(idx)), N=_csr_T([N[i] for i in idx], col, len(idx)),
                        starts=st, codes=cc[st], pos=np.arange(len(st)), prec=precs[idx])
        for m in ("D", "N"):
            bm = blk[pol][m].copy(); bm.data[:] = 1.0
            blk[pol][m + "b"] = bm
            blk[pol]["idf" + m] = _idf_scale(blk[pol][m])
        log(f"library polarity {pol}: {len(idx)} spectra of {len(st)} structures")
    del D, N
    qv = {}
    for mol, g in q.groupby("molecule_id"):
        vs = []
        for mz, it, prec, ad, mo in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct, g.ionization_mode):
            v = _vec(mz, it, float(prec), False)
            if v is not None:
                vs.append((v, polarity(ad, mo), float(prec)))
        qv[mol] = vs
    cmap = {m: (g.key.tolist(), g.smiles.tolist()) for m, g in cands.groupby("mol")}
    cand_codes = {m: np.array([code_of[k] for k in ks if k in code_of] + ([code_of[m]] if m in code_of else []), np.int64)
                  for m, (ks, _) in cmap.items()}
    bcache = {}

    def bits(code):
        if code not in bcache:
            r = tt._bits(smi_of[code])
            bcache[code] = r if r is not None else np.zeros(tt.NBITS // 8, np.uint8)
        return bcache[code]
    ans_bits = {}
    if "smiles" in q.columns and not a.no_truth:
        for mol, s in zip(q.molecule_id, q.smiles):
            if mol not in ans_bits:
                ans_bits[mol] = tt._bits(s)
    _W.update(q=qv, c=cmap, blk=blk, code_of=code_of, cand_codes=cand_codes, bits=bits, ans_bits=ans_bits,
              keep=a.keep, nhits=a.hits, min_match=a.min_match, min_match_analog=a.min_match_analog)
    mols = list(qv)
    res, feats, t0 = [], [], time.time()
    with Pool(a.procs) as p:
        for n, (r, f) in enumerate(p.imap_unordered(_lib_task, mols, chunksize=4), 1):
            res.append(r)
            if f is not None:
                feats.append(f)
            if n % 500 == 0 or n == len(mols):
                log(f"library {n}/{len(mols)} molecules, {time.time() - t0:.0f} s")
    R = pd.DataFrame(res)
    if a.hits_out:
        hrows = [(r["mol"], j, smi_of[c], str(ukeys[c]), sv) for r in res for j, (c, sv) in enumerate(r["hits"])]
        pd.DataFrame(hrows, columns=["mol", "rank", "smiles", "key", "sim"]).to_parquet(a.hits_out, index=False)
        log(f"HITS {len(hrows)} rows of {len({h[0] for h in hrows})} molecules -> {a.hits_out}")
    R = R.drop(columns="hits")
    if not feats:
        return
    F = pd.concat(feats, ignore_index=True).merge(R, on="mol", how="left")
    F.to_parquet(a.out, index=False)
    qt = lambda v: "/".join(f"{x:.2f}" for x in np.quantile(v, [0.1, 0.5, 0.9])) if len(v) else "none"
    log(f"LIB {len(F)} rows -> {a.out}; molecules with their own reference spectra (other libraries): "
        f"{int((R.s_own > 0).sum())} of {len(R)}; similarity 10/50/90 %: best analog {qt(R.q_top.to_numpy())}, "
        f"own spectra {qt(R.s_own[R.s_own > 0].to_numpy())}; molecules without any analog hit {int((R.n_hits == 0).sum())}")


# ------------------------------------------------------------------------------------------ scorer kit
def _kit_fp(args):
    smiles, nbits = args
    out = []
    for s in smiles:
        try:
            v = np.asarray(_W["feat"].structure(s, nbits)[-1], np.float32)
        except Exception:  # noqa: BLE001 - the kit raises on structures it cannot read
            v = None
        out.append(v)
    return out


def scorer(a):
    """The scorer kit's model on every candidate (as the 0.487 notebook's neural_scores.py does it)."""
    import importlib.util
    import types
    import torch
    bundle = Path(a.bundle)
    pkg = types.ModuleType("_kit"); pkg.__path__ = [str(bundle)]; sys.modules["_kit"] = pkg
    for name in ("features", "model"):
        spec = importlib.util.spec_from_file_location("_kit." + name, bundle / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    feat, cls = sys.modules["_kit.features"], sys.modules["_kit.model"].SpectrumCandidateModel
    cfg = json.loads(Path(a.config or bundle / "config.json").read_text())
    _W["feat"] = feat
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")               # the kit's tautomer and kekulize messages (inherited by the workers)
    workers = Pool(a.procs)                      # forked before CUDA is touched
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = cls(cfg).to(dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck); model.eval()
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    by = {m: g for m, g in q.groupby("molecule_id")}
    cd = pd.read_parquet(a.cands, columns=["mol", "key", "smiles"])
    groups = [(m, g) for m, g in cd.groupby("mol", sort=False)]
    parts, bad, t0 = [], 0, time.time()
    with workers as p, torch.inference_mode():
        for s0 in range(0, len(groups), 40):
            chunk = groups[s0:s0 + 40]
            uniq = list(dict.fromkeys(s for _, g in chunk for s in g.smiles))
            step = max(1, len(uniq) // (a.procs * 4) + 1)
            fps = [v for r in p.map(_kit_fp, [(uniq[i:i + step], cfg["fp_bits"]) for i in range(0, len(uniq), step)]) for v in r]
            fp_of = dict(zip(uniq, fps))
            for mol, g in chunk:
                o = pd.DataFrame({"mol": mol, "key": g.key.to_numpy()})
                for c in ("sc_cos", "sc_fp", "sc_score", "sc_std"):
                    o[c] = np.nan
                recs = []
                for row in by[mol].itertuples(index=False) if mol in by else []:
                    try:
                        pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg["max_peaks"])
                        if n < cfg["min_peaks"]:
                            continue
                        m, ad = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                        recs.append((pk, n, m, ad))
                    except (ValueError, TypeError):
                        continue
                good = np.array([fp_of[s] is not None for s in g.smiles])
                if not recs or not good.any():
                    bad += 1; parts.append(o); continue
                F = torch.tensor(np.stack([fp_of[s] for s, k in zip(g.smiles, good) if k]), device=dev, dtype=torch.float32)
                M = model.encode_molecules(F)
                x = torch.tensor(np.stack([v[0] for v in recs]), device=dev)
                ln = torch.tensor([v[1] for v in recs], device=dev, dtype=torch.long)
                me = torch.tensor(np.stack([v[2] for v in recs]), device=dev)
                ad = torch.tensor([v[3] for v in recs], device=dev, dtype=torch.long)
                Zs, P = model.encode_spectra(x, ln, me, ad)
                cos = (Zs @ M.T).float().cpu().numpy(); fps_ = (P @ F.T / cfg["fp_bits"]).float().cpu().numpy()
                comb = cos / cfg["temperature"] + cfg["fp_score_weight"] * fps_
                for c, v in (("sc_cos", cos.mean(0)), ("sc_fp", fps_.mean(0)), ("sc_score", comb.mean(0)), ("sc_std", comb.std(0))):
                    col = np.full(len(g), np.nan, np.float32); col[good] = v; o[c] = col
                parts.append(o)
            log(f"scorer {min(s0 + 40, len(groups))}/{len(groups)} molecules, {time.time() - t0:.0f} s")
    r = pd.concat(parts, ignore_index=True)
    r.to_parquet(a.out, index=False)
    log(f"SCORER {len(r)} rows, scored share {float(r.sc_score.notna().mean()):.3f}, molecules without a score {bad} -> {a.out}")


def _frag_task(mol):
    """One molecule: for every candidate, how much of its spectra the candidate's bond-breaking fragments explain
    (the public package's MetFrag-like check: casmi.frag)."""
    frag = _W["frag"]
    peaks, (keys, smiles) = _W["fq"][mol], _W["fc"][mol]
    out = np.zeros((len(smiles), 5), np.float32)
    for j, s in enumerate(smiles):
        try:
            out[j] = frag.frag_features(frag.fragments_for_smiles(s), peaks)
        except Exception:  # noqa: BLE001
            out[j] = np.nan
    f = pd.DataFrame(out, columns=["fr_int", "fr_int_mean", "fr_cnt", "fr_top10", "fr_strict"])
    f.insert(0, "key", keys); f.insert(0, "mol", mol)
    return f


def frag(a):
    sys.path.insert(0, str(Path(a.code).resolve()))
    from casmi import frag as fragmod
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    fq = {}
    for mol, g in q.groupby("molecule_id"):
        pk = []
        for mz, it, prec, ad in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct):
            mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
            k = (mz < float(prec) + 0.5) & (it > 0)
            mz, it = mz[k], it[k]
            if len(mz):
                o = np.argsort(-it)[:64]
                pk.append((mz[o], it[o] / it[o].max(), str(ad)))
        fq[mol] = pk
    cd = pd.read_parquet(a.cands)
    # only candidates that some retrieval score puts among a molecule's first --top (the same rule on Kaggle)
    sc = [c for c in cd.columns if c in ("fp_score", "ana_g") or (c.endswith("_cos") and not c.startswith("pcr_"))]
    best = pd.concat([cd.groupby("mol")[c].rank(ascending=False, method="min") for c in sc], axis=1).min(axis=1)
    n0 = len(cd)
    cd = cd[best <= a.top][["mol", "key", "smiles"]]
    log(f"fragment check for {len(cd)} of {n0} candidates (first {a.top} by any of {sc})")
    fc = {m: (g.key.tolist(), g.smiles.tolist()) for m, g in cd.groupby("mol") if m in fq}
    fragmod.frag_features(fragmod.fragments_for_smiles("CCO"), [(np.array([31.02]), np.array([1.0]), "[M+H]+")])   # compiled once, before the fork
    _W.update(frag=fragmod, fq=fq, fc=fc)
    mols = sorted(fc, key=lambda m: -len(fc[m][0]))
    parts, t0, n_c = [], time.time(), 0
    with Pool(a.procs) as p:
        for n, f in enumerate(p.imap_unordered(_frag_task, mols, chunksize=2), 1):
            parts.append(f); n_c += len(f)
            if n % 250 == 0 or n == len(mols):
                log(f"fragments {n}/{len(mols)} molecules, {n_c} candidates, {time.time() - t0:.0f} s")
            if time.time() - t0 > a.minutes * 60:
                log(f"TIME LIMIT of {a.minutes} min: {len(mols) - n} molecules get no fragment features")
                p.terminate()
                break
    r = pd.concat(parts, ignore_index=True)
    r.to_parquet(a.out, index=False)
    log(f"FRAG {len(r)} rows, mean explained intensity {float(r.fr_int.mean()):.3f} -> {a.out}")


_EL = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
_EM = np.array([12.0, 1.00782503207, 14.0030740048, 15.99491461956, 31.97207100, 30.97376163, 18.99840322, 34.96885268,
                78.9183371, 126.904473])


def _fvec(f):
    import re
    if not isinstance(f, str) or not f or "+" in f or "-" in f:
        return None
    v = np.zeros(len(_EL), np.int32)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el not in _EL:
            return None
        v[_EL.index(el)] += int(n) if n else 1
    return v


def _formula_task(mol):
    """One molecule: for every formula among its candidates, the share of its spectral intensity (the 40 strongest
    peaks over all its spectra, sqrt weights) that sub-formulas of that formula explain (5 mDa or 10 ppm, any H count)."""
    keys, forms = _W["fc"][mol]
    peaks = _W["fq"].get(mol, [])
    uf = {}
    for j, f in enumerate(forms):
        v = _fvec(f)
        if v is not None:
            uf.setdefault(tuple(v), []).append(j)
    out = np.full(len(keys), np.nan, np.float32)
    if not uf or not peaks:
        return mol, keys, out
    U = np.array(list(uf), np.int32)
    mx = U.max(0)
    rng_ = [np.arange(mx[e] + 1) if e != 1 else np.array([0]) for e in range(len(_EL))]
    if np.prod([len(r) for r in rng_]) > 3e6:
        return mol, keys, out
    grid = np.stack(np.meshgrid(*rng_, indexing="ij"), -1).reshape(-1, len(_EL)).astype(np.int32)
    hm = grid @ _EM
    num, den = np.zeros(len(U)), 0.0
    for mzv, w, pos in peaks:
        mf = mzv - 1.007276 if pos else mzv + 1.007276
        h = np.round((mf - hm) / _EM[1])
        ok = (h >= 0) & (np.abs(hm + h * _EM[1] - mf) <= max(0.005, 10e-6 * mzv))
        den += w
        if ok.any():
            D = grid[ok][:1500].copy(); D[:, 1] = h[ok][:1500].astype(np.int32)
            num += w * (D[None, :, :] <= U[:, None, :]).all(2).any(1)
    if den > 0:
        sc = num / den
        for i, f in enumerate(map(tuple, U)):
            out[uf[f]] = sc[i]
    return mol, keys, out


def formula(a):
    q = pd.read_parquet(a.queries); q["molecule_id"] = q.molecule_id.astype(str)
    fq = {}
    for mol, g in q.groupby("molecule_id"):
        pk = {}
        for mz, it, prec, ad, mo in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct, g.ionization_mode):
            mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
            k = (mz < float(prec) - 1.5) & (it > 0)
            mz, it = mz[k], it[k]
            if not len(mz):
                continue
            pos = polarity(ad, mo) == 1
            for mzv, w in zip(mz, np.sqrt(it / it.max())):
                kk = (int(round(mzv * 100)), pos)
                if w > pk.get(kk, (0, 0, 0))[1]:
                    pk[kk] = (float(mzv), float(w), pos)
        fq[mol] = sorted(pk.values(), key=lambda v: -v[1])[:40]
    cd = pd.read_parquet(a.cands, columns=["mol", "key", "formula"])
    _W.update(fq=fq, fc={m: (g.key.tolist(), g.formula.tolist()) for m, g in cd.groupby("mol")})
    parts, t0 = [], time.time()
    mols = list(_W["fc"])
    with Pool(a.procs) as p:
        for n, (mol, keys, v) in enumerate(p.imap_unordered(_formula_task, mols, chunksize=4), 1):
            parts.append(pd.DataFrame({"mol": mol, "key": keys, "fx_frac": v}))
            if n % 500 == 0 or n == len(mols):
                log(f"formulas {n}/{len(mols)} molecules, {time.time() - t0:.0f} s")
    r = pd.concat(parts, ignore_index=True)
    r.to_parquet(a.out, index=False)
    log(f"FORMULA {len(r)} rows, scored share {float(r.fx_frac.notna().mean()):.3f} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("queries"); p.add_argument("--train", required=True); p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True); p.add_argument("--max-spectra", type=int, default=6)
    p = sub.add_parser("stagea"); p.add_argument("--queries", required=True); p.add_argument("--out", required=True)
    p.add_argument("--code", required=True, help="the fingerprint code folder (fpnet2 code --dest)")
    p.add_argument("--pool", required=True, help="folder with pool_meta.parquet, pool_fp.npy, fp_bits.npy")
    p.add_argument("--pc", required=True, help="the PubChem tier folder")
    p.add_argument("--fp-npz", default=""); p.add_argument("--fp-csv", default="")
    p.add_argument("--tt", default="", help="NAME=CKPT,NAME=CKPT: two-tower models (each is a generator and two features)")
    p.add_argument("--topn", type=int, default=200); p.add_argument("--pool-cap", type=int, default=400)
    p.add_argument("--pc-cap", type=int, default=20000, help="only without fingerprint logits: a random part of the window")
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--procs", type=int, default=8); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-truth", action="store_true", help="Kaggle: the queries carry no answer")
    p.add_argument("--hits", default="", help="library hits (kp.py library --hits-out): the analog generator")
    p.add_argument("--pop", default="", help="the popularity dataset folder (pc_*.npy arrays aligned to the PubChem tier)")
    p.add_argument("--pop-need", default="lsid,lpmid,lsynonyms,lpatent,np,src_mask,n_depositors,n_vendors,lmesh,lotus_refs,formula_isomers",
                   help="arrays the popularity copy must have (stops otherwise: an older copy had only 5)")
    p.add_argument("--pool2", default="", help="pool2.parquet (kp_c1.py pool2): the 0.492 second engine's pool")
    p.add_argument("--pool2-cap", type=int, default=1000)
    p.add_argument("--pc-pass1", type=int, default=5000, help="PubChem: the first N of the whole window by the ECFP4 pass")
    p.add_argument("--pc-pop", type=int, default=200, help="PubChem: the N most documented of the window, always kept")
    p = sub.add_parser("library"); p.add_argument("--train", required=True); p.add_argument("--queries", required=True)
    p.add_argument("--cands", default="", help="empty: only the hits (--hits-out), for stage A's analog generator")
    p.add_argument("--out", default=""); p.add_argument("--hits-out", default="")
    p.add_argument("--assignment", default="", help="splitk_assignment.parquet (inchikey14 -> metric key)")
    p.add_argument("--query-rows", default="", help="queries.parquet.rows.npy: train rows that are query spectra")
    p.add_argument("--procs", type=int, default=8); p.add_argument("--keep", type=int, default=200)
    p.add_argument("--hits", type=int, default=50); p.add_argument("--no-truth", action="store_true")
    p.add_argument("--min-match", type=int, default=4, help="matched peaks a library spectrum of the same precursor needs to count")
    p.add_argument("--min-match-analog", type=int, default=6, help="matched peaks (fragments + losses) for another precursor")
    p = sub.add_parser("scorer"); p.add_argument("--bundle", required=True, help="folder with the kit's model.py, features.py, config.json")
    p.add_argument("--ckpt", required=True); p.add_argument("--config", default="")
    p.add_argument("--queries", required=True); p.add_argument("--cands", required=True); p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=8)
    p = sub.add_parser("frag"); p.add_argument("--queries", required=True); p.add_argument("--cands", required=True)
    p.add_argument("--code", required=True); p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=8)
    p.add_argument("--top", type=int, default=50); p.add_argument("--minutes", type=float, default=180.0)
    p = sub.add_parser("formula"); p.add_argument("--queries", required=True); p.add_argument("--cands", required=True)
    p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    {"queries": queries, "stagea": stagea, "library": library, "scorer": scorer, "frag": frag, "formula": formula}[a.cmd](a)


if __name__ == "__main__":
    main()
