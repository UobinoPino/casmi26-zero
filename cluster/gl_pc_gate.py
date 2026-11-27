"""The PubChem lane rebuilt on the gold molecules: the whole mass window, the first N by fingerprint, then GLACIER.

The pinned pipeline's PubChem lane (probe_core2.probe_one) orders its window by the product of the predicted and the
candidate's fingerprint and shows the first 25 to nobody else: GLACIER never sees them. Here the same steps run on the
gold molecules of the gate (cluster/gl_lib_gate.sh: its folder gives the spectra and the answers), with the fingerprint
logits of a model of ours that has NOT seen them (the files `casmi26.fpnet2 predict` wrote for the K3 molecules):
  window   the PubChem tier within --ppm of the neutral mass (median over the molecule's precursors, as the lane does);
           the answer is put in when the tier does not hold it ("as if it were in PubChem"), and that is counted
  pass 1   partial product on the ECFP4 block, the first --n1 kept (the lane: 5000)
  pass 2   the full product, sorted; one candidate per metric key, the pool's structures skipped (the pool lane has
           them), the answer kept whatever the pool says (scenario "only in PubChem"); the first --depth are kept
  judge    the pipeline's GLACIER on those candidates (cluster/gl_dir_judge.py)

  pick   which predictions to use: of the given prefixes and folders, the held-out model with the best gold MRR
  build  cands.json (fingerprint order), truth.json, fp.json, test.parquet, build.json; prints 'PCBUILD {json}' and the
         fingerprint's own table (answer first / in the first 25, 50, 100, 200): no GPU needed for this part
  score  for each depth N: the answer's place when GLACIER orders the first N (absent from them = 0), next to the
         fingerprint's order and to the mean of the two ranks. Prints 'PCGATE {json}' and a table.
  split  the same table for the gold molecules a public training set holds and for the others (has the judge seen
         the gold?); needs the class-3 set of cluster/c3.py. No GPU.
  margins  the decision cell's gate on this lane (see margins()): which margin over the list's first makes the judge's
         best lane candidate worth rank 1 or rank 2. No GPU: from the scores of this folder and of the gate folder.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

_W: dict = {}
NEED = {"inchikey14", "role", "rank", "mrr25"}


# ----------------------------------------------------------------------------------------------- the predictions
def _prefixes(specs):
    out = []
    for s in specs:
        if os.path.isdir(s):
            out += sorted(f[:-4] for f in glob.glob(os.path.join(s, "*.csv")))
        elif s:
            out.append(s[:-4] if s.endswith(".csv") else s)
    return list(dict.fromkeys(out))


def pick(specs, keys, force=""):
    """(prefix, table): the held-out predictions with the best MRR on the gate's molecules (the rank column is the
    answer's place among 1,500 sampled PubChem decoys: good enough to compare models). The public models (pub-*) and
    ours trained on every structure (*_all*) saw the gold: never, unless forced."""
    import pandas as pd
    rows = []
    for p in ([force] if force else _prefixes(specs)):
        name = os.path.basename(p)
        if not os.path.isfile(p + ".csv") or not os.path.isfile(p + ".npz") or name.endswith(".tmp"):
            continue
        if not force and (name.startswith("pub-") or "_all" in name or name.endswith("-all")):   # trained on the gold too
            continue
        try:
            m = pd.read_csv(p + ".csv")
        except Exception:  # noqa: BLE001
            continue
        if not NEED <= set(m.columns):
            continue
        g = m[m.inchikey14.astype(str).isin(keys) & (m["rank"] > 0)].drop_duplicates("inchikey14")
        if len(g):
            rows.append(dict(prefix=p, name=name, matched=int(len(g)), mrr25=round(float(g.mrr25.mean()), 4)))
    if not rows:
        return None, rows
    top = max(r["matched"] for r in rows)
    ok = [r for r in rows if r["matched"] >= 0.8 * top]
    best = max(ok, key=lambda r: (r["mrr25"], r["matched"]))
    return best["prefix"], sorted(rows, key=lambda r: -r["mrr25"])


# ----------------------------------------------------------------------------------------------- the lane
def _init(code_dir, pc_dir, bits_path, pool_meta, ppm, n1, depth):
    import pandas as pd
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import chem
    r = chem._rdkit()
    bits = np.load(bits_path)
    sel = np.where(bits < 4096)[0]
    _W.update(chem=chem, Chem=r["Chem"], gen=r["gen"].GetMorganGenerator(radius=2, fpSize=4096), bits=bits, sel_e=sel,
              raw_e=bits[sel], mass=np.load(os.path.join(pc_dir, "pc_mass.npy"), mmap_mode="r"),
              off=np.load(os.path.join(pc_dir, "pc_off.npy"), mmap_mode="r"),
              buf=np.load(os.path.join(pc_dir, "pc_smiles.npy"), mmap_mode="r"),
              pool=set(pd.read_parquet(pool_meta, columns=["key"]).key.values.tolist()), ppm=ppm, n1=n1, depth=depth)
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:  # noqa: BLE001
        pass


def _window(target):
    tol = target * _W["ppm"] * 1e-6
    a = int(np.searchsorted(_W["mass"], target - tol, "left")); b = int(np.searchsorted(_W["mass"], target + tol, "right"))
    if b <= a:
        return []
    off = np.asarray(_W["off"][a:b + 1]).astype(np.int64)
    raw = bytes(_W["buf"][off[0]:off[-1]]); base = off[0]
    return [raw[off[i] - base:off[i + 1] - base].decode("ascii", "replace") for i in range(b - a)]


def _one(task):
    """(molecule, dict): the lane's candidates for one molecule, in fingerprint order, and where the answer is."""
    mid, target, z, truth = task
    t0 = time.time()
    chem, Chem, gen = _W["chem"], _W["Chem"], _W["gen"]
    z = np.asarray(z, np.float32)
    smis = _window(float(target))
    d = dict(n_window=len(smis), in_tier=False, pass1=False, rank=None, raw_rank=None, n_in_pool=0)
    raw_e = _W["raw_e"]; z_e = z[_W["sel_e"]]
    tkey = chem.score_key(truth)
    if tkey is None:
        return mid, dict(d, error="the answer has no metric key")

    def part(batch):                                   # partial product and InChIKey first block, in chunks (memory)
        E = np.zeros((len(batch), len(raw_e)), np.float32); ok = np.zeros(len(batch), bool); ik = [None] * len(batch)
        for i, s in enumerate(batch):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
            try:
                ik[i] = Chem.MolToInchiKey(m)[:14]
            except Exception:  # noqa: BLE001
                pass
        sc = E @ z_e
        sc[~ok] = -np.inf
        return sc, ik

    sc1, iks = np.zeros(0, np.float32), []
    for a in range(0, len(smis), 2000):
        s, k = part(smis[a:a + 2000])
        sc1 = np.concatenate([sc1, s]); iks += k
    is_t = np.array([k == mid for k in iks], bool)
    d["in_tier"] = bool(is_t.any())
    if not d["in_tier"]:                               # as if PubChem held it
        s, k = part([truth])
        smis = smis + [truth]; sc1 = np.concatenate([sc1, s]); is_t = np.concatenate([is_t, [True]])
    n_ok = int(np.isfinite(sc1).sum())
    if n_ok == 0:
        return mid, dict(d, error="no readable structure in the window")
    n1 = min(_W["n1"], n_ok)
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < len(sc1) else np.where(np.isfinite(sc1))[0]
    d["pass1"] = bool(is_t[top1].any())
    bits = _W["bits"]
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx, np.int64)
    order = np.argsort(-fz, kind="stable")
    t_pos = np.nonzero(is_t[idx[order]])[0]
    d["raw_rank"] = int(t_pos[0]) + 1 if len(t_pos) else None       # before one-per-key and the pool: an upper bound
    out, out_fz, seen = [], [], set()
    for j in order:
        if len(out) >= _W["depth"]:
            break
        s = smis[idx[j]]
        k = chem.score_key(s)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k == tkey:
            d["rank"] = len(out) + 1
            out.append(truth); out_fz.append(float(fz[j])); continue
        if k in _W["pool"]:
            d["n_in_pool"] += 1; continue
        out.append(s); out_fz.append(float(fz[j]))
    if d["rank"] is None:                              # judged all the same, to know what GLACIER would have said
        out.append(truth); out_fz.append(None)
    d.update(cands=out, fz=out_fz, secs=round(time.time() - t0, 1))
    return mid, d


def _fp_table(fp, mols, depths):
    rk = np.array([fp[m]["rank"] or 10 ** 9 for m in mols])
    row = dict(molecules=len(mols), first=round(float((rk == 1).mean()), 4), top5=round(float((rk <= 5).mean()), 4),
               mrr25=round(float(np.where(rk <= 25, 1.0 / rk, 0.0).mean()), 4))
    for n in depths:
        row[f"top{n}"] = round(float((rk <= n).mean()), 4)
    return row


def build(a) -> int:
    import pandas as pd
    from multiprocessing import get_context
    t0 = time.time()
    truth = json.load(open(os.path.join(a.src, "truth.json")))
    te = pd.read_parquet(os.path.join(a.src, "test.parquet"))
    te["molecule_id"] = te.molecule_id.astype(str)
    prefix, table = pick(a.fp, set(truth), a.force)
    print("predictions on the gate's molecules (MRR@25 among 1,500 sampled decoys; pub-* and *_all* left out, they saw the gold):")
    for r in table[:12]:
        print(f"   {r['name']:<40} molecules {r['matched']:>4}  MRR {r['mrr25']:.4f}{'   <- used' if r['prefix'] == prefix else ''}")
    if prefix is None:
        print(f"no predictions (.csv + .npz with the columns {sorted(NEED)}) found in {a.fp}: give PC_FP=<prefix>"); return 2
    m = pd.read_csv(prefix + ".csv"); L = np.load(prefix + ".npz")["logits"]
    assert len(m) == len(L), (len(m), L.shape)
    nb = len(np.load(a.bits))
    assert L.shape[1] == nb, f"the logits have {L.shape[1]} bits, fp_bits.npy {nb}"
    row = {}
    for i, k in enumerate(m.inchikey14.astype(str)):
        if k in truth and k not in row and np.isfinite(np.asarray(L[i, :8], np.float32)).all():
            row[k] = i
    sys.path.insert(0, a.code)
    from casmi import chem
    tasks, no_mass = [], 0
    for mid, g in te.groupby("molecule_id", sort=True):
        if mid not in row:
            continue
        nm = np.asarray(chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values), np.float64)
        nm = nm[np.isfinite(nm)]
        if not len(nm):
            no_mass += 1; continue
        tasks.append((mid, float(np.median(nm)), np.asarray(L[row[mid]], np.float32), truth[mid]))
    if a.limit:
        tasks = tasks[:a.limit]
    print(f"{len(tasks)} of the gate's {len(truth)} molecules have held-out logits in {os.path.basename(prefix)}"
          f" ({no_mass} without a neutral mass); {a.procs} processes", flush=True)
    if len(tasks) < a.min_mols:
        print(f"fewer than {a.min_mols}: not enough for a table"); return 2
    fp = {}
    init = (a.code, a.pc, a.bits, os.path.join(a.pool, "pool_meta.parquet"), a.ppm, a.n1, a.depth)
    with get_context("fork").Pool(max(1, a.procs), initializer=_init, initargs=init) as p:
        for k, (mid, d) in enumerate(p.imap_unordered(_one, tasks, chunksize=1)):
            fp[mid] = d
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                print(f"   {k + 1}/{len(tasks)} molecules, {time.time() - t0:.0f}s", flush=True)
    bad = {m_: d["error"] for m_, d in fp.items() if "error" in d}
    mols = sorted(m_ for m_ in fp if m_ not in bad)
    cands = {m_: fp[m_].pop("cands") for m_ in mols}
    os.makedirs(a.out, exist_ok=True)
    te[te.molecule_id.isin(mols)].to_parquet(os.path.join(a.out, "test.parquet"), index=False)
    for name, obj in (("cands", cands), ("truth", {m_: truth[m_] for m_ in mols}), ("fp", {m_: fp[m_] for m_ in mols})):
        with open(os.path.join(a.out, f"{name}.json"), "w") as f:
            json.dump(obj, f)
    win = [fp[m_]["n_window"] for m_ in mols]
    info = dict(predictions=prefix, molecules=len(mols), of=len(truth), failed=len(bad), candidates=sum(len(v) for v in cands.values()),
                window_median=float(np.median(win)) if win else 0.0, window_quantiles=[float(x) for x in np.quantile(win, [0.1, 0.9])] if win else [],
                answer_in_tier=round(float(np.mean([fp[m_]["in_tier"] for m_ in mols])), 4) if mols else 0.0,
                answer_through_pass1=round(float(np.mean([fp[m_]["pass1"] for m_ in mols])), 4) if mols else 0.0,
                pool_skipped_median=float(np.median([fp[m_]["n_in_pool"] for m_ in mols])) if mols else 0.0,
                fingerprint=_fp_table(fp, mols, a.depths), depth=a.depth, n1=a.n1, ppm=a.ppm, seconds=round(time.time() - t0, 1))
    if bad:
        info["errors"] = dict(list(bad.items())[:5])
    if not mols:
        print("PCBUILD", json.dumps(info)); return 1
    with open(os.path.join(a.out, "build.json"), "w") as f:
        json.dump(info, f)
    print("PCBUILD", json.dumps(info), flush=True)
    t = info["fingerprint"]
    print(f"\nthe fingerprint alone on the whole PubChem window ({len(mols)} gold molecules, window median {info['window_median']:.0f}):")
    print("   answer first " + f"{t['first']:.3f} | top 5 {t['top5']:.3f} | " + " | ".join(f"top {n} {t[f'top{n}']:.3f}" for n in a.depths)
          + f" | MRR@25 {t['mrr25']:.4f}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- the table
def score(a) -> int:
    d = a.dir
    truth = json.load(open(os.path.join(d, "truth.json"))); cands = json.load(open(os.path.join(d, "cands.json")))
    fp = json.load(open(os.path.join(d, "fp.json"))); run = json.load(open(os.path.join(d, f"{a.judge}.json")))

    def val(m, c):
        v = (run.get(m) or {}).get(c)
        return float(v) if v is not None and np.isfinite(float(v)) else None

    mols = [m for m in sorted(truth) if val(m, truth[m]) is not None]
    out = dict(judge=a.judge, molecules=len(mols), of=len(truth), rows=[])
    if len(mols) < 10:
        print("PCGATE", json.dumps(out)); print(f"only {len(mols)} molecules judged so far: no table"); return 1
    n_dec = sum(len(cands[m]) - 1 for m in mols)
    out["decoys_unscored"] = round(1.0 - sum(val(m, c) is not None for m in mols for c in cands[m] if c != truth[m]) / max(1, n_dec), 4)

    def stats(rk):
        rk = np.asarray(rk, np.float64)
        rr = np.where(rk <= 25, 1.0 / rk, 0.0)
        return dict(mrr25=round(float(rr.mean()), 4), se=round(float(rr.std() / math.sqrt(len(rr))), 4), first=round(float((rk == 1).mean()), 4),
                    top5=round(float((rk <= 5).mean()), 4), top25=round(float((rk <= 25).mean()), 4))

    frk = {m: fp[m]["rank"] for m in mols}                       # None: beyond the depth that was built
    out["rows"].append(dict(order="fingerprint", n="-", held=None, **stats([frk[m] or 10 ** 9 for m in mols])))
    for n in a.depths:
        g_rk, f_rk, held, first_in = [], [], 0, []
        for m in mols:
            r = frk[m]
            if r is None or r > n:
                g_rk.append(10 ** 9); f_rk.append(10 ** 9); continue
            held += 1
            top = cands[m][:n]                                    # the answer is among them, at place r
            gv = np.array([-math.inf if val(m, c) is None else val(m, c) for c in top])
            gr_all = np.array([int((gv >= x).sum()) for x in gv])     # ties against; an unscored decoy is beaten
            gr = int(gr_all[r - 1])
            mean = (gr_all + np.arange(1, len(top) + 1)) / 2.0
            fr = int((mean < mean[r - 1]).sum() + (mean == mean[r - 1]).sum())
            g_rk.append(gr); f_rk.append(fr); first_in.append(gr == 1)
        share = held / len(mols)
        out["rows"].append(dict(order=a.judge, n=n, held=round(share, 4), first_when_held=round(float(np.mean(first_in)), 4) if first_in else 0.0,
                                **stats(g_rk)))
        out["rows"].append(dict(order=f"fingerprint+{a.judge}", n=n, held=round(share, 4), **stats(f_rk)))
    print("PCGATE", json.dumps(out), flush=True)
    b = json.load(open(os.path.join(d, "build.json"))) if os.path.exists(os.path.join(d, "build.json")) else {}
    print(f"\nthe PubChem lane on {len(mols)} gold molecules (of {len(truth)} built; window median {b.get('window_median', 0):.0f}, answer really in the"
          f" tier {b.get('answer_in_tier', 0):.2f}); judge {a.judge}; decoys without a score {100 * out['decoys_unscored']:.1f}%")
    print("the answer's place when the first N by fingerprint are ordered again; an answer outside the first N counts 0")
    print(f"{'order':<18} {'N':>4} {'held':>6} {'MRR@25':>7} {'+-':>6} {'first':>6} {'top5':>6} {'top25':>6} {'first|held':>10}")
    for r in out["rows"]:
        held = "" if r["held"] is None else f"{r['held']:.3f}"
        fw = f"{r['first_when_held']:.3f}" if "first_when_held" in r else ""
        print(f"{r['order']:<18} {str(r['n']):>4} {held:>6} {r['mrr25']:>7.4f} {r['se']:>6.4f} {r['first']:>6.3f} {r['top5']:>6.3f} {r['top25']:>6.3f} {fw:>10}", flush=True)
    with open(os.path.join(d, "pc.out.json"), "w") as f:
        json.dump(out, f)
    return 0


def split(a) -> int:
    """Has the judge seen the gold? The table of `score`, for the gold molecules a public training set holds and for
    those it does not (the boolean columns in_* of the class-3 set, cluster/c3.py set: MassSpecGym, NPLIB1, ...; the
    set's molecules are matched by the first block of the InChIKey). A judge that only wins on the structures the
    public sets hold has learnt them: its gold numbers say nothing about a hidden test."""
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    d = a.dir
    truth = json.load(open(os.path.join(d, "truth.json"))); cands = json.load(open(os.path.join(d, "cands.json")))
    fp = json.load(open(os.path.join(d, "fp.json"))); run = json.load(open(os.path.join(d, f"{a.judge}.json")))
    st = pd.read_parquet(a.set)
    flags = [c for c in st.columns if c.startswith("in_") and st[c].dropna().isin([0, 1, True, False]).all()]
    print(f"the set {a.set}: {len(st)} molecules, columns {list(st.columns)}")
    sc = "smiles" if "smiles" in st.columns else next((c for c in st.columns if "smiles" in c.lower()), None)
    if sc is None or not flags:
        print("no SMILES column or no in_* column in the set: nothing to split by"); return 1

    def ik(x):
        try:
            return Chem.MolToInchiKey(Chem.MolFromSmiles(str(x)))[:14]
        except Exception:  # noqa: BLE001
            return None

    st["ik"] = [ik(x) for x in st[sc]]
    st = st[st.ik.isin(set(truth))].drop_duplicates("ik").set_index("ik")

    def val(m, c):
        v = (run.get(m) or {}).get(c)
        return float(v) if v is not None and np.isfinite(float(v)) else None

    rows = {}
    for m in sorted(truth):
        if m not in st.index or val(m, truth[m]) is None:
            continue
        r = fp[m]["rank"]; rec = dict(fp=r or 10 ** 9)
        for n in a.depths:
            if r is None or r > n:
                rec[n] = 10 ** 9; continue
            gv = [val(m, c) for c in cands[m][:n]]
            rec[n] = sum(1 for x in gv if x is not None and x >= gv[r - 1])       # ties against the answer
        rows[m] = rec
    print(f"{len(rows)} of the {len(truth)} gold molecules of the table are in the set and judged; role: "
          f"{st.loc[list(rows), 'role'].value_counts().to_dict() if 'role' in st.columns else '-'}")

    def line(label, ms):
        def f(k):
            rk = np.array([rows[m][k] for m in ms], np.float64)
            return f"MRR {np.where(rk <= 25, 1.0 / rk, 0.0).mean():.3f} first {(rk == 1).mean():.3f}"
        print(f"   {label:<28} {len(ms):>4} | fingerprint {f('fp')} | " + " | ".join(f"{a.judge}@{n} {f(n)}" for n in a.depths), flush=True)

    out = {}
    line("all", list(rows))
    for c in flags:
        yes = [m for m in rows if bool(st.loc[m, c])]; no = [m for m in rows if not bool(st.loc[m, c])]
        out[c] = dict(yes=len(yes), no=len(no))
        if len(yes) >= a.min_n and len(no) >= a.min_n:
            line(f"{c} yes", yes); line(f"{c} no", no)
        else:
            print(f"   {c}: yes {len(yes)}, no {len(no)} (too few on one side for a line)")
    print("PCSPLIT", json.dumps(out), flush=True)
    return 0


def margins(a) -> int:
    """The gate of the decision cell (scripts/cells/np2_decide.py) for THIS lane: the best challenger by the judge goes
    to rank 1 when its score beats the list's first by at least m. Challengers = the first N of the lane (fingerprint
    order); the list = the pool, played by the COCONUT mass-window decoys of the gate folder (--list: the same molecules
    and spectra, the same judge, so one scale).
      world R   the answer is not in the pool: the list's first is a pool decoy (pessimistic: the judge's best of them;
                'R rand': any of them). Right when the judge's best challenger is the answer (it must be in the first N)
      world L1  the list's first is the answer, the challengers are the lane's decoys
      world L0  the answer is nowhere: the list's first is the judge's best pool decoy, the challengers the lane's decoys
    MRR change per molecule with the board's shares (list's first right 46.4%, second right 7.0%), for shares of world R
    and for what the answer earned before the rule (0 = not in the list, 0.5 = at rank 2); the same candidate sent to
    rank 2 instead is on the last lines. The gold may have been in GLACIER's training: the best case."""
    d = a.dir
    truth = json.load(open(os.path.join(d, "truth.json"))); cands = json.load(open(os.path.join(d, "cands.json")))
    fp = json.load(open(os.path.join(d, "fp.json"))); run = json.load(open(os.path.join(d, f"{a.judge}.json")))
    lc = json.load(open(os.path.join(a.list, "cands.json"))); lrun = json.load(open(os.path.join(a.list, f"{a.judge}.json")))
    lt = json.load(open(os.path.join(a.list, "truth.json")))

    def val(r, m, c):
        v = (r.get(m) or {}).get(c)
        return float(v) if v is not None and np.isfinite(float(v)) else None

    mols, twice = [], []
    for m in sorted(truth):
        gt = val(run, m, truth[m])
        pool = [x for x in (val(lrun, m, c) for c in lc.get(m, []) if c != lt.get(m)) if x is not None]
        if gt is None or len(pool) < 3:
            continue
        g2 = val(lrun, m, lt.get(m))
        if g2 is not None:
            twice.append(abs(g2 - gt))
        dec = [c for c in cands[m] if c != truth[m]]                 # the lane without the answer, fingerprint order
        mols.append(dict(gt=gt, pool=np.array(pool), rank=fp[m]["rank"], dec=[val(run, m, c) for c in dec]))
    if len(mols) < 20:
        print(f"only {len(mols)} molecules judged in both folders: no table"); return 1
    P1, P2 = 0.464, 0.070
    grid = [round(x, 2) for x in np.arange(a.lo, a.hi + 1e-9, a.step)]
    out = dict(judge=a.judge, molecules=len(mols), same_answer_two_runs_mean_abs_diff=round(float(np.mean(twice)), 4) if twice else None, depths={})
    print("PCMARGIN-HEAD", json.dumps(out), flush=True)
    print(f"\nthe gate on the PubChem lane: {len(mols)} gold molecules, judge {a.judge}; the list's first = a COCONUT mass-window decoy "
          f"(median {int(np.median([x['pool'].size for x in mols]))} per molecule); the answer's score in the two runs differs by "
          f"{out['same_answer_two_runs_mean_abs_diff']} on average")
    for n in a.depths:
        best, right, d_b, d_r, l1, l0 = [], [], [], [], [], []
        for x in mols:
            held = x["rank"] is not None and x["rank"] <= n
            bd = max([v for v in x["dec"][:n] if v is not None], default=-math.inf)       # the lane's decoys alone
            if held:                                                  # the answer and the n - 1 decoys before the cut
                dmax = max([v for v in x["dec"][:n - 1] if v is not None], default=-math.inf)
                ok = x["gt"] > dmax; b = max(x["gt"], dmax)           # ties against the answer
            else:
                ok = False; b = bd
            right.append(ok); d_b.append(b - x["pool"].max()); d_r.append(b - x["pool"])
            l1.append(bd - x["gt"]); l0.append(bd - x["pool"].max())
        right = np.array(right); d_b = np.array(d_b); l1 = np.array(l1); l0 = np.array(l0)
        rows = []
        for m in grid:
            tb = float((right & (d_b >= m)).mean()); wb = float((~right & (d_b >= m)).mean())
            tr = float(np.mean([r * float((x >= m).mean()) for r, x in zip(right, d_r)]))
            f1 = float((l1 >= m).mean()); f0 = float((l0 >= m).mean())
            row = dict(m=m, tpr=round(tb, 4), tpr_random_first=round(tr, 4), wrong_in_R=round(wb, 4), fpr_list_right=round(f1, 4), fpr_no_answer=round(f0, 4))
            for pr in a.share:
                rest = max(0.0, 1.0 - pr - P1)
                den = pr * (tb + wb) + P1 * f1 + rest * f0
                row[f"p_{pr}"] = round(pr * tb / den, 4) if den > 0 else None
                for have in a.have:
                    row[f"gain_{pr}_{have}"] = round(pr * tb * (1.0 - have) - P1 * f1 * 0.5 - P2 * f0 * (0.5 - 1 / 3), 5)
                    row[f"gain2_{pr}_{have}"] = round(pr * tb * max(0.0, 0.5 - have) - P2 * f0 * (0.5 - 1 / 3), 5)
            rows.append(row)
        out["depths"][str(n)] = dict(answer_first_among_challengers=round(float(right.mean()), 4), rows=rows)
        print(f"\nN = {n} challengers: the answer is the judge's first of them in {100 * right.mean():.1f}% of the molecules")
        print("m = margin of the best challenger over the list's first. R: fires and is right. wR: fires in world R with a wrong candidate. "
              "L1: fires though the list's first was right. L0: fires when the answer is nowhere.")
        print(f"{'m':>6} {'R right':>8} {'R rand':>7} {'wR':>6} {'L1':>7} {'L0':>7} | " + " ".join(f"{'p@' + str(pr):>7}" for pr in a.share) + " | "
              + " ".join(f"{'gain@' + str(pr) + '/' + str(h):>14}" for h in a.have for pr in a.share))
        for r in rows:
            print(f"{r['m']:>6.2f} {r['tpr']:>8.3f} {r['tpr_random_first']:>7.3f} {r['wrong_in_R']:>6.3f} {r['fpr_list_right']:>7.3f} {r['fpr_no_answer']:>7.3f} | "
                  + " ".join(f"{(r[f'p_{pr}'] if r[f'p_{pr}'] is not None else float('nan')):>7.3f}" for pr in a.share) + " | "
                  + " ".join(f"{r[f'gain_{pr}_{h}']:>+14.4f}" for h in a.have for pr in a.share))
        for have in a.have:
            for pr in a.share:
                b1 = max(rows, key=lambda r: r[f"gain_{pr}_{have}"]); b2 = max(rows, key=lambda r: r[f"gain2_{pr}_{have}"])
                print(f"  earned before {have:.2f}, share {pr}: to rank 1, best m {b1['m']:.2f}, change {b1[f'gain_{pr}_{have}']:+.4f} (p of the promoted "
                      f"candidate {b1[f'p_{pr}']}) | to rank 2, best m {b2['m']:.2f}, change {b2[f'gain2_{pr}_{have}']:+.4f}")
    print("PCMARGIN", json.dumps(out), flush=True)
    with open(os.path.join(d, f"margins_{a.judge}.json"), "w") as f:
        json.dump(out, f)
    return 0


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for x in ("src", "out", "code", "pool", "pc", "bits"):
        b.add_argument(f"--{x}", required=True)
    b.add_argument("--fp", nargs="+", required=True, help="prefixes (PREFIX.csv + PREFIX.npz) or folders of them")
    b.add_argument("--force", default="", help="use this prefix whatever its name")
    b.add_argument("--depth", type=int, default=200); b.add_argument("--n1", type=int, default=5000)
    b.add_argument("--ppm", type=float, default=10.0); b.add_argument("--procs", type=int, default=16)
    b.add_argument("--limit", type=int, default=0); b.add_argument("--min-mols", type=int, default=30)
    b.add_argument("--depths", type=int, nargs="+", default=[25, 50, 100, 200])
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True); s.add_argument("--judge", default="gl")
    s.add_argument("--depths", type=int, nargs="+", default=[25, 50, 100, 200])
    m = sub.add_parser("margins")
    m.add_argument("--dir", required=True); m.add_argument("--list", required=True); m.add_argument("--judge", default="gl")
    m.add_argument("--depths", type=int, nargs="+", default=[25, 200])
    m.add_argument("--lo", type=float, default=-0.10); m.add_argument("--hi", type=float, default=0.40); m.add_argument("--step", type=float, default=0.02)
    m.add_argument("--share", type=float, nargs="+", default=[0.05, 0.1, 0.2]); m.add_argument("--have", type=float, nargs="+", default=[0.0, 0.5])
    sp = sub.add_parser("split")
    sp.add_argument("--dir", required=True); sp.add_argument("--set", required=True); sp.add_argument("--judge", default="gl")
    sp.add_argument("--depths", type=int, nargs="+", default=[25, 200]); sp.add_argument("--min-n", type=int, default=12)
    a = ap.parse_args(argv)
    return {"build": build, "score": score, "margins": margins, "split": split}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(cli())
