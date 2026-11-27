"""Class-3 board probe: the fine-tuned decoder (BART) writes structures for the hidden test.

Runs after everything else in a notebook, on the submission.csv that notebook wrote:
  queries   test.parquet -> queries.parquet
  fp        fingerprint logits of every test molecule: our model (casmi26-kp's fp_full-360m.pt), as offline
  formulas  per molecule, up to --formulas: the formula of its first listed structure (when it agrees with the
            precursor's neutral mass), then the corpus's formulas within --ppm of that mass, the most frequent first
  decode    every checkpoint of the casmi26-bart dataset, beam search from (predicted fingerprint, formula); one worker
            per free GPU, stopped at the time limit (the molecules not finished keep their lists)
  insert    per molecule the beams of all formulas and checkpoints: structures only, mass within --ppm-keep of the neutral
            mass, repeats and structures already listed removed, ordered by the decoder's score; the first --k go in from
            rank --at: 'inter' = alternating with what stands there (the list's own structure first), 'dec' = alternating,
            the decoder's first, 'push' = all --k first, the rest below
Offline (cluster/c3_bart_gen.sh, K3, two checkpoints): on the molecules the retrieval misses the answer is the decoder's
first for 4 %, in its first 10 for 15 %, in its first 23 for 22 %; on class 3 for 3 / 7 / 7 %.
Ranks above --at never change (checked again on the files), and any failure leaves submission.csv as it was.
    python c3_bart_kaggle.py --dataset <casmi26-kp> --fpcode <dir with the casmi package> --bart <casmi26-bart>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c3_kaggle import QCOLS, check, find  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[c3bart {time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def merge(lst, new, at, mode, cap=25):
    """new into lst from position `at` (1-based); entries above never move."""
    lst = [x for x in lst if x and x != "C"]
    head, tail = lst[: at - 1], lst[at - 1:]
    if mode == "push":
        mix = list(new) + tail
    else:
        first, second = (tail, list(new)) if mode == "inter" else (list(new), tail)
        mix = []
        for i in range(max(len(first), len(second))):
            mix += first[i: i + 1] + second[i: i + 1]
    out, seen = [], set()
    for x in head + mix:
        if x not in seen:
            seen.add(x); out.append(x)
    return out[:cap]


def _parse(smis):
    """[string] -> per string None or (InChIKey first block, canonical SMILES, exact mass)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smis:
        r = None
        try:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is not None and mol.GetNumAtoms() > 0 and "." not in s:
                k = Chem.MolToInchiKey(mol)[:14]
                if k:
                    r = (k, Chem.MolToSmiles(mol), float(CalcExactMolWt(mol)))
        except Exception:  # noqa: BLE001
            r = None
        out.append(r)
    return out


def worker(a):
    """one GPU (CUDA_VISIBLE_DEVICES is set by the parent): every checkpoint on this worker's jobs, until --stop-at."""
    import torch
    import c3_bart as B
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    amp = dict(enabled=False)
    if dev.type == "cuda":                              # the cluster's L4 trains in bfloat16; a T4 has no bfloat16: half precision
        amp = dict(enabled=True, dtype=torch.bfloat16 if ("T4" not in name and torch.cuda.is_bf16_supported()) else torch.float16)
    models = []
    for p in a.ckpt:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = B.FpBart(dict(ck["cfg"], dropout=0.0)).to(dev)
        m.load_state_dict(ck["model"]); m.eval()
        models.append((m, ck["itos"]))
    Z = np.load(a.fp)["logits"]
    row = {str(k): i for i, k in enumerate(pd.read_csv(a.fp_csv, dtype=str).molecule_id)}
    jobs = pd.read_parquet(a.jobs)
    log(f"worker {a.tag}: {name}, {len(models)} checkpoints, {len(jobs)} inputs of {jobs.mol.nunique()} molecules, beams {a.beams}, "
        f"{'no autocast' if not amp['enabled'] else str(amp['dtype']).split('.')[-1]}, {max(0, a.stop_at - time.time()) / 60:.1f} min allowed")
    oom = getattr(torch, "OutOfMemoryError", RuntimeError)
    rows, i, bs, t0, n_fp32 = [], 0, a.bs, time.time(), 0
    while i < len(jobs):
        if time.time() > a.stop_at:
            log(f"worker {a.tag}: time limit after {i} of {len(jobs)} inputs"); break
        jb = jobs.iloc[i: i + bs]
        fp = torch.from_numpy(1.0 / (1.0 + np.exp(-Z[[row[m] for m in jb.mol]].astype(np.float32)))).to(dev)
        fv = torch.from_numpy(np.stack([B.formula_vec(f) for f in jb.formula])).to(dev)
        part = []
        try:
            for c, (m, itos) in enumerate(models):
                with torch.autocast(dev.type, **amp):
                    seq, sc = m.generate_scored(fp, fv, beams=a.beams)
                if amp["enabled"] and not bool(torch.isfinite(sc.float()).all()):      # half precision overflowed: this batch in full precision
                    n_fp32 += 1
                    seq, sc = m.generate_scored(fp, fv, beams=a.beams)
                seq = seq.view(len(jb), a.beams, -1).cpu().numpy(); sc = sc.float().view(len(jb), a.beams).cpu().numpy()
                for k, (mol, f, fr) in enumerate(zip(jb.mol, jb.formula, jb.frank)):
                    part += [(mol, f, int(fr), c, r + 1, B.decode(seq[k, r].tolist(), itos), float(sc[k, r])) for r in range(a.beams)]
        except oom as e:
            if "out of memory" not in str(e).lower() or bs <= 1:
                raise
            torch.cuda.empty_cache(); bs = max(1, bs // 2)
            log(f"worker {a.tag}: out of GPU memory, batch {bs}"); continue
        rows += part; i += len(jb)
        if (i // max(bs, 1)) % 25 == 0:
            log(f"worker {a.tag}: {i} of {len(jobs)} inputs, {i / max(time.time() - t0, 1e-9):.1f} per s")
    pd.DataFrame(rows, columns=["mol", "formula", "frank", "ck", "beam", "smiles", "seq"]).to_parquet(a.out, index=False)
    log(f"worker {a.tag}: {len(rows):,} sequences for {i} inputs in {(time.time() - t0) / 60:.1f} min" + (f"; {n_fp32} batches redone in full precision" if n_fp32 else ""))


def free_gpus(min_mb):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        free = [int(x) for x in r.stdout.split()]
    except Exception:  # noqa: BLE001
        free = []
    if not free:
        return [("", 0)]                                 # no GPU: one worker on the CPU (a check of the code, not a run)
    ok = [(str(i), f) for i, f in enumerate(free) if f >= min_mb]
    return ok or [(str(int(np.argmax(free))), max(free))]


def run(a):
    from multiprocessing import Pool
    roots = [r for r in a.input.split(":") if r]
    W = Path(a.work); W.mkdir(parents=True, exist_ok=True)
    sub = Path(a.sub)
    assert sub.is_file(), f"no {sub}"
    ds = Path(a.dataset); bart = Path(a.bart)
    man = json.loads((bart / "bart_manifest.json").read_text())
    cks = [str(bart / c["file"]) for c in man["checkpoints"]][: a.n_ckpt or None]
    assert cks and all(os.path.isfile(c) for c in cks), f"checkpoints missing in {bart}"
    test = a.test or find(roots, "test.parquet", "enveda")
    assert (ds / "fp_full-360m.pt").is_file(), f"{ds}: fp_full-360m.pt missing"
    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    stop_at = time.time() + a.max_minutes * 60
    if a.nb_t0:
        stop_at = min(stop_at, a.nb_t0 + a.deadline_h * 3600 - 180)
    log(f"test {test} | {len(cks)} checkpoints of {bart} | {'scoring rerun' if rerun else 'commit run'} | notebook at "
        f"{(time.time() - a.nb_t0) / 3600 if a.nb_t0 else 0:.2f} h, decoding may run {max(0, stop_at - time.time()) / 60:.1f} min")
    assert stop_at - time.time() > 240, "no time left for the decoder"

    q = W / "queries.parquet"
    if not q.is_file():
        te = pd.read_parquet(test)
        te["molecule_id"] = te.molecule_id.astype(str)
        ids = pd.read_csv(sub, dtype=str).molecule_id.astype(str)
        te = te[te.molecule_id.isin(set(ids))]
        if not rerun and a.commit_limit:
            te = te[te.molecule_id.isin(sorted(te.molecule_id.unique())[: a.commit_limit])]
        te[[c for c in QCOLS if c in te.columns]].to_parquet(q, index=False)
        log(f"queries: {te.molecule_id.nunique()} molecules, {len(te)} spectra")
    if not (W / "fp.npz").is_file():
        import kp_kaggle
        kp_kaggle.fp_logits(q, a.fpcode, [ds / "fp_full-360m.pt"], W / "fp")
    has_fp = set(pd.read_csv(W / "fp.csv", dtype=str).molecule_id.astype(str))

    # ---- one neutral mass per molecule: the median over its spectra with a known adduct, else [M+H]+ / [M-H]-
    sys.path.insert(0, str(a.fpcode))
    from casmi import chem
    Q = pd.read_parquet(q, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode"])
    Q["molecule_id"] = Q.molecule_id.astype(str)
    pm = Q.precursor_mz.to_numpy(np.float64)
    nm = np.asarray(chem.neutral_mass(pm, Q.adduct.to_numpy(object)), np.float64)
    pos = np.array([str(mo) == "positive" or (str(mo) not in ("positive", "negative") and str(ad).strip().endswith("+"))
                    for mo, ad in zip(Q.ionization_mode, Q.adduct)])
    unknown = ~np.isfinite(nm)
    nm = np.where(unknown, np.where(pos, pm - 1.007276, pm + 1.007276), nm)
    t = pd.DataFrame({"mol": Q.molecule_id.to_numpy(), "m": nm, "u": unknown})
    mass_of = t.groupby("mol").m.median().to_dict()
    mass_of.update(t[~t.u].groupby("mol").m.median().to_dict())

    # ---- the formulas
    import c3_bart as B
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    F = np.load(bart / "formulas.npz", allow_pickle=False)
    fkeys, fmass, fnum = F["keys"], F["mass"], F["num"]
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    S["molecule_id"] = S.molecule_id.astype(str)
    lists = {m: [x for x in s.split(";") if x and x != "C"] for m, s in zip(S.molecule_id, S.smiles)}
    jobs, n_list, n_none = [], 0, 0
    for m in S.molecule_id:
        if m not in mass_of or m not in has_fp or not np.isfinite(mass_of[m]):
            continue
        M = mass_of[m]; cand = []
        for s in lists[m][: a.list_formulas]:
            mol = Chem.MolFromSmiles(s)
            fk = B.formula_key(CalcMolFormula(mol)) if mol is not None else None
            if fk is not None and abs(fk[1] - M) <= a.ppm * 1e-6 * M and fk[0] not in cand:
                cand.append(fk[0]); n_list += 1
        lo, hi = np.searchsorted(fmass, [M * (1 - a.ppm * 1e-6), M * (1 + a.ppm * 1e-6)])
        for j in np.arange(lo, hi)[np.argsort(-fnum[lo:hi], kind="stable")]:
            if str(fkeys[j]) not in cand:
                cand.append(str(fkeys[j]))
        n_none += not cand
        jobs += [(m, f, r, M) for r, f in enumerate(cand[: a.formulas], 1)]
    J = pd.DataFrame(jobs, columns=["mol", "formula", "frank", "mass"]).sort_values(["mass", "mol", "frank"], kind="stable").reset_index(drop=True)
    mols = J.mol.drop_duplicates().tolist()
    log(f"{len(mols)} of {len(S)} molecules with a mass, logits and a formula ({n_none} with no formula within {a.ppm} ppm); {len(J)} inputs, "
        f"{len(J) / max(len(mols), 1):.1f} formulas per molecule, {n_list} of them from the list's own structures")
    assert len(J), "no molecule to decode"

    # ---- decode: one worker per free GPU, the molecules dealt in turn (sorted by mass: batches of similar length)
    gpus = free_gpus(a.min_free_mb)
    log("GPUs: " + ", ".join(f"{g or 'cpu'} ({f} MB free)" for g, f in gpus))
    part = {m: i % len(gpus) for i, m in enumerate(mols)}
    procs = []
    for w, (g, free) in enumerate(gpus):
        jw = J[[part[m] == w for m in J.mol]]
        if not len(jw):
            continue
        jw.to_parquet(W / f"jobs_{w}.parquet", index=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                   PYTHONPATH=f"{HERE}:{os.environ.get('PYTHONPATH', '')}")
        cmd = [sys.executable, str(HERE / "c3_bart_kaggle.py"), "worker", "--jobs", W / f"jobs_{w}.parquet", "--fp", W / "fp.npz", "--fp-csv", W / "fp.csv",
               "--out", W / f"rows_{w}.parquet", "--beams", a.beams, "--bs", a.bs if free >= 8000 or not g else max(2, a.bs // 4),
               "--stop-at", f"{stop_at:.0f}", "--tag", w, "--ckpt", *cks]
        procs.append((w, subprocess.Popen(list(map(str, cmd)), env=env)))
    bad = [w for w, p in procs if p.wait() != 0]
    rows = [pd.read_parquet(W / f"rows_{w}.parquet") for w, _ in procs if w not in bad and (W / f"rows_{w}.parquet").is_file()]
    assert rows, f"no worker finished (failed: {bad})"
    if bad:
        log(f"workers {bad} failed: their molecules keep their lists")
    R = pd.concat(rows, ignore_index=True)
    need = J.groupby("mol").size() * len(cks) * a.beams
    got = R.groupby("mol").size()
    done = [m for m in mols if got.get(m, 0) == need[m]]
    R = R[R.mol.isin(set(done))]
    log(f"decoded {len(done)} of {len(mols)} molecules, {len(R):,} sequences")

    # ---- structures, filters, order, insertion
    todo = sorted(set(R.smiles.astype(str)) | {x for m in done for x in lists[m]})
    chunks = [todo[i: i + 2000] for i in range(0, len(todo), 2000)]
    with Pool(max(1, min(os.cpu_count() or 2, 8))) as p:
        info = {s: r for ch, rs in zip(chunks, p.imap(_parse, chunks)) for s, r in zip(ch, rs)}
    out, audit, n_ins = {}, [], 0
    for m, g in R.groupby("mol", sort=False):
        M = mass_of[m]
        have = {info[x][0] for x in lists[m] if info.get(x)}
        g = g.sort_values("seq", ascending=False, kind="stable") if a.order == "seq" else g.sort_values(["beam", "frank", "ck"], kind="stable")
        new, n_valid, n_mass, n_listed = [], 0, 0, 0
        for s, sc, f in zip(g.smiles.astype(str), g.seq, g.formula):
            v = info.get(s)
            if v is None:
                continue
            n_valid += 1
            if abs(v[2] - M) > a.ppm_keep * 1e-6 * M:
                continue
            n_mass += 1
            if v[0] in have:
                n_listed += v[0] not in {x[0] for x in new}
                continue
            have.add(v[0]); new.append((v[0], v[1], float(sc), f))
        new = [x for x in new if x[1] not in lists[m]][: a.k]
        audit += [dict(mol=m, r=r, smiles=x[1], seq=x[2], formula=x[3], n_valid=n_valid, n_mass=n_mass, listed=n_listed, n_list=len(lists[m]))
                  for r, x in enumerate(new, 1)]
        if new:
            lst = merge(lists[m], [x[1] for x in new], a.at, a.mode)
            if lst != lists[m]:
                out[m] = lst; n_ins += sum(x[1] in lst for x in new)
    res = S.copy()
    res["smiles"] = [";".join(out[m]) if m in out else s for m, s in zip(S.molecule_id, S.smiles)]
    dst = W / "submission_c3bart.csv"
    res.to_csv(dst, index=False)
    pd.DataFrame(audit).to_parquet(W / "c3bart_audit.parquet", index=False)
    A = pd.DataFrame(audit)
    per = A.groupby("mol").first() if len(A) else A
    if len(A):
        log(f"per decoded molecule: sequences that are structures {per.n_valid.mean():.0f}, with the right mass {per.n_mass.mean():.1f}; "
            f"new structures offered: median {int(A.groupby('mol').size().median())}; lists that were full (25): {int((per.n_list >= 25).sum())}")
    changed, n = check(sub, dst, a.at)
    shutil.copy(sub, sub.with_name("submission_pre_c3bart.csv"))
    tmp = sub.with_name("submission.c3bart.tmp.csv")
    shutil.copy(dst, tmp)
    os.replace(tmp, sub)
    print(f"C3BART inserted {n_ins} structures in {changed} molecules of {n} from rank {a.at} (mode {a.mode}, k {a.k}, {len(cks)} checkpoints, "
          f"{a.formulas} formulas); ranks 1..{a.at - 1} identical in all", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        for k in ("jobs", "fp", "fp-csv", "out", "tag"):
            ap.add_argument("--" + k, required=True)
        ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--beams", type=int, default=25)
        ap.add_argument("--bs", type=int, default=16); ap.add_argument("--stop-at", type=float, required=True)
        return worker(ap.parse_args(sys.argv[2:]))
    ap.add_argument("--dataset", required=True, help="the casmi26-kp dataset folder (fp_full-360m.pt)")
    ap.add_argument("--fpcode", required=True, help="the folder holding the fingerprint model's casmi package")
    ap.add_argument("--bart", required=True, help="the casmi26-bart dataset folder (bart_manifest.json, bart_*.pt, formulas.npz)")
    ap.add_argument("--sub", default="/kaggle/working/submission.csv"); ap.add_argument("--work", default="/kaggle/working/c3bart")
    ap.add_argument("--input", default="/kaggle/input"); ap.add_argument("--test", default="")
    ap.add_argument("--at", type=int, default=3); ap.add_argument("--k", type=int, default=11)
    ap.add_argument("--mode", default="inter", choices=["inter", "dec", "push"]); ap.add_argument("--order", default="seq", choices=["seq", "beam"])
    ap.add_argument("--formulas", type=int, default=4); ap.add_argument("--list-formulas", type=int, default=1)
    ap.add_argument("--ppm", type=float, default=10.0); ap.add_argument("--ppm-keep", type=float, default=12.0)
    ap.add_argument("--beams", type=int, default=25); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--n-ckpt", type=int, default=0)
    ap.add_argument("--min-free-mb", type=int, default=5000); ap.add_argument("--commit-limit", type=int, default=0)
    ap.add_argument("--nb-t0", type=float, default=0.0, help="the notebook's start (unix time): decoding stops before --deadline-h")
    ap.add_argument("--deadline-h", type=float, default=8.6); ap.add_argument("--max-minutes", type=float, default=45.0)
    a = ap.parse_args()
    assert a.at >= 3, "the probe never touches ranks 1 and 2"
    run(a)


if __name__ == "__main__":
    main()
