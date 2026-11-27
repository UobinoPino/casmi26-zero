"""Simulated [M+H]+ spectra of many structures, from the pipeline's own GLACIER (plan step 4b: the library an encoder
is trained on next to the measured spectra).

  list    the structures, in the order they are simulated (the repo's environment: pandas, RDKit)
            1  every structure of enveda-np-examples, then a sample of enveda-180: they have measured spectra, so the
               simulated ones can be compared with them (how faithful the simulator is, step 4a) without GPU time
            2  COCONUT, the natural products the hidden answers come from, shuffled with a fixed seed; without a
               COCONUT file, the candidate pool (pool_meta.parquet)
          Kept: one fragment, no formal charge, mass 120-1100, elements the judges know; one row per InChIKey first
          block. --skip structs.tsv: the structures an earlier library already holds are left out (an extension). Held-out structures are NOT removed here: whoever trains on the library removes them (splitK).
  run     GLACIER loaded as V16's glb_driver.py loads it (gl_runner.py imported as a module: setup_env, load_model,
          Predictor.predict(jobs, deadline) filling .cache[(smiles, adduct, instrument, CE bucket)] = (m/z, intensity)).
          Every structure is predicted at each CE of --ce as [M+H]+ on the timsTOF token, and the gl_runner merge() of
          those is kept too (what a merged-CE spectrum is compared with). Chunks of --chunk structures, one .npz each,
          written whole or not at all: a stopped job can be queued again as it is. --shard i/n: the chunks i mod n
          (one process per GPU). It starts with a self-check on three known molecules; exit 3 = GLACIER did not load
          or predict as expected (the log then holds the signatures and the head of gl_runner.main to fix it from);
          exit 5 = stopped because its memory grew past --max-rss-gb: run it again, it goes on from the next chunk.
  report  what the folder holds.

chunk_NNNNN.npz   idx (row in structs.tsv), src (0 enveda-np-examples, 1 enveda-180, 2 coconut, 3 pool), ik14, smiles,
                  canon (gl_runner's canonical SMILES), ok (1 = predicted at every CE); spectra as flat arrays:
                  s_row (row in this chunk), s_ce (eV; -1 = the merge), s_off (n + 1 offsets into mz / it),
                  mz (float64), it (float32). Peaks beyond --max-peaks, by intensity, are dropped (n_cut counts them).

  python gl_sim.py list --train train.parquet [--coconut FILE] [--pool pool_meta.parquet] --out structs.tsv
  python gl_sim.py run GL_PKG structs.tsv OUT --site DIR --wheels DIR [--ce 20,40,60] [--hours 6.3] [--shard 0/2]
  python gl_sim.py report OUT
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
import time
import traceback

AD = "[M+H]+"
SRC = {"enveda-np-examples": 0, "enveda-180": 1, "coconut": 2, "pool": 3}
NEED = ("setup_env", "load_model", "Predictor", "smiles_ok", "_CANON", "merge", "ce_bucket", "instr_token")
# name, SMILES, m/z of [M+H]+
CHECK = [("caffeine", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", 195.0877),
         ("quercetin", "O=C1C(O)=C(OC2=CC(O)=CC(O)=C12)C1=CC(O)=C(O)C=C1", 303.0499),
         ("strychnine", "O=C1CC2OCC=C3CN4CCC56C4CC3C2C5N1C1=CC=CC=C16", 335.1754)]
ELEMS = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}


class CheckFailed(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------- list --------
def _struct(smi):
    """(ik14, SMILES without stereo, mass) or None: one fragment, neutral atoms, known elements, mass 120-1100."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog("rdApp.*")
        if not isinstance(smi, str) or not smi or "." in smi or len(smi) > 400:
            return None
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() < 6:
            return None
        for a in m.GetAtoms():
            if a.GetFormalCharge() != 0 or a.GetSymbol() not in ELEMS or a.GetIsotope() != 0:
                return None
        mass = Descriptors.ExactMolWt(m)
        if not 120.0 <= mass <= 1100.0:
            return None
        Chem.RemoveStereochemistry(m)
        key = Chem.MolToInchiKey(m)
        if not key:
            return None
        return key[:14], Chem.MolToSmiles(m), round(float(mass), 5)
    except Exception:
        return None


def _smiles_column(cols):
    low = {c.lower(): c for c in cols}
    for c in ("canonical_smiles", "smiles", "normalized_smiles"):
        if c in low:
            return low[c]
    c = next((low[c] for c in low if "smiles" in c and "2d" not in c and "sugar" not in c), None)
    return c or next((low[c] for c in low if "smiles" in c), None)


def _read(path):
    import pandas as pd
    s = str(path).lower()
    if s.endswith(".parquet"):
        return pd.read_parquet(path)
    sep = "\t" if (".tsv" in s or ".txt" in s) else ","
    head = pd.read_csv(path, sep=sep, nrows=5)
    col = _smiles_column(list(head.columns))
    if col is None:
        raise SystemExit(f"no SMILES column in {path}: {list(head.columns)[:25]}")
    return pd.read_csv(path, sep=sep, usecols=[col], low_memory=False, on_bad_lines="skip")


def make_list(a) -> int:
    import numpy as np
    import pandas as pd
    from multiprocessing import Pool

    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    parts = []                                                    # (source, [smiles]) in simulation order
    try:
        import pyarrow.parquet as pq
        cols = pq.ParquetFile(a.train).schema.names
        lib = next((c for c in ("ingest_lib", "library", "lib") if c in cols), None)
        smi = next((c for c in ("normalized_smiles", "smiles", "canonical_smiles") if c in cols), None)
        if lib is None or smi is None:
            raise KeyError(f"no library or SMILES column in {cols[:30]}")
        tr = pd.read_parquet(a.train, columns=[lib, smi]).dropna(subset=[smi]).drop_duplicates()
        for name, cap in (("enveda-np-examples", None), ("enveda-180", a.n180)):
            s = tr[tr[lib] == name][smi].astype(str).drop_duplicates().tolist()
            s = [s[i] for i in rng.permutation(len(s))]
            parts.append((name, s if cap is None else s[:cap]))
            print(f"{name}: {len(s)} distinct SMILES in the training file, {len(parts[-1][1])} listed", flush=True)
    except Exception as e:
        print(f"WARNING: the structures with measured spectra are not listed ({e!r})", flush=True)
    big = None
    if a.coconut and os.path.exists(a.coconut):
        try:
            df = _read(a.coconut)
            col = _smiles_column(list(df.columns))
            big = ("coconut", df[col].dropna().astype(str).drop_duplicates().tolist())
            print(f"coconut: {a.coconut}, column {col}, {len(big[1])} distinct SMILES, e.g. {big[1][:2]}", flush=True)
        except BaseException as e:
            print(f"WARNING: the COCONUT file could not be read ({e!r})", flush=True)
    if big is None and a.pool and os.path.exists(a.pool):
        try:
            df = pd.read_parquet(a.pool, columns=["smiles"])
            big = ("pool", df.smiles.dropna().astype(str).drop_duplicates().tolist())
            print(f"no COCONUT structures: the candidate pool {a.pool}, {len(big[1])} distinct SMILES", flush=True)
        except Exception as e:
            print(f"WARNING: the pool could not be read ({e!r})", flush=True)
    if big is None:
        print("no COCONUT file and no pool: only the structures with measured spectra are listed", flush=True)
    else:
        s = big[1]
        s = [s[i] for i in rng.permutation(len(s))][: int(a.max * 1.6)]     # the filter and the keys drop some
        parts.append((big[0], s))
    seen, rows = set(), []
    for f in (a.skip or []):                                      # an earlier library's list: its structures are left out
        n0 = len(seen)
        with open(f, encoding="utf-8") as fh:
            seen.update(line.split("\t")[2] for line in fh if line.count("\t") == 4)
        print(f"skip: {len(seen) - n0} structures already listed in {f}", flush=True)
    with Pool(max(1, a.procs)) as p:
        for name, smiles in parts:
            n0 = len(rows)
            for r in p.imap(_struct, smiles, chunksize=500):
                if r is None or r[0] in seen:
                    continue
                if name in ("coconut", "pool") and len(rows) >= a.max:
                    break
                seen.add(r[0])
                rows.append((SRC[name], r[0], r[1], r[2]))
            print(f"{name}: {len(rows) - n0} of {len(smiles)} kept ({time.time() - t0:.0f}s)", flush=True)
    if not rows:
        raise SystemExit("no structure survived the filter")
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, (src, ik, smi, mass) in enumerate(rows):
            f.write(f"{i}\t{src}\t{ik}\t{mass}\t{smi}\n")
    os.replace(tmp, a.out)
    by = {k: sum(1 for r in rows if r[0] == v) for k, v in SRC.items()}
    info = dict(n=len(rows), by_source=by, seed=a.seed, mass=[min(r[3] for r in rows), max(r[3] for r in rows)])
    with open(a.out + ".json", "w") as f:
        json.dump(info, f)
    print("LIST", json.dumps(info), flush=True)
    return 0


def read_structs(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 5:
                rows.append((int(p[0]), int(p[1]), p[2], p[4]))
    return rows


# ----------------------------------------------------------------------------------------------------- run --------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_gl(pkg):
    """gl_runner.py of the package as a module (as V16's glb_driver.py does)."""
    spec = importlib.util.spec_from_file_location("gl_runner", os.path.join(pkg, "gl_runner.py"))
    G = importlib.util.module_from_spec(spec)
    sys.modules["gl_runner"] = G
    spec.loader.exec_module(G)
    miss = [n for n in NEED if not hasattr(G, n)]
    if miss:
        raise CheckFailed(f"gl_runner.py lacks {miss}: not the runner this driver was written for")
    return G


def describe(G, log):
    for n in ("setup_env", "load_model", "smiles_ok", "merge", "ce_bucket", "instr_token"):
        try:
            log(f"gl_runner.{n}{inspect.signature(getattr(G, n))}")
        except Exception as e:
            log(f"gl_runner.{n}: signature unreadable ({e!r})")
    try:
        log(f"gl_runner.Predictor{inspect.signature(G.Predictor.__init__)} predict{inspect.signature(G.Predictor.predict)}")
    except Exception as e:
        log(f"gl_runner.Predictor: signature unreadable ({e!r})")
    log(f"gl_runner.SUM_CE {getattr(G, 'SUM_CE', None)!r}")


def dump_main(G, log):
    try:
        src = inspect.getsource(G.main)
        log("gl_runner.main, for the fix:\n" + src[:6000])
    except Exception as e:
        log(f"gl_runner.main unreadable ({e!r})")


def pair(v):
    """A cache or merge() value as (m/z float64, intensity float64), or None."""
    import numpy as np
    if v is None:
        return None
    mz, it = np.asarray(v[0], dtype=np.float64).ravel(), np.asarray(v[1], dtype=np.float64).ravel()
    if mz.size == 0 or mz.size != it.size or not (np.isfinite(mz).all() and np.isfinite(it).all()):
        return None
    if mz.min() <= 0 or it.min() < 0 or it.max() <= 0:
        return None
    return mz, it


def canon_of(G, smi):
    try:
        v = G._CANON.get(smi)
        return v[0] if isinstance(v, (tuple, list)) and isinstance(v[0], str) else smi
    except Exception:
        return smi


def accept(G, smi):
    try:
        r = G.smiles_ok(smi)
        return bool(r[0] if isinstance(r, (tuple, list)) else r)
    except Exception:
        return False


def selfcheck(G, pred, ins, ces, log):
    import numpy as np
    good = [(n, s, mh) for n, s, mh in CHECK if accept(G, s)]
    if len(good) < 2:
        raise CheckFailed(f"smiles_ok accepted {len(good)} of {len(CHECK)} known molecules")
    jobs = {(s, AD, ins, ce) for _, s, _ in good for ce in ces}
    t0 = time.time()
    if not pred.predict(jobs, time.time() + 900.0):
        raise CheckFailed("predict() returned False on the self-check")
    n_ok = 0
    for name, s, mh in good:
        raw = [pred.cache.get((s, AD, ins, ce)) for ce in ces]
        sp = [pair(v) for v in raw]
        if any(v is None for v in sp):
            log(f"self-check {name}: {sum(v is None for v in sp)} of {len(ces)} CEs without a spectrum "
                f"(cache value: {type(raw[0]).__name__} {str(raw[0])[:200]})")
            continue
        top = max(float(v[0].max()) for v in sp)
        if top > mh + 2.5:
            raise CheckFailed(f"{name}: a predicted peak at m/z {top:.3f}, above [M+H]+ {mh}: not an [M+H]+ spectrum")
        mg = pair(G.merge(raw))
        if mg is None:
            raise CheckFailed(f"{name}: merge() of the per-CE spectra is not a spectrum")
        mid = sp[len(sp) // 2]
        o = np.argsort(-mid[1])[:6]
        log(f"self-check {name} [M+H]+ {mh}: peaks per CE {[int(v[0].size) for v in sp]}, merged {int(mg[0].size)}; "
            f"strongest at CE {ces[len(ces) // 2]:g}: " + ", ".join(f"{mid[0][i]:.3f} ({mid[1][i] / mid[1].max():.2f})" for i in o))
        n_ok += 1
    if n_ok < 2:
        raise CheckFailed(f"only {n_ok} known molecules predicted at every CE")
    return f"SELFCHECK OK: {n_ok} molecules, {len(jobs)} predictions in {time.time() - t0:.1f}s"


def save_chunk(path, rows, ok, canon, spectra, meta):
    """rows: [(idx, src, ik14, smiles)]; spectra: [(row, ce, mz, it)]."""
    import numpy as np
    off, mzs, its = [0], [], []
    for _, _, mz, it in spectra:
        mzs.append(mz); its.append(it); off.append(off[-1] + mz.size)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, idx=np.array([r[0] for r in rows], np.int64), src=np.array([r[1] for r in rows], np.int8),
            ik14=np.array([r[2] for r in rows]), smiles=np.array([r[3] for r in rows]), canon=np.array(canon),
            ok=np.array(ok, np.int8), s_row=np.array([s[0] for s in spectra], np.int32),
            s_ce=np.array([s[1] for s in spectra], np.float32), s_off=np.array(off, np.int64),
            mz=np.concatenate(mzs).astype(np.float64) if mzs else np.zeros(0, np.float64),
            it=np.concatenate(its).astype(np.float32) if its else np.zeros(0, np.float32), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def rss_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # Linux: kB
    except Exception:
        return 0.0


def dir_gb(d):
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".npz")) / 2 ** 30


def run(a) -> int:
    import numpy as np
    t_start = time.time()
    deadline = t_start + a.hours * 3600.0
    si, sn = (int(x) for x in a.shard.split("/"))
    tag = f"gl_sim {si}/{sn}"

    def log(*x):
        print(f"[{tag} {time.time() - t_start:7.0f}s]", *x, flush=True)

    os.makedirs(a.out, exist_ok=True)
    rows = read_structs(a.structs)
    nchunk = math.ceil(len(rows) / a.chunk)
    mine = [c for c in range(nchunk) if c % sn == si]
    log(f"{len(rows)} structures, {nchunk} chunks of {a.chunk}, this process {len(mine)}; budget {a.hours} h")
    G = None
    try:
        G = load_gl(a.pkg)
        describe(G, log)
        if a.fake:
            pred = G.Predictor(None, "cpu", a.bs, log)
            dev = "fake"
        else:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            ns = argparse.Namespace(pkg=a.pkg, site=a.site, wheels=a.wheels, any_rdkit=True, ckpt=None, device=a.device)
            rd = G.setup_env(ns, log)
            import torch
            dev = a.device
            if dev.startswith("cuda") and not torch.cuda.is_available():
                raise CheckFailed("no GPU visible to torch")
            model = G.load_model(os.path.abspath(a.pkg), dev, log)
            pred = G.Predictor(model, dev, a.bs, log)
            log(f"model loaded on {dev} (rdkit {rd}, torch {torch.__version__}), gl_runner.py {sha256(os.path.join(a.pkg, 'gl_runner.py'))[:12]}")
        try:
            ins = G.instr_token(dict(instrument="timsTOF", adduct=AD, mode="positive"))
        except Exception as e:
            log(f"instr_token failed ({e!r}): QTOF"); ins = "QTOF"
        ces = sorted({float(G.ce_bucket(float(x))) for x in a.ce.split(",") if x.strip()})
        if not ces or not all(math.isfinite(c) for c in ces):
            raise CheckFailed(f"CE buckets {ces} from --ce {a.ce}")
        log(f"instrument token {ins!r}, CE buckets {ces}")
        log(selfcheck(G, pred, ins, ces, log))
        pred.cache.clear()
    except BaseException as e:
        log("SELFCHECK FAILED:", repr(e)[:500])
        log(traceback.format_exc()[-3000:])
        if G is not None:
            dump_main(G, log)
        return 3
    open(os.path.join(a.out, f"selfcheck_ok.{si}"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta = dict(adduct=AD, instrument=ins, ces=ces, max_peaks=a.max_peaks, gl_pkg=os.path.abspath(a.pkg), device=dev)
    n_done = n_struct = n_fail = bad_run = 0
    t_loop = time.time()
    status = "all chunks done"
    for c in mine:
        path = os.path.join(a.out, f"chunk_{c:05d}.npz")
        if os.path.exists(path):
            continue
        if time.time() > deadline - 60:
            status = "budget"; break
        if n_done % 10 == 0 and dir_gb(a.out) > a.max_gb:
            status = f"the folder holds more than {a.max_gb} GB"; break
        if n_done and rss_gb() > a.max_rss_gb:           # the runner keeps what it computed: start again, lighter
            status = "memory"; break
        part = rows[c * a.chunk:(c + 1) * a.chunk]
        t0 = time.time()
        try:
            good = [accept(G, r[3]) for r in part]
            jobs = {(r[3], AD, ins, ce) for r, g in zip(part, good) if g for ce in ces}
            if jobs and not pred.predict(jobs, deadline):
                status = "budget"; break
            ok, canon, spectra, n_cut = [], [], [], 0
            for i, (r, g) in enumerate(zip(part, good)):
                raw = [pred.cache.get((r[3], AD, ins, ce)) for ce in ces] if g else [None]
                sp = [pair(v) for v in raw]
                canon.append(canon_of(G, r[3]) if g else "")
                if any(v is None for v in sp):
                    ok.append(0); continue
                mg = pair(G.merge(raw)) if len(sp) > 1 else sp[0]
                if mg is None:
                    ok.append(0); continue
                ok.append(1)
                for ce, v in list(zip(ces, sp)) + [(-1.0, mg)]:
                    mz, it = v
                    if mz.size > a.max_peaks:
                        keep = np.sort(np.argsort(-it)[:a.max_peaks]); n_cut += mz.size - keep.size
                        mz, it = mz[keep], it[keep]
                    spectra.append((i, ce, mz, it))
            save_chunk(path, part, ok, canon, spectra, dict(meta, n_cut=int(n_cut)))
            bad_run = 0
        except Exception as e:
            n_fail += 1; bad_run += 1
            log(f"chunk {c} FAILED: {e!r}"[:400])
            log(traceback.format_exc()[-1500:])
            if bad_run >= 3:
                status = "three chunks in a row failed"; break
            time.sleep(30)
            continue
        finally:
            pred.cache.clear()
        n_done += 1; n_struct += sum(ok)
        rate = n_struct / max(time.time() - t_loop, 1e-9)
        if n_done <= 3 or n_done % 10 == 0:
            log(f"chunk {c}: {sum(ok)} of {len(part)} structures, {len(spectra)} spectra, {time.time() - t0:.0f}s | "
                f"{n_struct} structures so far, {rate:.1f}/s, about {int(rate * max(deadline - time.time(), 0))} more by the deadline")
    log(f"END ({status}): {n_done} chunks, {n_struct} structures, {n_fail} failed chunks, {rss_gb():.1f} GB of memory at most, "
        f"{(time.time() - t_start) / 3600:.2f} h")
    return 5 if status == "memory" else 0 if status in ("all chunks done", "budget") else 4


# -------------------------------------------------------------------------------------------------- report --------
def report(a) -> int:
    import numpy as np
    files = sorted(f for f in os.listdir(a.out) if f.startswith("chunk_") and f.endswith(".npz"))
    n = ok = nspec = npk = 0
    by = {}
    meta = {}
    for f in files:
        z = np.load(os.path.join(a.out, f))
        n += z["idx"].size; ok += int(z["ok"].sum()); nspec += z["s_row"].size; npk += z["mz"].size
        for s in np.unique(z["src"][z["ok"] == 1]):
            by[int(s)] = by.get(int(s), 0) + int(((z["src"] == s) & (z["ok"] == 1)).sum())
        meta = json.loads(str(z["meta"]))
    names = {v: k for k, v in SRC.items()}
    out = dict(chunks=len(files), structures=n, simulated=ok, by_source={names[k]: v for k, v in sorted(by.items())},
               spectra=nspec, peaks_per_spectrum=round(npk / max(nspec, 1), 1), gb=round(dir_gb(a.out), 2),
               ces=meta.get("ces"), instrument=meta.get("instrument"))
    print("GLSIM", json.dumps(out), flush=True)
    return 0


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--train", required=True); p.add_argument("--coconut", default=None); p.add_argument("--pool", default=None)
    p.add_argument("--out", required=True); p.add_argument("--max", type=int, default=400000)
    p.add_argument("--n180", type=int, default=3000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--skip", action="append", default=None, help="structs.tsv of an earlier library (repeatable)")
    r = sub.add_parser("run")
    r.add_argument("pkg"); r.add_argument("structs"); r.add_argument("out")
    r.add_argument("--site", default=None); r.add_argument("--wheels", default=None); r.add_argument("--device", default="cuda")
    r.add_argument("--ce", default="20,40,60"); r.add_argument("--chunk", type=int, default=500)
    r.add_argument("--shard", default="0/1"); r.add_argument("--hours", type=float, default=6.3)
    r.add_argument("--bs", type=int, default=32); r.add_argument("--max-peaks", type=int, default=150)
    r.add_argument("--max-gb", type=float, default=8.0); r.add_argument("--max-rss-gb", type=float, default=40.0)
    r.add_argument("--fake", action="store_true")
    q = sub.add_parser("report")
    q.add_argument("out")
    a = ap.parse_args(argv)
    return {"list": make_list, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(cli())
