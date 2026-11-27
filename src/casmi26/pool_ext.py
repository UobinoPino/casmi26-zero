"""Extend Engine 1's precomputed candidate pool with the structures only Engine 2 holds.

V16's Engine 1 searches casmi26-v2-pool (710,701 structures: training structures + an older COCONUT);
its Engine 2 also searches a larger COCONUT, ChEBI/LIPID MAPS and PubChemLite. casmi26.pool_gap listed
the 471k structures Engine 2 holds and Engine 1 does not (e2_only.parquet). This builds, for them, every
table Engine 1 reads by pool row, with the same functions the engine itself calls for a generated
candidate (Ahmed's casmi / fe_v4 code, imported at run time from the mirrored V16 bundle, never copied
here), then merges them into the base tables in mass order:

  casmi26-v2-pool       pool_meta.parquet, pool_fp.npy, pool_frag_off.npy, pool_frag_mass.npy
  fe_v4/res/analog_struct  pool_hash, pool_num, pool_fvec, pool_elsmi_{buf,off}, pool_coresmi_{buf,off}
  fe_v4/res/frag2       pool_cap, pool_f1_{off,mass}
  fe_v4/res/fragnet     rec_ok, rec_aoff, rec_atom, rec_boff, rec_bond
  popularity prior      pool_lsid, pool_lpmid (PubChem row found by mass window + exact SMILES)

New rows: src 4 (COCONUT), 5 (ChEBI/LIPID MAPS), 6 (PubChemLite), train_sid -1 (no library link),
np_likeness NaN; pid renumbered. No engine feature reads src / np_likeness / pid ranges.

  compute  the new rows' tables (STRUCTS/new_*), plus a fidelity self-test: the same functions rerun
           on a sample of base rows must reproduce the shipped tables, and the popularity lookup must
           reproduce the shipped pool_lsid / pool_lpmid; report.json says whether it passed
  popularity  the new rows' pool_lsid / pool_lpmid by the scorer key (pc_ik14, as V16's popularity prior joins
           its pool rows), with the duplicate-key rule that best reproduces the shipped values on all base rows
  merge    base + new rows of the chosen sources -> OUT/files/<dataset path>, OUT/overrides.txt
           (owner/slug/path=FILE lines for kagglenb prepare --override) and the new pool_meta sha256

    python -m casmi26.pool_ext compute --master M --gap e2_only.parquet --eval splitk_eval.csv --out S --workers 48
    python -m casmi26.pool_ext popularity --master M --new S
    python -m casmi26.pool_ext merge --master M --new S --sources coco,bio,pubchemlite --out O
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

SRC_CODE = {"coco": 4, "bio": 5, "pubchemlite": 6}
PRIORITY = ["coco", "bio", "pubchemlite"]            # a structure in several sources keeps the first
POOL = "casmi26-v2-pool"
RES = "casmi26-v4b-models/code/fe_v4/res"
FIXED = {   # name -> located file suffix (fixed-width per-row arrays)
    "fp": f"{POOL}/pool_fp.npy",
    "hash": f"{RES}/analog_struct/pool_hash.npy",
    "num": f"{RES}/analog_struct/pool_num.npy",
    "fvec": f"{RES}/analog_struct/pool_fvec.npy",
    "cap": f"{RES}/frag2/pool_cap.npy",
    "rec_ok": f"{RES}/fragnet/rec_ok.npy",
    "lsid": "pool_lsid.npy",
    "lpmid": "pool_lpmid.npy",
}
CSR = {     # name -> (offsets suffix, data suffix)
    "f2": (f"{POOL}/pool_frag_off.npy", f"{POOL}/pool_frag_mass.npy"),
    "f1": (f"{RES}/frag2/pool_f1_off.npy", f"{RES}/frag2/pool_f1_mass.npy"),
    "el": (f"{RES}/analog_struct/pool_elsmi_off.npy", f"{RES}/analog_struct/pool_elsmi_buf.npy"),
    "core": (f"{RES}/analog_struct/pool_coresmi_off.npy", f"{RES}/analog_struct/pool_coresmi_buf.npy"),
    "atom": (f"{RES}/fragnet/rec_aoff.npy", f"{RES}/fragnet/rec_atom.npy"),
    "bond": (f"{RES}/fragnet/rec_boff.npy", f"{RES}/fragnet/rec_bond.npy"),
}
META = f"{POOL}/pool_meta.parquet"
BITS = f"{POOL}/fp_bits.npy"
PC = {"mass": "pc_mass.npy", "off": "pc_off.npy", "buf": "pc_smiles.npy", "lsid": "pc_lsid.npy", "lpmid": "pc_lpmid.npy"}
CHECKS = ["key", "formula", "mass", "n_heavy", "fp", "f2", "f1", "hash", "num", "fvec", "el", "core", "cap", "rec"]
PASS = 0.99
POP_PASS = 0.85     # the popularity lookup must reproduce the shipped pool_lsid / pool_lpmid on base rows (a key it
                    # misses leaves that row without a popularity bonus, as 4.4% of the shipped pool already is)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def locate(master: Path, suffix: str) -> Path:
    """The one file under MASTER/datasets whose path ends with SUFFIX."""
    name = suffix.rsplit("/", 1)[-1]
    hits = [Path(d) / name for d, _, fs in os.walk(Path(master) / "datasets", followlinks=True)
            if name in fs and (Path(d) / name).as_posix().endswith("/" + suffix)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{suffix}: {len(hits)} files in {master}/datasets ({[str(h) for h in hits[:4]]})")
    return hits[0]


def code_dir(master: Path) -> Path:
    return locate(master, "casmi26-v4b-models/code/casmi/engine.py").parent.parent


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- workers
_W: dict = {}


def _init(code: str, bits: str, pc: dict | None):
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "numba-pool-ext"))
    for p in (os.path.join(code, "fe_v4"), code):
        if p not in sys.path:
            sys.path.insert(0, p)
    from casmi import chem
    import fragcaps
    from fams import analog_struct, frag2, fragnet
    _W.update(chem=chem, caps=fragcaps, AS=analog_struct, F2=frag2, FN=fragnet, bits=np.load(bits))
    if pc:
        _W["pc"] = {k: np.load(v, mmap_mode="r") for k, v in pc.items() if k in ("mass", "off", "buf")}


def pc_row(smiles: str, mass: float) -> int:
    """Row of the PubChem table (pc_mass sorted, SMILES buffer + offsets) holding exactly this SMILES, or -1."""
    P = _W.get("pc")
    if not P or smiles is None:
        return -1
    M, off, buf = P["mass"], P["off"], P["buf"]
    tol = max(5e-5, 8 * float(np.finfo(M.dtype).eps) * mass)
    a, b = int(np.searchsorted(M, mass - tol, "left")), int(np.searchsorted(M, mass + tol, "right"))
    if b <= a:
        return -1
    t = smiles.encode()
    if buf.dtype.kind == "S":
        hit = np.flatnonzero(np.asarray(buf[a:b]) == t)
        return a + int(hit[0]) if len(hit) else -1
    o = np.asarray(off[a:b + 1], np.int64)
    for c in np.flatnonzero(np.diff(o) == len(t)):
        if bytes(buf[o[c]:o[c + 1]]) == t:
            return a + int(c)
    return -1


def record(s: str) -> dict | None:
    """Every per-row value Engine 1's tables hold, for one standardized SMILES."""
    chem, AS = _W["chem"], _W["AS"]
    key = chem.score_key(s)
    p = chem.mol_props(s)
    fp = chem.raw_fingerprint(s)
    if key is None or p is None or fp is None:
        return None
    f2, f1 = _W["F2"]._gen_frags(s)
    hs, nums, _core_smi, el_smi, s_core = AS.graph_all(s)
    ok, A, B = _W["FN"].pack_record(_W["FN"].mol_record(s))
    return dict(key=key, rkey=chem.raw_key(s), formula=p[0], mass=float(p[1]), n_heavy=int(p[2]),
                fp=np.packbits(fp[_W["bits"]]), f2=np.asarray(f2, np.float32), f1=np.asarray(f1, np.float32),
                hash=np.asarray(hs, np.int64), num=np.asarray(nums, np.int16), fvec=AS.formula_vec(p[0]),
                el=el_smi.encode(), core=s_core.encode(), cap=_W["caps"].caps_of_smiles(s),
                rec_ok=np.uint8(ok), atom=A, bond=B, pc=pc_row(s, float(p[1])))


def _new_chunk(items):
    out = []
    for i, smi in items:
        try:
            s = _W["chem"].standardize_smiles(smi) if isinstance(smi, str) else None
            r = record(s) if s else None
            out.append((i, s, r, "ok" if r else ("standardize" if not s else "rdkit")))
        except Exception as e:                                   # one bad structure never stops the build
            out.append((i, None, None, f"error {type(e).__name__}"))
    return out


def _base_chunk(items):
    out = []
    for i, s in items:
        try:
            out.append((i, _W["chem"].standardize_smiles(s) == s, record(s)))
        except Exception:
            out.append((i, False, None))
    return out


def _chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


# ------------------------------------------------------------------------------------------- compute
def fidelity(master: Path, base: pd.DataFrame, recs: dict, pc_ok: bool) -> dict:
    """Share of sampled base rows whose recomputed value equals the shipped table entry."""
    L = {k: np.load(locate(master, v), mmap_mode="r") for k, v in FIXED.items() if k not in ("lsid", "lpmid")}
    C = {k: (np.load(locate(master, o), mmap_mode="r"), np.load(locate(master, d), mmap_mode="r")) for k, (o, d) in CSR.items()}
    pcl = None
    if pc_ok:
        pcl = {k: np.load(locate(master, PC[k]), mmap_mode="r") for k in ("lsid", "lpmid")}
        L.update({k: np.load(locate(master, FIXED[k]), mmap_mode="r") for k in ("lsid", "lpmid")})
    hit = {c: 0 for c in CHECKS}
    pop = dict(rows=0, shipped_pos=0, agree_lsid=0, agree_lpmid=0, found=0, found_pos=0)
    std_same = 0
    for i, (same, r) in recs.items():
        std_same += bool(same)
        if r is None:
            continue
        row = base.iloc[i]
        seg = lambda k: np.asarray(C[k][1][C[k][0][i]:C[k][0][i + 1]])
        ok = dict(key=r["key"] == row.key, formula=r["formula"] == row.formula, mass=abs(r["mass"] - row.mass) < 1e-6,
                  n_heavy=r["n_heavy"] == row.n_heavy, fp=np.array_equal(r["fp"], L["fp"][i]),
                  f2=np.array_equal(r["f2"], seg("f2")), f1=np.array_equal(r["f1"], seg("f1")),
                  hash=np.array_equal(r["hash"], L["hash"][i]), num=np.array_equal(r["num"], L["num"][i]),
                  fvec=np.array_equal(r["fvec"], L["fvec"][i]), el=r["el"] == seg("el").tobytes(),
                  core=r["core"] == seg("core").tobytes(), cap=np.array_equal(r["cap"], L["cap"][i]),
                  rec=int(r["rec_ok"]) == int(L["rec_ok"][i]) and np.array_equal(r["atom"], seg("atom"))
                  and np.array_equal(r["bond"], seg("bond")))
        for c in CHECKS:
            hit[c] += bool(ok[c])
        if pcl is not None:
            j = r["pc"]
            ls = pcl["lsid"][j] if j >= 0 else 0
            lp = pcl["lpmid"][j] if j >= 0 else 0
            pos = L["lsid"][i] > 0 or L["lpmid"][i] > 0
            pop["rows"] += 1; pop["shipped_pos"] += pos; pop["found"] += j >= 0; pop["found_pos"] += pos and j >= 0
            pop["agree_lsid"] += ls == L["lsid"][i]; pop["agree_lpmid"] += lp == L["lpmid"][i]
    n = len(recs)
    rep = {c: round(hit[c] / n, 4) for c in CHECKS}
    rep["standardize_idempotent"] = round(std_same / n, 4)
    rep["sample"] = n
    if pcl is not None:
        rep["popularity"] = {k: (round(v / max(pop["rows"], 1), 4) if k != "rows" else v) for k, v in pop.items()}
    return rep


def compute(master, gap, eval_csv, out, workers=8, sample=400, limit=0) -> dict:
    master, out = Path(master), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code = code_dir(master)
    bits = locate(master, BITS)
    try:
        pc = {k: str(locate(master, v)) for k, v in PC.items()}
        M = np.load(pc["mass"], mmap_mode="r")
        step = max(1, len(M) // 1_000_000)
        sorted_ = bool(np.all(np.diff(np.asarray(M[::step], np.float64)) >= 0))
        buf = np.load(pc["buf"], mmap_mode="r")
        log(f"PubChem table: {len(M):,} rows, mass {M.dtype} sorted {sorted_}, smiles {buf.dtype} {buf.shape}")
        if not sorted_:
            pc = None
    except FileNotFoundError as e:
        log(f"PubChem table not found ({e}): new rows get popularity 0")
        pc = None
    rep = {"code": str(code), "pubchem_lookup": pc is not None}
    import rdkit
    rep["rdkit"] = rdkit.__version__
    log(f"code {code}; rdkit {rdkit.__version__}")
    base = pd.read_parquet(locate(master, META))
    log(f"base pool {len(base):,} rows, src {base.src.value_counts().to_dict()}")
    ctx = get_context("fork")
    with ctx.Pool(workers, initializer=_init, initargs=(str(code), str(bits), pc)) as P:
        # 1) fidelity: rerun the functions on base rows, compare with the shipped tables
        rng = np.random.default_rng(0)
        ids = np.sort(rng.choice(len(base), min(sample, len(base)), replace=False))
        recs = {}
        for part in P.imap_unordered(_base_chunk, _chunks(list(zip(ids.tolist(), base.smiles.values[ids])), 8)):
            recs.update({i: (same, r) for i, same, r in part})
        _init(str(code), str(bits), None)
        rep["fidelity"] = fidelity(master, base, recs, pc is not None)
        log("fidelity " + json.dumps(rep["fidelity"]))
        pop = rep["fidelity"].get("popularity", {})
        rep["passed"] = all(rep["fidelity"][c] >= PASS for c in CHECKS) \
            and pop.get("agree_lsid", 0) >= POP_PASS and pop.get("agree_lpmid", 0) >= POP_PASS
        # 2) the new rows
        g = pd.read_parquet(gap)
        g["prio"] = g.source.map({s: k for k, s in enumerate(PRIORITY)})
        g = g.sort_values(["prio"], kind="stable").reset_index(drop=True)
        if limit:
            g = g.iloc[:limit]
        log(f"{len(g):,} Engine-2-only structures to build: {g.source.value_counts().to_dict()}")
        res, t0 = [None] * len(g), time.time()
        items = list(zip(range(len(g)), g.smiles.values))
        for n, part in enumerate(P.imap_unordered(_new_chunk, _chunks(items, 200), chunksize=1)):
            for i, s, r, why in part:
                res[i] = (s, r, why)
            if n % 200 == 0:
                log(f"  {min((n + 1) * 200, len(g)):,} / {len(g):,} ({time.time() - t0:.0f}s)")
    why = pd.Series([x[2] for x in res])
    rep["build"] = {s: why[g.source.values == s].value_counts().to_dict() for s in PRIORITY}
    keep = [i for i, x in enumerate(res) if x[1] is not None]
    R = [res[i][1] for i in keep]
    meta = pd.DataFrame({"key": [r["key"] for r in R], "rkey": [r["rkey"] for r in R],
                         "smiles": [res[i][0] for i in keep], "formula": [r["formula"] for r in R],
                         "mass": [r["mass"] for r in R], "n_heavy": [r["n_heavy"] for r in R],
                         "source": g.source.values[keep], "pc_row": [r["pc"] for r in R], "row": np.arange(len(R))})
    # drop what Engine 1 already holds (by its own key), duplicates among the new rows, and structures the
    # base pool's element set / mass range never holds (the engine's tables were built for that range)
    elems = set()
    for f in base.formula.drop_duplicates():
        c = _W["chem"].parse_formula(f)
        elems |= set(c) if c else set()
    in_base = meta.key.isin(set(base.key))
    dup = meta.key.duplicated()
    pf = [_W["chem"].parse_formula(f) for f in meta.formula]
    odd = np.array([c is None or not set(c) <= elems for c in pf]) | (meta.mass < base.mass.min()).values \
        | (meta.mass > base.mass.max()).values | (meta.n_heavy > base.n_heavy.max()).values
    leak = np.zeros(len(meta), bool)
    if eval_csv:
        ev = pd.read_csv(eval_csv)
        ek = set()
        if "smiles" in ev.columns:
            for s in ev.smiles.dropna().unique():
                k = _W["chem"].score_key(s)
                if k:
                    ek.add(k)
        if "inchikey14" in ev.columns:
            ek |= set(ev.inchikey14.dropna().str[:14])
        leak = (meta.key.isin(ek) | meta.rkey.isin(ek)).values
        rep["eval_keys"] = len(ek)
    drop = in_base.values | dup.values | odd | leak
    rep["dropped"] = dict(in_base=int(in_base.sum()), duplicate=int((dup & ~in_base).sum()), odd=int(odd.sum()),
                          eval_answer=int(leak.sum()))
    meta = meta[~drop].reset_index(drop=True)
    R = [R[i] for i in meta.row]
    meta["row"] = np.arange(len(meta))
    rep["new_rows"] = meta.source.value_counts().to_dict()
    log(f"new rows {len(meta):,}: {rep['new_rows']}; dropped {rep['dropped']}")
    if pc:
        L = {k: np.load(pc[k], mmap_mode="r") for k in ("lsid", "lpmid")}
        j = meta.pc_row.values
        for k in ("lsid", "lpmid"):
            meta[k] = np.where(j >= 0, np.asarray(L[k])[np.maximum(j, 0)], 0)
        rep["popularity_found"] = {s: round(float((meta.pc_row[meta.source == s] >= 0).mean()), 4) for s in PRIORITY
                                   if (meta.source == s).any()}
    else:
        meta["lsid"] = 0; meta["lpmid"] = 0
    meta.to_parquet(out / "new_meta.parquet", index=False)
    for k in ("fp", "hash", "num", "fvec", "cap", "rec_ok"):
        np.save(out / f"new_{k}.npy", np.stack([r[k] for r in R]) if R else np.zeros(0))
    for k in ("f2", "f1", "el", "core", "atom", "bond"):
        vals = [np.frombuffer(r[k], np.uint8) if isinstance(r[k], bytes) else r[k] for r in R]
        off = np.zeros(len(vals) + 1, np.int64)
        off[1:] = np.cumsum([len(v) for v in vals])
        np.save(out / f"new_{k}_off.npy", off)
        np.save(out / f"new_{k}_data.npy", np.concatenate(vals) if vals else np.zeros(0))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    log(f"wrote {out}; fidelity passed: {rep['passed']}")
    return rep


# ------------------------------------------------------------------------------------------- popularity
POP_DS = "casmi26-pubchem-popularity-prior"


def key_lookup(sorted_keys, order, values, keys, rule):
    """values[row] of the PubChem row holding each key (b'' never matches): rule 'first' = the lowest row,
    'max' / 'min' = the largest / smallest value among rows sharing the key; 0 when absent. -> (values, found)."""
    q = np.asarray(keys, dtype=sorted_keys.dtype)
    a = np.searchsorted(sorted_keys, q, "left")
    b = np.searchsorted(sorted_keys, q, "right")
    found = (b > a) & (q != b"")
    out = np.zeros(len(q), values.dtype)
    rows = order[np.minimum(a, len(order) - 1)]
    out[found] = values[rows[found]]
    if rule != "first":
        f = max if rule == "max" else min
        for i in np.flatnonzero(found & (b - a > 1)):
            out[i] = f(values[order[a[i]:b[i]]])
    return out, found


def popularity(master, new) -> dict:
    master, new = Path(master), Path(new)
    pop = locate(master, f"{POP_DS}/pool_lsid.npy").parent
    log(f"loading pc_ik14 from {pop}")
    ik = np.load(pop / "pc_ik14.npy")
    t0 = time.time()
    order = np.argsort(ik, kind="stable")
    sk = ik[order]
    del ik
    log(f"sorted {len(sk):,} PubChem keys ({time.time() - t0:.0f}s)")
    pc = {k: np.load(pop / f"pc_{k}.npy") for k in ("lsid", "lpmid")}
    ship = {k: np.load(pop / f"pool_{k}.npy") for k in ("lsid", "lpmid")}
    base = pd.read_parquet(locate(master, META), columns=["key", "smiles"])
    # raw InChIKeys (no tautomer step) of a base sample, for the fallback join; the new rows carry theirs (rkey)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    ids = np.sort(np.random.default_rng(0).choice(len(base), min(30000, len(base)), replace=False))

    def raw(smi):
        m = Chem.MolFromSmiles(smi)
        k = Chem.MolToInchiKey(m) if m is not None else ""
        return k[:14] if k else ""

    enc = lambda xs: np.array([str(x).encode("ascii") if isinstance(x, str) else b"" for x in xs], dtype="S14")
    bkeys, brkeys = enc(base.key.values[ids]), enc([raw(x) for x in base.smiles.values[ids]])
    shipped = {k: v[ids] for k, v in ship.items()}

    def lookup(keys, rkeys, rule, fallback, k):
        v, f = key_lookup(sk, order, pc[k], keys, rule)
        if fallback:
            v2, f2 = key_lookup(sk, order, pc[k], rkeys, rule)
            v = np.where(f, v, v2); f = f | f2
        return v, f

    rep = {}
    for rule in ("first", "max"):
        for fb in (False, True):
            r = {}
            for k in ("lsid", "lpmid"):
                v, f = lookup(bkeys, brkeys, rule, fb, k)
                r[f"agree_{k}"] = round(float(np.mean(v == shipped[k])), 5)
                r["found"] = round(float(f.mean()), 5)
            name = rule + ("+raw" if fb else "")
            rep[name] = r
            log(f"base sample ({len(ids):,} rows), rule {name}: {r}")
    best = max(rep, key=lambda x: rep[x]["agree_lsid"] + rep[x]["agree_lpmid"])
    rule, fb = best.split("+")[0], best.endswith("+raw")
    meta = pd.read_parquet(new / "new_meta.parquet")
    q, rq = enc(meta.key.values), enc(meta.rkey.values)
    found = None
    for k in ("lsid", "lpmid"):
        meta[k], found = lookup(q, rq, rule, fb, k)
    meta.to_parquet(new / "new_meta.parquet", index=False)
    rep_all = json.loads((new / "report.json").read_text())
    rep_all["popularity_by_key"] = {"base_rows": rep, "rule": best,
                                    "new_found": {s: round(float(found[(meta.source == s).values].mean()), 4)
                                                  for s in PRIORITY if (meta.source == s).any()}}
    fid = rep_all["fidelity"]
    rep_all["passed"] = bool(all(fid[c] >= PASS for c in CHECKS) and rep[best]["agree_lsid"] >= POP_PASS
                             and rep[best]["agree_lpmid"] >= POP_PASS)
    (new / "report.json").write_text(json.dumps(rep_all, indent=1, default=str))
    log(f"rule {best}; new rows found {rep_all['popularity_by_key']['new_found']}; passed {rep_all['passed']}")
    return rep_all


# ------------------------------------------------------------------------------------------- merge
def csr_merge(off0, data0, off1, data1, order):
    """Rows of two CSR tables (base then new) in ORDER -> (offsets, data)."""
    off0, off1 = np.asarray(off0, np.int64), np.asarray(off1, np.int64)
    assert off0[-1] == len(data0) and off1[-1] == len(data1), "CSR offsets do not match their data"
    start = np.concatenate([off0[:-1], off1[:-1] + len(data0)])[order]
    lens = np.concatenate([np.diff(off0), np.diff(off1)])[order]
    off = np.zeros(len(order) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    idx = np.repeat(start - off[:-1], lens) + np.arange(off[-1])
    data = np.concatenate([np.asarray(data0), np.asarray(data1).astype(data0.dtype, copy=False)])
    return off, data[idx]


def merge_order(m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
    """Combined rows in ascending mass; the base rows keep their order, a new row of equal mass follows them."""
    return np.argsort(np.concatenate([m0, m1]), kind="stable")


def merge(master, new, sources, out) -> dict:
    master, new, out = Path(master), Path(new), Path(out)
    base = pd.read_parquet(locate(master, META))
    nm = pd.read_parquet(new / "new_meta.parquet")
    sel = nm.source.isin(sources).values
    nm = nm[sel].reset_index(drop=True)
    rows = np.flatnonzero(sel)
    log(f"base {len(base):,} + new {len(nm):,} ({nm.source.value_counts().to_dict()})")
    assert not nm.key.isin(set(base.key)).any() and not nm.key.duplicated().any()
    order = merge_order(base.mass.values, nm.mass.values)
    add = pd.DataFrame({"key": nm.key, "smiles": nm.smiles, "formula": nm.formula, "mass": nm.mass,
                        "n_heavy": nm.n_heavy, "src": nm.source.map(SRC_CODE), "train_sid": -1,
                        "np_likeness": np.nan, "pid": 0})
    meta = pd.concat([base, add.astype(base.dtypes.to_dict())], ignore_index=True).iloc[order].reset_index(drop=True)
    meta["pid"] = np.arange(len(meta), dtype=base.pid.dtype)
    assert np.all(np.diff(meta.mass.values) >= 0) and meta.key.is_unique
    files, ovr = out / "files", []

    def target(suffix):
        src = locate(master, suffix)
        rel = src.relative_to(master / "datasets")
        dst = files / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        ovr.append(f"{rel.as_posix()}={dst.resolve()}")
        return dst

    meta.to_parquet(target(META), index=False)
    for k, suffix in FIXED.items():
        b = np.load(locate(master, suffix), mmap_mode="r")
        if k in ("lsid", "lpmid"):
            n = nm[k].values.astype(b.dtype)
        else:
            n = np.load(new / f"new_{k}.npy")[rows].astype(b.dtype)
        assert len(b) == len(base) and n.shape[1:] == b.shape[1:], (k, b.shape, n.shape)
        np.save(target(suffix), np.concatenate([np.asarray(b), n])[order])
    for k, (so, sd) in CSR.items():
        o0, d0 = np.load(locate(master, so), mmap_mode="r"), np.load(locate(master, sd), mmap_mode="r")
        o1a, d1 = np.load(new / f"new_{k}_off.npy"), np.load(new / f"new_{k}_data.npy")
        lens = np.diff(o1a)[rows]                                # the chosen sources' rows only
        o1 = np.zeros(len(rows) + 1, np.int64); o1[1:] = np.cumsum(lens)
        idx = np.repeat(o1a[rows] - o1[:-1], lens) + np.arange(o1[-1])
        d1 = d1[idx].reshape((-1,) + d0.shape[1:])
        off, data = csr_merge(o0, d0, o1, d1, order)
        np.save(target(so), off)
        np.save(target(sd), data)
    sha = sha256(target_path := files / locate(master, META).relative_to(master / "datasets"))
    (out / "overrides.txt").write_text("\n".join(ovr) + "\n")
    rep = {"rows": len(meta), "base": len(base), "new": nm.source.value_counts().to_dict(), "sources": list(sources),
           "pool_meta_sha256": sha, "pool_meta": str(target_path)}
    (out / "merge.json").write_text(json.dumps(rep, indent=1))
    (out / "pool_meta.sha256").write_text(sha + "\n")
    log(f"merged pool {len(meta):,} rows -> {out}; pool_meta sha256 {sha}")
    return rep


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--master", required=True); c.add_argument("--gap", required=True)
    c.add_argument("--eval", default=None); c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=8); c.add_argument("--sample", type=int, default=400)
    c.add_argument("--limit", type=int, default=0, help="first N structures only (a quick trial)")
    p = sub.add_parser("popularity")
    p.add_argument("--master", required=True); p.add_argument("--new", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--master", required=True); m.add_argument("--new", required=True)
    m.add_argument("--sources", default="coco,bio,pubchemlite"); m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compute":
        r = compute(a.master, a.gap, a.eval, a.out, a.workers, a.sample, a.limit)
        sys.exit(0 if r["passed"] else 3)
    if a.cmd == "popularity":
        sys.exit(0 if popularity(a.master, a.new)["passed"] else 3)
    merge(a.master, a.new, a.sources.split(","), a.out)


if __name__ == "__main__":
    cli()
