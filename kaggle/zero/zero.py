"""The submission kernel of the new pipeline (internet off): casmi26.zero.infer on the competition's test.parquet.

Attached through the kernel's metadata, which scripts/ship_zero.sh writes:
  the competition data
  casmi26-code      the casmi26 wheel
  casmi26-wheels    rdkit, built for this image's Python
  casmi26-zero      the pack of cluster/zero_pack.sh: the encoder, the two rankers, the known structures, the training
                    spectra the library compares with, and the lists the cluster made of the visible test
  casmi26-zero-db   pubchem_smiles.parquet, the table the bench ranked (the lists main, derived, chain and chain4)
  casmi26-zero-docs docs.parquet of cluster/zero_docs.sh, only with DOCS: how documented PubChem's structures are
  casmi26-zero-extlib  the bank of cluster/zero_extlib.sh, only with EXT: public spectral libraries outside the
                    training file (casmi26.zero.extlib), whose structures join the known ones and whose spectra give the
                    library columns of the K candidates the training file never measured
  casmi26-zero-isdb the bank of cluster/zero_isdb.sh (ZISDB_UPLOAD=1), only with ISDB: ISDB-LOTUS, spectra CFM-ID
                    predicted for LOTUS's natural products (casmi26.zero.isdb)
LIST says which list is written: main (the gate over the known structures and PubChem), known (the known structures
alone, by their ranker), library (only the candidates with a reference spectrum, by its similarity) or derived (main
with the derivatives of known structures, lane 4, as a third set of the gate); chain and chain4 are main and derived
through the gate that reads the sets, for a pack that holds a chain (cluster/zero_pack.sh with ZPACK_GATE); pub is main
with the public column after the K ranker, for a pack that holds one (ZPACK_PUB=1); chainpub and chain4pub are chain and
chain4 with that column, for a pack that holds both. PACK is the pack's dataset.
Lane 5 (casmi26.zero.lane5) is the generator that writes structures from the encoder's bits; its weights are the
dataset casmi26-zero-gen (cluster/zero_gen_pack.sh) and a kernel that has it runs with a GPU. gen is the writings
alone; a list's name followed by g (chain4g) is that list with each molecule's first TAKE writings from place AT on
(the rule gen worth measures on the bench; with SURE, the molecules whose first writing has that probability or more
take SURE_TAKE writings from place SURE_AT on instead, and TAKE may be 0). The list the writings come into is made on the CPU, as its own kernel
makes it, and compared with the cluster's before they come in.
scripts/ship_zero.sh sets LIST, PACK, AT, TAKE, the three of SURE, WIDTH (the beam's width) and RERANK (0 or more: a molecule's
writings are ordered by what the encoder says of each, plus that much of the generator's own log-probability).
AFTER names steps of casmi26.zero.after (net,uniq / adducts,synth) that order the finished list again by evidence no
ranker reads; the list compared with the cluster's is then the one the gate left, before those steps. The step fr325
needs the public dataset of FR 3-25 (casmi26.zero.fr325), found under the input by its pinned hashes.
MASS and DOCS are evidence weighed into every candidate's chance before the list is cut (casmi26.zero.evid): the weight
of the candidate's mass error against the instrument's, and the weight of its documentation in PubChem inside the sets
K and P ("0.3", or "K:0.2,P:0.4"). The list compared with the cluster's is then the one without them.
NP is evidence of the same kind (casmi26.zero.nplike): how much a candidate looks like a natural product by RDKit's
NP-likeness, weighed inside the sets ("0.5": every set, or "P:1,K:0.5"). The scorer is tried at the kernel's first
lines, in the fast commit too: a kernel whose RDKit has none stops there, where its log can be read.
ISO names the simulators the step iso of AFTER reads (casmi26.zero.isosim: glacier, iceberg, s or a combination like
glacier+s): the isomers of a list's first, from the place 2 on, ordered again by their similarity to the spectra GLACIER
or ICEBERG predicted (the stores casmi26-zero-glacier and casmi26-zero-iceberg, cluster/zero_simup.sh) and S3's, with
the weight ISO_W (0: the module's own).
ISDB is the weight of ISDB-LOTUS inside the set K (casmi26.zero.isdb): a known candidate takes ISDB x its best
similarity to its predicted spectrum, weighed in where NP is. The list compared with the cluster's is then the one without it.
NET_W is the weight of the step net of AFTER (0: the module's own, casmi26.zero.after.NET_W).
EXT reads the public libraries: the sets change, so the list is not compared with the cluster's (the cluster made its
lists without them).
FAST is the fast commit: outside Kaggle's scoring run the kernel checks what it attaches and writes as its submission
the list the cluster rehearsed on the visible test with this pack (rehearsal_<list>.csv), in minutes; the scoring run
makes the list itself. Its log cannot be read: nothing of that run is checked before the board's number.

A molecule that breaks a step loses that step and is counted. A step that breaks as a whole stops the run: the log of
a scoring run cannot be read, so a list that lacks one of its lanes would be taken on the board for the pipeline's
worth. No other pipeline stands behind this one. On the visible test the lists are compared with the ones the cluster
made of the same file with the same pack: there they must be the same.

Kaggle stops a notebook at nine hours and gives no score. The run is held to HOURS, counted from the kernel's first
line: when that is short, the candidates' pieces and lane 4 are stopped where they are (casmi26.zero.infer says what
is cut first), the molecules not reached are listed without that step, and the log says so (ZINFER TIME SHORT). On
the visible test nothing may be cut: scripts/ship_zero.sh refuses a run that was. Lane 5 has the last GEN_HOURS of
that time for itself. If lane 5 breaks as a whole inside chain4g, the chain4 list stands as it was written and the log
says FALLBACK; the visible run without a GPU stops at its first line instead, before the hours of the other lanes.
"""

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

T0 = time.time()
LIST = "main"
PACK = "casmi26-zero"
AT = 3                                                                      # lane 5 in a list: its first writing's place ...
TAKE = 3                                                                    # ... and how many writings come in
SURE = 0.0                                                                  # from this probability of its first writing the generator is sure (0: not read)
SURE_AT = 1                                                                 # ... and then SURE_TAKE writings come in from place SURE_AT on
SURE_TAKE = 1
WIDTH = 256                                                                 # the beam of lane 5 (the bench's writings: 256)
RERANK = -1.0                                                               # 0 or more: the writings are ordered by the encoder's match + this much of G's own
AFTER = ""                                                                  # steps after the gate (casmi26.zero.after), like "net,uniq"
MASS = 0.0                                                                  # the weight of the mass evidence (casmi26.zero.evid; 0: not read)
DOCS = ""                                                                   # the documentation's weight inside K and P: "0.3", "K:0.2,P:0.4" ("": not read)
NP = ""                                                                     # the NP-likeness' weight inside the sets: "0.5", "P:1,K:0.5" ("": not read)
NET_W = 0.0                                                                 # the weight of the step net of AFTER (0: casmi26.zero.after.NET_W)
EXT = False                                                                 # the public libraries of casmi26-zero-extlib (False: not read)
ISDB = 0.0                                                                  # the weight of ISDB-LOTUS inside K (casmi26-zero-isdb; 0: not read)
ISO = ""                                                                    # the simulators of the step iso of AFTER: "glacier", "glacier+iceberg+s" ...
ISO_W = 0.0                                                                 # the weight of the step iso (0: casmi26.zero.isosim.SHIP_W)
HOLD = False                                                                # lane 5's beam held to the query's mass (casmi26.zero.massbeam)
CONDS = 1                                                                   # conditions lane 5 writes a molecule from (1: the whole ensemble's bits alone)
FAST = False                                                                # the fast commit: outside the scoring run, the cluster's rehearsed list
GEN = "casmi26-zero-gen"                                                    # the generator's dataset
GEN_HOURS = 1.5                                                             # of HOURS, what is kept for lane 5 (ship_zero.sh --gen-hours)
INSIDE = LIST == "chain5"                                                   # lane 5 inside chain4: the writings join the set D, the rankers read them
LANE5 = LIST == "gen" or LIST.endswith("g") or INSIDE                       # a list with lane 5: gen, chain5, or another list's name and a g
BASE = None if LIST == "gen" else "chain4" if INSIDE else LIST[:-1] if LANE5 else LIST   # the list casmi26.zero.infer writes (None: none)
RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
HOURS = float(os.environ.get("ZERO_HOURS", 8.0))                            # (the variable: a rehearsal of a run that is short of time)
INPUT = Path(os.environ.get("ZERO_INPUT", "/kaggle/input"))                 # (the two variables: a rehearsal off Kaggle)
OUT = Path(os.environ.get("ZERO_OUT", "/kaggle/working")) / "submission.csv"


def under(name: str) -> list[Path]:
    """The folders of one of our datasets, wherever Kaggle mounts it."""
    return sorted(p for p in INPUT.rglob(name) if p.is_dir())


wheels = sorted({str(w) for name in ("casmi26-code", "casmi26-wheels") for root in under(name) for w in root.rglob("*.whl")})
if not wheels:
    raise RuntimeError(f"no wheel under {INPUT}: attach casmi26-code and casmi26-wheels")
print("Installing:", *(Path(w).name for w in wheels), sep="\n  ")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
importlib.invalidate_caches()

import casmi26  # noqa: E402
import lightgbm  # noqa: E402
import numpy  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

root = Path(casmi26.__file__).parent
names = sorted(p.relative_to(root.parent).as_posix() for p in root.rglob("*.py"))
code = hashlib.md5("\n".join(f"{n} {hashlib.md5((root.parent / n).read_bytes()).hexdigest()}" for n in names).encode()).hexdigest()[:12]
print(f"casmi26 {version('casmi26')} | rdkit {version('rdkit')} | torch {torch.__version__} | lightgbm {lightgbm.__version__} | "
      f"numpy {numpy.__version__} | pandas {pd.__version__} | pyarrow {pyarrow.__version__} | python {sys.version.split()[0]} | "
      f"{os.cpu_count()} cores", flush=True)
print(f"ZINFER code {code} ({len(names)} modules)", flush=True)      # scripts/ship_zero.sh compares it with the wheel it built

packs = sorted({p.parent for folder in under(PACK) for p in folder.rglob("enc_all.pt")})
if not packs:
    raise RuntimeError(f"no enc_all.pt under a dataset called {PACK}: attach the pack of cluster/zero_pack.sh")
pack = packs[0]
note = json.loads((pack / "pack.json").read_text()) if (pack / "pack.json").exists() else {}
wrong = [name for name, f in (note.get("files") or {}).items() if not (pack / name).exists() or (pack / name).stat().st_size != f["bytes"]]
if wrong or not note.get("files"):
    raise RuntimeError(f"the pack on Kaggle is not as the cluster wrote it: {wrong or 'no pack.json'}")
print(f"ZINFER pack {PACK} of {note.get('made')} (commit {note.get('commit') or 'unknown'}): {len(note['files'])} files, each of the size "
      f"the cluster wrote", flush=True)

weights = None
if LANE5:
    found = sorted(p for folder in under(GEN) for p in folder.rglob("gen.pt"))
    if not found:
        raise RuntimeError(f"no gen.pt under a dataset called {GEN}: attach the generator of cluster/zero_gen_pack.sh")
    weights = found[0]
    gnote = json.loads((weights.parent / "gen.json").read_text()) if (weights.parent / "gen.json").exists() else {}
    if gnote.get("bytes") != weights.stat().st_size:
        raise RuntimeError(f"the generator on Kaggle is not as the cluster wrote it: {weights.stat().st_size:,} bytes, gen.json says {gnote.get('bytes')}")
    gpu = None
    try:
        if torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.float16):
                float((torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum())
            gpu = f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}"
    except Exception as err:  # noqa: BLE001
        print(f"ZINFER the GPU does not answer ({type(err).__name__}: {err})", flush=True)
    print(f"ZINFER generator {GEN} of {gnote.get('made')} ({gnote.get('what')}): gen.pt of the size the cluster wrote, "
          f"{weights.stat().st_size / 1e6:.0f} MB, md5 {gnote.get('md5')} | GPU: {gpu or 'NONE'}", flush=True)
    if gpu is None and not RERUN:
        raise RuntimeError("no GPU that torch can use: lane 5 needs one (the kernel's metadata: enable_gpu)")
    DEV = "cuda" if gpu else "cpu"

pubchem = sorted(p for folder in under("casmi26-zero-db") for p in folder.rglob("pubchem_smiles*.parquet"))
if BASE in ("main", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub"):
    if not pubchem:
        raise RuntimeError(f"no pubchem_smiles.parquet under casmi26-zero-db: the list {BASE} needs it")
    rows, want = pq.ParquetFile(pubchem[0]).metadata.num_rows, (note.get("pubchem") or {}).get("rows")
    print(f"ZINFER PubChem table: {rows:,} structures, " + ("the bench's table" if rows == want else f"NOT the bench's table ({want})"),
          flush=True)

docs = None
if DOCS:
    found = sorted(p for folder in under("casmi26-zero-docs") for p in folder.rglob("docs.parquet"))
    if not found:
        raise RuntimeError("no docs.parquet under a dataset called casmi26-zero-docs: attach the table of cluster/zero_docs.sh")
    docs = found[0]
    md = pq.ParquetFile(docs).metadata
    print(f"ZINFER documentation table: {md.num_rows:,} structures in {md.num_row_groups:,} row groups", flush=True)

extlib = None
if EXT:
    # casmi26-zero-extcat (scripts/ship_zero.sh --extcat): the same bank with the structure catalogs among the known ones
    found = [sorted(p.parent for folder in under(name) for p in folder.rglob("ext_meta.json")) for name in ("casmi26-zero-extcat", "casmi26-zero-extlib")]
    found = found[0] or found[1]
    if not found:
        raise RuntimeError("no ext_meta.json under a dataset called casmi26-zero-extcat or casmi26-zero-extlib: attach the bank of cluster/zero_extlib.sh")
    extlib = found[0]
    em = json.loads((extlib / "ext_meta.json").read_text())
    print(f"ZINFER external library table: {em['spectra']:,} spectra of {em['molecules']:,} molecules ({', '.join(em['libs'])})", flush=True)
    if em.get("catalogs"):
        c = em["catalogs"]
        print(f"ZINFER structure catalogs among the known structures: {c['known_after']:,} extra structures ("
              + ", ".join(f"{k} +{v['added']:,}" for k, v in c["catalogs"].items()) + ")", flush=True)

isdb = None
if ISDB:
    found = sorted(p.parent for folder in under("casmi26-zero-isdb") for p in folder.rglob("isdb_meta.parquet"))
    if not found:
        raise RuntimeError("no isdb_meta.parquet under a dataset called casmi26-zero-isdb: attach the bank of cluster/zero_isdb.sh")
    isdb = found[0]
    print(f"ZINFER ISDB bank: {pq.ParquetFile(isdb / 'isdb_meta.parquet').metadata.num_rows:,} predicted spectra", flush=True)

from casmi26.paths import data_dir  # noqa: E402
from casmi26.zero import after as zafter  # noqa: E402
from casmi26.zero import infer  # noqa: E402
from casmi26.zero import nplike  # noqa: E402

if NP:                                                        # the scorer, tried where the log can be read: this image's RDKit must have it
    np_w = nplike.parse(NP)
    there = pack / f"rehearsal_{BASE}.csv"
    tried = (pd.read_csv(there)["smiles"].astype(str).str.split(";").str[0].tolist() if BASE and there.exists() else [])[:2000]
    tried = tried or ["CC(=O)Oc1ccccc1C(=O)O", "COc1cc(C=CC(=O)O)ccc1O"]
    t_np = time.time()
    got = nplike.scores(tried, os.cpu_count() or 4)
    if not numpy.isfinite(got).any():
        raise RuntimeError("RDKit's NP-likeness gave no number: this image's RDKit has no scorer (rdkit.Contrib.NP_Score)")
    print(f"ZINFER np scorer: {int(numpy.isfinite(got).sum()):,} of {len(tried):,} first structures of the cluster's list scored in "
          f"{time.time() - t_np:.1f} s, {float((got[numpy.isfinite(got)] > 0).mean()):.1%} of them look like a natural product (above 0) | "
          "weights " + ", ".join(f"{k} {w:g}" for k, w in np_w.items()), flush=True)
fr = None
if "fr325" in AFTER:                                          # the public FR 3-25 files (casmi26.zero.fr325), found by their pinned hashes
    from casmi26.zero import fr325 as zfr  # noqa: E402

    fr = zfr.find(INPUT)
    if fr is None:
        raise RuntimeError(f"no folder under the input holds the pinned files of FR 3-25 ({zfr.SLUG}): attach the public dataset")
    print(f"ZINFER FR 3-25 files: the pinned fragfeat.py, model.py and fr_model.pt of {zfr.SLUG}", flush=True)
sims = {}
if ISO or "iso" in AFTER.split(","):                          # the stores of the simulators of the step iso
    from casmi26.zero import isosim as ziso  # noqa: E402

    if "iso" not in AFTER.split(","):
        raise RuntimeError(f"ISO {ISO} names the simulators of the step iso, which AFTER ({AFTER}) does not hold")
    for name in ziso.sources(ISO):
        if name == "s":
            continue
        found = sorted(p.parent for folder in under(f"casmi26-zero-{name}") for p in folder.rglob("pub.json"))
        if not found:
            raise RuntimeError(f"no pub.json under a dataset called casmi26-zero-{name}: attach the store of ZSIMUP={name} bash cluster/zero_simup.sh")
        sims[name] = found[0]
        meta = json.loads((found[0] / "pub.json").read_text())
        print(f"ZINFER iso store {name}: {meta.get('structures', 0):,} structures, {meta.get('tag')}", flush=True)
if NET_W:
    zafter.check_net_w(NET_W, AFTER)                          # (a weight without its step stops the kernel here)

test = data_dir() / "test.parquet"
cores = os.cpu_count() or 4


def left() -> float:
    """The hours the kernel still has."""
    return max(HOURS - (time.time() - T0) / 3600.0, 0.001)


print(f"ZINFER list {LIST} | Kaggle's scoring run: {'yes' if RERUN else 'no'}" + (f" | mass {MASS:g}" if MASS else "")
      + (f" | docs {DOCS}" if DOCS else "") + (f" | np {NP}" if NP else "") + (f" | after the gate: {AFTER}" if AFTER else "")
      + (f" | net weight {NET_W:g}" if NET_W else "") + (" | external library" if EXT else "") + (f" | isdb {ISDB:g}" if ISDB else "")
      + (f" | iso {ISO or 'glacier'}" if "iso" in AFTER.split(",") else "") + (f" | iso weight {ISO_W:g}" if ISO_W else ""), flush=True)
info = None
writings, broke5 = None, 0
fast = False
if FAST and not RERUN and BASE is not None:                   # the fast commit: the list is the one the cluster rehearsed
    try:
        there = pack / f"rehearsal_{BASE}.csv"
        theirs = pd.read_csv(there)
        ids = pq.read_table(test, columns=["molecule_id"]).column("molecule_id").to_pylist()
        if list(theirs.columns) != ["molecule_id", "smiles"] or len(theirs) != len(set(ids)) or set(theirs["molecule_id"]) != set(ids):
            raise ValueError(f"{there.name} is not a list of the visible test's {len(set(ids)):,} molecules")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(there.read_bytes())
        fast, info = True, {"molecules": int(len(theirs)), "failed": []}
        print(f"ZINFER FAST: outside Kaggle's scoring run the submission is the list the cluster rehearsed with this pack "
              f"({there.name}, {len(theirs):,} molecules); the scoring run makes the list itself, and nothing of it is checked here",
              flush=True)
        print(f"ZINFER SUBMISSION written: {OUT.parent.name}/{OUT.name} ({len(theirs):,} molecules, the cluster's list {BASE})", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"ZINFER FAST not possible ({type(err).__name__}: {err}): the kernel makes the list itself", flush=True)
if INSIDE and not fast:                                                    # the generator writes first: the set D waits for its writings
    from casmi26.zero import lane5  # noqa: E402

    try:
        g = lane5.run(test, pack, weights, OUT, hours=min(GEN_HOURS, left()), procs=cores, device=DEV, width=WIDTH, only=True, hold=HOLD, conds=CONDS)
        writings, broke5 = OUT.with_name(lane5.FILE), len(g["failed"])
        print(f"ZINFER lane 5 molecules that broke: {broke5}", flush=True)
    except Exception as err:  # noqa: BLE001
        traceback.print_exc()
        print(f"ZINFER FALLBACK: lane 5 failed as a whole ({type(err).__name__}: {err}): the list is {BASE} without the generator's "
              "writings", flush=True)
if BASE is not None and not fast:
    # with lane 5 after it, the list is made on the CPU: the very list its own kernel writes, whatever this machine has
    info = infer.run(test, pack, OUT, pubchem=pubchem[0] if pubchem else None, which=BASE, procs=cores, errors="molecule",
                     hours=max(left() - (GEN_HOURS if LANE5 and not INSIDE else 0.0), 0.001), device="cpu" if LANE5 else None,
                     **({"writings": writings} if writings is not None else {}), **({"after": AFTER} if AFTER else {}),
                     **({"mass": MASS} if MASS else {}), **({"docs": docs, "docs_weight": DOCS} if DOCS else {}),
                     **({"np_weight": NP} if NP else {}), **({"net_w": NET_W} if NET_W else {}),
                     **({"extlib": extlib} if EXT else {}), **({"isdb": isdb, "isdb_weight": ISDB} if ISDB else {}),
                     **({"fr": fr} if fr is not None else {}),
                     **({"sims": sims, "iso": ISO, "iso_w": ISO_W} if "iso" in AFTER.split(",") else {}))

    try:  # the submission is written: nothing below may stop a scoring run
        there = pack / f"rehearsal_{BASE}.csv"
        gate_s = OUT.with_name(infer.BEFORE)                   # with AFTER, MASS, DOCS or NP: the list without them is the one the cluster made
        ours = pd.read_csv(gate_s if (AFTER or MASS or DOCS or NP or ISDB) and gate_s.exists() else OUT).set_index("molecule_id")["smiles"]
        theirs = pd.read_csv(there).set_index("molecule_id")["smiles"] if there.exists() else None
        if EXT:
            if theirs is not None and len(ours) == len(theirs) and set(ours.index) == set(theirs.index):
                theirs = theirs.reindex(ours.index)
                first = float((ours.str.split(";").str[0] == theirs.str.split(";").str[0]).mean())
                print(f"ZINFER rehearsal with the external library: the same first structure as on the cluster (without it) for "
                      f"{first:.1%} of the {len(ours):,} molecules, the same whole list for {float((ours == theirs).mean()):.1%}", flush=True)
            else:
                print("ZINFER rehearsal with the external library: nothing to compare", flush=True)
        elif theirs is None:
            print(f"ZINFER rehearsal: the pack holds no list {BASE} of the cluster's", flush=True)
        elif len(ours) != len(theirs) or set(ours.index) != set(theirs.index):
            print("ZINFER rehearsal: not the file the cluster rehearsed on (Kaggle's scoring run): nothing to compare", flush=True)
        else:
            theirs = theirs.reindex(ours.index)
            first = float((ours.str.split(";").str[0] == theirs.str.split(";").str[0]).mean())
            print(f"ZINFER rehearsal: the same first structure as on the cluster for {first:.1%} of the {len(ours):,} molecules, the same "
                  f"whole list for {float((ours == theirs).mean()):.1%}" + ("" if first >= 0.9 else " | DIFFERENT: this is not the run the "
                                                                              "cluster rehearsed"), flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"ZINFER rehearsal: could not be compared ({type(err).__name__}: {err})", flush=True)

broke = (len(info["failed"]) if info else 0) + broke5
if LANE5 and not INSIDE and not fast:
    from casmi26.zero import lane5  # noqa: E402

    if BASE is None:                                          # the writings alone: nothing stands behind them
        g = lane5.run(test, pack, weights, OUT, hours=max(left() - 0.2, 0.001), procs=cores, device=DEV, width=WIDTH,
                      rerank=RERANK if RERANK >= 0 else None, hold=HOLD, conds=CONDS)
        print(f"ZINFER molecules that broke a step: {len(g['failed'])} | steps that fell back: {int(bool(g.get('fallback')))}", flush=True)
        print(f"ZINFER SUBMISSION written: {OUT.parent.name}/{OUT.name} ({g['molecules']:,} molecules, list {LIST})", flush=True)
        info, broke = g, len(g["failed"])
    else:
        try:
            g = lane5.run(test, pack, weights, OUT, base=OUT, at=AT, take=TAKE, hours=max(left() - 0.2, 0.001), procs=cores, device=DEV,
                          sure=SURE, sure_at=SURE_AT, sure_take=SURE_TAKE, width=WIDTH,
                          rerank=RERANK if RERANK >= 0 else None, hold=HOLD, conds=CONDS)
            broke += len(g["failed"])
            print(f"ZINFER lane 5 molecules that broke: {len(g['failed'])}", flush=True)
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            print(f"ZINFER FALLBACK: lane 5 failed as a whole ({type(err).__name__}: {err}): the list is {BASE}, as it was written",
                  flush=True)
print(f"ZINFER DONE list {LIST}: {info['molecules']:,} molecules, {broke} broke a step", flush=True)
