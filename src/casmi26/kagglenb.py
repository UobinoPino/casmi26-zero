"""Run a public Kaggle notebook unchanged on the cluster, on the real test or on an offline test.

Week 1's gate: the E006 notebook (public 0.440) must run here from its own code, and its output must
match what Kaggle produced, before any of its parts is changed. Then the same run, pointed at a test
built from training molecules whose answers we know, gives E006's offline score, stage by stage.

  prepare   turn the notebook into a script for this machine. Its paths /kaggle/input and
            /kaggle/working are rewritten to ROOT/input and ROOT/working, ROOT/input mirrors the
            Kaggle layout (competitions/<slug>, datasets/<owner>/<slug>) with symlinks into the
            master data, and the few Kaggle-only checks (nvidia-smi must say T4) are patched. Each
            patch must match exactly once, so a changed notebook fails loudly instead of silently.
  evalcomp  write an offline competition folder: test.parquet holds the spectra of evaluation
            molecules (splits/splitk_eval.csv, chosen by role and fold) in the real test schema,
            sample_submission.csv lists them, train.parquet is the training file without them, and
            truth.csv keeps the answers. Settings, as for the hidden test's classes:
              c1  remove only the molecules' query-library spectra (enveda-np-examples for gold,
                  enveda-180 for silver): their other public spectra stay, like a class-1 molecule
              c2  remove every spectrum of the molecules: they stay reachable only through the
                  structure pools, like a class-2 molecule. With `prepare --hide truth.csv` they
                  also leave Engine 1's precomputed pool (which holds every training structure), so
                  a PubChem-only molecule is reachable only through the PubChem channel, as on the
                  hidden test (splits/placement.csv: silver molecules are exactly that)
            Caveat: the notebook's pretrained models (FPNet, rankers) saw these molecules'
            spectra, so these scores are optimistic until those models are retrained by fold.
  score     MRR@25 of every list a run left behind (final submission, the engines' own lists),
            per role and fold, against truth.csv; also how often the answer is in the list at all.
  compare   how far two runs' lists agree, list by list (the gate: our run against Kaggle's).

    uv run python -m casmi26.kagglenb prepare --notebook NB.ipynb --root R --master M --comp C
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COMP_SLUG = "enveda-CASMI26-molecule-id-mass-spectra"
LIBS = {"gold": "enveda-np-examples", "silver": "enveda-180"}
TEXT_SUFFIXES = {".py", ".json", ".txt", ".md", ".sh", ".cfg", ".yaml", ".yml", ".toml"}

# Literal edits the notebook needs off Kaggle (applied before the path rewrite). Each must occur
# exactly once in the notebook's code; `prepare` fails otherwise.
PATCHES = {
    "gpu-name": (
        "['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()",
        "['bash', '-c', 'echo \"${CASMI_GPU_NAME:-NVIDIA L4}\"'], text=True).strip()",
    ),
    "gpu-is-t4": ("assert 'T4' in gpu, gpu", "assert gpu, gpu"),
    # merge-rule knobs the grid sets (identity when _V is empty, i.e. on every normal run)
    "s-tau": ("S_TAU, POP_TAU = 6.0, 5.0", "S_TAU, POP_TAU = _V.get('S_TAU', 6.0), _V.get('POP_TAU', 5.0)"),
    "r-tau": ("(rel > 250.0)", "(rel > _V.get('R_TAU', 250.0))"),
    # CASMI_DUMP_E1=DIR: Engine 1's candidates and ranker inputs per molecule, to DIR/<molecule>.npz
    # (casmi26.e1diag features); nothing changes when it is unset
    # CASMI_E2_EXTRA=CSV (ik, smi): structures added to Engine 2's candidate pool as if they were
    # COCONUT entries (an offline class-2 run keeps its answers there, as the hidden test's are);
    # nothing changes when it is unset
    # CASMI_PC_K=N at prepare time: the PubChem channel lists N candidates instead of 25 (its
    # probe_core2.py, which the notebook writes, often from a quoted string: the patch writes a bare
    # number, never quotes); not applied at all when it is unset
    "pc-k": ("K = 25", "K = {CASMI_PC_K}"),
    # CASMI_POOL_META_SHA=HEX at prepare time: V16's external-reference step checks the hash of Engine 1's
    # pool_meta.parquet; a run on an extended pool (casmi26.pool_ext) gives the new file's hash, so that step
    # stays on exactly as with the shipped pool (a run that hides answers rewrites the file: off in both)
    # CASMI_ICE_LAM / CASMI_GL_LAM: V16's ICEBERG / GLACIER weights in its final re-scoring (both 1.0), for offline runs
    # of the board's weight variants (calibration/board_ledger.csv); not applied when unset
    "ice-lam": ("TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True",
                "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, {CASMI_ICE_LAM}, 5400, True"),
    "gl-lam": ("GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000",
               "GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {{}}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), {CASMI_GL_LAM}, 4000"),
    "pool-sha": ("'pool_meta.parquet': '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'",
                 "'pool_meta.parquet': '{CASMI_POOL_META_SHA}'"),
    # V16 (dmitriigluzdov) checks the hash of its fold-safe PubChem model; an offline run that swaps in
    # our own fold model (an honest case) must skip that check
    "fold-sha": ("assert sha256(FOLD0_PATH) == 'ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0', 'Untested fold-safe checkpoint'",
                 "assert __import__('os').path.isfile(FOLD0_PATH), FOLD0_PATH  # offline: the fold-safe model may be overridden"),
    "e2-extra": (
        "tr = tr[~tr.ik.isin(set(co_keys))]",
        ("tr = pd.concat([tr, pd.read_csv(os.environ[\"CASMI_E2_EXTRA\"], dtype=str)[[\"ik\", \"smi\"]]])"
         ".dropna().drop_duplicates(\"ik\") if os.environ.get(\"CASMI_E2_EXTRA\") else tr\\n    "
         "tr = tr[~tr.ik.isin(set(co_keys))]"),
    ),
    "e1-dump": (
        "                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))",
        ("                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))\n"
         "                if _os.environ.get('CASMI_DUMP_E1'):\n"
         "                    np.savez_compressed(_os.path.join(_os.environ['CASMI_DUMP_E1'], f'{mid}.npz'), "
         "X=np.concatenate([X, F], 1).astype(np.float32), names=np.array(list(FEATURES) + list(names)), "
         "smiles=np.array([str(s) for s in C.smiles]), score=np.asarray(score, np.float32))"),
    ),
}
OPTIONAL_PATCHES = {"s-tau", "r-tau", "e1-dump", "e2-extra", "pc-k", "fold-sha", "pool-sha", "ice-lam", "gl-lam",
                    "gpu-is-t4"}  # absent in notebooks without that code


def _sha_hex(v: str) -> str:
    if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
        raise ValueError(f"not a sha256 hex digest: {v!r}")
    return v


ENV_PATCHES = {"pc-k": ("CASMI_PC_K", int), "pool-sha": ("CASMI_POOL_META_SHA", _sha_hex),
               "ice-lam": ("CASMI_ICE_LAM", float), "gl-lam": ("CASMI_GL_LAM", float)}
MERGE_CELL = "def merge(base, base_keys, pc, pc_keys, slots, n=25)"
GRID_KNOBS = ("LIB_TAU", "REL_TH", "SLOTS_AGG", "SLOTS_GENTLE")

# After the notebook has run once, CASMI_MERGE_GRID (a JSON file {name: {knob: value}}) replays the
# merge cell and everything after it once per variant, from the same engine, PubChem and simulator
# results, and keeps each variant's submission as merge_grid/submission_<name>.csv. Knobs: LIB_TAU,
# REL_TH, SLOTS_AGG, SLOTS_GENTLE (globals) and S_TAU, POP_TAU, R_TAU (promotion rule). A final pass
# with the original knobs restores the run's own outputs and checks that they are reproduced.
EPILOGUE = '''
import hashlib as _h, json as _j, shutil as _sh
if _os.environ.get("CASMI_MERGE_GRID"):
    _grid = _j.load(open(_os.environ["CASMI_MERGE_GRID"]))
    _orig = {{k: globals()[k] for k in {knobs!r}}}
    _sha = lambda f: _h.sha256(open(f, "rb").read()).hexdigest()
    _ref = _sha("submission.csv")
    _os.makedirs("merge_grid", exist_ok=True)
    def _replay(var):
        globals().update(_orig)
        globals().update({{k: v for k, v in var.items() if k in _orig}})
        _V.clear(); _V.update({{k: v for k, v in var.items() if k not in _orig}})
        for _c in _GRID_CELLS:
            exec(_c, globals())
    for _name, _var in _grid.items():
        _t0 = __import__("time").time()
        try:
            _replay(_var)
            _sh.copy("submission.csv", f"merge_grid/submission_{{_name}}.csv")
            print(f"[grid] {{_name}} {{_var}} done {{__import__('time').time() - _t0:.0f}}s", flush=True)
        except Exception as _e:
            print(f"[grid] {{_name}} FAILED {{_e!r}}", flush=True)
    _replay({{}})
    print("[grid] original outputs restored, reproduced:", _sha("submission.csv") == _ref, flush=True)
'''

PRELUDE = '''# generated by casmi26.kagglenb: the notebook's code cells, paths rewritten for this machine
import builtins as _b, os as _os, sys as _sys, time as _t
_T0 = _t.time()
_V = {{}}  # merge-grid knobs (empty: the notebook's own values)
if not hasattr(_b, "display"):
    _b.display = print
_os.chdir({working!r})
# Offline class-2 runs: Engine 1's pool rows listed in CASMI_HIDE_PIDS never enter a mass window, as
# if those structures were not in the pool (its row-aligned tables stay intact). Patched as soon as
# the engine's casmi.pool module is imported.
if _os.environ.get("CASMI_HIDE_PIDS"):
    import numpy as _np
    _HIDE = _np.load(_os.environ["CASMI_HIDE_PIDS"])
    _import0 = _b.__import__

    def _import_hook(name, globals=None, locals=None, fromlist=(), level=0):
        mod = _import0(name, globals, locals, fromlist, level)
        pm = _sys.modules.get("casmi.pool")
        if pm is not None and hasattr(pm, "Pool") and not getattr(pm.Pool, "_casmi_hidden", False):
            _win = pm.Pool.window

            def window(self, target, ppm, _win=_win):
                r = _win(self, target, ppm)
                return r[~_np.isin(r, _HIDE)]
            pm.Pool.window = window
            pm.Pool._casmi_hidden = True
            print(f"[casmi26] Engine 1 pool: {{len(_HIDE)}} rows hidden from every window", flush=True)
        return mod
    _b.__import__ = _import_hook
'''


def code_cells(notebook: str | Path) -> list[str]:
    nb = json.loads(Path(notebook).read_text())
    cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]


def rewrite(text: str, root: str | Path) -> str:
    root = str(root)
    return text.replace("/kaggle/input", f"{root}/input").replace("/kaggle/working", f"{root}/working")


def _pinned(cell: str):
    """A cell that pins another notebook inside this one (the 0.487 base: FROZEN_B64 = the public 0.465 pipeline,
    base64; MODULES = helper modules as strings, each with its SHA-256) -> (tree, {name: value}) or None."""
    import ast

    if "FROZEN_B64" not in cell or "FROZEN_SHA256" not in cell:
        return None
    tree = ast.parse(cell)
    vals: dict = {"MODULES": {}}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        t = node.targets[0]
        if isinstance(t, ast.Name) and t.id in ("MODULE_SHA256", "FROZEN_SHA256", "FROZEN_B64"):
            vals[t.id] = ast.literal_eval(node.value)
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "MODULES":
            vals["MODULES"][ast.literal_eval(t.slice)] = ast.literal_eval(node.value)
    return (tree, vals) if "FROZEN_B64" in vals else None


def repin(cell: str, root: str | Path, patches: dict) -> tuple[str, list[str]]:
    """The pinning cell for this machine: the pinned notebook's code cells patched and path-rewritten like the outer
    ones (it runs in its own process, so its first code cell also gets the prelude: the pool-hiding import hook and
    the grid knobs), the modules path-rewritten, and every pinned hash recomputed. No cell is added or moved: the
    outer notebook addresses the pinned cells by index. Returns (new cell, the pinned code cells before patching)."""
    import ast
    import base64

    tree, vals = _pinned(cell)
    nb = json.loads(base64.b64decode(vals["FROZEN_B64"]))
    assert hashlib.sha256(base64.b64decode(vals["FROZEN_B64"])).hexdigest() == vals["FROZEN_SHA256"], "pinned hash"
    prelude = PRELUDE.format(working=f"{root}/working").replace(f"_os.chdir({f'{root}/working'!r})\n", "")
    assert "_os.chdir(" not in prelude                # the pinned pipeline runs in its own folder
    original, first = [], True
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        original.append(src)
        if src.lstrip().startswith(("!", "%")):
            raise ValueError(f"pinned cell {i} uses a shell or magic command: {src[:80]!r}")
        for old, new in patches.values():
            src = src.replace(old, new)
        c["source"] = [(prelude + "\n" if first else "") + rewrite(src, root)]
        first = False
    raw = json.dumps(nb).encode()
    modules = {k: rewrite(v, root) for k, v in vals["MODULES"].items()}
    shas = dict(vals.get("MODULE_SHA256", {}))
    shas.update({k: hashlib.sha256(v.encode()).hexdigest() for k, v in modules.items()})
    new = {"MODULE_SHA256": shas, "FROZEN_SHA256": hashlib.sha256(raw).hexdigest(),
           "FROZEN_B64": base64.b64encode(raw).decode()}
    out = []
    for node in tree.body:
        t = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if isinstance(t, ast.Name) and t.id == "MODULES":
            out.append(f"MODULES = {modules!r}")
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "MODULES":
            continue
        elif isinstance(t, ast.Name) and t.id in new:
            out.append(f"{t.id} = {new[t.id]!r}")
        else:
            out.append(ast.get_source_segment(cell, node))
    return "\n".join(out) + "\n", original


def build_script(notebook: str | Path, root: str | Path, patches: dict = PATCHES) -> tuple[str, dict]:
    """The notebook as one script for this machine, and how many times each patch matched. A notebook that pins
    another one inside (see `repin`) has the pinned code patched too: a patch must match once over both."""
    patches = dict(patches)
    for name, (var, conv) in ENV_PATCHES.items():     # applied only when their variable is set
        if name in patches:
            val = os.environ.get(var)
            if val:
                old, new = patches[name]
                patches[name] = (old, new.format(**{var: conv(val)}))
            else:
                del patches[name]
    cells = code_cells(notebook)
    pin = next((i for i, c in enumerate(cells) if _pinned(c)), None)
    inner = []
    if pin is not None:
        cells[pin], inner = repin(cells[pin], Path(root), patches)
    code = "\n".join([c for i, c in enumerate(cells) if i != pin] + inner)
    hits = {name: code.count(old) for name, (old, _new) in patches.items()}
    bad = {k: v for k, v in hits.items() if v != 1 and not (k in OPTIONAL_PATCHES and v == 0)}
    if bad:
        raise ValueError(f"patches must match exactly once: {bad}")
    out = [PRELUDE.format(working=f"{root}/working")]
    ready = []
    for i, cell in enumerate(cells):
        if i == pin:                                   # already for this machine (repin)
            ready.append(cell)
            out.append(f"print('[cell {i:02d} %5.0fs]' % (_t.time() - _T0), flush=True)\n{cell}\n")
            continue
        for old, new in patches.values():
            cell = cell.replace(old, new)
        if cell.lstrip().startswith(("!", "%")):
            raise ValueError(f"cell {i} uses a shell or magic command: {cell[:80]!r}")
        ready.append(rewrite(cell, root))
        out.append(f"print('[cell {i:02d} %5.0fs]' % (_t.time() - _T0), flush=True)\n{ready[-1]}\n")
    first = next((i for i, c in enumerate(ready) if MERGE_CELL in c), None)
    if first is not None:
        out.append(f"_GRID_CELLS = {ready[first:]!r}\n" + EPILOGUE.format(knobs=GRID_KNOBS))
    return "\n".join(out), hits


def _link_tree(src: Path, dst: Path, root: Path) -> list[str]:
    """Mirror src at dst with per-file symlinks; text files that name /kaggle/ get a rewritten copy."""
    rewritten = []
    for path in sorted(src.rglob("*")):
        if path.is_dir() or path.name == ".complete":
            continue
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            target.unlink()
        if path.suffix in TEXT_SUFFIXES and path.stat().st_size < 5_000_000 and b"/kaggle/" in path.read_bytes():
            target.write_text(rewrite(path.read_text(errors="surrogateescape"), root), errors="surrogateescape")
            rewritten.append(str(path.relative_to(src)))
        else:
            target.symlink_to(path.resolve())
    return rewritten


def mirror_inputs(master: str | Path, root: str | Path, comp: str | Path) -> dict:
    """ROOT/input in Kaggle's layout: competitions/<slug> -> comp, datasets/<owner>/<slug> -> master."""
    master, root, comp = Path(master), Path(root).resolve(), Path(comp)
    inp = root / "input"
    report = {"datasets": [], "rewritten": {}}
    _link_tree(comp, inp / "competitions" / COMP_SLUG, root)
    for owner in sorted((master / "datasets").iterdir()):
        for ds in sorted(owner.iterdir()):
            name = f"{owner.name}/{ds.name}"
            report["datasets"].append(name)
            rw = _link_tree(ds, inp / "datasets" / owner.name / ds.name, root)
            if rw:
                report["rewritten"][name] = rw
    (root / "working").mkdir(parents=True, exist_ok=True)
    return report


def imported_modules(root: str | Path) -> list[str]:
    """Top-level modules that the script and the datasets' Python files import, minus the standard
    library and the modules those trees provide themselves."""
    import re
    import sys

    root = Path(root)
    files = [root / "run.py", *(root / "input").rglob("*.py")]
    local, names = set(), set()
    pat = re.compile(r"^\s*(?:from\s+([A-Za-z_]\w*)[\w.]*\s+import|import\s+([A-Za-z_][\w., ]*))", re.MULTILINE)
    for f in files:
        local.add(f.stem)
        local.update(p.name for p in f.parents)
        text = f.read_text(errors="replace").replace("\\n", "\n")
        for m in pat.finditer(text):
            if m.group(1):
                names.add(m.group(1))
            else:
                names.update(x.strip().split(" ")[0].split(".")[0] for x in m.group(2).split(","))
    return sorted(n for n in names if n and n.isidentifier() and n not in sys.stdlib_module_names and n not in local)


def hide_in_pool(root: str | Path, truth_csv: str | Path, log=print) -> dict:
    """Take the molecules of truth.csv out of Engine 1's precomputed pool (ROOT/input mirror):
    their rows in pool_meta.parquet get a placeholder key (so the PubChem channel, which skips pool
    keys, can propose them) and their row numbers go to ROOT/hide_pids.npy (so the engine's mass
    windows skip them, see PRELUDE). Rows are found by mass window and metric identity."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi26.metric import metric_key

    root = Path(root)
    hits = sorted((root / "input").rglob("pool_meta.parquet"))
    if not hits:
        raise FileNotFoundError("pool_meta.parquet in the mirrored inputs")
    path = hits[0]
    pm = pd.read_parquet(path)
    mass = pm["mass"].to_numpy(np.float64)
    t = pd.read_csv(truth_csv)
    pids, found = [], 0
    for smi, key in zip(t["smiles"], t["metric_key"]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        m = ExactMolWt(mol)
        a, b = np.searchsorted(mass, m - m * 20e-6 - 0.002), np.searchsorted(mass, m + m * 20e-6 + 0.002)
        rows = [j for j in range(a, b) if metric_key(str(pm["smiles"].iat[j])) == key]
        pids += rows
        found += bool(rows)
    pids = np.array(sorted(set(pids)), dtype=np.int64)
    pm.loc[pids, "key"] = [f"HIDDEN{j:09d}" for j in pids]
    path.unlink()
    pm.to_parquet(path, index=False)
    np.save(root / "hide_pids.npy", pids)
    r = {"molecules": len(t), "molecules_in_pool": found, "rows_hidden": len(pids)}
    log(f"hide_in_pool {r}")
    return r


def override(root: str | Path, spec: str) -> str:
    """spec 'owner/slug/file=PATH': in the mirrored inputs, that dataset file becomes PATH (for example
    retrained models). The dataset file must exist, so a typo fails instead of adding a stray file."""
    rel, path = spec.split("=", 1)
    target = Path(root) / "input" / "datasets" / rel
    if not (target.exists() or target.is_symlink()):     # the file may sit in a subfolder of the dataset
        owner_slug, name = rel.rsplit("/", 1)
        hits = sorted((Path(root) / "input" / "datasets" / owner_slug).rglob(name))
        if len(hits) != 1:
            raise FileNotFoundError(f"override target not in the inputs: {rel} ({len(hits)} files named {name})")
        target = hits[0]
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    target.unlink()
    target.symlink_to(src)
    note = _manifest_follows(Path(root) / "input" / "datasets" / rel.split("/")[0] / rel.split("/")[1], target, src)
    return f"{rel} -> {src}{note}"


def _manifest_follows(ds_dir: Path, target: Path, src: Path) -> str:
    """A dataset whose MANIFEST.json lists file hashes (Ahmed's v4b models: E006 checks them) gets,
    in this run's mirror only, a MANIFEST.json with the overriding file's hash in that file's entry.
    The master copy is never written: the mirrored MANIFEST is a symlink, replaced by a real file."""
    notes = []
    for man in ds_dir.rglob("MANIFEST.json"):
        try:
            m = json.loads(man.read_text())
        except (OSError, ValueError):
            continue
        files = m.get("files") if isinstance(m, dict) else None
        if not isinstance(files, dict):
            continue
        try:
            key = target.relative_to(man.parent).as_posix()
        except ValueError:
            continue
        if key in files:
            files[key] = hashlib.sha256(src.read_bytes()).hexdigest()
            man.unlink()
            man.write_text(json.dumps(m, indent=1))
            notes.append(f"{man.relative_to(ds_dir)}[{key}]")
    return f" (manifest updated: {', '.join(notes)})" if notes else ""


def prepare(notebook, root, master, comp, hide: str | Path | None = None, overrides=()) -> dict:
    root = Path(root).resolve()
    script, hits = build_script(notebook, root)
    report = mirror_inputs(master, root, comp)
    # overrides first: an extended pool (casmi26.pool_ext) replaces pool_meta.parquet, and the answers
    # must then be hidden in that file
    report["overrides"] = [override(root, o) for o in overrides]
    if hide:
        report["hidden"] = hide_in_pool(root, hide)
    (root / "run.py").write_text(script)
    report.update(patches=hits, script=str(root / "run.py"),
                  notebook_sha256=hashlib.sha256(Path(notebook).read_bytes()).hexdigest())
    (root / "prepare.json").write_text(json.dumps(report, indent=1))
    return report


# ---------------------------------------------------------------- offline competition folder


def _pick(ids, n: int, salt: str) -> list:
    return sorted(ids, key=lambda x: zlib.crc32(f"{salt}:{x}".encode()))[:n]


def evalcomp(comp, splits, assignment, out, roles=("gold",), folds=(0, 1, 2, 3, 4), setting="c1",
             max_mols: int | None = None, max_spectra: int = 6, log=print) -> dict:
    """Write an offline competition folder (see the module docstring) and return its summary."""
    comp, out = Path(comp), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(Path(splits) / "splitk_eval.csv", dtype={"fold": int})
    ev = ev[ev["role"].isin(roles) & ev["fold"].isin(folds)]
    if max_mols:
        ev = ev[ev["metric_key"].isin(_pick(ev["metric_key"].unique(), max_mols, "evalcomp"))]
    keys = set(ev["metric_key"])
    a = pd.read_parquet(assignment, columns=["inchikey14", "metric_key"])
    ik_of_key = a[a["metric_key"].isin(keys)].groupby("metric_key")["inchikey14"].agg(set)
    eval_iks = set().union(*ik_of_key.values) if len(ik_of_key) else set()
    role_of = dict(zip(ev["metric_key"], ev["role"]))
    # split K3 names each query's library itself (bronze queries come from many public libraries)
    qlib = {k: v for k, v in zip(ev["metric_key"], ev["query_lib"]) if isinstance(v, str)} if "query_lib" in ev else {}
    key_of_ik = {ik: k for k, iks in ik_of_key.items() for ik in iks}

    train = comp / "train.parquet"
    meta = pq.read_table(train, columns=["inchikey14", "ingest_lib"]).to_pandas()
    ik = meta["inchikey14"].astype(str).to_numpy()
    lib = meta["ingest_lib"].astype(str).to_numpy()
    is_eval = np.isin(ik, list(eval_iks))
    rkey = np.array([key_of_ik.get(x) for x in ik[is_eval]], dtype=object)
    want_lib = np.array([qlib.get(k) or LIBS[role_of[k]] for k in rkey], dtype=object)
    query_lib = np.zeros(len(ik), bool)
    query_lib[np.flatnonzero(is_eval)] = lib[is_eval] == want_lib
    drop = is_eval if setting == "c2" else query_lib
    if setting not in ("c1", "c2"):
        raise ValueError(setting)

    # queries: up to max_spectra query-library spectra per molecule, in a fixed pseudo-random order
    q = pd.DataFrame({"row": np.flatnonzero(query_lib)})
    q["key"] = [key_of_ik[x] for x in ik[q["row"]]]
    q["h"] = [zlib.crc32(f"q:{r}".encode()) for r in q["row"]]
    q = q.sort_values(["key", "h"]).groupby("key").head(max_spectra)
    mid_of_key = {k: "v_" + hashlib.md5(k.encode()).hexdigest()[:10] for k in q["key"].unique()}

    test_schema = pq.read_schema(comp / "test.parquet")
    pf = pq.ParquetFile(train)
    qrows = set(q["row"])
    pieces, start = [], 0
    writer = pq.ParquetWriter(out / "train.parquet", pf.schema_arrow)
    kept = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g)
        n = t.num_rows
        idx = np.arange(start, start + n)
        keep = ~drop[idx]
        writer.write_table(t.filter(pa.array(keep)))
        kept += int(keep.sum())
        sel = [i - start for i in idx if i in qrows]
        if sel:
            pieces.append(t.take(pa.array(sel)).append_column("__row", pa.array(np.array(sel) + start)))
        start += n
    writer.close()
    qt = pa.concat_tables(pieces).to_pandas() if pieces else pd.DataFrame()
    qt["__key"] = [key_of_ik[x] for x in qt["inchikey14"].astype(str)]
    qt = qt.sort_values(["__key", "__row"]).reset_index(drop=True)
    qt["molecule_id"] = qt["__key"].map(mid_of_key)
    qt["spectrum_id"] = [f"{m}_{i}" for i, m in enumerate(qt["molecule_id"])]
    cols, missing = {}, []
    for f in test_schema:
        if f.name in qt.columns:
            cols[f.name] = pa.array(qt[f.name], from_pandas=True).cast(f.type)
        else:
            cols[f.name] = pa.nulls(len(qt), f.type)
            missing.append(f.name)
    pq.write_table(pa.table(cols, schema=test_schema), out / "test.parquet")

    sfile = comp / "sample_submission.csv"
    samp = (pd.read_csv(sfile, dtype=str, nrows=1) if sfile.exists()
            else pd.DataFrame({"molecule_id": ["x"], "smiles": ["C"]}))
    ids = sorted(set(qt["molecule_id"]))
    fill = {c: (ids if c == "molecule_id" else [samp[c].iloc[0]] * len(ids)) for c in samp.columns}
    pd.DataFrame(fill).to_csv(out / "sample_submission.csv", index=False)

    smiles_col = "normalized_smiles" if "normalized_smiles" in qt.columns else "smiles"
    truth = qt.groupby("molecule_id").agg(smiles=(smiles_col, "first"), metric_key=("__key", "first"),
                                          inchikey14=("inchikey14", "first"),
                                          n_spectra=("spectrum_id", "size")).reset_index()
    info = ev.drop_duplicates("metric_key").set_index("metric_key")
    truth["role"] = truth["metric_key"].map(info["role"])
    truth["fold"] = truth["metric_key"].map(info["fold"])
    truth.to_csv(out / "truth.csv", index=False)
    # the answers as Engine 2 candidates (setting suffix e in cluster/kaggle_nb.sh: CASMI_E2_EXTRA)
    truth.rename(columns={"inchikey14": "ik", "smiles": "smi"})[["ik", "smi"]].to_csv(out / "e2_extra.csv", index=False)
    summary = {"setting": setting, "roles": list(roles), "folds": list(map(int, folds)),
               "molecules": len(truth), "query_spectra": len(qt), "train_rows_kept": kept,
               "train_rows_dropped": int(drop.sum()), "missing_test_columns": missing,
               "by_role": truth["role"].value_counts().to_dict()}
    (out / "evalcomp.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary))
    return summary


# ---------------------------------------------------------------- scoring and comparing runs


def _as_list(value) -> list[str]:
    if isinstance(value, str):
        return [s for s in value.split(";") if s]
    if isinstance(value, dict):
        for k in ("smiles", "pc", "list", "cands"):
            if k in value:
                return _as_list(value[k])
        return []
    if isinstance(value, (list, tuple)):
        return [v if isinstance(v, str) else (v[0] if v else "") for v in value]
    return []


def run_lists(run: str | Path) -> dict[str, dict[str, list[str]]]:
    """Every candidate list a run left: {list name: {molecule_id: [smiles, ...]}}."""
    run = Path(run)
    lists = {}
    for name in ("submission", "submission_reference", "submission_e004_control", "baseline_submission"):
        f = run / f"{name}.csv"
        if f.exists():
            s = pd.read_csv(f, dtype=str).dropna()
            lists[name] = {m: _as_list(v) for m, v in zip(s["molecule_id"], s["smiles"])}
    # every other stage list a notebook left (the 0.487 base: submission_baseline0465, _control_V2,
    # _physical0472_control, _before_mass_lead, _before_rr8, _pre_apex_extlib; variants/submission_<V>.csv)
    for f in sorted(run.glob("submission_*.csv")) + sorted((run / "variants").glob("submission_*.csv")):
        name = f.stem if f.parent == run else "variant_" + f.stem[len("submission_"):]
        if name in lists:
            continue
        s = pd.read_csv(f, dtype=str)
        if {"molecule_id", "smiles"} <= set(s.columns):
            s = s.dropna(subset=["molecule_id", "smiles"])
            lists[name] = {m: _as_list(v) for m, v in zip(s["molecule_id"], s["smiles"])}
    f = run / "e004_candidate_inputs.json"
    if f.exists():
        for sec, d in json.loads(f.read_text()).items():
            if isinstance(d, dict):
                lists[f"stage_{sec}"] = {m: _as_list(v) for m, v in d.items()}
    for f in sorted((run / "merge_grid").glob("submission_*.csv")):
        s = pd.read_csv(f, dtype=str).dropna()
        lists["grid_" + f.stem[len("submission_"):]] = {m: _as_list(v) for m, v in zip(s["molecule_id"], s["smiles"])}
    for name in ("eng_lists", "pc_lists"):
        f = run / f"{name}.json"
        if f.exists():
            lists[name] = {m: _as_list(v) for m, v in json.loads(f.read_text()).items()}
    return {k: v for k, v in lists.items() if v}


def score(run, truth, depth: int = 25) -> pd.DataFrame:
    """One row per list and molecule: the answer's position in the list (None if absent), the
    number of distinct metric identities in the list, and the reciprocal rank within `depth`."""
    from casmi26.metric import metric_key

    t = pd.read_csv(truth)
    rows = []
    for name, d in run_lists(run).items():
        for mid, key, role, fold in zip(t["molecule_id"], t["metric_key"], t["role"], t["fold"]):
            guesses = d.get(mid)
            if guesses is None:
                continue
            seen, rank = set(), None  # rank: position in the list as written, as the metric counts it
            for pos, s in enumerate(guesses, start=1):
                k = metric_key(s)
                if k is not None:
                    seen.add(k)
                if k == key and rank is None:
                    rank = pos
            rows.append({"list": name, "molecule_id": mid, "role": role, "fold": fold, "rank": rank,
                         "list_len": len(seen), "rr": 1.0 / rank if rank and rank <= depth else 0.0})
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    g = scores.groupby(["list", "role"])
    return pd.DataFrame({
        "molecules": g.size(),
        "mrr25": g["rr"].mean().round(4),
        "top1": g["rank"].apply(lambda r: (r == 1).mean()).round(4),
        "in_top25": g["rank"].apply(lambda r: (r <= 25).mean()).round(4),
        "in_list": g["rank"].apply(lambda r: r.notna().mean()).round(4),
        "mean_len": g["list_len"].mean().round(1),
    }).reset_index()


def grid_table(runs) -> pd.DataFrame:
    """Rows: the final submission and every merge-grid variant; columns: MRR@25 and top-1 per run
    and role (each run's scores.csv), so a merge rule is judged on every class at once."""
    parts = []
    for r in runs:
        sc = pd.read_csv(Path(r) / "scores.csv")
        sc = sc[sc["list"].str.startswith(("grid_", "submission"))]
        g = sc.groupby(["list", "role"]).agg(mrr25=("rr", "mean"), top1=("rank", lambda x: (x == 1).mean()))
        g = g.unstack("role")
        g.columns = [f"{role}_{m}" for m, role in g.columns]
        parts.append(g)
    return pd.concat(parts, axis=1).round(4).sort_index()


def pooled(runs, baseline=None) -> pd.DataFrame:
    """Several runs as one test (e.g. one run per splitK fold, each with that fold's models):
    their per-molecule scores (scores.csv) pooled per list and role. With `baseline` (a run over
    the same molecules, e.g. the shipped models on all folds), its scores on exactly the molecules
    the runs cover, side by side, matched by metric identity."""
    def load(r):
        sc = pd.read_csv(Path(r) / "scores.csv")
        t = pd.read_csv(Path(r) / "truth.csv", usecols=["molecule_id", "metric_key"])
        return sc.merge(t, on="molecule_id", how="left")

    s = pd.concat([load(r) for r in runs], ignore_index=True)
    out = summarise(s)
    if baseline:
        b = pd.concat([load(r) for r in ([baseline] if isinstance(baseline, (str, Path)) else baseline)],
                      ignore_index=True)
        b = b[b["metric_key"].isin(set(s["metric_key"]))]
        sb = summarise(b)[["list", "role", "molecules", "mrr25", "top1"]]
        out = out.merge(sb, on=["list", "role"], how="left", suffixes=("", "_base"))
        out["mrr25_change"] = (out["mrr25"] - out["mrr25_base"]).round(4)
    return out


def compare(ref, new, depth: int = 25) -> pd.DataFrame:
    """For each list both runs have: on the molecules both cover, how often the lists are identical,
    agree on the first candidate, and how much their first `depth` candidates overlap."""
    a, b = run_lists(ref), run_lists(new)
    rows = []
    for name in sorted(set(a) & set(b)):
        common = sorted(set(a[name]) & set(b[name]))
        if not common:
            continue
        same = sum(a[name][m] == b[name][m] for m in common)
        top1 = sum(bool(a[name][m]) and bool(b[name][m]) and a[name][m][0] == b[name][m][0] for m in common)
        jac = [len(set(a[name][m][:depth]) & set(b[name][m][:depth])) / max(1, len(set(a[name][m][:depth]) | set(b[name][m][:depth])))
               for m in common]
        rows.append({"list": name, "molecules": len(common), "identical": round(same / len(common), 4),
                     "same_top1": round(top1 / len(common), 4), f"jaccard_top{depth}": round(float(np.mean(jac)), 4)})
    only = sorted(set(a) ^ set(b))
    if only:
        rows.append({"list": "only in one run: " + ", ".join(only)})
    return pd.DataFrame(rows)


def cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--notebook", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--master", required=True, help="master data: datasets/<owner>/<slug>")
    p.add_argument("--comp", required=True, help="competition folder: train/test parquet, sample")
    p.add_argument("--hide", default=None, help="truth.csv whose molecules leave Engine 1's pool (class-2 runs)")
    p.add_argument("--override", action="append", default=[], help="owner/slug/file=PATH (repeatable)")
    m = sub.add_parser("imports", help="list third-party modules a prepared ROOT imports")
    m.add_argument("--root", required=True)
    e = sub.add_parser("evalcomp")
    e.add_argument("--comp", required=True)
    e.add_argument("--splits", default="splits")
    e.add_argument("--assignment", required=True, help="splitk_assignment.parquet")
    e.add_argument("--out", required=True)
    e.add_argument("--roles", default="gold")
    e.add_argument("--folds", default="0,1,2,3,4")
    e.add_argument("--setting", default="c1", choices=["c1", "c2"])
    e.add_argument("--max-mols", type=int, default=None)
    e.add_argument("--max-spectra", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--truth", required=True)
    s.add_argument("--out", default=None, help="per-molecule CSV")
    g = sub.add_parser("grid", help="MRR@25 of each merge-grid variant, per run and role, from their scores.csv")
    g.add_argument("runs", nargs="+")
    q = sub.add_parser("pool", help="per-fold runs scored as one test, optionally against a baseline run")
    q.add_argument("runs", nargs="+")
    q.add_argument("--baseline", nargs="*", default=[], help="run(s) over the same molecules (pooled too)")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("new")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    if a.cmd == "prepare":
        r = prepare(a.notebook, a.root, a.master, a.comp, a.hide, a.override)
        print(json.dumps({k: r.get(k) for k in ("patches", "rewritten", "hidden", "overrides", "script")}, indent=1),
              f"\n{len(r['datasets'])} datasets mirrored")
    elif a.cmd == "imports":
        print(" ".join(imported_modules(a.root)))
    elif a.cmd == "evalcomp":
        evalcomp(a.comp, a.splits, a.assignment, a.out, tuple(a.roles.split(",")),
                 tuple(int(x) for x in a.folds.split(",")), a.setting, a.max_mols, a.max_spectra)
    elif a.cmd == "score":
        sc = score(a.run, a.truth)
        if a.out:
            sc.to_csv(a.out, index=False)
        print(summarise(sc).to_string(index=False))
    elif a.cmd == "pool":
        base = [r for r in a.baseline if (Path(r) / "scores.csv").exists()]
        print(pooled(a.runs, base or None).to_string(index=False))
    elif a.cmd == "grid":
        print(grid_table(a.runs).to_string())
    else:
        print(compare(a.ref, a.new).to_string(index=False))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    cli()
