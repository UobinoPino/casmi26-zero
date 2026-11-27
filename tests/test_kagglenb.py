"""kagglenb: a notebook becomes a script for this machine; offline test folders; run scoring."""

import json
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

from casmi26 import kagglenb, splitk


def _notebook(path, cells):
    nb = {"cells": [{"cell_type": "code", "source": c} for c in cells] + [{"cell_type": "markdown", "source": "x"}]}
    path.write_text(json.dumps(nb))
    return path


GPU = ("gpu = subprocess.check_output(\n    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()\n"
       "assert 'T4' in gpu, gpu\n")


def test_script_rewrites_paths_patches_once_and_runs(tmp_path):
    root = tmp_path / "root"
    nb = _notebook(tmp_path / "nb.ipynb", [
        "import os, glob, subprocess\n" + GPU,
        ("hits = glob.glob('/kaggle/input/**/hello.txt', recursive=True)\n"
         "open('/kaggle/working/out.txt', 'w').write(open(hits[0]).read() + gpu)\n"),
    ])
    master = tmp_path / "master"
    (master / "datasets" / "own" / "ds" / "sub").mkdir(parents=True)
    (master / "datasets" / "own" / "ds" / "sub" / "hello.txt").write_text("hi ")
    (master / "datasets" / "own" / "ds" / "runner.py").write_text("P = '/kaggle/working/x'\n")
    comp = tmp_path / "comp"
    comp.mkdir()
    (comp / "test.parquet").write_text("not really")
    r = kagglenb.prepare(nb, root, master, comp)
    assert r["patches"] == {"gpu-name": 1, "gpu-is-t4": 1, "s-tau": 0, "r-tau": 0, "e1-dump": 0, "e2-extra": 0, "fold-sha": 0}
    assert r["rewritten"] == {"own/ds": ["runner.py"]}
    assert f"P = '{root.resolve()}/working/x'" in (root / "input/datasets/own/ds/runner.py").read_text()
    assert (root / "input/competitions" / kagglenb.COMP_SLUG / "test.parquet").is_symlink()
    out = subprocess.run([sys.executable, str(root / "run.py")], capture_output=True, text=True, check=False,
                         env={"CASMI_GPU_NAME": "NVIDIA L4", "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    assert (root / "working/out.txt").read_text() == "hi NVIDIA L4"
    # a notebook the patches no longer fit fails before anything runs
    with pytest.raises(ValueError, match="exactly once"):
        kagglenb.build_script(_notebook(tmp_path / "nb2.ipynb", ["print(1)"]), root)


def test_evalcomp_hides_the_answers_and_score_reads_runs(synthetic_data, tmp_path):
    t = pd.read_parquet(synthetic_data / "train.parquet", columns=["inchikey14", "ingest_lib"])
    silver = tmp_path / "silver.txt"
    silver.write_text("\n".join(sorted(set(t.loc[t.ingest_lib == "enveda-180", "inchikey14"]))[:3]) + "\n")
    sp = tmp_path / "splits"
    splitk.build(synthetic_data, sp, silver, folds=5, holdout_gold=0, holdout_silver=0.0)
    ev = pd.read_csv(sp / "splitk_eval.csv")
    out = {}
    for setting in ("c1", "c2"):
        out[setting] = tmp_path / setting
        s = kagglenb.evalcomp(synthetic_data, sp, sp / "splitk_assignment.parquet", out[setting],
                              roles=("gold", "silver"), setting=setting, log=lambda m: None)
        assert s["molecules"] == ev.metric_key.nunique()
    truth = pd.read_csv(out["c1"] / "truth.csv")
    test = pd.read_parquet(out["c1"] / "test.parquet")
    assert pq.read_schema(out["c1"] / "test.parquet").names == pq.read_schema(synthetic_data / "test.parquet").names
    assert set(test.molecule_id) == set(truth.molecule_id)
    assert test.groupby("molecule_id").size().max() <= 6
    e2 = pd.read_csv(out["c2"] / "e2_extra.csv")          # the answers, as Engine 2 candidates (setting c2e)
    assert list(e2.columns) == ["ik", "smi"] and len(e2) == len(truth) and e2.ik.notna().all()
    a = pd.read_parquet(sp / "splitk_assignment.parquet")
    iks = set(a.loc[a.metric_key.isin(truth.metric_key), "inchikey14"])
    for setting, tr in ((s, pd.read_parquet(out[s] / "train.parquet")) for s in out):
        hidden = tr[tr.inchikey14.isin(iks)]
        if setting == "c2":
            assert hidden.empty  # class-2 setting: no spectrum of an answer is left
        else:  # class-1 setting: only the query libraries' spectra of the answers are gone
            assert not hidden.ingest_lib.isin(["enveda-np-examples"]).any()
            assert len(tr) > len(pd.read_parquet(out["c2"] / "train.parquet"))
    # scoring: a run whose final list has the answer second, and an engine list without it
    run = tmp_path / "run"
    run.mkdir()
    smi = dict(zip(truth.molecule_id, truth.smiles))
    pd.DataFrame({"molecule_id": list(smi), "smiles": [f"C;{s}" for s in smi.values()]}).to_csv(run / "submission.csv", index=False)
    (run / "eng_lists.json").write_text(json.dumps({m: {"smiles": ["C"], "keys": []} for m in smi}))
    summ = kagglenb.summarise(kagglenb.score(run, out["c1"] / "truth.csv")).set_index("list")
    assert (summ.loc["submission", "mrr25"] == 0.5).all() and (summ.loc["eng_lists", "in_list"] == 0).all()
    cmp = kagglenb.compare(run, run).set_index("list")
    assert (cmp["identical"] == 1).all()


def test_imported_modules_skips_stdlib_and_local_code(tmp_path):
    (tmp_path / "input/datasets/o/d/pkg").mkdir(parents=True)
    (tmp_path / "input/datasets/o/d/pkg/helper.py").write_text("import yaml\nfrom pkg import helper\n")
    (tmp_path / "run.py").write_text("import os, json\nimport numpy as np\nCODE = 'x = 1\\nfrom torch_scatter import x\\nimport helper'\n")
    assert kagglenb.imported_modules(tmp_path) == ["numpy", "torch_scatter", "yaml"]


def test_hide_in_pool_takes_molecules_out_of_engine_1(tmp_path):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi26.metric import metric_key

    smiles = sorted(["CCO", "OCC(=O)O", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"], key=lambda s: ExactMolWt(Chem.MolFromSmiles(s)))
    master = tmp_path / "master"
    pool = master / "datasets" / "a" / "v2-pool"
    code = master / "datasets" / "a" / "code" / "casmi"
    pool.mkdir(parents=True)
    code.mkdir(parents=True)
    pd.DataFrame({"key": [metric_key(s) for s in smiles], "smiles": smiles,
                  "mass": [ExactMolWt(Chem.MolFromSmiles(s)) for s in smiles]}).to_parquet(pool / "pool_meta.parquet")
    (code / "__init__.py").write_text("")
    (code / "pool.py").write_text(
        "import numpy as np, pandas as pd\n"
        "class Pool:\n"
        "    def __init__(self, path):\n"
        "        self.mass = pd.read_parquet(path).mass.values\n"
        "    def window(self, target, ppm):\n"
        "        tol = target * ppm * 1e-6\n"
        "        return np.arange(np.searchsorted(self.mass, target - tol), np.searchsorted(self.mass, target + tol, 'right'))\n")
    comp = tmp_path / "comp"
    comp.mkdir()
    truth = tmp_path / "truth.csv"
    pd.DataFrame({"molecule_id": ["v1"], "smiles": [smiles[2]], "metric_key": [metric_key(smiles[2])]}).to_csv(truth, index=False)
    nb = _notebook(tmp_path / "nb.ipynb", [
        "import os, sys, glob, subprocess\n" + GPU,
        ("sys.path.insert(0, glob.glob('/kaggle/input/**/code', recursive=True)[0])\n"
         "from casmi.pool import Pool\n"
         "import pandas as pd\n"
         "P = Pool(glob.glob('/kaggle/input/**/pool_meta.parquet', recursive=True)[0])\n"
         "keys = pd.read_parquet(glob.glob('/kaggle/input/**/pool_meta.parquet', recursive=True)[0]).key\n"
         "open('/kaggle/working/out.txt', 'w').write(' '.join(str(len(P.window(m, 5))) for m in P.mass) + '|' + keys.iloc[2])\n"),
    ])
    root = tmp_path / "root"
    r = kagglenb.prepare(nb, root, master, comp, hide=truth)
    assert r["hidden"] == {"molecules": 1, "molecules_in_pool": 1, "rows_hidden": 1}
    assert (master / "datasets/a/v2-pool/pool_meta.parquet").exists()  # the master copy is untouched
    assert pd.read_parquet(master / "datasets/a/v2-pool/pool_meta.parquet").key.iloc[2] == metric_key(smiles[2])
    env = {"CASMI_GPU_NAME": "x", "PATH": "/usr/bin:/bin", "CASMI_HIDE_PIDS": str(root / "hide_pids.npy")}
    out = subprocess.run([sys.executable, str(root / "run.py")], capture_output=True, text=True, check=False, env=env)
    assert out.returncode == 0, out.stderr
    assert (root / "working/out.txt").read_text() == "1 1 0 1|HIDDEN000000002"


def test_override_replaces_a_dataset_file_only_in_the_run(tmp_path):
    master = tmp_path / "m"
    (master / "datasets/o/models").mkdir(parents=True)
    (master / "datasets/o/models/fpnet_0.pt").write_text("shipped")
    comp = tmp_path / "comp"
    comp.mkdir()
    new = tmp_path / "new.pt"
    new.write_text("retrained")
    nb = _notebook(tmp_path / "nb.ipynb", ["import subprocess\n" + GPU])
    root = tmp_path / "root"
    r = kagglenb.prepare(nb, root, master, comp, overrides=[f"o/models/fpnet_0.pt={new}"])
    assert (root / "input/datasets/o/models/fpnet_0.pt").read_text() == "retrained"
    assert (master / "datasets/o/models/fpnet_0.pt").read_text() == "shipped" and len(r["overrides"]) == 1
    with pytest.raises(FileNotFoundError):
        kagglenb.override(root, f"o/models/fpnet_9.pt={new}")


def test_merge_grid_replays_from_the_merge_cell(tmp_path):
    merge_cell = ("def merge(base, base_keys, pc, pc_keys, slots, n=25):\n    return base\n"
                  "S_TAU, POP_TAU = 6.0, 5.0\n"
                  "rel = 300.0\n"
                  "pick = 'pc' if (rel > 250.0) and LIB_TAU < 1 else 'base'\n"
                  "open('submission.csv', 'w').write(f'molecule_id,smiles\\nm1,{pick}-{S_TAU}-{SLOTS_AGG}\\n')\n")
    nb = _notebook(tmp_path / "nb.ipynb", [
        "import subprocess\n" + GPU + "LIB_TAU, REL_TH = 0.9, 600.0\nSLOTS_AGG, SLOTS_GENTLE = [2, 4], [4, 8]\n",
        merge_cell,
        "open('after.txt', 'a').write(open('submission.csv').read().split()[-1] + '\\n')\n",
    ])
    master = tmp_path / "m"
    (master / "datasets").mkdir(parents=True)
    comp = tmp_path / "comp"
    comp.mkdir()
    root = tmp_path / "root"
    r = kagglenb.prepare(nb, root, master, comp)
    assert r["patches"]["s-tau"] == 1 and r["patches"]["r-tau"] == 1
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({"base": {}, "strict": {"R_TAU": 1000.0}, "slots": {"SLOTS_AGG": [1], "S_TAU": 2.0}}))
    env = {"CASMI_GPU_NAME": "x", "PATH": "/usr/bin:/bin", "CASMI_MERGE_GRID": str(grid)}
    out = subprocess.run([sys.executable, str(root / "run.py")], capture_output=True, text=True, check=False, env=env)
    assert out.returncode == 0, out.stderr
    w = root / "working"
    got = {f.stem: f.read_text().splitlines()[-1] for f in (w / "merge_grid").glob("*.csv")}
    assert got == {"submission_base": "m1,pc-6.0-[2, 4]", "submission_strict": "m1,base-6.0-[2, 4]",
                   "submission_slots": "m1,pc-2.0-[1]"}
    assert (w / "submission.csv").read_text().splitlines()[-1] == "m1,pc-6.0-[2, 4]"  # restored
    assert "reproduced: True" in out.stdout
    assert len((w / "after.txt").read_text().splitlines()) == 5  # the cells after the merge ran each time
    assert {"grid_base", "grid_strict", "grid_slots"} <= set(kagglenb.run_lists(w))


def test_grid_table_puts_every_rule_next_to_every_class(tmp_path):
    for run, role in (("s", "silver"), ("g", "gold")):
        (tmp_path / run).mkdir()
        pd.DataFrame({"list": ["submission", "grid_a", "grid_a", "eng_lists"], "role": role, "rank": [1, 2, None, 1],
                      "rr": [1.0, 0.5, 0.0, 1.0]}).to_csv(tmp_path / run / "scores.csv", index=False)
    t = kagglenb.grid_table([tmp_path / "s", tmp_path / "g"])
    assert list(t.index) == ["grid_a", "submission"]
    assert t.loc["grid_a", "silver_mrr25"] == 0.25 and t.loc["submission", "gold_top1"] == 1.0


def test_pool_scores_fold_runs_as_one_test_against_the_same_molecules_of_a_baseline(tmp_path):
    def run(name, rows):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame([{"list": "submission", "molecule_id": m, "role": r, "fold": f, "rank": k, "list_len": 25,
                       "rr": 1.0 / k if k else 0.0} for m, r, f, k, _ in rows]).to_csv(d / "scores.csv", index=False)
        pd.DataFrame([{"molecule_id": m, "metric_key": key, "role": r, "fold": f} for m, r, f, _, key in rows]
                     ).to_csv(d / "truth.csv", index=False)
        return d

    f0 = run("f0", [("a", "gold", 0, 1, "K1"), ("b", "gold", 0, 2, "K2")])
    f1 = run("f1", [("a", "gold", 1, None, "K3")])                     # molecule ids repeat across runs
    base = run("base", [("x", "gold", 0, 1, "K1"), ("y", "gold", 0, 1, "K2"), ("z", "gold", 1, 1, "K3"),
                        ("w", "gold", 2, 5, "K9")])                     # K9: not in the fold runs
    t = kagglenb.pooled([f0, f1], base).set_index("list")
    assert t.loc["submission", "molecules"] == 3 and t.loc["submission", "mrr25"] == 0.5
    assert t.loc["submission", "molecules_base"] == 3 and t.loc["submission", "mrr25_base"] == 1.0
    assert t.loc["submission", "mrr25_change"] == -0.5
    b0 = run("b0", [("x", "gold", 0, 1, "K1"), ("y", "gold", 0, 1, "K2")])
    b1 = run("b1", [("z", "gold", 1, 1, "K3")])
    t2 = kagglenb.pooled([f0, f1], [b0, b1]).set_index("list")      # a baseline made of fold runs too
    assert t2.loc["submission", "molecules_base"] == 3 and t2.loc["submission", "mrr25_base"] == 1.0


def test_override_finds_a_dataset_file_in_a_subfolder(tmp_path):
    d = tmp_path / "root" / "input" / "datasets" / "o" / "s" / "v2"
    d.mkdir(parents=True)
    (d / "m.pt").write_text("old")
    new = tmp_path / "new.pt"
    new.write_text("new")
    kagglenb.override(tmp_path / "root", f"o/s/m.pt={new}")
    assert (d / "m.pt").read_text() == "new" and (d / "m.pt").is_symlink()
    with pytest.raises(FileNotFoundError):
        kagglenb.override(tmp_path / "root", f"o/s/nope.pt={new}")


def test_override_updates_a_hash_manifest_in_the_mirror_only(tmp_path):
    import hashlib

    master = tmp_path / "master"
    master.mkdir()
    (master / "fe_A.pt").write_text("old")
    (master / "MANIFEST.json").write_text(json.dumps({"files": {"fe_A.pt": hashlib.sha256(b"old").hexdigest(), "x": "1"}}))
    d = tmp_path / "root" / "input" / "datasets" / "o" / "s"
    d.mkdir(parents=True)
    for f in ("fe_A.pt", "MANIFEST.json"):
        (d / f).symlink_to(master / f)                        # the mirror: per-file links into the master copy
    new = tmp_path / "new.pt"
    new.write_text("new")
    note = kagglenb.override(tmp_path / "root", f"o/s/fe_A.pt={new}")
    assert "manifest updated" in note
    m = json.loads((d / "MANIFEST.json").read_text())
    assert m["files"]["fe_A.pt"] == hashlib.sha256(b"new").hexdigest() and m["files"]["x"] == "1"
    assert json.loads((master / "MANIFEST.json").read_text())["files"]["fe_A.pt"] == hashlib.sha256(b"old").hexdigest()
    assert (master / "fe_A.pt").read_text() == "old"



def test_pc_k_patch_writes_a_bare_number_and_only_when_asked(tmp_path, monkeypatch):
    import json as _json

    from casmi26 import kagglenb as kn
    src = "CORE = 'PPM = 10.0\\nK = 25\\n'\n"            # probe_core2.py held in a single-quoted string
    nb = tmp_path / "nb.ipynb"
    nb.write_text(_json.dumps({"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                                          "source": [src]}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    patches = {"pc-k": kn.PATCHES["pc-k"]}
    monkeypatch.delenv("CASMI_PC_K", raising=False)
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert "pc-k" not in hits and "K = 25" in script
    monkeypatch.setenv("CASMI_PC_K", "200")
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert hits == {"pc-k": 1} and "K = 200" in script
    compile(script, "run.py", "exec")


def test_pool_sha_patch_only_when_set(tmp_path, monkeypatch):
    from casmi26 import kagglenb as kn
    old = kn.PATCHES["pool-sha"][0]
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                                         "source": ["PINS = {" + old + "}\n"]}], "metadata": {}, "nbformat": 4,
                              "nbformat_minor": 5}))
    patches = {"pool-sha": kn.PATCHES["pool-sha"]}
    monkeypatch.delenv("CASMI_POOL_META_SHA", raising=False)
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert "pool-sha" not in hits and old in script
    monkeypatch.setenv("CASMI_POOL_META_SHA", "ab" * 32)
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert hits == {"pool-sha": 1} and "'pool_meta.parquet': '" + "ab" * 32 + "'" in script
    monkeypatch.setenv("CASMI_POOL_META_SHA", "nothex")
    with pytest.raises(ValueError):
        kn.build_script(nb, tmp_path, patches)


def test_lam_patches(tmp_path, monkeypatch):
    from casmi26 import kagglenb as kn
    src = kn.PATCHES["ice-lam"][0] + "\n" + kn.PATCHES["gl-lam"][0] + "\n"
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                                         "source": [src]}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    patches = {k: kn.PATCHES[k] for k in ("ice-lam", "gl-lam")}
    monkeypatch.delenv("CASMI_ICE_LAM", raising=False); monkeypatch.setenv("CASMI_GL_LAM", "0")
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert hits == {"gl-lam": 1} and "GL_LAM, GL_BUDGET = {}, dict(" in script and "), 0.0, 4000" in script
    assert "ICE_PC = 60, 1.0, 5400" in script
    monkeypatch.setenv("CASMI_ICE_LAM", "2")
    script, hits = kn.build_script(nb, tmp_path, patches)
    assert hits == {"ice-lam": 1, "gl-lam": 1} and "ICE_PC = 60, 2.0, 5400" in script
    compile(script, "run.py", "exec")


def _pinning_notebook(tmp_path, inner_cells, modules):
    import base64
    import hashlib

    inner = {"cells": [{"cell_type": "markdown", "source": "m"}] + [{"cell_type": "code", "source": [c]} for c in inner_cells]}
    raw = json.dumps(inner).encode()
    pin = "MODULES = {}\n" + "".join(f"MODULES[{k!r}] = {v!r}\n" for k, v in modules.items())
    pin += "MODULE_SHA256 = " + json.dumps({k: hashlib.sha256(v.encode()).hexdigest() for k, v in modules.items()}) + "\n"
    pin += f"FROZEN_SHA256 = {hashlib.sha256(raw).hexdigest()!r}\nFROZEN_B64 = {base64.b64encode(raw).decode()!r}\nprint(len(MODULES))\n"
    outer = ("import base64, hashlib, json\nraw = base64.b64decode(FROZEN_B64)\n"
             "assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA256\n"
             "for n, t in MODULES.items():\n    assert hashlib.sha256(t.encode()).hexdigest() == MODULE_SHA256[n], n\n"
             "scope = {'__name__': 'inner'}\n"
             "for c in json.loads(raw)['cells']:\n    if c['cell_type'] == 'code':\n        exec(''.join(c['source']), scope)\n"
             "open('/kaggle/working/outer.txt', 'w').write(MODULES['m.py'])\n")
    return _notebook(tmp_path / "pin.ipynb", [pin, outer])


def test_a_pinned_notebook_is_patched_rewritten_and_rehashed(tmp_path):
    # the 0.487 base keeps the 0.465 pipeline inside as base64 with its hash: the patches and the path rewrite must
    # reach that code, the hashes must follow, and no pinned cell may move (the outer notebook uses their indices)
    root = tmp_path / "root"
    nb = _pinning_notebook(tmp_path, ["import subprocess\n" + GPU + "open('/kaggle/working/inner.txt', 'w').write(gpu + str(_V))\n",
                                      "x = 1\n"], {"m.py": "P = '/kaggle/input/x'\n"})
    script, hits = kagglenb.build_script(nb, root)
    assert hits["gpu-name"] == 1 and hits["gpu-is-t4"] == 1
    (root / "working").mkdir(parents=True)
    (root / "run.py").write_text(script)
    subprocess.run([sys.executable, str(root / "run.py")], check=True, env={"CASMI_GPU_NAME": "Test GPU", "PATH": "/usr/bin:/bin"})
    assert (root / "working/inner.txt").read_text() == "Test GPU{}"          # patched, rewritten, prelude's _V there
    assert (root / "working/outer.txt").read_text() == f"P = '{root}/input/x'\n"
    ns = {}
    exec(kagglenb.repin(kagglenb.code_cells(nb)[0], root, {})[0], ns)
    import base64
    inner = json.loads(base64.b64decode(ns["FROZEN_B64"]))
    assert [c["cell_type"] for c in inner["cells"]] == ["markdown", "code", "code"]
    assert "CASMI_HIDE_PIDS" in inner["cells"][1]["source"][0] and "_os.chdir" not in inner["cells"][1]["source"][0]
    assert inner["cells"][2]["source"] == ["x = 1\n"]


def test_run_lists_reads_every_stage_list_of_the_0487_base(tmp_path):
    (tmp_path / "variants").mkdir()
    for f in ("submission.csv", "submission_baseline0465.csv", "submission_before_rr8.csv", "variants/submission_V2.csv"):
        pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CC;CO"]}).to_csv(tmp_path / f, index=False)
    lists = kagglenb.run_lists(tmp_path)
    assert set(lists) == {"submission", "submission_baseline0465", "submission_before_rr8", "variant_V2"}
    assert lists["variant_V2"]["m1"] == ["CC", "CO"]
