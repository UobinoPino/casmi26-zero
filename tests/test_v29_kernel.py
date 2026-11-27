"""The combined-notebook kernel (kaggle/v29/submit.py) end to end, on stand-ins.

The public datasets (the v4 engine, PubChem tier, ICEBERG, GLACIER, ...) are replaced by small
modules and files with the same names and call signatures, and the four subprocesses (pip, the
second engine, the PubChem channel, our own pipeline) by a dispatcher that writes their outputs.
What runs for real is the kernel itself: every stage, both modes (save-version smoke run and
hidden-test rerun), the list assembly, the consensus, the audit and the submission file."""

import hashlib
import importlib.util
import json
import pickle
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_kernels", ROOT / "scripts" / "make_kernels.py")
make_kernels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_kernels)

VISIBLE_SIG = "654e030e4173780e945252b4a5adf70b"
POOL = []
for _n in range(2, 14):
    POOL += ["C" * _n + "O", "C" * (_n - 1) + "OC", "C" * _n + "N", "C" * (_n - 1) + "NC"]
POOL = POOL[:48]


def stub_key(s):
    return hashlib.sha1(s.encode()).hexdigest()[:14].upper()


CHEM = '''import hashlib
import numpy as np
_T = [0.0]  # the neutral mass the pool was last asked for: every stand-in structure has it
def score_key(s):
    return hashlib.sha1(s.encode()).hexdigest()[:14].upper()
def neutral_mass(prec, adducts):
    return np.asarray(prec, float) - np.array([1.007 if str(a).endswith('+') else -1.007 for a in adducts])
def standardize_smiles(s):
    return s
def mol_props(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s)
    return None if m is None else (CalcMolFormula(m), _T[0], m.GetNumHeavyAtoms())
def raw_fingerprint(s):
    return np.ones(16, np.uint8)
'''
ENGINE = '''from types import SimpleNamespace
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
FEATURES = ['f0', 'f1']
class EngineCfg:
    def __init__(self, generate=True, **gen):
        self.generate, self.gen = generate, gen
class Engine:
    def __init__(self, L, P, tfp, cfg, bank):
        self.L, self.P, self.pool, self.bank, self._gen = L, P, P, bank, []
        self.cfg = SimpleNamespace(ppm_win=10.0, ppm_fallback=30.0, max_query_spectra=16, search=SimpleNamespace(
            ppm_win=10.0, tol=0.01, ppm_tol=10.0, floor=0.0, topk=64, power=0.5, ent_weight=True), **cfg.gen)
    def generate(self, analogs, target, exclude_keys):
        return [g for g in self._gen if g['key'] not in exclude_keys]
    def candidates(self, target, drop_pid=-1, generated=None):
        from casmi.pool import POOL
        rows = [int(p) for p in self.pool._rows if p != drop_pid]
        g = list(generated or [])
        smi = [POOL[p] for p in rows] + [x['smiles'] for x in g]
        return SimpleNamespace(pid=np.array(rows + [-1] * len(g)), key=[self.pool.key[p] for p in rows] + [x['key'] for x in g],
                               smiles=smi, formula=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in smi],
                               is_gen=np.array([0.0] * len(rows) + [1.0] * len(g), np.float32))
'''
POOLMOD = f'''import numpy as np
from casmi import chem
from casmi.chem import score_key
POOL = {POOL!r}
class Pool:
    def __init__(self, d):
        self.key = np.array([score_key(s) for s in POOL], dtype=object)
        self.bits, self._rows = np.arange(8), np.arange(3)
        self.train_sid = np.where(np.arange(len(POOL)) % 2 == 0, 0, -1)  # every other pool structure has a library spectrum
    def window(self, target, ppm):
        chem._T[0] = float(target)
        return np.asarray(self._rows, int)
'''
LIBMOD = '''import numpy as np
from casmi import spectra
class Library:
    def __init__(self, d):
        self.d, self.sid = d, np.zeros(1, int)
        self.off = self.mz = self.it = np.zeros(1)
    def prep(self, mz, it, search):
        return np.asarray(mz), np.asarray(it)
    def window(self, target, ppm, exclude, mode):
        spectra._T[0] = float(target)
        return np.array([0])
'''
SPECTRA = '''import numpy as np
_T = [0.0]
def search(qm, qp, lc, *a):  # the library similarity V1FE.run reports for this mass
    return np.full(len(lc), 0.95 if int(_T[0]) % 2 else 0.3)
'''
V1ENGINE = f'''import numpy as np
from types import SimpleNamespace
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from casmi.chem import score_key
POOL = {POOL!r}
class _Deriv:
    def self_test(self):
        return 0
class V1FE:
    def __init__(self, E, fe_files, families, device='cpu'):
        self.E, self.mods = E, {{'derivation': _Deriv()}}
        self.salt = sum(map(ord, E.bank.files[0]))
    def run(self, spectra, target):
        rng = np.random.default_rng(int(target * 100) + self.salt)
        pid = rng.choice(np.arange(-4, len(POOL)), size=30, replace=False)
        self.E.pool._rows = np.array([p for p in pid if p >= 0])
        self.E._gen = [dict(smiles='C' * (8 - p) + 'Cl', key=score_key('C' * (8 - p) + 'Cl')) for p in pid if p < 0]
        C = self.E.candidates(target, -1, self.E.generate([], target, set()))  # as the engine: generator, then candidates
        lib_max = 0.95 if int(target) % 2 else 0.3
        return C, rng.random((len(C.pid), 2)), rng.random((len(C.pid), 1)), ['g0'], {{'lib_max': lib_max}}
    def view(self, rec, prep, target, C, X, features_v1):
        return SimpleNamespace(is_gen=None)
'''
ICE = '''import json, os
from collections import Counter
def ice_candidates(smis, forms, n):
    smis, forms = list(smis)[:n], list(forms)[:n]
    c = Counter(forms)
    return [s for s, f in zip(smis, forms) if c[f] >= 2]
def build_ice_input(te, cands):  # as the real one: every molecule, with the spectra ICEBERG knows the adduct of
    return [{'mid': m, 'cands': list(c),
             'spectra': [{'adduct': a} for a in te[te.molecule_id == m].adduct if a in ('[M+H]+', '[M+Na]+')]}
            for m, c in cands.items()]
def run_ice(pkg, items, workdir, device='cuda', budget_s=0, site=None):
    os.makedirs(workdir, exist_ok=True)
    json.dump({'status': 'ok', 'n_mols': len(items)}, open(os.path.join(workdir, 'ice_out.json.meta.json'), 'w'))
    # (generated stand-ins end in Cl: the forward model likes them, so some stay in the final lists)
    return {str(it['mid']): {s: float(len(s) % 5) + 4.0 * s.endswith('Cl') for s in it['cands']} for it in items if it['spectra']}
def within_formula(forms, tot, n):  # as the real models: candidates of one formula trade places, nothing else moves
    out, groups = list(range(n)), {}
    for i in range(n):
        groups.setdefault(forms[i], []).append(i)
    for slots in groups.values():
        for slot, i in zip(slots, sorted(slots, key=lambda i: -tot[i])):
            out[slot] = i
    return out
def rerank(smis, keys, scs, forms, ice, lam=1.0, top_n=60):
    n = min(top_n, len(smis))
    tot = [float(scs[i]) + lam * (ice.get(smis[i]) or 0.0) for i in range(n)]
    return within_formula(forms, tot, n) + list(range(n, len(smis)))
'''
GLF = '''import json, os
def run_gl(pkg, items, workdir, device='cuda', budget_s=0, site=None, wheels=None):
    os.makedirs(workdir, exist_ok=True)
    json.dump({'status': 'ok', 'n_mols': len(items)}, open(os.path.join(workdir, 'gl_out.json.meta.json'), 'w'))
    return {str(it['mid']): {s: float(len(s) % 3) for s in it['cands']} for it in items}
def rerank_multi(smis, keys, scs, forms, scores, lams, top_n=60):
    from fuse import within_formula
    n = min(top_n, len(smis))
    tot = [float(scs[i]) + sum(l * (d.get(smis[i]) or 0.0) for d, l in zip(scores, lams)) for i in range(n)]
    return within_formula(forms, tot, n) + list(range(n, len(smis)))
'''
FIORA = '''import json, sys
query, cands, out, budget = sys.argv[1:5]
cands = json.load(open(cands))
res = {m: {s: float(len(s) % 7) for s in c} for m, c in cands.items()}
json.dump(res, open(out, 'w'))
json.dump({'finished_molecules': len(res), 'predictions': sum(map(len, res.values())),
           'valid_scores': sum(map(len, res.values())), 'seconds': 1.0}, open(out + '.meta.json', 'w'))
print('fiora stand-in: budget', budget, 'molecules', len(res))
'''
EXT_ONLY = "CCCCCCCCCCCCCCCCCCCCCCO"  # a reference structure no engine lists


def ext_meta(test: pd.DataFrame) -> pd.DataFrame:
    """An ExtLib look-alike: for each test molecule, a reference spectrum of the second engine's first candidate at
    the molecule's own precursor and adduct (even molecules: with a library key that is not the metric's), one of a
    structure no engine lists, and one of another structure 100 ppm away."""
    rows = []
    for i, (_, g) in enumerate(test.groupby("molecule_id", sort=False)):
        r = g.iloc[-1]
        for smi, key, dppm in ((POOL[i], stub_key(POOL[i]) if i % 2 else "NOTTHEMETRICKEY", 5.0), (EXT_ONLY, "EXTONLYKEY0000", -5.0),
                               ("CCCCCCCCCCCCCCCCCCCCCCCCN", "FARAWAYKEY0000", 100.0)):  # fmt: skip
            rows.append({"adduct": r.adduct, "precursor_mz": float(r.precursor_mz) * (1 + dppm * 1e-6),
                         "normalized_smiles": smi, "inchikey14": key, "source": "stand-in"})  # fmt: skip
    return pd.DataFrame(rows)


def _ranker() -> dict:
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    booster = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 2},
                        lgb.Dataset(rng.random((60, 3)), label=rng.random(60)), num_boost_round=3)  # fmt: skip
    return {"features": ["f0", "f1", "g0"], "boosters": [booster.model_to_string()]}


def build_inputs(root: Path, data: Path, nh4: bool = False) -> Path:
    """A /kaggle/input look-alike: the competition data and every dataset the kernel reads."""
    inp = root / "input"
    files = {
        "casmi26-v4b-models/code/casmi/__init__.py": "",
        "casmi26-v4b-models/code/casmi/engine.py": ENGINE,
        "casmi26-v4b-models/code/casmi/build.py": "def build_spec_cache(path, out):\n    print('cache', path, out)\n",
        "casmi26-v4b-models/code/casmi/chem.py": CHEM,
        "casmi26-v4b-models/code/casmi/fpnet.py": "class ModelBank:\n    def __init__(self, files, device='cpu'):\n        self.files = files\n",
        "casmi26-v4b-models/code/casmi/library.py": LIBMOD,
        "casmi26-v4b-models/code/casmi/spectra.py": SPECTRA,
        "casmi26-v4b-models/code/casmi/frag.py": "def fragments_for_smiles(s):\n    return []\n",
        "casmi26-v4b-models/code/casmi/pool.py": POOLMOD,
        "casmi26-v4b-models/code/fe_v4/v1engine.py": V1ENGINE,
        "casmi26-v4b-models/MANIFEST.json": json.dumps({"files": {}, "families": ["derivation", "frag2"],
                                                        "fe_models": [], "ranker": {"file": "ranker.pkl"}}),
        "casmi26-v4b-models/fpnet_0.pt": "",
        "casmi26-v3-models/code/casmi/engine.py": "",
        "casmi26-v3-models/ranker_0.pkl": "",
        "casmi26-iceberg/ice_runner.py": "",
        "casmi26-iceberg/fuse.py": ICE,
        "casmi26-glacier/gl_runner.py": "",
        "casmi26-glacier/gl_fuse.py": GLF,
        "casmi26-fpnet-full1/fpnet_full1.pt": "",
        "casmi26-fp-models-v2/fp_merged_m1.pt": "",
        "casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz": "",
        "casmi26-ranker-features/rank_train.npz": "",
        "chebi-lipidmaps-casmi26/bio_fp.npy": "",
        "coconut-casmi26-candidates/coco_fp.npy": "",
        "casmi26-pubchem-popularity-prior/MANIFEST.json": "{}",
        "casmi26-fiora-os-v1/fiora/fiora_runner.py": FIORA,
        "casmi26-code/casmi26-0.0.0-py3-none-any.whl": "",
        "casmi26-wheels/rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl": "",
        "casmi26-coconut/coconut.parquet": "",
        "casmi26-pubchem/pubchem_smiles.parquet": "",
        "notebooks/me/casmi26-train-fp/fp_model.npz": "",
        "notebooks/me/casmi26-train-fp-single/fp_model_single.npz": "",
    }
    for rel, text in files.items():
        (inp / rel).parent.mkdir(parents=True, exist_ok=True)
        (inp / rel).write_text(text)
    (inp / "casmi26-v4b-models/ranker.pkl").write_bytes(pickle.dumps(_ranker()))
    n_pool, n_pc = len(POOL), 1000
    pd.DataFrame({"mass": np.arange(n_pool, dtype=float)}).to_parquet(inp / "casmi26-v2-pool/pool_meta.parquet") \
        if (inp / "casmi26-v2-pool").mkdir(parents=True) is None else None
    np.save(inp / "casmi26-v2-pool/train_fp_sel.npy", np.zeros((3, 4), np.uint8))
    (inp / "casmi26-pubchem-tier").mkdir(parents=True)
    np.save(inp / "casmi26-pubchem-tier/pc_smiles.npy", np.zeros(10, np.uint8))
    np.save(inp / "casmi26-pubchem-tier/pc_mass.npy", np.arange(n_pc, dtype=float))
    pop = inp / "casmi26-pubchem-popularity-prior"
    rng = np.random.default_rng(1)
    for name, n in (("pc_lsid", n_pc), ("pc_lpmid", n_pc), ("pool_lsid", n_pool), ("pool_lpmid", n_pool)):
        np.save(pop / f"{name}.npy", rng.random(n).astype(np.float32) * 5)
    comp = inp / "competitions/enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True)
    for f in ("train.parquet", "test.parquet"):
        (comp / f).write_bytes((data / f).read_bytes())
    if nh4:  # one molecule measured only as [M+NH4]+ and one only after water loss: ICEBERG has no spectrum of theirs
        te = pd.read_parquet(comp / "test.parquet")
        ids = list(te.molecule_id.unique())
        te.loc[te.molecule_id == ids[0], ["adduct", "ionization_mode"]] = ["[M+NH4]+", "positive"]
        te.loc[te.molecule_id == ids[1], ["adduct", "ionization_mode"]] = ["[M-H2O+H]+", "positive"]
        te.to_parquet(comp / "test.parquet")
    dreams = inp / "hengck23-dreams-enveda-casmi26"  # the safe tail's mass-indexed structures: alkanols around every target
    dreams.mkdir()
    np.save(dreams / "dreams_np_smiles.npy", np.array(["C" * k + "O" for k in range(1, 60)], dtype=object), allow_pickle=True)
    np.save(dreams / "dreams_np_mass.npy", np.array([14.01565 * k + 18.01056 for k in range(1, 60)]))
    (inp / "casmi26-extlib").mkdir()
    ext_meta(pd.read_parquet(data / "test.parquet")).to_parquet(inp / "casmi26-extlib/ext_meta.parquet")
    mids = pd.read_parquet(data / "test.parquet").molecule_id.unique()
    pd.DataFrame({"molecule_id": mids, "smiles": "CCO"}).to_csv(comp / "sample_submission.csv", index=False)
    return inp


def fake_run(real_run, calls):
    def run(cmd, *args, **kwargs):
        cmd = [str(c) for c in cmd]
        calls.append(cmd[1] if len(cmd) > 1 else cmd[0])
        if "pip" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1].endswith("eng_runner.py"):
            te, out = pd.read_parquet(cmd[2]), cmd[5]
            res = {}
            for i, m in enumerate(te.molecule_id.unique()):
                sm = POOL[i : i + 6] + ["CCCCCCCCCCCBr", "?not-a-smiles"][: 1 + i % 2]
                res[str(m)] = {"smiles": sm, "keys": [stub_key(s) for s in sm],
                               "scores": list(np.linspace(1, 0.1, len(sm)))}  # fmt: skip
            Path(out).write_text(json.dumps(res))
            env = kwargs.get("env") or {}
            seeds = tuple(range(int(env.get("CASMI_ENG_SEEDS", 2))))
            return subprocess.CompletedProcess(cmd, 0, f"engine 2: seeds {seeds} analogs {env.get('CASMI_ENG_N_ANALOG', 200)}\n"
                                                       f"engine lists {len(res)} 1s\n", "")
        if cmd[1].endswith("pc_runner.py"):
            te, out = pd.read_parquet(cmd[6]), cmd[7]
            env = kwargs.get("env") or {}
            depth, pop = int(env.get("CASMI_PC_K", 25)), "CASMI_POP_DIR" in env
            calls.append(f"pubchem depth {depth} popularity {pop}")
            res = {}
            for i, m in enumerate(te.molecule_id.unique()):
                pc = ["CC(C)" + "C" * k + "O" for k in range(i, i + 6)] + ["CC(C)" + "C" * (i + 1) + "OC"]
                pc += ["CC(C)" + "C" * k + "N" for k in range(i, i + depth - 7)][: max(0, depth - 25)]  # a deeper list on request
                res[str(m)] = {"pc": pc, "pc_fz": [9.0 - k for k in range(len(pc))], "pc_keys": [stub_key(s) for s in pc],
                               "fz_top": 900.0 if i % 2 else 50.0, "best_pool_fz": 10.0, "target": 100.0,
                               "pc_raw": pc[::-1], "pc_raw_fz": [8.0 - k for k in range(len(pc))],
                               "pc_raw_keys": [stub_key(s) for s in pc[::-1]],
                               "S": 7.0 if pop else 2.0, "top_pop": 6.0 if pop else 0.0}  # fmt: skip
            Path(out).write_text(json.dumps(res))
            return subprocess.CompletedProcess(cmd, 0, f"pc_runner done {len(res)} 1s\n", "")
        if cmd[1] == "-c" and "casmi26.library" in cmd[2]:
            a = cmd[3:]
            te = pd.read_parquet(Path(a[a.index("--data") + 1]) / "test.parquet")
            rows = [(m, ";".join(POOL[-(i + 3):])) for i, m in enumerate(te.molecule_id.unique())]
            pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(a[a.index("--out") + 1], index=False)
            slots = next(x for x in a if x.startswith("gate_slots=")).split("=")[1]
            calls.append(f"ours gate_slots {slots}")
            n = len(slots.split(","))  # as the pipeline: as many PubChem picks as slots; the first is also the channel's
            picks = [(m, ";".join((["CC(C)" + "C" * i + "O"] + ["CC(C)" + "C" * k + "S" for k in range(i, i + n)])[:n]), slots, "pubchem")
                     for i, m in enumerate(te.molecule_id.unique())]  # fmt: skip
            pd.DataFrame(picks, columns=["molecule_id", "smiles", "slots", "source"]).to_csv(a[a.index("--picks") + 1], index=False)
            return subprocess.CompletedProcess(cmd, 0, "ours ok\n", "")
        return real_run(cmd, *args, **kwargs)

    return run


def run_kernel(name, tmp_path, monkeypatch, synthetic_data, smoke):
    torch = pytest.importorskip("torch")
    render = make_kernels.render_v4b if name in make_kernels.V4B_VARIANTS else make_kernels.render_v29
    code, _ = render(name)
    inp = build_inputs(tmp_path, synthetic_data, nh4="surr" in name)
    work = tmp_path / "working"
    work.mkdir()
    monkeypatch.setenv("CASMI_KAGGLE_INPUT", str(inp))
    monkeypatch.setenv("CASMI_KAGGLE_WORKING", str(work))
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    calls = []
    monkeypatch.setattr(subprocess, "run", fake_run(subprocess.run, calls))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "stand-in GPU")
    if smoke:
        real_md5 = hashlib.md5
        monkeypatch.setattr(hashlib, "md5", lambda data=b"", **kw: SimpleNamespace(hexdigest=lambda: VISIBLE_SIG)
                            if data.startswith(b"s0") else real_md5(data, **kw))  # fmt: skip
    before = set(sys.modules)
    try:
        exec(compile(code, f"kaggle/{name}/submit.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    finally:
        for mod in set(sys.modules) - before:
            if mod.split(".")[0] in ("casmi", "v1engine", "fuse", "gl_fuse"):
                del sys.modules[mod]
    return work, calls


def kaggle_log(text: str) -> str:
    """The text as `kaggle kernels output` writes a log: one JSON record per line of output, with "<", ">" and "&"
    escaped. The checks read that file, so a pattern holding one of the three never matches (v0.27.0: the promotion
    kernels printed "S > 6.0", the file said "S \\u003e 6.0", and two sound kernels were not submitted)."""
    rows = [json.dumps({"stream_name": "stdout", "time": 0.0, "data": line + "\n"}) for line in text.splitlines()]
    return "[" + "\n,".join(rows).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026") + "\n]"


def shell_check(fn: str, log: Path, name: str) -> str:
    """scripts/ship.sh's own check of a kernel log (what decides whether a kernel is submitted), on the log as
    Kaggle stores it."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    stored = log.with_name(log.name + ".kaggle")
    stored.write_text(kaggle_log(log.read_text()))
    log = stored
    out = []
    for script in ("ship.sh", "finish.sh"):
        body = re.search(rf"^{fn}\(\) {{.*?^}}$", (ROOT / "scripts" / script).read_text(), re.MULTILINE | re.DOTALL)
        if body is None:  # finish.sh knows the v29 kernels only
            assert (script, fn) == ("finish.sh", "check_v4b")
            continue
        cmd = f'VERSION={version}\n{body.group(0)}\n{fn} "{log}" "{ROOT / "kaggle" / name}"\n'
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
        out.append((r.returncode, r.stdout))
    assert len({o for _, o in out}) == 1  # the two scripts check the same things
    return f"rc {out[0][0]}\n{out[0][1]}"


@pytest.mark.parametrize(("name", "smoke"), [("submit-v29-abc-epop-ours", True), ("submit-v29-abc", False),
                                             ("submit-v29-a", False), ("submit-v29-a-ours", True)])  # fmt: skip
def test_kernel_end_to_end(name, smoke, tmp_path, monkeypatch, capsys, synthetic_data):
    work, calls = run_kernel(name, tmp_path, monkeypatch, synthetic_data, smoke)
    log = capsys.readouterr().out
    (tmp_path / "kernel.log").write_text(log)
    sub = pd.read_csv(work / "submission.csv")
    samp = pd.read_csv(tmp_path / "input/competitions/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv")
    assert sub.molecule_id.tolist() == samp.molecule_id.tolist()
    assert sub.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25).all() and (sub.smiles != "CCO").all()
    audit = json.loads((work / "v29_audit.json").read_text())
    assert "AUDIT: complete" in log and audit["status"] == "complete", log[-3000:]
    assert "FAILED" not in log and "FALLBACK" not in log
    assert "SUBMISSION: v29" in log and "GL mh meta {" in log and "ICE meta {" in log
    abc = "abc" in name
    assert ("main pass C: errors 0" in log) == abc and ("GL all meta {" in log) == abc
    checked = shell_check("check_v29", tmp_path / "kernel.log", name)
    wrong = [ln for ln in checked.splitlines() if "FAIL" in ln and "package version" not in ln]
    if smoke:  # the save-version run on Kaggle: ship.sh must accept this log
        assert not wrong, checked
    else:  # a full run has no forced exercise: nothing else may be missing
        assert [ln.split()[1] for ln in wrong] == ["gate"], checked
    assert ("exercise: gate and fusion forced" in log) == smoke
    assert ("OURS: done" in log) == name.endswith("ours")
    assert any(c.endswith("eng_runner.py") for c in calls) and any(c.endswith("pc_runner.py") for c in calls)
    if abc:
        assert audit["lists"] == {"A": True, "B": True, "C": True}
        assert "consensus A 1 B 0.5 C 1" in audit["how"]
    elif name.endswith("a-ours"):
        assert audit["how"] == "consensus A 1 ours 0.14" and audit["main_pass_c"] is False
        assert audit["lists"] == {"A": True} and audit["ours"] is True
    else:
        assert audit["how"].startswith("list A") and audit["main_pass_c"] is False
    if not smoke:  # weak library matches: PubChem merged in, fusion for C too
        assert "'aggressive': " in log and "'gentle': " in log
    if "epop" in name:
        assert "engine_pop_top1_changed" in audit


@pytest.mark.parametrize(("name", "smoke"), [("submit-v4b-ours", True), ("submit-v4b-ours-engine", False),
                                             ("submit-v4b-ours-glmh", False), ("submit-v4b-ours-pop35", True),
                                             ("submit-v4b-ours35-glmh", False), ("submit-v4b-engine-glmh", True),
                                             ("submit-v4b-ours-glmh-nogen", False), ("submit-v4b-ours-glmh-nogen", True),
                                             ("submit-v4b-ours-glmh-ext", True), ("submit-v4b-ours-glmh-ext", False),
                                             ("submit-v4b-ours-glmh-ext-fiora", True), ("submit-v4b-ours-glmh-ext-fiora", False),
                                             ("submit-v4b-ours-glmh-join", True), ("submit-v4b-ours-glmh-join", False),
                                             ("submit-v4b-ours-glmh-promote", True), ("submit-v4b-ours-glmh-promote", False),
                                             ("submit-v4b-ours-glmh-join-promote", True), ("submit-v4b-ours-glmh-join-promote", False),
                                             ("submit-v4b-ours-glmh-noice", True),
                                             ("submit-v4b-ours-glmh-join-ours", True), ("submit-v4b-ours-glmh-join-ours", False),
                                             ("submit-v4b-ours-glmh-join-surr", True), ("submit-v4b-ours-glmh-join-surr", False),
                                             ("submit-v4b-ours-glmh-join-gen20", True), ("submit-v4b-ours-glmh-join-gen30", False),
                                             ("submit-v4b-ours-glmh-join-nogen", True),
                                             ("submit-v4b-ours-glmh-join-safetail", True), ("submit-v4b-ours-glmh-join-safetail", False),
                                             ("submit-v4b-ours-glmh-join-titan-eng", True), ("submit-v4b-ours-glmh-join-titan-fuse", True),
                                             ("submit-v4b-ours-glmh-join-titan-fuse", False),
                                             ("submit-v4b-ours-glmh-join-probe-train", True), ("submit-v4b-ours-glmh-join-probe-pool", False),
                                             ("submit-v4b-ours-glmh-join-probe-pubchem", True), ("submit-v4b-ours-glmh-join-probe-generated", True)])  # fmt: skip
def test_v4b_kernel_end_to_end(name, smoke, tmp_path, monkeypatch, capfd, synthetic_data):
    """The 0.409 notebook's pipeline with our list: every stage, both modes, both ways our list enters."""
    work, calls = run_kernel(name, tmp_path, monkeypatch, synthetic_data, smoke)
    log = capfd.readouterr().out  # capfd: the FIORA stand-in is a real process
    (tmp_path / "kernel.log").write_text(log)
    sub = pd.read_csv(work / "submission.csv")
    samp = pd.read_csv(tmp_path / "input/competitions/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv")
    assert sub.molecule_id.tolist() == samp.molecule_id.tolist()
    assert sub.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25).all() and (sub.smiles != "CCO").all()
    assert sub.smiles.map(lambda s: len(set(s.split(";"))) == len(s.split(";"))).all()  # no structure twice
    audit = json.loads((work / "v4b_audit.json").read_text())
    assert "AUDIT: complete" in log and audit["status"] == "complete", log[-3000:]
    assert "FAILED" not in log and "FALLBACK" not in log
    for line in ("Inputs ready; GPU:", "engine lists", "pc_runner done", "base lists done, errors 0", "ICE meta {",
                 "GL meta {", "frag scores", "OURS: done", "SUBMISSION: v4b", "popularity prior loaded"):
        assert line in log, line
    assert ("exercise: gate and fusion forced" in log) == smoke
    assert ("GLACIER [M+H]+ only" in log) == ("glmh" in name)
    gen = audit["generated"]
    assert gen["top60"] > 0 and gen["molecules"] > 0 and "generated candidates:" in log  # the stand-in engine generates
    if name.endswith("-safetail"):  # V1.1's pass ran and found the mass list
        assert "SAFE TAIL: molecules " in log and "mass_list 59" in log and "SAFE TAIL FAILED" not in log, log[-3000:]
        assert audit["safe_tail"]["molecules"] > 0
    assert ("engine 2: seeds (0, 1, 2, 3)" in log) == name.endswith("-titan-eng")
    assert ("adduct reconciliation moved the target of" in log) == name.endswith("-titan-eng")
    want = {"gen20": 20, "gen30": 30}.get(name.rsplit("-", 1)[-1], 6)  # the generator's breadth reaches the engine
    assert f"generator settings: parents {want}, similarity {0.2 if want == 30 else 0.3}, per parent 60, total 150" in log
    assert (gen["left_out"] == gen["top60"]) if name.endswith("nogen") else gen["left_out"] == 0
    assert ("; left out: " in log) == name.endswith("nogen") == audit["no_gen"]
    checked = shell_check("check_v4b", tmp_path / "kernel.log", name)
    wrong = [ln for ln in checked.splitlines() if "FAIL" in ln and "package version" not in ln]
    only_smoke = ["gate and fusion exercised"]  # a full run has no forced exercise and no list without SET
    only_smoke += ["ExtLib stage exercised"] * ("-ext" in name) + ["FIORA re-ranked lists"] * name.endswith("fiora")
    join, promote, jo, surr, probe = "join" in name, "promote" in name, "join-ours" in name, "surr" in name, audit["probe"]
    assert probe == (name.rsplit("-probe-", 1)[1] if "-probe-" in name else "")
    only_smoke += ["join exercised without its gate"] * join + ["provenance classes checked on the visible library hits"] * bool(probe)
    only_smoke += ["promotion exercised"] * promote
    only_smoke += ["visible library hits compared with the list without SET"] * ("-ext" in name or join or promote or "noice" in name)
    labels = [ln.split(None, 1)[1].split(" (")[0] for ln in wrong]
    moved = audit.get("library_hits", {}).get("first_moved", 0)
    guarded = "-ext" in name or "join" in name or "promote" in name or "noice" in name  # ship.sh compares these with the list without SET
    if smoke and moved and guarded:  # the stand-in lists depend on the temporary path: in some, the second engine had moved a
        # library hit's first candidate and LIB_PROTECT puts it back; ship.sh must then refuse the kernel
        assert labels == ["no visible library hit loses its first candidate"] and "first candidate MOVED for" in log
    elif smoke and probe and audit["probe_check"][0] == 0:  # a stand-in world where no "library hit" is a training
        assert labels == ["no visible library hit is a training structure"], checked  # structure: ship.sh must refuse
    else:
        assert labels == ([] if smoke else only_smoke), checked
    assert ("first candidate MOVED" in log) == bool(moved)
    stats = audit["fusion"]
    assert stats["pop"]["molecules"] == 6 and stats["merge"]["untouched"] + stats["merge"]["gentle"] + stats["merge"]["aggressive"] == 6
    if "engine" in name:
        assert audit["ours_new_candidates"] > 0 and "with our list as an engine" in audit["how"]
    else:
        weight = "0.35" if "ours35" in name else "0.14"
        assert audit["how"] == f"consensus D 1 ours {weight}" + ("; safe tail" if name.endswith("-safetail") else "") + \
            (f"; PROBE {audit['probe']}" if audit["probe"] else "") and audit["soft_failures"] == 0
    if name.endswith("pop35"):
        assert audit["set"] == {"POP_MU": 0.35}
    assert not (work / "work").exists() and not (work / "ice_work").exists()  # the caches are removed
    # the PubChem join (0.420 notebook) and the promotion rule (V18): only where SET turns them on
    assert [c for c in calls if c.startswith("pubchem depth")] == [f"pubchem depth {50 if join else 25} popularity {promote}"]
    assert ("pc_join" in audit) == join == ("PubChem join: N 50 order first max lib 0.7" in log)
    if join:
        j = audit["pc_join"]  # the stand-in library answers the molecules of odd mass (0.95): the gate keeps those out
        weak = sum(lib < 0.7 for lib in audit["lib_max"].values())
        per = 32 + 19 * jo  # the channel's list (7 + 25 deeper) and, with PC_JOIN_OURS 20, our 19 picks it does not hold
        assert 0 < weak < 6 and j["molecules"] == weak and j["injected"] == per * weak and j["failures"] == 0 and j["gate_mismatch"] == 0
        assert j["top25"] > 0 and (audit.get("pc_join_exercise", {}).get("molecules") == 6) == smoke
        assert (f"PC join exercise (no library gate): {6 * per} structures joined in 6 of 6 molecules" in log) == smoke
        assert j["ours"] == 19 * weak * jo and (j["ours_top25"] > 0) == jo
        lists = dict(zip(sub.molecule_id.astype(str), sub.smiles.str.split(";")))
        hits = [m for m, lib in audit["lib_max"].items() if lib >= 0.7]
        assert not any(x.startswith("CC(C)") and x.endswith("N") for m in hits for x in lists[m])  # the deep list never reaches them
    assert ("PubChem promotion: S > 6.0 and popularity >= 5.0 for 6 of 6 molecules" in log) == promote
    merge = stats["merge"]
    if promote:  # every molecule without a library match >= 0.9 gets the popularity channel's first structure in front
        assert merge.get("promoted", 0) + merge.get("promoted_already_first", 0) == merge["gentle"] + merge["aggressive"] > 0
        assert ("exercise: PubChem promotion: " in log) == smoke
    else:
        assert "promoted" not in merge and "PROMOTION" not in log
    if "noice" in name:
        assert audit["set"] == {"ICE_LAM": 0.0}
    # our picks as a second proposer: our pipeline runs before the main engine and reports 20 picks; our own list
    # still takes the first two at 3 and 6
    ours_at = [i for i, c in enumerate(calls) if c.startswith("ours gate_slots")]
    assert len(ours_at) == 1 and calls[ours_at[0]] == "ours gate_slots " + ("3,6," + ",".join(map(str, range(101, 119))) if jo else "3,6")
    assert ("join_ours" in audit) == jo == ("OURS: PubChem picks for the join: 120 for 6 of 6 molecules" in log)
    if jo:
        assert audit["join_ours"] == {"new": 19 * 6, "molecules": 6, "with_picks": 6}
        assert log.index("OURS: done") < log.index("engine FP bank:")  # before the main engine
        assert pd.read_csv(work / "ours_picks_3_6.csv").smiles.map(lambda x: len(x.split(";"))).eq(2).all()
    else:
        assert log.index("OURS: done") > log.index("base lists done")
    # ICEBERG on surrogate adducts: the two molecules it could not score get [M+H]+ look-alike spectra
    assert ("ICE_SURROGATE gap: 2 molecules get surrogate spectra; molecules ICEBERG can score: " in log) == surr
    if surr:
        native = int(log.split("molecules ICEBERG can score: ")[1].split(" ")[0])
        assert f"molecules ICEBERG can score: {native} -> {native + 2} of 6" in log
        assert audit["ice_surrogate"] == 2 and audit["iceberg"] == native + 2 and audit["glacier"] <= native  # not handed to GLACIER
    # a provenance probe: one class at its ranks, placeholders elsewhere
    if probe:
        counts = audit["probe_counts"]["listed"]
        assert f"PROBE {probe}: structures by provenance" in log and audit["how"].endswith(f"; PROBE {probe}")
        assert set(counts) <= {"train", "pool", "pubchem", "generated", "other"} and len(counts) >= 3
        assert ("PROBE check: " in log) == smoke  # (the stand-in's "library hits" are not training structures: any count)
        code = (ROOT / "kaggle" / name / "submit.py").read_text()
        fill = set(re.findall(r'"([^"]+)"', re.search(r"FILLERS = \[(.*?)\]", code, re.DOTALL).group(1)))  # the placeholders
        assert len(fill) == 25 and "CCO" not in fill and not fill & set(POOL)
        kept = [x for lst in sub.smiles.str.split(";") for x in lst if x not in fill]
        assert len(kept) == counts.get(probe, 0) and sum(counts.values()) == sub.smiles.str.split(";").map(len).sum()
        even = {stub_key(x) for x in POOL[::2]}  # the stand-in pool: every other structure is a training structure
        ok = {"train": lambda x: stub_key(x) in even, "pool": lambda x: x in POOL and stub_key(x) not in even,
              "pubchem": lambda x: x.startswith("CC(C)"), "generated": lambda x: x.endswith("Cl")}[probe]
        assert all(ok(x) for x in kept), kept[:5]
        assert kept or probe == "generated"  # (few stand-in lists keep a generated structure)
    # the stages of the V30 and Forensics Lab V10 notebooks: only where SET turns them on
    ext, fiora = "-ext" in name, name.endswith("fiora")
    assert ("ExtLib loaded: " in log) == ext == (audit["extlib"] is True) and (audit["extlib"] == "off") != ext
    assert ("FIORA: scored 6 molecules" in log) == fiora == any(c.endswith("fiora_runner.py") for c in calls)
    assert audit["fiora"] == (6 if fiora else "off") and ("fiora" in stats) == fiora
    assert ("LIBRARY HITS: " in log) == (smoke and bool(audit["set"]))
    if ext:
        assert audit["set"]["FUSE_ALPHA"] == 0.65 and audit["set"]["FILL_25"] and audit["set"]["LIB_PROTECT"]
        e = stats["ext"]  # every molecule has the two reference structures in its window; the one 100 ppm away is out
        assert e["molecules"] == 6 and e["structures"] == 12 and e["bonus"] == 6
        assert not (work / "fiora_work").exists() and not (work / "fiora_query.parquet").exists()
    if fiora:
        assert stats["fiora"]["molecules"] + stats["fiora"]["fused"] > 0 and "FIORA stats:" in log
        if smoke:
            assert "| FIORA {'molecules': 6," in log  # the exercise: every molecule is re-ranked with FIORA


def test_ship_refuses_a_kernel_that_moves_a_visible_library_hit(tmp_path):
    """The check that would have stopped the unified reranker: SET may not change the first candidate of a visible
    library hit. A log that passes is refused once it reports one moved, and only for a LIB_PROTECT kernel."""
    lines = ["casmi26 0.0.0", "Inputs ready; GPU: T4", "engine lists 12", "pc_runner done 12", "base lists done, errors 0",
             "ICE meta {", "GL meta {", "frag scores 12", "popularity prior loaded", "OURS: done", "GLACIER [M+H]+ only: molecules 11",
             "ExtLib loaded: 200,724 reference spectra", "exercise: gate and fusion forced on every molecule",
             "exercise: ExtLib {'molecules': 12} | FIORA {'molecules': 12, 'changed_top1': 3} | fill None", "FIORA: scored 12 molecules",
             "LIBRARY HITS: 12 of 12 keep the first candidate they have without SET", "SUBMISSION: v4b x", "AUDIT: complete"]  # fmt: skip
    log = tmp_path / "kernel.log"

    def failures(name):
        return [ln.split(None, 1)[1].split(" (")[0] for ln in shell_check("check_v4b", log, name).splitlines()
                if "FAIL" in ln and "package version" not in ln]  # fmt: skip

    log.write_text("\n".join(lines) + "\n")
    assert failures("submit-v4b-ours-glmh-ext-fiora") == [] and failures("submit-v4b-ours-glmh") == []
    log.write_text("\n".join([*lines, "LIBRARY HITS: first candidate MOVED for ['m3']"]) + "\n")
    assert failures("submit-v4b-ours-glmh-ext") == ["no visible library hit loses its first candidate"]
    assert failures("submit-v4b-ours-glmh") == []  # no SET: nothing to compare
    log.write_text("\n".join(ln for ln in lines if not ln.startswith(("LIBRARY HITS", "ExtLib loaded"))) + "\n")
    assert failures("submit-v4b-ours-glmh-ext") == ["ExtLib reference spectra loaded",
                                                    "visible library hits compared with the list without SET"]  # fmt: skip
    log.write_text("\n".join(ln.replace("FIORA {'molecules': 12,", "FIORA {'molecules': 0,") for ln in lines) + "\n")
    assert failures("submit-v4b-ours-glmh-ext-fiora") == ["FIORA re-ranked no list"]
    assert failures("submit-v4b-ours-glmh-ext") == []
