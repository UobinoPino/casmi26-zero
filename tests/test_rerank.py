"""rerank: rows from E006 runs and Engine 1 dumps; a fold-wise ranker that beats a bad final list."""

import json

import numpy as np
import pandas as pd

from casmi26 import rerank
from casmi26.metric import metric_key

POOL = ["CCO", "CCCO", "CCCCO", "CC(C)O", "COC", "CCOC", "c1ccccc1O", "Cc1ccccc1", "OCC(O)CO", "CC(=O)O",
        "CCN", "CNC", "NCCO", "OCCCCO", "CCOCCO", "CC(C)CO"]


def _run(root, name, fold, rng, n_mol=12):
    d = root / "runs" / name
    d.mkdir(parents=True)
    dumps = root / "dumps" / name
    dumps.mkdir(parents=True)
    truth, sub, pre, eng, pc = [], [], {}, {}, {}
    for i in range(n_mol):
        mid = f"m{fold}_{i}"
        cands = list(rng.choice(POOL, 8, replace=False))
        ans = cands[int(rng.integers(0, 8))]
        truth.append({"molecule_id": mid, "smiles": ans, "metric_key": metric_key(ans), "role": "silver", "fold": fold})
        wrong = [c for c in cands if c != ans]
        sub.append({"molecule_id": mid, "smiles": ";".join(wrong[:4] + [ans])})        # E006 puts it 5th
        pre[mid] = wrong[:3] + [ans]
        eng[mid] = {"smiles": [ans] + wrong[:2], "score": [0.9, 0.5, 0.4]}
        pc[mid] = {"pc": wrong[3:5], "pc_fz": [1.0, 0.5], "best_pool_fz": 0.8}
        X = np.array([[1.0 if c == ans else rng.uniform(0, 0.5), rng.normal()] for c in cands], np.float32)
        np.savez_compressed(dumps / f"{mid}.npz", X=X, names=np.array(["sig", "noise"]), smiles=np.array(cands),
                            score=rng.normal(size=len(cands)).astype(np.float32))
    pd.DataFrame(truth).to_csv(d / "truth.csv", index=False)
    pd.DataFrame(sub).to_csv(d / "submission.csv", index=False)
    (d / "e004_candidate_inputs.json").write_text(json.dumps({"prefusion": pre, "engine2": eng, "pubchem": pc}))
    return d


def test_build_and_cv(tmp_path):
    rng = np.random.default_rng(0)
    runs = {c: [_run(tmp_path, f"{c}-f{k}", k, rng) for k in range(3)] for c in ("both", "e2only")}
    rows = rerank.build({c: "+".join(map(str, r)) for c, r in runs.items()}, tmp_path / "dumps", procs=1)
    assert rows.groupby(["case", "run", "molecule_id"]).ngroups == 72
    assert rows.groupby(["case", "run", "molecule_id"])["label"].sum().eq(1).all()      # the answer, exactly once
    assert {"e1f_sig", "e1_rank", "e2_score", "pc_pc_fz", "pc_fz_over_pool", "final_rank", "n_sources"} <= set(rows.columns)
    r = rerank.cv(rows, {"both": 0.3, "e2only": 0.1}, lib=(0.02, 0.95), rounds=50, log=lambda m: None)
    t = r["table"]
    assert np.allclose(t["e006"], 0.2)                                                # 5th place everywhere
    assert (t["reranker"] > 0.8).all()
    assert r["calibrated"]["e006"] == round(0.3 * 0.2 + 0.1 * 0.2 + 0.02 * 0.95, 4)


def test_ablation_and_diagnose(tmp_path):
    rng = np.random.default_rng(1)
    runs = {c: [_run(tmp_path, f"{c}-f{k}", k, rng) for k in range(3)] for c in ("both", "e2only")}
    rows = rerank.build({c: "+".join(map(str, r)) for c, r in runs.items()}, tmp_path / "dumps", procs=1)
    assert rerank.features(rows.columns, keep=["_rank$"]) == [c for c in rows.columns if c.endswith("_rank")]
    assert not [c for c in rerank.features(rows.columns, drop=["^e1f_"]) if c.startswith("e1f_")]
    r = rerank.cv(rows, {"both": 0.3, "e2only": 0.1}, rounds=30, log=lambda m: None, drop=["^e1f_"])
    lo, hi = r["gain"][1:]
    assert lo <= r["gain"][0] <= hi
    d = rerank.diagnose(rows, log=lambda m: None)
    assert np.allclose(d["rules"]["e2_rank"], 1.0)                                    # Engine 2 puts it first
    assert np.allclose(d["rules"]["final_rank"], 0.2)
    assert d["features"]["e1f_sig"] == 1.0                                           # the planted signal
    assert np.allclose(d["absent"]["answer_not_in_e1"], 0.0)


def test_train_and_apply_on_a_test_run(tmp_path):
    rng = np.random.default_rng(2)
    runs = {c: [_run(tmp_path, f"{c}-f{k}", k, rng) for k in range(3)] for c in ("both", "e2only")}
    rows = rerank.build({c: "+".join(map(str, r)) for c, r in runs.items()}, tmp_path / "dumps", procs=1)
    model = tmp_path / "model.txt"
    rerank.train(rows, {"both": 0.3, "e2only": 0.1}, model, rounds=30, keep=["_rank", "in_", "n_"], drop=["e1f_"],
                 log=lambda m: None)
    held = rerank.build({"both": str(_run(tmp_path, "both-held", -1, rng))}, tmp_path / "dumps", procs=1)
    r = rerank.score(held, model, {"both": 0.3})
    assert r["table"].loc["both", "reranker"] > r["table"].loc["both", "e006"]
    test = _run(tmp_path, "test", 9, rng)                       # a real-test folder: no truth.csv
    truth = pd.read_csv(test / "truth.csv").set_index("molecule_id")["metric_key"]
    (test / "truth.csv").unlink()
    keep = {"m9_0"}
    before = pd.read_csv(test / "submission.csv", dtype=str).set_index("molecule_id")["smiles"]
    sub = rerank.apply_dir(test, tmp_path / "dumps" / "test", model, "submission.csv", keep=keep, procs=1,
                           log=lambda m: None).set_index("molecule_id")["smiles"]
    assert sub["m9_0"] == before["m9_0"]                        # kept as E006's
    firsts = [metric_key(sub[m].split(";")[0]) == truth[m] for m in sub.index if m not in keep]
    assert np.mean(firsts) > 0.8                                # Engine 2's first, which is right here
    assert all(len(x.split(";")) <= 25 for x in sub)
    assert pd.read_csv(test / "submission.csv", dtype=str).equals(sub.reset_index())


def test_apply_several_models_from_one_base(tmp_path):
    rng = np.random.default_rng(3)
    runs = [_run(tmp_path, f"both-f{k}", k, rng) for k in range(3)]
    rows = rerank.build({"both": "+".join(map(str, runs))}, tmp_path / "dumps", procs=1)
    m1, m2 = tmp_path / "m1.txt", tmp_path / "m2.txt"
    rerank.train(rows, {"both": 0.3}, m1, rounds=20, keep=["_rank"], log=lambda m: None)
    rerank.train(rows, {"both": 0.3}, m2, rounds=20, log=lambda m: None)
    test = _run(tmp_path, "test", 9, rng)
    (test / "truth.csv").unlink()
    before = (test / "submission.csv").read_text()
    rerank.apply_dir(test, tmp_path / "dumps" / "test", {"submission_b.csv": m2, "submission.csv": m1}, procs=1,
                     log=lambda m: None)
    one = tmp_path / "one"
    import shutil
    shutil.copytree(test, one)
    (one / "submission.csv").write_text(before)
    rerank.apply_dir(one, tmp_path / "dumps" / "test", m2, "submission_b.csv", procs=1, log=lambda m: None)
    assert (one / "submission_b.csv").read_text() == (test / "submission_b.csv").read_text()   # from E006's own list
    assert (test / "submission.csv").read_text() != before


def test_kaggle_edits_make_a_valid_failsafe_notebook(tmp_path, capsys):
    src = ("import numpy as np\n"
           "def engine(mids):\n"
           "    for mid in mids:\n"
           "        if True:\n"
           "            if True:\n"
           "                X, F = np.zeros((2, 1)), np.ones((2, 1))\n"
           + rerank.E1_ANCHOR + "\n"
           "                out.append(score)\n")
    cells = [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": src.splitlines(True)},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": ["_factorial_entry = 1\n", "del _factorial_entry"]}]
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}, indent=1))
    out = tmp_path / "out.ipynb"
    rerank.apply_edits(nb, out, rerank.kaggle_edits({"submission.csv": "model_all.txt"}, procs=1,
                                                    dump=str(tmp_path / "dump")))
    code = ["".join(c["source"]) for c in json.loads(out.read_text())["cells"]]

    C = type("C", (), {"smiles": ("CCO", "CCN")})
    g = {"rank_score": lambda x, names: np.arange(len(x), dtype=float), "FEATURES": ["a"], "names": ["b"], "C": C,
         "out": [], "BASE": {}, "LIB_TAU": 0.5}
    exec(code[0], g)  # noqa: S102 - the edited notebook's own code
    g["engine"](["m1"])
    z = np.load(tmp_path / "dump" / "m1.npz")
    assert z["X"].shape == (2, 2) and list(z["smiles"]) == ["CCO", "CCN"]
    g["C"] = None                                        # a dump failure only prints
    g["engine"](["m2"])
    assert len(g["out"]) == 2
    exec(code[1], g)  # noqa: S102 - no model on this machine: E006's list stays
    assert "RERANK FAILED" in capsys.readouterr().out


def test_rules_offline_and_on_a_test_run(tmp_path):
    rng = np.random.default_rng(4)
    runs = {c: [_run(tmp_path, f"{c}-f{k}", k, rng) for k in range(2)] for c in ("both", "e2only")}
    rows = rerank.build({c: "+".join(map(str, r)) for c, r in runs.items()}, tmp_path / "dumps", procs=1)
    hide = (rows["case"] == "e2only") & (rows["label"] == 1)          # the answer unknown to Engine 1
    rows.loc[hide, [c for c in rows.columns if c.startswith("e1")]] = np.nan
    r = rerank.rule_report(rows, "e2first", {"both": 0.3, "e2only": 0.1}, lib=(0.02, 0.95))
    t = r["table"]
    assert t.loc["e2only", "rule"] == 1.0 and t.loc["e2only", "changed"] == 1.0   # Engine 2 had it first
    assert t.loc["both", "rule"] == t.loc["both", "e006"] and t.loc["both", "changed"] == 0.0
    assert r["gain"][0] == round(0.1 * 0.8, 4)
    rc = rerank.recall(rows)
    assert rc.loc[("both", "silver"), "e2_top1"] == 1.0 and rc.loc[("both", "silver"), "any_channel"] == 1.0
    # on a test folder: the answer dropped from Engine 1's dump, so the rule puts Engine 2's first pick first
    test = _run(tmp_path, "test", 9, rng)
    truth = pd.read_csv(test / "truth.csv").set_index("molecule_id")["metric_key"]
    (test / "truth.csv").unlink()
    for f in (tmp_path / "dumps" / "test").glob("*.npz"):
        z = dict(np.load(f))
        ok = np.array([metric_key(str(s)) != truth[f.stem] for s in z["smiles"]])
        np.savez_compressed(f, X=z["X"][ok], names=z["names"], smiles=z["smiles"][ok], score=z["score"][ok])
    sub = rerank.apply_rule(test, tmp_path / "dumps" / "test", "e2first", keep={"m9_0"}, procs=1,
                            log=lambda m: None).set_index("molecule_id")["smiles"]
    assert all(metric_key(sub[m].split(";")[0]) == truth[m] for m in sub.index if m != "m9_0")
    assert metric_key(sub["m9_0"].split(";")[0]) != truth["m9_0"]          # kept: E006 put it 5th
    deep = rerank.apply_rule(test, tmp_path / "dumps" / "test", "pcdeep", out="deep.csv", procs=1, log=lambda m: None)
    before = (test / "submission.csv").read_text()
    assert pd.read_csv(test / "submission.csv", dtype=str).equals(deep)     # no PubChem rank beyond 25: E006's
    assert not (test / "deep.csv").exists() and (test / "submission.csv").read_text() == before


def test_kaggle_code_for_a_rule_compiles():
    _, epi = rerank.kaggle_code(None, rule="e2first")
    compile(epi, "epi", "exec")
    assert "apply_rule" in epi and "'e2first'" in epi and "keep=_rk" in epi
    assert "keep=set()" in rerank.kaggle_code(None, rule="pcdeep")[1]
    assert ("K = 25", "K = 50") in rerank.kaggle_edits(None, rule="pcdeep")
    assert len(rerank.kaggle_edits(None, rule="e2first")) == 2
