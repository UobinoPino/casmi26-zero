"""Lane 5 on a query file (casmi26.zero.lane5): the generator is shown what the encoder says of each query, as on the
bench, and its writings make a submission alone or come into another list from a place on. The kernel
(kaggle/zero/zero.py) is run as Kaggle runs it, off Kaggle, for a list with lane 5 and for the writings alone."""
import importlib.metadata
import json
import runpy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")
torch = pytest.importorskip("torch")

from casmi26.metric import metric_key  # noqa: E402
from casmi26.zero import bench, encdata, encoder, gen, infer, lane5, lanes  # noqa: E402
from casmi26.zero import fp as zfp  # noqa: E402
import test_zero_encoder  # noqa: E402
from test_zero_encoder import world  # noqa: E402
from test_zero_gen import TRAIN, _key, _tiny  # noqa: E402
from test_zero_infer import kaggle as bench_pack  # noqa: E402, F401  (the pack the inference tests build)
from test_zero_infer import query_file  # noqa: E402
from test_zero_rank import FEW  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A small encoder in a pack, a query file of panel molecules, and a generator that was never trained."""
    tmp = tmp_path_factory.mktemp("lane5")
    with pytest.MonkeyPatch.context() as patch:
        for name, parts in FEW.items():
            patch.setattr(test_zero_encoder, name, parts)
        w = world(tmp, n=300, extra=60, bronze=40)
    cache = tmp / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    cfg = encoder.Config(d=32, layers=1, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=64, k_known=12,
                         k_bank=6, batch=16, warmup=5)
    encoder.train(cache, tmp / "enc", "fold", minutes=0, steps=20, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=30)
    pack = tmp / "pack"
    pack.mkdir()
    (tmp / "enc" / "enc_fold.pt").rename(pack / "enc_all.pt")

    data = encoder.Data(cache)
    panel = bench.load_panel(w["folds"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    file_row = pd.read_parquet(cache / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    asked, rows, ids = [], [], []
    for m in panel.frame["mol"]:
        q = data.query_rows(index[m], cfg.max_spec)
        if len(q) and len(asked) < 12:
            asked.append(m)
            rows += file_row[q].tolist()
            ids += [m] * len(q)
    extra = [{"ms2_mzs": [], "ms2_normalized_intensities": [], "precursor_mz": 300.0, "adduct": "[M+H]+", "ionization_mode": "positive",
              "instrument_type": "timsTOF", "collision_energy_ev": None, "molecule_id": "empty"}]       # a molecule without a peak
    test = query_file(tmp / "test.parquet", w["data"] / "train.parquet", np.array(rows), ids, extra)

    folds = tmp / "gfolds"                                                  # the generator's own small world of structures
    folds.mkdir()
    pd.DataFrame([{"inchikey14": _key(s), "smiles": s, "canon": s, "parent": s, "trainable": True} for s in TRAIN]
                 ).to_parquet(folds / "molecules.parquet", index=False)
    gen.build_data(folds, tmp / "gdata", procs=1, with_np=False, min_count=1, held=2)
    t = gen.Table(tmp / "gdata")
    gcfg = _tiny("g", len(t.vocab))
    gen.save(tmp / "gen.pt", gen.build_model(gcfg), gcfg, t, gen.default_noise(), {"step": 7, "name": "tiny", "tuned": {"holdout": -1, "steps": 5}})
    return {"tmp": tmp, "pack": pack, "test": test, "asked": asked, "cfg": cfg, "gen": tmp / "gen.pt", "panel": panel, "folds": w["folds"],
            "pred": tmp / "enc" / "panel_pred_fold.npz"}


def test_the_generator_is_shown_what_the_encoder_says_of_each_query(small, tmp_path, monkeypatch, capsys):
    k = small
    store = infer.Store(k["test"])
    members, dev, _, ab = infer.load_encoders(k["pack"] / "enc_all.pt", "cpu")
    z, _, qmass, todo = infer.encode_queries(store, [store.query_rows(i, k["cfg"].max_spec) for i in range(len(store.molecules))], members, dev, ab)
    assert len(todo) == len(k["asked"]) and len(store.molecules) == len(todo) + 1
    seen = []

    def fake(model, vocab, kind, cond, mass, line, dev, width=256, *a, **kw):
        seen.append((cond, mass, width))
        j = len(seen)
        if j == 2:
            raise RuntimeError("this molecule breaks")
        if j == 3:                                                  # nothing of the query's mass
            return pd.DataFrame({"smiles": [], "score": []}), {"writings": width, "valid": 0.5, "right_mass": 0.0, "structures": 0}
        # two drawings of one structure, then another: the list keeps one of the two
        return (pd.DataFrame({"smiles": ["OC(=O)c1ccccc1O", "O=C(O)c1ccccc1O", "CCO"][: 3 if j > 1 else 1], "score": [-0.1, -0.5, -2.0][: 3 if j > 1 else 1]}),
                {"writings": width, "valid": 0.5, "right_mass": 0.25, "structures": 3})

    monkeypatch.setattr(gen, "generate", fake)
    out = tmp_path / "a" / "submission.csv"
    info = lane5.run(k["test"], k["pack"], k["gen"], out, device="cpu", procs=1)
    assert len(seen) == len(todo)
    for (cond, mass, width), i in zip(seen, todo):                  # the bench's condition: the encoder's bits, the surest first
        want = gen.condition_from_logits(z[i])
        assert np.array_equal(cond[0], want[0]) and np.array_equal(cond[1], want[1]) and mass == qmass[i] and width == lane5.CPU_WIDTH
    n = len(todo)
    assert info["molecules"] == n + 1 and info["with_query"] == n and info["written"] == n - 2 and info["left"] == 0
    assert [f["step"] for f in info["failed"]] == ["lane 5"] and info["failed"][0]["molecule"] == str(store.molecules[todo[1]])
    assert info["fallback"] and info["generator"] == {"name": "tiny", "step": 7, "tuned": {"holdout": -1, "steps": 5}}
    w = pd.read_parquet(out.with_name(lane5.FILE))
    assert list(w.columns) == ["molecule_id", "mol", "place", "smiles", "score", "enc"] and len(w) == 1 + 3 * (n - 3) and w["enc"].isna().all()
    sub = pd.read_csv(out).set_index("molecule_id")["smiles"]
    names = [str(m) for m in store.molecules]
    assert list(sub.index) == names and sub["empty"] == "C" and sub[names[todo[1]]] == "C" and sub[names[todo[2]]] == "C"
    assert sub[names[todo[0]]] == "OC(=O)c1ccccc1O" and sub[names[todo[3]]] == "OC(=O)c1ccccc1O;CCO"
    assert info["alone"] == {"full": 0, "empty": 3, "median": 2.0}
    text = capsys.readouterr().out
    assert f"ZINFER lane 5: {n - 2} of {n + 1} molecules have a writing" in text and "tuned on the whole panel" in text
    assert "ZINFER FALLBACK: lane 5, no GPU" in text and "TIME SHORT" not in text and "lane 5 failed (RuntimeError: this molecule breaks)" in text

    # the writings in a list another lane wrote: from place 2 on, two of them
    base = tmp_path / "b" / "submission.csv"
    base.parent.mkdir()
    lists = {m: "CCCCO;CCO;c1ccccc1O" for m in names}
    lists[names[todo[4]]] = "C"                                     # a molecule the list had nothing for
    lists[names[todo[5]]] = "O=C(O)c1ccccc1O;CCN"                   # the first writing is this list's first structure, drawn otherwise
    pd.DataFrame({"molecule_id": names, "smiles": [lists[m] for m in names]}).to_csv(base, index=False)
    seen.clear()
    info = lane5.run(k["test"], k["pack"], k["gen"], base, base=base, at=2, take=2, device="cpu", procs=1)
    sub = pd.read_csv(base).set_index("molecule_id")["smiles"]
    assert sub[names[todo[3]]] == "CCCCO;OC(=O)c1ccccc1O;CCO;c1ccccc1O"   # the list's CCO is not written twice
    assert sub[names[todo[4]]] == "OC(=O)c1ccccc1O;CCO"                   # the two drawings of one structure are one writing
    assert sub[names[todo[5]]] == "O=C(O)c1ccccc1O;CCO;CCN"               # the first writing was there, higher: only the second comes in
    assert sub[names[todo[0]]] == "CCCCO;OC(=O)c1ccccc1O;CCO;c1ccccc1O"   # a molecule with one writing
    assert sub[names[todo[1]]] == lists[names[todo[1]]] and sub["empty"] == lists["empty"]
    m = info["merge"]
    assert m["at"] == 2 and m["take"] == 2 and m["with_writings"] == n - 2 and m["same_first"] == 1
    assert m["new"] == (n - 2) + 1 and m["lists_changed"] == n - 2 and m["already_listed"] == n - 4
    assert "ZINFER lane 5 in the list: the first 2 writings from place 2 on" in capsys.readouterr().out
    assert not base.with_name(base.name + ".lane5").exists()


def test_a_generator_writes_on_a_query_file_and_stops_at_its_time(small, tmp_path, capsys):
    """The real beam search of a generator that knows nothing: every step runs, and the file is a submission."""
    k = small
    out = tmp_path / "submission.csv"
    info = lane5.run(k["test"], k["pack"], k["gen"], out, device="cpu", procs=1, limit=5, width=8)
    names = [str(m) for m in infer.Store(k["test"]).molecules[:5]]
    sub = pd.read_csv(out)
    assert sub["molecule_id"].tolist() == names and info["with_query"] == 5 and not info["failed"] and info["width"] == 8
    assert info["fallback"] is None and 0 <= info["valid"] <= 1
    for row in sub["smiles"]:
        assert all(metric_key(s) for s in row.split(";"))
    info = lane5.run(k["test"], k["pack"], k["gen"], out, device="cpu", procs=1, width=8, hours=1e-9)
    assert info["left"] == info["with_query"] == len(k["asked"]) and info["written"] == 0
    assert "ZINFER TIME SHORT: lane 5 did not reach" in capsys.readouterr().out
    assert (pd.read_csv(out)["smiles"] == "C").all()


def test_writings_come_into_a_list_from_a_place_on(tmp_path, capsys):
    base, keys = list("abcdef"), list("ABCDEF")
    one = lane5.merge_one(base, keys, ["x", "c", "y", "z"], ["X", "C", "Y", "Z"], 3, 3)
    assert one == (["a", "b", "x", "c", "y", "d", "e", "f"], ["A", "B", "X", "C", "Y", "D", "E", "F"], 2)
    assert lane5.merge_one(base, keys, ["b", "x"], ["B", "X"], 3, 1)[0] == base                     # above the place already
    assert lane5.merge_one(base, keys, ["f", "a"], ["F", "A"], 1, 2)[0] == ["f", "a", "b", "c", "d", "e"]
    assert lane5.merge_one(base, keys, [], [], 2, 5) == (base, keys, 0)
    assert lane5.merge_one([], [], ["x", "y"], ["X", "Y"], 4, 1) == (["x"], ["X"], 1)              # a list shorter than the place
    long = lane5.merge_one([f"s{i}" for i in range(25)], [f"K{i}" for i in range(25)], ["x", "y"], ["X", "Y"], 5, 2)
    assert len(long[0]) == 25 and long[0][3:7] == ["s3", "x", "y", "s4"] and long[0][-1] == "s22" and long[2] == 2
    with pytest.raises(ValueError):
        lane5.merge("nowhere.csv", pd.DataFrame(), [], "out.csv", 0, 3)
    with pytest.raises(ValueError):                                 # nothing would come in anywhere
        lane5.merge("nowhere.csv", pd.DataFrame(), [], "out.csv", 2, 0)

    # the molecules the generator is sure of take its first writing at the top; the others as the plain rule says
    names = ["a", "b", "c"]
    pd.DataFrame({"molecule_id": names, "smiles": ["CCO;CCN", "CCO;CCN", "CCO"]}).to_csv(tmp_path / "base.csv", index=False)
    w = pd.DataFrame({"molecule_id": ["a", "a", "b"], "mol": [0, 0, 1], "place": [1, 2, 1], "smiles": ["CCCC", "CCCCC", "CCCC"],
                      "score": np.log([0.95, 0.01, 0.3])})
    info = lane5.merge(tmp_path / "base.csv", w, names, tmp_path / "sure.csv", 2, 0, sure=0.9)
    assert pd.read_csv(tmp_path / "sure.csv")["smiles"].tolist() == ["CCCC;CCO;CCN", "CCO;CCN", "CCO"]
    assert info["sure_molecules"] == 1 and info["new_firsts"] == 1 and info["new"] == 1 and info["lists_changed"] == 1
    info = lane5.merge(tmp_path / "base.csv", w, names, tmp_path / "both.csv", 2, 1, sure=0.9, sure_at=1, sure_take=2)
    assert pd.read_csv(tmp_path / "both.csv")["smiles"].tolist() == ["CCCC;CCCCC;CCO;CCN", "CCO;CCCC;CCN", "CCO"]
    assert info["new"] == 3 and info["sure"] == 0.9
    plain = lane5.merge(tmp_path / "base.csv", w, names, tmp_path / "plain.csv", 2, 1)
    assert pd.read_csv(tmp_path / "plain.csv")["smiles"].tolist() == ["CCO;CCCC;CCN", "CCO;CCCC;CCN", "CCO"] and plain["sure_molecules"] == 0
    text = "\n".join(lane5.lines({"generator": {"name": "g", "step": 1, "tuned": None}, "written": 2, "molecules": 3, "structures": 1.0, "right_mass": 0.2,
                                  "valid": 0.9, "width": 8, "device": "cpu", "each": 1.0, "seconds": 60.0, "merge": info}))
    assert "ZINFER lane 5 in the list: the first 1 writings from place 2 on" in text
    assert "sure at 0.9 or more, 1 of 3 molecules take the first 2 writings from place 1 on; 1 lists have a new first structure" in text


def test_the_kernel_writes_a_list_with_lane_5_and_the_writings_alone(bench_pack, small, tmp_path, monkeypatch, capsys):
    """kaggle/zero/zero.py as Kaggle runs it: the datasets under one folder, the wheels' installation left out."""
    k = bench_pack
    inp = tmp_path / "input"
    pack = inp / "casmi26-zero" / "versions" / "3"
    shutil.copytree(k["pack"], pack)
    (pack / "pack.json").write_text(json.dumps({"made": "today", "files": {f.name: {"bytes": f.stat().st_size} for f in pack.iterdir() if f.is_file()}}))
    g = inp / "casmi26-zero-gen"
    g.mkdir()
    shutil.copy(small["gen"], g / "gen.pt")
    (g / "gen.json").write_text(json.dumps({"bytes": (g / "gen.pt").stat().st_size, "md5": "x", "made": "today", "what": "tiny"}))
    (inp / "casmi26-code").mkdir()
    (inp / "casmi26-code" / "casmi26-0-py3-none-any.whl").write_bytes(b"")
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(k["test"], data / "test.parquet")
    names = [str(m) for m in infer.Store(k["test"]).molecules]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0")
    monkeypatch.setenv("ZERO_INPUT", str(inp))
    monkeypatch.setenv("CASMI_DATA_DIR", str(data))
    source = (Path(__file__).parents[1] / "kaggle" / "zero" / "zero.py").read_text()
    for line in ('\nLIST = "main"\n', '\nAT = 3 ', '\nTAKE = 3 ', '\nSURE = 0.0 ', '\nSURE_AT = 1 ', '\nSURE_TAKE = 1\n', '\nWIDTH = 256 ', '\nRERANK = -1.0 '):
        assert source.count(line) == 1                              # what scripts/ship_zero.sh sets

    def kernel(which, out):
        script = tmp_path / f"zero_{which}.py"
        script.write_text(source.replace('LIST = "main"\n', f'LIST = "{which}"\n').replace("AT = 3 ", "AT = 2 ").replace("TAKE = 3 ", "TAKE = 1 "))
        monkeypatch.setenv("ZERO_OUT", str(tmp_path / out))
        capsys.readouterr()
        runpy.run_path(str(script), run_name="__main__")
        return capsys.readouterr().out, pd.read_csv(tmp_path / out / "submission.csv", dtype=str).set_index("molecule_id")["smiles"]

    with pytest.raises(RuntimeError, match="no GPU"):               # the visible run stops at once without one
        kernel("gen", "none")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")          # the scoring run goes on, on what it has
    wrote = "CC(C)(C)c1ccc(O)cc1"

    def fake(model, vocab, kind, cond, mass, line, dev, width=256, *a, **kw):
        return pd.DataFrame({"smiles": [wrote], "score": [-0.1]}), {"writings": width, "valid": 1.0, "right_mass": 1.0, "structures": 1}

    monkeypatch.setattr(gen, "generate", fake)
    text, alone = kernel("gen", "alone")
    assert list(alone.index) == names and (alone == wrote).all()
    for want in ("ZINFER generator casmi26-zero-gen of today (tiny): gen.pt of the size the cluster wrote", "| GPU: NONE", "ZINFER list gen | Kaggle's scoring run: yes",
                 "ZINFER lane 5: ", "ZINFER FALLBACK: lane 5, no GPU", "ZINFER lane 5 alone: ", "ZINFER molecules that broke a step: 0 | steps that fell back: 1",
                 "ZINFER SUBMISSION written: alone/submission.csv", f"ZINFER DONE list gen: {len(names)} molecules, 0 broke a step"):
        assert want in text, want
    assert "ZINFER rehearsal" not in text and "PubChem table" not in text

    plain = infer.run(k["test"], k["pack"], tmp_path / "plain" / "submission.csv", which="known", procs=2, errors="raise", device="cpu")
    known = pd.read_csv(tmp_path / "plain" / "submission.csv", dtype=str).set_index("molecule_id")["smiles"]
    text, both = kernel("knowng", "both")
    assert plain["molecules"] == len(names) and list(both.index) == names
    for m in names:                                                 # the known list with the writing at its second place
        old = known[m].split(";")
        assert both[m].split(";") == ([wrote] if old == ["C"] else (old[:1] + [wrote] + old[1:])[:25])
    for want in ("ZINFER list knowng | Kaggle's scoring run: yes", "ZINFER SUBMISSION written: both/submission.csv", "list known)",
                 "ZINFER rehearsal: the pack holds no list known of the cluster's", "ZINFER lane 5 in the list: the first 1 writings from place 2 on",
                 "ZINFER lane 5 molecules that broke: 0", f"ZINFER DONE list knowng: {len(names)} molecules, 0 broke a step"):
        assert want in text, want

    def broken(*a, **kw):
        raise OSError("the weights cannot be read")

    monkeypatch.setattr(gen, "load", broken)                        # lane 5 breaks as a whole: the list stands as it was written
    text, kept = kernel("knowng", "kept")
    assert kept.equals(known) and "ZINFER FALLBACK: lane 5 failed as a whole (OSError: the weights cannot be read): the list is known" in text
    assert f"ZINFER DONE list knowng: {len(names)} molecules" in text
    with pytest.raises(OSError):                                    # ... and the writings alone have nothing behind them
        kernel("gen", "lost")


def test_a_rule_that_reads_how_sure_the_generator_is(small, tmp_path):
    """gen worth: a world where no list holds the answer is counted, and the writings of the molecules the generator
    is sure of go first while the others come in lower."""
    p, g, wrote = np.array([3, 1, 0]), np.array([1, 2, 1]), np.array([2, 2, 1])
    conf = np.array([0.9, 0.2, 0.5])
    assert np.allclose(gen.sure_rr(p, g, wrote, conf, (0.5, 1, 1, 2, 2)), [1.0, 1.0, 1.0])     # the second: its list's first stays
    assert np.allclose(gen.sure_rr(p, g, wrote, conf, (0.6, 1, 1, 1, 0)), [1.0, 1.0, 0.0])     # the unsure keep their lists
    assert np.allclose(gen.sure_rr(p, g, wrote, conf, (0.6, 2, 1, 3, 1)), [1 / 2, 1.0, 1 / 3])

    panel = small["panel"]
    mols = pd.read_parquet(small["folds"] / "molecules.parquet", columns=["mol", "smiles", "metric_key"]).drop_duplicates("mol").set_index("mol")
    known = {str(m) for m in np.load(small["pred"], allow_pickle=False)["mol"]}
    names = [m for m in panel.frame["mol"] if str(m) in known]
    wrong = "CCCCCCCCCCCC"
    rows, lists = [], []
    for j, m in enumerate(names):
        right, kind = mols.loc[m, "smiles"], j % 4
        if kind == 0:                                               # sure and right
            rows.append((m, 1, right, np.log(0.92)))
        elif kind == 1:                                             # unsure: the answer is its second writing
            rows += [(m, 1, wrong, np.log(0.2)), (m, 2, right, np.log(0.1))]
        elif kind == 2:                                             # unsure and wrong
            rows.append((m, 1, wrong, np.log(0.2)))
        key = next(iter(panel.answers[panel.index()[m]]))
        lists += [(m, "B", "X", 1), (m, "B", "Y", 2), (m, "B", key, 3)] if kind == 0 else [(m, "B", key, 1), (m, "B", "X", 2)]
        lists += [(m, "D", "X", 1), (m, "D", "Y", 2)]               # the answer is in no database
    (tmp_path / "w").mkdir()
    pd.DataFrame(rows, columns=["mol", "place", "smiles", "score"]).to_parquet(tmp_path / "w" / "panel_gen.parquet", index=False)
    pd.DataFrame(lists, columns=["mol", "world", "metric_key", "rank"]).to_parquet(tmp_path / "lists.parquet", index=False)
    res = gen.worth([tmp_path / "w"], tmp_path / "lists.parquet", small["folds"], small["pred"], tmp_path / "worth.json", procs=1)
    kinds = np.arange(len(names)) % 4
    n = len(names)
    assert res["worlds"]["E"]["every"]["construct"] and res["worlds"]["E"]["every"]["lists"] == 0.0 and res["worlds"]["E"]["every"]["n"] == n
    v = res["sure"]["every"]
    assert v["worlds"] == "BDE" and v["rule"] == [0.9, 1, 1, 2, 2]
    b = np.where(kinds == 0, 1 / 3, 1.0).mean()
    q = bench.QUOTA
    tot = q["B"] + q["D"] + q["E"]
    assert v["lists"] == pytest.approx(q["B"] * b / tot)
    written = np.where(kinds == 0, 1.0, np.where(kinds == 1, 1 / 3, 0.0)).mean()     # where no list has the answer
    assert v["value"] == pytest.approx((q["B"] * 1.0 + (q["D"] + q["E"]) * written) / tot)
    assert v["lists"] < v["plain"] < v["value"] and v["held"] > 0.5 * (v["value"] - v["lists"])
    assert v["by_world"]["E"] == pytest.approx(written) and v["by_world"]["B"] == pytest.approx(1.0 - b)
    level = {lv["t"]: lv for lv in v["levels"]}
    assert level[0.9]["share"] == pytest.approx((kinds == 0).mean()) and level[0.9]["first"] == 1.0 and level[0.95]["share"] == 0.0
    assert level[0.1]["share"] == pytest.approx((kinds < 3).mean()) and level[0.1]["first"] == pytest.approx((kinds == 0).sum() / (kinds < 3).sum())
    text = "\n".join(gen.worth_report(res))
    assert "the best rule by sureness" in text and "sure at 0.9 or more, the first 1 writings from place 1 on; the others the first 2 from place 2 on" in text
    assert "world E" in text and "how sure the generator is, every: >= 0.9: " in text


def test_the_writings_ordered_by_what_the_encoder_says_of_them(small, tmp_path, monkeypatch, capsys):
    """With rerank, a molecule's structures are ordered by the encoder's match plus so much of the generator's own
    score: on a query file as on the bench, where the same numbers are made for all the writings at once."""
    k = small
    assert np.allclose(lane5.order_key(np.array([1.0, np.nan, 3.0]), np.array([-1.0, -0.1, -4.0]), 0.5), [0.5, -np.inf, 1.0])
    assert np.allclose(lane5.order_key(np.array([1.0, np.nan]), np.array([-1.0, -0.1]), float("inf")), [-1.0, -0.1])
    store = infer.Store(k["test"])
    members, dev, _, ab = infer.load_encoders(k["pack"] / "enc_all.pt", "cpu")
    z, e, qmass, todo = infer.encode_queries(store, [store.query_rows(i, k["cfg"].max_spec) for i in range(len(store.molecules))], members, dev, ab)
    tower = lanes.Tower(k["pack"] / "enc_all.pt", "cpu")
    wrote = ["OC(=O)c1ccccc1O", "CCO", "c1ccccc1O", "CCCCCCCC(=O)O", "not a structure"]
    i = int(todo[0])
    enc = lane5.encoder_match(tower, z[i], e[i], wrote)
    fps, ok = zfp.packed_many(wrote[:4])
    s_ = lanes.window_scores(fps, tower(fps), z[i], e[i], tower)
    assert np.allclose(enc[:4], s_["logit"], atol=1e-5) and np.isnan(enc[4]) and len(set(np.round(enc[:4], 4))) == 4
    many = lane5._match_all(tower, fps, np.tile(z[i], (4, 1)), np.tile(e[i], (4, 1)))    # the bench's way: every row its own query
    assert np.allclose(many, enc[:4], atol=1e-4)

    def fake(model, vocab, kind, cond, mass, line, dev, width=256, *a, **kw):
        return pd.DataFrame({"smiles": wrote[:4], "score": [-0.1, -1.0, -2.0, -3.0]}), {"writings": width, "valid": 1.0, "right_mass": 1.0, "structures": 4}

    monkeypatch.setattr(gen, "generate", fake)
    out = tmp_path / "submission.csv"
    info = lane5.run(k["test"], k["pack"], k["gen"], out, device="cpu", procs=1, rerank=0.0)
    w = pd.read_parquet(out.with_name(lane5.FILE))
    first = w[w["mol"] == i]
    assert first["place"].tolist() == [1, 2, 3, 4] and first["smiles"].tolist() == [wrote[j] for j in np.argsort(-enc[:4])]
    assert np.allclose(first["enc"], np.sort(enc[:4])[::-1], atol=1e-5) and info["rerank"] == 0.0 and not info["failed"]
    sub = pd.read_csv(out).set_index("molecule_id")["smiles"]
    assert sub[str(store.molecules[i])] == ";".join(first["smiles"])
    assert "ZINFER lane 5 order: the encoder's match + 0 x the generator's log-probability; " in capsys.readouterr().out
    info = lane5.run(k["test"], k["pack"], k["gen"], out, device="cpu", procs=1, rerank=1e6)       # the generator's order comes back
    w = pd.read_parquet(out.with_name(lane5.FILE))
    assert w[w["mol"] == i]["smiles"].tolist() == wrote[:4] and info["new_firsts"] == 0
    with pytest.raises(ValueError):
        lane5.write(k["test"], k["pack"], k["gen"], out, rerank=-1.0)

    # on the bench: the panel's writings, all at once
    panel = k["panel"]
    mols = pd.read_parquet(k["folds"] / "molecules.parquet", columns=["mol", "smiles"]).drop_duplicates("mol").set_index("mol")
    known = {str(m) for m in np.load(k["pred"], allow_pickle=False)["mol"]}
    names = [m for m in panel.frame["mol"] if str(m) in known]
    rows = []
    for j, m in enumerate(names):
        right = mols.loc[m, "smiles"]
        if j % 3 == 0:
            rows.append((m, 1, right, -0.1))
        elif j % 3 == 1:                                            # the answer is the generator's second
            rows += [(m, 1, "CCCCCCCCCCCC", -0.5), (m, 2, right, -1.0)]
    (tmp_path / "w").mkdir()
    pd.DataFrame(rows, columns=["mol", "place", "smiles", "score"]).to_parquet(tmp_path / "w" / "panel_gen.parquet", index=False)
    res = lane5.measure([tmp_path / "w"], k["pred"], k["pack"] / "enc_all.pt", k["folds"], tmp_path / "rerank.json", procs=1)
    kinds = np.arange(len(names)) % 3
    own = ((kinds == 0).sum() + 0.5 * (kinds == 1).sum()) / len(names)
    v = res["roles"]["every"]
    assert res["molecules"] == len(names) and v["n"] == len(names) and v["own"] == pytest.approx(own)
    assert v["by_lam"]["inf"]["mrr"] == pytest.approx(own) and v["by_lam"]["inf"]["first"] == pytest.approx((kinds == 0).mean())
    assert own <= v["by_lam"]["0.0"]["mrr"] <= ((kinds < 2).sum()) / len(names) + 1e-9       # the encoder can only lift the second writings
    assert v["by_lam"]["0.0"]["mrr"] > own + 0.05                    # ... and it knows these molecules' spectra well enough to
    assert v["held"] is not None and (tmp_path / "rerank.json").exists()
    text = "\n".join(lane5.measure_report(res))
    assert "ZGEN rerank | every" in text and "the generator's own order" in text and "L inf (its own order)" in text
