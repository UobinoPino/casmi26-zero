"""The optional column from public weights: the driver (against a stand-in for ms-pred) and the store."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parent / "fake_mspred"))

from casmi26.zero import pub, pubsim  # noqa: E402

SMILES = ["CCO", "CCCO", "CC(=O)O", "c1ccccc1O", "CC(C)CC(=O)O", "OCC(O)CO", "CCN(CC)CC", "c1ccc2ccccc2c1", "CC(=O)Nc1ccc(O)cc1",
          "OC(=O)c1ccccc1O", "CCCCCCCCCC(=O)O", "COc1cc(C=O)ccc1O", "OC1CCCCC1", "CC(C)(C)c1ccc(O)cc1", "NCCc1ccc(O)c(O)c1",
          "CC(=O)OC1CCCCC1", "O=C(O)CCc1ccccc1", "CCOC(=O)c1ccccc1", "OCC1OC(O)C(O)C(O)C1O", "CC1=CC(=O)CC(C)(C)C1",
          "CCCCCCCCCCCCCCCC(=O)O", "COc1ccc(CC(C)N)cc1", "O=C1CCCCC1", "CC(O)C(=O)O", "c1ccncc1", "Cc1ccccc1N", "OC(=O)C=Cc1ccccc1",
          "CCCCOC(=O)C", "CC(C)CO", "CCCCCCO"]


def structs_file(tmp: Path, extra=()) -> Path:
    rows = [(i, f"KEY{i:011d}", s) for i, s in enumerate([*SMILES, *extra])]
    pd.DataFrame(rows, columns=["sid", "key", "smiles"]).to_csv(tmp / "structs.tsv", sep="\t", index=False)
    (tmp / "ckpt.pt").write_bytes(b"stand-in")
    return tmp / "structs.tsv"


def run(tmp: Path, *more, shard="0/1") -> int:
    return pubsim.main(["--structs", str(tmp / "structs.tsv"), "--checkpoint", str(tmp / "ckpt.pt"), "--out", str(tmp / "sim"),
                        "--shard", shard, "--device", "cpu", "--tag", "stand-in", *more])


def test_tidy_merges_floors_and_scales():
    mz, it = pubsim.tidy([100.0, 100.0005, 150.0, 50.0, 120.0, np.nan], [1.0, 1.0, 4.0, 0.01, -1.0, 3.0], top=2)
    assert np.allclose(mz, [100.00025, 150.0]) and np.allclose(it, [0.5, 1.0])            # one mass twice is one peak
    mz, it = pubsim.tidy([100.0, 150.0, 50.0], [1.0, 4.0, 0.01], top=8, floor=0.005)
    assert list(mz) == [100.0, 150.0] and it.dtype == np.float16
    assert pubsim.tidy([], [], 8)[0].shape == (0,) and pubsim.tidy([5.0], [0.0], 8)[1].shape == (0,)


def test_driver_shards_resumes_and_the_store_reads_it(tmp_path, capsys):
    structs_file(tmp_path, extra=["C[Se]C", "CCBr", "not a smiles"])
    assert run(tmp_path, "--workers", "2", "--batch", "8", "--check", "4", "--rows", "25", "--block", "7", shard="0/2") == 0
    assert run(tmp_path, "--workers", "0", "--batch", "8", "--rows", "1000", shard="1/2") == 0
    said = capsys.readouterr().out
    assert "check: 4 of 4 structures gave spectra" in said and said.count("ZPUBSIM shard") == 2
    assert len(pubsim.chunks_of(tmp_path / "sim", 0, "check")) == 1                      # the check's spectra are no chunk
    info = [json.loads((tmp_path / "sim" / f"shard{i}.json").read_text()) for i in (0, 1)]
    assert all(i["finished"] and not i["crashed"] and i["instrument"] == "QTOF" and i["tag"] == "stand-in" for i in info)
    assert sum(i["structures"] for i in info) == 33 and sum(i["spectra"] for i in info) == 30 * 3
    left = {}
    for i in info:
        for k, v in i["left_out"].items():
            left[k] = left.get(k, 0) + v
    assert left == {"not read by ms-pred": 2, "features: ValueError": 3}                 # selenium and the broken line; bromine at 3 energies
    assert len(pubsim.chunks_of(tmp_path / "sim", 0)) >= 2                               # 25 rows a chunk
    # launched again: nothing is predicted twice (the three it cannot predict are asked again, and left out again)
    assert run(tmp_path, "--workers", "0", shard="0/2") == 0
    again = json.loads((tmp_path / "sim" / "shard0.json").read_text())
    assert again["spectra"] == 0 and again["already"] == info[0]["structures"] - info[0]["without_spectrum"]

    got = pub.build_store(tmp_path / "sim", tmp_path, tmp_path / "structs.tsv")
    assert got["structures"] == 30 and got["structures_asked"] == 33 and got["energies"] == [20.0, 40.0, 60.0] and got["empty"] == 0
    said = capsys.readouterr().out
    assert "ZPUB store: 30 of 33 structures have their predicted spectra (90.9%), as [M+H]+ on QTOF at 20, 40, 60" in said
    assert "ZPUB store made by: stand-in" in said and "NOT FINISHED" not in said
    sim = pub.Simulated(tmp_path)
    keys = [f"KEY{i:011d}" for i in (0, 7, 31, 99, 18)]
    where = sim.where(keys)
    assert (where[[0, 1, 4]] >= 0).all() and list(where[[2, 3]]) == [-1, -1]             # bromine has no spectrum, 99 was never asked
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    for key, at in zip(keys, where):
        if at < 0:
            continue
        ion = Descriptors.ExactMolWt(Chem.MolFromSmiles(SMILES[int(key[3:])])) + pubsim.PROTON
        per = [sim.spectra([at], j) for j in range(3)]
        for s in per:
            mz, it = s.peaks(0)
            assert len(mz) >= 2 and np.all(np.diff(mz) > 0) and abs(mz.max() - ion) < 1e-3 and it.max() == 1.0 and it.min() > 0
        assert not np.allclose(per[0].peaks(0)[1], per[2].peaks(0)[1])                   # the energies differ
        both = sim.merged([at])
        assert len(both) == 1 and both.lengths()[0] == sum(len(s.mz) for s in per)
    two = sim.spectra(where[[0, 1]], 1)
    assert len(two) == 2 and np.allclose(two.peaks(1)[0], sim.spectra([where[1]], 1).peaks(0)[0])
    assert len(sim.merged(where[[0, 1, 4]])) == 3


def test_a_refused_batch_is_tried_again_small_and_the_time_can_end(tmp_path, monkeypatch, capsys):
    structs_file(tmp_path)
    monkeypatch.setenv("FAKE_MAX_BATCH", "4")
    assert run(tmp_path, "--workers", "0", "--batch", "32") == 0
    info = json.loads((tmp_path / "sim" / "shard0.json").read_text())
    assert info["finished"] and info["spectra"] == 90 and info["without_spectrum"] == 0 and not info["left_out"].get("model: RuntimeError")
    assert "the model refused in batches of 32: again in batches of 4" in capsys.readouterr().out
    # batches of 4 are refused too when 2 is the most: those structures are left out, and said
    monkeypatch.setenv("FAKE_MAX_BATCH", "2")
    other = tmp_path / "b"
    other.mkdir()
    structs_file(other)
    assert run(other, "--workers", "0", "--batch", "32") == 0
    info = json.loads((other / "sim" / "shard0.json").read_text())
    assert info["left_out"]["model: RuntimeError"] > 0 and info["without_spectrum"] > 0 and info["finished"]
    # no time at all: one batch, and the next launch goes on
    monkeypatch.delenv("FAKE_MAX_BATCH")
    third = tmp_path / "c"
    third.mkdir()
    structs_file(third)
    assert run(third, "--workers", "0", "--batch", "8", "--hours", "0.0000001") == 0
    info = json.loads((third / "sim" / "shard0.json").read_text())
    assert not info["finished"] and 0 < info["spectra"] < 90
    assert "THE TIME WAS OVER" in capsys.readouterr().out
    assert run(third, "--workers", "0", "--batch", "8") == 0
    assert json.loads((third / "sim" / "shard0.json").read_text())["without_spectrum"] == 0
    got = pub.build_store(third / "sim", third)
    assert got["structures"] == 30 and got["finished"]


def test_a_dead_worker_costs_its_structure_only(tmp_path, monkeypatch, capsys):
    structs_file(tmp_path, extra=["CCI", "CCCCI"])
    monkeypatch.setenv("FAKE_DIE", "1")
    assert run(tmp_path, "--workers", "2", "--batch", "2", "--block", "1000") == 0
    info = json.loads((tmp_path / "sim" / "shard0.json").read_text())
    aside = {int(x) for x in (tmp_path / "sim" / "aside_s0.txt").read_text().split()}
    dead = {int(x) for x in (tmp_path / "sim" / "dead_s0.txt").read_text().split()}
    said = capsys.readouterr().out
    assert info["finished"] and not info["crashed"] and info["deaths"] >= 3                 # in the list, then one at a time
    assert dead == {30, 31} and dead < aside                                                # the two iodides alone, of all that were set aside
    assert info["without_spectrum"] == len(dead) == info["left_out"]["a worker of the featuriser dies on them"]
    assert "structures set aside where a worker died: one at a time" in said and "THE TIME WAS OVER" not in said
    got = pub.build_store(tmp_path / "sim", tmp_path)
    assert got["structures"] == 32 - len(dead) and got["finished"]
    assert run(tmp_path, "--workers", "2", "--batch", "2") == 0                              # again: the dead are not asked again
    again = json.loads((tmp_path / "sim" / "shard0.json").read_text())
    assert again["spectra"] == 0 and again["deaths"] == 0 and again["without_spectrum"] == len(dead)
    # too many deaths in one launch: exit 5, and the next launch goes on
    other = tmp_path / "b"
    other.mkdir()
    structs_file(other, extra=["CCI", "CCCCI", "ICCO", "OCCCI"])
    assert run(other, "--workers", "2", "--batch", "2", "--deaths", "1") == 5
    info = json.loads((other / "sim" / "shard0.json").read_text())
    assert info["crashed"] and not info["finished"] and "workers died 1 times" in capsys.readouterr().out
    for _ in range(8):
        if run(other, "--workers", "2", "--batch", "2", "--deaths", "1") == 0:
            break
    info = json.loads((other / "sim" / "shard0.json").read_text())
    assert info["finished"] and info["without_spectrum"] == 4


def test_the_check_stops_a_simulator_that_gives_no_spectra(tmp_path, monkeypatch, capsys):
    structs_file(tmp_path)
    monkeypatch.setenv("FAKE_BAD", "1")
    assert run(tmp_path, "--workers", "0", "--check", "3") == 3
    said = capsys.readouterr().out
    assert "ZPUBSIM FAILED: the first 3 structures did not give spectra" in said and "the ion weighs" in said
    assert not (tmp_path / "sim" / "shard0.json").exists() and not pubsim.chunks_of(tmp_path / "sim", 0)   # nothing a later run would keep
    monkeypatch.delenv("FAKE_BAD")
    assert run(tmp_path, "--workers", "0", "--check", "3") == 0                          # mended: the same folder, every structure
    assert json.loads((tmp_path / "sim" / "shard0.json").read_text())["spectra"] == 90
    capsys.readouterr()
    monkeypatch.setenv("FAKE_BAD", "1")
    # a head the simulator mostly cannot read is a failure too; one such structure among others is not
    half = tmp_path / "h"
    half.mkdir()
    pd.DataFrame([(0, "K0", "C[Se]C"), (1, "K1", "C[Se]CC"), (2, "K2", "CCO")], columns=["sid", "key", "smiles"]).to_csv(half / "structs.tsv", sep="\t", index=False)
    (half / "ckpt.pt").write_bytes(b"x")
    monkeypatch.delenv("FAKE_BAD")
    assert run(half, "--workers", "0", "--check", "3") == 3
    assert "2 of 3 structures got no spectrum at all" in capsys.readouterr().out
    pd.DataFrame([(0, "K0", "C[Se]C"), (1, "K1", "CCCO"), (2, "K2", "CCO")], columns=["sid", "key", "smiles"]).to_csv(half / "structs.tsv", sep="\t", index=False)
    assert run(half, "--workers", "0", "--check", "3") == 0
    assert "check: 2 of 3 structures gave spectra" in capsys.readouterr().out
    monkeypatch.setenv("FAKE_BAD", "1")
    monkeypatch.delenv("FAKE_BAD")
    monkeypatch.setenv("FAKE_INSTRUMENTS", "Orbitrap")       # a checkpoint that does not know the instrument asked for
    other = tmp_path / "b"
    other.mkdir()
    structs_file(other)
    assert run(other, "--workers", "0", "--limit", "5") == 0
    assert json.loads((other / "sim" / "shard0.json").read_text())["instrument"] == "Orbitrap"
    assert "was not trained for the instrument QTOF: Orbitrap instead" in capsys.readouterr().out
    assert pubsim.main(["--structs", str(other / "structs.tsv"), "--checkpoint", str(other / "ckpt.pt"), "--out", str(other / "x"),
                        "--adduct", "[M-H]-", "--device", "cpu"]) == 2
    assert "ZPUBSIM FAILED: the checkpoint was not trained for [M-H]-" in capsys.readouterr().out


def test_the_structures_listed_are_the_known_table_s(tmp_path, capsys):
    mols = pd.DataFrame({"mol": [0, 1, 2, 3], "smiles": ["CCO", "CCO", "C[C@H](O)C(=O)O", "[Na+].CC(=O)[O-]"],
                         "parent": ["CCO", "CCO", "CC(O)C(=O)O", None], "inchikey14": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                         "mass": [46.04, 46.04, 90.03, 82.0]})
    (tmp_path / "f").mkdir()
    mols.to_parquet(tmp_path / "f" / "molecules.parquet")
    pd.DataFrame({"smiles": ["CCCO", "CCO", "c1ccccc1", None], "key14": ["DDDDDDDDDDDDDD", "AAAAAAAAAAAAAA", None, "EEEEEEEEEEEEEE"],
                  "mass": [60.06, 46.04, 78.05, 1.0]}).to_parquet(tmp_path / "co.parquet")
    info = pub.list_structs(tmp_path / "f", tmp_path / "co.parquet", tmp_path / "o")
    t = pub.read_structs(tmp_path / "o" / "structs.tsv")
    assert info["structures"] == 4 == len(t) and info["of_the_file"] == 2 and info["of_coconut"] == 2
    assert sorted(t["sid"]) == [0, 1, 2, 3]
    assert dict(zip(t["key"], t["smiles"])) == {"AAAAAAAAAAAAAA": "CCO", "BBBBBBBBBBBBBB": "CC(O)C(=O)O", "DDDDDDDDDDDDDD": "CCCO",
                                                 "c1ccccc1": "c1ccccc1"}                  # a structure without a key stands under its SMILES
    assert "ZPUB structures to predict: 4 (2 of the training file, 2 of COCONUT alone)" in capsys.readouterr().out
    again = pub.read_structs(tmp_path / "o" / "structs.tsv")
    pub.list_structs(tmp_path / "f", tmp_path / "co.parquet", tmp_path / "o2")
    assert again.equals(pub.read_structs(tmp_path / "o2" / "structs.tsv"))               # the order is fixed


def test_the_fetch_takes_the_newest_wheel_for_that_python_and_keeps_what_is_there(tmp_path):
    """cluster/zero_pub_fetch.sh against a stand-in for the two pages of wheels and the checkpoint's link."""
    import functools
    import http.server
    import os
    import shutil
    import subprocess
    import threading
    import zipfile

    if not (shutil.which("bash") and shutil.which("curl")):
        pytest.skip("bash and curl are what the fetch needs")
    site = tmp_path / "site"
    (site / "dgl").mkdir(parents=True)
    (site / "pyg" / "sub").mkdir(parents=True)

    def wheel(path: Path) -> str:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("x.txt", path.name)
        return path.name.replace("+", "%2B")

    dgl = [wheel(site / "dgl" / f"dgl-{v}+cu124-{py}-{py}-{plat}.whl") for v in ("2.4.0", "2.5.0", "2.6.0a1") for py in ("cp310", "cp311")
           for plat in ("manylinux2014_x86_64", "win_amd64")]
    (site / "dgl" / "repo.html").write_text("".join(f'<a href="{n}">{n}</a><br>\n' for n in dgl))
    pyg = [wheel(site / "pyg" / "sub" / f"{p}-{v}+pt26cu124-{py}-{py}-linux_x86_64.whl") for p, v in (("torch_scatter", "2.1.2"), ("torch_sparse", "0.6.18"))
           for py in ("cp311", "cp312")]
    (site / "pyg" / "page.html").write_text("".join(f"<a href='sub/{n}#sha256=0'>{n}</a>\n" for n in pyg))
    with zipfile.ZipFile(site / "folder.zip", "w") as z:
        z.writestr("glacier/best.ckpt", "weights")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{server.server_address[1]}"
    env = dict(os.environ, ZPUB_DGL_PAGE=f"{at}/dgl/repo.html", ZPUB_PYG_PAGE=f"{at}/pyg/page.html", ZPUB_URL=f"{at}/folder.zip",
               ZPUB_DGL_ALT=f"{at}/no-alt.html", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    script = str(Path(__file__).resolve().parents[1] / "cluster" / "zero_pub_fetch.sh")
    out = tmp_path / "out"
    try:
        first = subprocess.run(["bash", script, str(out)], env=env, capture_output=True, text=True, timeout=120)
        again = subprocess.run(["bash", script, str(out)], env=env, capture_output=True, text=True, timeout=120)
        gone = subprocess.run(["bash", script, str(tmp_path / "none"), "--wheels"], env=dict(env, ZPUB_DGL_PAGE=f"{at}/no.html"), capture_output=True, text=True, timeout=120)
        # the page closed after a first run (another network): the wheel taken earlier is kept and nothing is missing
        later = subprocess.run(["bash", script, str(out), "--wheels"], env=dict(env, ZPUB_DGL_PAGE=f"{at}/no.html"), capture_output=True, text=True, timeout=120)
        # DGL's page closed and nothing taken yet: the same folder at the storage behind the site is read instead
        other = subprocess.run(["bash", script, str(tmp_path / "alt"), "--wheels"], env=dict(env, ZPUB_DGL_PAGE=f"{at}/no.html", ZPUB_DGL_ALT=f"{at}/dgl/repo.html"),
                               capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
    assert other.returncode == 0 and "storage behind the site" in other.stdout and (tmp_path / "alt" / "wheels" / "dgl-2.5.0+cu124-cp311-cp311-manylinux2014_x86_64.whl").exists()
    assert first.returncode == 0, first.stdout + first.stderr
    assert sorted(p.name for p in (out / "wheels").iterdir()) == [
        "dgl-2.5.0+cu124-cp311-cp311-manylinux2014_x86_64.whl",            # not the preview, not Windows, not another Python
        "torch_scatter-2.1.2+pt26cu124-cp311-cp311-linux_x86_64.whl", "torch_sparse-0.6.18+pt26cu124-cp311-cp311-linux_x86_64.whl"]
    assert zipfile.is_zipfile(out / "ckpt" / "glacier_msg.zip") and "ZPUBFETCH 4 files" in first.stdout
    assert again.returncode == 0 and again.stdout.count("kept: ") == 4 and "downloading" not in again.stdout
    assert gone.returncode == 1 and "cannot open" in gone.stdout and sorted(p.name[:9] for p in (tmp_path / "none" / "wheels").iterdir()) == ["torch_sca", "torch_spa"]
    assert later.returncode == 0 and "taken earlier" in later.stdout and "ZPUBFETCH 4 files" in later.stdout, later.stdout + later.stderr
