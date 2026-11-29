"""The public column on the bench: the similarity to a predicted spectrum, the three numbers fitted on silver, and what
the list gains out of fold (casmi26.zero.pubcol)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from casmi26.chem import ADDUCT_DELTA  # noqa: E402
from casmi26.spectra import _offsets  # noqa: E402
from casmi26.zero import gate, pub, pubcol, rank  # noqa: E402
from test_zero_encoder import spectrum  # noqa: E402
from test_zero_rank import chain  # noqa: E402,F401  (the world, the lanes and the table of Phase 1)

ENERGIES = [20.0, 40.0, 60.0]


def write_store(folder: Path, keys, spectra, tag: str = "stand-in", adduct: str = "[M+H]+") -> Path:
    """A store as casmi26.zero.pub.build_store writes it. spectra: per key, one (mz, intensity) per energy."""
    folder.mkdir(parents=True, exist_ok=True)
    order = np.argsort(np.asarray(keys, dtype=object), kind="stable")
    mz, it, n = [], [], []
    for j in order:
        for m, v in spectra[j]:
            mz.append(np.asarray(m, np.float32)); it.append(np.asarray(v, np.float16)); n.append(len(m))
    pd.DataFrame({"key": np.asarray(keys, dtype=object)[order], "sid": order.astype(np.int64)}).to_parquet(folder / "pub_keys.parquet", index=False)
    np.save(folder / "pub_off.npy", _offsets(np.array(n, np.int64)))
    np.save(folder / "pub_mz.npy", np.concatenate(mz) if mz else np.zeros(0, np.float32))
    np.save(folder / "pub_it.npy", np.concatenate(it) if it else np.zeros(0, np.float16))
    (folder / "pub.json").write_text(json.dumps({"schema": pub.SCHEMA, "energies": ENERGIES, "adduct": adduct, "instrument": "QTOF", "tag": tag,
                                                 "structures": len(order), "megabytes": 0.1}))
    return folder


def source(spectra: list, adducts: list, precursor: float) -> SimpleNamespace:
    """Query spectra held as the encoder's cache and casmi26.zero.infer.Store hold them."""
    n = np.array([len(m) for m, _ in spectra], np.int64)
    return SimpleNamespace(off=_offsets(n), mz=np.concatenate([np.asarray(m, np.float32) for m, _ in spectra]),
                           it=np.concatenate([np.asarray(v, np.float32) for _, v in spectra]),
                           row_adduct=np.array([pubcol.ADDUCTS.index(a) for a in adducts], np.int64), row_prec=np.full(len(spectra), precursor))


def test_the_column_is_the_similarity_to_the_predicted_spectrum(tmp_path):
    a = ([50.0, 75.5, 120.25], [1.0, 0.5, 0.25])
    b = ([51.0, 80.5, 130.25], [1.0, 0.5, 0.25])
    only_precursor = ([200.0], [1.0])
    store = pub.Simulated(write_store(tmp_path / "store", ["KA", "KB", "KP"], [
        [a, ([50.0, 200.0], [0.3, 1.0]), a],                           # the precursor it predicts is not compared
        [b, b, b], [only_precursor] * 3]))
    src = source([a, ([50.0, 75.5, 120.25, 140.0], [1.0, 0.4, 0.3, 0.05]), b], ["[M+H]+", "[M+H]+", "[M+Na]+"], 200.0)
    q, precursor = pubcol.query_of(src, [0, 1, 2])                      # the [M+Na]+ spectrum is not compared with an [M+H]+ prediction
    assert len(q) == 2 and precursor == 200.0
    g = pubcol.column(store, q, precursor, ["KA", "KB", "nowhere", "KP"])
    assert g[0] > 0.8 and g[1] == 0 and np.isnan(g[2]) and np.isnan(g[3])   # no spectrum, or nothing under the precursor: no value
    assert pubcol.query_of(src, [2]) is None and pubcol.query_of(src, []) is None
    assert np.isnan(pubcol.column(store, q, precursor, [])).sum() == 0 and len(pubcol.column(store, q, precursor, [])) == 0

    starts, sizes = np.array([0, 3]), np.array([3, 2])
    centred, z = pubcol.terms(np.array([0.9, 0.1, np.nan, np.nan, np.nan]), starts, sizes)
    assert centred.tolist() == pytest.approx([0.4, -0.4, 0.0, 0.0, 0.0]) and z.tolist() == pytest.approx([1.0, -1.0, 0.0, 0.0, 0.0])
    assert pubcol.combine((2.0, 1.0, 0.5), np.ones(5), centred, z).tolist() == pytest.approx([2.9, 1.1, 2.0, 2.0, 2.0])


def test_the_numbers_find_what_a_column_is_worth():
    rng = np.random.default_rng(0)
    sizes = rng.integers(2, 30, 600)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    owner = np.repeat(np.arange(len(sizes)), sizes)
    score, g = rng.normal(size=len(owner)), rng.uniform(0, 1, len(owner))
    logit = 1.5 * score + 6.0 * g
    y = np.zeros(len(owner))
    for s, n in zip(starts, sizes):                                    # the answer drawn with the chances the logit gives
        p = np.exp(logit[s : s + n] - logit[s : s + n].max())
        y[s + rng.choice(n, p=p / p.sum())] = 1
    centred, z = pubcol.terms(g, starts, sizes)
    theta, loss = pubcol.fit(score, centred, z, y, starts, sizes)
    assert theta[0] == pytest.approx(1.5, abs=0.25) and 4.0 < theta[1] + theta[2] * 3.4 < 8.0 and (theta >= 0).all()   # (a z is worth about 1/0.29 of g)
    alone, loss0 = pubcol.fit(score, centred, z, y, starts, sizes, free=(True, False, False))
    assert alone[1] == alone[2] == 0 and loss < loss0 - 0.2 and alone[0] < theta[0]          # without the column the score says less
    redrawn = pubcol.terms(g[np.lexsort((rng.random(len(owner)), owner))], starts, sizes)
    blind, loss1 = pubcol.fit(score, *redrawn, y, starts, sizes)
    assert blind[1] < 0.5 and blind[2] < 0.1 and loss1 > loss0 - 0.01                         # a column with nothing to say gets about nothing


def _sums(folder) -> dict:
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def test_the_column_on_phase_1(chain, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pubcol, "MIN_SETS", 20)                        # this world's gold is 26 molecules: its numbers are fitted too
    tmp, w = chain["tmp"], chain["w"]
    made = tmp / "rank"
    rank.run(made, w["folds"], tmp / "bench", made, procs=2, rounds=40)
    before = _sums(made)
    pub.list_structs(w["folds"], w["coconut"], tmp / "pub")
    st = pub.read_structs(tmp / "pub" / "structs.tsv")
    rng = np.random.default_rng(1)
    st = st[rng.random(len(st)) < 0.9].reset_index(drop=True)          # one structure in ten has no predicted spectrum
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit import Chem

    spectra = []
    for smi in st["smiles"]:                                           # a simulator that knows how this world makes its spectra
        ion = ExactMolWt(Chem.MolFromSmiles(smi)) + ADDUCT_DELTA["[M+H]+"]
        spectra.append([spectrum(rng, smi, ion) for _ in ENERGIES])
    store = write_store(tmp / "pub" / "store", st["key"].to_numpy(dtype=object), spectra)
    capsys.readouterr()
    out = tmp / "pubcol"
    res = pubcol.run(made, chain["cache"], store, w["folds"], tmp / "bench", out, procs=2)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZPUBCOL")]
    assert _sums(made) == before                                                               # Phase 1 is read, never written
    report = json.loads((made / "rank.json").read_text())
    v, c, f = res["variants"], res["changes"], res["found"]
    others = ("gold", "bronze", "every")
    assert set(v) == {"main (phase 1)", "main, a fitted on silver", "with the public column", "control (the column redrawn)",
                      *(f"main, a fitted on {r}" for r in others), *(f"with the column, fitted on {r}" for r in others)}
    name = "ranker K and P" if report["kaggle"]["P"]["by"] == "ranker" else "ranker K, encoder P"
    assert all(abs(v["main (phase 1)"]["board"][r] - x) <= 5e-4 for r, x in report["variants"][name]["board"].items())   # the list Phase 1 wrote
    assert res["fitted_on"] == "silver" and res["sets"] >= pubcol.MIN_SETS and res["phase1"] == gate.mark(report)
    assert 0.5 < f["in_the_store"] < 1 and 0 < f["with_value"] <= f["in_the_store"] and 0 < f["without_an_mh_spectrum"] < f["molecules"]
    th = res["theta"]
    assert th["a"] > 0 and th["w"] >= 0 and th["w_z"] >= 0 and th["w"] + th["w_z"] > 0.1 and res["loss"]["with"] < res["loss"]["without"] - 0.05
    assert len(res["theta_by_fold"]) == 5 and res["theta_without"]["w"] == res["theta_without"]["w_z"] == 0
    assert c["column"]["silver"]["worlds"]["B"] > 0.015 and c["column"]["silver"]["board"] > 0.003           # the simulator tells the answer
    assert abs(c["control"]["every"]["board"]) < 0.01 and res["theta_control"]["w"] < th["w"] + th["w_z"]    # and drawn again it tells nothing
    assert c["column"]["every"]["worlds"]["D"] == 0 and set(c["column"]) == {"silver", "gold", "bronze", "every"}
    first = res["first"]
    assert first["with the column"]["silver"]["first"] > first["ranker"]["silver"]["first"] + 0.02
    assert first["column alone"]["silver"]["sets"] == first["ranker"]["silver"]["sets"] > 0
    assert all(n == 0 for leak in res["leaks"].values() for n in leak.values()) and len(res["leaks"]) == len(v)
    rows = pd.read_parquet(out / "pub_rows.parquet")
    assert {"mol", "key", "g"} == set(rows.columns) and not rows.duplicated(["mol", "key"]).any() and rows["g"].dropna().between(0, 1).all()
    saved = json.loads((out / "pub_col.json").read_text())
    assert saved["theta"] == th and saved["schema"] == pubcol.SCHEMA and saved["store"]["tag"] == "stand-in"
    assert sum("<- the line to read" in x and ", silver: " in x for x in said) == 1 and any(x.startswith("ZPUBCOL json ") for x in said)
    assert not any("WARNING" in x for x in said) and all(len(x) < 700 for x in said if not x.startswith("ZPUBCOL json "))

    # ---- the same numbers fitted on every other role, each measured on every role
    fits = res["fits"]
    assert list(fits) == ["silver", *others] and fits["silver"]["theta"] == th and fits["silver"]["changes"]["column"] == c["column"]
    assert first["ranker"]["gold"]["sets"] < fits["gold"]["sets"] < fits["bronze"]["sets"] < fits["silver"]["sets"] < fits["every"]["sets"]
    assert fits["every"]["sets"] == fits["gold"]["sets"] + fits["bronze"]["sets"] + fits["silver"]["sets"]   # a set in every world its K holds the answer
    for r in others:
        f2 = fits[r]
        assert f2["theta"]["w"] + f2["theta"]["w_z"] > 0.1 and f2["loss"]["with"] < f2["loss"]["without"] and len(f2["theta_by_fold"]) == 5
        assert set(f2["changes"]["column"]) == {"silver", "gold", "bronze", "every"} and "control" not in f2["changes"]
        assert f2["changes"]["column"]["every"]["board"] > 0 and f2["first"]["every"]["first"] > first["ranker"]["every"]["first"]
        assert sum(x.startswith(f"ZPUBCOL fitted on {r}, what the column changes, ") for x in said) == 4
        assert sum(x.startswith(f"ZPUBCOL fitted on {f2['sets']:,} sets of {r}: a ") for x in said) == 1
    assert sum("<- what these numbers cost where the simulator has seen nothing" in x and ", silver: " in x for x in said) == len(others)
    assert json.loads(next(x for x in said if x.startswith("ZPUBCOL json "))[len("ZPUBCOL json "):])["fits"]["gold"]["theta"] == fits["gold"]["theta"]
    assert any(x.startswith("ZPUBCOL next: a pack takes silver's numbers; ZPUBCOL_FIT=gold|bronze|every ") for x in said)

    # ---- into a pack: with the store or without, and never next to another Phase 1
    pack = tmp / "pack_pub"
    pack.mkdir()
    (pack / "rank.json").write_text((made / "rank.json").read_text())
    use = pubcol.pack(out, pack)
    assert use["theta"] == th and not (pack / "pub.json").exists() and json.loads((pack / "pub_col.json").read_text())["phase1"] == res["phase1"]
    use = pubcol.pack(out, pack, store)
    assert sorted(p.name for p in pack.iterdir()) == sorted([*pub.FILES, "pub_col.json", "rank.json"]) and len(pub.Simulated(pack)) == len(st)
    assert "ZPACK public column: a " in capsys.readouterr().out
    assert use["fitted_on"] == "silver" and use["bench"]["column"]["silver"]["board"] == c["column"]["silver"]["board"]
    gold = pubcol.pack(out, pack, fit="gold")                          # another role's numbers, when the pack is told to take them
    said = capsys.readouterr().out
    assert gold["theta"] == fits["gold"]["theta"] and gold["fitted_on"] == "gold" and gold["sets"] == fits["gold"]["sets"]
    assert gold["bench"]["column"]["silver"]["board"] == fits["gold"]["changes"]["column"]["silver"]["board"] and "control" in gold["bench"]
    assert f"sets of gold); the lists that follow it: on the bench, against the list without it, " in said and " for silver" in said
    assert json.loads((pack / "pub_col.json").read_text())["theta"] == fits["gold"]["theta"] and pubcol.pack(out, pack, fit="silver")["theta"] == th
    with pytest.raises(SystemExit, match="has no numbers fitted on platinum"):
        pubcol.pack(out, pack, fit="platinum")
    with pytest.raises(SystemExit):
        pubcol.cli(["--out", str(out), "--fit", "gold"])                # --fit chooses for a pack: the measure fits every role's
    pubcol.cli(["--out", str(out), "--pack", str(pack), "--fit", "bronze"])
    assert json.loads((pack / "pub_col.json").read_text())["fitted_on"] == "bronze"
    pubcol.pack(out, pack, store)
    other = dict(report, temperature={**report["temperature"], "K": 9.99})
    (pack / "rank.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="not of the Phase 1 this pack holds"):
        pubcol.pack(out, pack)
    (pack / "rank.json").write_text((made / "rank.json").read_text())
    with pytest.raises(SystemExit, match="is not the one the column was measured with"):
        pubcol.pack(out, pack, write_store(tmp / "pub" / "other", ["K"], [[([50.0], [1.0])] * 3], tag="another"))
    with pytest.raises(SystemExit, match="predicted as"):
        pubcol.run(made, chain["cache"], write_store(tmp / "pub" / "na", ["K"], [[([50.0], [1.0])] * 3], adduct="[M+Na]+"), w["folds"],
                   tmp / "bench", tmp / "pubcol_na")
