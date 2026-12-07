"""DreaMS's column (casmi26.zero.dcol): the head learns the bits from embeddings that carry them, never sees the panel,
and the column it gives after the K ranker is measured out of fold as the public column is."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
torch = pytest.importorskip("torch")

from casmi26.zero import dcol, rank  # noqa: E402
from casmi26.zero import fp as zfp  # noqa: E402
from casmi26.zero.encoder import Data  # noqa: E402
from test_zero_rank import chain  # noqa: E402,F401


def _sums(folder) -> dict:
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def fake_emb(cache, out, dims: int = 32, noise: float = 1.0, seed: int = 0) -> Path:
    """Embeddings as casmi26.zero.dreams embed writes them, made from the molecule's bits (a projection) and noise;
    negative spectra are not read, as DreaMS reads none."""
    data = Data(cache)
    rng = np.random.default_rng(seed)
    fps = np.load(Path(cache) / "known_fp.npy")
    bits = zfp.unpack(fps[data.mol_known[data.row_mol]]).astype(np.float32) * 2 - 1
    proj = rng.normal(0, 1 / np.sqrt(zfp.NBITS), (zfp.NBITS, dims)).astype(np.float32)
    x = bits @ proj + rng.normal(0, noise, (len(bits), dims)).astype(np.float32)
    pol = pd.read_parquet(Path(cache) / "rows.parquet", columns=["pol"])["pol"].to_numpy()
    ok = (pol > 0) & (data.mol_known[data.row_mol] >= 0)
    x[~ok] = 0
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "emb.npy", x.astype(np.float16))
    np.save(out / "ok.npy", ok)
    (out / "emb.json").write_text(json.dumps({"schema": "stand-in", "rows": int(len(ok)), "ok": int(ok.sum()), "dims": dims}))
    return out


def test_the_head_and_its_column(chain, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dcol, "HIDDEN", 512)
    tmp, w = chain["tmp"], chain["w"]
    emb = fake_emb(chain["cache"], tmp / "demb", dims=256, noise=0.05)
    out = tmp / "dcol"
    info = dcol.train(emb, chain["cache"], out, "fold", epochs=40, batch=32, lr=3e-3)
    data = Data(chain["cache"])
    trainable = int(((data.mol_role == "train") & (data.mol_known >= 0)).sum())
    assert info["learn"] + info["held_out"] <= trainable                    # the panel and its margin are never learnt from
    assert info["panel"]["read"] > 0.5 * info["panel"]["molecules"] and info["panel"]["bit_auc"] > 0.6
    p = np.load(out / "panel_pred_fold.npz")
    roles = dict(zip(data.mols["mol"].astype(str), data.mol_role))
    assert len(p["mol"]) == info["panel"]["read"] and all(roles[m] != "train" for m in p["mol"])
    with pytest.raises(ValueError, match="not the cache the embeddings were made of"):
        np.save(emb / "ok.npy", np.load(emb / "ok.npy")[:-1])
        dcol.train(emb, chain["cache"], tmp / "dcol_bad", "fold", epochs=1)

    made = tmp / "rank"
    if not (made / "rank.json").exists():
        rank.run(made, w["folds"], tmp / "bench", made, procs=2, rounds=40)
    before = _sums(made)
    capsys.readouterr()
    res = dcol.measure(made, out / "panel_pred_fold.npz", w["folds"], tmp / "bench", out, procs=2)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ZDCOL")]
    assert _sums(made) == before
    assert 0.3 < res["found"]["with_value"] <= 1 and res["found"]["molecules_read"] > 0
    assert res["first"]["column alone"]["every"]["first"] > 0.25            # the head reads something of the structure
    # the measure itself: a head that reads the bits well must be worth something, and drawn again nothing
    from casmi26.zero import bench

    panel = bench.load_panel(w["folds"])
    oracle = tmp / "dcol_oracle.npz"
    z = (2.0 * zfp.unpack(panel.fp) - 1.0) * 0.4 + np.random.default_rng(2).normal(0, 1.0, (len(panel), zfp.NBITS))
    np.savez(oracle, mol=panel.frame["mol"].to_numpy(dtype=object).astype(str), z=z.astype(np.float16))
    capsys.readouterr()
    good = dcol.measure(made, oracle, w["folds"], tmp / "bench", tmp / "dcol_o", procs=2)
    ev = good["fits"]["every"]
    shown = "\n".join(x for x in capsys.readouterr().out.splitlines() if x.startswith("ZDCOL"))
    assert ev["theta"]["w"] + ev["theta"]["w_z"] > 0.1, shown
    assert ev["changes"]["column"]["every"]["board"] > 0.003 and abs(ev["changes"]["control"]["every"]["board"]) < 0.01, shown
    assert all(n == 0 for leak in res["leaks"].values() for n in leak.values())
    assert any(x.startswith("ZDCOL fitted on") for x in said) and said[-1].startswith("ZDCOL leaks (must be 0): 0")
    assert json.loads((out / "dcol.json").read_text())["schema"] == dcol.SCHEMA
